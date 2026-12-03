"""Instruction DAG of one H3 DiT block, on one set of H3Globals buffers.

Every row is in tile order: x has 128 * blocks rows, 64 per VSA tile, pad rows included.
"""

import struct
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from instructions import (
    AttnGate, AttnQuant, AttnSparse, GemmFc1, GemmFc2, GemmOut, GemmQkv, H3Globals, NoOp, NormModQuant, VsaPool,
    VsaSelect, VSA_K, VSA_Q, VSA_V,
)
from scheduler import (
    LAYER_WORD, SIGNAL_SLOT_WORD, DAG_Node, ScheduleBuilder, assign_to_sms, tensorize_instructions,
)

H, HEADS, D, FFN = 5376, 56, 128, 14336  # must match h3.cuh
TILE = 128
HEAD_GROUP = 8  # heads per VsaPool / AttnQuant instruction
SELECT_BLOCKS = 8  # query blocks per VsaSelect instruction
QKV = VSA_Q | VSA_K | VSA_V


def f32_bits(x):
    return struct.unpack("i", struct.pack("f", x))[0]


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


# SageAttention3's softmax scale, 1 / sqrt(128) as a float times log2(e) in double, as in tests/attn_sparse.py
SCALE_LOG2 = f32(f32(D ** -0.5) * 1.44269504088896340736)


@dataclass
class DitBlockParams:
    """Per-block scalars that go into the instructions.
    gsf_* is the NVFP4 global scale of a linear's input, alpha_* = 1 / (gsf of its input * gsf of its weight)"""

    gsf_qkv: float  # norm1 output which is then used by GEMM QKV
    alpha_qkv: tuple[float, float, float, float]  # q, k, v, gate
    gsf_out: float
    alpha_out: float
    gsf_fc1: float
    alpha_fc1: float
    gsf_fc2: float
    alpha_fc2: float
    vsa_flags: int  # flags and spans from VsaSelect.spans_for
    vsa_spans: tuple
    vsa_prefix: int


@dataclass
class DitBlockGlobals(H3Globals):
    params: DitBlockParams | None = None


@dataclass
class Nvfp4Linear:
    packed: Tensor    # [out, in / 2] uint8
    scales: Tensor    # [out / 128 * in / 64, 512] uint8, 128x4 swizzled
    gsf: float        # global scale of the weight
    input_gsf: float  # global scale of the input activations


@dataclass
class DitBlockModel:
    """Weights and inputs of one block. Token rows are in tile order, pad rows are zero in x and rope"""

    linears: dict[str, Nvfp4Linear]  # to_q, to_k, to_v, to_gate_compress, to_out, fc_in (value rows, then gate rows), fc_out
    norm1: Tensor  # [5376]
    norm2: Tensor
    norm_q: Tensor  # [128]
    norm_k: Tensor
    x: Tensor  # [rows, 5376] bf16
    adaln_table: Tensor  # [table rows, 6 * 5376] bf16, the last row all zero for the pad tokens
    adaln_index: Tensor  # [rows] int32
    rope_cos: Tensor  # [rows, 96] bf16
    rope_sin: Tensor
    tile_sizes: Tensor  # [tiles] valid tokens per tile
    prefix: int  # text and audio tiles in front of the video
    video_spans: tuple  # (start, end) tile range per video region
    sparsity: float


def random_model(text=214, audio=200, video=(37, 24, 42), sparsity=0.8, seed=0):
    """Block with random weights and inputs of same dimension as h3"""
    from fastvideo.attention.backends.video_sparse_attn_h3 import _h3_segment_tile_geometry
    from fastvideo.models.dits.minimax_h3 import MiniMaxH3RotaryPosEmbed
    from flashinfer import fp4_quantize

    gen = torch.Generator("cuda").manual_seed(seed)
    randn = lambda *shape: torch.randn(*shape, device="cuda", generator=gen)

    def linear(out_dim, in_dim, input_gsf=1.0):
        w = (0.02 * randn(out_dim, in_dim)).to(torch.bfloat16)
        gsf = 448.0 * 6.0 / w.float().abs().max().item()
        packed, scales = fp4_quantize(w, torch.tensor([gsf], device="cuda"))
        return Nvfp4Linear(packed.view(torch.uint8), scales.view(torch.uint8).reshape(-1, 512), gsf, input_gsf)

    _, sizes, _, prefix, _, video_spans = _h3_segment_tile_geometry((text, audio, video), torch.device("cuda"), (4, 4, 4))
    blocks = (sizes.numel() + 1) // 2
    rows = blocks * TILE
    padded_sizes = F.pad(sizes, (0, 2 * blocks - sizes.numel()))
    row = torch.arange(rows, device="cuda")
    valid = row % 64 < padded_sizes[row // 64]  # real tokens come first in each tile

    T = 6  # 2 timesteps x 3 modalities
    pos = torch.randint(0, 64, (rows, 3), device="cuda", generator=gen)  # (t, h, w) per token
    cos, sin = MiniMaxH3RotaryPosEmbed(rope_freq_dim=16, rope_theta=10000.0)(pos)
    weight = lambda n: (1 + 0.1 * randn(n)).to(torch.bfloat16)
    return DitBlockModel(
        linears={"to_q": linear(HEADS * D, H), "to_k": linear(HEADS * D, H), "to_v": linear(HEADS * D, H),
                 "to_gate_compress": linear(HEADS * D, H),
                 "to_out": linear(H, HEADS * D, input_gsf=64.0),  # attention averages random values, so its output is small
                 "fc_in": linear(2 * FFN, H), "fc_out": linear(H, FFN)},
        norm1=weight(H), norm2=weight(H), norm_q=weight(D), norm_k=weight(D),
        x=(randn(rows, H) * valid[:, None]).to(torch.bfloat16),
        adaln_table=F.pad(0.1 * randn(T, 6 * H), (0, 0, 0, 1)).to(torch.bfloat16),
        adaln_index=torch.where(valid, torch.randint(0, T, (rows,), device="cuda", generator=gen), T).to(torch.int32),
        rope_cos=(cos * valid[:, None]).to(torch.bfloat16), rope_sin=(sin * valid[:, None]).to(torch.bfloat16),
        tile_sizes=sizes, prefix=prefix, video_spans=video_spans, sparsity=sparsity)


def repack_fc1(fc1: Nvfp4Linear):
    """Reorder fc_in's rows so each 128-row tile is 64 value | 64 gate rows, as GemmFc1 reads them"""
    idx = torch.arange(FFN, device=fc1.packed.device).view(-1, 64)
    perm = torch.stack([idx, FFN + idx], dim=1).reshape(-1)
    tiles, chunks = 2 * FFN // TILE, H // 64
    # scale of (row, 16-col group j of a chunk) is byte (row % 32) * 16 + (row / 32) * 4 + j of the chunk's 512
    rows = fc1.scales.view(tiles, chunks, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(2 * FFN, chunks, 4)[perm]
    scales = rows.view(tiles, 4, 32, chunks, 4).permute(0, 3, 2, 1, 4).reshape(-1, 512)
    return fc1.packed[perm], scales


def block_params(model: DitBlockModel) -> DitBlockParams:
    lin = model.linears
    qkv = [lin[n] for n in ("to_q", "to_k", "to_v", "to_gate_compress")]
    assert len({l.input_gsf for l in qkv}) == 1, "q, k, v and gate read one quantized input, so they need one input_gsf"
    alpha = lambda l: 1.0 / (l.input_gsf * l.gsf)
    flags, spans = VsaSelect.spans_for(model.tile_sizes.numel(), model.prefix, model.video_spans,
                                       (model.sparsity,) * len(model.video_spans), model.sparsity, True)
    return DitBlockParams(
        gsf_qkv=qkv[0].input_gsf, alpha_qkv=tuple(alpha(l) for l in qkv),
        gsf_out=lin["to_out"].input_gsf, alpha_out=alpha(lin["to_out"]),
        gsf_fc1=lin["fc_in"].input_gsf, alpha_fc1=alpha(lin["fc_in"]),
        gsf_fc2=lin["fc_out"].input_gsf, alpha_fc2=alpha(lin["fc_out"]),
        vsa_flags=flags, vsa_spans=spans, vsa_prefix=model.prefix)


def block_weights(model: DitBlockModel) -> dict[str, Tensor]:
    """The globals that differ per layer"""
    lin = model.linears
    qkv = [lin[n] for n in ("to_q", "to_k", "to_v", "to_gate_compress")]
    w_fc1_packed, w_fc1_scales = repack_fc1(lin["fc_in"])
    return dict(
        norm_weight_vec=torch.stack([model.norm1, model.norm2]), adaln_table=model.adaln_table,
        q_norm_weight=model.norm_q, k_norm_weight=model.norm_k,
        w_packed=torch.cat([l.packed for l in qkv]), w_scales=torch.cat([l.scales for l in qkv]),
        w_out_packed=lin["to_out"].packed, w_out_scales=lin["to_out"].scales,
        w_fc1_packed=w_fc1_packed, w_fc1_scales=w_fc1_scales,
        w_fc2_packed=lin["fc_out"].packed, w_fc2_scales=lin["fc_out"].scales)


class DitBlock(ScheduleBuilder):
    FUSED = GemmQkv.FUSE_POOL_QUANT | GemmQkv.SKIP_QKV_STORE  # 0: separate pool and quant ops
    @classmethod
    def make_globals(cls, model: DitBlockModel) -> DitBlockGlobals:
        rows, tiles = model.x.shape[0], model.tile_sizes.numel()
        blocks = rows // TILE
        zeros = lambda *shape, dtype=torch.uint8: torch.zeros(shape, dtype=dtype, device=model.x.device)
        bf16, f32_t, i32 = torch.bfloat16, torch.float32, torch.int32
        q_fp4, k_fp4, v_fp4 = zeros(HEADS, rows, D // 2), zeros(HEADS, rows, D // 2), zeros(HEADS, D, rows // 2)
        q_sf, k_sf, v_sf = zeros(HEADS, rows, D // 16), zeros(HEADS, rows, D // 16), zeros(HEADS, D, rows // 16)
        tile_sizes = F.pad(model.tile_sizes, (0, 2 * blocks - tiles)).to(i32)

        return DitBlockGlobals(
            device=model.x.device, params=block_params(model),
            # weights and inputs
            **block_weights(model),
            x=model.x.clone(),  # updated in place
            adaln_index=model.adaln_index, rope_cos=model.rope_cos, rope_sin=model.rope_sin,
            tile_sizes=tile_sizes, kv_valid=tile_sizes,
            # intermediates
            packed=zeros(rows, H // 2), scales=zeros(blocks * (H // 64), 512),
            **{name: zeros(rows, HEADS * D, dtype=bf16) for name in ("q", "k", "v", "gate")},
            **{name: zeros(HEADS, tiles, D, dtype=f32_t) for name in ("q_pooled", "k_pooled", "v_pooled")},
            q_fp4=q_fp4, q_sf=q_sf, k_fp4=k_fp4, k_sf=k_sf, v_fp4=v_fp4, v_sf=v_sf,
            attn_q=q_fp4, attn_q_scales=q_sf.view(-1, 512), attn_k=k_fp4, attn_k_scales=k_sf.view(-1, 512),
            attn_vt=v_fp4, attn_vt_scales=v_sf.view(-1, 512),
            q2k_idx=zeros(HEADS, blocks, blocks, dtype=i32), q2k_num=zeros(HEADS, blocks, dtype=i32),
            q2k_quad=zeros(HEADS, blocks, blocks), vsa_scores=zeros(HEADS, tiles, tiles, dtype=f32_t),
            vsa_coarse=zeros(HEADS, tiles, D, dtype=f32_t),
            attn_out=zeros(HEADS, rows, D, dtype=bf16),
            o_packed=zeros(rows, HEADS * D // 2), o_scales=zeros(blocks * (HEADS * D // 64), 512),
            ffn_packed=zeros(rows, FFN // 2), ffn_scales=zeros(blocks * (FFN // 64), 512))

    @classmethod
    def make_dag(cls, globs: DitBlockGlobals, stop_after_op: str | None = None, layer_limit: int | None = None):
        """Nodes in dependency order, so "rr" and "wave" queues cannot deadlock.
        stop_after_op: name of the last stage to run, e.g. "qkv" """
        assert layer_limit is None, "one block only"
        p = globs.params
        rows, tiles = globs.x.shape[0], globs.k_pooled.shape[1]
        assert rows % TILE == 0 and (tiles + 1) // 2 == rows // TILE, f"{rows} rows do not hold {tiles} tiles"
        blocks = range(rows // TILE)
        groups = range(0, HEADS, HEAD_GROUP)

        # (stage, [(instruction, slot it waits on, slot it signals)])
        if cls.FUSED:  # the QKV epilogue pools and quantizes, so select and attention wait on QKV per head group
            hq = lambda c: ("hq", c % HEADS // HEAD_GROUP)
            front = [
                ("norm1", [(NormModQuant(r, 0, H, f32_bits(p.gsf_qkv), 0), None, ("norm1", r)) for r in blocks]),
                ("qkv", [(GemmQkv(r, c, f32_bits(p.alpha_qkv[c // HEADS]), cls.FUSED), ("norm1", r), hq(c))
                         for r in blocks for c in range(4 * HEADS)]),
                ("select", [(VsaSelect(h, b, p.vsa_flags | VsaSelect.SCORES, p.vsa_prefix, p.vsa_spans),
                             ("hq", h // HEAD_GROUP), ("ready", h // HEAD_GROUP))
                            for h in range(HEADS) for b in blocks[::SELECT_BLOCKS]]),
            ]
        else:
            front = [
                ("norm1", [(NormModQuant(r, 0, H, f32_bits(p.gsf_qkv), 0), None, ("norm1", r)) for r in blocks]),
                ("qkv", [(GemmQkv(r, c, f32_bits(p.alpha_qkv[c // HEADS])), ("norm1", r), ("qkv", r))
                         for r in blocks for c in range(4 * HEADS)]),
                ("pool", [(VsaPool(t, h, HEAD_GROUP, QKV), ("qkv", t // 2), ("pool", h // HEAD_GROUP))
                          for t in range(tiles) for h in groups]),
                # attention needs both the fp4 q / k / v and the block lists of its head, so quant and select signal one slot
                ("quant", [(AttnQuant(r, h, HEAD_GROUP, QKV), ("qkv", r), ("ready", h // HEAD_GROUP))
                           for r in blocks for h in groups]),
                ("select", [(VsaSelect(h, b, p.vsa_flags | VsaSelect.SCORES, p.vsa_prefix, p.vsa_spans),
                             ("pool", h // HEAD_GROUP), ("ready", h // HEAD_GROUP))
                            for h in range(HEADS) for b in blocks[::SELECT_BLOCKS]]),
            ]
        stages = front + [
            ("sparse", [(AttnSparse(h, r, f32_bits(SCALE_LOG2), 1), ("ready", h // HEAD_GROUP), ("sparse", r))
                        for h in range(HEADS) for r in blocks]),
            ("gate", [(AttnGate(r, h, f32_bits(p.gsf_out)), ("sparse", r), ("gate", r))
                      for h in range(HEADS) for r in blocks]),
            ("out", [(GemmOut(r, c, f32_bits(p.alpha_out), 2 * H), ("gate", r), ("out", r))
                     for r in blocks for c in range(H // TILE)]),
            # overwrites packed / scales of norm1: safe, "out" comes after every QKV instruction
            ("norm2", [(NormModQuant(r, 3 * H, 4 * H, f32_bits(p.gsf_fc1), 1), ("out", r), ("norm2", r)) for r in blocks]),
            ("fc1", [(GemmFc1(r, c, f32_bits(p.alpha_fc1), f32_bits(p.gsf_fc2)), ("norm2", r), ("fc1", r))
                     for r in blocks for c in range(2 * FFN // TILE)]),
            ("fc2", [(GemmFc2(r, c, f32_bits(p.alpha_fc2), 5 * H), ("fc1", r), ("block",))  # the next layer's norm1 waits for the whole block
                     for r in blocks for c in range(H // TILE)]),
        ]
        names = [name for name, _ in stages]
        assert stop_after_op is None or stop_after_op in names, f"stop_after_op must be one of {names}"

        nodes, producers = [], {None: []}  # producers dict slot : nodes signalling slot
        for name, instructions in stages:
            stage_nodes = []
            for ins, wait, signal in instructions:
                ins.wait, ins.signal = wait, signal
                node = DAG_Node(ins, producers[wait])
                producers.setdefault(signal, []).append(node)
                stage_nodes.append(node)
            nodes += stage_nodes
            if name == stop_after_op:
                break
        return nodes, DAG_Node(NoOp(), stage_nodes)


def build_layers(models: list[DitBlockModel], timings: bool = True) -> DitBlockGlobals:
    """One launch that runs len(models) blocks in a row on models[0]'s inputs.
    Builds the instructions of one block, then copies them per layer and overwrites what differs"""
    schedule = DitBlock.build(models[0])
    g = schedule.globs
    params, weights = [block_params(m) for m in models], [block_weights(m) for m in models]
    for name in list(weights[0]):
        setattr(g, name, torch.stack([w.pop(name) for w in weights]))  # pop: 50 layers are 12 GB, so free each copy here
    g.norm_weight_vec = g.norm_weight_vec.flatten(0, 1)  # [2 * layers, 5376]

    tensorize_instructions(g, assign_to_sms("rr", schedule=schedule))
    base, slots = g.instructions, g.barriers.numel() - 1  # [SMs, instructions, 32], barrier slots of one block
    signal, wait, count = SIGNAL_SLOT_WORD, SIGNAL_SLOT_WORD + 1, SIGNAL_SLOT_WORD + 2
    is_op = lambda ins: base[..., 0] == ins.opcode()
    norm1, norm2 = is_op(NormModQuant) & (base[..., 5] == 0), is_op(NormModQuant) & (base[..., 5] == 1)
    qkv, fc2 = is_op(GemmQkv), is_op(GemmFc2)
    block_slot, block_count = base[fc2][0, signal].item(), int(fc2.sum())

    layers = []
    for l, p in enumerate(params):
        assert (p.vsa_flags, p.vsa_spans, p.vsa_prefix) == (params[0].vsa_flags, params[0].vsa_spans, params[0].vsa_prefix)
        ins = base.clone()
        ins[..., LAYER_WORD] = l
        ins[..., signal] += (base[..., signal] > 0) * l * slots  # every layer has its own slots
        ins[..., wait] += (base[..., count] > 0) * l * slots
        if l > 0:  # layers share the buffers, so wait for all of the layer before
            ins[..., wait][norm1] = block_slot + (l - 1) * slots
            ins[..., count][norm1] = block_count
        alpha_qkv = torch.tensor([f32_bits(a) for a in p.alpha_qkv], dtype=torch.int32, device=base.device)
        ins[..., 3][qkv] = alpha_qkv[(base[..., 2][qkv] // HEADS).long()]
        for mask, word, value in ((norm1, 4, p.gsf_qkv), (is_op(AttnGate), 3, p.gsf_out), (is_op(GemmOut), 3, p.alpha_out),
                                  (norm2, 4, p.gsf_fc1), (is_op(GemmFc1), 3, p.alpha_fc1), (is_op(GemmFc1), 4, p.gsf_fc2),
                                  (fc2, 3, p.alpha_fc2)):
            ins[..., word][mask] = f32_bits(value)
        layers.append(ins)
    g.instructions = torch.cat(layers, dim=1)
    g.timings = torch.zeros(g.instructions.shape[0], g.instructions.shape[1] if timings else 1, g.timings.shape[-1],
                            dtype=torch.int32, device=base.device)  # 1 row: record nothing past the first instruction
    g.barriers = torch.zeros(len(models) * slots + 1, dtype=torch.int32, device=base.device)
    return g
