"""Instruction DAG of one H3 DiT block, on one set of H3Globals buffers.

Attention runs on rows in tile order (128 * blocks rows, 64 per VSA tile, pad rows included). The residual stream x and
the linears run on compact rows: the real tokens in tile order with the pad rows left out, padded with zero rows to a
whole 128-row tile. GEMM_QKV scatters its rows into tile order (row_map), ATTN_GATE gathers them back (tile_rows).
"""

import struct
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from instructions import (
    GEMM_BN, VSA_POOL, AttnGate, AttnQuant, AttnSparse, GemmFc1, GemmFc2, GemmOut, GemmQkv, H3Globals, NoOp, NormModQuant,
    VsaSelect, VSA_K, VSA_Q, VSA_V,
)
from scheduler import (
    INTS_PER_INSTRUCTION, LAYER_STEP_WORD, SIGNAL_SLOT2_WORD, SIGNAL_SLOT_WORD, TIMING_SLOTS, WAIT2_SLOT_WORD, DAG_Node,
    ScheduleBuilder,
    assign_slots, assign_to_sms, round_robin_assign_to_sms, serialize_and_pad, set_instructions, set_queues,
    simulate_assign,
    tensorize_instructions,
)

H, HEADS, D, FFN = 5376, 56, 128, 14336  # must match h3.cuh
TILE = 128
HEAD_GROUP = 8  # heads per AttnQuant instruction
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


def compact_rows(tile_sizes: Tensor, rows: int):
    """row_map [S] = tile-order row of each compact row, tile_rows [rows] = compact row of each tile-order row or -1"""
    padded = F.pad(tile_sizes, (0, rows // 64 - tile_sizes.numel()))
    row = torch.arange(rows, device=tile_sizes.device)
    valid = row % 64 < padded[row // 64]
    row_map = row[valid].to(torch.int32)
    tile_rows = torch.full((rows,), -1, dtype=torch.int32, device=tile_sizes.device)
    tile_rows[row_map.long()] = torch.arange(row_map.numel(), dtype=torch.int32, device=tile_sizes.device)
    return row_map, tile_rows


def to_compact(t: Tensor, row_map: Tensor, fill=0):
    """rows of t (tile order) at row_map, then fill rows up to a whole 128-row tile"""
    S = row_map.numel()
    out = torch.full((-(-S // TILE) * TILE, *t.shape[1:]), fill, dtype=t.dtype, device=t.device)
    out[:S] = t[row_map.long()]
    return out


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
    @classmethod
    def make_globals(cls, model: DitBlockModel) -> DitBlockGlobals:
        rows, tiles = model.x.shape[0], model.tile_sizes.numel()
        blocks = rows // TILE

        zeros = lambda *shape, dtype=torch.uint8: torch.zeros(shape, dtype=dtype, device=model.x.device)
        bf16, f32_t, i32 = torch.bfloat16, torch.float32, torch.int32
        row_map, tile_rows = compact_rows(model.tile_sizes, rows)
        crows = -(-row_map.numel() // TILE) * TILE  # compact rows, a whole number of tiles
        pad_index = model.adaln_table.shape[0] - 1  # the all-zero table row of the pad tokens
        q_fp4, k_fp4, v_fp4 = zeros(HEADS, rows, D // 2), zeros(HEADS, rows, D // 2), zeros(HEADS, D, rows // 2)
        q_sf, k_sf, v_sf = zeros(HEADS, rows, D // 16), zeros(HEADS, rows, D // 16), zeros(HEADS, D, rows // 16)
        tile_sizes = F.pad(model.tile_sizes, (0, 2 * blocks - tiles)).to(i32)

        return DitBlockGlobals(
            device=model.x.device, params=block_params(model),
            # weights and inputs
            **block_weights(model),
            x=to_compact(model.x, row_map),  # compact, updated in place
            adaln_index=to_compact(model.adaln_index, row_map, pad_index),
            row_map=row_map, tile_rows=tile_rows,
            rope_cos=to_compact(model.rope_cos, row_map), rope_sin=to_compact(model.rope_sin, row_map),
            tile_sizes=tile_sizes, kv_valid=tile_sizes,
            # intermediates
            packed=zeros(crows, H // 2), scales=zeros(crows // TILE * (H // 64), 512),
            **{name: zeros(rows, HEADS * D, dtype=bf16) for name in ("q", "k", "v", "gate")},
            **{name: zeros(HEADS, tiles, D, dtype=f32_t) for name in ("q_pooled", "k_pooled", "v_pooled")},
            q_fp4=q_fp4, q_sf=q_sf, k_fp4=k_fp4, k_sf=k_sf, v_fp4=v_fp4, v_sf=v_sf,
            attn_q=q_fp4, attn_q_scales=q_sf.view(-1, 512), attn_k=k_fp4, attn_k_scales=k_sf.view(-1, 512),
            attn_vt=v_fp4, attn_vt_scales=v_sf.view(-1, 512),
            q2k_idx=zeros(HEADS, blocks, blocks, dtype=i32), q2k_num=zeros(HEADS, blocks, dtype=i32),
            q2k_quad=zeros(HEADS, blocks, blocks), vsa_scores=zeros(HEADS, tiles, tiles, dtype=f32_t),
            vsa_coarse=zeros(HEADS, tiles, D, dtype=f32_t),
            attn_out=zeros(HEADS, rows, D, dtype=bf16),
            o_packed=zeros(crows, HEADS * D // 2), o_scales=zeros(crows // TILE * (HEADS * D // 64), 512),
            ffn_packed=zeros(crows, FFN // 2), ffn_scales=zeros(crows // TILE * (FFN // 64), 512))

    @classmethod
    def make_dag(cls, globs: DitBlockGlobals, stop_after_op: str | None = None, layer_limit: int | None = None,
                 overlap: bool = True, layered: bool = False, serial: bool = False):
        """nodes in dependency order; overlap: waits per head group and per row instead of whole stages;
        layered: the first instructions also wait on the block before (build_layers)"""
        assert layer_limit is None, "one block only"
        p = globs.params
        rows, tiles = globs.q.shape[0], globs.k_pooled.shape[1]
        assert rows % TILE == 0 and (tiles + 1) // 2 == rows // TILE, f"{rows} rows do not hold {tiles} tiles"
        blocks = range(rows // TILE)  # 128-row blocks in tile order
        ctiles = range(globs.x.shape[0] // TILE)  # 128-row tiles of compact rows
        groups = range(HEADS // HEAD_GROUP)
        qkv_cols = 4 * HEADS * D // GEMM_BN  # 112 column tiles: q, k, v, gate sections of 28
        group_cols = lambda g: [s * HEADS * D // GEMM_BN + g * HEAD_GROUP * D // GEMM_BN + j
                                for s in range(4) for j in range(HEAD_GROUP * D // GEMM_BN)]  # 16 tiles: 4 per section

        # compact row of the first token of each VSA tile; a tile (<= 64 rows) or a block (<= 128) spans <= 2 compact tiles
        start = [0]
        for n in globs.tile_sizes[:tiles].tolist():
            start.append(start[-1] + n)
        block_ctiles = lambda r: sorted({start[2 * r] // TILE, (start[min(2 * r + 2, tiles)] - 1) // TILE})
        # QKV of compact tile c signals slots c and c - 1, so slot c covers compact tiles c and c + 1
        one = lambda names: names[0] if len(names) == 1 else names
        gate_signal = lambda r: one([("gate", c) for c in block_ctiles(r)])
        # key tiles a query block reads, the schedule's cost of its AttnSparse: prefix rows stay dense (VsaSelect)
        sel = p.vsa_prefix * bool(p.vsa_flags & VsaSelect.EXEMPT) + sum(p.vsa_spans[2::3])
        keys = lambda r: tiles if p.vsa_flags & VsaSelect.DENSE or 2 * r < p.vsa_prefix else min(sel, tiles)
        prev_fc2 = lambda c: None if not layered else ("prev_fc2", c) if overlap else ("prev_block",)  # block before

        if overlap:
            qkv = [(GemmQkv(c, n, f32_bits(p.alpha_qkv[n * GEMM_BN // (HEADS * D)]), 1), ("norm1", c),
                    one([("qkv", c, g)] + ([("qkv", c - 1, g)] if c else [])))
                   for g in groups for c in ctiles for n in group_cols(g)]
            quant = [(AttnQuant(r, g * HEAD_GROUP, HEAD_GROUP, QKV | VSA_POOL), ("qkv", block_ctiles(r)[0], g),
                      [("pool", g), ("ready", g)]) for g in groups for r in blocks]
            # rows in order within a head group, so the out projection of the first rows starts early
            sparse = [(AttnSparse(h, r, f32_bits(SCALE_LOG2), keys(r)), ("ready", h // HEAD_GROUP),
                       [("sparse", r, h // HEAD_GROUP), ("sparse_all",)])
                      for g in groups for r in blocks for h in range(g * HEAD_GROUP, (g + 1) * HEAD_GROUP)]
            gate = [(AttnGate(r, h, f32_bits(p.gsf_out), 1), ("sparse", r, h // HEAD_GROUP), gate_signal(r))
                    for g in groups for r in blocks for h in range(g * HEAD_GROUP, (g + 1) * HEAD_GROUP)]
        else:
            qkv = [(GemmQkv(c, n, f32_bits(p.alpha_qkv[n * GEMM_BN // (HEADS * D)]), 1), ("norm1", c),
                    one([("qkv", c)] + ([("qkv", c - 1)] if c else [])))
                   for c in ctiles for n in range(qkv_cols)]
            quant = [(AttnQuant(r, g * HEAD_GROUP, HEAD_GROUP, QKV | VSA_POOL), ("qkv", block_ctiles(r)[0]),
                      [("pool", g), ("ready", g)]) for r in blocks for g in groups]
            sparse = [(AttnSparse(h, r, f32_bits(SCALE_LOG2), keys(r)), ("ready", h // HEAD_GROUP),
                       [("sparse", r), ("sparse_all",)]) for h in range(HEADS) for r in blocks]
            gate = [(AttnGate(r, h, f32_bits(p.gsf_out), 1), ("sparse", r), gate_signal(r))
                    for h in range(HEADS) for r in blocks]

        # (stage, [(instruction, slot it waits on, slot it signals)])
        stages = [
            ("norm1", [(NormModQuant(c, 0, H, f32_bits(p.gsf_qkv), 0), prev_fc2(c), ("norm1", c)) for c in ctiles]),
            ("qkv", qkv),
            # quant also writes the tile means (VsaPool's work) from the same chunks, so q / k / v are read once
            # attention needs both the fp4 q / k / v and the block lists of its head, so quant and select signal one slot
            ("quant", quant),
            ("select", [(VsaSelect(h, b, p.vsa_flags | VsaSelect.SCORES, p.vsa_prefix, p.vsa_spans),
                         ("pool", h // HEAD_GROUP), ("ready", h // HEAD_GROUP))
                        for h in range(HEADS) for b in blocks[::SELECT_BLOCKS]]),
            ("sparse", sparse),
            ("gate", gate),
            ("out", [(GemmOut(c, n, f32_bits(p.alpha_out), 2 * H), ("gate", c), ("out", c))
                     for c in ctiles for n in range(H // GEMM_BN)]),
            # overwrites packed / scales of norm1: safe, "out" comes after every QKV instruction
            ("norm2", [(NormModQuant(c, 3 * H, 4 * H, f32_bits(p.gsf_fc1), 1), ("out", c), ("norm2", c)) for c in ctiles]),
            ("fc1", [(GemmFc1(c, n, f32_bits(p.alpha_fc1), f32_bits(p.gsf_fc2)), ("norm2", c), ("fc1", c))
                     for c in ctiles for n in range(2 * FFN // GEMM_BN)]),
            ("fc2", [(GemmFc2(c, n, f32_bits(p.alpha_fc2), 5 * H), ("fc1", c), [("fc2", c), ("block",)])
                     for c in ctiles for n in range(H // GEMM_BN)]),
        ]
        names = [name for name, _ in stages]
        if serial:  # every op waits for the whole op before it, on all SMs: no overlap between ops
            keep = {"sparse": [("sparse_all",)], "fc2": None}  # slots build_layers looks up; fc2's ("block",) ends the op
            stages = [(name, [(ins, ("op", names[i - 1]) if i else ("prev_block",) if layered else None,
                               sig if keep.get(name, 0) is None else [("op", name)] + keep.get(name, []))
                              for ins, _, sig in instructions]) for i, (name, instructions) in enumerate(stages)]
        assert stop_after_op is None or stop_after_op in names, f"stop_after_op must be one of {names}"

        nodes, producers = [], {None: []}  # producers dict slot : nodes signalling slot
        for name, instructions in stages:
            stage_nodes = []
            for ins, wait, signal in instructions:
                ins.wait, ins.signal = wait, signal
                if layered and overlap and name == "quant":  # it overwrites the fp4 q, k, v that the block
                    ins.wait2 = ("prev_sparse",)  # before's attention may still read; norm1 waits per row tile
                node = DAG_Node(ins, producers.get(wait, []))
                for slot in (signal if isinstance(signal, list) else [signal]):
                    producers.setdefault(slot, []).append(node)
                stage_nodes.append(node)
            nodes += stage_nodes
            if name == stop_after_op:
                break
        return nodes, DAG_Node(NoOp(), stage_nodes)


# ms of work per instruction by opcode (h3.cuh), measured on four 832x480 blocks in one launch; only the ratios
# matter to simulate_assign
DIT_COSTS = {3: 0.29, 9: 0.055, 6: 0.109, 7: 0.052, 8: 0.074, 13: 0.008, 10: 0.070, 11: 0.050, 12: 0.131}


def dit_cost(costs: dict | None = None, ref_keys: int = 1):
    """costs: {opcode: ms}, optionally {(ATTN_SPARSE, query block): ms} since the key count differs per row;
    else an AttnSparse costs ATTN_SPARSE's ms scaled by its key tiles (num_blocks) over ref_keys"""
    table = costs or DIT_COSTS

    def cost(ins):
        if isinstance(ins, AttnSparse) and (ins.opcode(), ins.q_block) in table:
            return table[(ins.opcode(), ins.q_block)]
        if isinstance(ins, AttnSparse):
            return table.get(ins.opcode(), 0.0) * ins.num_blocks / ref_keys
        return table.get(ins.opcode(), 0.0)
    return cost


def layer_queues(globs: DitBlockGlobals, mode: str = "sim", overlap: bool = True, costs: dict | None = None):
    """SM queues of block 0 and of a later block, block 0's instructions and where each simulation ended;
    mode "sim": simulate_assign, the later block starting from block 0's end; "rr": round robin"""
    serial = mode == "serial"  # round robin, each op waiting for the whole op before it
    first = [n.instruction for n in DitBlock.make_dag(globs, overlap=overlap, serial=serial)[0]]
    later = [n.instruction for n in DitBlock.make_dag(globs, overlap=overlap, layered=True, serial=serial)[0]]
    sms = globs.sm_count()
    if mode in ("rr", "serial"):
        return round_robin_assign_to_sms(first, sms), round_robin_assign_to_sms(later, sms), first, (None, None)
    cost = dit_cost(costs, min(i.num_blocks for i in first if isinstance(i, AttnSparse)))  # rows that are not dense cost DIT_COSTS[8]
    q0, end = simulate_assign(first, sms, cost)
    prev = {("prev_block",): end.slot_time[("block",)], ("prev_sparse",): end.slot_time[("sparse_all",)],
            **{("prev_fc2", name[1]): t for name, t in end.slot_time.items() if name[0] == "fc2"}}
    q1, end1 = simulate_assign(later, sms, cost, start=end, slot_ready=prev)
    return q0, q1, first, (end, end1)


def _serialize(queues, slots: dict, counts: dict, device) -> list[torch.Tensor]:
    """each SM's queue as an [n, 32] int32 tensor, not padded"""
    return [torch.tensor([serialize_and_pad(ins, slots, counts) for ins in q] or [[0] * INTS_PER_INSTRUCTION], dtype=torch.int32,
                         device=device)[:len(q)] for q in queues]


def build_layers(models: list[DitBlockModel], timings: bool = True, mode: str = "sim", overlap: bool = True,
                 costs: dict | None = None, steps: int = 1, head=None, step=None) -> DitBlockGlobals:
    """one launch of steps x len(models) blocks on models[0]'s inputs: block 0's queues, then a later block's queues
    copied per layer with its own slots, step, block and scalars; head(g, c): DIT_HEAD of compact row tile c, run
    after every step but the last (pipeline.append_decoder adds the last step's); step(g, s, c): DIT_STEP of tile c
    at the start of step s, which needs head"""
    g = DitBlock.make_globals(models[0])
    params, weights = [block_params(m) for m in models], [block_weights(m) for m in models]
    for name in list(weights[0]):
        setattr(g, name, torch.stack([w.pop(name) for w in weights]))  # pop: 50 layers are 12 GB, so free each copy here
    g.norm_weight_vec = g.norm_weight_vec.flatten(0, 1)  # [2 * layers, 5376]

    q0, q1, first, ends = layer_queues(g, mode, overlap, costs)
    slots, counts = assign_slots(first)
    nslots = len(slots)
    # a later block's waits on the block before: that block's slot id minus one block of slots, added back per layer
    for prev, own in ((("prev_block",), ("block",)), (("prev_sparse",), ("sparse_all",))):
        slots[prev], counts[prev] = slots[own] - nslots, counts[own]
    for name in [name for name in slots if name[0] == "fc2"]:
        slots[("prev_fc2", name[1])], counts[("prev_fc2", name[1])] = slots[name] - nslots, counts[name]
    dev = g.device
    rows0, rows1 = _serialize(q0, slots, counts, dev), _serialize(q1, slots, counts, dev)

    first_rows, later_rows = torch.cat(rows0), torch.cat(rows1)  # SM after SM
    B, L = len(models), steps * len(models)
    # before step st's blocks, per row tile c, round robin over SMs: step st - 1's head of c once its FC2 of that
    # step's last block is done, then DIT_STEP(st, c) after it on the same SM; step 0 has only its DIT_STEPs
    sms, heads, dsteps = len(q0), steps - 1 if head is not None else 0, steps if step is not None else 0
    assert step is None or heads == steps - 1, "DIT_STEP reads the head of the step before"
    ctiles = sorted(name[1] for name in slots if name[0] == "fc2")
    n = len(ctiles)
    head_base = L * nslots  # the heads' slots come after every layer's, then the DIT_STEPs'
    step_base = head_base + heads * n
    bslots, bcounts = {}, {}
    for st in range(steps):
        for i, c in enumerate(ctiles):
            bslots[("fc2", st, c)] = ((st + 1) * B - 1) * nslots + slots[("fc2", c)]
            bcounts[("fc2", st, c)] = counts[("fc2", c)]
            bslots[("head", st, c)], bcounts[("head", st, c)] = head_base + 1 + st * n + i, 1
            bslots[("dstep", st, c)], bcounts[("dstep", st, c)] = step_base + 1 + st * n + i, 1
    before, norm1_wait = [], []  # per step: each SM's rows that run before its blocks, the slot of tile 0 norm1 waits on
    for st in range(steps):
        queues = [[] for _ in range(sms)]
        for i, c in enumerate(ctiles):
            if 0 < st <= heads:
                ins = head(g, c)
                ins.wait, ins.signal, ins.step = ("fc2", st - 1, c), ("head", st - 1, c), st - 1
                queues[i % sms].append(ins)
            if st < dsteps:
                ins = step(g, st, c)
                ins.wait, ins.signal, ins.step = ("head", st - 1, c) if st > 0 else None, ("dstep", st, c), st
                queues[i % sms].append(ins)
        if not any(queues):
            before.append(None)
            norm1_wait.append(None)
            continue
        before.append(_serialize(queues, bslots, bcounts, dev))
        norm1_wait.append(step_base + 1 + st * n if st < dsteps else head_base + 1 + (st - 1) * n)

    # every SM's queue written straight into one table, a layer patched at a time: its part of block 0, then of
    # block 1, ..., each step's heads and DIT_STEPs before the step's blocks
    n0, n1 = [len(q) for q in q0], [len(q) for q in q1]
    off0, off1 = [0], [0]
    for a, b in zip(n0, n1):
        off0.append(off0[-1] + a)
        off1.append(off1[-1] + b)
    lens = [n0[s] + (L - 1) * n1[s] + sum(b[s].shape[0] for b in before if b is not None) for s in range(sms)]
    table = first_rows.new_zeros(sms, max(lens), first_rows.shape[1])
    pos = [0] * sms

    def put(s, rows):
        table[s, pos[s]:pos[s] + rows.shape[0]] = rows
        pos[s] += rows.shape[0]

    ctile_t = torch.tensor(ctiles, dtype=first_rows.dtype, device=dev)
    for l in range(L):
        layer = _patch_layer(first_rows if l == 0 else later_rows, l % B, l * nslots, params[l % B], params[0], l // B)
        rows_before = before[l // B] if l % B == 0 else None
        if rows_before is not None:
            # the step's norm1 of tile c waits on DIT_STEP of c (it writes x), or with no DIT_STEP on the head of c,
            # so the step's first block writes x only after the head read it
            norm1 = (layer[:, 0] == NormModQuant.opcode()) & (layer[:, 5] == 0)
            i = torch.searchsorted(ctile_t, layer[norm1, 1]).to(layer.dtype)
            layer[norm1, WAIT2_SLOT_WORD] = norm1_wait[l // B] + i
            layer[norm1, WAIT2_SLOT_WORD + 1] = 1
        off = off0 if l == 0 else off1
        for s in range(sms):
            if rows_before is not None:
                put(s, rows_before[s])
            put(s, layer[off[s]:off[s + 1]])
    assert pos == lens
    g.layer_slots, g.layer_counts, g.layer_nslots, g.num_layers = slots, counts, nslots, L
    g.layer_lens = (n0, n1)  # per SM: instructions of block 0 and of each later block, for first_layers
    g.layer_end = ends[1] if L > 1 else ends[0]  # simulated end of the last block, None for "rr"
    g.slot_end = step_base + dsteps * n  # appended instructions take their slots after this
    set_instructions(g, table, lens, g.slot_end, timings)
    return g


def first_layers(g, n: int) -> torch.Tensor:
    """build_layers' instructions for the first n blocks, each SM's queue cut after block n - 1"""
    n0, n1 = g.layer_lens
    cut = [a + (n - 1) * b for a, b in zip(n0, n1)]
    out = g.instructions[:, :max(cut)].clone()
    for s, c in enumerate(cut):
        out[s, c:] = 0  # NoOps
    return out


def _patch_layer(base: torch.Tensor, layer: int, shift: int, p: DitBlockParams, p0: DitBlockParams,
                 step: int = 0) -> torch.Tensor:
    """base's instructions for block `layer` of denoising step `step`: its slots (ids + shift), weights, tables and scalars"""
    assert (p.vsa_flags, p.vsa_spans, p.vsa_prefix) == (p0.vsa_flags, p0.vsa_spans, p0.vsa_prefix)
    signal, wait, count = SIGNAL_SLOT_WORD, SIGNAL_SLOT_WORD + 1, SIGNAL_SLOT_WORD + 2
    wait2, count2 = WAIT2_SLOT_WORD, WAIT2_SLOT_WORD + 1
    is_op = lambda ins: base[:, 0] == ins.opcode()
    norm1, norm2 = is_op(NormModQuant) & (base[:, 5] == 0), is_op(NormModQuant) & (base[:, 5] == 1)
    qkv = is_op(GemmQkv)
    ins = base.clone()
    ins[:, LAYER_STEP_WORD] = (step << 16) | layer
    for word, present in ((signal, base[:, signal] > 0), (SIGNAL_SLOT2_WORD, base[:, SIGNAL_SLOT2_WORD] > 0),
                          (wait, base[:, count] > 0), (wait2, base[:, count2] > 0)):
        ins[:, word] += present * shift  # every layer has its own slots
    alpha_qkv = torch.tensor([f32_bits(a) for a in p.alpha_qkv], dtype=torch.int32, device=base.device)
    ins[:, 3][qkv] = alpha_qkv[(base[:, 2][qkv] * GEMM_BN // (HEADS * D)).long()]
    for mask, word, value in ((norm1, 4, p.gsf_qkv), (is_op(AttnGate), 3, p.gsf_out), (is_op(GemmOut), 3, p.alpha_out),
                              (norm2, 4, p.gsf_fc1), (is_op(GemmFc1), 3, p.alpha_fc1), (is_op(GemmFc1), 4, p.gsf_fc2),
                              (is_op(GemmFc2), 3, p.alpha_fc2)):
        ins[:, word][mask] = f32_bits(value)
    return ins
