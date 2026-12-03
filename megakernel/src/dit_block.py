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
    GEMM_BN, AttnGate, AttnQuant, AttnSparse, GemmFc1, GemmFc2, GemmOut, GemmQkv, H3Globals, NoOp, NormModQuant, VsaPool,
    VsaSelect, VSA_K, VSA_Q, VSA_V,
)
from scheduler import DAG_Node, ScheduleBuilder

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


class DitBlock(ScheduleBuilder):
    @classmethod
    def make_globals(cls, model: DitBlockModel) -> DitBlockGlobals:
        lin = model.linears
        qkv = [lin[n] for n in ("to_q", "to_k", "to_v", "to_gate_compress")]
        assert len({l.input_gsf for l in qkv}) == 1, "q, k, v and gate read one quantized input, so they need one input_gsf"
        alpha = lambda l: 1.0 / (l.input_gsf * l.gsf)
        rows, tiles = model.x.shape[0], model.tile_sizes.numel()
        blocks = rows // TILE
        flags, spans = VsaSelect.spans_for(tiles, model.prefix, model.video_spans,
                                           (model.sparsity,) * len(model.video_spans), model.sparsity, True)
        params = DitBlockParams(
            gsf_qkv=qkv[0].input_gsf, alpha_qkv=tuple(alpha(l) for l in qkv),
            gsf_out=lin["to_out"].input_gsf, alpha_out=alpha(lin["to_out"]),
            gsf_fc1=lin["fc_in"].input_gsf, alpha_fc1=alpha(lin["fc_in"]),
            gsf_fc2=lin["fc_out"].input_gsf, alpha_fc2=alpha(lin["fc_out"]),
            vsa_flags=flags, vsa_spans=spans, vsa_prefix=model.prefix)

        zeros = lambda *shape, dtype=torch.uint8: torch.zeros(shape, dtype=dtype, device=model.x.device)
        bf16, f32_t, i32 = torch.bfloat16, torch.float32, torch.int32
        row_map, tile_rows = compact_rows(model.tile_sizes, rows)
        crows = -(-row_map.numel() // TILE) * TILE  # compact rows, a whole number of tiles
        pad_index = model.adaln_table.shape[0] - 1  # the all-zero table row of the pad tokens
        w_fc1_packed, w_fc1_scales = repack_fc1(lin["fc_in"])
        q_fp4, k_fp4, v_fp4 = zeros(HEADS, rows, D // 2), zeros(HEADS, rows, D // 2), zeros(HEADS, D, rows // 2)
        q_sf, k_sf, v_sf = zeros(HEADS, rows, D // 16), zeros(HEADS, rows, D // 16), zeros(HEADS, D, rows // 16)
        tile_sizes = F.pad(model.tile_sizes, (0, 2 * blocks - tiles)).to(i32)

        return DitBlockGlobals(
            device=model.x.device, params=params,
            # weights and inputs
            x=to_compact(model.x, row_map),  # compact, updated in place
            norm_weight_vec=torch.stack([model.norm1, model.norm2]),
            adaln_table=model.adaln_table, adaln_index=to_compact(model.adaln_index, row_map, pad_index),
            row_map=row_map, tile_rows=tile_rows,
            w_packed=torch.cat([l.packed for l in qkv]), w_scales=torch.cat([l.scales for l in qkv]),
            q_norm_weight=model.norm_q, k_norm_weight=model.norm_k,
            rope_cos=to_compact(model.rope_cos, row_map), rope_sin=to_compact(model.rope_sin, row_map),
            w_out_packed=lin["to_out"].packed, w_out_scales=lin["to_out"].scales,
            w_fc1_packed=w_fc1_packed, w_fc1_scales=w_fc1_scales,
            w_fc2_packed=lin["fc_out"].packed, w_fc2_scales=lin["fc_out"].scales,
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
            attn_out=zeros(HEADS, rows, D, dtype=bf16),
            o_packed=zeros(crows, HEADS * D // 2), o_scales=zeros(crows // TILE * (HEADS * D // 64), 512),
            ffn_packed=zeros(crows, FFN // 2), ffn_scales=zeros(crows // TILE * (FFN // 64), 512))

    @classmethod
    def make_dag(cls, globs: DitBlockGlobals, stop_after_op: str | None = None, layer_limit: int | None = None):
        """Nodes in dependency order, so "rr" and "wave" queues cannot deadlock.
        stop_after_op: name of the last stage to run, e.g. "qkv" """
        assert layer_limit is None, "one block only"
        p = globs.params
        rows, tiles = globs.q.shape[0], globs.k_pooled.shape[1]
        assert rows % TILE == 0 and (tiles + 1) // 2 == rows // TILE, f"{rows} rows do not hold {tiles} tiles"
        blocks = range(rows // TILE)  # 128-row blocks in tile order
        ctiles = range(globs.x.shape[0] // TILE)  # 128-row tiles of compact rows
        groups = range(0, HEADS, HEAD_GROUP)

        # compact row of the first token of each VSA tile; a tile (<= 64 rows) or a block (<= 128) spans <= 2 compact tiles
        start = [0]
        for n in globs.tile_sizes[:tiles].tolist():
            start.append(start[-1] + n)
        first_ctile = lambda lo: lo // TILE
        block_ctiles = lambda r: sorted({start[2 * r] // TILE, (start[min(2 * r + 2, tiles)] - 1) // TILE})
        # QKV of compact tile c signals ("qkv", c) and ("qkv", c - 1), so slot ("qkv", c) covers compact tiles c and c + 1
        qkv_signal = lambda c: [("qkv", c), ("qkv", c - 1)] if c else ("qkv", c)
        gate_signal = lambda r: [("gate", c) for c in block_ctiles(r)] if len(block_ctiles(r)) > 1 else ("gate", block_ctiles(r)[0])

        # (stage, [(instruction, slot it waits on, slot it signals)])
        stages = [
            ("norm1", [(NormModQuant(c, 0, H, f32_bits(p.gsf_qkv), 0), None, ("norm1", c)) for c in ctiles]),
            ("qkv", [(GemmQkv(c, n, f32_bits(p.alpha_qkv[n * GEMM_BN // (HEADS * D)]), 1), ("norm1", c), qkv_signal(c))
                     for c in ctiles for n in range(4 * HEADS * D // GEMM_BN)]),
            ("pool", [(VsaPool(t, h, HEAD_GROUP, QKV), ("qkv", first_ctile(start[t])), ("pool", h // HEAD_GROUP))
                      for t in range(tiles) for h in groups]),
            # attention needs both the fp4 q / k / v and the block lists of its head, so quant and select signal one slot
            ("quant", [(AttnQuant(r, h, HEAD_GROUP, QKV), ("qkv", block_ctiles(r)[0]), ("ready", h // HEAD_GROUP))
                       for r in blocks for h in groups]),
            ("select", [(VsaSelect(h, b, p.vsa_flags | VsaSelect.SCORES, p.vsa_prefix, p.vsa_spans),
                         ("pool", h // HEAD_GROUP), ("ready", h // HEAD_GROUP))
                        for h in range(HEADS) for b in blocks[::SELECT_BLOCKS]]),
            ("sparse", [(AttnSparse(h, r, f32_bits(SCALE_LOG2), 1), ("ready", h // HEAD_GROUP), ("sparse", r))
                        for h in range(HEADS) for r in blocks]),
            ("gate", [(AttnGate(r, h, f32_bits(p.gsf_out), 1), ("sparse", r), gate_signal(r))
                      for h in range(HEADS) for r in blocks]),
            ("out", [(GemmOut(c, n, f32_bits(p.alpha_out), 2 * H), ("gate", c), ("out", c))
                     for c in ctiles for n in range(H // GEMM_BN)]),
            # overwrites packed / scales of norm1: safe, "out" comes after every QKV instruction
            ("norm2", [(NormModQuant(c, 3 * H, 4 * H, f32_bits(p.gsf_fc1), 1), ("out", c), ("norm2", c)) for c in ctiles]),
            ("fc1", [(GemmFc1(c, n, f32_bits(p.alpha_fc1), f32_bits(p.gsf_fc2)), ("norm2", c), ("fc1", c))
                     for c in ctiles for n in range(2 * FFN // GEMM_BN)]),
            ("fc2", [(GemmFc2(c, n, f32_bits(p.alpha_fc2), 5 * H), ("fc1", c), ("fc2", c))
                     for c in ctiles for n in range(H // GEMM_BN)]),
        ]
        names = [name for name, _ in stages]
        assert stop_after_op is None or stop_after_op in names, f"stop_after_op must be one of {names}"

        nodes, producers = [], {None: []}  # producers dict slot : nodes signalling slot
        for name, instructions in stages:
            stage_nodes = []
            for ins, wait, signal in instructions:
                ins.wait, ins.signal = wait, signal
                node = DAG_Node(ins, producers[wait])
                for slot in (signal if isinstance(signal, list) else [signal]):
                    producers.setdefault(slot, []).append(node)
                stage_nodes.append(node)
            nodes += stage_nodes
            if name == stop_after_op:
                break
        return nodes, DAG_Node(NoOp(), stage_nodes)
