"""Instruction DAG of one H3 DiT block, on one set of H3Globals buffers.

Every row is in tile order: x has 128 * blocks rows, 64 per VSA tile, pad rows included.
"""

import struct
from dataclasses import dataclass

from instructions import (
    AttnGate, AttnQuant, AttnSparse, GemmFc1, GemmFc2, GemmOut, GemmQkv, H3Globals, NoOp, NormModQuant, VsaPool,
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


class DitBlock(ScheduleBuilder):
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
        stages = [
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
            ("fc2", [(GemmFc2(r, c, f32_bits(p.alpha_fc2), 5 * H), ("fc1", r), ("fc2", r))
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
