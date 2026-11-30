"""Python-side instructions for the H3 megakernel.

Ported from Hazy Research's Megakernels (megakernels/instructions.py, MIT).
Each Instruction subclass mirrors one C++ op: opcode() must match the op's
`opcode` constant, and the dataclass fields, in order, become instruction
words 1, 2, ... that the op reads with s.instruction()[1], [2], ...
"""

import math
from dataclasses import dataclass, fields
from typing import Any

import torch
from torch import Tensor


@dataclass
class BaseGlobals:
    """What the scheduler needs to know about the run: the device and the
    instructions/timings tensors it fills in. Op buffers go in subclasses."""

    device: torch.device

    def __post_init__(self):
        self.instructions: Tensor | None = None
        self.timings: Tensor | None = None

    def sm_count(self) -> int:
        return torch.cuda.get_device_properties(self.device).multi_processor_count


# dummy (shape, dtype) for each globals_t tensor a test leaves unset; fixed dims must match h3.cuh
H = 5376
DUMMIES = {
    "input_weights": ((128, H), torch.bfloat16),
    "output_weights": ((128, H), torch.bfloat16),
    "x": ((128, H), torch.bfloat16),
    "norm_weight_vec": ((H,), torch.bfloat16),
    "adaln_table": ((1, 6 * H), torch.bfloat16),
    "adaln_index": ((128,), torch.int32),
    "packed": ((128, H // 2), torch.uint8),
    "scales": ((H // 64, 512), torch.uint8),
    "w_packed": ((128, H // 2), torch.uint8),
    "w_scales": ((H // 64, 512), torch.uint8),
    "gemm_out": ((128, 128), torch.bfloat16),
    "q": ((64, 56 * 128), torch.bfloat16),
    "k": ((64, 56 * 128), torch.bfloat16),
    "v": ((64, 56 * 128), torch.bfloat16),
    "q_pooled": ((56, 1, 128), torch.float32),
    "k_pooled": ((56, 1, 128), torch.float32),
    "v_pooled": ((56, 1, 128), torch.float32),
    "tile_sizes": ((1,), torch.int32),
    "q_fp4": ((56, 128, 64), torch.uint8),
    "q_sf": ((56, 128, 8), torch.uint8),
    "k_fp4": ((56, 128, 64), torch.uint8),
    "k_sf": ((56, 128, 8), torch.uint8),
    "v_fp4": ((56, 128, 64), torch.uint8),
    "v_sf": ((56, 128, 8), torch.uint8),
    "q2k_idx": ((56, 1, 1), torch.int32),
    "q2k_num": ((56, 1), torch.int32),
    "q2k_quad": ((56, 1, 1), torch.uint8),
    "vsa_scores": ((56, 1, 1), torch.float32),
    "counters": ((1,), torch.int32),
    "dec_x": ((128, 2048), torch.float32),
    "dec_norm": ((2, 2048), torch.float32),
    "dec_o": ((1, 128, 32, 64), torch.float16),
    "dec_h": ((128, 8192), torch.float16),
    "dec_a": ((128, 2048), torch.uint8),
    "dec_s": ((128,), torch.float32),
    "dec_a_ffn": ((128, 8192), torch.uint8),
    "dec_s_ffn": ((128,), torch.float32),
    "dec_q": ((2, 128, 32, 64), torch.float16),
    "dec_k": ((2, 128, 32, 64), torch.float16),
    "dec_v": ((2, 128, 32, 64), torch.float16),
    "dec_w": ((128, 2048), torch.uint8),
    "dec_w_ffn": ((128, 8192), torch.uint8),
    "dec_wscale": ((1,), torch.float32),
    "dec_wbias": ((1,), torch.float32),
    "dec_gate": ((2, 2048), torch.float32),
    "dec_cos": ((128, 48), torch.float32),
    "dec_sin": ((128, 48), torch.float32),
}


@dataclass
class H3Globals(BaseGlobals):
    input_weights: Tensor | None = None
    output_weights: Tensor | None = None
    x: Tensor | None = None
    norm_weight_vec: Tensor | None = None
    adaln_table: Tensor | None = None
    adaln_index: Tensor | None = None
    packed: Tensor | None = None
    scales: Tensor | None = None
    w_packed: Tensor | None = None
    w_scales: Tensor | None = None
    gemm_out: Tensor | None = None
    q: Tensor | None = None
    k: Tensor | None = None
    v: Tensor | None = None
    q_pooled: Tensor | None = None
    k_pooled: Tensor | None = None
    v_pooled: Tensor | None = None
    tile_sizes: Tensor | None = None
    q_fp4: Tensor | None = None
    q_sf: Tensor | None = None
    k_fp4: Tensor | None = None
    k_sf: Tensor | None = None
    v_fp4: Tensor | None = None
    v_sf: Tensor | None = None
    q2k_idx: Tensor | None = None
    q2k_num: Tensor | None = None
    q2k_quad: Tensor | None = None
    vsa_scores: Tensor | None = None
    counters: Tensor | None = None
    dec_x: Tensor | None = None
    dec_norm: Tensor | None = None
    dec_o: Tensor | None = None
    dec_h: Tensor | None = None
    dec_a: Tensor | None = None
    dec_s: Tensor | None = None
    dec_a_ffn: Tensor | None = None
    dec_s_ffn: Tensor | None = None
    dec_q: Tensor | None = None
    dec_k: Tensor | None = None
    dec_v: Tensor | None = None
    dec_w: Tensor | None = None
    dec_w_ffn: Tensor | None = None
    dec_wscale: Tensor | None = None
    dec_wbias: Tensor | None = None
    dec_gate: Tensor | None = None
    dec_cos: Tensor | None = None
    dec_sin: Tensor | None = None

    def __post_init__(self):
        super().__post_init__()
        for name, (shape, dtype) in DUMMIES.items():
            if getattr(self, name) is None:
                setattr(self, name, torch.zeros(shape, dtype=dtype, device=self.device))

    def args(self) -> list[Tensor]:
        """mk.h3 arguments in globals_t order; uint8 scales go in as bf16, the sv_bf<256> carrier"""
        tensors = [getattr(self, name) for name in DUMMIES]
        tensors = [t.view(torch.bfloat16) if name.endswith("scales") else t for name, t in zip(DUMMIES, tensors)]
        return [self.instructions, self.timings, *tensors]


DEP_WAIT, DEP_SIGNALS = 26, 4  # must match megakernel/src/h3.cuh


class Instruction:
    wait = (0, 0)  # (counter, count) to reach before running, count 0 for no wait
    signal = ()    # counters to add one to when done

    @classmethod
    def opcode(cls) -> int:
        raise NotImplementedError

    def deps(self, wait=(0, 0), signal=()):
        # cross-sm dependencies in globs.counters, see megakernel/src/deps.cuh
        assert len(signal) <= DEP_SIGNALS
        self.wait, self.signal = tuple(wait), tuple(signal)
        return self

    @classmethod
    def tags(cls) -> dict[str, Any]:
        # used by the "pool" scheduler: {"pool": "memory"} or {"pool": "compute"}
        return {}

    def cost(self, globs: BaseGlobals) -> float:
        # relative runtime estimate, used by the "wave" and "dag" schedulers
        raise NotImplementedError

    def serialize(self) -> list[int]:
        # [opcode, field1, field2, ...]; tuples/lists become [len, *items]
        words = [self.opcode()]
        for field in fields(self):
            attr = getattr(self, field.name)
            if isinstance(attr, int):
                words.append(attr)
            elif isinstance(attr, (tuple, list)):
                words.append(len(attr))
                words.extend(attr)
            elif attr is None:
                words.append(0)
            else:
                raise ValueError(f"Unsupported field type: {attr}")
        if self.wait[1] or self.signal:  # words 26-31, see h3.cuh
            assert len(words) <= DEP_WAIT
            words += [0] * (DEP_WAIT - len(words)) + list(self.wait)
            words += [c + 1 for c in self.signal] + [0] * (DEP_SIGNALS - len(self.signal))
        return words


@dataclass
class NoOp(Instruction):
    @classmethod
    def opcode(cls) -> int:
        return 0

    def cost(self, globs: BaseGlobals) -> float:
        return 0


# ---- H3 ops ---------------------------------------------------------------

OPCODE_ADD_ONE = 2  # must match megakernel/src/h3.cuh


@dataclass
class AddOne(Instruction):
    """AddOneOp in ops/add_one.cuh: output tile = input tile + 1."""

    row_tile: int  # s.instruction()[1]
    col_tile: int  # s.instruction()[2]

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_ADD_ONE

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "memory"}  # one load, trivial math, one store

    def cost(self, globs: BaseGlobals) -> float:
        return 1.0  # every tile is the same size


OPCODE_NORM_MOD_QUANT = 3  # must match megakernel/src/h3.cuh


@dataclass
class NormModQuant(Instruction):
    """NormModQuantOp in ops/norm_mod_quant.cuh
    RMSNorm, AdaLN modulation and NVFP4 quant of one 128-row tile"""

    row_tile: int        # s.instruction()[1]
    shift_off: int       # s.instruction()[2]: column offset of shift in an adaln_table row
    scale_off: int       # s.instruction()[3]: column offset of scale in an adaln_table row
    global_sf_bits: int  # s.instruction()[4]: float32 bits of global_sf, e.g. struct.unpack("i", struct.pack("f", gsf))[0]

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_NORM_MOD_QUANT

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "memory"}

    def cost(self, globs: BaseGlobals) -> float:
        return 1.0


OPCODE_GEMM = 4  # must match megakernel/src/h3.cuh


@dataclass
class Gemm(Instruction):
    """GemmOp: one 128x128 tile of C = A @ B.T, A = packed, B = w_packed (NVFP4)"""

    row_tile: int    # s.instruction()[1]: 128-row tile of A / C
    col_tile: int    # s.instruction()[2]: 128-row tile of B = 128-col tile of C
    alpha_bits: int  # s.instruction()[3]: float32 bits of 1 / (gsf_A * gsf_B)

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_GEMM

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "compute"}

    def cost(self, globs: BaseGlobals) -> float:
        return 1.0


OPCODE_VSA_POOL = 5  # must match megakernel/src/h3.cuh
VSA_Q, VSA_K, VSA_V = 1, 2, 4  # tensor bits of VsaPool


# VsaPoolOp in ops/vsa_pool.cuh: mean of one 64-token tile of q, k or v for a range of heads
@dataclass
class VsaPool(Instruction):
    tile: int     # s.instruction()[1]
    head0: int    # s.instruction()[2]
    heads: int    # s.instruction()[3]
    tensors: int  # s.instruction()[4]: VSA_Q | VSA_K | VSA_V

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_VSA_POOL

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "memory"}

    def cost(self, globs: BaseGlobals) -> float:
        return self.heads * bin(self.tensors).count("1")


OPCODE_ATTN_QUANT = 6  # must match megakernel/src/h3.cuh


# AttnQuantOp in ops/attn_quant.cuh: nvfp4 q, k and v of one 128-token block for a range of heads
@dataclass
class AttnQuant(Instruction):
    block: int    # s.instruction()[1]
    head0: int    # s.instruction()[2]
    heads: int    # s.instruction()[3]
    tensors: int  # s.instruction()[4]: VSA_Q | VSA_K | VSA_V

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_ATTN_QUANT

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "memory"}

    def cost(self, globs: BaseGlobals) -> float:
        return self.heads * bin(self.tensors).count("1")


OPCODE_VSA_SELECT = 7  # must match megakernel/src/h3.cuh


# VsaSelectOp in ops/vsa_select.cuh: tile scores, top-k and block lists of 8 query blocks of one head
@dataclass
class VsaSelect(Instruction):
    head: int     # s.instruction()[1]
    block0: int   # s.instruction()[2]
    flags: int    # s.instruction()[3]: EXEMPT | DENSE | SCORES
    prefix: int   # s.instruction()[4]: prefix tiles, their rows stay dense
    spans: tuple  # s.instruction()[5] = 3 x spans, then (start, end, k) per top-k region

    EXEMPT, DENSE, SCORES = 1, 2, 4

    @classmethod
    def spans_for(cls, tiles, prefix, video_spans, span_sparsities, sparsity, exempt):
        # flags and spans that select what fastvideo's _build_block_mask selects
        if sparsity <= 0.0:
            span_sparsities = (0.0,) * len(video_spans)
        ks = [max(1, min(math.ceil((1 - s) * (end - start)), end - start))
              for (start, end), s in zip(video_spans, span_sparsities)]
        if all(k == end - start for k, (start, end) in zip(ks, video_spans)):
            return cls.DENSE, ()
        if exempt or prefix == 0:
            return cls.EXEMPT, tuple(v for (start, end), k in zip(video_spans, ks) for v in (start, end, k))
        return 0, (0, tiles, min(ks[0] + prefix, tiles))  # prefix keys compete in one top-k

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_VSA_SELECT

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "compute"}

    def cost(self, globs: BaseGlobals) -> float:
        return 1.0


OPCODE_DEC_ROWQUANT = 8  # must match megakernel/src/h3.cuh
DEC_X_NORM1, DEC_O, DEC_X_NORM2, DEC_H = range(4)  # rowquant sources


# DecRowquantOp in ops/dec_rowquant.cuh: norm, rotation and int8 quantize of 128 decoder rows
@dataclass
class DecRowquant(Instruction):
    row0: int    # s.instruction()[1]
    rows: int    # s.instruction()[2]
    source: int  # s.instruction()[3]: DEC_X_NORM1, DEC_O, DEC_X_NORM2 or DEC_H
    block: int   # s.instruction()[4]: picks the norm weights
    eps: int     # s.instruction()[5]: norm eps as float32 bits

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_DEC_ROWQUANT

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "memory"}

    def cost(self, globs: BaseGlobals) -> float:
        return self.rows * (4 if self.source == DEC_H else 1)


OPCODE_DEC_GEMM = 9  # must match megakernel/src/h3.cuh
DEC_QKV, DEC_OUT, DEC_W1, DEC_W2 = range(4)  # decoder linears
DEC_BLOCKS, DEC_W_ROWS = 26, 4 * 2048 + 2 * 8192


# DecGemmOp in ops/dec_gemm.cuh: one 128x128 int8 tile of a decoder linear and its epilogue
@dataclass
class DecGemm(Instruction):
    linear: int  # s.instruction()[1]: DEC_QKV, DEC_OUT, DEC_W1 or DEC_W2
    m: int       # s.instruction()[2]: row tile
    n: int       # s.instruction()[3]: column tile
    block: int   # s.instruction()[4]
    eps: int     # s.instruction()[5]: qk norm eps as float32 bits
    buffer: int  # s.instruction()[6]: which of the two q, k, v buffers

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_DEC_GEMM

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "compute"}

    def cost(self, globs: BaseGlobals) -> float:
        return 4 if self.linear == DEC_W2 else 1


OPCODE_DEC_ATTN = 10  # must match megakernel/src/h3.cuh


# DecAttnOp in ops/dec_attn.cuh: 128 query rows of one head of a tile against all of the tile's keys
@dataclass
class DecAttn(Instruction):
    tile: int    # s.instruction()[1]
    head: int    # s.instruction()[2]
    qblock: int  # s.instruction()[3]: query rows 128 qblock .. +127
    buffer: int  # s.instruction()[4]: which of the two q, k, v buffers

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_DEC_ATTN

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "compute"}

    def cost(self, globs: BaseGlobals) -> float:
        return 2
