"""Python-side instructions for the H3 megakernel.

BaseGlobals, Instruction and NoOp start from Hazy Research's Megakernels (megakernels/instructions.py, MIT, see
include/LICENSE); the op instructions are ours.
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
        # set by scheduler.tensorize_instructions
        self.instructions: Tensor
        self.timings: Tensor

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
    "q_norm_weight": ((128,), torch.bfloat16),
    "k_norm_weight": ((128,), torch.bfloat16),
    "rope_cos": ((128, 96), torch.bfloat16),
    "rope_sin": ((128, 96), torch.bfloat16),
    "o_packed": ((128, 56 * 128 // 2), torch.uint8),
    "o_scales": ((56 * 128 // 64, 512), torch.uint8),
    "w_out_packed": ((128, 56 * 128 // 2), torch.uint8),
    "w_out_scales": ((56 * 128 // 64, 512), torch.uint8),
    "w_fc1_packed": ((128, H // 2), torch.uint8),
    "w_fc1_scales": ((H // 64, 512), torch.uint8),
    "ffn_packed": ((128, 14336 // 2), torch.uint8),
    "ffn_scales": ((14336 // 64, 512), torch.uint8),
    "w_fc2_packed": ((128, 14336 // 2), torch.uint8),
    "w_fc2_scales": ((14336 // 64, 512), torch.uint8),
    "barriers": ((1,), torch.int32),  # replaced by scheduler.tensorize_instructions
    "q": ((64, 56 * 128), torch.bfloat16),
    "k": ((64, 56 * 128), torch.bfloat16),
    "v": ((64, 56 * 128), torch.bfloat16),
    "gate": ((64, 56 * 128), torch.bfloat16),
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
    "vsa_coarse": ((56, 1, 128), torch.float32),
    "attn_q": ((1, 128, 64), torch.uint8),
    "attn_q_scales": ((2, 512), torch.uint8),
    "attn_k": ((1, 128, 64), torch.uint8),
    "attn_k_scales": ((2, 512), torch.uint8),
    "attn_vt": ((1, 128, 64), torch.uint8),
    "attn_vt_scales": ((2, 512), torch.uint8),
    "kv_valid": ((2,), torch.int32),
    "attn_out": ((1, 128, 128), torch.bfloat16),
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
    "row_map": ((1,), torch.int32),
    "tile_rows": ((1,), torch.int32),
    "head_norm": ((1, H), torch.bfloat16),
    "head_table": ((1, 2 * H), torch.float32),
    "head_index": ((128,), torch.int32),
    "head_w": ((2 * 96, H), torch.bfloat16),
    "head_b": ((96,), torch.float32),
    "head_v": ((128, 96), torch.float32),
    "head_aw": ((2 * 32, H), torch.bfloat16),
    "head_ab": ((32,), torch.float32),
    "head_a": ((128, 32), torch.float32),
    "din_vidx": ((128, 24), torch.int32),
    "din_lidx": ((128, 24), torch.int32),
    "din_latents": ((1, 96), torch.float32),
    "din_params": ((49,), torch.float32),
    "din_conv": ((24, 25), torch.float32),
    "din_proj": ((2048, 25), torch.float32),
    "din_reg": ((5, 2048), torch.float32),
    "step_lat": ((128, 96), torch.float32),
    "step_text": ((1, H), torch.bfloat16),
    "step_src": ((128,), torch.int32),
    "step_w": ((2 * H, 96), torch.bfloat16),
    "step_b": ((H,), torch.float32),
    "step_aw": ((2 * H, 32), torch.bfloat16),
    "step_ab": ((H,), torch.float32),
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
    q_norm_weight: Tensor | None = None
    k_norm_weight: Tensor | None = None
    rope_cos: Tensor | None = None
    rope_sin: Tensor | None = None
    o_packed: Tensor | None = None
    o_scales: Tensor | None = None
    w_out_packed: Tensor | None = None
    w_out_scales: Tensor | None = None
    w_fc1_packed: Tensor | None = None
    w_fc1_scales: Tensor | None = None
    ffn_packed: Tensor | None = None
    ffn_scales: Tensor | None = None
    w_fc2_packed: Tensor | None = None
    w_fc2_scales: Tensor | None = None
    barriers: Tensor | None = None
    q: Tensor | None = None
    k: Tensor | None = None
    v: Tensor | None = None
    gate: Tensor | None = None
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
    vsa_coarse: Tensor | None = None
    attn_q: Tensor | None = None
    attn_q_scales: Tensor | None = None
    attn_k: Tensor | None = None
    attn_k_scales: Tensor | None = None
    attn_vt: Tensor | None = None
    attn_vt_scales: Tensor | None = None
    kv_valid: Tensor | None = None
    attn_out: Tensor | None = None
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
    row_map: Tensor | None = None
    tile_rows: Tensor | None = None
    head_norm: Tensor | None = None
    head_table: Tensor | None = None
    head_index: Tensor | None = None
    head_w: Tensor | None = None
    head_b: Tensor | None = None
    head_v: Tensor | None = None
    head_aw: Tensor | None = None
    head_ab: Tensor | None = None
    head_a: Tensor | None = None
    din_vidx: Tensor | None = None
    din_lidx: Tensor | None = None
    din_latents: Tensor | None = None
    din_params: Tensor | None = None
    din_conv: Tensor | None = None
    din_proj: Tensor | None = None
    din_reg: Tensor | None = None
    step_lat: Tensor | None = None
    step_text: Tensor | None = None
    step_src: Tensor | None = None
    step_w: Tensor | None = None
    step_b: Tensor | None = None
    step_aw: Tensor | None = None
    step_ab: Tensor | None = None

    def __post_init__(self):
        super().__post_init__()
        for name, (shape, dtype) in DUMMIES.items():
            if getattr(self, name) is None:
                setattr(self, name, torch.zeros(shape, dtype=dtype, device=self.device))

    def args(self) -> list[Tensor]:
        """mk.h3 arguments in globals_t order; uint8 scales go in as bf16, the sv_bf<256> carrier
        Call it for every launch: it also resets the barrier counts"""
        self.barriers.zero_()
        tensors = [getattr(self, name) for name in DUMMIES]
        tensors = [t.view(torch.bfloat16) if name.endswith("scales") else t for name, t in zip(DUMMIES, tensors)]
        return [self.instructions, self.timings, *tensors]


@dataclass
class Instruction:
    # names of barrier slots, e.g. ins.signal = ("qkv", row); scheduler.serialize_and_pad turns them into words 10-15
    signal = None  # slot this instruction increments when it is done, or a list of two slots
    wait = None    # slot it waits on, until every instruction that signals it is done
    wait2 = None   # a second slot to wait on, or None
    step = 0       # denoising step whose tables it reads (word 9's high half); dit_block._patch_layer sets the blocks' own

    @classmethod
    def opcode(cls) -> int:
        raise NotImplementedError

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
    norm: int = 0        # s.instruction()[5]: row of norm_weight_vec, 0 = norm1, 1 = norm2

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_NORM_MOD_QUANT

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "memory"}

    def cost(self, globs: BaseGlobals) -> float:
        return 1.0


OPCODE_GEMM = 4  # must match megakernel/src/h3.cuh
GEMM_BN = 256  # output columns per GEMM instruction, GemmT::BN in ops/gemm.cuh


@dataclass
class Gemm(Instruction):
    """GemmOp: one 128x256 tile of C = A @ B.T, A = packed, B = w_packed (NVFP4)"""

    row_tile: int    # s.instruction()[1]: 128-row tile of A / C
    col_tile: int    # s.instruction()[2]: 256-row tile of B = 256-col tile of C
    alpha_bits: int  # s.instruction()[3]: float32 bits of 1 / (gsf_A * gsf_B)

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_GEMM

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "compute"}

    def cost(self, globs: BaseGlobals) -> float:
        return 1.0


OPCODE_GEMM_QKV = 9  # must match megakernel/src/h3.cuh


@dataclass
class GemmQkv(Gemm):
    """GemmQkvOp: Gemm whose epilogue does QK-norm + RoPE and writes q, k, v, gate; col_tile / 28 picks which"""

    scatter: int = 0  # s.instruction()[4]: 1 = A rows are compact, row r goes to q/k/v/gate row row_map[r]

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_GEMM_QKV


OPCODE_GEMM_OUT = 10  # must match megakernel/src/h3.cuh


@dataclass
class GemmOut(Gemm):
    """GemmOutOp: C = o @ W_out.T (K = 7168), epilogue x += gate[index[row]] * C in place"""

    gate_off: int  # s.instruction()[4]: column of the gate in an adaln_table row (gate_msa = 2H, gate_mlp = 5H)

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_GEMM_OUT


OPCODE_GEMM_FC1 = 11  # must match megakernel/src/h3.cuh


@dataclass
class GemmFc1(Gemm):
    """GemmFc1Op: C = y @ W_fc1.T for two 128-row tiles of 64 value | 64 gate rows of the repacked W_fc1,
    epilogue value * silu(gate) -> NVFP4 chunks 2 col_tile, 2 col_tile + 1 of ffn_packed / ffn_scales"""

    gsf_bits: int  # s.instruction()[4]: float32 bits of the fc_out input global scale

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_GEMM_FC1


OPCODE_GEMM_FC2 = 12  # must match megakernel/src/h3.cuh


@dataclass
class GemmFc2(GemmOut):
    """GemmFc2Op: C = ffn @ W_fc2.T (K = 14336), epilogue x += gate_mlp[index[row]] * C in place (gate_off = 5H)"""

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_GEMM_FC2


OPCODE_VSA_POOL = 5  # must match megakernel/src/h3.cuh
VSA_Q, VSA_K, VSA_V = 1, 2, 4  # tensor bits of VsaPool
VSA_POOL = 8  # AttnQuant: also write the tile means VsaPool writes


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


OPCODE_ATTN_SPARSE = 8  # must match megakernel/src/h3.cuh


# AttnSparseOp in ops/attn_sparse.cuh: one 128-row query block of one head over its KV block list (FP4, SageAttention3 numerics)
@dataclass
class AttnSparse(Instruction):
    head: int             # s.instruction()[1]
    q_block: int          # s.instruction()[2]
    scale_log2_bits: int  # s.instruction()[3]: float32 bits of softmax_scale * log2(e)
    num_blocks: int       # s.instruction()[4]: schedule cost only; the kernel reads q2k_num

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_ATTN_SPARSE

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "compute"}

    def cost(self, globs: BaseGlobals) -> float:
        return float(self.num_blocks)


OPCODE_ATTN_GATE = 13  # must match megakernel/src/h3.cuh


# AttnGateOp in ops/attn_gate.cuh: attn_out + gate * coarse branch of one 128-row block of one head, NVFP4 into o_packed / o_scales
# needs v_pooled (VsaPool with VSA_V) and vsa_scores (VsaSelect with SCORES)
@dataclass
class AttnGate(Instruction):
    block: int     # s.instruction()[1]
    head: int      # s.instruction()[2]
    gsf_bits: int  # s.instruction()[3]: float32 bits of the to_out input global scale
    compact: int = 0  # s.instruction()[4]: 1 = write o_packed / o_scales row tile_rows[r], skipping pad rows

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_ATTN_GATE

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "memory"}

    def cost(self, globs: BaseGlobals) -> float:
        return 1.0


OPCODE_DEC_ROWQUANT = 14  # must match megakernel/src/h3.cuh
DEC_X_NORM1, DEC_O, DEC_X_NORM2, DEC_H = range(4)  # rowquant sources


# DecRowquantOp in ops/dec_rowquant.cuh: norm, rotation and int8 quantize of 128 decoder rows
@dataclass
class DecRowquant(Instruction):
    row0: int    # s.instruction()[1]
    rows: int    # s.instruction()[2]
    source: int  # s.instruction()[3]: DEC_X_NORM1, DEC_O, DEC_X_NORM2 or DEC_H
    block: int   # s.instruction()[4]: picks the norm weights
    eps: int     # s.instruction()[5]: norm eps as float32 bits
    x_row0: int = 0  # s.instruction()[6]: dec_x row of the wave's row 0 (decoder.decoder_rows' waves); other buffers hold the wave

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_DEC_ROWQUANT

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "memory"}

    def cost(self, globs: BaseGlobals) -> float:
        return self.rows * (4 if self.source == DEC_H else 1)


OPCODE_DEC_GEMM = 15  # must match megakernel/src/h3.cuh
DEC_QKV, DEC_OUT, DEC_W1, DEC_W2 = range(4)  # decoder linears
DEC_BLOCKS, DEC_W_ROWS = 26, 4 * 2048 + 2 * 8192


# DecGemmOp in ops/dec_gemm.cuh: one 128x128 int8 tile of a decoder linear and its epilogue
@dataclass
class DecGemm(Instruction):
    linear: int  # s.instruction()[1]: DEC_QKV, DEC_OUT, DEC_W1 or DEC_W2
    m: int       # s.instruction()[2]: row tile of 256 rows
    n: int       # s.instruction()[3]: column tile of 128 columns
    block: int   # s.instruction()[4]
    eps: int     # s.instruction()[5]: qk norm eps as float32 bits
    buffer: int  # s.instruction()[6]: which of the two q, k, v buffers
    x_row0: int = 0  # s.instruction()[7]: dec_x row of the wave's row 0, as DecRowquant's

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_DEC_GEMM

    @classmethod
    def tags(cls) -> dict[str, Any]:
        return {"pool": "compute"}

    def cost(self, globs: BaseGlobals) -> float:
        return 4 if self.linear == DEC_W2 else 1


OPCODE_DEC_ATTN = 16  # must match megakernel/src/h3.cuh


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


OPCODE_DIT_HEAD = 17  # must match megakernel/src/h3.cuh


# DitHeadOp in ops/dit_head.cuh: norm_out and proj_out of 128 compact rows of x into head_v
@dataclass
class DitHead(Instruction):
    row_tile: int  # s.instruction()[1]
    eps: int       # s.instruction()[2]: norm_out eps as float32 bits
    twice: int = 0  # s.instruction()[3]: 1 = RMSNorm rounds to bf16 before its weight too (torch's composite rms_norm)
    promote: int = 1  # s.instruction()[4]: 1 = x * (1 + scale) + shift in fp32 (the table is fp16 or fp32), 0 = in bf16
    audio: int = 0    # s.instruction()[5]: 1 = the tile has audio rows, so audio_proj_out into head_a too

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_DIT_HEAD


OPCODE_DEC_INPUT = 18  # must match megakernel/src/h3.cuh


# DecInputOp in ops/dec_input.cuh: 128 rows of the video decoder's input from head_v
@dataclass
class DecInput(Instruction):
    row0: int  # s.instruction()[1]

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_DEC_INPUT


OPCODE_DIT_STEP = 19  # must match megakernel/src/h3.cuh


# DitStepOp in ops/dit_step.cuh: the start of denoising step `step` on 128 compact rows. For step > 0 the scheduler
# update of their latents from step - 1's head_v / head_a (FastVideo's MiniMaxH3Scheduler.step, fp32, no FMA):
# denoised = x + s * v, x = ratio * x + (1 - ratio) * denoised; then x = bf16(proj_in(latents)) on video rows,
# bf16(audio_proj_in(latents)) on audio rows, the text rows put back, zeros on pad rows
@dataclass
class DitStep(Instruction):
    row_tile: int     # s.instruction()[1]
    s_v: int = 0      # s.instruction()[2]: video 1 - t as float32 bits
    ratio_v: int = 0  # s.instruction()[3]: video sigma_next / sigma
    rest_v: int = 0   # s.instruction()[4]: video 1 - ratio
    s_a: int = 0      # s.instruction()[5]: audio 1 - t
    ratio_a: int = 0  # s.instruction()[6]: audio sigma_next / sigma
    rest_a: int = 0   # s.instruction()[7]: audio 1 - ratio
    audio: int = 0    # s.instruction()[8]: 1 = the tile has audio rows

    @classmethod
    def opcode(cls) -> int:
        return OPCODE_DIT_STEP
