"""Test for GEMM_QKV: FastVideo's q/k/v projection + QK-norm + RoPE (MiniMaxH3Attention.forward, fuse_qknorm_rope path)
FastVideo: y quantized once (_shared_input_projections), to_q / to_k / to_v / to_gate_compress each an NVFP4 mm_fp4 with its own weight
global scale (nvfp4_config.py:717), then fused_qknorm_rope on q and k with norm_q / norm_k and the H3 RoPE tables
Ours: one GemmQkv per 128x128 tile of [S, 4 * 7168], alpha per q / k / v / gate section, epilogue writes q, k, v, gate
"""

import struct
import sys

import torch
from fastvideo.models.dits.minimax_h3 import MiniMaxH3RotaryPosEmbed
from fastvideo.models.dits.minimax_h3_fusions.qknorm_rope import fused_qknorm_rope
from flashinfer import fp4_quantize, mm_fp4

from norm1 import build, gpu_ms, print_timings
from instructions import GEMM_BN, GemmQkv, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions

H, HEADS, D = 5376, 56, 128  # K = hidden, 56 heads x 128 per q / k / v (minimax_h3.py to_q/to_k/to_v)
N = 4 * HEADS * D
TILE = 128
EPS = 1e-5  # qk_norm_eps


def quantize(t):
    """NVFP4 with the global scale from the tensor amax, 128x4 swizzled scales"""
    gsf = 448.0 * 6.0 / t.float().abs().max().item()
    packed, sf = fp4_quantize(t, torch.tensor([gsf], device="cuda"))
    return packed, sf, gsf


def run(mk, rows):
    y = torch.randn(rows, H, device="cuda").to(torch.bfloat16)
    ws = [(0.02 * torch.randn(HEADS * D, H, device="cuda")).to(torch.bfloat16) for _ in range(4)]  # to_q, to_k, to_v, to_gate_compress
    norm_w = [(1 + 0.1 * torch.randn(D, device="cuda")).to(torch.bfloat16) for _ in range(2)]  # norm_q, norm_k
    pos = torch.randint(0, 64, (rows, 3), device="cuda")  # (t, h, w) per token
    cos, sin = MiniMaxH3RotaryPosEmbed(rope_freq_dim=16, rope_theta=10000.0)(pos)  # [S, 96] fp32
    cos, sin = cos.to(torch.bfloat16), sin.to(torch.bfloat16)  # FastVideo casts to the query dtype

    a_fp4, a_sf, gsf_a = quantize(y)
    w_q = [quantize(w) for w in ws]
    alphas = [1.0 / (gsf_a * gsf_w) for _, _, gsf_w in w_q]

    # ours: W_qkv = q, k, v, gate rows stacked; scales stack too since 7168 is a multiple of 128
    pad = (rows + TILE - 1) // TILE * TILE  # rope tables padded to whole 128-row tiles
    cos_p = torch.zeros(pad, 96, device="cuda", dtype=torch.bfloat16)
    sin_p = torch.zeros(pad, 96, device="cuda", dtype=torch.bfloat16)
    cos_p[:rows], sin_p[:rows] = cos, sin
    q, k, v, gate = (torch.empty(rows, HEADS * D, device="cuda", dtype=torch.bfloat16) for _ in range(4))
    globs = H3Globals(device=y.device, packed=a_fp4.view(torch.uint8), scales=a_sf.view(torch.uint8).reshape(-1, 512),
                      w_packed=torch.cat([p.view(torch.uint8) for p, _, _ in w_q]),
                      w_scales=torch.cat([sf.view(torch.uint8).reshape(-1, 512) for _, sf, _ in w_q]),
                      q_norm_weight=norm_w[0], k_norm_weight=norm_w[1], rope_cos=cos_p, rope_sin=sin_p, q=q, k=k, v=v, gate=gate)

    # one GemmQkv per 128x256 output tile; col tile c holds heads 2c % 56, +1 of section 2c // 56
    alpha_bits = [struct.unpack("i", struct.pack("f", a))[0] for a in alphas]
    nodes = [DAG_Node(GemmQkv(r, c, alpha_bits[c * GEMM_BN // (HEADS * D)]), [])
             for r in range(pad // TILE) for c in range(N // GEMM_BN)]
    schedule = Schedule(globs, nodes, DAG_Node(NoOp(), nodes))
    tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule, memory_fraction=0.5))

    # FastVideo: four NVFP4 linears on the shared quantized input, then QK-norm + RoPE on q and k
    alpha_t = [torch.tensor([a], device="cuda", dtype=torch.float32) for a in alphas]

    def fastvideo(backend):
        out = [mm_fp4(a_fp4, p.T, a_sf, sf.T, al, torch.bfloat16, None, backend=backend)
               for (p, sf, _), al in zip(w_q, alpha_t)]
        heads = [o.view(1, rows, HEADS, D) for o in out]
        return (fused_qknorm_rope(heads[0], norm_w[0], cos, sin, EPS),
                fused_qknorm_rope(heads[1], norm_w[1], cos, sin, EPS), heads[2], heads[3])

    run_mk = lambda: mk.h3(*globs.args())
    run_mk()
    ref = fastvideo("cutlass")
    torch.cuda.synchronize()

    errs = {name: ((ours.float() - r.reshape(rows, -1).float()).abs().max() / r.float().abs().max()).item()
            for name, ours, r in zip(("q", "k", "v", "gate"), (q, k, v, gate), ref)}
    ok = all(e < 1e-2 for e in errs.values())
    print(f"rows={rows:5d}  tiles={len(nodes):6d}  " + "  ".join(f"{n}_err={e:.2e}" for n, e in errs.items())
          + f"  {'PASS' if ok else 'FAIL'}")
    print_timings(globs, GemmQkv)  # from the first launch, before the timing loops overwrite globs.timings

    timing = {"rows": rows, "ours": gpu_ms(run_mk), "auto": gpu_ms(lambda: fastvideo("auto")),
              "cutlass": gpu_ms(lambda: fastvideo("cutlass"))}
    return ok, timing


def main():
    mk = build()
    sizes = [int(r) for r in sys.argv[1:]] or [300, 4096, 37710, 75420]  # e.g. `gemm_qkv_epilogue.py 37710` for ncu
    results = [run(mk, rows) for rows in sizes]

    print("\ntime per call (ms), FastVideo = 4 mm_fp4 + 2 fused_qknorm_rope: auto = its default mm_fp4 backend, "
          "cutlass = the faster one on sm_120")
    print(f"{'rows':>6}  {'ours':>8}  {'auto':>8}  {'cutlass':>8}  {'TFLOPS':>7}  {'vs auto':>7}  {'vs cutlass':>10}")
    for _, t in results:
        tflops = 2 * t["rows"] * N * H / (t["ours"] * 1e9)
        print(f"{t['rows']:>6}  {t['ours']:>8.3f}  {t['auto']:>8.3f}  {t['cutlass']:>8.3f}  {tflops:>7.0f}  "
              f"{t['auto'] / t['ours']:>6.2f}x  {t['cutlass'] / t['ours']:>9.2f}x")

    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
