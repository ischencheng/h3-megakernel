"""Test for the NVFP4 GEMM at QKV shape: C[S, 3 * 7168] = y[S, 5376] @ W_qkv[3 * 7168, 5376].T
Reference: FlashInfer mm_fp4, what FastVideo's NVFP4 linear calls (fastvideo/layers/quantization/nvfp4_config.py:717)
"""

import struct
import sys

import torch
from flashinfer import fp4_quantize, mm_fp4

from norm1 import build, gpu_ms, print_timings  
from instructions import GEMM_BN, Gemm, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions

H, N = 5376, 3 * 56 * 128  # K = hidden, N = Q + K + V at 56 heads x 128 (minimax_h3.py to_q/to_k/to_v)
TILE = 128


def run(mk, rows):
    y = torch.randn(rows, H, device="cuda").to(torch.bfloat16)
    w = (0.02 * torch.randn(N, H, device="cuda")).to(torch.bfloat16)

    # quantize both - global scale from the tensor amax, 128x4 swizzled scales
    gsf_a = 448.0 * 6.0 / y.float().abs().max().item()
    gsf_w = 448.0 * 6.0 / w.float().abs().max().item()
    a_fp4, a_sf = fp4_quantize(y, torch.tensor([gsf_a], device="cuda"))
    w_fp4, w_sf = fp4_quantize(w, torch.tensor([gsf_w], device="cuda"))
    alpha = 1.0 / (gsf_a * gsf_w)
    alpha_t = torch.tensor([alpha], device="cuda", dtype=torch.float32)

    out = torch.empty(rows, N, device="cuda", dtype=torch.bfloat16)
    globs = H3Globals(device=y.device, packed=a_fp4.view(torch.uint8), scales=a_sf.view(torch.uint8).reshape(-1, 512),
                      w_packed=w_fp4.view(torch.uint8), w_scales=w_sf.view(torch.uint8).reshape(-1, 512), gemm_out=out)

    # one Gemm per 128x256 output tile
    alpha_bits = struct.unpack("i", struct.pack("f", alpha))[0]
    nodes = [DAG_Node(Gemm(r, c, alpha_bits), [])
             for r in range((rows + TILE - 1) // TILE) for c in range(N // GEMM_BN)]
    schedule = Schedule(globs, nodes, DAG_Node(NoOp(), nodes))
    tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule, memory_fraction=0.5))

    run_mk = lambda: mk.h3(*globs.args())
    ref_fn = lambda backend: mm_fp4(a_fp4, w_fp4.T, a_sf, w_sf.T, alpha_t, torch.bfloat16, None, backend=backend)
    run_mk()
    ref = ref_fn("cutlass")
    torch.cuda.synchronize()

    err = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    ok = err < 1e-2
    print(f"rows={rows:5d}  tiles={len(nodes):6d}  max_err/max_ref={err:.2e}  {'PASS' if ok else 'FAIL'}")
    print_timings(globs, Gemm)  # from the first launch, before the timing loops overwrite globs.timings

    timing = {"rows": rows, "ours": gpu_ms(run_mk), "auto": gpu_ms(lambda: ref_fn("auto")),
              "cutlass": gpu_ms(lambda: ref_fn("cutlass"))}
    return ok, timing


def main():
    mk = build()
    sizes = [int(r) for r in sys.argv[1:]] or [300, 4096, 37710, 75420]  # e.g. `gemm_qkv.py 37710` for ncu
    results = [run(mk, rows) for rows in sizes]

    print("\ntime per call (ms), FlashInfer mm_fp4: auto = FastVideo default backend, cutlass = its faster option on sm_120")
    print(f"{'rows':>6}  {'ours':>8}  {'auto':>8}  {'cutlass':>8}  {'TFLOPS':>7}  {'vs auto':>7}  {'vs cutlass':>10}")
    for _, t in results:
        tflops = 2 * t["rows"] * N * H / (t["ours"] * 1e9)
        print(f"{t['rows']:>6}  {t['ours']:>8.3f}  {t['auto']:>8.3f}  {t['cutlass']:>8.3f}  {tflops:>7.0f}  "
              f"{t['auto'] / t['ours']:>6.2f}x  {t['cutlass'] / t['ours']:>9.2f}x")

    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
