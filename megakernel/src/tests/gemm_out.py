"""Test for GEMM_OUT: FastVideo's attention to_out projection + gated residual (MiniMaxH3TransformerBlock.forward)
FastVideo: to_out is an NVFP4 mm_fp4 on the quantized attention output (nvfp4_config.py:717), then
x = _gated_residual(x, gate_msa, index, out) = x + gate_msa[index] * out
Ours: one GemmOut per 128x128 tile of [S, 5376], K = 7168, epilogue updates x in place
"""

import struct
import sys

import torch
from fastvideo.models.dits.minimax_h3 import _gated_residual
from flashinfer import mm_fp4

from gemm_qkv_epilogue import quantize
from norm1 import build, gpu_ms, print_timings
from instructions import GemmOut, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions

H, K = 5376, 56 * 128  # N = hidden, K = attention width (to_out: 7168 -> 5376)
TILE = 128
T = 6  # adaln table rows, e.g. 2 timesteps x 3 modalities


def run(mk, rows):
    o = torch.randn(rows, K, device="cuda").to(torch.bfloat16)  # attention output
    w = (0.02 * torch.randn(H, K, device="cuda")).to(torch.bfloat16)  # to_out
    x = torch.randn(rows, H, device="cuda").to(torch.bfloat16)  # residual stream
    table = (0.1 * torch.randn(T, 6 * H, device="cuda")).to(torch.bfloat16)  # shift1, scale1, gate1, shift2, scale2, gate2
    index = torch.randint(0, T, (rows,), device="cuda", dtype=torch.int32)

    o_fp4, o_sf, gsf_o = quantize(o)
    w_fp4, w_sf, gsf_w = quantize(w)
    alpha = 1.0 / (gsf_o * gsf_w)

    x_ours = x.clone()  # updated in place
    globs = H3Globals(device=x.device, x=x_ours, adaln_table=table, adaln_index=index,
                      o_packed=o_fp4.view(torch.uint8), o_scales=o_sf.view(torch.uint8).reshape(-1, 512),
                      w_out_packed=w_fp4.view(torch.uint8), w_out_scales=w_sf.view(torch.uint8).reshape(-1, 512))

    # one GemmOut per 128x128 output tile, gate_msa at column 2H of a table row
    alpha_bits = struct.unpack("i", struct.pack("f", alpha))[0]
    nodes = [DAG_Node(GemmOut(r, c, alpha_bits, 2 * H), [])
             for r in range((rows + TILE - 1) // TILE) for c in range(H // TILE)]
    schedule = Schedule(globs, nodes, DAG_Node(NoOp(), nodes))
    tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule, memory_fraction=0.5))

    # FastVideo: NVFP4 to_out, then the gated residual
    alpha_t = torch.tensor([alpha], device="cuda", dtype=torch.float32)
    gate_msa = table[:, 2 * H:3 * H]

    def fastvideo(backend):
        out = mm_fp4(o_fp4, w_fp4.T, o_sf, w_sf.T, alpha_t, torch.bfloat16, None, backend=backend)
        return _gated_residual(x, gate_msa, index, out)

    run_mk = lambda: mk.h3(*globs.args())
    run_mk()
    ref = fastvideo("cutlass")
    torch.cuda.synchronize()

    # error of the update gate * out, not of x, which would hide it
    delta, ref_delta = x_ours.float() - x.float(), ref.float() - x.float()
    err = ((delta - ref_delta).abs().max() / ref_delta.abs().max()).item()
    ok = err < 1e-2
    print(f"rows={rows:5d}  tiles={len(nodes):6d}  max_err/max_update={err:.2e}  {'PASS' if ok else 'FAIL'}")
    if not ok:  # where the wrong values are
        bad = (delta - ref_delta).abs() > 1e-2 * ref_delta.abs().max()
        half = (torch.arange(rows, device="cuda") % TILE) // 64
        print(f"  bad: {bad.float().mean().item():.3f} of values, half 0 {bad[half == 0].float().mean().item():.3f}, "
              f"half 1 {bad[half == 1].float().mean().item():.3f}, unchanged {(x_ours == x)[bad].float().mean().item():.3f}, "
              f"by col%128 {[round(v, 2) for v in bad.view(rows, -1, TILE).float().mean((0, 1)).view(-1, 16).mean(1).tolist()]}")
    print_timings(globs, GemmOut)  # from the first launch, before the timing loops overwrite globs.timings

    timing = {"rows": rows, "ours": gpu_ms(run_mk), "auto": gpu_ms(lambda: fastvideo("auto")),
              "cutlass": gpu_ms(lambda: fastvideo("cutlass"))}
    return ok, timing


def main():
    mk = build()
    sizes = [int(r) for r in sys.argv[1:]] or [300, 4096, 37710, 75420]  # e.g. `gemm_out.py 37710` for ncu
    results = [run(mk, rows) for rows in sizes]

    print("\ntime per call (ms), FastVideo = mm_fp4 + _gated_residual: auto = its default mm_fp4 backend, "
          "cutlass = the faster one on sm_120")
    print(f"{'rows':>6}  {'ours':>8}  {'auto':>8}  {'cutlass':>8}  {'TFLOPS':>7}  {'vs auto':>7}  {'vs cutlass':>10}")
    for _, t in results:
        tflops = 2 * t["rows"] * H * K / (t["ours"] * 1e9)
        print(f"{t['rows']:>6}  {t['ours']:>8.3f}  {t['auto']:>8.3f}  {t['cutlass']:>8.3f}  {tflops:>7.0f}  "
              f"{t['auto'] / t['ours']:>6.2f}x  {t['cutlass'] / t['ours']:>9.2f}x")

    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
