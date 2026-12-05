"""Test for GEMM_FC2: FastVideo's ff.fc_out + gated residual (MiniMaxH3TransformerBlock.forward)
FastVideo: fc_out is an NVFP4 mm_fp4 on the quantized SwiGLU output (nvfp4_config.py:717), then
x = _gated_residual(x, gate_mlp, index, out) = x + gate_mlp[index] * out
Ours: one GemmFc2 per 128x128 tile of [S, 5376], K = 14336, same epilogue as GEMM_OUT
"""

import struct
import sys

import torch
from fastvideo.models.dits.minimax_h3 import _gated_residual
from flashinfer import mm_fp4

from gemm_qkv_epilogue import quantize
from norm1 import build, gpu_ms, print_timings
from instructions import GEMM_BN, GemmFc2, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions

H, K = 5376, 14336  # N = hidden, K = ffn_dim (fc_out: 14336 -> 5376)
TILE = 128
T = 6  # adaln table rows, e.g. 2 timesteps x 3 modalities


def run(mk, rows):
    o = torch.randn(rows, K, device="cuda").to(torch.bfloat16)  # SwiGLU output
    w = (0.02 * torch.randn(H, K, device="cuda")).to(torch.bfloat16)  # fc_out
    x = torch.randn(rows, H, device="cuda").to(torch.bfloat16)  # residual stream
    table = (0.1 * torch.randn(T, 6 * H, device="cuda")).to(torch.bfloat16)  # shift1, scale1, gate1, shift2, scale2, gate2
    index = torch.randint(0, T, (rows,), device="cuda", dtype=torch.int32)

    o_fp4, o_sf, gsf_o = quantize(o)
    w_fp4, w_sf, gsf_w = quantize(w)
    alpha = 1.0 / (gsf_o * gsf_w)

    x_ours = x.clone()  # updated in place
    globs = H3Globals(device=x.device, x=x_ours, adaln_table=table, adaln_index=index,
                      ffn_packed=o_fp4.view(torch.uint8), ffn_scales=o_sf.view(torch.uint8).reshape(-1, 512),
                      w_fc2_packed=w_fp4.view(torch.uint8), w_fc2_scales=w_sf.view(torch.uint8).reshape(-1, 512))

    # one GemmFc2 per 128x256 output tile, gate_mlp at column 5H of a table row
    alpha_bits = struct.unpack("i", struct.pack("f", alpha))[0]
    nodes = [DAG_Node(GemmFc2(r, c, alpha_bits, 5 * H), [])
             for r in range((rows + TILE - 1) // TILE) for c in range(H // GEMM_BN)]
    schedule = Schedule(globs, nodes, DAG_Node(NoOp(), nodes))
    tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule, memory_fraction=0.5))

    # FastVideo: NVFP4 fc_out, then the gated residual
    alpha_t = torch.tensor([alpha], device="cuda", dtype=torch.float32)
    gate_mlp = table[:, 5 * H:6 * H]

    def fastvideo(backend):
        out = mm_fp4(o_fp4, w_fp4.T, o_sf, w_sf.T, alpha_t, torch.bfloat16, None, backend=backend)
        return _gated_residual(x, gate_mlp, index, out)

    run_mk = lambda: mk.h3(*globs.args())
    run_mk()
    ref = fastvideo("cutlass")
    torch.cuda.synchronize()

    # error of the update gate * out, not of x, which would hide it
    delta, ref_delta = x_ours.float() - x.float(), ref.float() - x.float()
    err = ((delta - ref_delta).abs().max() / ref_delta.abs().max()).item()
    ok = err < 1e-2
    print(f"rows={rows:5d}  tiles={len(nodes):6d}  max_err/max_update={err:.2e}  {'PASS' if ok else 'FAIL'}")
    print_timings(globs, GemmFc2)  # from the first launch, before the timing loops overwrite globs.timings

    timing = {"rows": rows, "ours": gpu_ms(run_mk), "auto": gpu_ms(lambda: fastvideo("auto")),
              "cutlass": gpu_ms(lambda: fastvideo("cutlass"))}
    return ok, timing


def main():
    mk = build()
    sizes = [int(r) for r in sys.argv[1:]] or [300, 4096, 37710, 75420]  # e.g. `gemm_fc2.py 37710` for ncu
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
