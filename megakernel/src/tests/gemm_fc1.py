"""Test for GEMM_FC1: FastVideo's ff.fc_in + SwiGLU + fc_out's NVFP4 input quantize (MiniMaxH3FeedForward._forward)
FastVideo: fc_in is an NVFP4 mm_fp4 (nvfp4_config.py:717) to [S, 2 * 14336] = value | gate, minimax_h3_swiglu
(swiglu.py) gives value * silu(gate), then fc_out quantizes it with its static global scale (fp4_quantize)
Ours: W_fc1 rows repacked so 128-row tile c = value rows 64c.. | gate rows 64c..; one GemmFc1 per 128x128 tile
writes NVFP4 chunk c (64 cols) of ffn_packed / ffn_scales
"""

import struct
import sys

import torch
from fastvideo.models.dits.minimax_h3_fusions.swiglu import minimax_h3_swiglu
from flashinfer import fp4_quantize, mm_fp4

from gemm_qkv_epilogue import quantize
from norm1 import build, gpu_ms, print_timings
from instructions import GEMM_BN, GemmFc1, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions

H, F = 5376, 14336  # K = hidden, ffn_dim
TILE, CHUNK = 128, 64


def run(mk, rows):
    y = torch.randn(rows, H, device="cuda").to(torch.bfloat16)  # norm2 output
    w = (0.02 * torch.randn(2 * F, H, device="cuda")).to(torch.bfloat16)  # fc_in, value rows then gate rows

    a_fp4, a_sf, gsf_a = quantize(y)
    w_fp4, w_sf, gsf_w = quantize(w)
    alpha = 1.0 / (gsf_a * gsf_w)
    alpha_t = torch.tensor([alpha], device="cuda", dtype=torch.float32)

    # FastVideo: fc_in, SwiGLU, then fc_out's input quantize; its static scale stands in for the calibrated one
    swiglu = lambda backend: minimax_h3_swiglu(mm_fp4(a_fp4, w_fp4.T, a_sf, w_sf.T, alpha_t, torch.bfloat16, None,
                                                      backend=backend))
    act = swiglu("cutlass")
    gsf_t = torch.tensor([448.0 * 6.0 / act.float().abs().max().item()], device="cuda", dtype=torch.float32)
    ref_packed, ref_sf = fp4_quantize(act, gsf_t)

    # ours: repack rows (row-wise NVFP4, so the quantized rows are unchanged), one GemmFc1 per tile
    idx = torch.arange(F, device="cuda").view(F // CHUNK, CHUNK)
    perm = torch.stack([idx, F + idx], dim=1).reshape(-1)  # tile c: value 64c.., gate 64c..
    wp_fp4, wp_sf, _ = quantize(w[perm])
    num_tiles = (rows + TILE - 1) // TILE
    packed = torch.zeros(rows, F // 2, device="cuda", dtype=torch.uint8)
    scales = torch.zeros(num_tiles * (F // CHUNK), 512, device="cuda", dtype=torch.uint8)
    globs = H3Globals(device=y.device, packed=a_fp4.view(torch.uint8), scales=a_sf.view(torch.uint8).reshape(-1, 512),
                      w_fc1_packed=wp_fp4.view(torch.uint8), w_fc1_scales=wp_sf.view(torch.uint8).reshape(-1, 512),
                      ffn_packed=packed, ffn_scales=scales)

    alpha_bits = struct.unpack("i", struct.pack("f", alpha))[0]
    gsf_bits = struct.unpack("i", struct.pack("f", gsf_t.item()))[0]
    nodes = [DAG_Node(GemmFc1(r, c, alpha_bits, gsf_bits), [])
             for r in range(num_tiles) for c in range(2 * F // GEMM_BN)]
    schedule = Schedule(globs, nodes, DAG_Node(NoOp(), nodes))
    tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule, memory_fraction=0.5))

    run_mk = lambda: mk.h3(*globs.args())
    run_mk()
    torch.cuda.synchronize()

    # byte-level match like norm1; not exactly 1.0 since our exp differs from Triton's sigmoid in the last bits
    packed_match = (packed == ref_packed.view(torch.uint8)).float().mean().item()
    scales_match = (scales.flatten() == ref_sf.view(torch.uint8).flatten()).float().mean().item()
    ok = packed_match > 0.999 and scales_match > 0.999
    print(f"rows={rows:5d}  tiles={len(nodes):6d}  packed_match={packed_match:.6f}  scales_match={scales_match:.6f}  "
          f"{'PASS' if ok else 'FAIL'}")
    print_timings(globs, GemmFc1)  # from the first launch, before the timing loops overwrite globs.timings

    fastvideo = lambda backend: fp4_quantize(swiglu(backend), gsf_t)
    timing = {"rows": rows, "ours": gpu_ms(run_mk), "auto": gpu_ms(lambda: fastvideo("auto")),
              "cutlass": gpu_ms(lambda: fastvideo("cutlass"))}
    return ok, timing


def main():
    mk = build()
    sizes = [int(r) for r in sys.argv[1:]] or [300, 4096, 37710, 75420]  # e.g. `gemm_fc1.py 37710` for ncu
    results = [run(mk, rows) for rows in sizes]

    print("\ntime per call (ms), FastVideo = mm_fp4 + minimax_h3_swiglu + fp4_quantize: auto = its default mm_fp4 "
          "backend, cutlass = the faster one on sm_120")
    print(f"{'rows':>6}  {'ours':>8}  {'auto':>8}  {'cutlass':>8}  {'TFLOPS':>7}  {'vs auto':>7}  {'vs cutlass':>10}")
    for _, t in results:
        tflops = 2 * t["rows"] * 2 * F * H / (t["ours"] * 1e9)
        print(f"{t['rows']:>6}  {t['ours']:>8.3f}  {t['auto']:>8.3f}  {t['cutlass']:>8.3f}  {tflops:>7.0f}  "
              f"{t['auto'] / t['ours']:>6.2f}x  {t['cutlass'] / t['ours']:>9.2f}x")

    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
