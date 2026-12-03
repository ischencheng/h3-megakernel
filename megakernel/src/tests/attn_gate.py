"""Test for ATTN_GATE: the coarse branch of FastVideo's sparse attention (vsa_fp4_attention, minimax_h3_vsa_fp4.py:419-441)
FastVideo: out += (softmax(scores) @ v_pooled)[tile of the row] * gate, then to_out quantizes out to NVFP4
Ours: one AttnGate per 128-row block and head, writes o_packed / o_scales, the GEMM_OUT input
"""

import struct
import sys

import torch
from flashinfer import fp4_quantize

from gemm_qkv_epilogue import quantize
from norm1 import build, gpu_ms, print_timings
from instructions import AttnGate, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions

HEADS, D, TILE, BLOCK = 56, 128, 64, 128


def run(mk, tiles):
    blocks = (tiles + 1) // 2
    rows = blocks * BLOCK
    attn_out = torch.randn(HEADS, rows, D, device="cuda").to(torch.bfloat16)
    gate = torch.randn(rows, HEADS * D, device="cuda").to(torch.bfloat16)
    scores = 4 * torch.randn(HEADS, tiles, tiles, device="cuda")  # peaked softmax, so the coarse branch is not near 0
    v_pooled = torch.randn(HEADS, tiles, D, device="cuda")
    row_tile = torch.arange(rows, device="cuda") // TILE

    def coarse_rows():  # bf16 coarse output of each row's tile; an odd tile count leaves the last 64 rows without one
        c = (torch.softmax(scores, dim=-1) @ v_pooled).permute(1, 0, 2).to(torch.bfloat16)
        return torch.nn.functional.pad(c, (0, 0, 0, 0, 0, 2 * blocks - tiles)).index_select(0, row_tile)

    # reference: the same sum in fp32, rounded to bf16 once, then FlashInfer's NVFP4 quantize
    out, gate_h = attn_out.transpose(0, 1), gate.view(rows, HEADS, D)
    o = (out.float() + coarse_rows().float() * gate_h.float()).to(torch.bfloat16).reshape(rows, HEADS * D)
    ref_packed, ref_scales, gsf = quantize(o)

    packed = torch.zeros(rows, HEADS * D // 2, device="cuda", dtype=torch.uint8)
    scales = torch.zeros(blocks * (HEADS * D // 64), 512, device="cuda", dtype=torch.uint8)
    coarse = torch.softmax(scores, dim=-1) @ v_pooled  # VSA_SELECT computes the coarse branch now
    globs = H3Globals(device=gate.device, attn_out=attn_out, gate=gate, vsa_scores=scores, vsa_coarse=coarse,
                      o_packed=packed, o_scales=scales)

    gsf_bits = struct.unpack("i", struct.pack("f", gsf))[0]
    nodes = [DAG_Node(AttnGate(b, h, gsf_bits), []) for h in range(HEADS) for b in range(blocks)]
    for node in nodes:
        node.instruction.signal = ("gate", node.instruction.block)
    schedule = Schedule(globs, nodes, DAG_Node(NoOp(), nodes))
    tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule))

    run_mk = lambda: mk.h3(*globs.args())
    run_mk()
    torch.cuda.synchronize()

    # not exactly 1.0: the softmax and the matmul add in a different order than torch
    packed_match = (packed == ref_packed.view(torch.uint8)).float().mean().item()
    scales_match = (scales.flatten() == ref_scales.view(torch.uint8).flatten()).float().mean().item()
    done = bool((globs.barriers[1:] == HEADS).all())  # every head signaled every block once
    ok = packed_match > 0.99 and scales_match > 0.99 and done
    print(f"tiles={tiles:4d}  rows={rows:6d}  ops={len(nodes):6d}  packed_match={packed_match:.6f}  "
          f"scales_match={scales_match:.6f}  signals={'ok' if done else 'WRONG'}  {'PASS' if ok else 'FAIL'}")
    print_timings(globs, AttnGate)

    # FastVideo's ops: coarse attention, the gather and addcmul, then the quantize inside to_out
    gsf_t = torch.tensor([gsf], device="cuda", dtype=torch.float32)
    fastvideo = lambda: fp4_quantize(torch.addcmul(out, coarse_rows(), gate_h).reshape(rows, HEADS * D), gsf_t)
    return ok, {"tiles": tiles, "ours": gpu_ms(run_mk), "fastvideo": gpu_ms(fastvideo)}


def main():
    mk = build()
    # 668 tiles is the real H3 sequence at 1344x768, 667 leaves the last block with one tile
    sizes = [int(t) for t in sys.argv[1:]] or [5, 64, 667, 668]
    results = [run(mk, tiles) for tiles in sizes]

    print("\ntime per call (ms), FastVideo = softmax + matmul + gather + addcmul + fp4_quantize")
    print(f"{'tiles':>6}  {'ours':>8}  {'fastvideo':>9}  {'speedup':>7}")
    for _, t in results:
        print(f"{t['tiles']:>6}  {t['ours']:>8.3f}  {t['fastvideo']:>9.3f}  {t['fastvideo'] / t['ours']:>6.2f}x")

    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
