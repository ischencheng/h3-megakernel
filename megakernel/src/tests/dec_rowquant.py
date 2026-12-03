# test for the decoder rowquant op (DEC_ROWQUANT) against stages/video_decoder/kernels.cu

import struct
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parents[1]
sys.path[:0] = [str(SRC), str(SRC / "tests"), str(ROOT / "stages" / "video_decoder")]

import fused_block
from instructions import DEC_H, DEC_O, DEC_X_NORM1, DEC_X_NORM2, DecRowquant, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions
from build import build
from vsa_select import gpu_ms

TILES, TOKENS = 28, 1797  # one 1344x768 decoder call
ROWS = TILES * TOKENS
EPS = 1e-6


def f32_bits(x):
    return struct.unpack("i", struct.pack("f", x))[0]


def run(mk, ref, name, source):
    x = torch.randn(ROWS, 2048, device="cuda") * 4
    o = torch.randn(ROWS, 2048, device="cuda").half()
    h = (torch.randn(ROWS, 8192, device="cuda") * 2).half()
    norm = 1 + 0.1 * torch.randn(2, 2048, device="cuda")
    ffn = source == DEC_H
    a = torch.zeros(ROWS, 8192 if ffn else 2048, dtype=torch.uint8, device="cuda")
    s = torch.zeros(ROWS, device="cuda")
    out = {"dec_a_ffn": a, "dec_s_ffn": s} if ffn else {"dec_a": a, "dec_s": s}
    globs = H3Globals(device=x.device, dec_x=x, dec_o=o.view(TILES, TOKENS, 32, 64), dec_h=h, dec_norm=norm, **out)
    nodes = [DAG_Node(DecRowquant(r, 128, source, 0, f32_bits(EPS)), []) for r in range(0, ROWS, 128)]
    tensorize_instructions(globs, assign_to_sms("rr", schedule=Schedule(globs, nodes, DAG_Node(NoOp(), nodes))))

    def ours():
        mk.h3(*globs.args())
    ours()
    torch.cuda.synchronize()

    rows, w = {DEC_X_NORM1: (x, norm[0]), DEC_O: (o, None), DEC_X_NORM2: (x, norm[1]), DEC_H: (h, None)}[source]
    theirs = lambda: ref.rowquant(rows, w, EPS if w is not None else 0.0)
    ref_a, ref_s = theirs()
    same_a = (a.view(torch.int8) == ref_a).float().mean().item()
    same_s = (s == ref_s).float().mean().item()
    ok = same_a == 1.0 and same_s == 1.0
    print(f"{name:12s}  rows={ROWS}  ops={len(nodes)}  int8_match={same_a:.6f}  scale_match={same_s:.6f}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok, {"case": name, "ours": gpu_ms(ours), "kernels.cu": gpu_ms(theirs)}


def main():
    mk, ref = build(), fused_block.ext()
    cases = [("x, norm1", DEC_X_NORM1), ("attn out", DEC_O), ("x, norm2", DEC_X_NORM2), ("swiglu out", DEC_H)]
    results = [run(mk, ref, *case) for case in cases]

    print("\ntime per call (ms), one 1344x768 decoder call")
    print(f"{'case':>12}  {'ours':>8}  {'kernels.cu':>10}")
    for _, t in results:
        print(f"{t['case']:>12}  {t['ours']:>8.3f}  {t['kernels.cu']:>10.3f}")
    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
