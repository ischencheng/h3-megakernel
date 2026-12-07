# test for the decoder int8 gemm op (DEC_GEMM) against stages/video_decoder/kernels.cu

import struct
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parents[1]
sys.path[:0] = [str(SRC), str(SRC / "tests"), str(ROOT / "stages" / "video_decoder")]

import fused_block
from instructions import DEC_BLOCKS, DEC_OUT, DEC_QKV, DEC_W1, DEC_W2, DEC_W_ROWS, DecGemm, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions
from build import build
from vsa_select import gpu_ms

TILES, TOKENS = 28, 1797  # one 1344x768 decoder call
ROWS, H, F = TILES * TOKENS, 2048, 8192
EPS = 1e-6
BLOCK = 1  # the second block, so the weight offsets are tested


def f32_bits(x):
    return struct.unpack("i", struct.pack("f", x))[0]


def i8(*shape):
    return torch.randint(-128, 128, shape, dtype=torch.int8, device="cuda")


def main():
    mk, ref = build(), fused_block.ext()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    a, a_ffn = i8(ROWS, H), i8(ROWS, F)
    s, s_ffn = (torch.rand(ROWS, device=dev) * 0.02 + 1e-3 for _ in range(2))
    w, w_ffn = i8(2 * DEC_W_ROWS, H), i8(2 * H, F)
    channels = DEC_BLOCKS * (DEC_W_ROWS + H)
    wscale = torch.rand(channels, device=dev) * 1e-3 + 1e-4
    wbias = torch.randn(channels, device=dev) * 0.1
    gate = torch.randn(2 * DEC_BLOCKS, H, device=dev) * 0.5
    cos, sin = (torch.rand(ROWS, 48, device=dev) * 2 - 1 for _ in range(2))
    x0 = torch.randn(ROWS, H, device=dev)
    x = x0.clone()
    q, k, v = (torch.zeros(2 * TILES, TOKENS, 32, 64, dtype=torch.half, device=dev) for _ in range(3))
    h = torch.zeros(ROWS, F, dtype=torch.half, device=dev)
    globs = H3Globals(device=dev, dec_x=x, dec_a=a.view(torch.uint8), dec_s=s, dec_a_ffn=a_ffn.view(torch.uint8),
                      dec_s_ffn=s_ffn, dec_q=q, dec_k=k, dec_v=v, dec_h=h, dec_w=w.view(torch.uint8),
                      dec_w_ffn=w_ffn.view(torch.uint8), dec_wscale=wscale, dec_wbias=wbias, dec_gate=gate,
                      dec_cos=cos, dec_sin=sin)

    base = BLOCK * DEC_W_ROWS
    lin = lambda lo, hi: (w[base + lo:base + hi], wscale[base + lo:base + hi], wbias[base + lo:base + hi])
    w2_at = DEC_BLOCKS * DEC_W_ROWS + BLOCK * H
    w2 = (w_ffn[BLOCK * H:(BLOCK + 1) * H], wscale[w2_at:w2_at + H], wbias[w2_at:w2_at + H])
    half_buffer = lambda t: t[TILES:].view(ROWS, H)  # buffer 1

    # (name, linear, output columns, reference call, outputs to compare)
    cases = [
        ("qkv", DEC_QKV, 3 * H, lambda xr: ref.gemm_qkv(a, s, *lin(0, 3 * H), cos, sin, EPS),
         lambda: [half_buffer(t) for t in (q, k, v)]),
        ("out", DEC_OUT, H, lambda xr: [ref.gemm_residual(a, s, *lin(3 * H, 4 * H), gate[2 * BLOCK], xr), xr][1:],
         lambda: [x]),
        ("w1", DEC_W1, 2 * F, lambda xr: [ref.gemm_swiglu(a, s, *lin(4 * H, 4 * H + 2 * F))], lambda: [h]),
        ("w2", DEC_W2, H, lambda xr: [ref.gemm_residual(a_ffn, s_ffn, *w2, gate[2 * BLOCK + 1], xr), xr][1:],
         lambda: [x]),
    ]
    only = sys.argv[1:]  # e.g. `dec_gemm.py w1` under ncu: those linears, one launch each, no timing
    ok_all, timings = True, []
    for name, linear, cols, reference, outputs in cases:
        if only and name not in only:
            continue
        nodes = [DAG_Node(DecGemm(linear, m, n, BLOCK, f32_bits(EPS), 1), [])
                 for m in range((ROWS + 255) // 256) for n in range(cols // 128)]  # 256 x 128 tiles
        tensorize_instructions(globs, assign_to_sms("rr", schedule=Schedule(globs, nodes, DAG_Node(NoOp(), nodes))))
        ours = lambda: mk.h3(*globs.args())
        x.copy_(x0)
        ours()
        torch.cuda.synchronize()
        xr = x0.clone()
        expect = reference(xr)
        same = [(o == e).float().mean().item() for o, e in zip(outputs(), expect)]
        ok = all(m == 1.0 for m in same)
        ok_all &= ok
        print(f"{name:4s}  rows={ROWS}  cols={cols}  ops={len(nodes)}  bitwise_match={','.join(f'{m:.6f}' for m in same)}  "
              f"{'PASS' if ok else 'FAIL'}")
        if not only:
            timings.append((name, gpu_ms(ours), gpu_ms(lambda: reference(xr))))

    print("\ntime per call (ms), one 1344x768 decoder call")
    print(f"{'linear':>6}  {'ours':>8}  {'kernels.cu':>10}")
    for name, ours_ms, ref_ms in timings:
        print(f"{name:>6}  {ours_ms:>8.3f}  {ref_ms:>10.3f}")
    if not ok_all:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
