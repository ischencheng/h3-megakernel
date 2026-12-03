# test for decoder blocks in one launch: against the same instructions launched one step at a time, and against
# kernels.cu with pytorch's attention

import sys
from itertools import groupby
from pathlib import Path

import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parents[1]
sys.path[:0] = [str(SRC), str(SRC / "tests"), str(ROOT / "stages" / "video_decoder")]

import fused_block
from decoder import decoder_schedule, deps
from instructions import DEC_BLOCKS, DEC_W_ROWS, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions
from build import build
from vsa_select import gpu_ms

TILES, TOKENS = 28, 1797  # one 1344x768 decoder call
ROWS, H, F_ = TILES * TOKENS, 2048, 8192
BLOCKS = 2  # the second block reads the first's output and swaps the q, k, v buffer
NORM_EPS, QK_EPS = 1e-6, 1e-6


def weights(dev):
    i8 = lambda *shape: torch.randint(-128, 128, shape, dtype=torch.int8, device=dev)
    channels = DEC_BLOCKS * (DEC_W_ROWS + H)
    return {
        "dec_w": i8(BLOCKS * DEC_W_ROWS, H).view(torch.uint8),
        "dec_w_ffn": i8(BLOCKS * H, F_).view(torch.uint8),
        "dec_wscale": torch.rand(channels, device=dev) * 2e-4 + 1e-4,
        "dec_wbias": torch.randn(channels, device=dev) * 0.05,
        "dec_norm": 1 + 0.1 * torch.randn(2 * DEC_BLOCKS, H, device=dev),
        "dec_gate": torch.randn(2 * DEC_BLOCKS, H, device=dev) * 0.1,
    }


def buffers(dev, x0, angle):
    return {
        "dec_x": x0.clone(),
        "dec_cos": torch.cat([angle.cos()] * 2, 1), "dec_sin": torch.cat([angle.sin()] * 2, 1),
        "dec_q": torch.zeros(2 * TILES, TOKENS, 32, 64, dtype=torch.half, device=dev),
        "dec_k": torch.zeros(2 * TILES, TOKENS, 32, 64, dtype=torch.half, device=dev),
        "dec_v": torch.zeros(2 * TILES, TOKENS, 32, 64, dtype=torch.half, device=dev),
        "dec_o": torch.zeros(TILES, TOKENS, 32, 64, dtype=torch.half, device=dev),
        "dec_h": torch.zeros(ROWS, F_, dtype=torch.half, device=dev),
        "dec_a": torch.zeros(ROWS, H, dtype=torch.uint8, device=dev), "dec_s": torch.zeros(ROWS, device=dev),
        "dec_a_ffn": torch.zeros(ROWS, F_, dtype=torch.uint8, device=dev), "dec_s_ffn": torch.zeros(ROWS, device=dev),
    }


def reference(ref, w, b, x):
    # kernels.cu for the rowquants and gemms, pytorch's attention in fp16
    base, w2_at = b * DEC_W_ROWS, DEC_BLOCKS * DEC_W_ROWS + b * H
    lin = lambda lo, hi: (w["dec_w"][base + lo:base + hi].view(torch.int8), w["dec_wscale"][base + lo:base + hi],
                          w["dec_wbias"][base + lo:base + hi])
    xr = x["dec_x"]
    a, s = ref.rowquant(xr, w["dec_norm"][2 * b], NORM_EPS)
    q, k, v = ref.gemm_qkv(a, s, *lin(0, 3 * H), x["dec_cos"], x["dec_sin"], QK_EPS)
    heads = lambda t: t.view(TILES, TOKENS, 32, 64).transpose(1, 2)
    o = F.scaled_dot_product_attention(heads(q), heads(k), heads(v)).transpose(1, 2).reshape(ROWS, H).contiguous()
    a, s = ref.rowquant(o, None, 0.0)
    ref.gemm_residual(a, s, *lin(3 * H, 4 * H), w["dec_gate"][2 * b], xr)
    a, s = ref.rowquant(xr, w["dec_norm"][2 * b + 1], NORM_EPS)
    hh = ref.gemm_swiglu(a, s, *lin(4 * H, 4 * H + 2 * F_))
    a, s = ref.rowquant(hh, None, 0.0)
    w2 = (w["dec_w_ffn"][b * H:(b + 1) * H].view(torch.int8), w["dec_wscale"][w2_at:w2_at + H], w["dec_wbias"][w2_at:w2_at + H])
    ref.gemm_residual(a, s, *w2, w["dec_gate"][2 * b + 1], xr)


def main():
    mk, ref = build(), fused_block.ext()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    w = weights(dev)
    x0 = torch.randn(ROWS, H, device=dev)
    eps = ([(NORM_EPS, NORM_EPS)] * DEC_BLOCKS, [QK_EPS] * DEC_BLOCKS)

    # one launch
    angle = torch.rand(ROWS, 24, device=dev) * 6.28  # rope angles shared by every run
    one = buffers(dev, x0, angle)
    globs = H3Globals(device=dev, **w, **one)
    schedule = decoder_schedule(globs, TILES, TOKENS, BLOCKS, *eps)
    tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule))

    def chained():
        one["dec_x"].copy_(x0)
        mk.h3(*globs.args())
    chained()
    torch.cuda.synchronize()

    # the same instructions without waits, one launch per step
    split = buffers(dev, x0, angle)
    steps = []
    nodes = decoder_schedule(H3Globals(device=dev), TILES, TOKENS, BLOCKS, *eps).dag_nodes
    step_of = lambda n: (type(n.instruction).__name__, getattr(n.instruction, "linear", getattr(n.instruction, "source", 0)))
    for _, group in groupby(nodes, key=step_of):
        g = H3Globals(device=dev, **w, **split)
        step = [DAG_Node(deps(n.instruction), []) for n in group]
        tensorize_instructions(g, assign_to_sms("rr", schedule=Schedule(g, step, DAG_Node(NoOp(), []))))
        steps.append(g)

    def stepped():
        split["dec_x"].copy_(x0)
        for g in steps:
            mk.h3(*g.args())
    stepped()
    torch.cuda.synchronize()
    same = torch.equal(one["dec_x"], split["dec_x"])

    # kernels.cu and pytorch attention, block by block
    theirs = buffers(dev, x0, angle)

    def reference_run():
        theirs["dec_x"].copy_(x0)
        for b in range(BLOCKS):
            reference(ref, w, b, theirs)
    reference_run()
    torch.cuda.synchronize()
    diff = one["dec_x"] - theirs["dec_x"]
    rel_l2 = (diff.norm() / theirs["dec_x"].norm()).item()
    ok = same and rel_l2 < 1e-2
    print(f"blocks={BLOCKS}  rows={ROWS}  instructions={len(schedule.dag_nodes)}  launches_one_step_each={len(steps)}  "
          f"one_launch_equals_step_launches={same}  rel_l2_vs_kernels.cu_and_sdpa={rel_l2:.2e}  {'PASS' if ok else 'FAIL'}")

    from timeline import print_timeline
    op = lambda code, word=None, val=None: (lambda ins: (ins[..., 0] == code) & ((ins[..., word] == val) if word else True))
    print_timeline(globs, chained, [("rowquant", op(14)), ("gemm qkv", op(15, 1, 0)), ("attn", op(16)),
                                    ("gemm out", op(15, 1, 1)), ("gemm w1", op(15, 1, 2)), ("gemm w2", op(15, 1, 3))])
    print(f"\ntime per call (ms), {BLOCKS} blocks of one 1344x768 decoder call")
    print(f"{'one launch':>26}  {gpu_ms(chained, 1, 5):.2f}")
    print(f"{'one launch per step':>26}  {gpu_ms(stepped, 1, 5):.2f}")
    print(f"{'kernels.cu + torch sdpa':>26}  {gpu_ms(reference_run, 1, 5):.2f}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
