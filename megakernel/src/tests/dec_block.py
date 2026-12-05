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


STEPS = ["rowquant norm1", "gemm qkv", "attn", "rowquant o", "gemm out", "rowquant norm2", "gemm w1", "rowquant h",
         "gemm w2"]  # the order of one block


def reference(ref, w, b, x, mark=lambda name: None):
    # kernels.cu for the rowquants and gemms, pytorch's attention in fp16; mark(step) after each step
    base, w2_at = b * DEC_W_ROWS, DEC_BLOCKS * DEC_W_ROWS + b * H
    lin = lambda lo, hi: (w["dec_w"][base + lo:base + hi].view(torch.int8), w["dec_wscale"][base + lo:base + hi],
                          w["dec_wbias"][base + lo:base + hi])
    xr = x["dec_x"]
    a, s = ref.rowquant(xr, w["dec_norm"][2 * b], NORM_EPS)
    mark("rowquant norm1")
    q, k, v = ref.gemm_qkv(a, s, *lin(0, 3 * H), x["dec_cos"], x["dec_sin"], QK_EPS)
    mark("gemm qkv")
    heads = lambda t: t.view(TILES, TOKENS, 32, 64).transpose(1, 2)
    o = F.scaled_dot_product_attention(heads(q), heads(k), heads(v)).transpose(1, 2).reshape(ROWS, H).contiguous()
    mark("attn")
    a, s = ref.rowquant(o, None, 0.0)
    mark("rowquant o")
    ref.gemm_residual(a, s, *lin(3 * H, 4 * H), w["dec_gate"][2 * b], xr)
    mark("gemm out")
    a, s = ref.rowquant(xr, w["dec_norm"][2 * b + 1], NORM_EPS)
    mark("rowquant norm2")
    hh = ref.gemm_swiglu(a, s, *lin(4 * H, 4 * H + 2 * F_))
    mark("gemm w1")
    a, s = ref.rowquant(hh, None, 0.0)
    mark("rowquant h")
    w2 = (w["dec_w_ffn"][b * H:(b + 1) * H].view(torch.int8), w["dec_wscale"][w2_at:w2_at + H], w["dec_wbias"][w2_at:w2_at + H])
    ref.gemm_residual(a, s, *w2, w["dec_gate"][2 * b + 1], xr)
    mark("gemm w2")


def per_step_ms(run, reps=5):
    # median over reps of each step's time, summed over the blocks; run(mark) calls mark(step) after each step
    times = {}
    for _ in range(reps):
        events = [(None, torch.cuda.Event(enable_timing=True))]
        events[0][1].record()

        def mark(name):
            events.append((name, torch.cuda.Event(enable_timing=True)))
            events[-1][1].record()
        run(mark)
        torch.cuda.synchronize()
        total = {}
        for (_, a), (name, b) in zip(events, events[1:]):
            total[name] = total.get(name, 0.0) + a.elapsed_time(b)
        for name, t in total.items():
            times.setdefault(name, []).append(t)
    return {name: sorted(t)[len(t) // 2] for name, t in times.items()}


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

    def stepped(mark=lambda name: None):
        split["dec_x"].copy_(x0)
        for g, name in zip(steps, STEPS * BLOCKS):
            mk.h3(*g.args())
            mark(name)
    stepped()
    torch.cuda.synchronize()
    same = torch.equal(one["dec_x"], split["dec_x"])

    # kernels.cu and pytorch attention, block by block
    theirs = buffers(dev, x0, angle)

    def reference_run(mark=lambda name: None):
        theirs["dec_x"].copy_(x0)
        for b in range(BLOCKS):
            reference(ref, w, b, theirs, mark)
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

    # each step alone: kernels.cu (and sdpa) against the same step as its own megakernel launch
    assert len(steps) == len(STEPS) * BLOCKS
    theirs_ms, ours_ms = per_step_ms(reference_run), per_step_ms(stepped)
    print(f"\ntime per step (ms), summed over {BLOCKS} blocks, each step launched alone")
    print(f"{'step':>16}  {'kernels.cu':>10}  {'megakernel':>10}  {'ratio':>6}")
    for name in STEPS:
        print(f"{name:>16}  {theirs_ms[name]:>10.3f}  {ours_ms[name]:>10.3f}  {ours_ms[name] / theirs_ms[name]:>5.2f}x")
    print(f"{'total':>16}  {sum(theirs_ms.values()):>10.3f}  {sum(ours_ms.values()):>10.3f}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
