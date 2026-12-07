"""Bubbles of the video decoder's blocks in one launch: SM queues dealt round robin against simulated list scheduling
(decoder.assign), and rowquants on 128, 64 or 32 rows. Every arm computes the same rows the same way, so dec_x must come
out the same bit for bit.
For each: time per call, the share of SM time spent not working, and per step the work and the wait, averaged over SMs.

usage: python dec_bubbles.py [tiles] [blocks]    (12 tiles = one 832x480 decoder call, 28 = 1344x768)
"""

import os
import sys

import torch

import dec_block as dec  # puts megakernel/src and stages/video_decoder on sys.path
from build import build
from decoder import DEC_COSTS, assign, cost_key, decoder_rows, decoder_schedule
from instructions import DEC_BLOCKS, H3Globals
from scheduler import set_queues, tensorize_instructions
from vsa_select import gpu_ms

STEPS = [("rowquant norm1", ("rowquant", 0)), ("gemm qkv", ("gemm", 0)), ("attn", ("attn", None)),
         ("rowquant o", ("rowquant", 1)), ("gemm out", ("gemm", 1)), ("rowquant norm2", ("rowquant", 2)),
         ("gemm w1", ("gemm", 2)), ("rowquant h", ("rowquant", 3)), ("gemm w2", ("gemm", 3))]


def key_of(words):
    """cost_key of a serialized instruction: opcode 14 rowquant (source word 3), 15 gemm (linear word 1), 16 attn"""
    op = int(words[0])
    return {14: ("rowquant", int(words[3])), 15: ("gemm", int(words[1])), 16: ("attn", None)}.get(op)


def report(name, g, launch, steps_per_call=1):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    launch()
    end.record()
    torch.cuda.synchronize()
    total = start.elapsed_time(end)
    t, ins = (g.timings.cpu().long() & 0xffffffff).double(), g.instructions.cpu()  # cycles wrap past 2^31: unsigned
    if os.environ.get("H3MK_BUBBLES_DUMP"):  # per instruction: opcode, start, inputs ready, end (cycles), for a chart
        dump = os.environ["H3MK_BUBBLES_DUMP"]
        saved = torch.load(dump) if os.path.exists(dump) else {}
        saved[name] = (ins[..., 0].clone(), t[..., 11:27:2].amin(-1), torch.maximum(t[..., 11:27:2].amin(-1), t[..., 45]),
                       t[..., 12:28:2].amax(-1), total)
        torch.save(saved, dump)
    first, last = t[..., 11:27:2].amin(-1), t[..., 12:28:2].amax(-1)
    ready = torch.maximum(first, t[..., 45])
    real = ins[..., 0] != 0
    ms = total / (last[real].max().item() - first[real].min().item())
    sms = ins.shape[0]
    idle = 1 - ((last - ready) * real).sum().item() * ms / (total * sms)
    op = ins[..., 0]
    kind = torch.where(op == 14, ins[..., 3], torch.where(op == 15, ins[..., 1], -1))  # see key_of
    print(f"\n  {name}: {total:.3f} ms per call, SM time not working {100 * idle:.1f}%")
    print(f"  {'step':>15}  {'work':>7}  {'wait':>7}   (ms per call, averaged over SMs)")
    costs = {}
    for step, key in STEPS:
        kind_ok = (kind == key[1]) if key[1] is not None else torch.ones_like(real)
        mask = (op == {"rowquant": 14, "gemm": 15, "attn": 16}[key[0]]) & kind_ok & real
        if not mask.any():
            continue
        work = (last - ready)[mask].sum().item() * ms / sms
        wait = (ready - first)[mask].sum().item() * ms / sms
        costs[key] = (last - ready)[mask].mean().item() * ms
        print(f"  {step:>15}  {work:7.3f}  {wait:7.3f}")
    return total, idle, costs


def main():
    tiles = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    blocks = int(sys.argv[2]) if len(sys.argv) > 2 else DEC_BLOCKS
    dev = torch.device("cuda")
    dec.TILES, dec.ROWS, dec.BLOCKS = tiles, tiles * dec.TOKENS, blocks  # dec_block's helpers read these
    torch.manual_seed(0)
    w = dec.weights(dev)
    x0 = torch.randn(dec.ROWS, dec.H, device=dev)
    angle = torch.rand(dec.ROWS, 24, device=dev) * 6.28
    eps = ([(dec.NORM_EPS, dec.NORM_EPS)] * DEC_BLOCKS, [dec.QK_EPS] * DEC_BLOCKS)
    mk = build()

    def make(mode, costs=None, rq_rows=128):
        g = H3Globals(device=dev, **w, **dec.buffers(dev, x0, angle))
        schedule = decoder_schedule(g, tiles, dec.TOKENS, blocks, *eps, rq_rows=rq_rows)
        tensorize_instructions(g, assign(schedule, mode, costs))

        def launch():
            g.dec_x.copy_(x0)
            mk.h3(*g.args())
        launch()
        torch.cuda.synchronize()
        return g, launch

    def copied(mode, rq_rows=128):  # blocks 0 and 1 scheduled, the rest copied (decoder.decoder_rows), as it runs
        g = H3Globals(device=dev, **w, **dec.buffers(dev, x0, angle))
        set_queues(g, *decoder_rows(g, tiles, dec.TOKENS, blocks, *eps, rq_rows=rq_rows, mode=mode))

        def launch():
            g.dec_x.copy_(x0)
            mk.h3(*g.args())
        launch()
        torch.cuda.synchronize()
        return g, launch

    arms = {"rr": make("rr"), "sim": make("sim"), "sim, rowquant 64 rows": make("sim", rq_rows=64),
            "sim, rowquant 32 rows": make("sim", rq_rows=32), "sim, blocks copied": copied("sim"),
            "rr, blocks copied": copied("rr")}
    ref = arms["rr"][0].dec_x.clone()
    ok = all(torch.equal(g.dec_x, ref) for g, _ in arms.values()) and bool(torch.isfinite(ref).all())
    print(f"{tiles} tiles x {dec.TOKENS} tokens, {blocks} blocks in one launch: dec_x the same: {ok}  "
          f"{'PASS' if ok else 'FAIL'}")
    results = {}
    for arm, (g, launch) in arms.items():
        ms = gpu_ms(launch, warmup=2, iters=5)
        _, idle, costs = report(arm, g, launch)
        results[arm] = (ms, idle, costs)
    measured = results["rr"][2]
    g, launch = make("sim", measured)
    ok_m = torch.equal(g.dec_x, ref)
    ms = gpu_ms(launch, warmup=2, iters=5)
    _, idle, _ = report("sim, measured costs", g, launch)
    results["sim, measured costs"] = (ms, idle, None)
    print(f"  dec_x the same: {ok_m}  {'PASS' if ok_m else 'FAIL'}")
    print("  measured ms per instruction:", {k: round(v, 4) for k, v in measured.items()}, " DEC_COSTS:", DEC_COSTS)

    print(f"\n{tiles} tiles, {blocks} blocks, ms per call (timed launches), SM time not working")
    base = results["rr"][0]
    for arm, (ms, idle, _) in results.items():
        print(f"  {arm:>20}  {ms:8.3f}  {100 * idle:5.1f}%  {base / ms:5.3f}x")
    if not (ok and ok_m):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
