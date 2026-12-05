"""Bubbles of several DiT blocks in one launch, with and without overlap between stages and blocks.

Arms, all on the same blocks and inputs, so x must come out the same bit for bit:
  wave:    every stage waits for whole rows of the stage before, blocks wait for the whole block before, round robin
  overlap: waits per head group and per row (dit_block.make_dag overlap), blocks hand over row tile by row tile
  sim:     overlap, with each SM's queue from simulate_assign instead of round robin
For each arm: time per block, the share of SM time spent not working (waiting on inputs or out of instructions), and
per stage the work and the wait, averaged over SMs.

usage: python dit_bubbles.py [832x480|1344x768|small] [layers]
"""

import os
import sys

import torch

from norm1 import build, gpu_ms  # also puts megakernel/src on sys.path, so keep it first
from dit_block import DIT_COSTS, build_layers, random_model
from instructions import (AttnGate, AttnQuant, AttnSparse, GemmFc1, GemmFc2, GemmOut, GemmQkv, NormModQuant,
                          VsaSelect)

CASES = {"small": dict(text=100, audio=50, video=(4, 8, 8)), "832x480": dict(video=(37, 15, 26)), "1344x768": {}}
STAGES = [("norm1", NormModQuant, 0), ("qkv", GemmQkv, None), ("quant", AttnQuant, None), ("select", VsaSelect, None),
          ("sparse", AttnSparse, None), ("gate", AttnGate, None), ("out", GemmOut, None), ("norm2", NormModQuant, 1),
          ("fc1", GemmFc1, None), ("fc2", GemmFc2, None)]
ARMS = {"wave": dict(mode="rr", overlap=False), "overlap": dict(mode="rr", overlap=True),
        "sim": dict(mode="sim", overlap=True)}


def spans(g):
    """per instruction: opcode, word 5, ready and end cycle (consumers' work), from globs.timings"""
    t, ins = (g.timings.cpu().long() & 0xffffffff).double(), g.instructions.cpu()  # cycles wrap past 2^31: unsigned
    first, last = t[..., 11:27:2].amin(-1), t[..., 12:28:2].amax(-1)
    ready = torch.maximum(first, t[..., 45])  # 45: the loader's wait for its inputs ended
    real = ins[..., 0] != 0
    return ins, first, ready, last, real


def report(name, g, launch, layers):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    launch()
    end.record()
    torch.cuda.synchronize()
    total = start.elapsed_time(end)
    ins, first, ready, last, real = spans(g)
    if os.environ.get("H3MK_BUBBLES_DUMP"):  # per instruction: opcode, start, inputs ready, end (cycles), for a chart
        dump = os.environ["H3MK_BUBBLES_DUMP"]
        saved = torch.load(dump) if os.path.exists(dump) else {}
        saved[name] = (ins[..., 0].clone(), first, ready, last, total)
        torch.save(saved, dump)
    t0, t1 = first[real].min().item(), last[real].max().item()
    ms = total / (t1 - t0)  # cycles to ms, the launch's span measured both ways
    sms = ins.shape[0]
    work = ((last - ready) * real).sum().item() * ms
    idle = 1 - work / (total * sms)
    print(f"\n  {name}: {total:.3f} ms for {layers} blocks, {total / layers:.3f} ms per block, "
          f"SM time not working {100 * idle:.1f}%")
    print(f"  {'stage':>7}  {'work':>7}  {'wait':>7}   (ms per block, averaged over SMs)")
    costs = {}
    for stage, op, norm in STAGES:
        mask = real & (ins[..., 0] == op.opcode())
        if norm is not None:
            mask &= ins[..., 5] == norm
        if not mask.any():
            continue
        w = (last - ready)[mask].sum().item() * ms / sms / layers
        wait = (ready - first)[mask].sum().item() * ms / sms / layers
        costs[op.opcode()] = (last - ready)[mask].mean().item() * ms
        print(f"  {stage:>7}  {w:7.3f}  {wait:7.3f}")
    # attention per query block: its key count differs per row, the same for every head
    mask = real & (ins[..., 0] == AttnSparse.opcode())
    dur, qb = (last - ready)[mask] * ms, ins[..., 2][mask]
    for b in torch.unique(qb).tolist():
        costs[(AttnSparse.opcode(), b)] = dur[qb == b].mean().item()
    return total, idle, costs


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "832x480"
    layers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    mk = build()
    models = [random_model(seed=i, **CASES[name]) for i in range(layers)]
    runs = {}
    for arm, kw in ARMS.items():
        g = build_layers(models, **kw)
        x0 = g.x.clone()

        def launch(g=g, x0=x0):
            g.x.copy_(x0)
            mk.h3(*g.args())
        launch()
        torch.cuda.synchronize()
        runs[arm] = (g, launch, g.x.clone())
    ref = runs["wave"][2]
    ok = all(torch.equal(x, ref) for _, _, x in runs.values()) and bool(torch.isfinite(ref).all())
    print(f"{name}, {layers} blocks in one launch: x the same in every arm: {ok}  {'PASS' if ok else 'FAIL'}")

    results = {}
    for arm, (g, launch, _) in runs.items():
        ms = gpu_ms(launch, warmup=2, iters=5)
        _, idle, costs = report(arm, g, launch, layers)
        results[arm] = (ms, idle, costs)
    # the same with costs measured on this shape instead of DIT_COSTS
    measured = results["wave"][2]
    g = build_layers(models, mode="sim", overlap=True, costs=measured)
    x0 = g.x.clone()

    def launch_m():
        g.x.copy_(x0)
        mk.h3(*g.args())
    launch_m()
    torch.cuda.synchronize()
    ok_m = torch.equal(g.x, ref)
    ms = gpu_ms(launch_m, warmup=2, iters=5)
    _, idle, _ = report("sim, measured costs", g, launch_m, layers)
    results["sim, measured costs"] = (ms, idle, None)
    print(f"  x the same: {ok_m}  {'PASS' if ok_m else 'FAIL'}")
    print("  measured ms per instruction:", {k: round(v, 4) for k, v in measured.items() if isinstance(k, int)},
          " DIT_COSTS:", DIT_COSTS)
    rows = sorted((k[1], v) for k, v in measured.items() if isinstance(k, tuple))
    print(f"  attention ms per query block: min {min(v for _, v in rows):.4f}, max {max(v for _, v in rows):.4f}, "
          f"first 4 {[round(v, 4) for _, v in rows[:4]]}")

    print(f"\n{name}, {layers} blocks, ms per block (timed launches), SM time not working")
    base = results["wave"][0]
    for arm, (ms, idle, _) in results.items():
        print(f"  {arm:>20}  {ms / layers:8.3f}  {100 * idle:5.1f}%  {base / ms:5.3f}x")
    if not (ok and ok_m):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
