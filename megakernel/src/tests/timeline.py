"""When each kind of instruction ran in one launch, from the cycle counts in globs.timings
(slots in megakernel/include/util.cuh: consumer warp w 11 + 2w / 12 + 2w, storer end 10, producers done 45)"""

import torch


def print_timeline(g, launch, stages):
    """stages: [(name, mask over instructions [SMs, n] -> bool)], in the order they run"""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    launch()
    end.record()
    torch.cuda.synchronize()
    total = start.elapsed_time(end)

    t, ins = g.timings.cpu().double(), g.instructions.cpu()
    first, last = t[..., 11:27:2].amin(-1), t[..., 12:28:2].amax(-1)
    ready = torch.maximum(first, t[..., 45])
    done = torch.maximum(last, t[..., 10])
    ms = total / done[ins[..., 0] != 0].max().item()
    sms = t.shape[0]
    print(f"\n  timeline of one launch, {total:.3f} ms. work / wait = average per SM")
    print(f"  {'stage':>10}  {'ops':>6}  {'first start':>11}  {'last end':>8}  {'work':>7}  {'wait':>7}  {'work %':>6}")
    for name, fn in stages:
        mask = fn(ins)
        if not mask.any():
            continue
        work = (last - ready)[mask].sum().item() * ms / sms
        wait = (ready - first)[mask].sum().item() * ms / sms
        print(f"  {name:>10}  {int(mask.sum()):>6}  {ready[mask].min().item() * ms:>11.3f}  {done[mask].max().item() * ms:>8.3f}  "
              f"{work:>7.3f}  {wait:>7.3f}  {100 * work / total:>5.1f}%", flush=True)
