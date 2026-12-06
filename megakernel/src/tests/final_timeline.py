# the whole one-launch request on one timeline (baseline/final_mk.py, fastvideo_capacity.py --timeline): every SM's
# work by stage over the launch, each denoising step's SM use against the others, and each step's length and idle
#   python final_timeline.py <final_timeline.pt> [out.png]
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# opcodes (megakernel/src/h3.cuh) to stages, colored in the fixed categorical order
GROUPS = [("norm", (3,)), ("QKV", (9,)), ("attention", (5, 6, 7, 8, 13)), ("out", (10,)), ("FC1", (11,)),
          ("FC2", (12,)), ("head + DIT_STEP", (17, 19)), ("video decoder", (14, 15, 16, 18))]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STEP_RAMP = ["#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # step 0 -> 7
DIT = 6  # groups below this, and head + DIT_STEP, belong to a denoising step


def load(path):
    d = torch.load(path)
    lens = d["lens"]
    group_of = np.full(256, -1, np.int8)
    for g, (_, ops) in enumerate(GROUPS):
        group_of[list(ops)] = g
    sm, grp, step, t0, t1, busy0 = [], [], [], [], [], []
    for s, n in enumerate(lens):
        st = d["start"][s, :n].numpy().astype(np.int64) & 0xffffffff
        jump = np.diff(st)
        jump = (jump + 2**31) % 2**32 - 2**31  # the 32-bit clock wraps about every 1.7 s: unwrap along the SM's queue
        start = st[0] + np.concatenate([[0], np.cumsum(jump)])
        g = group_of[d["opcode"][s, :n].numpy()]
        keep = g >= 0
        sm.append(np.full(keep.sum(), s, np.int32))
        grp.append(g[keep])
        step.append(d["step"][s, :n].numpy()[keep].astype(np.int8))
        t0.append(start[keep])
        t1.append(start[keep] + d["dur"][s, :n].numpy()[keep])
        busy0.append(start[keep] + d["wait"][s, :n].numpy()[keep])  # working from inputs ready
    sm, grp, step, t0, t1, busy0 = map(np.concatenate, (sm, grp, step, t0, t1, busy0))
    base = t0.min()
    ms = d["launch_ms"] / (t1.max() - base)  # ms per cycle, from the launch's own CUDA events
    return dict(sm=sm, grp=grp, step=step, t0=(t0 - base) * ms, t1=(t1 - base) * ms,
                busy0=(np.minimum(busy0, t1) - base) * ms, sms=len(lens), launch_ms=d["launch_ms"], steps=d["steps"])


def raster(d, width):
    """per SM and time bin: the stage with the most busy time there, and the bin's busy fraction"""
    total = d["t1"].max()
    bins = (np.minimum((d["busy0"] + d["t1"]) / 2, total - 1e-9) / total * width).astype(np.int64)
    busy = np.zeros((d["sms"], width, len(GROUPS)))
    np.add.at(busy, (d["sm"], bins, d["grp"]), d["t1"] - d["busy0"])
    frac = np.clip(busy.sum(-1) / (total / width), 0, 1)
    rgb = np.array([to_rgb(c) for c in COLORS])[busy.argmax(-1)]
    return 1 - frac[..., None] * (1 - rgb), total  # blended over the white surface by busy fraction


def main():
    path = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else path.with_suffix(".png")
    d = load(path)
    steps, sms = d["steps"], d["sms"]
    in_step = d["grp"] <= DIT

    # each step's span (its DIT_STEPs, blocks and head) and SM time used inside its own work
    rows = []
    for s in range(steps):
        m = in_step & (d["step"] == s)
        a, b = d["busy0"][m].min(), d["t1"][m].max()
        rows.append((f"step {s}", a, b, (d["t1"][m] - d["busy0"][m]).sum()))
    m = ~in_step
    rows.append(("decoder", d["busy0"][m].min(), d["t1"][m].max(), (d["t1"][m] - d["busy0"][m]).sum()))

    fig = plt.figure(figsize=(16, 10), dpi=150)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1.6, 1], hspace=0.38, wspace=0.18)

    ax = fig.add_subplot(grid[0, :])
    img, total = raster(d, 2400)
    ax.imshow(img, aspect="auto", interpolation="nearest", extent=(0, total, sms, 0))
    for name, a, b, _ in rows:
        ax.axvline(a, color=MUTED, lw=0.6, ls=(0, (3, 3)))
        ax.text((a + b) / 2, 1.01, name.replace("step ", "s"), ha="center", va="bottom", fontsize=8, color=INK,
                transform=ax.get_xaxis_transform())
    ax.set(xlim=(0, total), ylim=(sms, 0), xlabel="time in the launch (ms)", ylabel="SM")
    ax.set_title(f"One launch: {steps} denoising steps x 50 DiT blocks and the video decoder, {d['launch_ms']:.0f} ms, "
                 f"{sms} SMs (white = idle)", loc="left", fontsize=11, color=INK, pad=18)
    ax.legend(handles=[Patch(color=c, label=n) for (n, _), c in zip(GROUPS, COLORS)], ncol=len(GROUPS),
              loc="upper left", bbox_to_anchor=(0, -0.13), frameon=False, fontsize=8)

    # each step's share of SMs busy with its own work, against time since the step began
    ax = fig.add_subplot(grid[1, 0])
    for s in range(steps):
        m = in_step & (d["step"] == s)
        a, b = rows[s][1], rows[s][2]
        fine, per = 0.05, 40  # busy SMs counted every 0.05 ms, averaged over 2 ms
        n = int((b - a) / fine) + 1
        change = np.zeros(n + 2)
        np.add.at(change, ((d["busy0"][m] - a) / fine).astype(np.int64), 1)
        np.add.at(change, ((d["t1"][m] - a) / fine).astype(np.int64), -1)
        active = np.cumsum(change)[:n // per * per].reshape(-1, per).mean(1)
        ax.plot((np.arange(len(active)) + 0.5) * fine * per, active / sms, color=STEP_RAMP[s], lw=2, label=f"step {s}")
    ax.set(xlabel="time since the step began (ms)", ylabel="share of SMs busy with the step", ylim=(0, 1.02))
    ax.set_title("Each step's SM use", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center")

    # each step's length, labeled with its idle share
    ax = fig.add_subplot(grid[1, 1])
    names = [r[0] for r in rows]
    spans = [r[2] - r[1] for r in rows]
    bars = ax.barh(names, spans, color=STEP_RAMP[:steps] + [COLORS[-1]], height=0.6)
    for bar, (name, a, b, used) in zip(bars, rows):
        idle = 1 - used / (sms * (b - a))
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f"  {b - a:.0f} ms, {100 * idle:.0f}% idle",
                va="center", fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set(xlabel="span (ms), first start to last end", xlim=(0, max(spans) * 1.45))
    ax.set_title("Each step's length", loc="left", fontsize=10, color=INK)

    for a in fig.axes:
        a.tick_params(colors=MUTED, labelsize=8)
        a.xaxis.label.set_color(MUTED)
        a.yaxis.label.set_color(MUTED)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
    fig.axes[1].grid(color=GRID, lw=0.6)
    fig.savefig(out, bbox_inches="tight", facecolor="white")

    print(f"{'part':10} {'start ms':>9} {'end ms':>9} {'span ms':>8} {'idle %':>7}")
    for name, a, b, used in rows:
        print(f"{name:10} {a:9.1f} {b:9.1f} {b - a:8.1f} {100 * (1 - used / (sms * (b - a))):7.1f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
