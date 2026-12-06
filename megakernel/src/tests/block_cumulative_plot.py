# DiT block 0, stage by stage: FastVideo's running total of kernel time and launch gaps (nsys) against when the megakernel's last
# instruction of each stage finishes (its per-instruction timings), with the time each stage saves as bars
#   python block_cumulative_plot.py <out.png> <dir with request_cuda_gpu_trace.csv and megakernel_block0.pt>
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

from speedup_waterfall import MK_GHZ, OPCODE, label

ST = ["norm1", "qkv", "select", "sparse", "gate", "out", "norm2", "fc1", "fc2"]
LABELS = ["norm1", "QKV + gate,\npool, quant", "select", "sparse\nattention", "coarse\ngate", "out\nproj", "norm2", "FC1",
          "FC2"]
STAGE = {"quant": "qkv", "outside": "norm1"}  # our quant op is part of the QKV stage; FastVideo's tile layout precedes norm1


def main():
    out, run = Path(sys.argv[1]), Path(sys.argv[2])
    rows = list(csv.DictReader(open(run / "request_cuda_gpu_trace.csv")))
    start = [int(r["Start (ns)"]) for r in rows]
    # each kernel's time plus the launch gap after it (to the next kernel's start), so the stages add up to the block's span
    span = [b - a for a, b in zip(start, start[1:])] + [int(rows[-1]["Duration (ns)"])]
    fv = dict.fromkeys(ST, 0.0)
    for (op, _), ns in zip(label([r["Name"] for r in rows]), span):
        fv[STAGE.get(op, op)] += ns / 1e6
    d = torch.load(run / "megakernel_block0.pt", map_location="cpu")
    op, w5, s, e = (d[k].long().numpy() for k in ("opcode", "word5", "start", "end"))
    valid = op > 0
    name = lambda o, w: ("norm1" if w == 0 else "norm2") if o == 3 else OPCODE.get(o, "")
    names = np.array([[STAGE.get(name(o, w), name(o, w)) for o, w in zip(a, b)] for a, b in zip(op, w5)])
    end = [(e[valid & (names == n)].max() - s[valid].min()) / (MK_GHZ * 1e6) for n in ST]

    CF = list(np.cumsum([fv[n] for n in ST]))
    CO = list(np.maximum.accumulate(end))  # the block has reached a stage once that stage and every one before it is done
    add = [b - a for a, b in zip([0] + CO, CO)]
    diff = [fv[n] - a for n, a in zip(ST, add)]

    INK, INK2, NOTE, GRID, B, O, POS, NEG = "#191919", "#666666", "#999999", "#e7e7e7", "#257de0", "#f47230", "#008a17", "#ec4647"
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11})
    fig, ax = plt.subplots(figsize=(12, 6.6), dpi=180)
    x, last = list(range(len(ST))), len(ST) - 1
    ax.bar(x, diff, width=.38, color=[POS if v > 0 else NEG for v in diff], zorder=2)
    for i, v in enumerate(diff):
        ax.annotate(f"{v:+.1f}".replace("-", "−"), (i, min(v, 0)), xytext=(0, -4), textcoords="offset points",
                    ha="center", va="top", color=INK2, fontsize=10)
    for y, col, lab in ((CO, O, "Our Megakernel"), (CF, B, "FastVideo")):
        ax.plot(x, y, color=col, lw=2, marker="o", ms=8, mec="white", mew=2, label=lab, zorder=3)
    ax.text(last + .2, CF[-1], f"FastVideo\n{CF[-1]:.1f} ms", va="center", color=INK, weight="bold")
    ax.text(last + .2, CO[-1], f"Our Megakernel\n{CO[-1]:.1f} ms", va="center", color=INK, weight="bold")
    for i in (1, 3, 5, 7):
        ax.annotate(f"{CF[i]:.1f}", (i, CF[i]), xytext=(0, 10), textcoords="offset points", ha="center", color=INK2, fontsize=10)
        ax.annotate(f"{CO[i]:.1f}", (i, CO[i]), xytext=(8, -18), textcoords="offset points", ha="left", color=INK2, fontsize=10)
    ax.axhline(0, color="#8a8a8a", lw=1.2, zorder=2.5)
    ax.set_xticks(x, LABELS)
    ax.set_xlim(-.5, last + 1.35)
    ax.set_ylim(-10, 80)
    ax.set_yticks(range(-10, 81, 10))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}".replace("-", "−"))
    ax.set_ylabel("Time (ms): lines are cumulative, bars are per stage", color=INK2)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + [Patch(color=POS), Patch(color=NEG)], l + ["Time saved by Our Megakernel", "Time lost by Our Megakernel"],
              loc="upper left", facecolor="white", edgecolor="none", framealpha=1, labelcolor=INK2)
    fig.text(.07, .955, "One Transformer Block Timing Measurements Using Minimax H3 Weights (1344x768 Video)", fontsize=15,
             weight="bold", color=INK)
    fig.subplots_adjust(left=.07, right=.985, top=.925, bottom=.09)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("fastvideo", [round(float(v), 1) for v in CF], "\nours     ", [round(float(v), 1) for v in CO],
          "\nsaved    ", [round(float(v), 2) for v in diff], round(float(sum(diff)), 2))


if __name__ == "__main__":
    main()
