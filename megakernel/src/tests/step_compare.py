# each denoising step and the video decode, one launch (final_mk.py's timeline) against FastVideo (nsys NVTX ranges
# minimax_h3.step0-7 and minimax_h3.vae of its own request), one panel per size
#   python step_compare.py <out.png> <label>=<dir with final_timeline.pt>[,<dir with request_nvtx_gpu_proj_trace.csv>] ...
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import final_timeline as ft

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MK, FV = "#257de0", "#f47230"  # categorical slots 1 and 2


def fastvideo_parts(path):
    """ms of each of FastVideo's steps and its video decode, the earliest instance of each range (its own request)"""
    rows = list(csv.DictReader(open(path)))
    key = lambda part: next(k for k in rows[0] if part in k)
    name, start, dur = key("Name"), key("Projected Start"), key("Projected Duration")
    first = {}
    for r in rows:
        n = r[name].split(":")[-1].strip()
        s = int(r[start])
        if n not in first or s < first[n][0]:
            first[n] = (s, int(r[dur]) / 1e6)
    steps = sorted(int(n[len("minimax_h3.step"):]) for n in first if n.startswith("minimax_h3.step"))
    return [first[f"minimax_h3.step{s}"][1] for s in steps] + [first["minimax_h3.vae"][1]]


def launch_parts(path):
    """ms of each step (its DIT_STEPs, blocks and head: first start to last end) and of the decoder in the launch"""
    d = ft.load(path)
    in_step = d["grp"] <= ft.DIT
    out = [d["t1"][in_step & (d["step"] == s)].max() - d["busy0"][in_step & (d["step"] == s)].min()
           for s in range(d["steps"])]
    return out + [d["t1"][~in_step].max() - d["busy0"][~in_step].min()], d["launch_ms"]


def main():
    out = Path(sys.argv[1])
    runs = [a.split("=", 1) for a in sys.argv[2:]]
    fig, axes = plt.subplots(1, len(runs), figsize=(max(4.6 * len(runs), 9), 4.6 if len(runs) > 1 else 5.4), dpi=150, sharey=False)
    axes = np.atleast_1d(axes)
    print(f"{'size':14} {'part':8} {'one launch ms':>14} {'FastVideo ms':>13}")
    for ax, (label, run) in zip(axes, runs):
        mk_dir, fv_dir = (run.split(",") + [run])[:2]  # FastVideo's nsys from the same run unless another is given
        mk, launch = launch_parts(Path(mk_dir) / "final_timeline.pt")
        fv = fastvideo_parts(Path(fv_dir) / "request_nvtx_gpu_proj_trace.csv")
        names = [f"s{s}" for s in range(len(mk) - 1)] + ["decode"]
        y = np.arange(len(names))
        ax.barh(y - 0.2, mk, height=0.36, color=MK, label="one launch")
        ax.barh(y + 0.2, fv, height=0.36, color=FV, label="FastVideo")
        for i, (a, b) in enumerate(zip(mk, fv)):
            ax.text(max(a, b), i, f"  {a:.0f} / {b:.0f}", va="center", fontsize=7, color=INK)
            print(f"{label:14} {names[i]:8} {a:14.1f} {b:13.1f}")
        print(f"{label:14} {'total':8} {sum(mk):14.1f} {sum(fv):13.1f}   (launch {launch:.0f} ms, its steps overlap)")
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0, max(max(mk), max(fv)) * 1.45)
        ax.set_title(f"{label}: {sum(mk) / 1e3:.2f} s vs {sum(fv) / 1e3:.2f} s", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("ms (one launch / FastVideo)", color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    one = len(runs) == 1  # one panel: the title wraps, the legend goes under it
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=2,
               **({"loc": "upper left", "bbox_to_anchor": (0.01, 0.92)} if one else {"loc": "upper right"}))
    fig.suptitle("Each denoising step and the video decode: one launch against FastVideo's kernels (nsys)." + ("\n" if one else " ") +
                 "FastVideo's decode is its whole VAE decode; the launch's, its decoder input and 26 blocks",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9 if one else 0.93))
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
