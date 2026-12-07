# one request's 8 denoising steps and video decode as stacked bars: our one launch (final_mk.py's timeline) against
# FastVideo (nsys NVTX ranges minimax_h3.step0-7 and minimax_h3.vae)
#   python stacked_steps_plot.py <out.png> <dir with final_timeline.pt> <dir with request_nvtx_gpu_proj_trace.csv> [title]
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import final_timeline as ft
from step_compare import fastvideo_parts

INK, GRID = "#191919", "#e6e6e6"
STEPS = plt.get_cmap("Blues")(np.linspace(0.35, 0.9, 8))  # one hue, light to dark: step 0 to 7
DECODE = "#f47230"


def launch_parts(path):
    """ms per part, tiled so they add up to the launch: step s ends when its last instruction does, the decoder at the
    launch's end (the next part's first instructions overlap the end of the one before)"""
    d = ft.load(path)
    in_step = d["grp"] <= ft.DIT
    ends = [d["t1"][in_step & (d["step"] == s)].max() for s in range(d["steps"])] + [d["t1"][~in_step].max()]
    ends = np.maximum.accumulate(ends)
    return list(np.diff([0.0, *ends]))  # ft.load times are ms from the launch's start


def main():
    out, mk_dir, fv_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    title = sys.argv[4] if len(sys.argv) > 4 else "8 Denoising Steps and the Video Decoder (1344x768, 5 s)"
    rows = [("Our Megakernel", [v / 1e3 for v in launch_parts(mk_dir / "final_timeline.pt")]),
            ("FastVideo", [v / 1e3 for v in fastvideo_parts(fv_dir / "request_nvtx_gpu_proj_trace.csv")])]
    names = [f"step {s}" for s in range(8)] + ["decoder"]
    for label, parts in rows:
        print(f"{label:15}", " ".join(f"{p:.2f}" for p in parts), f"= {sum(parts):.2f} s")

    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=170)
    for y, (label, parts) in enumerate(rows):
        left = 0.0
        for i, p in enumerate(parts):
            color = DECODE if i == 8 else STEPS[i]
            ax.barh(y, p, left=left, height=0.56, color=color, edgecolor="white", linewidth=1.5)
            if p > 1.2:
                ax.text(left + p / 2, y, f"{names[i]}\n{p:.1f} s", ha="center", va="center", fontsize=8,
                        color="white" if i >= 4 or i == 8 else INK)
            left += p
        ax.text(left + 0.3, y, f"{left:.1f} s", va="center", fontsize=11, color=INK, fontweight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(sum(p) for _, p in rows) * 1.1)
    ax.set_xlabel("Time (s)", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK, labelsize=9)
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
