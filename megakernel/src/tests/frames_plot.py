# whole-request time against video length: FastVideo (its own run, --swap full --arms fastvideo) and our one launch
# (--swap final --arms final final, the second request so the build is not counted), from each run's summary.json;
# x is the video's size in 832x480 frames (frames x pixels / 832x480), so a tiny canvas sits below one 480p frame
#   python frames_plot.py <out.png> <fastvideo run dir>,<our run dir> ...
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, FV, MK = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0"


def request_ms(run, arm):
    """generation time of the last request of this arm: the first is the warmup (FastVideo) or builds the launch"""
    runs = [r for r in json.load(open(Path(run) / "summary.json"))["runs"] if r["arm"] == arm]
    assert len(runs) >= 2, (run, arm, len(runs))
    return runs[-1]["generation_s"] * 1e3, runs[-1]["shape"]


def frames(run):
    return int(Path(run).name.split("-")[2])


def main():
    out, pairs = Path(sys.argv[1]), [p.split(",") for p in sys.argv[2:]]
    pts = []
    for fv_dir, mk_dir in pairs:
        fv, shape = request_ms(fv_dir, "fastvideo")
        mk, _ = request_ms(mk_dir, "final")
        w, h = map(int, shape.split("x"))
        n = frames(fv_dir)
        pts.append((n * w * h / (832 * 480), n, shape, fv, mk))
    pts.sort()
    for x, n, shape, fv, mk in pts:
        print(f"{shape} {n} frames (= {x:.1f} 480p frames): FastVideo {fv:.0f} ms, ours {mk:.0f} ms, {fv / mk:.2f}x")

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=170)
    xs = [p[0] for p in pts]
    for col, k, name in ((FV, 3, "FastVideo"), (MK, 4, "Our Megakernel")):
        ys = [p[k] for p in pts]
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=name, zorder=3)
        ax.annotate(f"{name}", (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=INK,
                    fontweight="bold")
    for x, n, shape, fv, mk in pts:
        ax.annotate(f"{fv:,.0f}", (x, fv), xytext=(0, 9), textcoords="offset points", ha="center", color=INK, fontsize=9)
        ax.annotate(f"{mk:,.0f}", (x, mk), xytext=(0, -15), textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.set_xticks(xs, [f"{n}\n({shape})" if shape != "832x480" else f"{n}" for _, n, shape, _, _ in pts], fontsize=9)
    ax.set_xlabel("Frames (832x480 unless noted)", color=INK)
    ax.set_ylabel("Time per request (ms)", color=INK)
    ax.set_ylim(0, max(p[3] for p in pts) * 1.12)
    ax.set_xlim(-10, xs[-1] * 1.16)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.set_title("Request Time by Video Length", loc="left", fontsize=13, color=INK, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
