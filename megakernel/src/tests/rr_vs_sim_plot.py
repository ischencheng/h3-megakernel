# DiT block 0 in the megakernel with round-robin SM queues against queues from simulated finish times
# (dit_block.layer_queues mode "rr" / "sim"; fastvideo_capacity.py --profile-block [--dit-mode rr]), per-SM timelines
#   python rr_vs_sim_plot.py <out.png> <dir with round-robin megakernel_block0.pt> <dir with simulated one>
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import bubbles_plot as bp


def load(run):
    bp.RES = Path(run)  # megakernel() reads RES/megakernel_block0.pt
    mk, _ = bp.megakernel()
    span = max(e for _, _, e, _ in mk)
    return mk, span


def main():
    out, rr_dir, sim_dir = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    arms = [("Round robin", *load(rr_dir)), ("Simulated finish times", *load(sim_dir))]
    xmax = max(span for _, _, span in arms) * 1.01
    fig, axes = plt.subplots(2, 1, figsize=(14, 5.6), sharex=True, gridspec_kw={"hspace": 0.35})
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (name, mk, span) in zip(axes, arms):
        def paint(grid, b):
            for sm, s, e, st in mk:
                grid[sm, b(s):b(e) + 1] = st
        grid = bp.raster(xmax, paint)
        idle = (grid[:, :int(span / bp.US)] == bp.IDLE_I).mean()
        ax.imshow(bp.to_rgb_image(grid, 1800), aspect="auto", interpolation="nearest",
                  extent=(0, grid.shape[1] // 1800 * 1800 * bp.US / 1e3, bp.SMS, 0))
        ax.axvline(span / 1e3, color=bp.INK, lw=1)
        ax.set_title(f"{name}: {span / 1e3:.2f} ms", loc="left", fontsize=12, color=bp.INK, fontweight="bold")
        ax.set_title(f"SM-time idle (incl. waiting on inputs): {idle:.0%}", loc="right", fontsize=9.5, color=bp.MUTED)
        ax.set_ylabel("SM", color=bp.MUTED)
        ax.tick_params(colors=bp.MUTED, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        print(f"{name}: {span / 1e3:.3f} ms, idle {idle:.1%}")
    axes[-1].set_xlabel("ms into the block", color=bp.MUTED)
    legend = [Patch(color=c, label=n) for c, n in zip(bp.COLORS, bp.STAGES)] + [
        Patch(facecolor=bp.IDLE, edgecolor=bp.MUTED, label="idle (bubble)")]
    fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.2)
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
