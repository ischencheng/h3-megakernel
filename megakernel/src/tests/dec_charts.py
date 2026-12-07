# one video decoder block at 1344x768: FastVideo's 36 kernels (nsys, with per-SM spans estimated from ncu when given)
# against our block in one megakernel launch (its per-instruction cycle counts), drawn as three charts:
# where the time went (a waterfall), per-SM timelines, and each stage's finish time in the block
#   python dec_charts.py <nsys run dir with request_cuda_gpu_trace.csv and dec_block0.pt> <out dir> [ncu run dir]
# both runs are baseline/fastvideo_modal.py with --args "--shapes 1344x768 --swap vae --arms megakernel --no-checks
# --profile-block", one with --nsys and one with --ncu (docs/realtime-480p.md); each traces only FastVideo's decode call
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
NCU = Path(sys.argv[3]) if len(sys.argv) > 3 else None
SMS, US = 188, 2  # SM rows, raster step in microseconds

STAGES = ["norm1", "QKV, q/k norm, RoPE", "attention", "out proj", "norm2", "w1, SwiGLU", "w2"]
COLORS = ["#2a78d6", "#eb6834", "#eda100", "#008300", "#1baf7a", "#6250d6", "#e34948"]
IDLE, INK, MUTED = "#ffffff", "#1f1f1e", "#6b6b68"
PALETTE = np.array([to_rgb(c) for c in COLORS + [IDLE]])
IDLE_I = len(COLORS)

# FastVideo's block, from the kernel that adds the block before's w2 and takes norm1, to the w2 GEMM: each linear
# rotates its input (an fp16 GEMM with a 256 x 256 Hadamard), quantizes it per row and runs an int8 GEMM, and q, k
# and v are three linears
FV_STAGE = [0, 0] + [1] * 16 + [2] + [3] * 4 + [4] * 3 + [5] * 5 + [6] * 5
FV_MAIN = {5, 10, 16, 18, 22, 29, 35}  # the int8 GEMMs and attention; the rest is norms, rotations, quantizes, glue
FV_FIRST = "_fused_rms_norm__to_copy_add_clamp_min_div_mul_t_view_17"
FV_MARK = {**{j: "i16832gemm_s8" for j in FV_MAIN - {18}}, 18: "flash_fwd", 25: "triton_poi_fused__to_copy_12"}
# ours: (opcode, word) -> stage; rowquant word 3 is its source, gemm word 1 its linear
OURS = {(14, 0): 0, (15, 0): 1, (16, 0): 2, (14, 1): 3, (15, 1): 3, (14, 2): 4, (15, 2): 5, (14, 3): 6, (15, 3): 6}
STEPS = ["rowquant norm1", "gemm qkv", "attn", "rowquant o", "gemm out", "rowquant norm2", "gemm w1", "rowquant h",
         "gemm w2"]  # vae_swap.profile's step launches, in this order


def median(xs):
    return float(np.median(np.asarray(xs, dtype=float)))


def fastvideo():
    rows = [r for r in csv.DictReader(open(RES / "request_cuda_gpu_trace.csv")) if r["GrdX"]]
    starts = [i for i, r in enumerate(rows) if FV_FIRST in r["Name"]]
    blocks = []
    for i in starts:
        k = rows[i:i + len(FV_STAGE)]
        if len(k) < len(FV_STAGE) or not all(m in k[j]["Name"] for j, m in FV_MARK.items()):
            continue  # the last block has no small cast before w1, so 35 kernels; blocks 1 to 24 have 36
        t0 = int(k[0]["Start (ns)"])
        blocks.append((i, [((int(r["Start (ns)"]) - t0) / 1e3, int(r["Duration (ns)"]) / 1e3, r["Name"]) for r in k]))
    spans = [ks[-1][0] + ks[-1][1] for _, ks in blocks]
    pick = int(np.argsort(spans)[len(spans) // 2])  # the block with the median time
    return blocks[pick], len(blocks), spans, len(rows)


def ncu_spans(first, count, kernels):
    """per kernel, [(sm, start, end)] as fractions of its time, from ncu's min / avg / max of SM activity"""
    if NCU is None:
        return None
    rd = csv.reader(open(NCU / "kernels.csv", encoding="utf-8", errors="replace"))
    hdr = next(rd)
    next(rd)
    rows = [dict(zip(hdr, r)) for r in rd]
    assert len(rows) == kernels, (len(rows), kernels)  # the same decode call as the nsys trace, kernel for kernel
    rows = rows[first:first + count]
    out = []
    for m in rows:
        el = float(m["sm__cycles_elapsed.avg"].replace(",", ""))
        avg, lo, hi = (float(m[f"sm__cycles_active.{s}"].replace(",", "")) / el for s in ("avg", "min", "max"))
        # ncu gives min / avg / max over SMs, not each SM: spread linearly between them with the measured mean
        busy = SMS if lo > 0 else max(1, int(round(avg / max(hi, 1e-9) * SMS)))
        mean = min(avg * SMS / busy, 1.0)
        low = lo if lo > 0 else max(2 * mean - hi, 0.0)
        f = np.zeros(SMS)
        f[:busy] = np.linspace(hi, low, busy) if busy > 1 else hi
        f[:busy] *= mean / max(f[:busy].mean(), 1e-9)
        out.append([(sm, 0.0, x) for sm, x in enumerate(np.clip(f, 0, 1)) if x > 0])
    return out


def ours():
    d = torch.load(RES / "dec_block0.pt", map_location="cpu")
    ins = d["instructions"].long()
    op = ins[..., 0]
    word = torch.where(op == 14, ins[..., 3], torch.where(op == 15, ins[..., 1], torch.zeros_like(op)))
    s, e, rd = (d[k].long() for k in ("start", "end", "ready"))
    valid = op > 0
    t0 = s[valid].min()
    span_cycles = (e[valid].max() - t0).item()
    block_ms = median(d["block_ms"])
    ghz = span_cycles / (block_ms * 1e6)  # the SM clock of this run, from the launch's own time
    busy = torch.where(rd > 0, torch.maximum(s, rd), s)
    us = lambda c: (c - t0).item() / (ghz * 1e3)
    sm, j = torch.nonzero(valid, as_tuple=True)
    out = [(a.item(), us(busy[a, b]), us(e[a, b]), OURS[op[a, b].item(), word[a, b].item()]) for a, b in zip(sm, j)]
    step_ms = [median(x) for x in zip(*d["step_ms"])]
    return out, d, block_ms, ghz, step_ms


def raster(span_us, paint):
    grid = np.full((SMS, int(span_us / US) + 1), IDLE_I, np.int8)
    paint(grid, lambda t: int(round(t / US)))
    return grid


def to_rgb_image(grid, width_px):
    # average the fine raster down to the figure's pixel columns, padded with idle so no time is cut off
    pad = -grid.shape[1] % width_px
    rgb = PALETTE[np.pad(grid, ((0, 0), (0, pad)), constant_values=IDLE_I)]
    return rgb.reshape(SMS, width_px, -1, 3).mean(2), (grid.shape[1] + pad) * US / 1e3


def timeline(fv, spans, mk, fv_ms, mk_ms, path):
    xmax = max(fv_ms, mk_ms) * 1.01

    def paint_fv(grid, b):
        for k, (s, dur, _) in enumerate(fv):
            for sm, a, e in (spans[k] if spans else [(x, 0.0, 1.0) for x in range(SMS)]):
                grid[sm, b(s + dur * a):b(s + dur * e) + 1] = FV_STAGE[k]

    def paint_mk(grid, b):
        for sm, s, e, st in mk:
            grid[sm, b(s):b(e) + 1] = st

    grids = raster(xmax * 1e3, paint_fv), raster(xmax * 1e3, paint_mk)
    fig, axes = plt.subplots(5, 1, figsize=(14, 6.1), sharex=True,
                             gridspec_kw={"height_ratios": [0.18, 2.2, 0.45, 0.18, 2.2], "hspace": 0.08})
    fig.patch.set_facecolor("#fcfcfb")
    axes[2].axis("off")
    titles = [f"FastVideo Video Decoder Block: {len(fv)} kernels, {fv_ms:.1f} ms",
              f"Our H3 Video Decoder Block: within one megakernel, {mk_ms:.1f} ms"]
    for k, (strip, ax) in enumerate([(axes[0], axes[1]), (axes[3], axes[4])]):
        if k == 0:
            for j, (s, dur, _) in enumerate(fv):
                strip.barh(0, dur / 1e3, left=s / 1e3, height=1, color=COLORS[FV_STAGE[j]], edgecolor="white",
                           linewidth=0.6)
        else:
            strip.barh(0, mk_ms, height=1, color="#d9d9d6")
            strip.text(mk_ms / 2, 0, "one launch", ha="center", va="center", fontsize=9, color=INK)
        strip.set_xlim(0, xmax)
        strip.set_ylim(-0.5, 0.5)
        strip.axis("off")
        image, shown = to_rgb_image(grids[k], 1800)
        ax.imshow(image, aspect="auto", interpolation="nearest", extent=(0, shown, SMS, 0))
        ax.set_yticks([0, 47, 94, 141, 187])
        ax.set_ylabel("SM", color=MUTED)
        strip.set_title(titles[k], loc="left", fontsize=12, color=INK, fontweight="bold", pad=4)
        ax.axvline((fv_ms, mk_ms)[k], color=INK, lw=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    axes[-1].set_xlabel("ms into the block", color=MUTED)
    axes[-1].set_xlim(0, xmax)
    legend = [Patch(color=c, label=n) for c, n in zip(COLORS, STAGES)] + [
        Patch(facecolor=IDLE, edgecolor=MUTED, label="idle (bubble)")]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.94, bottom=0.17)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    idle = [(g[:, :int(ms * 1e3 / US)] == IDLE_I).mean() for g, ms in zip(grids, (fv_ms, mk_ms))]
    return idle


def waterfall(parts, path):
    """parts: [(label, value)]: the first and last are totals, the rest changes"""
    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    fig.patch.set_facecolor("white")
    level, top = 0.0, max(v for _, v in parts)
    for k, (label, v) in enumerate(parts):
        total = k in (0, len(parts) - 1)
        if total:
            ax.bar(k, v, width=0.72, color="#4d4d4d")
            ax.text(k, v - top * 0.025, f"{v:.1f}", ha="center", va="top", color="white", fontsize=19, fontweight="bold")
            level = v
        else:
            lo, hi = sorted((level, level + v))
            ax.bar(k, max(hi - lo, top * 0.003), bottom=lo, width=0.72, color="#277fdc" if v <= 0 else "#e34948")
            ax.text(k, lo - top * 0.01, f"{v:+.{1 if abs(v) >= 0.05 else 2}f}", ha="center", va="top",
                    color=INK, fontsize=19, fontweight="bold")
            level += v
    ax.set_xticks(range(len(parts)), [p[0] for p in parts], fontsize=16, fontweight="bold")
    ax.set_ylabel("Time (ms)", fontsize=17, fontweight="bold")
    ax.set_ylim(0, top * 1.12)
    ax.tick_params(axis="y", labelsize=16)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Single Video Decoder Block Speedup\nSources", fontsize=24, fontweight="bold", pad=18)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def cumulative(fv_end, mk_end, fv_ms, mk_ms, path):
    labels = ["norm1", "QKV, q/k\nnorm, RoPE", "attention", "out\nproj", "norm2", "w1,\nSwiGLU", "w2"]
    x = np.arange(len(labels))
    inc = lambda c: np.diff(np.concatenate([[0.0], c]))
    saved = inc(fv_end) - inc(mk_end)
    fig, ax = plt.subplots(figsize=(14.5, 7.8))
    fig.patch.set_facecolor("white")
    ax.bar(x, saved, width=0.38, color=["#008a1e" if v >= 0 else "#e84040" for v in saved], zorder=2)
    for xi, v in zip(x, saved):
        ax.text(xi, -0.06 * fv_ms, f"{v:+.1f}".replace("-", "−"), ha="center", va="center", color=MUTED,
                fontsize=11)
    ax.plot(x, mk_end, "-o", color="#f07030", lw=2.4, ms=8, mec="white", mew=1.5, zorder=3, label="Our Megakernel")
    ax.plot(x, fv_end, "-o", color="#2a7fde", lw=2.4, ms=8, mec="white", mew=1.5, zorder=3, label="FastVideo")
    for xi in range(1, len(x) - 1, 2):
        ax.text(xi, fv_end[xi] + 0.025 * fv_ms, f"{fv_end[xi]:.1f}", ha="center", va="bottom", color=MUTED, fontsize=11)
        ax.text(xi + 0.12, mk_end[xi] - 0.03 * fv_ms, f"{mk_end[xi]:.1f}", ha="left", va="top", color=MUTED,
                fontsize=11)
    ax.text(x[-1] + 0.2, fv_end[-1], f"FastVideo\n{fv_ms:.1f} ms", fontsize=13, fontweight="bold", va="center")
    ax.text(x[-1] + 0.2, mk_end[-1], f"Our Megakernel\n{mk_ms:.1f} ms", fontsize=13, fontweight="bold", va="center")
    ax.axhline(0, color="#8a8a8a", lw=1.2)
    ax.set_xticks(x, labels, fontsize=12, color="#4a4a4a")
    ax.tick_params(axis="x", length=0, pad=34)
    ax.tick_params(axis="y", labelsize=12, colors=MUTED)
    ax.set_xlim(-0.5, len(x) + 0.6)
    ax.set_ylim(-0.12 * fv_ms, 1.2 * fv_ms)
    ax.set_ylabel("Time (ms): lines are cumulative, bars are per stage", fontsize=12, color=MUTED)
    ax.grid(axis="y", color="#e8e8e8", zorder=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    handles = ax.get_legend_handles_labels()[0] + [Patch(color="#008a1e", label="Time saved by Our Megakernel"),
                                                   Patch(color="#e84040", label="Time lost by Our Megakernel")]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=12)
    ax.set_title("One Video Decoder Block Timing Measurements Using Minimax H3 Weights (1344x768 Video)", loc="left",
                 fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (first, fv), nblocks, fv_spans_all, kernels = fastvideo()
    fv_ms = (fv[-1][0] + fv[-1][1]) / 1e3
    mk, d, mk_ms, ghz, step_ms = ours()

    # where the time went, each term measured: FastVideo's gaps between kernels, its kernels other than the GEMMs and
    # attention against our row quantizes, its GEMMs and attention against ours (each step in its own launch), and
    # our steps in their own launches against the one launch
    dur = [k[1] / 1e3 for k in fv]
    gaps = fv_ms - sum(dur)
    fv_main = sum(t for j, t in enumerate(dur) if j in FV_MAIN)
    fv_rest = sum(dur) - fv_main
    our_rq = sum(t for n, t in zip(STEPS, step_ms) if n.startswith("rowquant"))
    our_main = sum(step_ms) - our_rq
    steps_ms = sum(step_ms)
    parts = [("FastVideo\nblock", fv_ms), ("Launch\ngaps", -gaps), ("Fusion", -(fv_rest - our_rq)),
             ("GEMMs and\nattention", -(fv_main - our_main)), ("Overlap\nbetween\nops", -(steps_ms - mk_ms)),
             ("Our\nmegakernel", mk_ms)]
    waterfall(parts, OUT / "dec_attr_chart_singleblock.png")

    # each stage's finish time in the block
    fv_end = np.array([max(s + t for (s, t, _), st in zip(fv, FV_STAGE) if st == g) for g in range(len(STAGES))]) / 1e3
    mk_end = np.array([max(e for _, _, e, st in mk if st == g) for g in range(len(STAGES))]) / 1e3
    cumulative(fv_end, mk_end, fv_ms, mk_ms, OUT / "dec_cumulative_block_final.png")

    spans = ncu_spans(first, len(fv), kernels)
    idle = timeline(fv, spans, mk, fv_ms, mk_ms, OUT / "dec_bubbles_final_768.png")

    print(f"FastVideo: {nblocks} blocks in the call, {min(fv_spans_all) / 1e3:.2f} to {max(fv_spans_all) / 1e3:.2f} ms, "
          f"median block (kernel {first}) {fv_ms:.2f} ms, {len(fv)} kernels, per-SM spans: "
          f"{'ncu estimate' if spans else 'every SM for the whole kernel'}")
    print(f"ours: {mk_ms:.2f} ms one launch (runs {[round(x, 2) for x in d['block_ms']]}), {steps_ms:.2f} ms one launch "
          f"per step, all 26 blocks {median(d['all_blocks_ms']):.1f} ms, steps give the same output: "
          f"{d['steps_equal_block']}, SM clock {ghz:.3f} GHz")
    print("waterfall:", ", ".join(f"{p[0].replace(chr(10), ' ')} {p[1]:.2f}" for p in parts),
          f"(check: {fv_ms + sum(v for _, v in parts[1:-1]):.2f} = {mk_ms:.2f})")
    print(f"FastVideo kernels: GEMMs and attention {fv_main:.2f} ms, the rest {fv_rest:.2f} ms; ours: GEMMs and "
          f"attention {our_main:.2f} ms, row quantizes {our_rq:.2f} ms")
    print("steps (ms):", ", ".join(f"{n} {t:.3f}" for n, t in zip(STEPS, step_ms)))
    print("stage end (ms):", ", ".join(f"{n} {a:.2f}/{b:.2f}" for n, a, b in zip(STAGES, fv_end, mk_end)))
    print(f"SM time idle: FastVideo {idle[0]:.1%}, ours {idle[1]:.1%}")


if __name__ == "__main__":
    main()
