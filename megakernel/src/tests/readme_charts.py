# README figures: how a block is scheduled onto the SMs (img/scheduling.png), one 832x480 request
# (img/final_chart/request_832x480.png, the stage times of FastVideo's 832x480 request with --swap final, second
# request of each arm) and the decoder ops before and after (img/dec_ops_before_after.png, docs/realtime-480p.md)
#   python readme_charts.py img
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

OUT = Path(sys.argv[1])
BG, LAV, BLUE, CREAM, PANEL, INK, MUTED = "#f7f7f8", "#e3e0f7", "#d5e4f7", "#fbfaf2", "#eef2fb", "#1f2340", "#5c5f6e"
STAGE = {"norm": "#2a78d6", "qkv": "#eb6834", "attn": "#eda100", "out": "#008300", "fc1": "#6250d6", "fc2": "#e34948"}


def box(ax, x, y, w, h, fc, text=None, size=13, weight="bold", lw=1.6, ls="-", pad=0.06, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={pad}", fc=fc, ec=INK, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight, color=color)


def arrow(ax, a, b, text=None, off=(0, 0.18), size=11):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=18, lw=1.6, color=INK, shrinkA=0, shrinkB=0))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", va="bottom", fontsize=size,
                color=MUTED)


def scheduling(path):
    fig, ax = plt.subplots(figsize=(14.5, 7.2))
    fig.patch.set_facecolor(BG)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    titles = ["1. Cut each op into instructions", "2. Wait on counters", "3. One queue per SM"]
    panels = [(0.25, 4.2), (5.15, 4.2), (10.05, 4.2)]
    for (x, w), t in zip(panels, titles):
        box(ax, x, 0.35, w, 6.1, PANEL, lw=1.4, ls="--", pad=0.15)
        ax.text(x + w / 2, 6.8, t, ha="center", va="center", fontsize=15, fontweight="bold", color=INK)

    # 1: one GEMM op as a grid of output tiles, one instruction each
    box(ax, 0.75, 1.85, 3.2, 3.9, LAV)
    ax.text(2.35, 5.4, "GEMM_QKV", ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    for r in range(4):
        for c in range(4):
            box(ax, 0.98 + c * 0.69, 1.98 + r * 0.8, 0.6, 0.68, BLUE, lw=1.1, pad=0.04)
    box(ax, 0.98, 1.98 + 3 * 0.8, 0.6, 0.68, STAGE["qkv"], lw=1.1, pad=0.04)
    ax.text(2.35, 1.25, "one instruction per output tile,\n16 integers that name the op and its tile",
            ha="center", va="center", fontsize=11.5, color=MUTED)

    # 2: an instruction adds one to its counter when done; the next ones wait until it is full
    box(ax, 5.65, 4.7, 3.2, 0.95, BLUE, "NORM_MOD_QUANT\nrows 0-127", size=12)
    box(ax, 6.15, 2.85, 2.2, 0.85, CREAM, "counter of rows 0-127\n1 of 1 done", size=11.5, weight="normal")
    box(ax, 5.65, 0.95, 3.2, 0.95, BLUE, "GEMM_QKV tiles\nof rows 0-127", size=12)
    arrow(ax, (7.25, 4.7), (7.25, 3.7))
    arrow(ax, (7.25, 2.85), (7.25, 1.9))
    ax.text(7.4, 4.2, "+1 when done", ha="left", va="center", fontsize=11, color=MUTED)
    ax.text(7.4, 2.37, "start once full", ha="left", va="center", fontsize=11, color=MUTED)

    # 3: each SM runs its own queue in order
    rng = np.random.default_rng(3)
    seq = ["norm"] + ["qkv"] * 4 + ["attn"] * 3 + ["out"] + ["fc1"] * 3 + ["fc2"] * 2
    rows = [("SM 0", 5.6), ("SM 1", 4.85), ("SM 2", 4.1), ("SM 187", 2.35)]
    for k, (name, y) in enumerate(rows):
        ax.text(10.45, y + 0.28, name, ha="left", va="center", fontsize=12, fontweight="bold", color=INK)
        x = 11.35
        for s in seq[rng.integers(0, 2):]:
            w = {"norm": 0.16, "qkv": 0.2, "attn": 0.24, "out": 0.16, "fc1": 0.2, "fc2": 0.18}[s] * rng.uniform(0.8, 1.2)
            if x + w > 14.0:
                break
            ax.add_patch(FancyBboxPatch((x, y), w - 0.03, 0.56, boxstyle="round,pad=0,rounding_size=0.03",
                                        fc=STAGE[s], ec="none"))
            x += w
    ax.text(12.15, 3.35, "⋮", ha="center", va="center", fontsize=22, color=INK)
    ax.text(12.15, 1.25, "DiT: queues from a simulation of the 188 SMs\ndecoder: round robin",
            ha="center", va="center", fontsize=11.5, color=MUTED)

    arrow(ax, (4.5, 3.6), (5.1, 3.6))
    arrow(ax, (9.4, 3.6), (10.0, 3.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(path, dpi=100, facecolor=BG)
    plt.close(fig)


def request(path):
    # the second request of each arm, after a warmup, both in one run of FastVideo's 832x480 request
    other = "text encoder, audio decoder\nand writing the mp4"
    bars = [("FastVideo", [("DiT, 8 steps", 9.008, "#2a7fde"), ("video decoder", 1.896, "#8fbcef"),
                           (other, 0.448, "#c9c9c6")], 11.35),
            ("Our megakernel", [("DiT and video decoder, one launch", 7.701, "#f07030"), (other, 0.445, "#c9c9c6")],
             8.15)]
    fig, ax = plt.subplots(figsize=(14.5, 4.6))
    fig.patch.set_facecolor("white")
    for y, (name, parts, total) in zip((1, 0), bars):
        left = 0.0
        for label, t, color in parts:
            ax.barh(y, t, left=left, height=0.56, color=color, edgecolor="white", lw=1.5)
            if t > 1.0:
                ax.text(left + t / 2, y, f"{label}\n{t:.2f} s", ha="center", va="center", fontsize=12.5,
                        color="white" if color in ("#2a7fde", "#f07030") else "#1f1f1e", fontweight="bold")
            left += t
        ax.text(left + 0.12, y, f"{total:.2f} s" + ("" if y else f"  ({11.35 / total:.2f}x faster)"), va="center",
                fontsize=14, fontweight="bold")
    ax.set_yticks([1, 0], [b[0] for b in bars], fontsize=14, fontweight="bold")
    ax.set_xlim(0, 13.4)
    ax.set_xlabel("seconds for one request", fontsize=12, color="#6b6b68")
    ax.tick_params(axis="x", labelsize=12, colors="#6b6b68")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e8e8e8")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_ylim(-0.75, 1.45)
    ax.legend(handles=[Patch(color="#c9c9c6", label="text encoder, audio decoder and writing the mp4")],
              loc="lower right", frameon=False, fontsize=11.5)
    ax.set_title("One 832x480 Video Request Using Minimax H3 Weights", loc="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def decoder_ops(path):
    # one 1344x768 decoder call, each op alone (docs/realtime-480p.md, "Video decoder per call")
    ops = ["Row quantize, x and norm1", "Row quantize, attention output", "Row quantize, x and norm2",
           "Row quantize, SwiGLU output", "GEMM QKV", "GEMM out", "GEMM W1", "GEMM W2", "Attention"]
    before = [0.55, 0.40, 0.54, 1.38, 2.37, 1.45, 6.45, 3.18, 3.47]
    now = [0.49, 0.30, 0.49, 1.12, 2.24, 0.89, 5.72, 2.66, 2.76]
    y = np.arange(len(ops))[::-1]
    fig, ax = plt.subplots(figsize=(14.5, 6.6))
    fig.patch.set_facecolor("white")
    h = 0.36
    for k, (vals, label, color) in enumerate([(before, "before", "#f6b48d"), (now, "after", "#f07030")]):
        ax.barh(y + (0.5 - k) * h, vals, height=h, color=color, label=label)
        for yi, v in zip(y, vals):
            ax.text(v + 0.05, yi + (0.5 - k) * h, f"{v:.2f}", va="center", fontsize=10.5, color="#4a4a4a")
    ax.set_yticks(y, ops, fontsize=12)
    ax.set_xlabel("ms for one 1344x768 decoder call (28 tiles, 2 blocks)", fontsize=12, color="#6b6b68")
    ax.tick_params(axis="x", labelsize=11, colors="#6b6b68")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e8e8e8")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=13)
    ax.set_title("Video Decoder Ops, Each Alone, Before and After Our Decoder Changes", loc="left", fontsize=16,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    scheduling(OUT / "scheduling.png")
    request(OUT / "final_chart" / "request_832x480.png")
    decoder_ops(OUT / "dec_ops_before_after.png")
