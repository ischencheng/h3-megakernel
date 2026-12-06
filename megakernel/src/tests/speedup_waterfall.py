# where DiT block 0's speedup over FastVideo comes from, as a waterfall: FastVideo's block (nsys) -> launch gaps ->
# work done outside the launch -> fusion -> faster kernels -> the megakernel with every op waiting for the whole op
# before it (--dit-mode serial) -> overlap between ops (rr) -> scheduling (sim, what ships)
#   python speedup_waterfall.py <out.png> <fastvideo nsys run dir> <serial run dir> <rr run dir> <sim run dir>
# fusion: FastVideo's kernels beside the one doing an op's main work (GEMM, attention, norm), which our op absorbs,
# plus all of an op FastVideo runs as many small kernels (quant, select, gate) less our op's time;
# faster kernels: FastVideo's main kernel less our whole op (epilogue included), timed alone in the serial run
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

MK_GHZ = 2.506  # as bubbles_plot.py
OPS = ["norm1", "qkv", "quant", "select", "sparse", "gate", "out", "norm2", "fc1", "fc2"]
KIND = {"norm1": "norms", "norm2": "norms", "qkv": "GEMMs", "out": "GEMMs", "fc1": "GEMMs", "fc2": "GEMMs",
        "sparse": "attention"}  # ops with a main FastVideo kernel; quant, select and gate have none
OPCODE = {9: "qkv", 6: "quant", 7: "select", 8: "sparse", 13: "gate", 10: "out", 11: "fc1", 12: "fc2"}  # 3: norm1 / norm2


def label(names):
    """(op, "main" | "extra") of each of FastVideo's block kernels, in order; op "outside" for the adaLN projection
    and token layout, which the launch's inputs get before it (dit_swap.inputs)"""
    out, ph = [], "adaln"
    gemm = lambda n: "GemmUniversal" in n
    for n in names:
        if "_rmsnorm_modulate_kernel" in n and "_residual" not in n:
            lab, ph = ("norm1", "main"), "layout"
        elif ph == "adaln":
            lab = ("outside", "adaLN")
        elif ph == "layout" and "quantize_with_block_size" in n:
            lab, ph = ("norm1", "extra"), "qkv"
        elif ph == "layout":
            lab = ("outside", "layout")
        elif ph == "qkv" and "_qknorm" in n:
            lab, ph = ("quant", "extra"), "pool"
        elif ph == "qkv":
            lab = ("qkv", "main" if gemm(n) else "extra")
        elif ph == "pool" and "magma_sgemm" in n:
            lab, ph = ("select", "extra"), "select"
        elif ph == "pool":
            lab = ("quant", "extra")
        elif ph == "select" and "scaled_fp4_quant" in n:
            lab, ph = ("quant", "extra"), "fp4"
        elif ph == "select":
            lab = ("select", "extra")
        elif ph == "fp4" and "compute_attn" in n:
            lab, ph = ("sparse", "main"), "untile"
        elif ph == "fp4":
            lab = ("quant", "extra")
        elif ph == "untile":
            lab, ph = ("sparse", "extra"), "gate_compress"
        elif ph == "gate_compress":  # to_gate_compress: a section of our QKV GEMM
            lab, ph = ("qkv", "main" if gemm(n) else "extra"), "gate" if gemm(n) else ph
        elif ph == "gate" and "quantize_with_block_size_tma" in n:
            lab, ph = ("out", "extra"), "out"
        elif ph == "gate":
            lab = ("gate", "extra")
        elif ph == "out":
            lab, ph = ("out", "main" if gemm(n) else "extra"), "norm2" if gemm(n) else ph
        elif ph == "norm2" and "_residual_gate" in n:
            lab = ("norm2", "main")
        elif ph == "norm2":
            lab, ph = ("norm2", "extra"), "fc1"
        elif ph == "fc1" and "quantize_with_block_size_tma" in n:  # FC2's input: our FC1 writes it in fp4
            lab, ph = ("fc1", "extra"), "fc2"
        elif ph == "fc1":
            lab = ("fc1", "main" if gemm(n) else "extra")
        else:
            lab = ("fc2", "main" if gemm(n) else "extra")
        out.append(lab)
    assert ph == "fc2", ph
    return out


def fastvideo(run):
    rows = list(csv.DictReader(open(Path(run) / "request_cuda_gpu_trace.csv")))
    start = [int(r["Start (ns)"]) for r in rows]
    dur = [int(r["Duration (ns)"]) for r in rows]
    span = (max(s + d for s, d in zip(start, dur)) - min(start)) / 1e6
    ms = {}
    for (op, role), d in zip(label([r["Name"] for r in rows]), dur):
        ms[op, role] = ms.get((op, role), 0.0) + d / 1e6
    return span, sum(dur) / 1e6, ms


def megakernel(run):
    """block time and, for the serial run, each op's time, ms"""
    d = torch.load(Path(run) / "megakernel_block0.pt", map_location="cpu")
    op, w5, s, e, rd = (d[k].long().numpy() for k in ("opcode", "word5", "start", "end", "ready"))
    busy = np.where(rd > 0, np.maximum(s, rd), s)  # an instruction starts, then waits for its inputs: as bubbles_plot
    valid = op > 0
    t0 = s[valid].min()
    ms = lambda c: (c - t0) / (MK_GHZ * 1e6)
    names = np.array([[("norm1" if w == 0 else "norm2") if o == 3 else OPCODE.get(o, "") for o, w in zip(ro, rw)]
                      for ro, rw in zip(op, w5)])
    # serialized, so op k runs from its inputs being ready to op k + 1's: its last instruction signals before its
    # end timestamp, and the wait for the whole op to signal belongs to it
    ready = [ms(busy[valid & (names == n)].min()) for n in OPS] + [ms(e[valid].max())]
    return ms(e[valid].max()), {n: b - a for n, a, b in zip(OPS, ready, ready[1:])}


def main():
    out, nsys_dir, serial_dir, rr_dir, sim_dir = sys.argv[1:6]
    fv_span, fv_busy, fv = fastvideo(nsys_dir)
    serial, ours = megakernel(serial_dir)
    rr, _ = megakernel(rr_dir)
    sim, _ = megakernel(sim_dir)

    fusion, speed, rows = 0.0, {"GEMMs": 0.0, "attention": 0.0, "norms": 0.0}, []
    for op in OPS:
        main_ms, extra = fv.get((op, "main"), 0.0), fv.get((op, "extra"), 0.0)
        if op in KIND:
            f, k = extra, main_ms - ours[op]
            speed[KIND[op]] += k
        else:
            f, k = main_ms + extra - ours[op], 0.0
        fusion += f
        rows.append((op, main_ms, extra, ours[op], f, k))
    outside = fv.get(("outside", "adaLN"), 0.0) + fv.get(("outside", "layout"), 0.0)
    # other: the adaLN projection and token layout, which run before the launch, and scheduling (sim vs round robin)
    steps = [("FastVideo block", fv_span, "total"),
             ("Launch gaps", fv_busy - fv_span, "delta"),
             ("Fusion", -fusion, "delta"),
             ("Faster kernels", -sum(speed.values()), "delta"),
             ("Overlap between ops", rr - serial, "delta"),
             ("Other", -outside + sim - rr, "delta"),
             ("Megakernel", sim, "total")]
    check = fv_span + sum(v for _, v, t in steps if t == "delta")
    assert abs(check - sim) < 1e-6, (check, sim)

    lines = ["| op | FastVideo main ms | FastVideo other kernels ms | ours (serialized) ms | fusion ms | faster kernel ms |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {op} | {m:.2f} | {x:.2f} | {o:.2f} | {f:.2f} | {k:.2f} |" for op, m, x, o, f, k in rows]
    lines += ["", "| step | ms |", "|---|---|"] + [f"| {n.replace(chr(10), ' ')} | {v:+.2f} |" if t == "delta" else
                                                    f"| **{n.replace(chr(10), ' ')}** | **{v:.2f}** |" for n, v, t in steps]
    Path(out).with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e3", "#ffffff"
    SAVE, COST, TOTAL = "#257de0", "#f47230", "#4d4d4b"
    fig, ax = plt.subplots(figsize=(15, 6.4))
    fig.patch.set_facecolor(SURFACE)
    level = 0.0
    for i, (name, v, kind) in enumerate(steps):
        if kind == "total":
            lo, hi, color, level = 0.0, v, TOTAL, v
            text, y = f"{v:.2f} ms", v
        else:
            lo, hi = sorted((level, level + v))
            color, level = (SAVE if v < 0 else COST), level + v
            text, y = f"{v:+.2f}", hi
        ax.bar(i, max(hi - lo, 0.6), bottom=lo if hi - lo >= 0.6 else (lo + hi - 0.6) / 2, width=0.62, color=color, zorder=2)  # tiny steps stay visible
        ax.text(i, y + 0.6, text, ha="center", va="bottom", fontsize=9.5, color=INK,
                fontweight="bold" if kind == "total" else "normal")
        if i + 1 < len(steps):
            ax.plot([i + 0.31, i + 0.69], [level, level], color=MUTED, lw=0.8, zorder=1)
    ax.set_xticks(range(len(steps)), [n for n, _, _ in steps], fontsize=9, color=INK)
    ax.set_ylabel("ms for DiT block 0", color=MUTED)
    ax.set_ylim(0, fv_span * 1.1)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(axis="y", colors=MUTED, labelsize=9)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("Single DiT Block Speedup Attribution", loc="left", fontsize=13, color=INK, fontweight="bold", pad=14)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=TOTAL, label="block time"), Patch(color=SAVE, label="saving")] +
              ([Patch(color=COST, label="cost")] if any(v > 0 for _, v, k in steps if k == "delta") else []),
              loc="upper right", frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.1)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
