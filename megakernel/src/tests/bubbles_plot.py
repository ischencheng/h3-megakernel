# per-SM timelines of one DiT block: FastVideo (nsys kernel times, with each SM's busy spans from NVBit's
# baseline/nvbit_cta, else estimated from ncu's per-kernel SM activity) and the megakernel (its own per-instruction
# clock64 timings), drawn to img/bubbles_*.png
#   python bubbles_plot.py [results dir with bubbles-nsys-1222/, bubbles-ncu-1222/ and optionally bubbles-nvbit/] [out dir]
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

ROOT = Path(__file__).resolve().parents[3]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "megakernel" / "results" / "bubbles"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None  # where the charts go; else img/ (RES with ours only)
SMS, US = 188, 2  # SM rows, raster step in microseconds
MK_GHZ = 2.506  # megakernel SM clock: 135.47M cycles took 54.06 ms in dit_block_chain's timeline

STAGES = ["NORM_MOD_QUANT", "GEMM_QKV", "VSA_SELECT", "ATTN_SPARSE", "ATTN_GATE", "GEMM_OUT", "GEMM_FC1", "GEMM_FC2",
          "ATTN_QUANT"]  # opcode names; ATTN_QUANT is its own stage only on perf/realtime-480p
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#9a5b2c"]
OTHER, IDLE, INK, MUTED = "#a3a3a0", "#ffffff", "#1f1f1e", "#6b6b68"
PALETTE = np.array([to_rgb(c) for c in COLORS + [OTHER, IDLE]])
OTHER_I, IDLE_I = len(COLORS), len(COLORS) + 1

# FastVideo's 106 block kernels, by position, to the megakernel stage that now does their work
# (0-2 adaLN modulation and 4-10 layout / rope glue have no stage: the megakernel's inputs are prepared once per call)
FV_STAGE = {3: 0, 97: 0, **{i: 1 for i in [*range(11, 20), 79, 80, 81]}, **{i: 2 for i in range(20, 79)}, 82: 3,
            **{i: 4 for i in range(83, 94)}, **{i: 5 for i in range(94, 97)}, **{i: 6 for i in range(98, 102)},
            **{i: 7 for i in range(102, 106)}}
MK_STAGE = {3: 0, 9: 1, 7: 2, 8: 3, 13: 4, 10: 5, 11: 6, 12: 7, 6: 8}  # opcode -> stage (opcode 3 is norm1 and norm2)


def fv_stages(names):
    """FastVideo's kernels (by position) to stages, from landmark kernels: the block's kernel count changes with the
    video's size (88 at 832x480 5 s, 106 at 1344x768 5 s); for 106 kernels this is FV_STAGE"""
    first = lambda n, after=-1: next(i for i, k in enumerate(names) if n in k and i > after)
    rms, qk = first("_rmsnorm_modulate_kernel"), max(i for i, k in enumerate(names) if "_qknorm_partial_rope" in k)
    fp4, attn = first("scaled_fp4_quant_kernel"), first("compute_attn_ws")
    tma1, res = first("quantize_with_block_size_tma"), first("_residual_gate_rmsnorm_modulate")
    tma2 = first("quantize_with_block_size_tma", tma1)
    st = {rms: 0, attn: 3, res: 0, **{i: 1 for i in [*range(rms + 8, qk + 1), *range(fp4, attn)]},
          **{i: 2 for i in range(qk + 1, fp4)}, **{i: 4 for i in range(attn + 1, tma1)}, **{i: 5 for i in range(tma1, res)},
          **{i: 6 for i in range(res + 1, tma2)}, **{i: 7 for i in range(tma2, len(names))}}
    return st, attn


def nvbit_spans():
    """per kernel, (sm, start, end) busy spans as fractions of the kernel's span, from cta_time.so; None if not run"""
    files = sorted((RES / "bubbles-nvbit").glob("cta_times.*.txt"))
    kernels = []
    for path in files:
        for line in open(path):
            if line[0] == "K":
                kernels.append([int(line.split()[2]), []])
            elif line[0] == "S":
                sm, a, b = map(int, line.split()[1:])
                kernels[-1][1].append((sm, a, b))
    if not kernels:
        return None
    out = []
    for ctas, spans in kernels:
        end = max(b for _, _, b in spans)
        out.append((ctas, [(sm, a / end, b / end) for sm, a, b in spans]))
    return out


def fastvideo():
    """(start_us, dur_us, stage, [(sm, start, end) busy spans as fractions of dur]) per kernel, and the source"""
    trace = [r for r in csv.DictReader(open(RES / "bubbles-nsys-1222" / "request_cuda_gpu_trace.csv")) if r["GrdX"]]
    rd = csv.reader(open(RES / "bubbles-ncu-1222" / "kernels.csv", encoding="utf-8", errors="replace"))
    hdr = next(rd)
    next(rd)
    ncu = [dict(zip(hdr, r)) for r in rd]
    assert len(trace) == len(ncu), (len(trace), len(ncu))
    stage_of, _ = fv_stages([t["Name"] for t in trace])
    t0 = int(trace[0]["Start (ns)"])
    nv = nvbit_spans()
    if nv is not None:
        assert len(nv) == len(trace), (len(nv), len(trace))
        out = []
        for i, (t, (ctas, spans)) in enumerate(zip(trace, nv)):
            assert ctas == int(t["GrdX"]) * int(t["GrdY"]) * int(t["GrdZ"]), i  # the same launch as nsys's
            # NVBit runs each kernel alone and slower; its per-SM spans are stretched onto the kernel's nsys time
            out.append(((int(t["Start (ns)"]) - t0) / 1e3, int(t["Duration (ns)"]) / 1e3, stage_of.get(i, OTHER_I),
                        spans))
        return out, "NVBit"
    out = []
    for i, (t, m) in enumerate(zip(trace, ncu)):
        assert t["Name"].split("<")[0].split("::")[-1] in m["Kernel Name"], i
        el = float(m["sm__cycles_elapsed.avg"])
        avg, lo, hi = (float(m[f"sm__cycles_active.{s}"]) / el for s in ("avg", "min", "max"))
        grid = int(t["GrdX"]) * int(t["GrdY"]) * int(t["GrdZ"])
        # ncu gives min / avg / max over SMs, not each SM: SMs past the grid get nothing, the rest spread
        # linearly between a low and the max with the measured mean
        busy = min(grid, SMS) if lo == 0 else SMS
        mean = min(avg * SMS / busy, 1.0)
        low = lo if lo > 0 else max(2 * mean - hi, 0.0)
        f = np.zeros(SMS)
        f[:busy] = np.linspace(hi, low, busy) if busy > 1 else hi
        f[:busy] *= mean / max(f[:busy].mean(), 1e-9)
        out.append(((int(t["Start (ns)"]) - t0) / 1e3, int(t["Duration (ns)"]) / 1e3, stage_of.get(i, OTHER_I),
                    [(sm, 0.0, x) for sm, x in enumerate(np.clip(f, 0, 1)) if x > 0]))
    return out, "ncu estimate"


def megakernel():
    """(sm, busy_start_us, end_us, stage) per instruction; busy starts once its inputs are ready"""
    path = RES / "bubbles-nsys-1222" / "megakernel_block0.pt"
    d = torch.load(path if path.exists() else RES / "megakernel_block0.pt", map_location="cpu")  # else ours only
    op, s, e, rd = (d[k].long().numpy() for k in ("opcode", "start", "end", "ready"))
    valid = op > 0
    t0 = s[valid].min()
    busy = np.where(rd > 0, np.maximum(s, rd), s)
    us = lambda c: (c - t0) / (MK_GHZ * 1e3)
    sm, ins = np.nonzero(valid)
    return [(a, us(busy[a, b]), us(e[a, b]), MK_STAGE[op[a, b]]) for a, b in zip(sm, ins)], d


def raster(span_us, paint):
    grid = np.full((SMS, int(span_us / US) + 1), IDLE_I, np.int8)
    paint(grid, lambda us: int(round(us / US)))
    return grid


def to_rgb_image(grid, width_px):
    # average the fine raster down to the figure's pixel columns, so short kernels blend instead of vanishing
    rgb = PALETTE[grid]
    cols = rgb.shape[1] // width_px * width_px
    return rgb[:, :cols].reshape(SMS, width_px, -1, 3).mean(2)


def panel(ax, strip, grid, span_us, title, total_ms, note):
    shown = grid.shape[1] // 1800 * 1800 * US / 1e3  # to_rgb_image keeps whole groups of columns: their time, in ms
    ax.imshow(to_rgb_image(grid, 1800), aspect="auto", interpolation="nearest", extent=(0, shown, SMS, 0))
    ax.set_yticks([0, 47, 94, 141, 187])
    ax.set_ylabel("SM", color=MUTED)
    strip.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=4)
    strip.set_title(note, loc="right", fontsize=9.5, color=MUTED, pad=4)
    ax.axvline(total_ms, color=INK, lw=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)


def stage_strip(ax, spans, xmax):
    # kernel boundaries over the SM raster, like a "kernel bar" per launch
    for a, b, st in spans:
        ax.barh(0, b - a, left=a, height=1, color=PALETTE[st], edgecolor="white", linewidth=0.6)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")


def main():
    ours_only = not (RES / "bubbles-nsys-1222").exists()  # only megakernel_block0.pt: draws bubbles_megakernel.png in RES
    fv, source = ([], None) if ours_only else fastvideo()
    fv_span = max((s + d for s, d, _, _ in fv), default=0)
    mk, d = megakernel()
    mk_span = max(e for _, _, e, _ in mk)
    xmax = max(fv_span, mk_span) / 1e3 * 1.01

    def paint_fv(grid, b):
        for s, dur, st, spans in fv:
            for sm, a, e in spans:
                if sm < SMS:
                    grid[sm, b(s + dur * a):b(s + dur * e) + 1] = st

    def paint_mk(grid, b):
        for sm, s, e, st in mk:
            grid[sm, b(s):b(e) + 1] = st

    fv_grid, mk_grid = raster(xmax * 1e3, paint_fv), raster(xmax * 1e3, paint_mk)
    fv_idle = 0 if ours_only else (fv_grid[:, :int(fv_span / US)] == IDLE_I).mean()
    mk_idle = (mk_grid[:, :int(mk_span / US)] == IDLE_I).mean()
    attn = None if ours_only else fv[fv_stages([t["Name"] for t in csv.DictReader(open(
        RES / "bubbles-nsys-1222" / "request_cuda_gpu_trace.csv")) if t["GrdX"]])[1]]
    legend = [Patch(color=c, label=n) for c, n in zip(COLORS, STAGES)] + [
        Patch(color=OTHER, label="adaLN / layout glue"), Patch(facecolor=IDLE, edgecolor=MUTED, label="idle (bubble)")]

    figures = [("bubbles_fastvideo", [0]), ("bubbles_megakernel", [1]), ("bubbles", [0, 1])]
    for name, pairs in figures[1:2] if ours_only else figures:
        rows = [0.18, 2.2, 0.45, 0.18, 2.2][:3 * len(pairs) - 1]  # strip, SMs, spacer, strip, SMs
        fig, axes = plt.subplots(len(rows), 1, figsize=(14, 1.3 + 2.4 * len(pairs)), sharex=True,
                                 gridspec_kw={"height_ratios": rows, "hspace": 0.08})
        fig.patch.set_facecolor("#fcfcfb")
        if len(pairs) == 2:
            axes[2].axis("off")
        for k, which in enumerate(pairs):
            strip, ax = axes[3 * k], axes[3 * k + 1]
            if which == 0:
                stage_strip(strip, [(s / 1e3, (s + dur) / 1e3, st) for s, dur, st, _ in fv], xmax)
                panel(ax, strip, fv_grid, xmax * 1e3, f"FastVideo: {len(fv)} kernels, {fv_span / 1e3:.1f} ms", fv_span / 1e3,
                      f"per-SM spans: {source}   SM-time idle: {fv_idle:.0%}   sparse attention: 170 CTAs on {SMS} "
                      f"SMs for {attn[1] / 1e3:.1f} ms")
            else:
                strip.barh(0, mk_span / 1e3, height=1, color="#d9d9d6")
                strip.text(mk_span / 2e3, 0, "one launch", ha="center", va="center", fontsize=9, color=INK)
                strip.set_xlim(0, xmax)
                strip.set_ylim(-0.5, 0.5)
                strip.axis("off")
                panel(ax, strip, mk_grid, xmax * 1e3, f"Megakernel: {len(mk):,} instructions, {mk_span / 1e3:.1f} ms",
                      mk_span / 1e3, f"SM-time idle (incl. waiting on inputs): {mk_idle:.0%}")
        axes[-1].set_xlabel("ms into the block", color=MUTED)
        axes[-1].set_xlim(0, xmax)
        fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=9,
                   bbox_to_anchor=(0.5, 0.0))
        fig.subplots_adjust(left=0.05, right=0.99, top=0.9 if len(pairs) == 1 else 0.94, bottom=0.3 if len(pairs) == 1 else 0.16)
        fig.savefig((OUT or (RES if ours_only else ROOT / "img")) / f"{name}.png", dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
    print(f"fastvideo {fv_span / 1e3:.2f} ms idle {fv_idle:.1%}; megakernel {mk_span / 1e3:.2f} ms idle {mk_idle:.1%}")


if __name__ == "__main__":
    main()
