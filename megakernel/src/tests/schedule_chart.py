# per-SM chart of launches that dit_bubbles.py or dec_bubbles.py saved with H3MK_BUBBLES_DUMP=dump.pt
#   python schedule_chart.py dump.pt out.png "title" arm1 arm2 ...
import sys
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

NAMES = {3: "NORM_MOD_QUANT", 9: "GEMM_QKV", 6: "ATTN_QUANT", 7: "VSA_SELECT", 8: "ATTN_SPARSE", 13: "ATTN_GATE",
         10: "GEMM_OUT", 11: "GEMM_FC1", 12: "GEMM_FC2", 14: "DEC_ROWQUANT", 15: "DEC_GEMM", 16: "DEC_ATTN",
         17: "DIT_HEAD", 18: "DEC_INPUT"}
COLORS = {3: "#2b7bd6", 9: "#e8693a", 6: "#9b59b6", 7: "#1aae7d", 8: "#eba10a", 13: "#e57ba6", 10: "#118a1d",
          11: "#6a51d4", 12: "#e04848", 14: "#2b7bd6", 15: "#e8693a", 16: "#eba10a", 17: "#333333", 18: "#8c564b"}
dump, out, title, arms = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
saved = torch.load(dump)
fig, axes = plt.subplots(len(arms), 1, figsize=(14, 3.2 * len(arms)), squeeze=False)
xmax = 0
for ax, arm in zip(axes[:, 0], arms):
    op, first, ready, last, total = saved[arm]
    real = op != 0
    t0 = first[real].min()
    ms = total / (last[real].max() - t0).item()
    xmax = max(xmax, total)
    for sm in range(op.shape[0]):
        r = real[sm]
        s = ((ready[sm][r] - t0) * ms).tolist(); e = ((last[sm][r] - t0) * ms).tolist(); o = op[sm][r].tolist()
        ax.broken_barh([(a, max(b - a, 1e-4)) for a, b in zip(s, e)], (sm, 1), facecolors=[COLORS.get(k, "#999") for k in o], linewidth=0)
    work = ((last - ready) * real).sum().item() * ms
    idle = 1 - work / (total * op.shape[0])
    ax.set_title(f"{arm}: {total:.1f} ms, SM time not working {100 * idle:.1f}%", loc="left", fontsize=11)
    ax.set_ylim(op.shape[0], 0)
    ax.set_ylabel("SM")
for ax in axes[:, 0]:
    ax.set_xlim(0, xmax * 1.01)
axes[-1, 0].set_xlabel("ms into the launch (white: an SM waiting for inputs or out of work)")
used = sorted({k for arm in arms for k in torch.unique(saved[arm][0]).tolist() if k})
fig.legend(handles=[Patch(color=COLORS[k], label=NAMES[k]) for k in used], loc="lower center", ncol=min(7, len(used)), frameon=False)
fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0.06, 1, 0.97))
fig.savefig(out, dpi=110)
print("wrote", out)
