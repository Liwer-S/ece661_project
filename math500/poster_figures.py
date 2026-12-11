"""Poster figures for the MATH-500 part, styled to match Liwen's AIME24 figures.

Writes into figures/:
  math500_vs_budget.{pdf,svg,png}   pass@1 vs budget, ours vs paper Table 2
  length_effect.{pdf,svg,png}       share of responses hitting the 16K cap, and
                                    accuracy on responses that finish
Data: tables/math500_data.csv and tables/length_data.csv.
"""
import csv
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.join(HERE, "tables")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

RKV, SNAP, FULL = "#2a78d6", "#eb6834", "#52514e"   # same as Liwen's pack
INK, INK2, GRID = "#1a1a1a", "#4d4d4d", "#d9d9d4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 20, "axes.labelsize": 22,
    "xtick.labelsize": 20, "ytick.labelsize": 20, "svg.fonttype": "none",
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK,
})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=1.2)
    ax.set_axisbelow(True)
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlim(430, 2450)


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)


def line(ax, x, y, color, dashed=False):
    if dashed:
        ax.plot(x, y, ls=(0, (4, 2.5)), lw=3, color=color, alpha=0.75, zorder=2,
                marker="o", ms=13, mfc="white", mec=color, mew=3)
    else:
        ax.plot(x, y, lw=4.5, color=color, zorder=3,
                marker="o", ms=13, mfc=color, mec="white", mew=2.5)


rows = list(csv.DictReader(open(os.path.join(PACK, "math500_data.csv"))))
full = rows[-1]
rows = rows[:-1]
BUDGETS = [int(r["budget"]) for r in rows]
col = lambda k, rs=rows: [float(r[k]) for r in rs]

# ---------------------------------------------------------------- figure 1
fig, ax = plt.subplots(figsize=(9, 5.6))
style(ax)
f_ours, f_paper = float(full["R-KV_ours"]), float(full["R-KV_paper"])
ax.axhline(f_paper, color=FULL, lw=3, ls=(0, (4, 2.5)), alpha=0.75, zorder=1)
ax.axhline(f_ours, color=FULL, lw=4.5, zorder=1)
ax.text(445, f_ours - 0.6, f"FullKV {f_ours:.1f}", fontsize=20, fontweight="bold",
        color=INK, va="top")
line(ax, BUDGETS, col("R-KV_paper"), RKV, dashed=True)
line(ax, BUDGETS, col("SnapKV_paper"), SNAP, dashed=True)
line(ax, BUDGETS, col("R-KV_ours"), RKV)
line(ax, BUDGETS, col("SnapKV_ours"), SNAP)
# direct labels at the left end, where the two lines are far apart
ax.text(560, col("R-KV_ours")[0] - 0.7, "R-KV", fontsize=22, fontweight="bold",
        color=INK, va="top")
ax.text(560, col("SnapKV_ours")[0] - 1.2, "SnapKV", fontsize=22, fontweight="bold",
        color=INK, va="top")
ax.set_ylim(58, 86)
ax.set_xlabel("KV cache budget (tokens)")
ax.set_ylabel("MATH-500 pass@1 (%)")
ax.legend(handles=[
    Line2D([], [], color=INK, lw=4.5, marker="o", ms=13, mfc=INK, mec="white", mew=2.5),
    Line2D([], [], color=INK, lw=3, ls=(0, (4, 2.5)), marker="o", ms=13, mfc="white",
           mec=INK, mew=3)],
    labels=["Ours (8 samples)", "Paper, Table 2"], loc="lower right", frameon=False,
    fontsize=19, handlelength=2.6)
save(fig, "math500_vs_budget")

# ---------------------------------------------------------------- figure 2
L = list(csv.DictReader(open(os.path.join(PACK, "length_data.csv"))))
Lfull = L[-1]
L = L[:-1]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6))
for ax, key, ylab, ylim, title in [
    (a1, "truncated_pct", "Cut off at 16K (%)", (0, 12.5), "Responses that hit the 16K limit"),
    (a2, "acc_finished_pct", "pass@1 (%)", (60, 90),
     "Accuracy on responses that finish"),
]:
    style(ax)
    fv = float(Lfull[f"rkv_{key}"])
    ax.axhline(fv, color=FULL, lw=4.5, zorder=1)
    line(ax, BUDGETS, [float(r[f"rkv_{key}"]) for r in L], RKV)
    line(ax, BUDGETS, [float(r[f"snapkv_{key}"]) for r in L], SNAP)
    ax.set_ylim(*ylim)
    ax.set_xlabel("KV cache budget (tokens)")
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=20, color=INK, loc="left", pad=12)
a1.text(2400, float(Lfull["rkv_truncated_pct"]) - 0.4, f"FullKV {float(Lfull['rkv_truncated_pct']):.1f}",
        fontsize=19, fontweight="bold", color=INK, ha="right", va="top")
a2.text(455, float(Lfull["rkv_acc_finished_pct"]) + 0.6,
        f"FullKV {float(Lfull['rkv_acc_finished_pct']):.1f}", fontsize=19, fontweight="bold",
        color=INK, ha="left", va="bottom")
a1.legend(handles=[Line2D([], [], color=c, lw=4.5, marker="o", ms=13, mfc=c, mec="white",
                          mew=2.5) for c in (RKV, SNAP)],
          labels=["R-KV", "SnapKV"], loc="upper right", frameon=False, fontsize=19)
fig.tight_layout(w_pad=3)
save(fig, "length_effect")
print("figures written to", os.path.abspath(FIG))
