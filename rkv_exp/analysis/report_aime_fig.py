#!/usr/bin/env python
"""Report figure: AIME24 pass@1 vs KV cache budget (R-KV, SnapKV, FullKV; ours vs paper).

Reads results/accuracy_aime.csv (written by tables.py). Usage:
  python rkv_exp/analysis/report_aime_fig.py [output_prefix]
Writes <output_prefix>.pdf and .png (default: results/poster/aime_vs_budget_report).
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poster_figs as pf  # noqa: E402
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size": 19, "axes.labelsize": 21, "xtick.labelsize": 18, "ytick.labelsize": 18,
                     "legend.fontsize": 17})
rows = list(csv.DictReader(open(os.path.join(pf.RES, "accuracy_aime.csv"))))
full = next(r for r in rows if r["method"] == "FullKV")
fig, ax = plt.subplots(figsize=(7.98, 5.23))
for m, c in (("R-KV", pf.RKV), ("SnapKV", pf.SNAP)):
    rs = sorted((r for r in rows if r["method"] == m), key=lambda r: int(r["budget"]))
    b = [int(r["budget"]) for r in rs]; y = [float(r["pass@1"]) for r in rs]; p = [float(r["paper"]) for r in rs]
    ax.plot(b, p, ls=(0, (4, 3)), lw=2, color=c, alpha=0.75, marker="o", ms=8, mfc="white", mec=c, mew=2, zorder=2)
    ax.plot(b, y, lw=2.6, color=c, marker="o", ms=8, mec="white", mew=1.5, zorder=3)
ax.text(1100, 35, "R-KV", fontsize=20, fontweight="bold", color=pf.INK)
ax.text(1650, 16, "SnapKV", fontsize=20, fontweight="bold", color=pf.INK)
fy = float(full["pass@1"])
ax.axhline(fy, color=pf.FULL, lw=2.5, zorder=1)
ax.axhline(float(full["paper"]), color=pf.FULL, lw=2, ls=(0, (4, 3)), alpha=0.75, zorder=1)
ax.text(125, fy + 1.6, f"FullKV {fy:.1f}", color=pf.INK, fontsize=19, fontweight="bold")
ax.set_xscale("log", base=2)
ticks = [128, 256, 512, 1024, 2048, 3072]
ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
ax.set_xlim(110, 3700); ax.set_ylim(-2, 60)
ax.set_xlabel("KV cache budget (tokens)"); ax.set_ylabel("AIME24 pass@1 (%)")
h = [Line2D([], [], color=pf.INK, lw=2.6, marker="o", ms=8, mec="white"),
     Line2D([], [], color=pf.INK, lw=2, ls=(0, (4, 3)), marker="o", ms=8, mfc="white", mec=pf.INK)]
ax.legend(h, ["Ours (32 samples)", "Paper, Table 2"], loc="upper left", bbox_to_anchor=(0.0, 0.84), frameon=False, fontsize=16)
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(pf.RES, "poster", "aime_vs_budget_report")
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=150)
