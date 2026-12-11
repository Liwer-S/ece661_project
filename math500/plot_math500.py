"""Bar chart of MATH-500 pass@1 by KV budget (SnapKV vs R-KV, FullKV reference).

Reads tables/math500_summary.csv, writes figures/math500_pass1.{png,pdf}.
"""
import csv
import os

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "tables")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
rows = {r["config"]: r for r in csv.DictReader(open(os.path.join(TAB, "math500_summary.csv")))}

budgets = [512, 1024, 1536, 2048]
# Colors matched to the team's lambda-ablation figure: dark surface, steel-blue baseline,
# deep blue for the highlighted method.
series = [("snapkv", "SnapKV", "#9cb3c6"), ("rkv", "R-KV", "#246b9e")]
BG, TEXT, TEXT2, GRID = "#212121", "#eeeeee", "#bbbbbb", "#4a4a4a"

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11})
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200, facecolor=BG)
ax.set_facecolor(BG)

FULL_C = "#7a7a7a"  # neutral gray: uncompressed reference
bar_w, gap = 0.36, 0.02  # small surface gap between adjacent bars


def bar(x, y, se, color, label=None):
    ax.bar(x, y, width=bar_w, color=color, lw=0, label=label)
    ax.errorbar(x, y, yerr=se, color=TEXT, lw=1.2, capsize=4, capthick=1.2, zorder=4)
    ax.text(x, y + se + 1.2, f"{y:.1f}", ha="center", va="bottom", fontsize=10,
            fontweight="bold", color=TEXT)


# FullKV as its own group on the left, then the four budgets.
full = rows["fullkv"]
bar(0, float(full["pass@1"]), float(full["se"]), FULL_C, "FullKV")
for i, (key, label, color) in enumerate(series):
    for j, b in enumerate(budgets):
        r = rows[f"{key}_{b}"]
        bar(j + 1 + (i - 0.5) * (bar_w + gap), float(r["pass@1"]), float(r["se"]), color,
            label if j == 0 else None)
ax.axvline(0.55, color=GRID, lw=0.8)  # separates the reference from the budgets

ax.set_xlim(-0.45, len(budgets) + 0.6)
ax.set_ylim(0, 100)
ax.set_xticks(range(len(budgets) + 1), ["FullKV"] + [str(b) for b in budgets])
ax.set_xlabel("KV cache budget (tokens)", color=TEXT)
ax.xaxis.set_label_coords(0.58, -0.1)
ax.set_ylabel("pass@1 (%)", color=TEXT)
ax.set_title("MATH-500, DeepSeek-R1-Distill-Llama-8B (8 samples/problem, ± SE)",
             fontsize=11.5, color=TEXT, loc="left")
ax.yaxis.grid(True, color=GRID, lw=0.8, ls=(0, (4, 4)))
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color(TEXT2)
ax.tick_params(colors=TEXT2, length=0)
ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=10, labelcolor=TEXT)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"math500_pass1.{ext}"), facecolor=BG)
print("wrote", os.path.join(OUT, "math500_pass1.png"))
