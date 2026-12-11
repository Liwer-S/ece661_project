#!/usr/bin/env python
"""Figures: AIME24 accuracy vs budget (from results/accuracy_aime.csv, written by tables.py),
max batch and memory table under the 80 GB cap (from results/memory_table.csv, written by
memory_table.py), and kept-token positions (Fig 7 style, from viz_kept_tokens.py output; not
run by default). 9.0 in wide, fonts in print points.
Output: results/poster/*.{png,pdf,svg} (PNG at 300 dpi)."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(PROJ, "results")
OUT = os.path.join(RES, "poster")
RKV_ROOT = os.environ.get("RKV_ROOT", os.path.join("/work", os.environ.get("USER", "user"), "rkv"))
os.makedirs(OUT, exist_ok=True)

RKV, SNAP, FULL = "#2a78d6", "#eb6834", "#52514e"   # validated blue/orange; neutral reference
INK, MUTED, GRID = "#1b1d21", "#52514e", "#dcdcd8"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17, "axes.titlesize": 19, "axes.labelsize": 18,
    "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 15,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none",
})

SVG_FONTS = "'DejaVu Sans', Arial, Helvetica, sans-serif"


def flatten_svg(src):
    """Make the SVG portable for design tools (Inkscape, PowerPoint, Keynote, Canva...):
    inline every <use xlink:href> (markers) as a translated copy, keep text as real,
    editable <text>, and give it common fallback fonts."""
    import copy
    import re
    import xml.etree.ElementTree as ET
    ns = {"svg": "http://www.w3.org/2000/svg", "xlink": "http://www.w3.org/1999/xlink"}
    ET.register_namespace("", ns["svg"])
    ET.register_namespace("xlink", ns["xlink"])
    root = ET.fromstring(src)
    for md in root.findall("svg:metadata", ns):
        root.remove(md)
    ids = {e.get("id"): e for e in root.iter() if e.get("id")}
    href = "{%s}href" % ns["xlink"]
    parents = {c: p for p in root.iter() for c in p}
    for use in list(root.iter("{%s}use" % ns["svg"])):
        ref = ids[(use.get(href) or use.get("href")).lstrip("#")]
        g = ET.Element("{%s}g" % ns["svg"])
        tf = f"translate({use.get('x', '0')} {use.get('y', '0')})"
        g.set("transform", (use.get("transform", "") + " " + tf).strip())
        for k in ("style", "clip-path", "fill", "stroke"):
            if use.get(k):
                g.set(k, use.get(k))
        c = copy.deepcopy(ref)
        c.attrib.pop("id", None)
        g.append(c)
        par = parents[use]
        par.insert(list(par).index(use), g)
        par.remove(use)
    out = ET.tostring(root, encoding="unicode")
    out = re.sub(r"font-family:\s*'?DejaVu Sans'?", "font-family: " + SVG_FONTS, out)
    out = re.sub(r"(font:[^;\"]*?)'?DejaVu Sans'?", r"\1" + SVG_FONTS, out)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + out


def save(fig, name):
    """PNG (300 dpi) for raster tools, PDF (vector, fonts embedded) and a flattened,
    editable-text SVG for poster editors."""
    import io
    fig.savefig(os.path.join(OUT, f"{name}.png"))
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    with open(os.path.join(OUT, f"{name}.svg"), "w") as f:
        f.write(flatten_svg(buf.getvalue()))


def fig_aime():
    rows = list(csv.DictReader(open(os.path.join(RES, "accuracy_aime.csv"))))
    full = next(r for r in rows if r["method"] == "FullKV")
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for m, c in (("R-KV", RKV), ("SnapKV", SNAP)):
        rs = sorted((r for r in rows if r["method"] == m), key=lambda r: int(r["budget"]))
        b = [int(r["budget"]) for r in rs]
        y = [float(r["pass@1"]) for r in rs]
        p = [float(r["paper"]) for r in rs]
        ax.plot(b, p, ls=(0, (4, 3)), lw=2, color=c, alpha=0.75, marker="o", ms=8,
                mfc="white", mec=c, mew=2, zorder=2)
        ax.plot(b, y, lw=3, color=c, marker="o", ms=9, mec="white", mew=2, zorder=3)
        ax.annotate(m, (b[-1], y[-1]), xytext=(10, -14 if m == "R-KV" else 0), textcoords="offset points",
                    va="center", fontsize=17, fontweight="bold", color=INK)
    fy = float(full["pass@1"])
    ax.axhline(fy, color=FULL, lw=2.5, zorder=1)
    ax.axhline(float(full["paper"]), color=FULL, lw=2, ls=(0, (4, 3)), alpha=0.75, zorder=1)
    ax.text(125, fy + 1.4, f"FullKV {fy:.1f}", color=INK, fontsize=16, fontweight="bold")
    ax.set_xscale("log", base=2)
    ticks = [128, 256, 512, 1024, 2048, 3072]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(110, 4300)
    ax.set_ylim(-2, 62)
    ax.set_xlabel("KV cache budget (tokens)")
    ax.set_ylabel("AIME24 pass@1 (%)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=INK, lw=3, marker="o", ms=8, mec="white"),
         Line2D([], [], color=INK, lw=2, ls=(0, (4, 3)), marker="o", ms=8, mfc="white", mec=INK)]
    ax.legend(h, ["Ours (32 samples)", "Paper, Table 2"], loc="lower right", frameon=False)
    fig.tight_layout()
    save(fig, "aime_vs_budget")
    plt.close(fig)


def fig_memory():
    rows = list(csv.DictReader(open(os.path.join(RES, "memory_table.csv"))))

    def get(gen, method, budget, chunk=None):
        for r in rows:
            if (int(r["gen_len"]) == gen and r["method"] == method
                    and (r["budget"] == "" if budget is None else r["budget"] and float(r["budget"]) == budget)
                    and (chunk is None or int(r["sim_chunk"]) == chunk)):
                return r
        raise KeyError((gen, method, budget))

    groups = [("8K tokens", 8192), ("16K tokens", 16384)]
    series = [("FullKV", FULL, None, None), ("SnapKV-1024", SNAP, "SnapKV", 1024), ("R-KV-1024", RKV, "R-KV", 1024)]
    fig, ax = plt.subplots(figsize=(9.0, 4.3))
    w = 0.26
    for gi, (gname, gen) in enumerate(groups):
        full = int(get(gen, "FullKV", None)["max_batch"])
        for si, (label, c, m, bud) in enumerate(series):
            r = get(gen, "FullKV", None) if m is None else get(gen, m, bud, 2 if m == "R-KV" else None)
            v = int(r["max_batch"])
            x = gi + (si - 1) * (w + 0.03)
            ax.bar(x, v, width=w, color=c, edgecolor="white", linewidth=2, zorder=3)
            txt = f"{v}" if m is None else f"{v}\n{v / full:.1f}×"
            ax.text(x, v + 8, txt, ha="center", va="bottom", fontsize=15, color=INK,
                    fontweight="bold" if m == "R-KV" else "normal")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g for g, _ in groups])
    ax.set_xlabel("Generation length")
    ax.set_ylabel("Max batch size (80 GB cap)")
    ax.set_ylim(0, 640)
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=c) for _, c, _, _ in series], [s[0] for s in series],
              loc="upper left", frameon=False, ncol=3)
    fig.tight_layout()
    save(fig, "max_batch")
    plt.close(fig)


def fig_memory_table():
    rows = list(csv.DictReader(open(os.path.join(RES, "memory_table.csv"))))

    def r(gen, method):
        return next(x for x in rows if int(x["gen_len"]) == gen and x["method"] == method
                    and (method == "FullKV" or (float(x["budget"]) == 1024 and int(x["sim_chunk"]) == 2)))

    body = []
    for gen in (8192, 16384):
        f, k = r(gen, "FullKV"), r(gen, "R-KV")
        body.append([f"Max batch, {gen // 1024}K", f["max_batch"], k["max_batch"],
                     f"{float(k['batch_ratio']):.1f}×", f"{float(k['paper_batch_ratio']):.1f}×"])
    for gen in (8192, 16384):
        f, k = r(gen, "FullKV"), r(gen, "R-KV")
        body.append([f"Tokens/s, {gen // 1024}K", f"{float(f['tput_max']):,.0f}", f"{float(k['tput_max']):,.0f}",
                     f"{float(k['tput_ratio']):.1f}×", f"{float(k['paper_tput_ratio']):.1f}×"])
    f, k = r(16384, "FullKV"), r(16384, "R-KV")
    body.append(["KV cache / seq., 16K", f"{float(f['kv_theoretical_b1_gb']):.2f} GB",
                 f"{float(k['kv_theoretical_b1_gb']):.2f} GB", f"−{float(k['kv_saving_ours_%']):.0f}%",
                 f"−{float(k['paper_mem_saving_%']):.0f}%"])
    head = ["", "FullKV", "R-KV-1024", "Gain\n(ours)", "Gain\n(paper)"]
    fig, ax = plt.subplots(figsize=(9.0, 3.3))
    ax.axis("off")
    tb = ax.table(cellText=body, colLabels=head, loc="center", cellLoc="center",
                  colWidths=[0.32, 0.16, 0.19, 0.16, 0.16])
    tb.auto_set_font_size(False)
    tb.set_fontsize(16)
    tb.scale(1, 2.2)
    for (i, j), c in tb.get_celld().items():
        c.set_edgecolor(GRID)
        c.visible_edges = "B"
        if i == 0:
            c.set_height(c.get_height() * 1.6)
            c.set_text_props(fontweight="bold", color=INK)
            c.visible_edges = "B"
            c.set_edgecolor(MUTED)
        if j == 0:
            c._loc = "left"
            c.set_text_props(ha="left")
        if i > 0 and j == 3:
            c.set_text_props(fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "memory_table")
    plt.close(fig)


def fig_kept(run="math437_b256"):
    recs = {}
    for line in open(os.path.join(RKV_ROOT, "viz", run, "generations.jsonl")):
        r = json.loads(line)
        recs[(r["method"], r["seed"])] = r
    summ = json.load(open(os.path.join(RKV_ROOT, "viz", run, "summary.json")))
    seed = summ["fig7_seed"]
    layer = 31
    fig, axes = plt.subplots(4, 1, figsize=(9.0, 7.6),
                             gridspec_kw={"height_ratios": [1.5, 0.8, 1.5, 0.8], "hspace": 0.55})
    for k, (m, c, name) in enumerate((("snapkv", SNAP, "SnapKV"), ("rkv", RKV, "R-KV"))):
        r = recs[(m, seed)]
        kept = r["kept_last"][layer]
        last = max(max(h) for h in kept) + 1
        grid = np.zeros((len(kept), last))
        for h, idx in enumerate(kept):
            grid[h, idx] = 1
        ax = axes[2 * k]
        from matplotlib.colors import ListedColormap
        ax.imshow(grid, aspect="auto", interpolation="nearest", cmap=ListedColormap(["#f3f3f1", c]))
        ax.axvline(r["prompt_len"] - 0.5, color=INK, lw=1.5, ls="--")
        verdict = "correct" if r["correct"] else "wrong"
        ax.set_title(f"{name}: {verdict} answer, {r['output_tokens']:,} output tokens", loc="left",
                     fontsize=17, fontweight="bold")
        ax.set_yticks([0, 7])
        ax.set_yticklabels(["head 0", "head 7"])
        ax.grid(False)
        ax.set_xlim(-0.5, last - 0.5)
        ax2 = axes[2 * k + 1]
        allk = np.zeros(last)
        n_lay = 0
        for L in r["kept_last"]:
            if L is None:
                continue
            n_lay += 1
            for idx in L:
                allk[idx] += 1
        allk /= n_lay * len(kept)
        wdw = max(1, last // 80)
        sm = np.convolve(allk, np.ones(wdw) / wdw, mode="same")
        ax2.fill_between(np.arange(last), sm, color=c, alpha=0.85, lw=0)
        ax2.axvline(r["prompt_len"] - 0.5, color=INK, lw=1.5, ls="--")
        ax2.set_xlim(0, last)
        ax2.set_ylim(0, 1)
        ax2.set_yticks([0, 1])
        ax2.set_ylabel("all\nlayers", fontsize=14)
        ax2.grid(axis="x", visible=False)
    axes[-1].set_xlabel("Token position in the sequence (prompt + generated)")
    axes[0].set_ylabel("layer 31", fontsize=14)
    axes[2].set_ylabel("layer 31", fontsize=14)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.95, bottom=0.09)
    fig.savefig(os.path.join(OUT, "kept_tokens.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_aime()
    fig_memory()
    fig_memory_table()
    print("wrote", sorted(os.listdir(OUT)))
