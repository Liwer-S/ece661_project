#!/usr/bin/env python
"""Our version of paper Tables 1/3 from $RKV_ROOT/memory/results.jsonl (read only).

Writes results/memory_table.{csv,md} (80 GB cap = H200, main) and results/memory_table_ada.csv
(30 GB cap = RTX 5000 Ada, secondary; also a section in the .md).

Per (gen_len, method, budget, sim_chunk):
  mem_saving_theory_%   1 - budget / gen_len (the paper's "Mem. Saving" column definition)
  kv_saving_ours_%      1 - kv_theoretical_gb(batch 1) / FullKV kv_theoretical_gb(batch 1, same gen_len);
                        includes the 128-token buffer, window and prompt, so slightly below the column above
  peak_alloc_b1_gb      measured torch peak allocated memory at batch 1 (incl. ~15 GB of weights)
  tput_b1               tokens/s at batch 1
  max_batch             largest batch verified to fit (search summary `max_ok`); if the search has not
                        finished, the largest non-OOM batch so far (flagged `search_done = False`)
  tput_max              throughput at max_batch: the full-length verification run if there is one,
                        otherwise the trial at max_batch (flagged when it was a shorter probe run)
  batch_ratio / tput_ratio   vs FullKV at the same gen_len and cap
Compressed-method trials with steps_run < gen_len are probe runs (memory is flat once the budget is
reached, so peak memory is representative; throughput of a probe is from the first steps only).
"""
import json
import os
import sys

import pandas as pd

import math
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common  # noqa: E402


def _fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}"


def _df_to_md(df, floatfmt=2):
    """Minimal markdown table writer (no tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(_fmt(v, floatfmt))
            elif v is None:
                cells.append("–")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


U = types.SimpleNamespace(
    RKV_ROOT=common.RKV_ROOT,
    RESULTS=os.path.join(os.path.dirname(os.path.dirname(HERE)), "results"),
    METHODS=["fullkv", "rkv", "snapkv"],
    METHOD_LABEL={"fullkv": "FullKV", "rkv": "R-KV", "snapkv": "SnapKV"},
    fmt=_fmt, df_to_md=_df_to_md)
os.makedirs(U.RESULTS, exist_ok=True)

RESULTS_JSONL = os.path.join(U.RKV_ROOT, "memory", "results.jsonl")
RATIO_LABEL = {819: "10%", 1638: "10%", 2785: "34%", 5570: "34%", 4423: "54%", 8847: "54%"}
# Paper Table 3 (Llama-8B, A100 80GB): (gen_len, method, budget) -> (mem saving %, tput@b1, max batch, tput@max)
PAPER = {
    (8192, "fullkv", None): (None, 75.44, 62, 849.13),
    (8192, "rkv", 1024): (87.50, 80.46, 402, 3251.52), (8192, "rkv", 1536): (81.25, None, 287, 2525.75),
    (8192, "rkv", 3072): (62.50, None, 150, 1520.99), (8192, "rkv", 819): (90.00, None, 479, 3809.15),
    (8192, "rkv", 2785): (66.00, None, 167, 1608.01), (8192, "rkv", 4423): (46.00, None, 105, 1257.83),
    (8192, "snapkv", 1024): (87.50, 81.26, 402, 3253.93), (8192, "snapkv", 1536): (81.25, None, 287, 2525.25),
    (8192, "snapkv", 3072): (62.50, None, 150, 1527.67), (8192, "snapkv", 819): (90.00, None, 479, 3808.81),
    (8192, "snapkv", 2785): (66.00, None, 167, 1625.46), (8192, "snapkv", 4423): (46.00, None, 105, 1269.68),
    (16384, "fullkv", None): (None, 69.41, 30, 347.03),
    (16384, "rkv", 1024): (93.75, 80.95, 402, 3188.82), (16384, "rkv", 1536): (90.63, None, 287, 2447.61),
    (16384, "rkv", 3072): (81.25, None, 150, 1406.28), (16384, "rkv", 1638): (90.00, None, 271, 2300.28),
    (16384, "rkv", 5570): (66.00, None, 82, 797.43), (16384, "rkv", 8847): (46.00, None, 46, 584.77),
    (16384, "snapkv", 1024): (93.75, 81.03, 402, 3202.17), (16384, "snapkv", 1536): (90.63, None, 287, 2449.02),
    (16384, "snapkv", 3072): (81.25, None, 150, 1413.84), (16384, "snapkv", 1638): (90.00, None, 271, 2306.26),
    (16384, "snapkv", 5570): (66.00, None, 82, 798.42), (16384, "snapkv", 8847): (46.00, None, 46, 586.43),
}
# (paper Table 3 prints 87.50 / 81.25 for SnapKV 1024 / 1536 at 16K; Table 1 and 1 - B/L give 93.75 / 90.63)


def load():
    rows = [json.loads(line) for line in open(RESULTS_JSONL) if line.strip()]
    trials = [r for r in rows if not r.get("summary")]
    summ = [r for r in rows if r.get("summary")]
    return trials, summ


def key(r):
    return (r["method"], r["budget"], r["gen_len"], r["cap_gb"], r["sim_chunk"])


def build(trials, summ, cap):
    keys = sorted({key(r) for r in trials + summ if r["cap_gb"] == cap},
                  key=lambda k: (k[2], U.METHODS.index(k[0]), k[1] or 0, k[4]))
    S = {key(s): s for s in summ}  # last summary wins
    out = []
    for k in keys:
        method, budget, gl, _, chunk = k
        T = [t for t in trials if key(t) == k]
        ok = [t for t in T if not t["oom"]]
        b1 = [t for t in ok if t["batch"] == 1]
        b1 = max(b1, key=lambda t: t["steps_run"]) if b1 else None
        s = S.get(k)
        if s:
            max_ok, min_oom, done = s["max_ok"], s["min_oom"], True
        else:
            max_ok = max((t["batch"] for t in ok), default=None)
            min_oom = min((t["batch"] for t in T if t["oom"]), default=None)
            done = False
        tput_max, tput_src = None, None
        if s and s.get("final_full_length_ok") and s.get("final_throughput_tok_s"):
            tput_max, tput_src = s["final_throughput_tok_s"], "full-length run"
        else:
            at = [t for t in ok if t["batch"] == max_ok and t.get("throughput_tok_s")]
            if at:
                t = max(at, key=lambda t: t["steps_run"])
                tput_max = t["throughput_tok_s"]
                tput_src = "full-length run" if t["steps_run"] >= gl else f"probe ({t['steps_run']} steps)"
        out.append({
            "gen_len": gl, "_m": method, "budget": budget,
            "method": U.METHOD_LABEL[method] + (" (official unchunked)" if method == "rkv" and chunk == 0 else ""),
            "budget_type": "–" if budget is None else ("ratio " + RATIO_LABEL[budget] if budget in RATIO_LABEL else "fixed"),
            "sim_chunk": chunk, "cap_gb": cap,
            "mem_saving_theory_%": None if budget is None else 100 * (1 - budget / gl),
            "kv_theoretical_b1_gb": b1["kv_theoretical_gb"] if b1 else None,
            "resident_state_b1_gb": b1["resident_state_gb_last"] if b1 else None,
            "peak_alloc_b1_gb": b1["peak_alloc_gb"] if b1 else None,
            "peak_reserved_b1_gb": b1["peak_reserved_gb"] if b1 else None,
            "tput_b1": b1.get("throughput_tok_s") if b1 else None,
            "b1_steps": b1["steps_run"] if b1 else None,
            "max_batch": max_ok, "min_oom": min_oom, "predicted_max_batch": s.get("predicted_max_batch") if s else None,
            "search_done": done, "tput_max": tput_max, "tput_max_source": tput_src,
            "full_length_verified": bool(s and s.get("final_full_length_ok")) if method != "fullkv" else done,
        })
    df = pd.DataFrame(out)
    if df.empty:
        return df
    # ratios vs FullKV at the same gen_len / cap
    for c in ["kv_saving_ours_%", "batch_ratio", "tput_ratio"]:
        df[c] = None
    for i, r in df.iterrows():
        f = df[(df["_m"] == "fullkv") & (df["gen_len"] == r["gen_len"])]
        if f.empty:
            continue
        f = f.iloc[0]
        if r["kv_theoretical_b1_gb"] and f["kv_theoretical_b1_gb"] and not pd.isna(r["budget"]):
            df.at[i, "kv_saving_ours_%"] = 100 * (1 - r["kv_theoretical_b1_gb"] / f["kv_theoretical_b1_gb"])
        if r["max_batch"] and f["max_batch"]:  # lower bound while the search is still running
            df.at[i, "batch_ratio"] = r["max_batch"] / f["max_batch"]
        if r["tput_max"] and f["tput_max"]:
            df.at[i, "tput_ratio"] = r["tput_max"] / f["tput_max"]
    # paper columns
    for c in ["paper_mem_saving_%", "paper_tput_b1", "paper_max_batch", "paper_tput_max", "paper_batch_ratio",
              "paper_tput_ratio"]:
        df[c] = None
    for i, r in df.iterrows():
        p = PAPER.get((r["gen_len"], r["_m"], r["budget"]))
        pf = PAPER.get((r["gen_len"], "fullkv", None))
        if p:
            df.at[i, "paper_mem_saving_%"], df.at[i, "paper_tput_b1"] = p[0], p[1]
            df.at[i, "paper_max_batch"], df.at[i, "paper_tput_max"] = p[2], p[3]
            df.at[i, "paper_batch_ratio"] = p[2] / pf[2]
            df.at[i, "paper_tput_ratio"] = p[3] / pf[3]
    return df.drop(columns=["_m"])


def md_table(df, paper=True):
    def f(x, nd=1):
        return U.fmt(x, nd) if x is not None and x == x else "–"
    rows = []
    for _, r in df.iterrows():
        mb = "–" if r["max_batch"] is None or r["max_batch"] != r["max_batch"] else str(int(r["max_batch"]))
        if not r["search_done"] and mb != "–":
            mb = "≥" + mb + " (search running)"
        tp = f(r["tput_max"])
        if r["tput_max_source"] and r["tput_max_source"].startswith("probe"):
            tp += "†"
        d = {"Gen": f"{r['gen_len'] // 1024}K", "Method": r["method"],
             "Budget": "–" if r["budget"] is None or r["budget"] != r["budget"] else f"{int(r['budget'])} ({r['budget_type']})",
             "Mem saving % (1−B/L)": f(r["mem_saving_theory_%"], 2),
             "KV saving % (ours)": f(r["kv_saving_ours_%"], 2),
             "Peak mem b=1 (GB)": f(r["peak_alloc_b1_gb"], 2),
             "Tok/s b=1": f(r["tput_b1"]) + ("†" if r["b1_steps"] and r["b1_steps"] < r["gen_len"] else ""),
             "Max batch": mb, "Tok/s @max": tp,
             "Batch ×": ("" if r["search_done"] else "≥") + f(r["batch_ratio"], 2),
             "Tok/s ×": f(r["tput_ratio"], 2) + ("" if r["search_done"] else " (prov.)")}
        if paper:
            d.update({"Paper batch (×)": "–" if r["paper_max_batch"] is None else
                      f"{r['paper_max_batch']} ({r['paper_batch_ratio']:.2f}×)",
                      "Paper tok/s @max (×)": "–" if r["paper_tput_max"] is None else
                      f"{r['paper_tput_max']:.0f} ({r['paper_tput_ratio']:.2f}×)",
                      "Paper tok/s b=1": f(r["paper_tput_b1"])})
        rows.append(d)
    return U.df_to_md(pd.DataFrame(rows))


def main():
    trials, summ = load()
    main_df = build(trials, summ, 80.0)
    ada = build(trials, summ, 30.0)
    main_df.to_csv(os.path.join(U.RESULTS, "memory_table.csv"), index=False)
    ada.to_csv(os.path.join(U.RESULTS, "memory_table_ada.csv"), index=False)
    unchunked = main_df["method"].str.contains("unchunked")
    note, main_rows = main_df[unchunked], main_df[~unchunked]
    L = ["# Memory and throughput (paper Tables 1/3), DeepSeek-R1-Distill-Llama-8B", "",
         "H200 with memory capped at 80 GB (`set_per_process_memory_fraction`), forced generation of exactly "
         "gen_len tokens. Paper: A100 80 GB. Max batch = largest batch verified to fit by bisection (fresh "
         "process per trial). Tok/s @max = throughput of the full-length verification run at that batch; "
         "† = from a shorter probe run (first steps only). Batch × / Tok/s × = vs FullKV at the same length. "
         "While a search is still running, max batch is the largest batch that fit so far (≥) and the ratios "
         "are provisional. R-KV uses the batch-chunked redundancy score (sim_chunk 2, identical math). Peak memory includes "
         "~15 GB of weights. Ratio budgets: 819/1638 = 10%, 2785/5570 = 34%, 4423/8847 = 54% of 8K/16K.", "",
         md_table(main_rows), ""]
    if not note.empty:
        L += ["**Note — official unchunked redundancy (sim_chunk 0):**", "", md_table(note), "",
              "The official `cal_similarity` builds several batch×n×n temporaries, so its max batch is far "
              "lower; the chunked version computes the same scores 2 sequences at a time.", ""]
    if not ada.empty:
        L += ["## Secondary: RTX 5000 Ada, 30 GB cap", "", md_table(ada, paper=False), ""]
    open(os.path.join(U.RESULTS, "memory_table.md"), "w").write("\n".join(L))
    print(main_df[["gen_len", "method", "budget", "sim_chunk", "peak_alloc_b1_gb", "max_batch", "search_done",
                   "tput_max", "tput_max_source", "batch_ratio", "tput_ratio", "paper_batch_ratio",
                   "paper_tput_ratio"]].to_string(index=False))


if __name__ == "__main__":
    main()
