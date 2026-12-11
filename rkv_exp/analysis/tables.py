#!/usr/bin/env python
"""Accuracy tables from the score files written by score.py.

Writes results/accuracy_<dataset>.{csv,md} and results/paired_<dataset>.csv for every dataset that
has scored outputs (in this repository: AIME24 -> results/accuracy_aime.{csv,md}).

pass@1 = mean over problems of the per-problem success rate (all samples of a problem).
se     = SE of the per-problem rates, sd(p_i)/sqrt(N)  -> includes problem-to-problem variation.
se_sampling = score.py's SE (sampling noise only, problem set held fixed); smaller.
Paired differences: d_i = p_i(A) - p_i(B) on the problems both configs have; mean ± sd(d)/sqrt(N).
Coverage = problems with a complete output file (all samples) / problems expected; configs still
running are reported with their coverage, never silently averaged as if complete.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import util as U  # noqa: E402


def count_files(tag):
    """(#complete files, #in-progress files) on disk right now."""
    done = prog = 0
    for fp in U.output_files(tag):
        with open(fp) as f:
            head = f.read(4096)  # "complete" is written before the (large) samples list
        if '"complete": true' in head:
            done += 1
        else:
            prog += 1
    return done, prog


def config_row(info, problems=None, n_expected=None):
    tag, ds = info["tag"], info["dataset"]
    summ = U.load_summary(tag)
    rates = U.per_problem(tag, info["n"], problems)
    m, se = U.mean_se(list(rates.values()))
    n_exp = n_expected or U.N_EXPECTED[ds]
    paper = U.paper_acc(ds, info["method"], info["budget"]) if info["method"] != "rkv" or info["lam"] == 0.1 else None
    row = {
        "dataset": ds, "method": U.METHOD_LABEL[info["method"]], "budget": info["budget"] or "full",
        "lam": info["lam"], "n_samples": info["n"], "tag": tag,
        "n_problems": len(rates), "n_expected": n_exp, "coverage": round(len(rates) / n_exp, 3),
        "pass@1": 100 * m, "se": 100 * se,
        "se_sampling": 100 * U.sampling_se(list(rates.values()), info["n"]),
        "paper": paper, "diff_vs_paper": (100 * m - paper) if paper is not None and rates else None,
        "mean_output_tokens": summ.get("mean_output_tokens") if summ and problems is None else None,
        "truncated_frac": summ.get("truncated_frac") if summ and problems is None else None,
        "grader_timeouts": summ.get("grader_timeouts") if summ else None,
        "scored": summ is not None,
    }
    return row, rates


def accuracy_tables():
    infos = [U.parse_tag(t) for t in U.all_tags()]
    infos = [i for i in infos if i]
    pp_all = {}
    for ds in U.DATASETS:
        rows, rates = [], {}
        for i in infos:
            if i["dataset"] != ds or not U.is_main(i):
                continue
            r, pp = config_row(i)
            on_disk, in_prog = count_files(i["tag"])
            r["files_complete"], r["files_in_progress"] = on_disk, in_prog
            rows.append(r)
            rates[(i["method"], i["budget"])] = pp
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        df["_m"] = df["method"].map({"FullKV": 0, "R-KV": 1, "SnapKV": 2})
        df["_b"] = df["budget"].map(lambda b: 0 if b == "full" else int(b))
        df = df.sort_values(["_m", "_b"]).drop(columns=["_m", "_b"])
        short = "aime" if ds == "aime24" else "math"
        df.to_csv(os.path.join(U.RESULTS, f"accuracy_{short}.csv"), index=False)

        # paired comparisons per budget
        prs = []
        full = rates.get(("fullkv", None), {})
        budgets = sorted({b for (m, b) in rates if b is not None})
        for b in budgets:
            for a, bb, label in [("rkv", "snapkv", "R-KV − SnapKV"), ("rkv", "fullkv", "R-KV − FullKV"),
                                 ("snapkv", "fullkv", "SnapKV − FullKV")]:
                A = rates.get((a, b))
                B = full if bb == "fullkv" else rates.get((bb, b))
                if not A or not B:
                    continue
                common_p = sorted(set(A) & set(B))
                d = [A[p] - B[p] for p in common_p]
                m, se = U.mean_se(d)
                pa = U.paper_acc(ds, a, b)
                pb = U.paper_acc(ds, bb, b)
                prs.append({"dataset": ds, "budget": b, "comparison": label, "n_problems": len(common_p),
                            "diff": 100 * m, "se": 100 * se, "z": m / se if se and se > 0 else None,
                            "paper_diff": (pa - pb) if pa is not None and pb is not None else None})
        pdf = pd.DataFrame(prs)
        pdf.to_csv(os.path.join(U.RESULTS, f"paired_{short}.csv"), index=False)
        pp_all[ds] = (df, pdf)
        write_md(ds, df, pdf, short)
    return pp_all


def write_md(ds, df, pdf, short):
    L = [f"# {U.DS_LABEL[ds]} accuracy (DeepSeek-R1-Distill-Llama-8B)", "",
         f"pass@1 (%) = mean over problems of the per-problem success rate, {U.MAIN_N[ds]} samples per problem. "
         "± = SE of the per-problem rates (sd/√N); `se_sampling` in the CSV is the smaller SE that holds the "
         "problem set fixed (score.py). Paper = Table 2, Llama-8B. Coverage = problems with all samples "
         f"finished / {U.N_EXPECTED[ds]}; rows marked * are still running and are not comparable yet.", ""]
    t = pd.DataFrame({
        "Method": df["method"], "Budget": df["budget"],
        "Ours pass@1": [f"{U.fmt(a)} ± {U.fmt(s)}" for a, s in zip(df["pass@1"], df["se"])],
        "Paper": [U.fmt(p) for p in df["paper"]],
        "Ours − paper": [U.fmt(x) for x in df["diff_vs_paper"]],
        "Coverage": [f"{n}/{e}" + ("" if n == e else " *") for n, e in zip(df["n_problems"], df["n_expected"])],
        "Mean out tokens": [U.fmt(x, 0) for x in df["mean_output_tokens"]],
        "Truncated": [U.fmt(100 * x, 1) + "%" if x == x and x is not None else "–" for x in df["truncated_frac"]],
    })
    L += [U.df_to_md(t), ""]
    if ds == "aime24":
        s16 = U.load_summary("aime24/fullkv_n16")
        if s16:
            rates = U.per_problem("aime24/fullkv_n16", 16)
            m, se = U.mean_se(list(rates.values()))
            L += [f"Note: AIME FullKV with 16 samples (aime24/fullkv_n16, = first 16 samples of fullkv_n32): "
                  f"{100 * m:.2f} ± {100 * se:.2f} ({len(rates)}/30 problems).", ""]
    if not pdf.empty:
        L += ["## Paired differences (percentage points)", "",
              "Per-problem difference of success rates on the problems both configs cover; ± = SE of the "
              "per-problem differences. z = diff / SE.", ""]
        t2 = pd.DataFrame({
            "Budget": pdf["budget"], "Comparison": pdf["comparison"],
            "Ours": [f"{U.fmt(a)} ± {U.fmt(s)}" for a, s in zip(pdf["diff"], pdf["se"])],
            "z": [U.fmt(z, 1) for z in pdf["z"]],
            "Paper": [U.fmt(x) for x in pdf["paper_diff"]], "N": pdf["n_problems"]})
        L += [U.df_to_md(t2), ""]
    to = df["grader_timeouts"].fillna(0).sum()
    L += [f"Grader timeouts (counted as wrong by score.py): {int(to)} samples in total.", ""]
    open(os.path.join(U.RESULTS, f"accuracy_{short}.md"), "w").write("\n".join(L))


if __name__ == "__main__":
    out = accuracy_tables()
    for ds, (df, pdf) in out.items():
        print(df[["method", "budget", "n_problems", "pass@1", "se", "paper", "diff_vs_paper"]].to_string(index=False))
