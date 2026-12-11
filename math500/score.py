"""Score MATH-500 outputs with the official R-KV evaluator and build result tables.

For every config directory under --out_root (one file per problem), merge the
rows, run the official evaluation/eval_math.py on them unchanged, then compute:
  * pass@1 (mean over all samples) with a Monte Carlo standard error estimated
    from each problem's success rate: SE = sqrt(sum_i s_i^2 / k_i) / N,
    s_i^2 = k_i/(k_i-1) * p_i (1 - p_i)
  * mean output tokens and fraction truncated at the length cap
  * self-checking phrase counts per 1,000 output tokens (extension analysis)
Writes <work_dir>/results/math500_summary.csv and <work_dir>/results/math500_summary.md.
"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict

PAPER = {  # R-KV paper, DeepSeek-R1-Distill-Llama-8B, MATH-500 (values quoted in our proposal)
    "fullkv": 82.4,
    "rkv_1024": 81.3,
    "snapkv_1024": 74.4,
}
PHRASES = {
    "wait": r"\bwait\b",
    "let_me_check": r"\blet me (?:double[- ]?)?check\b",
    "let_me_verify": r"\blet me verify\b",
    "double_check": r"\bdouble[- ]?check\b",
}
ORDER = ["fullkv"] + [f"{m}_{b}" for b in (512, 1024, 1536, 2048) for m in ("snapkv", "rkv")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--eval_dir", required=True, help="R-KV/HuggingFace/evaluation")
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--max_length", type=int, default=16384)
    ap.add_argument("--n_problems", type=int, default=500)
    args = ap.parse_args()

    configs = sorted(
        d for d in os.listdir(args.out_root)
        if d != "claims" and os.path.isdir(os.path.join(args.out_root, d))
    )
    configs.sort(key=lambda c: ORDER.index(c) if c in ORDER else 99)
    summary = []
    for cfg in configs:
        files = sorted(f for f in os.listdir(os.path.join(args.out_root, cfg)) if f.endswith(".jsonl"))
        if not files:
            continue
        rows = []
        for fn in files:
            with open(os.path.join(args.out_root, cfg, fn)) as f:
                rows.extend(json.loads(l) for l in f)
        merged_dir = os.path.join(args.work_dir, "merged", cfg)
        scored_dir = os.path.join(args.work_dir, "scored", cfg)
        os.makedirs(merged_dir, exist_ok=True)
        with open(os.path.join(merged_dir, "math.jsonl"), "w") as f:
            for r in rows:
                r = {k: v for k, v in r.items() if k != "idx"}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{cfg}] scoring {len(rows)} samples from {len(files)} problems", flush=True)
        subprocess.run(
            [sys.executable, "eval_math.py", "--exp_name", "scoring", "--base_dir", merged_dir,
             "--output_dir", scored_dir, "--dataset", "math"],
            cwd=args.eval_dir, check=True, stdout=subprocess.DEVNULL,
        )
        with open(os.path.join(scored_dir, "scoring", "math", "default-math_math_eval.jsonl")) as f:
            scored = [json.loads(l) for l in f]
        assert len(scored) == len(rows), (len(scored), len(rows))

        per_problem = defaultdict(list)
        out_tokens, truncated = [], 0
        phrase_counts = defaultdict(int)
        for r, s in zip(rows, scored):
            per_problem[r["sample_idx"]].append(float(bool(s["score"][0])))
            out_tokens.append(r["output_tokens"])
            truncated += r["total_tokens"] >= args.max_length
            text = r["output"].lower()
            for name, pat in PHRASES.items():
                phrase_counts[name] += len(re.findall(pat, text))

        n = len(per_problem)
        p = [sum(v) / len(v) for v in per_problem.values()]
        acc = 100 * sum(p) / n
        var = sum((len(v) / (len(v) - 1)) * pi * (1 - pi) / len(v)
                  for v, pi in zip(per_problem.values(), p) if len(v) > 1)
        se = 100 * math.sqrt(var) / n
        tok_total = sum(out_tokens)
        row = {
            "config": cfg,
            "problems": n,
            "samples": len(rows),
            "pass@1": round(acc, 2),
            "se": round(se, 2),
            "paper": PAPER.get(cfg, ""),
            "mean_output_tokens": round(tok_total / len(rows), 1),
            "truncated_frac": round(truncated / len(rows), 4),
        }
        for name in PHRASES:
            row[f"{name}_per_1k"] = round(1000 * phrase_counts[name] / max(tok_total, 1), 3)
        row["selfcheck_total_per_1k"] = round(1000 * sum(phrase_counts.values()) / max(tok_total, 1), 3)
        summary.append(row)
        print(row, flush=True)

    os.makedirs(os.path.join(args.work_dir, "results"), exist_ok=True)
    csv_path = os.path.join(args.work_dir, "results", "math500_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    md = ["| config | problems | pass@1 (%) | ± SE | paper | mean out tokens | truncated | self-check /1k tok |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        partial = "" if r["problems"] == args.n_problems else " (partial)"
        md.append(f"| {r['config']}{partial} | {r['problems']} | {r['pass@1']:.1f} | {r['se']:.1f} | "
                  f"{r['paper']} | {r['mean_output_tokens']:.0f} | {100 * r['truncated_frac']:.1f}% | "
                  f"{r['selfcheck_total_per_1k']:.2f} |")
    with open(os.path.join(args.work_dir, "results", "math500_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
