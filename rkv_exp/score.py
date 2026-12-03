#!/usr/bin/env python
"""Score worker outputs with the official R-KV answer extraction and grader.

For each config directory under outputs/, writes
  scores/<dataset>/<config>.jsonl   one row per sample (pred, gt, correct, ...)
  scores/<dataset>/<config>.summary.json
and prints pass@1 with a sampling standard error.

pass@1 = mean over problems of the per-problem success rate.
SE (sampling noise on the fixed problem set) =
  sqrt( sum_i p_i (1 - p_i) / (k_i - 1) ) / N,  p_i = success rate of problem i.

Usage:
  python rkv_exp/score.py aime24/rkv_b1024_lam0.1_n32 [more tags ...] [--first_k 16]
  python rkv_exp/score.py --all
"""
import argparse
import glob
import json
import math
import os
import sys
from concurrent.futures import TimeoutError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

sys.path.insert(0, common.EVAL_DIR)
from parser import parse_ground_truth, run_execute  # noqa: E402  (official)
from grader import math_equal_process  # noqa: E402  (official)
from pebble import ProcessPool  # noqa: E402

# As in the official eval_math.py; the last entry is the Chinese "Problem:" marker, written as escapes.
STOP_WORDS = ["</s>", "<|im_end|>", "<|endoftext|>", "\n\u9898\u76ee\uff1a"]


def ground_truth(dataset, example):
    ex = dict(example)
    if "solution" not in ex:
        ex["solution"] = ex["answer"]
    return parse_ground_truth(ex, dataset)[1]


def extract(dataset, text):
    for w in STOP_WORDS:
        if w in text:
            text = text.split(w)[0].strip()
    pred, _ = run_execute(None, text, "cot", dataset)
    return pred


def score_tag(tag, first_k=None, workers=8):
    dataset = tag.split("/")[0]
    problems = common.load_problems(dataset)
    files = sorted(glob.glob(os.path.join(common.RKV_ROOT, "outputs", tag, "*.json")))
    rows, incomplete = [], []
    for fp in files:
        rec = json.load(open(fp))
        if not rec.get("complete"):
            incomplete.append(rec["problem"])
            continue
        gt = ground_truth(dataset, problems[rec["problem"]])
        samples = sorted(rec["samples"], key=lambda s: s["sample_id"])
        if first_k:
            samples = samples[:first_k]
        for s in samples:
            rows.append({"problem": rec["problem"], "sample_id": s["sample_id"], "gt": gt,
                         "pred": extract(dataset, s["text"]), "output_tokens": s["output_tokens"],
                         "finished": s["finished"]})
    params = [(i, r["pred"], r["gt"]) for i, r in enumerate(rows)]
    timeouts = 0
    with ProcessPool(max_workers=workers) as pool:
        it = pool.map(math_equal_process, params, timeout=3).result()
        for r in rows:
            try:
                r["correct"] = bool(next(it))
            except TimeoutError:
                r["correct"] = False
                timeouts += 1

    per_prob = {}
    for r in rows:
        per_prob.setdefault(r["problem"], []).append(r["correct"])
    n = len(per_prob)
    rates = {p: sum(v) / len(v) for p, v in per_prob.items()}
    acc = sum(rates.values()) / n if n else float("nan")
    var = sum(rates[p] * (1 - rates[p]) / (len(per_prob[p]) - 1)
              for p in per_prob if len(per_prob[p]) > 1)
    se = math.sqrt(var) / n if n else float("nan")
    toks = [r["output_tokens"] for r in rows]
    summary = {
        "tag": tag, "first_k": first_k, "n_problems": n, "n_samples": len(rows),
        "pass@1": round(100 * acc, 2), "se": round(100 * se, 2),
        "mean_output_tokens": round(sum(toks) / len(toks), 1) if toks else None,
        "truncated_frac": round(sum(not r["finished"] for r in rows) / len(rows), 4) if rows else None,
        "grader_timeouts": timeouts, "incomplete_problems": incomplete,
        "per_problem_rate": {str(p): rates[p] for p in sorted(rates)},
    }
    suffix = f".first{first_k}" if first_k else ""
    out = os.path.join(common.RKV_ROOT, "scores", tag + suffix)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out + ".summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--first_k", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    tags = list(args.tags)
    if args.all:
        base = os.path.join(common.RKV_ROOT, "outputs")
        tags = sorted(os.path.relpath(d, base) for d in glob.glob(os.path.join(base, "*", "*")) if os.path.isdir(d))
    for tag in tags:
        s = score_tag(tag, args.first_k, args.workers)
        print(f"{tag:45s} problems={s['n_problems']:4d} samples={s['n_samples']:6d} "
              f"pass@1={s['pass@1']:6.2f} ± {s['se']:.2f}  len={s['mean_output_tokens']} "
              f"trunc={s['truncated_frac']} incomplete={len(s['incomplete_problems'])}")


if __name__ == "__main__":
    main()
