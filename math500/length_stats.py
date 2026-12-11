"""Accuracy split by whether a response finished, for the extension analysis.

Reads the merged and scored files that score.py leaves in --work_dir and, for
every config, reports the share of responses that reach the length limit
(prompt + output >= --max_length) and pass@1 over the responses that finish and
over those that are cut off. Writes <work_dir>/results/math500_length.csv.
"""

import argparse
import csv
import json
import os

ORDER = ["fullkv"] + [f"{m}_{b}" for b in (512, 1024, 1536, 2048) for m in ("snapkv", "rkv")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", required=True, help="the --work_dir given to score.py")
    ap.add_argument("--max_length", type=int, default=16384)
    args = ap.parse_args()

    scored_root = os.path.join(args.work_dir, "scored")
    configs = sorted(os.listdir(scored_root), key=lambda c: ORDER.index(c) if c in ORDER else 99)
    out = []
    for cfg in configs:
        with open(os.path.join(args.work_dir, "merged", cfg, "math.jsonl")) as f:
            rows = [json.loads(l) for l in f]
        with open(os.path.join(scored_root, cfg, "scoring", "math", "default-math_math_eval.jsonl")) as f:
            scored = [json.loads(l) for l in f]
        assert len(rows) == len(scored), (cfg, len(rows), len(scored))
        fin, cut = [], []
        for r, s in zip(rows, scored):
            ok = float(bool(s["score"][0]))
            (cut if r["total_tokens"] >= args.max_length else fin).append(ok)
        out.append({
            "config": cfg,
            "samples": len(rows),
            "truncated_pct": round(100 * len(cut) / len(rows), 2),
            "acc_finished_pct": round(100 * sum(fin) / max(len(fin), 1), 2),
            "acc_truncated_pct": round(100 * sum(cut) / max(len(cut), 1), 2),
        })
        print(out[-1], flush=True)

    os.makedirs(os.path.join(args.work_dir, "results"), exist_ok=True)
    path = os.path.join(args.work_dir, "results", "math500_length.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print("wrote", path)


if __name__ == "__main__":
    main()
