import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

EXPERIMENTS = {
    "0": "rkv_lambda0",
    "0.01": "rkv_lambda001",
    "0.1": "rkv_lambda01",
    "1": "rkv_lambda1",
}


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def write_csv(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def prepare(root):
    expected = {r["original_index"] for r in read_jsonl(root / "data/subset100/math.jsonl")}

    for lam in EXPERIMENTS:
        source = root / "outputs/ablation" / f"lambda_{lam}"
        destination = root / "results" / f"lambda_{lam}_input"
        destination.mkdir(parents=True, exist_ok=True)
        files = sorted(source.glob("shard_*.jsonl"))
        rows = []
        for file in files:
            shard = read_jsonl(file)
            rows.extend(shard)

        rows.sort(key=lambda r: (r["original_index"], r["candidate_idx"]))
        with (destination / "math.jsonl").open("w") as f:
            for row in rows:
                row["idx"] = row["original_index"] * 8 + row["candidate_idx"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Lambda {lam}: combined {len(files)} shards, {len(rows)} responses")
    return expected


def grade(root, rkv_hf_dir):
    grader = rkv_hf_dir / "evaluation/eval_math.py"
    if not grader.is_file():
        raise FileNotFoundError(f"Official grader not found: {grader}")
    for lam, exp_name in EXPERIMENTS.items():
        input_dir = root / "results" / f"lambda_{lam}_input"
        output_dir = root / "results" / f"lambda_{lam}_eval"
        output_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            sys.executable, str(grader),
            "--base_dir", str(input_dir),
            "--output_dir", str(output_dir),
            "--exp_name", exp_name,
            "--prompt_type", "cot",
            "--dataset", "math",
        ], cwd=rkv_hf_dir, check=True)


def analyze(root, expected):
    results = root / "results"
    summary = []
    all_accuracies = {}
    for lam, exp_name in EXPERIMENTS.items():
        eval_path = (results / f"lambda_{lam}_eval" / exp_name
                     / "math/default-math_math_eval.jsonl")
        input_path = results / f"lambda_{lam}_input/math.jsonl"
        rows = read_jsonl(eval_path)
        raw_rows = read_jsonl(input_path)
        problem_scores = defaultdict(list)
        for row in rows:
            problem_id = row["idx"] // 8
            correct = int(row["score"][0])
            problem_scores[problem_id].append(correct)


        # sort by problem ID so that paired tests compare the same problems.
        accuracies = np.array([np.mean(problem_scores[i]) for i in sorted(expected)])
        all_accuracies[lam] = accuracies
        mean = accuracies.mean()
        se = accuracies.std(ddof=1) / np.sqrt(len(accuracies))
        correct = sum(map(sum, problem_scores.values()))
        mean_tokens = np.mean([r["output_tokens"] for r in raw_rows])
        lower = (mean - 1.96 * se) * 100
        upper = (mean + 1.96 * se) * 100
        summary.append([
            lam, len(expected), len(rows), correct, round(mean * 100, 3),
            round(se * 100, 3), round(lower, 2), round(upper, 2),
            round(mean_tokens, 5),
        ])
        print(f"Lambda {lam}: Pass@1 = {mean * 100:.3f}%, "
              f"SE = {se * 100:.3f} pp, mean tokens = {mean_tokens:.5f}")

    write_csv(results / "ablation_summary.csv", [
        "lambda", "num_problems", "num_responses", "correct", "pass_at_1_pct",
        "se_pct", "ci_lower_pct", "ci_upper_pct", "mean_output_tokens",
    ], summary)

    comparisons = [lam for lam in EXPERIMENTS if lam != "0.1"]
    statistics = []
    for lam in comparisons:
        reference = all_accuracies["0.1"]
        other = all_accuracies[lam]
        t_stat, p = ttest_rel(reference, other)
        adjusted_p = min(float(p) * len(comparisons), 1.0)
        difference = (reference - other).mean() * 100
        statistics.append(["0.1", lam, difference, t_stat, p, adjusted_p,
                           adjusted_p < 0.05])
        print(f"0.1 vs {lam}: difference = {difference:.3f} pp, "
              f"t = {t_stat:.4f}, adjusted p = {adjusted_p:.6f}")
    write_csv(results / "ablation_statistics.csv", [
        "reference_lambda", "comparison_lambda", "difference_pp", "t_statistic",
        "p_value", "bonferroni_p_value", "significant",
    ], statistics)
    return summary


def plot(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [row[0] for row in summary]
    accuracy = [row[4] for row in summary]
    se = [row[5] for row in summary]
    tokens = [row[8] for row in summary]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].bar(x, accuracy, yerr=se, capsize=4)
    axes[0].set_ylabel("Pass@1 (%)")
    axes[0].set_ylim(0, 100)
    axes[1].bar(x, tokens)
    axes[1].set_ylabel("Mean generated tokens")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel(r"$\lambda$")
    fig.tight_layout()
    fig.savefig(root / "results/lambda_ablation.png", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-grading", action="store_true",
                        help="Reuse existing official grader outputs")
    args = parser.parse_args()
    root = Path(os.environ.get("RKV_ROOT", ".")).expanduser().resolve()
    repo = Path(__file__).resolve().parents[2]
    rkv_hf_dir = Path(os.environ.get("RKV_HF_DIR", str(repo / "R-KV/HuggingFace")))
    rkv_hf_dir = rkv_hf_dir.expanduser().resolve()
    expected = prepare(root)
    if not args.skip_grading:
        grade(root, rkv_hf_dir)
    summary = analyze(root, expected)
    plot(root, summary)
    print(f"analysis saved to {root / 'results'}")


if __name__ == "__main__":
    main()
