"""Shared helpers for the analysis scripts (tag parsing, score loading, paper reference values)."""
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
PROJ = os.path.dirname(EXP)
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, EXP)
import common  # noqa: E402

RKV_ROOT = common.RKV_ROOT
OUT_DIR = os.path.join(RKV_ROOT, "outputs")
SCORE_DIR = os.path.join(RKV_ROOT, "scores")
os.makedirs(RESULTS, exist_ok=True)

DATASETS = ["math", "aime24"]
DS_LABEL = {"math": "MATH-500", "aime24": "AIME24"}
N_EXPECTED = {"math": 500, "aime24": 30}
MAIN_N = {"math": 8, "aime24": 32}          # samples per problem in the final tables
METHODS = ["fullkv", "rkv", "snapkv"]
METHOD_LABEL = {"fullkv": "FullKV", "rkv": "R-KV", "snapkv": "SnapKV"}
BUDGETS = {"math": [128, 256, 512, 768, 1024, 1536, 2048],
           "aime24": [128, 256, 512, 768, 1024, 1536, 2048, 2560, 3072]}

# Paper Table 2, DeepSeek-R1-Distill-Llama-8B (accuracy %, budget -> value)
_PB = [128, 256, 512, 768, 1024, 1536, 2048, 2560, 3072]
PAPER_ACC = {
    ("math", "fullkv"): 82.38,
    ("aime24", "fullkv"): 49.79,
    ("math", "rkv"): dict(zip(_PB, [51.08, 67.39, 76.92, 80.21, 81.34, 82.34, 82.65])),
    ("math", "snapkv"): dict(zip(_PB, [32.53, 50.07, 64.03, 70.81, 74.43, 78.43, 80.50])),
    ("aime24", "rkv"): dict(zip(_PB, [0.42, 10.21, 29.48, 40.31, 45.26, 51.56, 52.29, 53.85, 53.13])),
    ("aime24", "snapkv"): dict(zip(_PB, [0.16, 0.94, 4.53, 11.20, 15.73, 26.04, 32.76, 39.43, 41.93])),
}


def paper_acc(dataset, method, budget):
    v = PAPER_ACC.get((dataset, method))
    if isinstance(v, dict):
        return v.get(budget)
    return v


TAG_RE = re.compile(r"^(fullkv|rkv|snapkv)(?:_b(\d+))?(?:_lam([0-9.]+))?_n(\d+)$")


def parse_tag(tag):
    """'math/rkv_b1024_lam0.1_n8' -> dict(dataset, method, budget, lam, n) or None (pilot/smoke/other)."""
    ds, name = tag.split("/", 1)
    m = TAG_RE.match(name)
    if not m:
        return None
    method, b, lam, n = m.groups()
    return {"tag": tag, "dataset": ds, "method": method, "budget": int(b) if b else None,
            "lam": float(lam) if lam is not None else None, "n": int(n)}


def is_main(info):
    """Final-table configs: MATH *_n8 / AIME *_n32, R-KV at lambda 0.1."""
    if info is None or info["n"] != MAIN_N.get(info["dataset"]):
        return False
    return info["method"] != "rkv" or info["lam"] == 0.1


def all_tags():
    return sorted(os.path.relpath(d, OUT_DIR) for d in glob.glob(os.path.join(OUT_DIR, "*", "*")) if os.path.isdir(d))


def load_summary(tag):
    p = os.path.join(SCORE_DIR, tag + ".summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def load_rows(tag):
    p = os.path.join(SCORE_DIR, tag + ".jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(line) for line in open(p)]


def output_files(tag):
    return sorted(glob.glob(os.path.join(OUT_DIR, tag, "*.json")))


def per_problem(tag, n_expected_samples=None, problems=None):
    """{problem: success rate} from the score rows; drops problems with fewer samples than expected
    (cannot happen for complete files, kept as a guard) and restricts to `problems` if given."""
    rows = load_rows(tag)
    acc = {}
    for r in rows:
        acc.setdefault(r["problem"], []).append(bool(r["correct"]))
    out = {}
    for p, v in acc.items():
        if problems is not None and p not in problems:
            continue
        if n_expected_samples and len(v) < n_expected_samples:
            continue
        out[p] = sum(v) / len(v)
    return out


def mean_se(xs):
    """mean and SE of the mean (sd / sqrt(N), ddof=1) of a list of per-problem values."""
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def sampling_se(rates, k):
    """score.py's SE: sampling noise only, problem set held fixed."""
    n = len(rates)
    if n == 0 or k < 2:
        return float("nan")
    return math.sqrt(sum(p * (1 - p) / (k - 1) for p in rates)) / n


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}"


def df_to_md(df, floatfmt=2):
    """Minimal markdown table writer (no tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(fmt(v, floatfmt))
            elif v is None:
                cells.append("–")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
