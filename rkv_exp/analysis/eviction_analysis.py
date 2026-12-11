#!/usr/bin/env python
"""Step-level analysis of R-KV evictions (data from rkv_exp/eviction_steps.py).

A "reasoning step" is one paragraph of the output (text between blank lines).
For every step we know, at every compression event, which share of its tokens is
still in the cache, averaged over all layers and KV heads ("retention").

Questions
  Q1  Does R-KV evict different things when the answer is wrong?  Retention of the
      problem statement and of earlier steps, at the moment the model stops
      thinking (</think>), correct vs. wrong answers to the same problems.
  Q2  Do wrong runs repeat themselves, and was the earlier copy evicted when the
      repeat started?  (A step is a repeat if its word 5-gram Jaccard with an
      earlier step is >= REPEAT_J.)  The same repeat rate is measured on our
      batched FullKV and R-KV runs of the same problems as a control.
  Q3  Did wrong runs reach the correct answer earlier and then lose it?
  Q4  Retention by step type (verification / computation / other), by age.

Outputs: results/eviction/ (summary.json, eviction_summary.md, figures, case HTML).
"""
import collections
import glob
import html
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402

PROJ = common.PROJ
NAME = os.environ.get("EVICT_NAME", "math_b256_lam0.1")
SRC = os.path.join(common.RKV_ROOT, "eviction", NAME)
OUT = os.path.join(PROJ, "results", "eviction")
os.makedirs(OUT, exist_ok=True)
REPEAT_J = 0.5
VERIFY_RE = re.compile(r"^\s*(wait|but wait|hmm|hold on|let me (double[- ]?)?check|let me verify|let me make sure|"
                       r"double[- ]checking|to verify|verifying|is that (right|correct)|alternatively|"
                       r"actually|let me re-?(examine|think|consider|calculate|compute|do|check)|"
                       r"let me see if|but let me|wait,)", re.I)
COMPUTE_RE = re.compile(r"(=|\\frac|\\cdot|\\times|\d\s*[-+*/^]\s*\d)")


# ----------------------------------------------------------------------------
def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(SRC, "gens.shard*.jsonl"))):
        for line in open(f):
            rows.append(json.loads(line))
    rows.sort(key=lambda r: (r["problem"], r["seed"]))
    return rows


def token_strings(tok, ids):
    return [tok.decode([t]) for t in ids]


def segment(strs, start):
    """Split positions [start, len) into paragraphs. Returns list of (a, b) spans."""
    spans, a = [], start
    for i in range(start, len(strs)):
        if "\n\n" in strs[i]:
            if i + 1 - a >= 1:
                spans.append((a, i + 1))
            a = i + 1
    if a < len(strs):
        spans.append((a, len(strs)))
    # merge tiny spans (< 4 tokens) into the next one
    out = []
    carry = None
    for s in spans:
        if carry is not None:
            s = (carry, s[1])
            carry = None
        if s[1] - s[0] < 4:
            carry = s[0]
            continue
        out.append(s)
    if carry is not None:
        if out:
            out[-1] = (out[-1][0], len(strs))
        else:
            out.append((carry, len(strs)))
    return out


def step_type(text):
    if VERIFY_RE.search(text):
        return "verification"
    if COMPUTE_RE.search(text):
        return "computation"
    return "other"


def words5(text):
    w = re.findall(r"[A-Za-z]+|\d+|[=+\-*/^]", text.lower())
    return set(tuple(w[i:i + 5]) for i in range(len(w) - 4))


def jacc(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def norm_ans(s):
    s = s.replace(" ", "").replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac")
    s = s.replace("\\tfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "").replace("$", "")
    return s.strip(".")


def contains_answer(text, gt):
    g = norm_ans(gt)
    if len(g) < 2:  # single characters match too much
        return False
    t = norm_ans(text)
    return re.search(r"(?<![0-9A-Za-z.])" + re.escape(g) + r"(?![0-9A-Za-z])", t) is not None


class Gen:
    def __init__(self, row, tok):
        self.r = row
        z = np.load(os.path.join(SRC, "evict", f"p{row['problem']}_s{row['seed']}.npz"))
        self.ev = z["evict"]               # (L, H, n) int16, -1 = never evicted
        self.elen = z["event_len"]          # (E,) sequence length at each event
        self.strs = token_strings(tok, row["ids"])
        self.P = row["prompt_len"]
        self.n = len(row["ids"])
        self.steps = segment(self.strs, self.P)
        self.texts = ["".join(self.strs[a:b]) for a, b in self.steps]
        think = next((i for i in range(self.P, self.n) if "</think>" in self.strs[i]), None)
        self.t_end = think if think is not None else self.n - 1

    def event_before(self, pos):
        """Index of the last compression event that happened before position `pos` (-1 = none)."""
        return int(np.searchsorted(self.elen, pos, side="right")) - 1

    def retention(self, a, b, e):
        """Share of tokens [a, b) in the cache after event e (mean over layers, heads, tokens)."""
        if e < 0:
            return 1.0
        b = min(b, int(self.elen[e]))
        if b <= a:
            return 1.0
        ev = self.ev[:, :, a:b]
        return float(((ev == -1) | (ev > e)).mean())


# ----------------------------------------------------------------------------
def analyze(gens):
    per_gen = []
    step_rows = []
    for g in gens:
        r = g.r
        e_end = g.event_before(g.t_end)
        label = "correct" if r["correct"] else ("wrong_truncated" if not r["finished"] else "wrong_finished")
        d = {"problem": r["problem"], "seed": r["seed"], "label": label, "correct": r["correct"],
             "finished": r["finished"], "tokens": r["output_tokens"], "n_steps": len(g.steps),
             "events": len(g.elen), "think_closed": any("</think>" in s for s in g.strs)}
        # Q1 prompt retention at end of thinking
        d["prompt_ret_end"] = g.retention(0, g.P, e_end)
        # Q2 repeats
        sets = [words5(t) for t in g.texts]
        rep, rep_ret = 0, []
        for j in range(1, len(g.steps)):
            if len(sets[j]) < 4 or g.steps[j][0] > g.t_end:
                continue
            best, bi = 0.0, None
            for i in range(j):
                jj = jacc(sets[i], sets[j])
                if jj > best:
                    best, bi = jj, i
            if best >= REPEAT_J:
                rep += 1
                e = g.event_before(g.steps[j][0])
                rep_ret.append(g.retention(g.steps[bi][0], g.steps[bi][1], e))
        n_think = sum(1 for s in g.steps if s[0] <= g.t_end)
        d["repeat_steps"] = rep
        d["repeat_share"] = rep / max(1, n_think)
        d["repeat_src_ret"] = rep_ret
        # Q3 correct answer seen in the reasoning, then evicted?
        hits = [k for k, t in enumerate(g.texts) if g.steps[k][0] < g.t_end and contains_answer(t, r["gt"])]
        d["gt_seen"] = bool(hits)
        d["gt_first_step_rel"] = (hits[0] / max(1, n_think)) if hits else None
        d["gt_ret_end"] = (max(g.retention(g.steps[k][0], g.steps[k][1], e_end) for k in hits) if hits else None)
        per_gen.append(d)
        # Q4 per-step retention at end of thinking, with age
        for k, (a, b) in enumerate(g.steps):
            if b > g.t_end:
                break
            age = g.t_end - b
            step_rows.append({"problem": r["problem"], "seed": r["seed"], "label": label, "type": step_type(g.texts[k]),
                              "age": age, "len": b - a, "ret": g.retention(a, b, e_end),
                              "has_gt": contains_answer(g.texts[k], r["gt"])})
    return per_gen, step_rows


def paired(per_gen, key, a="correct", b="wrong"):
    """Mean over problems that have both labels of (mean key | a) - (mean key | b)."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in per_gen:
        if d[key] is None:
            continue
        lab = "correct" if d["correct"] else "wrong"
        if b == "wrong_truncated":
            lab = d["label"] if not d["correct"] else "correct"
        if b == "wrong_finished":
            lab = d["label"] if not d["correct"] else "correct"
        by[d["problem"]][lab].append(float(d[key]))
    diffs, ma, mb = [], [], []
    for p, v in by.items():
        if v[a] and v[b]:
            ma.append(np.mean(v[a]))
            mb.append(np.mean(v[b]))
            diffs.append(ma[-1] - mb[-1])
    if not diffs:
        return None
    diffs = np.array(diffs)
    se = diffs.std(ddof=1) / np.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
    return {"n_problems": len(diffs), a: round(float(np.mean(ma)), 4), b: round(float(np.mean(mb)), 4),
            "diff": round(float(diffs.mean()), 4), "se": round(float(se), 4)}


def repeat_control(problems):
    """Repeat share in our batched FullKV and R-KV runs of the same problems (text only)."""
    out = {}
    for tag in ("fullkv_n8", "rkv_b256_lam0.1_n8"):
        vals = collections.defaultdict(list)
        for p in problems:
            f = os.path.join(common.RKV_ROOT, "outputs", "math", tag, f"{p:04d}.json")
            if not os.path.exists(f):
                continue
            rec = json.load(open(f))
            for s in rec["samples"]:
                text = s.get("text") or s.get("output") or ""
                think = text.split("</think>")[0]
                paras = [x for x in re.split(r"\n\s*\n", think) if x.strip()]
                sets = [words5(x) for x in paras]
                rep = 0
                n = 0
                for j in range(len(sets)):
                    if len(sets[j]) < 4:
                        continue
                    n += 1
                    if j and max(jacc(sets[i], sets[j]) for i in range(j)) >= REPEAT_J:
                        rep += 1
                ok = s.get("correct")
                vals["all"].append(rep / max(1, n))
                fin = s.get("finished", s.get("complete"))
                vals["finished" if fin else "truncated"].append(rep / max(1, n))
        out[tag] = {k: {"n": len(v), "mean_repeat_share": round(float(np.mean(v)), 4)} for k, v in vals.items()}
    return out


# ----------------------------------------------------------------------------
def write_case(path, g, title):
    """Paragraph view: each step colored by its retention when thinking ends."""
    e_end = g.event_before(g.t_end)
    parts = []
    for k, (a, b) in enumerate(g.steps):
        ret = g.retention(a, b, e_end) if a <= g.t_end else 1.0
        txt = html.escape(g.texts[k])
        shade = int(255 - 150 * ret)
        bg = f"rgb({shade},{shade},255)" if a <= g.t_end else "#fff"
        tag = step_type(g.texts[k])
        parts.append(f'<div class="st" style="background:{bg}"><span class="m">#{k} {tag} · '
                     f'retained {ret:.0%} · tokens {a - g.P}–{b - g.P}</span>{txt}</div>')
    r = g.r
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;max-width:1000px;color:#111;background:#fff}}
.st{{white-space:pre-wrap;font:13px/1.45 ui-monospace,monospace;padding:4px 6px;margin:2px 0;border-radius:3px}}
.m{{display:block;font:11px system-ui;color:#555}}</style></head><body>
<h3>{html.escape(title)}</h3>
<p>Problem {r['problem']}, seed {r['seed']}: answer <b>{html.escape(str(r['pred']))}</b>, reference
<b>{html.escape(str(r['gt']))}</b> ({'correct' if r['correct'] else 'wrong'}; {'finished' if r['finished'] else 'hit the length limit'};
{r['output_tokens']} tokens). Prompt retained at end of thinking: {g.retention(0, g.P, e_end):.0%}.
Darker blue = more of the step still in the KV cache (all layers and heads) when the model stops thinking.</p>
{''.join(parts)}</body></html>"""
    open(path, "w").write(doc)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.MODEL_PATH, use_fast=True)
    rows = load()
    print(f"{len(rows)} generations from {SRC}")
    gens = [Gen(r, tok) for r in rows]
    per_gen, step_rows = analyze(gens)
    labs = collections.Counter(d["label"] for d in per_gen)
    S = {"n_generations": len(per_gen), "labels": labs, "n_problems": len({d["problem"] for d in per_gen}),
         "problems_with_both": len({d["problem"] for d in per_gen if d["correct"]} &
                                   {d["problem"] for d in per_gen if not d["correct"]})}

    def mean_by(key, f=lambda d: True):
        out = {}
        for lab in ("correct", "wrong_finished", "wrong_truncated"):
            v = [d[key] for d in per_gen if d["label"] == lab and d[key] is not None and f(d)]
            out[lab] = {"n": len(v), "mean": round(float(np.mean(v)), 4) if v else None}
        return out

    S["tokens"] = mean_by("tokens")
    S["prompt_ret_end"] = mean_by("prompt_ret_end")
    S["repeat_share"] = mean_by("repeat_share")
    S["gt_seen"] = mean_by("gt_seen")
    S["gt_ret_end_when_seen"] = mean_by("gt_ret_end")
    allrep = collections.defaultdict(list)
    for d in per_gen:
        allrep[d["label"]] += d["repeat_src_ret"]
    S["repeat_source_retention"] = {k: {"n": len(v), "mean": round(float(np.mean(v)), 4),
                                        "share_below_10pct": round(float(np.mean(np.array(v) < 0.1)), 4)}
                                    for k, v in allrep.items() if v}
    S["paired"] = {k: paired(per_gen, k) for k in ("prompt_ret_end", "repeat_share", "tokens", "gt_seen")}
    S["paired_finished_only"] = {k: paired(per_gen, k, b="wrong_finished") for k in ("prompt_ret_end", "repeat_share")}
    # Q4: retention by type and age bin, correct vs wrong
    bins = [0, 256, 1024, 4096, 1 << 30]
    q4 = {}
    for lab in ("correct", "wrong"):
        for typ in ("verification", "computation", "other"):
            for lo, hi in zip(bins[:-1], bins[1:]):
                v = [s["ret"] for s in step_rows if (s["label"] == "correct") == (lab == "correct")
                     and s["type"] == typ and lo <= s["age"] < hi]
                q4[f"{lab}|{typ}|age{lo}-{hi if hi < 1 << 30 else 'inf'}"] = (
                    {"n": len(v), "mean_ret": round(float(np.mean(v)), 4)} if v else None)
    S["step_retention_by_type_age"] = q4
    S["step_type_share"] = {lab: dict(collections.Counter(s["type"] for s in step_rows
                                                         if (s["label"] == "correct") == (lab == "correct")))
                            for lab in ("correct", "wrong")}
    S["repeat_control_batched_runs"] = repeat_control(sorted({d["problem"] for d in per_gen}))
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    json.dump(per_gen, open(os.path.join(OUT, "per_generation.json"), "w"), indent=0, default=str)
    json.dump(step_rows, open(os.path.join(OUT, "steps.json"), "w"))
    print(json.dumps(S, indent=1, default=str))

    # case pages: for problems with both outcomes, one wrong and one correct run
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True)
    byp = collections.defaultdict(list)
    for g in gens:
        byp[g.r["problem"]].append(g)
    for p, gs in byp.items():
        w = [g for g in gs if not g.r["correct"]]
        c = [g for g in gs if g.r["correct"]]
        if w and c:
            write_case(os.path.join(OUT, "cases", f"p{p}_wrong_s{w[0].r['seed']}.html"), w[0],
                       f"R-KV wrong: problem {p}")
            write_case(os.path.join(OUT, "cases", f"p{p}_correct_s{c[0].r['seed']}.html"), c[0],
                       f"R-KV correct: problem {p}")


if __name__ == "__main__":
    main()
