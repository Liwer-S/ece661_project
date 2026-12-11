#!/usr/bin/env python
"""Summarize rkv_exp/eviction_divergence.py output (CPU).

  D1  How often does an R-KV token fall outside FullKV's sampling nucleus?
      Before the first compression event the two caches are identical, so the
      rate there is the numerical-noise floor.
  D2  At those divergence tokens, how much of FullKV's attention goes to tokens
      R-KV had already evicted, compared with random control tokens of the
      same generation?
  D3  Which reasoning steps hold that evicted attention mass (prompt, step type,
      how far back), for wrong vs. correct answers?
  D4  Case list for reading: divergence tokens in wrong runs with context and
      the evicted source steps.

Outputs: results/eviction/divergence_summary.json, divergence_cases.md
"""
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eviction_analysis as ea  # noqa: E402

OUT = ea.OUT


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ea.common.MODEL_PATH, use_fast=True)
    div = {}
    for f in glob.glob(os.path.join(ea.SRC, "divergence.shard*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            div[(r["problem"], r["seed"])] = r
    gens = {(r["problem"], r["seed"]): r for r in ea.load()}
    print(f"{len(div)} replayed generations")

    S = {}
    # D1 divergence rates (noise floor = positions before the first event)
    pre, post = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
    per_gen_rate = []
    for k, d in div.items():
        lab = "correct" if d["correct"] else "wrong"
        n_out = d["output_tokens"]
        fe = max(0, d["first_event_rel"])
        pos = np.array(d["div_positions_rel"], int)
        n_pre = min(fe, n_out)
        pre[lab][0] += int((pos < fe).sum())
        pre[lab][1] += n_pre
        post[lab][0] += int((pos >= fe).sum())
        post[lab][1] += max(0, n_out - n_pre)
        if n_out - n_pre > 50:
            per_gen_rate.append((d["problem"], lab, (pos >= fe).sum() / (n_out - n_pre)))
    S["div_rate_before_first_event"] = {k: round(v[0] / max(1, v[1]), 5) for k, v in pre.items()}
    S["div_rate_after_first_event"] = {k: round(v[0] / max(1, v[1]), 5) for k, v in post.items()}
    byp = collections.defaultdict(lambda: collections.defaultdict(list))
    for p, lab, v in per_gen_rate:
        byp[p][lab].append(v)
    dd = [np.mean(v["wrong"]) - np.mean(v["correct"]) for v in byp.values() if v["wrong"] and v["correct"]]
    S["div_rate_paired_wrong_minus_correct"] = {"n_problems": len(dd), "diff": round(float(np.mean(dd)), 5),
                                                "se": round(float(np.std(dd, ddof=1) / np.sqrt(len(dd))), 5)}

    # D2 evicted attention mass, divergence vs control (paired within generation)
    pairs = collections.defaultdict(list)
    allp = collections.defaultdict(list)
    for d in div.values():
        lab = "correct" if d["correct"] else "wrong"
        dv = [p["evicted_mass"] for p in d["probes"] if p["kind"] == "divergence"]
        cv = [p["evicted_mass"] for p in d["probes"] if p["kind"] == "control"]
        allp[(lab, "divergence")] += dv
        allp[(lab, "control")] += cv
        if dv and cv:
            pairs[lab].append(np.mean(dv) - np.mean(cv))
    S["evicted_mass"] = {f"{a}|{b}": {"n": len(v), "mean": round(float(np.mean(v)), 4),
                                      "median": round(float(np.median(v)), 4)} for (a, b), v in allp.items() if v}
    S["evicted_mass_div_minus_control_paired"] = {
        k: {"n_gens": len(v), "diff": round(float(np.mean(v)), 4),
            "se": round(float(np.std(v, ddof=1) / np.sqrt(len(v))), 4) if len(v) > 1 else None}
        for k, v in pairs.items()}

    # D3 sources of evicted mass at divergence tokens
    src = collections.defaultdict(lambda: collections.defaultdict(float))
    tot = collections.defaultdict(float)
    cache_g = {}
    for key, d in div.items():
        lab = "correct" if d["correct"] else "wrong"
        if key not in cache_g:
            g = ea.Gen(gens[key], tok)
            cache_g[key] = g
        g = cache_g[key]
        for p in d["probes"]:
            for s, m in p["top_evicted_sources"]:
                kk = f"{lab}|{p['kind']}"
                tot[kk] += m
                if s == "prompt":
                    src[kk]["prompt"] += m
                else:
                    s = int(s)
                    typ = ea.step_type(g.texts[s])
                    dist = p["t"] - g.steps[s][1]
                    band = "<512 back" if dist < 512 else ("512-2K back" if dist < 2048 else ">2K back")
                    src[kk][typ] += m
                    src[kk][band] += m
                    if ea.contains_answer(g.texts[s], gens[key]["gt"]):
                        src[kk]["step containing the correct answer"] += m
    S["evicted_mass_sources_share"] = {k: {s: round(v / tot[k], 4) for s, v in sorted(dct.items())}
                                       for k, dct in src.items()}
    json.dump(S, open(os.path.join(OUT, "divergence_summary.json"), "w"), indent=1)
    print(json.dumps(S, indent=1))

    # D4 case list (wrong runs): first few divergence probes with context and evicted sources
    lines = ["# Divergence tokens in wrong R-KV answers (budget 256)\n",
             "Token = R-KV token that FullKV could not have sampled. `evicted` = share of FullKV's attention "
             "at that token that falls on tokens R-KV had already evicted.\n"]
    for key in sorted(div):
        d = div[key]
        if d["correct"]:
            continue
        g = cache_g.get(key) or ea.Gen(gens[key], tok)
        r = gens[key]
        lines.append(f"\n## p{key[0]} s{key[1]}: pred `{r['pred']}`, gt `{r['gt']}`, "
                     f"{'finished' if r['finished'] else 'TRUNCATED'}, {r['output_tokens']} tokens, "
                     f"{d['n_div']} divergence tokens\n")
        for p in [p for p in d["probes"] if p["kind"] == "divergence"][:8]:
            t = p["t"]
            ctx = "".join(g.strs[max(g.P, t - 40):t]).replace("\n", "⏎")
            lines.append(f"- tok {p['rel']} (p_full={p['p_full']:.3f}, evicted={p['evicted_mass']:.2f}): "
                         f"…{ctx}**[{g.strs[t]}]**")
            for s, m in p["top_evicted_sources"][:2]:
                if s == "prompt":
                    lines.append(f"    - evicted source: PROMPT ({m:.2f})")
                else:
                    s = int(s)
                    lines.append(f"    - evicted source: step #{s} ({m:.2f}): "
                                 f"{g.texts[s][:160].strip()!r}")
    open(os.path.join(OUT, "divergence_cases.md"), "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
