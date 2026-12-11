#!/usr/bin/env python
"""Kept-token visualizations: paper Fig 5 (selection scores vs lambda) and Fig 7
(which tokens SnapKV and R-KV keep, colored by how many KV heads keep them).

Generation uses the official kv_cluster classes with their own
`record_kept_token_indices=True` bookkeeping, at batch size 1 (the official
recording code assumes one sequence). For each seed we generate with SnapKV and
with R-KV, grade both answers, and keep the kept-token indices of the last
compression step for every layer. A seed where R-KV is right and SnapKV is wrong
is used for Fig 7 (the paper shows such a case); the per-seed accuracy of both
methods is saved too, so the selection is visible.

Fig 5 hooks the R-KV run: at each of the first --events compression steps, for
every layer and KV head, it recomputes the official pooled attention score and
redundancy score of the cache (same functions as R1KV.update_kv) and forms
  score(lambda) = lambda * attention - (1 - lambda) * redundancy
for lambda in --lambdas. It plots the scores of head --fig5_head in layer
--fig5_layer over the first 128 cache positions (as in the paper) and, over all
layers and heads, measures how the kept set at each lambda overlaps with the
attention-only (lambda=1) and redundancy-only (lambda=0) sets and whether the
first 4 tokens are kept. These extra hooks only read the cache; they do not
change what is kept.

Outputs go to $RKV_ROOT/viz/<run_name>/ (JSON, HTML, PNG/PDF).

Example
  python rkv_exp/viz_kept_tokens.py --dataset gsm8k --problem 1281 --budget 128 --seeds 0-15
"""
import argparse
import html
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

sys.path.insert(0, common.EVAL_DIR)
from parser import parse_ground_truth, run_execute  # noqa: E402  (official)
from grader import math_equal  # noqa: E402  (official)

# As in the official eval_math.py; the last entry is the Chinese "Problem:" marker, written as escapes.
STOP_WORDS = ["</s>", "<|im_end|>", "<|endoftext|>", "\n\u9898\u76ee\uff1a"]
QUESTION_KEY = {"aime24": "question", "math": "problem", "gsm8k": "question"}
DEFAULT_LAMBDAS = [0.0, 0.01, 0.1, 0.2, 0.4, 1.0]


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def load_example(dataset, idx):
    path = os.path.join(common.DATA_DIR, f"{dataset}.jsonl")
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return rows[idx]


def grade(dataset, example, text):
    ex = dict(example)
    if "solution" not in ex and "answer" in ex:
        ex["solution"] = ex["answer"]
    gt = parse_ground_truth(ex, dataset)[1]
    for w in STOP_WORDS:
        if w in text:
            text = text.split(w)[0].strip()
    pred, _ = run_execute(None, text, "cot", dataset)
    try:
        ok = bool(math_equal(pred, gt))
    except Exception:
        ok = False
    return pred, gt, ok


# --------------------------------------------------------------------------
# Fig 5 hook: score distributions under different lambdas
# --------------------------------------------------------------------------
class ScoreHook:
    """Wraps R1KV.update_kv of every layer. At the first `events` compression
    steps it recomputes the official attention and redundancy scores (read only)."""

    def __init__(self, model, lambdas, events, fig_layer, fig_head):
        import torch
        import torch.nn.functional as F
        from rkv.compression import r1_kv

        self.lambdas = lambdas
        self.max_events = events
        self.fig_layer, self.fig_head = fig_layer, fig_head
        self.raw = []    # per event: dict(attn, sim) for fig_layer/fig_head (full cache, minus window)
        self.stats = []  # per (event, layer, head, lambda): overlap stats
        self.count = {}  # layer -> events seen
        for li, layer in enumerate(model.model.layers):
            kvc = layer.self_attn.kv_cluster
            orig = kvc.update_kv

            def wrapped(k, q, v, _li=li, _kvc=kvc, _orig=orig):
                n = k.shape[-2]
                e = self.count.get(_li, 0)
                if n >= _kvc.budget and e < self.max_events:
                    self.count[_li] = e + 1
                    with torch.no_grad():
                        self._measure(_li, e, k, q, _kvc, torch, F, r1_kv)
                return _orig(k, q, v)

            kvc.update_kv = wrapped

    def _measure(self, li, e, k, q, kvc, torch, F, r1_kv):
        w = kvc.window_size
        attn = r1_kv.compute_attention_scores(q, k)
        attn = torch.softmax(attn[:, :, -w:, :-w], dim=-1, dtype=torch.float32).mean(dim=-2)
        attn = F.max_pool1d(attn, kernel_size=kvc.kernel_size, padding=kvc.kernel_size // 2, stride=1)
        sim = r1_kv.cal_similarity(k, retain_ratio=kvc.retain_ratio,
                                   retain_direction=kvc.retain_direction)[:, :, :-w].float()
        attn, sim = attn[0].float(), sim[0]  # (heads, n - w)
        keep = kvc.budget - w
        sets = {}
        for lam in self.lambdas:
            # same arithmetic as R1KV (bf16 inputs there; float here, so ties can differ)
            sc = attn * lam - sim * (1 - lam)
            sets[lam] = sc.topk(keep, dim=-1).indices
        n_heads = attn.shape[0]
        for lam in self.lambdas:
            for h in range(n_heads):
                s = set(sets[lam][h].tolist())
                s1 = set(sets[1.0][h].tolist()) if 1.0 in sets else None
                s0 = set(sets[0.0][h].tolist()) if 0.0 in sets else None
                self.stats.append({
                    "event": e, "layer": li, "head": h, "lambda": lam, "cache_len": int(k.shape[-2]),
                    "first4_kept": sum(i in s for i in range(4)),
                    "jaccard_attention_only": (len(s & s1) / len(s | s1)) if s1 is not None else None,
                    "jaccard_redundancy_only": (len(s & s0) / len(s | s0)) if s0 is not None else None,
                })
        if li == self.fig_layer:
            self.raw.append({"event": e, "cache_len": int(k.shape[-2]),
                             "attn": attn[self.fig_head].cpu().tolist(),
                             "sim": sim[self.fig_head].cpu().tolist()})


# --------------------------------------------------------------------------
# generation with the official kept-index recording
# --------------------------------------------------------------------------
def load(method, budget, lam):
    cfg = {"dataset": "math", "method": method, "budget": budget, "mix_lambda": lam, "num_samples": 1}
    import rkv.monkeypatch as mp
    orig_replace = mp.replace_llama

    def replace_with_record(cc):  # turn on the official recording for this load only
        cc = dict(cc)
        cc["method_config"] = dict(cc["method_config"], record_kept_token_indices=True)
        return orig_replace(cc)

    mp.replace_llama = replace_with_record
    try:
        tok, model = common.load_model(cfg)
    finally:
        mp.replace_llama = orig_replace
    # keep only the latest step in the official lists (only the last one is used)
    import torch  # noqa: F401
    for layer in model.model.layers:
        kvc = layer.self_attn.kv_cluster
        assert kvc.record_kept_token_indices, "recording was not enabled"
        orig = kvc.update_kv

        def trimmed(k, q, v, _kvc=kvc, _orig=orig):
            out = _orig(k, q, v)
            for name in ("kept_token_indices", "kept_attention_scores",
                         "kept_similarity_scores", "kept_final_scores"):
                lst = getattr(_kvc, name, None)
                if lst is not None and len(lst) > 1:
                    del lst[:-1]
            return out

        kvc.update_kv = trimmed
    return tok, model


def reset_recording(model):
    for layer in model.model.layers:
        kvc = layer.self_attn.kv_cluster
        kvc.evicted_token_num = 0
        for name in ("kept_token_indices", "kept_attention_scores",
                     "kept_similarity_scores", "kept_final_scores"):
            if hasattr(kvc, name):
                getattr(kvc, name).clear()


def generate_one(tok, model, prompt, seed, max_length):
    import torch
    from transformers import set_seed
    common.reset_compression_state(model)
    reset_recording(model)
    inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    set_seed(seed)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inp, max_length=max_length, do_sample=True, temperature=0.6,
                             top_p=0.95, num_beams=1, num_return_sequences=1,
                             pad_token_id=tok.pad_token_id)
    wall = time.time() - t0
    ids = out[0].tolist()
    prompt_len = inp.input_ids.shape[1]
    kept = []
    for layer in model.model.layers:
        kvc = layer.self_attn.kv_cluster
        kept.append(kvc.kept_token_indices[-1].tolist() if kvc.kept_token_indices else None)
    return {"ids": ids, "prompt_len": prompt_len, "kept_last": kept, "wall_s": round(wall, 1)}


def check_kept(rec, budget):
    """Sanity checks of the recorded indices (positions in the full sequence)."""
    n = len(rec["ids"])
    for kept in rec["kept_last"]:
        if kept is None:
            continue
        for h in kept:
            assert len(h) == budget, (len(h), budget)
            assert len(set(h)) == len(h), "duplicate positions"
            assert 0 <= min(h) and max(h) < n, (min(h), max(h), n)


# --------------------------------------------------------------------------
# metrics and figures
# --------------------------------------------------------------------------
def head_counts(kept_layer, n):
    c = [0] * n
    for h in kept_layer:
        for i in h:
            c[i] += 1
    return c


def spread_metrics(kept_layer, prompt_len, last_len, bins=16):
    """Union size, mean pairwise head Jaccard, share of kept positions in the
    last quarter of the compressed span, and normalized entropy of kept
    positions over `bins` equal bins of the output span."""
    sets = [set(h) for h in kept_layer]
    union = set().union(*sets)
    jac = []
    for a in range(len(sets)):
        for b in range(a + 1, len(sets)):
            jac.append(len(sets[a] & sets[b]) / len(sets[a] | sets[b]))
    out_pos = [i for h in kept_layer for i in h if i >= prompt_len]
    span = max(1, last_len - prompt_len)
    hist = [0] * bins
    for i in out_pos:
        hist[min(bins - 1, (i - prompt_len) * bins // span)] += 1
    tot = sum(hist) or 1
    ent = -sum((x / tot) * math.log(x / tot) for x in hist if x) / math.log(bins)
    last_q = sum(1 for i in out_pos if i - prompt_len >= 0.75 * span) / max(1, len(out_pos))
    return {"union_positions": len(union), "mean_pairwise_head_jaccard": round(sum(jac) / len(jac), 4),
            "share_in_last_quarter": round(last_q, 4), "position_entropy": round(ent, 4),
            "kept_in_prompt": sum(1 for i in union if i < prompt_len)}


def tok_strings(tok, ids):
    # decode one token at a time so the text lines up with positions
    return [tok.decode([t]) for t in ids]


COLORS = ["#FAD7B5", "#F5B183", "#F08C56", "#E8673A", "#D84315", "#C62828", "#A31515", "#7F0000"]


def write_html(path, title, tok, rec, layer, meta):
    kept = rec["kept_last"][layer]
    n = len(rec["ids"])
    counts = head_counts(kept, n)
    last_len = max(max(h) for h in kept) + 1
    pieces = []
    for i, s in enumerate(tok_strings(tok, rec["ids"])):
        s = html.escape(s)
        if i >= last_len:
            pieces.append(f'<span class="tail">{s}</span>')
        elif counts[i] == 0:
            pieces.append(f'<span class="off">{s}</span>')
        else:
            pieces.append(f'<span style="background:{COLORS[counts[i]-1]}" title="{counts[i]} heads">{s}</span>')
    legend = "".join(f'<span class="sw" style="background:{c}">{k+1}</span>' for k, c in enumerate(COLORS))
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;max-width:1100px;background:#fff;color:#111}}
pre{{white-space:pre-wrap;word-wrap:break-word;font:13px/1.5 ui-monospace,monospace}}
.off{{color:#b0b0b0}} .tail{{color:#555;text-decoration:underline dotted}}
.sw{{display:inline-block;padding:0 6px;margin-right:2px;font-size:12px}}</style></head><body>
<h3>{html.escape(title)}</h3><p>{html.escape(meta)}</p>
<p>Heads keeping the token (layer {layer}, last compression step): <span class="off">grey = 0</span> {legend}
&nbsp; <span class="tail">underlined = generated after the last compression (still in cache)</span></p>
<pre>{''.join(pieces)}</pre></body></html>"""
    with open(path, "w") as f:
        f.write(doc)


def plot_fig7(path, recs, layer, prompt_len_by, titles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(2, len(recs), figsize=(6.5 * len(recs), 4.6), squeeze=False,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for j, (rec, title) in enumerate(zip(recs, titles)):
        kept = rec["kept_last"][layer]
        n = len(rec["ids"])
        last_len = max(max(h) for h in kept) + 1
        grid = np.zeros((len(kept), last_len))
        for h, idx in enumerate(kept):
            grid[h, idx] = 1
        ax = axes[0][j]
        ax.imshow(grid, aspect="auto", interpolation="nearest", cmap="Reds", vmin=0, vmax=1.2)
        ax.axvline(prompt_len_by[j] - 0.5, color="#1f4e79", lw=1, ls="--")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(f"KV head (layer {layer})")
        ax.set_yticks(range(len(kept)))
        ax = axes[1][j]
        allk = np.zeros(last_len)
        for L in rec["kept_last"]:
            if L is None:
                continue
            for idx in L:
                allk[idx] += 1
        allk /= sum(1 for L in rec["kept_last"] if L is not None) * len(kept)
        wdw = max(1, last_len // 100)
        sm = np.convolve(allk, np.ones(wdw) / wdw, mode="same")
        ax.fill_between(np.arange(last_len), sm, color="#C62828", alpha=0.6, lw=0)
        ax.axvline(prompt_len_by[j] - 0.5, color="#1f4e79", lw=1, ls="--")
        ax.set_xlim(0, last_len)
        ax.set_ylim(0, 1)
        ax.set_xlabel("token position (prompt | output, dashed line = end of prompt)")
        ax.set_ylabel("share of heads\n(all layers)")
        axes[0][j].set_xlim(-0.5, last_len - 0.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def plot_fig5(path, raw, lambdas, layer, head, n_show=128):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    attn = np.array(raw["attn"])
    sim = np.array(raw["sim"])
    n = min(n_show, len(attn))
    fig, ax = plt.subplots(figsize=(8, 4))
    cmap = plt.get_cmap("viridis")
    for i, lam in enumerate(lambdas):
        sc = lam * attn[:n] - (1 - lam) * sim[:n]
        label = ("Redundancy-only" if lam == 0 else "Attention-only" if lam == 1 else "R-KV") + f" (λ={lam:g})"
        ax.plot(np.arange(n), sc, lw=1.2, color=cmap(i / max(1, len(lambdas) - 1)), label=label)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("Token index (cache position)")
    ax.set_ylabel("Selection score (symlog)")
    ax.set_title(f"Selection scores, layer {layer} head {head}, compression step {raw['event']+1} "
                 f"(cache {raw['cache_len']})", fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def summarize_stats(stats, lambdas):
    out = []
    for lam in lambdas:
        rows = [r for r in stats if r["lambda"] == lam]
        if not rows:
            continue
        def mean(key):
            v = [r[key] for r in rows if r[key] is not None]
            return round(sum(v) / len(v), 4) if v else None
        out.append({"lambda": lam, "n_layer_head_steps": len(rows),
                    "first4_all_kept_rate": round(sum(r["first4_kept"] == 4 for r in rows) / len(rows), 4),
                    "first4_mean_kept": mean("first4_kept"),
                    "jaccard_vs_attention_only": mean("jaccard_attention_only"),
                    "jaccard_vs_redundancy_only": mean("jaccard_redundancy_only")})
    return out


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math", "aime24"])
    ap.add_argument("--problem", type=int, default=1281, help="0-based line index in the data file")
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--seeds", default="0-15")
    ap.add_argument("--max_length", type=int, default=8192)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 15, 31], help="layers to render as HTML")
    ap.add_argument("--fig_layer", type=int, default=31, help="layer used in the Fig 7 PNG")
    ap.add_argument("--fig5_layer", type=int, default=31)
    ap.add_argument("--fig5_head", type=int, default=0)
    ap.add_argument("--events", type=int, default=4, help="compression steps measured for Fig 5 per seed")
    ap.add_argument("--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    import gc
    import torch
    seeds = parse_seeds(a.seeds)
    ex = load_example(a.dataset, a.problem)
    name = a.name or f"{a.dataset}{a.problem}_b{a.budget}"
    out_dir = os.path.join(common.RKV_ROOT, "viz", name)
    os.makedirs(out_dir, exist_ok=True)
    gen_path = os.path.join(out_dir, "generations.jsonl")
    done = {}
    if os.path.exists(gen_path):  # resume
        for line in open(gen_path):
            r = json.loads(line)
            done[(r["method"], r["seed"])] = r
    print(f"out {out_dir}; {len(done)} generations already saved", flush=True)

    hook_stats, hook_raw = [], []
    for method in ("snapkv", "rkv"):
        todo = [s for s in seeds if (method, s) not in done]
        if not todo:
            continue
        tok, model = load(method, a.budget, a.lam)
        hook = None
        if method == "rkv":
            hook = ScoreHook(model, a.lambdas, a.events, a.fig5_layer, a.fig5_head)
        q = ex[QUESTION_KEY[a.dataset]]
        prompt = common.PROMPT_TEMPLATE.format(question=q)
        prompt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True)
        for s in todo:
            if hook is not None:
                hook.count, hook.raw, hook.stats = {}, [], []
            rec = generate_one(tok, model, prompt, s, a.max_length)
            check_kept(rec, a.budget)
            text = tok.decode(rec["ids"][rec["prompt_len"]:], skip_special_tokens=True)
            pred, gt, ok = grade(a.dataset, ex, text)
            rec.update({"method": method, "seed": s, "budget": a.budget,
                        "lambda": a.lam if method == "rkv" else None, "pred": pred, "gt": gt,
                        "correct": ok, "output_tokens": len(rec["ids"]) - rec["prompt_len"]})
            if hook is not None:
                rec["fig5_raw"] = hook.raw
                rec["lambda_stats"] = hook.stats
            with open(gen_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            done[(method, s)] = rec
            print(f"{method} seed {s}: correct={ok} pred={pred} gt={gt} tokens={rec['output_tokens']} "
                  f"wall={rec['wall_s']}s", flush=True)
        del model, hook
        gc.collect()
        torch.cuda.empty_cache()

    # ---------------- analysis (CPU) ----------------
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.MODEL_PATH, use_fast=True)
    per_seed = []
    for s in seeds:
        r_s, r_r = done.get(("snapkv", s)), done.get(("rkv", s))
        if r_s and r_r:
            per_seed.append({"seed": s, "snapkv_correct": r_s["correct"], "rkv_correct": r_r["correct"],
                             "snapkv_tokens": r_s["output_tokens"], "rkv_tokens": r_r["output_tokens"]})
    summary = {"dataset": a.dataset, "problem": a.problem, "budget": a.budget, "lambda": a.lam,
               "seeds": len(per_seed),
               "snapkv_acc": round(sum(p["snapkv_correct"] for p in per_seed) / max(1, len(per_seed)), 4),
               "rkv_acc": round(sum(p["rkv_correct"] for p in per_seed) / max(1, len(per_seed)), 4),
               "snapkv_mean_tokens": round(sum(p["snapkv_tokens"] for p in per_seed) / max(1, len(per_seed)), 1),
               "rkv_mean_tokens": round(sum(p["rkv_tokens"] for p in per_seed) / max(1, len(per_seed)), 1),
               "per_seed": per_seed}

    # spread metrics for every generation and layer, averaged per method
    spread = {}
    for (m, s), r in done.items():
        if s not in seeds:
            continue
        for li, kept in enumerate(r["kept_last"]):
            if kept is None:
                continue
            last_len = max(max(h) for h in kept) + 1
            met = spread_metrics(kept, r["prompt_len"], last_len)
            for k, v in met.items():
                spread.setdefault(m, {}).setdefault(k, []).append(v)
    summary["spread_mean_over_seeds_and_layers"] = {
        m: {k: round(sum(v) / len(v), 4) for k, v in d.items()} for m, d in spread.items()}

    # Fig 7 case: first seed with R-KV right and SnapKV wrong
    case = next((p["seed"] for p in per_seed if p["rkv_correct"] and not p["snapkv_correct"]), None)
    summary["fig7_seed"] = case
    if case is None and per_seed:
        case = per_seed[0]["seed"]
        summary["fig7_note"] = "no seed with R-KV right and SnapKV wrong; showing the first seed"
    if case is not None:
        r_s, r_r = done[("snapkv", case)], done[("rkv", case)]
        summary["fig7_case_spread"] = {}
        for m, r in (("snapkv", r_s), ("rkv", r_r)):
            for li in sorted(set(a.layers + [a.fig_layer])):
                kept = r["kept_last"][li]
                last_len = max(max(h) for h in kept) + 1
                summary["fig7_case_spread"][f"{m}_layer{li}"] = spread_metrics(kept, r["prompt_len"], last_len)
                meta = (f"{a.dataset} #{a.problem}, budget {a.budget}, seed {case}: answer {r['pred']} "
                        f"(reference {r['gt']}, {'correct' if r['correct'] else 'wrong'}), "
                        f"{r['output_tokens']} output tokens")
                title = f"{'SnapKV' if m == 'snapkv' else 'R-KV'} kept tokens, layer {li}"
                write_html(os.path.join(out_dir, f"fig7_{m}_layer{li}.html"), title, tok, r, li, meta)
        titles = [f"SnapKV ({'correct' if r_s['correct'] else 'wrong'}, {r_s['output_tokens']} tokens)",
                  f"R-KV λ={a.lam:g} ({'correct' if r_r['correct'] else 'wrong'}, {r_r['output_tokens']} tokens)"]
        plot_fig7(os.path.join(out_dir, "fig7_kept_positions"), [r_s, r_r], a.fig_layer,
                  [r_s["prompt_len"], r_r["prompt_len"]], titles)

    # Fig 5: scores at the first compression step of the first R-KV seed; stats over all seeds
    all_stats = []
    first_raw = None
    for s in seeds:
        r = done.get(("rkv", s))
        if r is None:
            continue
        all_stats += r.get("lambda_stats", [])
        if first_raw is None and r.get("fig5_raw"):
            first_raw = r["fig5_raw"][0]
    if first_raw is not None:
        plot_fig5(os.path.join(out_dir, "fig5_scores"), first_raw, a.lambdas, a.fig5_layer, a.fig5_head)
    summary["lambda_selection_stats"] = summarize_stats(all_stats, a.lambdas)
    summary["lambda_selection_stats_top_layer"] = summarize_stats(
        [r for r in all_stats if r["layer"] == a.fig5_layer], a.lambdas)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_seed"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
