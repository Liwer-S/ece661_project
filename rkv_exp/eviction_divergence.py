#!/usr/bin/env python
"""Where did compression change the reasoning, and what had been evicted there?

For every R-KV generation recorded by eviction_steps.py we replay the generated
text through the uncompressed model (FullKV, teacher forcing) and find
"divergence tokens": tokens that FullKV could not have sampled under the same
decoding rule (outside its temperature-0.6, top-p-0.95 nucleus). At those tokens
(and at random control tokens) we take FullKV's attention row (all layers and
query heads) and measure how much of it falls on tokens that R-KV had already
evicted from the matching (layer, KV head) cache at that moment.

Output: $RKV_ROOT/eviction/<name>/divergence.shard<i>of<n>.jsonl
  per generation: nucleus flags summary, divergence positions, and per probed
  position the evicted attention mass plus the attention mass per output step
  that R-KV had evicted (top steps).
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

TEMP, TOP_P = 0.6, 0.95


def nucleus_flags(logits, targets):
    """True where target is outside the temperature/top-p nucleus (HF TopPLogitsWarper rule)."""
    import torch
    lp = torch.log_softmax(logits.float() / TEMP, dim=-1)
    p = lp.exp()
    sp, si = p.sort(dim=-1, descending=True)
    cum = sp.cumsum(-1)
    # HF keeps tokens whose cumulative prob (ascending order) > 1 - top_p; equivalently in descending
    # order keep the smallest prefix whose mass reaches top_p (always at least one token)
    keep_sorted = (cum - sp) < TOP_P
    rank = (si == targets[:, None]).float().argmax(-1)
    inside = keep_sorted.gather(1, rank[:, None]).squeeze(1)
    tp = p.gather(1, targets[:, None]).squeeze(1)
    return ~inside, tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="math_b256_lam0.1")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max_probe", type=int, default=24, help="divergence tokens probed per generation")
    ap.add_argument("--n_control", type=int, default=12, help="random control tokens per generation")
    a = ap.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = os.path.join(common.RKV_ROOT, "eviction", a.name)
    rows = []
    for f in sorted(glob.glob(os.path.join(src, "gens.shard*.jsonl"))):
        for line in open(f):
            rows.append(json.loads(line))
    rows.sort(key=lambda r: (r["problem"], r["seed"]))
    si, sn = (int(x) for x in a.shard.split("/"))
    rows = rows[si::sn]
    out_path = os.path.join(src, f"divergence.shard{si}of{sn}.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["problem"], r["seed"]))
    rows = [r for r in rows if (r["problem"], r["seed"]) not in done]
    print(f"{len(rows)} generations to do -> {out_path}", flush=True)
    if not rows:
        return

    tok = AutoTokenizer.from_pretrained(common.MODEL_PATH, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(common.MODEL_PATH, torch_dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="eager")
    model.eval()
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    grp = n_q // n_kv
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
    import eviction_analysis as ea  # segmentation helpers (CPU)

    rng = np.random.default_rng(0)
    for r in rows:
        ids = torch.tensor(r["ids"], device="cuda")[None]
        P, n = r["prompt_len"], len(r["ids"])
        z = np.load(os.path.join(src, "evict", f"p{r['problem']}_s{r['seed']}.npz"))
        ev, elen = z["evict"], z["event_len"]
        strs = [tok.decode([t]) for t in r["ids"]]
        steps = ea.segment(strs, P)
        step_of = np.full(n, -1, np.int32)  # -1 = prompt
        for k, (s0, s1) in enumerate(steps):
            step_of[s0:s1] = k

        # 1) FullKV prefill in chunks (eager attention would need n^2 memory at once)
        from transformers import DynamicCache
        cache = DynamicCache()
        flags = torch.zeros(n, dtype=torch.bool)
        tprob = torch.ones(n)
        CH = 1024
        with torch.no_grad():
            for c0 in range(0, n, CH):
                c1 = min(n, c0 + CH)
                o = model.model(input_ids=ids[:, c0:c1], past_key_values=cache, use_cache=True)
                h = o.last_hidden_state[0]
                cache = o.past_key_values
                # logits for predicting tokens c0+1 .. c1 (only output positions matter)
                lo = max(c0, P - 1)
                if lo < c1 and lo + 1 < n:
                    hi = min(c1, n - 1)
                    logits = model.lm_head(h[lo - c0:hi - c0])
                    f, tp = nucleus_flags(logits, ids[0, lo + 1:hi + 1])
                    flags[lo + 1:hi + 1] = f.cpu()
                    tprob[lo + 1:hi + 1] = tp.cpu()
                    del logits
        out_flags = flags[P:].numpy()
        div = np.nonzero(flags.numpy())[0]
        div = div[div >= P]
        # think end
        think = next((i for i in range(P, n) if "</think>" in strs[i]), n - 1)

        def event_before(pos):
            return int(np.searchsorted(elen, pos, side="right")) - 1

        def evicted_mask(e, t):
            """(L, n_kv, t) bool: token evicted from that layer/head cache after event e."""
            if e < 0:
                return np.zeros((ev.shape[0], ev.shape[1], t), bool)
            x = ev[:, :, :t]
            return (x != -1) & (x <= e)

        # choose probe positions: divergence tokens after the first event (else nothing evicted), and controls
        first_ev = int(elen[0]) if len(elen) else n
        cand = [int(t) for t in div if t > first_ev]
        probe = cand[:a.max_probe]
        ctrl_pool = np.arange(first_ev + 1, n)
        ctrl_pool = ctrl_pool[~flags.numpy()[ctrl_pool]] if len(ctrl_pool) else ctrl_pool
        ctrl = sorted(rng.choice(ctrl_pool, size=min(a.n_control, len(ctrl_pool)), replace=False).tolist()) \
            if len(ctrl_pool) else []
        probes = [(t, "divergence") for t in probe] + [(t, "control") for t in ctrl]
        res = []
        # 2) attention rows: crop the cache to t and re-run token t (descending order)
        with torch.no_grad():
            for t, kind in sorted(probes, key=lambda x: -x[0]):
                cache.crop(t)
                o = model.model(input_ids=ids[:, t:t + 1], past_key_values=cache, use_cache=True,
                                output_attentions=True)
                cache = o.past_key_values
                # attn per layer: (1, n_q, 1, t+1) -> (L, n_q, t) over previous tokens
                A = torch.stack([x[0, :, 0, :t].float() for x in o.attentions]).cpu().numpy()
                e = event_before(t)
                em = evicted_mask(e, t)                     # (L, n_kv, t)
                emq = np.repeat(em, grp, axis=1)             # (L, n_q, t)
                mass_ev = float((A * emq).sum(-1).mean())   # mean over layers, heads
                # evicted attention mass by source: prompt vs each output step
                per_pos = (A * emq).mean(axis=(0, 1))        # (t,)
                src_step = step_of[:t]
                by = {}
                pm = float(per_pos[:P].sum())
                by["prompt"] = pm
                for k in np.unique(src_step[src_step >= 0]):
                    v = float(per_pos[src_step == k].sum())
                    if v > 0.005:
                        by[int(k)] = v
                top = sorted(by.items(), key=lambda kv: -kv[1])[:5]
                # what share of the whole attention row goes to the prompt / to each step (any eviction)
                res.append({"t": t, "rel": t - P, "kind": kind, "event": e, "step": int(step_of[t]),
                            "token": strs[t], "p_full": float(tprob[t]), "evicted_mass": round(mass_ev, 4),
                            "evicted_prompt_mass": round(pm, 4), "top_evicted_sources": top,
                            "in_thinking": bool(t <= think)})
        row = {"problem": r["problem"], "seed": r["seed"], "correct": r["correct"], "finished": r["finished"],
               "output_tokens": r["output_tokens"], "think_end": think - P,
               "n_div": int(len(div)), "n_div_after_first_event": len(cand),
               "div_rate": float(out_flags[1:].mean()) if len(out_flags) > 1 else 0.0,
               "first_event_rel": first_ev - P, "div_positions_rel": [int(t - P) for t in div][:400],
               "probes": sorted(res, key=lambda x: x["t"])}
        with open(out_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"p{r['problem']} s{r['seed']} correct={r['correct']} n={n - P} div={len(div)} "
              f"probed={len(probe)}", flush=True)
        del cache
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
