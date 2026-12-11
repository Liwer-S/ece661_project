#!/usr/bin/env python
"""Which reasoning steps does R-KV evict when it gets a question wrong?

Generation part (GPU). For each (problem, seed) we generate one R-KV answer at
batch size 1 with the official `record_kept_token_indices=True` bookkeeping and
record, for every layer, KV head and token position, the compression event at
which that token left the cache (-1 = still in the cache at the end). We also
save the sequence length at every event, so the eviction history can be replayed:
token i is in the cache of (layer, head) after event e  <=>  i < len[e] and
(evict[i] == -1 or evict[i] > e).

Problems are chosen where FullKV is reliable (>= 7/8 correct in our MATH-500
run) but R-KV at this budget is mixed (2-6 / 8), so wrong answers can be blamed
on compression and compared with correct answers to the same problem.

Output: $RKV_ROOT/eviction/<name>/
  gens.jsonl                one line per generation (text, ids, grade, events)
  evict/p<problem>_s<seed>.npz   evict (layers, heads, n) int16, event_len (E,)

The step-level analysis is in rkv_exp/analysis/eviction_analysis.py (CPU).

Example
  python rkv_exp/eviction_steps.py --budget 256 --problems 385,216 --seeds 0-7
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import viz_kept_tokens as vk  # noqa: E402  (load(), grade(), parse_seeds())


def select_problems(budget, lam, n_max, max_mean_tokens):
    """Problems where FullKV is >= 7/8 correct and R-KV(budget) is 2..6/8 correct."""
    import collections
    sd = os.path.join(common.RKV_ROOT, "scores", "math")

    def load(f):
        d = collections.defaultdict(list)
        for line in open(os.path.join(sd, f)):
            r = json.loads(line)
            d[r["problem"]].append(r)
        return d
    full = load("fullkv_n8.jsonl")
    rkv = load(f"rkv_b{budget}_lam{lam:g}_n8.jsonl")
    out = []
    for p, rs in rkv.items():
        fc = sum(x["correct"] for x in full[p])
        rc = sum(x["correct"] for x in rs)
        mt = sum(x["output_tokens"] for x in rs) / len(rs)
        if fc >= 7 and 2 <= rc <= 6 and mt <= max_mean_tokens:
            out.append((mt, p))
    return [p for _, p in sorted(out)][:n_max]


class EvictionRecorder:
    """Wraps update_kv of every layer (on top of vk.load's wrapper) and turns the
    official kept-index list into per-token eviction events."""

    def __init__(self, model, max_len):
        import numpy as np
        self.np = np
        self.model = model
        self.max_len = max_len
        self.n_layers = len(model.model.layers)
        self.n_heads = model.config.num_key_value_heads
        for li, layer in enumerate(model.model.layers):
            kvc = layer.self_attn.kv_cluster
            orig = kvc.update_kv

            def wrapped(k, q, v, _li=li, _kvc=kvc, _orig=orig):
                before = len(_kvc.kept_token_indices) and id(_kvc.kept_token_indices[-1])
                seen = _kvc.evicted_token_num + k.shape[-2]  # tokens in the full sequence so far
                out = _orig(k, q, v)
                if _kvc.kept_token_indices and id(_kvc.kept_token_indices[-1]) != before:
                    self._event(_li, _kvc.kept_token_indices[-1], seen)
                return out

            kvc.update_kv = wrapped
        self.reset()

    def reset(self):
        np = self.np
        self.evict = np.full((self.n_layers, self.n_heads, self.max_len), -1, dtype=np.int16)
        self.n_events = [0] * self.n_layers
        self.event_len = [[] for _ in range(self.n_layers)]

    def _event(self, li, kept, seen):
        np = self.np
        e = self.n_events[li]
        kept = kept.numpy() if hasattr(kept, "numpy") else np.asarray(kept)
        assert kept.max() < seen, (kept.max(), seen)
        mask = np.zeros((self.n_heads, seen), dtype=bool)
        mask[np.arange(self.n_heads)[:, None], kept] = True
        ev = self.evict[li, :, :seen]
        newly = (~mask) & (ev == -1)
        ev[newly] = e
        # a token that was evicted must not come back
        back = mask & (ev != -1) & (ev < e)
        assert not back.any(), f"layer {li}: {int(back.sum())} evicted tokens reappeared"
        self.n_events[li] = e + 1
        self.event_len[li].append(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--problems", default="auto", help="comma list, or 'auto' (see select_problems)")
    ap.add_argument("--n_problems", type=int, default=40)
    ap.add_argument("--max_mean_tokens", type=float, default=6000)
    ap.add_argument("--shard", default="0/1", help="i/n: this job takes every n-th problem from i")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--max_length", type=int, default=common.DEFAULT_MAX_LENGTH["math"])
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    import numpy as np
    import torch

    if a.problems == "auto":
        probs = select_problems(a.budget, a.lam, a.n_problems, a.max_mean_tokens)
    else:
        probs = [int(x) for x in a.problems.split(",")]
    si, sn = (int(x) for x in a.shard.split("/"))
    probs = probs[si::sn]
    seeds = vk.parse_seeds(a.seeds)
    name = a.name or f"math_b{a.budget}_lam{a.lam:g}"
    out_dir = os.path.join(common.RKV_ROOT, "eviction", name)
    os.makedirs(os.path.join(out_dir, "evict"), exist_ok=True)
    gen_path = os.path.join(out_dir, f"gens.shard{si}of{sn}.jsonl")
    done = set()
    if os.path.exists(gen_path):
        for line in open(gen_path):
            r = json.loads(line)
            done.add((r["problem"], r["seed"]))
    todo = [(p, s) for p in probs for s in seeds if (p, s) not in done]
    print(f"problems {probs}; {len(done)} done, {len(todo)} to do -> {out_dir}", flush=True)
    if not todo:
        return

    tok, model = vk.load("rkv", a.budget, a.lam)
    rec = EvictionRecorder(model, a.max_length)
    data = common.load_problems("math")
    for p, s in todo:
        ex = data[p]
        prompt = common.build_prompt(tok, "math", ex)
        rec.reset()
        g = vk.generate_one(tok, model, prompt, s, a.max_length)
        n = len(g["ids"])
        E = rec.n_events[0]
        assert all(x == E for x in rec.n_events), rec.n_events
        assert all(x == rec.event_len[0] for x in rec.event_len)
        # cross-check with the official final kept set: still-cached tokens = kept_last (+ tokens after it)
        for li in (0, len(model.model.layers) - 1):
            kl = g["kept_last"][li]
            if kl is None:
                continue
            last = rec.event_len[li][-1]
            for h in range(rec.n_heads):
                alive = set(np.nonzero(rec.evict[li, h, :last] == -1)[0].tolist())
                assert alive == set(kl[h]), f"layer {li} head {h}: recorder disagrees with official"
        text = tok.decode(g["ids"][g["prompt_len"]:], skip_special_tokens=True)
        pred, gt, ok = vk.grade("math", ex, text)
        finished = g["ids"][-1] == tok.eos_token_id or n < a.max_length
        np.savez_compressed(os.path.join(out_dir, "evict", f"p{p}_s{s}.npz"),
                            evict=rec.evict[:, :, :n].copy(), event_len=np.array(rec.event_len[0], np.int32))
        row = {"problem": p, "seed": s, "budget": a.budget, "lambda": a.lam, "prompt_len": g["prompt_len"],
               "ids": g["ids"], "text": text, "pred": pred, "gt": gt, "correct": ok, "finished": bool(finished),
               "output_tokens": n - g["prompt_len"], "n_events": E, "wall_s": g["wall_s"]}
        with open(gen_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"p{p} s{s}: correct={ok} finished={finished} pred={pred} gt={gt} tokens={row['output_tokens']} "
              f"events={E} wall={g['wall_s']}s  {time.strftime('%H:%M:%S')}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
