#!/usr/bin/env python
"""Pilot checks that must pass before the formal runs.

  equiv   : batch-chunked redundancy (sim_chunk) gives token-identical output
            to the official cal_similarity.
  fresh   : generate problem B as the first call in a fresh process.
  reset   : generate A then B in one process, with and without the state reset
            (issue #67). With reset, B must equal `fresh`.
  memory  : peak GPU memory for R-KV with 32 samples at budgets 1536/2048,
            official vs chunked redundancy, on an AIME prompt.
Results are appended to $RKV_ROOT/pilot/checks.jsonl.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import torch  # noqa: E402

OUT = os.path.join(common.RKV_ROOT, "pilot")


def gen(tok, model, ds, pidx, n, max_new, seed, reset=True):
    ex = common.load_problems(ds)[pidx]
    prompt = common.build_prompt(tok, ds, ex, True)
    inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    if reset:
        common.reset_compression_state(model)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new, min_new_tokens=max_new, do_sample=True,
                             temperature=0.6, top_p=0.95, num_return_sequences=n,
                             pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    wall = time.time() - t0
    ids = out[:, inp.input_ids.shape[1]:].cpu()
    return ids, {"wall_s": round(wall, 2), "ms_per_step": round(1000 * wall / ids.shape[1], 2),
                 "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                 "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3)}


def log(rec):
    os.makedirs(OUT, exist_ok=True)
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec["job"] = os.environ.get("SLURM_JOB_ID")
    rec["gpu"] = torch.cuda.get_device_name()
    with open(os.path.join(OUT, "checks.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["equiv", "fresh", "reset", "memory"])
    ap.add_argument("--budgets", type=int, nargs="+", default=[1536, 2048])
    ap.add_argument("--chunks", type=int, nargs="+", default=[0, 8])
    args = ap.parse_args()
    small = dict(dataset="math", method="rkv", budget=128, num_samples=2)

    if args.check == "equiv":
        tok, model = common.load_model(small)
        common.apply_sim_chunk(0)
        a, sa = gen(tok, model, "math", 1, 8, 700, 123)
        common.apply_sim_chunk(2)
        b, sb = gen(tok, model, "math", 1, 8, 700, 123)
        log({"check": "equiv", "identical": bool(torch.equal(a, b)),
             "n_diff_tokens": int((a != b).sum()), "official": sa, "chunk2": sb})

    elif args.check == "fresh":
        tok, model = common.load_model(small)
        b, s = gen(tok, model, "math", 3, 2, 700, 7)
        torch.save(b, os.path.join(OUT, "fresh_B.pt"))
        log({"check": "fresh", **s})

    elif args.check == "reset":
        tok, model = common.load_model(small)
        fresh = torch.load(os.path.join(OUT, "fresh_B.pt"))
        gen(tok, model, "math", 2, 2, 501, 5, reset=True)          # problem A (odd length)
        b_reset, _ = gen(tok, model, "math", 3, 2, 700, 7, reset=True)
        gen(tok, model, "math", 2, 2, 501, 5, reset=True)
        b_noreset, _ = gen(tok, model, "math", 3, 2, 700, 7, reset=False)  # official behaviour
        log({"check": "reset",
             "with_reset_equals_fresh": bool(torch.equal(b_reset, fresh)),
             "without_reset_equals_fresh": bool(torch.equal(b_noreset, fresh)),
             "without_reset_n_diff_tokens": int((b_noreset != fresh).sum())})

    elif args.check == "memory":
        for budget in args.budgets:
            steps = budget + 650  # several compressions after the cache first reaches the budget
            cfg = dict(dataset="aime24", method="rkv", budget=budget, num_samples=32)
            tok, model = common.load_model(cfg)
            for chunk in args.chunks:
                common.apply_sim_chunk(chunk)
                try:
                    _, s = gen(tok, model, "aime24", 0, 32, steps, 11)
                    log({"check": "memory", "budget": budget, "batch": 32, "steps": steps,
                         "sim_chunk": chunk, "oom": False,
                         "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), **s})
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    log({"check": "memory", "budget": budget, "batch": 32, "steps": steps,
                         "sim_chunk": chunk, "oom": True,
                         "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)})
                torch.cuda.empty_cache()
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
