#!/usr/bin/env python
"""Write task queues (JSONL, priority order) for the worker.

  python rkv_exp/make_queue.py <plan> [--sim_chunk N]
Plans: smoke test, pilot, AIME24 runs. Add your own plan as another branch of plan().
Queues are written to rkv_exp/queues/.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def tasks_for(cfg, problems):
    return [{"config": cfg, "problem": p} for p in problems]


def plan(name, sim_chunk):
    aime = list(range(30))
    A = lambda m, b=None, **kw: dict(dataset="aime24", method=m, budget=b, num_samples=32,
                                     batch_size=32, sim_chunk=sim_chunk, **kw)
    M = lambda m, b=None, **kw: dict(dataset="math", method=m, budget=b, num_samples=4,
                                     batch_size=4, sim_chunk=sim_chunk, **kw)
    T = []
    if name == "smoke":
        T += tasks_for(dict(dataset="math", method="rkv", budget=128, num_samples=2, batch_size=2,
                            max_length=1024, extra_tag="smoke"), [0])
        T += tasks_for(dict(dataset="math", method="fullkv", num_samples=2, batch_size=2,
                            max_length=1024, extra_tag="smoke"), [0])
    elif name == "pilot_aime":
        # worst-case memory config for the Ada cards: R-KV@2048 x 32 samples
        T += tasks_for(dict(A("rkv", 2048), extra_tag="pilot"), [0, 1])
    elif name == "pilot_math":
        T += tasks_for(dict(M("fullkv"), extra_tag="pilot"), [0, 1, 2, 3, 4])
        T += tasks_for(dict(M("rkv", 512), extra_tag="pilot"), [0, 1, 2, 3, 4])
    elif name == "aime_main":
        for m, b in [("rkv", 1024), ("snapkv", 1024), ("rkv", 1536), ("snapkv", 1536),
                     ("rkv", 512), ("rkv", 2048)]:
            T += tasks_for(A(m, b), aime)
    elif name == "aime_fullkv":  # 1 H200
        T += tasks_for(dict(dataset="aime24", method="fullkv", num_samples=16, batch_size=16), aime)
    elif name == "aime_fullkv_scav":  # preemptible H200 workers: finish n16, then extend every problem to 32
        n16 = dict(dataset="aime24", method="fullkv", num_samples=16, batch_size=16)
        T += tasks_for(n16, aime)
        T += [{"config": dict(n16, num_samples=32), "problem": p, "init_from": n16} for p in aime]
    elif name == "aime_fullkv_ada":  # fallback without an H200: 8 samples, 3 per batch on 32 GB
        T += tasks_for(dict(dataset="aime24", method="fullkv", num_samples=8, batch_size=3), aime)
    elif name == "tier2_aime":
        for m, b in [("snapkv", 2048), ("snapkv", 512)]:
            T += tasks_for(A(m, b), aime)
    elif name == "aime_ext":
        # The rest of paper Table 2 for Llama-8B on AIME24: R-KV and SnapKV at budgets 768, 3072, 2560,
        # 256, 128 (same sampling settings as aime_main). 2560 and 3072 are too close to 32 GB with
        # 32 samples, so run those on a larger GPU.
        for b in [768, 3072, 2560, 256, 128]:
            T += tasks_for(A("rkv", b), aime) + tasks_for(A("snapkv", b), aime)
    else:
        sys.exit(f"unknown plan {name}")
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--sim_chunk", type=int, default=0,
                    help="batch chunk for the redundancy computation (0 = official, unchunked)")
    args = ap.parse_args()
    T = plan(args.plan, args.sim_chunk)
    os.makedirs(os.path.join(HERE, "queues"), exist_ok=True)
    out = os.path.join(HERE, "queues", f"{args.plan}.jsonl")
    with open(out, "w") as f:
        for t in T:
            f.write(json.dumps(t) + "\n")
    tags = []
    for t in T:
        tag = common.cfg_tag(t["config"])
        if tag not in tags:
            tags.append(tag)
    print(f"wrote {out}: {len(T)} tasks")
    for tag in tags:
        print("  ", tag, sum(common.cfg_tag(t["config"]) == tag for t in T))


if __name__ == "__main__":
    main()
