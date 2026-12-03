#!/usr/bin/env python
"""Progress of one or more queues: complete / running / failed / todo per config,
plus measured minutes per problem and a rough GPU-hour estimate for what is left.

  python rkv_exp/status.py rkv_exp/queues/aime_main.jsonl [more queues]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from worker import paths, read_json, n_failures, MAX_FAILURES  # noqa: E402


def main():
    for q in sys.argv[1:]:
        tasks = [json.loads(line) for line in open(q) if line.strip()]
        rows = {}
        for t in tasks:
            tag = common.cfg_tag(t["config"])
            r = rows.setdefault(tag, {"n": 0, "done": 0, "running": 0, "failed": 0, "minutes": []})
            out, lock, fail = paths(t["config"], t["problem"])
            r["n"] += 1
            d = read_json(out)
            if d and d.get("complete"):
                r["done"] += 1
                r["minutes"].append(sum(b["wall_s"] for b in d["batches"]) / 60)
            elif os.path.isdir(lock):
                r["running"] += 1
            elif n_failures(fail) >= MAX_FAILURES:
                r["failed"] += 1
        print(f"== {q}  ({time.strftime('%m-%d %H:%M')})")
        left_h = 0.0
        for tag, r in rows.items():
            m = sum(r["minutes"]) / len(r["minutes"]) if r["minutes"] else None
            todo = r["n"] - r["done"] - r["failed"]
            if m:
                left_h += todo * m / 60
            print(f"  {tag:42s} {r['done']:4d}/{r['n']:<4d} running {r['running']:2d} failed {r['failed']:2d}"
                  f"  min/problem {m:.1f}" if m else
                  f"  {tag:42s} {r['done']:4d}/{r['n']:<4d} running {r['running']:2d} failed {r['failed']:2d}")
        print(f"  remaining (configs with timing so far): ~{left_h:.1f} GPU-hours")


if __name__ == "__main__":
    main()
