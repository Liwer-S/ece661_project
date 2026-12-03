#!/usr/bin/env python
"""Queue worker for the R-KV reproduction.

A queue is a JSONL file; each line is one task {"config": {...}, "problem": i}.
Tasks are listed in priority order. Each worker (one GPU) repeatedly claims the
first task that is neither complete nor locked, runs it, and saves the result:

  outputs/<dataset>/<config>/<problem>.json   (written after every batch, so
                                               an interrupted problem resumes)
  locks/<dataset>/<config>/<problem>.lock/     (atomic mkdir; heartbeat file)
  failed/<dataset>/<config>/<problem>.json     (tracebacks; skipped after 2)

Usage (on a GPU node):
  python rkv_exp/worker.py --queue rkv_exp/queues/aime_main.jsonl
Start as many workers as GPUs you want on the queue; add more at any time.
"""
import argparse
import gc
import json
import os
import shutil
import socket
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

STALE_SECONDS = 20 * 60
MAX_FAILURES = 2


def paths(cfg, problem):
    tag = common.cfg_tag(cfg)
    name = f"{problem:04d}"
    return (
        os.path.join(common.RKV_ROOT, "outputs", tag, name + ".json"),
        os.path.join(common.RKV_ROOT, "locks", tag, name + ".lock"),
        os.path.join(common.RKV_ROOT, "failed", tag, name + ".json"),
    )


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def is_complete(out_path):
    d = read_json(out_path)
    return bool(d and d.get("complete"))


def n_failures(fail_path):
    d = read_json(fail_path)
    return len(d["errors"]) if d else 0


def try_claim(lock_path, owner):
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    try:
        os.mkdir(lock_path)
    except FileExistsError:
        hb = os.path.join(lock_path, "heartbeat")
        try:
            age = time.time() - os.path.getmtime(hb)
        except FileNotFoundError:
            age = time.time() - os.path.getmtime(lock_path)
        if age < STALE_SECONDS:
            return False
        # steal a stale lock: atomic rename, only one worker wins
        try:
            os.rename(lock_path, f"{lock_path}.stale.{os.getpid()}.{int(time.time())}")
        except OSError:
            return False
        try:
            os.mkdir(lock_path)
        except FileExistsError:
            return False
    with open(os.path.join(lock_path, "owner.json"), "w") as f:
        json.dump(owner, f)
    open(os.path.join(lock_path, "heartbeat"), "w").close()
    return True


def release(lock_path):
    shutil.rmtree(lock_path, ignore_errors=True)


class Heartbeat:
    def __init__(self, lock_path):
        self.path = os.path.join(lock_path, "heartbeat")
        self.stop = threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while not self.stop.wait(60):
            try:
                os.utime(self.path, None)
            except OSError:
                pass

    def close(self):
        self.stop.set()


def run_task(task, tokenizer, model, probe, out_path, args):
    import torch

    cfg = common.full_cfg(task["config"])
    pidx = task["problem"]
    ds = cfg["dataset"]
    example = common.load_problems(ds)[pidx]
    prompt = common.build_prompt(tokenizer, ds, example, cfg["chat_template"])
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=not cfg["chat_template"]).to("cuda")
    prompt_len = inputs.input_ids.shape[1]
    eos_id = tokenizer.eos_token_id

    rec = read_json(out_path) or {}
    if not rec and task.get("init_from"):
        # Extend a finished smaller run (e.g. FullKV n16 -> n32): copy its samples, then generate
        # only the rest. Seeds depend on the first sample index, so the result is the same as
        # running n32 from scratch with batch_size equal to the source's.
        src_cfg = common.full_cfg(task["init_from"])
        diff = {k for k in set(src_cfg) | set(cfg) if src_cfg.get(k) != cfg.get(k)}
        assert diff <= {"num_samples", "batch_size", "extra_tag", "sim_chunk"}, diff
        src = read_json(paths(task["init_from"], pidx)[0])
        assert src and src.get("complete") and len(src["samples"]) <= cfg["num_samples"]
        rec = {k: src[k] for k in ("samples", "batches", "oom_events")}
        rec["init_from"] = common.cfg_tag(src_cfg)
    if rec.get("config") not in (None, cfg):
        raise RuntimeError(f"config mismatch in existing {out_path}")
    rec.update({
        "config": cfg, "tag": common.cfg_tag(cfg), "problem": pidx,
        "answer": example.get("answer"), "unique_id": example.get("unique_id", example.get("id")),
        "prompt_tokens": prompt_len, "complete": False,
    })
    rec.setdefault("samples", [])
    rec.setdefault("batches", [])
    rec.setdefault("oom_events", [])

    bs = min(cfg.get("batch_size") or cfg["num_samples"], cfg["num_samples"])
    if rec["oom_events"]:
        bs = min(bs, rec["oom_events"][-1]["new_batch_size"])

    while len(rec["samples"]) < cfg["num_samples"]:
        start = len(rec["samples"])
        cur = min(bs, cfg["num_samples"] - start)
        seed = common.sample_seed(ds, pidx, start, cfg["seed_base"])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        common.reset_compression_state(model)
        probe.reset()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_length=cfg["max_length"], do_sample=True,
                    temperature=cfg["temperature"], top_p=cfg["top_p"], num_beams=1,
                    num_return_sequences=cur, pad_token_id=tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
        except torch.OutOfMemoryError:
            out = None
            gc.collect()
            torch.cuda.empty_cache()
            if cur <= 1:
                raise
            bs = max(1, cur // 2)
            rec["oom_events"].append({"at_sample": start, "batch_size": cur, "new_batch_size": bs,
                                      "time": time.time()})
            print(f"[OOM] problem {pidx}: batch {cur} -> {bs}", flush=True)
            write_json_atomic(out_path, rec)
            continue
        wall = time.time() - t0
        gen = out[:, prompt_len:].cpu()
        steps = gen.shape[1]
        bidx = len(rec["batches"])
        for j in range(gen.shape[0]):
            ids = gen[j]
            hit = (ids == eos_id).nonzero()
            n = int(hit[0]) if len(hit) else steps
            rec["samples"].append({
                "sample_id": start + j, "batch": bidx, "seed": seed,
                "output_tokens": n, "finished": bool(len(hit)),
                "text": tokenizer.decode(ids[:n], skip_special_tokens=True),
            })
        rec["batches"].append({
            "batch": bidx, "batch_size": cur, "seed": seed, "wall_s": round(wall, 2),
            "gen_steps": steps, "ms_per_step": round(1000 * wall / max(steps, 1), 2),
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "compress_events_layer0": probe.events if probe.active else None,
            "max_kv_len_layer0": probe.max_len if probe.active else None,
            "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"),
        })
        del out, gen
        print(f"  problem {pidx}: batch {bidx} ({cur} samples) {wall/60:.1f} min, "
              f"{steps} steps, peak {rec['batches'][-1]['peak_alloc_gb']} GB", flush=True)
        write_json_atomic(out_path, rec)

    rec["complete"] = True
    write_json_atomic(out_path, rec)


_EST_CACHE = {}


def est_minutes(cfg):
    """Typical minutes per task for this config on this kind of GPU, from finished tasks.
    Used to avoid starting a task that cannot finish before the job ends (its batch would be lost)."""
    tag = common.cfg_tag(cfg)
    gpu = "h200" if "h200" in socket.gethostname() else "other"
    now = time.time()
    hit = _EST_CACHE.get(tag)
    if hit and now - hit[0] < 1800:
        return hit[1]
    out_dir = os.path.dirname(paths(cfg, 0)[0])
    mins = []
    try:
        names = sorted(os.listdir(out_dir))[:60]
    except FileNotFoundError:
        names = []
    for n in names:
        d = read_json(os.path.join(out_dir, n)) if n.endswith(".json") else None
        if d and d.get("complete") and d.get("batches"):
            hosts = {b.get("host", "") for b in d["batches"]}
            if all(("h200" in h) == (gpu == "h200") for h in hosts):
                mins.append(sum(b["wall_s"] for b in d["batches"]) / 60)
    aime = cfg.get("dataset") == "aime24"
    if len(mins) >= 10:
        mins.sort()
        est = max(mins[int(0.9 * (len(mins) - 1))], 20.0 if aime else 5.0)  # 90th percentile, floored
    else:  # not enough data yet: conservative defaults
        est = 75.0 if aime else 20.0
    _EST_CACHE[tag] = (now, est)
    return est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--max_tasks", type=int, default=0, help="stop after this many tasks (0 = no limit)")
    ap.add_argument("--max_hours", type=float, default=0, help="do not start a new task after this many hours")
    args = ap.parse_args()

    with open(args.queue) as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    owner = {"host": socket.gethostname(), "pid": os.getpid(),
             "job": os.environ.get("SLURM_JOB_ID"), "array": os.environ.get("SLURM_ARRAY_TASK_ID")}
    print(f"worker {owner} queue {args.queue}: {len(tasks)} tasks", flush=True)
    import torch
    if not torch.cuda.is_available():  # e.g. a node whose GPU is not visible
        sys.exit(f"no CUDA device visible on {owner['host']}; exiting without claiming tasks")
    consecutive_errors = 0

    loaded_key, tokenizer, model, probe = None, None, None, None
    done = 0
    t_start = time.time()
    while True:
        if args.max_tasks and done >= args.max_tasks:
            break
        if args.max_hours and time.time() - t_start > args.max_hours * 3600:
            break
        claimed = None
        waiting = 0
        too_long = 0
        left_min = (t_start + args.max_hours * 3600 - time.time()) / 60 if args.max_hours else None
        for task in tasks:
            out_path, lock_path, fail_path = paths(task["config"], task["problem"])
            if is_complete(out_path) or n_failures(fail_path) >= MAX_FAILURES:
                continue
            if left_min is not None and est_minutes(task["config"]) > left_min:
                too_long += 1  # would likely be cut off by the end of this job; leave it to another worker
                continue
            if task.get("init_from") and not os.path.exists(out_path) \
                    and not is_complete(paths(task["init_from"], task["problem"])[0]):
                waiting += 1  # source run not finished yet
                continue
            if try_claim(lock_path, owner):
                if is_complete(out_path):  # finished by someone else meanwhile
                    release(lock_path)
                    continue
                claimed = (task, out_path, lock_path, fail_path)
                break
        if claimed is None:
            if waiting:
                print(f"[{time.strftime('%m-%d %H:%M:%S')}] {waiting} tasks wait for their source run; "
                      "sleeping 5 min", flush=True)
                time.sleep(300)
                continue
            if too_long:
                print(f"{too_long} tasks need more time than this job has left; exiting", flush=True)
                break
            print("no claimable tasks left; exiting", flush=True)
            break
        task, out_path, lock_path, fail_path = claimed
        hb = Heartbeat(lock_path)
        try:
            key = common.model_key(task["config"])
            if key != loaded_key:
                import torch
                model = tokenizer = probe = None
                gc.collect()
                torch.cuda.empty_cache()
                t0 = time.time()
                tokenizer, model = common.load_model(task["config"])
                probe = common.CompressionProbe(model)
                loaded_key = key
                print(f"loaded model for {key} in {time.time()-t0:.0f}s", flush=True)
            print(f"[{time.strftime('%m-%d %H:%M:%S')}] start {common.cfg_tag(task['config'])} problem {task['problem']}", flush=True)
            run_task(task, tokenizer, model, probe, out_path, args)
            done += 1
            consecutive_errors = 0
        except Exception:
            tb = traceback.format_exc()
            print(tb, flush=True)
            d = read_json(fail_path) or {"errors": []}
            d["errors"].append({"time": time.time(), "owner": owner, "traceback": tb})
            write_json_atomic(fail_path, d)
            consecutive_errors += 1
            if consecutive_errors >= 3:  # something is wrong with this worker, not with the tasks
                print("3 tasks failed in a row; exiting so this worker stops marking tasks as failed", flush=True)
                sys.exit(1)  # the finally block below still closes the heartbeat and releases the lock
        finally:
            hb.close()
            release(lock_path)


if __name__ == "__main__":
    main()
