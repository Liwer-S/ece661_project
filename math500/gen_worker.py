"""Resumable, multi-worker generation for the R-KV MATH-500 reproduction.

Wraps the official R-KV HuggingFace implementation (pinned commit, see README)
without changing the compression rule. Differences from the official
run_math.py are only about job control:

  * One output file per (config, problem), written atomically, so a preempted
    job loses at most the problem in flight and a restart skips finished work.
  * Workers claim (config, problem) items from a shared pool through lock files
    on the shared filesystem, so any number of GPUs/processes can join or leave.
  * One process serves every compressed config: the per-layer kv_cluster object
    is swapped before each item instead of reloading the model.
  * Seed is set per problem (base_seed + problem index), so results do not depend
    on which worker ran a problem, and SnapKV/R-KV runs at the same budget share
    their random stream (identical tokens until the first compression).
  * model.length (the step counter that schedules compression every
    divide_length tokens) is reset per problem instead of accumulating across
    problems; compression still fires every 128 generated tokens.

Prompt, chat template, sampling (T=0.6, top-p=0.95), max_length (prompt +
generation = 16384 for MATH), num_return_sequences per call, and all R-KV /
SnapKV hyperparameters are the official defaults.
"""

import argparse
import json
import os
import random
import signal
import socket
import sys
import threading
import time

import numpy as np

# Less fragmentation when several workers share one GPU (must precede CUDA init).
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import torch

PROMPT_TEMPLATE = (
    "You are given a math problem.\n\nProblem: {question}\n\n You need to solve the "
    "problem step by step. First, you need to provide the chain-of-thought, then "
    "provide the final answer.\n\n Provide the final answer in the format: "
    "Final answer:  \\boxed{{}}"
)

# Official run_math.py defaults.
METHOD_DEFAULTS = dict(
    window_size=8,
    mix_lambda=0.1,
    retain_ratio=0.2,
    retain_direction="last",
    first_tokens=4,
)
MODEL_DEFAULTS = dict(divide_method="step_length", divide_length=128, compression_content="all")

HEARTBEAT_S = 60
STALE_S = 600

_current_claim = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_config(name):
    """'rkv_1024' -> ('rkv', 1024, mix_lambda); 'rkv_1024_l0.01' -> lambda override."""
    parts = name.split("_")
    method, budget = parts[0], int(parts[1])
    lam = METHOD_DEFAULTS["mix_lambda"]
    for p in parts[2:]:
        if p.startswith("l"):
            lam = float(p[1:])
    return method, budget, lam


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def try_claim(lock_path, owner):
    """Atomically claim an item. Steal claims whose heartbeat is older than STALE_S."""
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.write(fd, owner.encode())
        os.close(fd)
        return True
    except FileExistsError:
        pass
    try:
        if time.time() - os.path.getmtime(lock_path) < STALE_S:
            return False
    except FileNotFoundError:
        return False
    tmp = f"{lock_path}.{owner.replace('/', '_')}.tmp"
    with open(tmp, "w") as f:
        f.write(owner)
    os.replace(tmp, lock_path)
    time.sleep(2)
    try:
        with open(lock_path) as f:
            return f.read() == owner
    except FileNotFoundError:
        return False


def release(lock_path):
    try:
        os.unlink(lock_path)
    except FileNotFoundError:
        pass


def heartbeat():
    while True:
        time.sleep(HEARTBEAT_S)
        c = _current_claim
        if c:
            try:
                os.utime(c)
            except FileNotFoundError:
                pass


def on_sigterm(signum, frame):
    log("SIGTERM: releasing claim and exiting")
    if _current_claim:
        release(_current_claim)
    sys.stdout.flush()
    os._exit(143)


def configure(model, method, budget, lam, kv_map):
    cfg = dict(METHOD_DEFAULTS, budget=budget, mix_lambda=lam)
    model.config.method_config = cfg
    model.config.method = method
    for layer in model.model.layers:
        layer.self_attn.kv_cluster = kv_map[method](**cfg)


def main():
    global _current_claim
    ap = argparse.ArgumentParser()
    ap.add_argument("--rkv_dir", required=True, help="R-KV/HuggingFace directory")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--configs", required=True, help="comma list in priority order, e.g. rkv_1024,snapkv_1024")
    ap.add_argument("--problems", default="all", help="'all' or a file with one problem index per line")
    ap.add_argument("--num_samples", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--base_seed", type=int, default=42)
    ap.add_argument("--deadline", type=float, default=0, help="epoch seconds; stop claiming after this")
    ap.add_argument("--max_items", type=int, default=0, help="stop after this many items (pilot)")
    ap.add_argument("--worker_id", default="0")
    args = ap.parse_args()

    sys.path.insert(0, args.rkv_dir)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from rkv.monkeypatch import replace_llama
    from rkv.modeling import KV_COMPRESSION_MAP

    owner = f"{socket.gethostname()}/{os.environ.get('SLURM_JOB_ID', 'nojob')}/{args.worker_id}/{os.getpid()}"
    signal.signal(signal.SIGTERM, on_sigterm)
    threading.Thread(target=heartbeat, daemon=True).start()

    configs = [c for c in args.configs.split(",") if c]
    methods = {parse_config(c)[0] for c in configs}
    assert methods <= {"rkv", "snapkv"}, f"this worker serves compressed configs only: {methods}"

    with open(args.dataset_path) as f:
        data = [json.loads(l) for l in f]
    if args.problems == "all":
        problem_ids = list(range(len(data)))
    else:
        problem_ids = [int(x) for x in open(args.problems).read().split()]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    m0, b0, l0 = parse_config(configs[0])
    replace_llama({
        "method": m0,
        "method_config": dict(METHOD_DEFAULTS, budget=b0, mix_lambda=l0),
        "compression": None,
        "update_kv": True,
    })
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cuda",
        use_cache=True,
        attn_implementation="flash_attention_2",
    )
    model.eval()
    model.config.update(MODEL_DEFAULTS)
    model.newline_token_ids = [tokenizer.encode(s)[-1] for s in ["\n", ".\n", ")\n", "\n\n", ".\n\n", ")\n\n"]]
    model.after_think_token_ids = [tokenizer.encode("</think>")[-1]]
    gpu = torch.cuda.get_device_name(0)
    log(f"worker {owner} ready on {gpu}; configs={configs}; problems={len(problem_ids)}")

    done_items = 0
    while True:
        if args.deadline and time.time() > args.deadline:
            log("deadline reached; not claiming more")
            break
        item = None
        for cfg_name in configs:
            for pid in problem_ids:
                out = os.path.join(args.out_root, cfg_name, f"{pid:03d}.jsonl")
                if os.path.exists(out):
                    continue
                lock = os.path.join(args.out_root, "claims", cfg_name, f"{pid:03d}.lock")
                if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < STALE_S:
                    continue
                if try_claim(lock, owner):
                    item = (cfg_name, pid, out, lock)
                    break
            if item:
                break
        if item is None:
            log("no unclaimed items left; exiting")
            break

        cfg_name, pid, out, lock = item
        _current_claim = lock
        if os.path.exists(out):  # finished by someone else between scan and claim
            release(lock)
            _current_claim = None
            continue

        method, budget, lam = parse_config(cfg_name)
        configure(model, method, budget, lam, KV_COMPRESSION_MAP)

        ex = dict(data[pid])
        ex["question"] = ex["problem"]
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT_TEMPLATE.format(**ex)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to("cuda")
        plen = enc.input_ids.shape[1]

        if hasattr(model, "length"):
            del model.length
        seed = args.base_seed + pid
        set_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            with torch.no_grad():
                output = model.generate(
                    **enc,
                    max_length=args.max_length,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=1,
                    num_return_sequences=args.num_samples,
                )
        except torch.OutOfMemoryError:
            # GPU shared by too many workers: hand the item back at once and leave,
            # so the remaining workers on this GPU have room.
            release(lock)
            _current_claim = None
            log(f"{cfg_name} p{pid:03d}: CUDA OOM, released claim; worker exiting")
            sys.exit(3)
        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30

        rows = []
        for j in range(output.size(0)):
            gen = output[j][plen:]
            n_out = int((gen != tokenizer.pad_token_id).sum().item())
            rec = dict(data[pid])
            rec.update(
                question=ex["problem"],
                prompt=prompt,
                output=tokenizer.decode(gen, skip_special_tokens=True),
                prefill_tokens=plen,
                output_tokens=n_out,
                total_tokens=plen + n_out,
                sample_idx=pid,
                candidate_idx=j,
                config=cfg_name,
                method=method,
                kv_budget=budget,
                mix_lambda=lam,
                seed=seed,
                gen_seconds=round(dt, 2),
                steps=int(output.size(1) - plen),
                peak_mem_gib=round(peak, 2),
                gpu=gpu,
                worker=owner,
            )
            rows.append(rec)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = f"{out}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, out)
        release(lock)
        _current_claim = None
        torch.cuda.empty_cache()

        toks = sum(r["output_tokens"] for r in rows)
        steps = rows[0]["steps"]
        log(f"{cfg_name} p{pid:03d}: {dt:.0f}s steps={steps} toks={toks} "
            f"useful={toks / dt:.0f} tok/s step={1000 * dt / max(steps, 1):.1f} ms peak={peak:.1f}G")
        done_items += 1
        if args.max_items and done_items >= args.max_items:
            log("max_items reached")
            break


if __name__ == "__main__":
    main()
