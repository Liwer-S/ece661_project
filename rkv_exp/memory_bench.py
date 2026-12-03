#!/usr/bin/env python
"""Memory / max-batch experiment (FullKV vs R-KV) under a fixed GPU memory cap.

Every sequence is forced to generate exactly --gen_len new tokens
(min_new_tokens = max_new_tokens). Usable memory is capped with
torch.cuda.set_per_process_memory_fraction(cap / total).

  trial  : one generate() at a given batch size; records OOM or not, peak
           allocated/reserved memory, a memory curve every 256 steps, the
           measured resident state (allocated at the last step minus allocated
           before generate), the theoretical KV size, and throughput.
  search : runs trials in fresh subprocesses: small batches -> linear fit of
           peak memory vs batch -> predicted max batch -> verify around it.

Results: $RKV_ROOT/memory/results.jsonl (one JSON per trial).

Examples
  python rkv_exp/memory_bench.py trial  --method fullkv --gen_len 8192 --batch 8 --cap_gb 80
  python rkv_exp/memory_bench.py search --method fullkv --gen_len 16384 --cap_gb 80 --fit 1 4 8 16
  python rkv_exp/memory_bench.py search --method rkv --budget 1024 --gen_len 16384 --cap_gb 80 \
         --fit 1 32 128 --probe_steps 3000 --sim_chunk 8
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

OUT_DIR = os.path.join(common.RKV_ROOT, "memory")
# Llama-3.1-8B geometry: 32 layers x 8 KV heads x 128 dim x (K,V) x 2 bytes
KV_BYTES_PER_TOKEN = 32 * 8 * 128 * 2 * 2
BUFFER = 128


def theoretical_kv_gb(method, budget, batch, prompt_len, gen_len):
    if method == "fullkv":
        n = prompt_len + gen_len
    else:
        n = min(prompt_len + gen_len, budget + BUFFER)
    return batch * n * KV_BYTES_PER_TOKEN / 2**30


def run_trial(a):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    total = torch.cuda.get_device_properties(0).total_memory
    if a.cap_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.cap_gb * 2**30 / total))
    cfg = dict(dataset="math", method=a.method, budget=a.budget, num_samples=a.batch,
               sim_chunk=a.sim_chunk, attn=a.attn)
    tok, model = common.load_model(cfg)
    ex = common.load_problems("math")[0]
    prompt = common.build_prompt(tok, "math", ex, True)
    inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    prompt_len = inp.input_ids.shape[1]
    steps = a.probe_steps or a.gen_len

    curve = []

    class Curve(StoppingCriteria):
        def __init__(self):
            self.i = 0

        def __call__(self, input_ids, scores, **kw):
            self.i += 1
            if self.i % 256 == 0 or self.i == steps:
                curve.append((self.i, round(torch.cuda.memory_allocated() / 2**30, 3)))
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    common.reset_compression_state(model)
    torch.manual_seed(0)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    rec = {"method": a.method, "budget": a.budget, "batch": a.batch, "gen_len": a.gen_len,
           "steps_run": steps, "cap_gb": a.cap_gb, "sim_chunk": a.sim_chunk,
           "prompt_len": prompt_len, "weights_gb": round(base / 2**30, 3),
           "gpu": torch.cuda.get_device_name(), "job": os.environ.get("SLURM_JOB_ID"),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    try:
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=steps, min_new_tokens=steps, do_sample=True,
                                 temperature=0.6, top_p=0.95, num_return_sequences=a.batch,
                                 pad_token_id=tok.pad_token_id,
                                 stopping_criteria=StoppingCriteriaList([Curve()]))
        torch.cuda.synchronize()
        wall = time.time() - t0
        gen_tokens = a.batch * (out.shape[1] - prompt_len)
        rec.update({"oom": False, "wall_s": round(wall, 1),
                    "throughput_tok_s": round(gen_tokens / wall, 1),
                    "ms_per_step": round(1000 * wall / steps, 2)})
    except torch.OutOfMemoryError:
        rec.update({"oom": True, "wall_s": round(time.time() - t0, 1),
                    "oom_at_step": curve[-1][0] if curve else 0})
    rec["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    rec["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    rec["curve"] = curve
    if curve:
        rec["resident_state_gb_last"] = round(curve[-1][1] - base / 2**30, 3)
    rec["kv_theoretical_gb"] = round(theoretical_kv_gb(a.method, a.budget, a.batch, prompt_len, steps), 3)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "results.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("RESULT " + json.dumps(rec), flush=True)


def cached_trial(a, batch, steps):
    """A finished trial with the same settings from an earlier (e.g. preempted) run of this search."""
    try:
        rows = [json.loads(l) for l in open(os.path.join(OUT_DIR, "results.jsonl")) if l.strip()]
    except FileNotFoundError:
        return None
    for r in reversed(rows):
        if (not r.get("summary") and r.get("batch") == batch and r.get("method") == a.method
                and r.get("budget") == a.budget and r.get("gen_len") == a.gen_len
                and r.get("steps_run") == steps and float(r.get("cap_gb", -1)) == float(a.cap_gb)
                and int(r.get("sim_chunk", 0)) == int(a.sim_chunk)):
            return r
    return None


def subprocess_trial(a, batch, full_length=False):
    steps = a.gen_len if (full_length or not a.probe_steps) else a.probe_steps
    hit = cached_trial(a, batch, steps)
    if hit is not None:
        print(f"(reusing trial from job {hit.get('job')} at {hit.get('time')})", flush=True)
        return hit
    cmd = [sys.executable, os.path.abspath(__file__), "trial", "--method", a.method,
           "--gen_len", str(a.gen_len), "--batch", str(batch), "--cap_gb", str(a.cap_gb),
           "--sim_chunk", str(a.sim_chunk), "--attn", a.attn]
    if a.budget:
        cmd += ["--budget", str(a.budget)]
    if a.probe_steps and not full_length:
        cmd += ["--probe_steps", str(a.probe_steps)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    sys.stderr.write(p.stdout[-3000:] + p.stderr[-3000:])
    return {"oom": True, "batch": batch, "crashed": True}


def search(a):
    pts = []
    for b in a.fit:
        r = subprocess_trial(a, b)
        print(f"fit batch {b}: oom={r['oom']} peak={r.get('peak_alloc_gb')}", flush=True)
        if not r["oom"]:
            pts.append((b, r["peak_alloc_gb"]))
    if len(pts) < 2:
        print("not enough points to fit", flush=True)
        return
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    icpt = my - slope * mx
    pred = int((a.cap_gb - icpt) / slope)
    print(f"fit: peak_gb = {icpt:.2f} + {slope:.4f} * batch -> predicted max batch {pred}", flush=True)
    step = max(1, int(round(pred * a.tol)))
    # lo = largest batch known to fit, hi = smallest batch known to OOM.
    lo, hi = max(b for b, _ in pts), None
    trials = 0
    b = max(pred, lo + 1)
    while trials < a.max_verify:  # phase 1: find an OOM upper bound, starting at the prediction
        r = subprocess_trial(a, b)
        trials += 1
        print(f"verify batch {b}: oom={r['oom']} peak={r.get('peak_alloc_gb')}", flush=True)
        if r["oom"]:
            hi = b
            break
        lo = b
        b = int(b * 1.1) + 1
    while hi is not None and hi - lo > step and trials < a.max_verify:  # phase 2: bisect
        mid = (lo + hi) // 2
        r = subprocess_trial(a, mid)
        trials += 1
        print(f"bisect batch {mid}: oom={r['oom']} peak={r.get('peak_alloc_gb')}", flush=True)
        if r["oom"]:
            hi = mid
        else:
            lo = mid
    print(f"max feasible batch in [{lo}, {hi}) (step {step})", flush=True)
    summary = {"summary": True, "method": a.method, "budget": a.budget, "gen_len": a.gen_len,
               "cap_gb": a.cap_gb, "sim_chunk": a.sim_chunk, "fit_points": pts,
               "fit_intercept_gb": round(icpt, 3), "fit_slope_gb_per_seq": round(slope, 5),
               "predicted_max_batch": pred, "max_ok": lo, "min_oom": hi, "probe_steps": a.probe_steps}
    if a.final_full and lo and a.probe_steps:
        r = subprocess_trial(a, lo, full_length=True)
        summary["final_full_length_ok"] = not r["oom"]
        summary["final_throughput_tok_s"] = r.get("throughput_tok_s")
    with open(os.path.join(OUT_DIR, "results.jsonl"), "a") as f:
        f.write(json.dumps(summary) + "\n")
    print("SUMMARY " + json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["trial", "search"])
    ap.add_argument("--method", required=True, choices=["fullkv", "rkv", "snapkv"])
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--gen_len", type=int, required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--cap_gb", type=float, default=80)
    ap.add_argument("--sim_chunk", type=int, default=0)
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--probe_steps", type=int, default=0,
                    help="R-KV only: stop after this many steps (memory has plateaued)")
    ap.add_argument("--fit", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--tol", type=float, default=0.03, help="verification step as a fraction of the prediction")
    ap.add_argument("--max_verify", type=int, default=7)
    ap.add_argument("--final_full", action="store_true",
                    help="after a probe-length search, run the max batch once at full gen_len")
    a = ap.parse_args()
    if a.method != "fullkv" and not a.budget:
        ap.error("--budget required for compressed methods")
    run_trial(a) if a.mode == "trial" else search(a)


if __name__ == "__main__":
    main()
