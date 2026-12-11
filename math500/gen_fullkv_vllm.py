"""FullKV baseline for MATH-500 with stock vLLM (no compression).

Same prompt, chat template, sampling (T=0.6, top-p=0.95), samples per problem and
total length cap (prompt + generation = 16384) as the HF R-KV runs. Output files
use the same per-problem format as gen_worker.py, so scoring is shared.
Resumable: problems with an output file are skipped; work is submitted in chunks
so a preemption loses at most one chunk.
"""

import argparse
import json
import os
import socket
import time

PROMPT_TEMPLATE = (
    "You are given a math problem.\n\nProblem: {question}\n\n You need to solve the "
    "problem step by step. First, you need to provide the chain-of-thought, then "
    "provide the final answer.\n\n Provide the final answer in the format: "
    "Final answer:  \\boxed{{}}"
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--config_name", default="fullkv")
    ap.add_argument("--num_samples", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--base_seed", type=int, default=42)
    ap.add_argument("--chunk", type=int, default=50, help="problems per vLLM call")
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=0, help="only the first N problems (pilot)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    out_dir = os.path.join(args.out_root, args.config_name)
    os.makedirs(out_dir, exist_ok=True)
    data = [json.loads(l) for l in open(args.dataset_path)]
    pids = list(range(len(data)))[: args.limit or None]
    todo = [p for p in pids if not os.path.exists(os.path.join(out_dir, f"{p:03d}.jsonl"))]
    log(f"{len(todo)} of {len(pids)} problems to do")
    if not todo:
        return

    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=args.max_length,
        gpu_memory_utilization=args.gpu_mem,
        seed=args.base_seed,
    )
    tok = llm.get_tokenizer()
    eos = tok.eos_token_id
    try:
        import torch
        gpu = torch.cuda.get_device_name(0)
    except Exception:
        gpu = "unknown"
    owner = f"{socket.gethostname()}/{os.environ.get('SLURM_JOB_ID', 'nojob')}"

    for c in range(0, len(todo), args.chunk):
        chunk = todo[c : c + args.chunk]
        prompts, params = [], []
        for pid in chunk:
            ex = dict(data[pid])
            ex["question"] = ex["problem"]
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": PROMPT_TEMPLATE.format(**ex)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            plen = len(tok(prompt, add_special_tokens=False).input_ids)
            prompts.append({"prompt_token_ids": tok(prompt, add_special_tokens=False).input_ids})
            params.append(
                SamplingParams(
                    n=args.num_samples,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_length - plen,
                    seed=args.base_seed + pid,
                )
            )
        t0 = time.time()
        results = llm.generate(prompts, params, use_tqdm=False)
        dt = time.time() - t0
        ntok = 0
        for pid, res in zip(chunk, results):
            ex = dict(data[pid])
            prompt_text = tok.decode(res.prompt_token_ids)
            plen = len(res.prompt_token_ids)
            rows = []
            for j, o in enumerate(res.outputs):
                n_out = sum(1 for t in o.token_ids if t != eos)
                ntok += n_out
                rec = dict(ex)
                rec.update(
                    question=ex["problem"],
                    prompt=prompt_text,
                    output=o.text,
                    prefill_tokens=plen,
                    output_tokens=n_out,
                    total_tokens=plen + n_out,
                    finish_reason=o.finish_reason,
                    sample_idx=pid,
                    candidate_idx=j,
                    config=args.config_name,
                    method="fullkv",
                    kv_budget=None,
                    seed=args.base_seed + pid,
                    engine="vllm",
                    gpu=gpu,
                    worker=owner,
                )
                rows.append(rec)
            path = os.path.join(out_dir, f"{pid:03d}.jsonl")
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, path)
        log(f"chunk {c // args.chunk}: {len(chunk)} problems, {ntok} tokens in {dt:.0f}s ({ntok / dt:.0f} tok/s)")


if __name__ == "__main__":
    main()
