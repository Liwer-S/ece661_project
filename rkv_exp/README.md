# R-KV reproduction: run scripts

Shared code for reproducing R-KV (Cai et al., NeurIPS 2025, arXiv:2505.24133) with
DeepSeek-R1-Distill-Llama-8B: the environment, a queue worker that runs the official R-KV / SnapKV /
FullKV code with batched sampling, per-problem saving and resuming, Slurm scripts, scoring with the
official grader, the AIME24 runs and the memory benchmark. Other experiments can use the same worker
by adding a plan to `make_queue.py` (see "Adding an experiment").

## Environment

| Item | Value |
|---|---|
| Official code | `R-KV/` (cloned by `setup/setup_env.sh`) at commit `a329f2950b5500f245b6e0471cc0f4525a91287c` (2026-11-09), unmodified |
| Python env | `/work/$USER/envs/rkv` (built by `setup/setup_env.sh`; exact versions in `setup/requirements_pinned.txt` and `setup/pip_freeze.txt`) |
| Key versions | torch 2.7.1+cu126, transformers 4.55.4 (R-KV patch needs <4.56), flash-attn 2.8.3 |
| Model | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`, snapshot `6a6f4aa4197940add57724a7707d069478df56b1` (set `RKV_MODEL` to a local snapshot path or a model id) |
| Outputs, locks, logs | `/work/$USER/rkv/` (set `RKV_ROOT` to change) |
| GPUs | RTX 5000 Ada 32 GB; H200 141 GB (memory runs capped at 80 GB) |

## Evaluation settings

- **Prompt**: the official `run_math.py` template, wrapped in the model's chat
  template (`--use_chat_template`, which the authors recommend for R1-distill
  models). The prompt ends with `<think>\n`.
- **Sampling**: temperature 0.6, top-p 0.95. Other generation settings use the
  HF defaults, as in the official script.
- **Max length**: `max_length` includes the prompt, as in the official script:
  32768 for AIME, 16384 for MATH.
- **R-KV / SnapKV**: λ = 0.1, buffer (`divide_length`) 128, observation window
  8, compression every 128 decoding steps, and the official `kv_cluster` classes.
- **Seeds**: one seed per (dataset, problem, first sample index of the batch).
  All methods share the same seeds, so outputs are identical until the first
  eviction that changes a sampled token.

## Two changes to how the official code runs

Neither change alters the compression rule.

1. **State reset between `generate()` calls (upstream issue #67).**
   `model.length` and `config.compression` carry over between problems, which
   shifts when compression fires. `common.reset_compression_state` clears both
   before every `generate()` call.
   - Pilot: with the reset, the second problem in a process gives
     token-identical output to a fresh process. Without the reset, 1134 tokens
     differ.
2. **Batch-chunked redundancy score (`sim_chunk=2`).** The official
   `cal_similarity` builds several n×n temporaries for the whole batch at once,
   two of them int64. With 32 samples this runs out of memory on a 32 GB card at
   budgets ≥ 1536. We call the same function on 2 sequences at a time. Every
   operation in it is independent across sequences.
   - Pilot: token-identical to the official code (8 samples × 700 tokens).
   - Speed is unchanged.

## How to run

Each GPU runs one **worker**. A worker takes tasks (configuration, problem) from
a queue file in priority order and saves progress after every batch of samples.
Tasks that are already complete are skipped, so resubmitting is always safe. If
a run hits OOM, the worker halves the batch and retries. Locks whose heartbeat is
older than 20 minutes are taken over.

```bash
cd <repository root>   # the folder that contains rkv_exp/ and R-KV/; always submit jobs from here
PY=/work/$USER/envs/rkv/bin/python
mkdir -p /work/$USER/rkv/logs/slurm   # Slurm writes job logs here
# The sbatch scripts do not set a partition or account: add -p <partition> -A <account> to each sbatch/srun.
# (inside an interactive job, first run: for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset $v; done)

# one-time setup: environment, official code, model
srun -c 8 --mem=32G -t 60 bash rkv_exp/setup/setup_env.sh
$PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('deepseek-ai/DeepSeek-R1-Distill-Llama-8B', revision='6a6f4aa4197940add57724a7707d069478df56b1'))"
export RKV_MODEL=<the path printed above>   # jobs inherit it

# make a queue (plans in make_queue.py: smoke, pilot_aime, pilot_math, aime_main, tier2_aime, aime_fullkv*)
$PY rkv_exp/make_queue.py aime_main --sim_chunk 2

# start N workers (one Ada each) on it; add more later the same way
sbatch --array=1-2 rkv_exp/slurm/worker_ada.sbatch rkv_exp/queues/aime_main.jsonl

# progress / remaining GPU-hours
$PY rkv_exp/status.py rkv_exp/queues/aime_main.jsonl

# score (official answer extraction + grader); --first_k 16 for the matched-sample comparison
$PY rkv_exp/score.py --all
$PY rkv_exp/score.py aime24/rkv_b1024_lam0.1_n32 --first_k 16

# memory table from the memory benchmark (results/memory_table.{csv,md})
$PY rkv_exp/analysis/memory_table.py
```

AIME24 queues (all with `--sim_chunk 2`):

| Queue | Contents |
|---|---|
| `aime_main`, `tier2_aime` | R-KV 512/1024/1536/2048, SnapKV 512/1024/1536/2048; 32 samples per problem |
| `aime_fullkv_scav` | FullKV, 16 samples, then extended to 32 (H200) |
| `slurm/memory_suite.sh`, `slurm/memory_h200_part.sh` | memory benchmark: max batch / peak memory / throughput under an 80 GB cap |

## Adding an experiment

A task is one (configuration, problem) pair. Add a branch to `plan()` in `make_queue.py` that returns
`tasks_for(config, problem_indices)`, write the queue, and start workers on it as above. Config keys:

| Key | Meaning |
|---|---|
| `dataset` | `math` (MATH-500, 500 problems) or `aime24` (30 problems) |
| `method` | `fullkv`, `rkv` or `snapkv` |
| `budget` | KV cache budget in tokens (compressed methods) |
| `num_samples` | samples per problem; `batch_size`: samples generated together (OOM halves it automatically) |
| `mix_lambda` | R-KV weight between importance and redundancy (default 0.1) |
| `sim_chunk` | 0 = official redundancy computation; 2 = batch-chunked, identical result, less memory |
| `max_length`, `temperature`, `top_p`, ... | defaults in `common.DEFAULT_CFG` |

Each configuration gets its own output folder (`common.cfg_tag`), so different experiments do not
overwrite each other, and configurations that are identical share outputs.

## Running on H200s

- `slurm/worker_h200.sbatch`: one worker on a non-preemptible H200.
- `slurm/worker_preemptible.sbatch` and `slurm/memory_preemptible.sbatch`: for a preemptible partition
  (`--requeue`); both resume after a requeue.
- Pack small jobs on one H200: `--export=ALL,RKV_NPROC=4,RKV_MARGIN_H=0.15 -c 16 --mem=160G`
  (4 workers on one card).
- Extending a run: a task with `"init_from": <smaller config>` copies the finished samples of that
  run and generates only the rest (used for AIME FullKV 16 → 32 samples; seeds depend on the first
  sample index, so this equals a fresh 32-sample run with batch size 16).

## Protection against interruptions

- Generation results are saved after every batch (one problem); at most the batch in progress is lost.
- A worker stops taking tasks `RKV_MARGIN_H` hours before its job ends, and skips a task whose typical
  duration (90th percentile of finished tasks of that config on the same GPU type) exceeds the time left.
- Submit with `--time-min` so Slurm can fit jobs before maintenance reservations; preemptible jobs use `--requeue`.
- `memory_bench.py search` reuses finished trials from `results.jsonl`, so a restarted search does not redo them.
- `slurm/backup_outputs.sbatch` copies `$RKV_ROOT/{outputs,memory,scores}` to `$RKV_BACKUP` every hour
  (use this when `$RKV_ROOT` is on scratch storage that is not backed up).

## Memory experiment

`memory_bench.py` forces every sequence to generate exactly `gen_len` tokens
under a memory cap (`torch.cuda.set_per_process_memory_fraction`). For each
trial it records:
- peak allocated and reserved memory;
- a memory curve every 256 steps;
- the measured resident state, compared with the theoretical KV size;
- throughput.

The `search` mode does four things:
1. runs small batches;
2. fits peak memory as a linear function of batch size;
3. predicts the largest batch that fits;
4. verifies the prediction by bisection, running each trial in a fresh process.

`slurm/memory_suite.sh <cap_gb>` runs the full set:
- FullKV at 8K and 16K;
- R-KV@1024 with chunked redundancy, probed for 3000 steps and then confirmed
  once at the full 16K;
- R-KV@1024 with the official, unchunked redundancy computation.

## Files

```
common.py        paths, prompt, model loading, state reset, sim_chunk patch, compression probe
worker.py        queue worker (claim / generate / resume / OOM halving)
make_queue.py    priority-ordered task lists for each plan
score.py         official extraction + grader -> per-sample rows, pass@1 ± SE
status.py        progress per queue
memory_bench.py  memory / max-batch trials and search
pilot/           pilot_checks.py (equivalence, reset, memory)
slurm/           env.sh, worker_ada.sbatch, worker_h200.sbatch, worker_preemptible.sbatch, memory_suite.sh,
                 memory_h200.sbatch, memory_h200_part.sh (80 GB cap, 16 parallel parts), memory_preemptible.sbatch,
                 backup_outputs.sbatch
analysis/        memory_table.py (memory benchmark -> table)
setup/           setup_env.sh, requirements_pinned.txt, pip_freeze.txt
queues/          generated queue files (not in the repository)
```

Output JSON (one file per configuration and problem) contains:
- the full config and the prompt length;
- per sample: text, number of output tokens, whether it finished with EOS, seed;
- per batch: wall time, ms per step, peak memory, compression events and the
  largest KV length in layer 0, host and job ID.
