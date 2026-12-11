# R-KV reproduction: run scripts

Code for reproducing R-KV (Cai et al., NeurIPS 2025, arXiv:2505.24133) with
DeepSeek-R1-Distill-Llama-8B: the environment, a queue worker that runs the official R-KV / SnapKV /
FullKV code with batched sampling, per-problem saving and resuming, Slurm scripts, pilot checks,
scoring with the official grader, the AIME24 runs, the memory benchmark, the kept-token
visualization, and an analysis of which reasoning steps R-KV evicts when it answers wrong. Other
experiments can use the same worker by adding a plan to `make_queue.py` (see "Adding an experiment").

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

Pilot details: `pilot/PILOT_NOTES.md`.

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

# make a queue (plans in make_queue.py: smoke, pilot_aime, pilot_math, aime_main, tier2_aime, aime_ext, aime_fullkv*)
$PY rkv_exp/make_queue.py aime_main --sim_chunk 2

# start N workers (one Ada each) on it; add more later the same way
sbatch --array=1-2 rkv_exp/slurm/worker_ada.sbatch rkv_exp/queues/aime_main.jsonl

# progress / remaining GPU-hours
$PY rkv_exp/status.py rkv_exp/queues/aime_main.jsonl

# score (official answer extraction + grader); --first_k 16 for the matched-sample comparison
$PY rkv_exp/score.py --all
$PY rkv_exp/score.py aime24/rkv_b1024_lam0.1_n32 --first_k 16

# AIME24 accuracy table (results/accuracy_aime.{csv,md}, paired differences in results/paired_aime.csv)
$PY rkv_exp/analysis/tables.py

# memory table from the memory benchmark (results/memory_table.{csv,md})
$PY rkv_exp/analysis/memory_table.py

# figures: AIME24 accuracy vs budget, max batch, memory table (results/poster/)
$PY rkv_exp/analysis/poster_figs.py

# AIME24 accuracy figure used in the report (results/poster/aime_vs_budget_report.{pdf,png})
$PY rkv_exp/analysis/report_aime_fig.py
```

`analysis/tables.py` writes a table for every dataset that has scored outputs; this repository uses
it for the AIME24 table. `results/` is created at the repository root and is not tracked.

AIME24 queues (all with `--sim_chunk 2`):

| Queue | Contents |
|---|---|
| `aime_main`, `tier2_aime` | R-KV 512/1024/1536/2048, SnapKV 512/1024/1536/2048; 32 samples per problem |
| `aime_ext` | R-KV and SnapKV at 128/256/768/2560/3072 (the rest of paper Table 2); 32 samples per problem |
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

## Kept-token visualization

`viz_kept_tokens.py` generates one answer per seed with SnapKV and with R-KV at batch size 1, using
the official `record_kept_token_indices=True` bookkeeping, and saves which tokens each layer and KV
head keeps at the last compression step (paper Fig. 7 style). It also recomputes the official
attention and redundancy scores at the first compression steps for several λ (paper Fig. 5 style).
Output: `$RKV_ROOT/viz/<run name>/` (JSON, HTML, PNG/PDF).

```bash
sbatch rkv_exp/slurm/viz_ada.sbatch --dataset math --problem 437 --budget 256 --seeds 0-15
```

## Eviction analysis (which reasoning steps R-KV evicts when it answers wrong)

1. `eviction_steps.py` (GPU): for MATH-500 problems where FullKV is reliable (≥ 7/8 correct) but
   R-KV at the given budget is mixed (2–6/8), it generates R-KV answers at batch size 1 and records,
   for every layer, KV head and token, the compression event at which the token was evicted.
   With `--problems auto` (default) it picks the problems from the scored 8-sample MATH-500 runs
   `math/fullkv_n8` and `math/rkv_b<budget>_lam0.1_n8` in `$RKV_ROOT/scores/` (make them with the
   worker, see "Adding an experiment"); or pass `--problems 385,216,...`.
2. `eviction_divergence.py` (GPU): replays each R-KV answer through the uncompressed model and finds
   tokens FullKV could not have sampled (outside its top-p nucleus); at those tokens it measures how
   much FullKV attention falls on tokens R-KV had already evicted, compared with random control tokens.
3. `analysis/eviction_analysis.py` (CPU): splits each answer into reasoning steps (paragraphs) and
   compares step retention, repeats and lost correct answers between wrong and correct answers.
4. `analysis/eviction_divergence_analysis.py` (CPU): summarizes step 2.

```bash
for i in 0 1 2 3 4 5 6 7; do sbatch rkv_exp/slurm/evict_ada.sbatch --budget 256 --shard $i/8; done
# after all eviction jobs have finished:
for i in 0 1 2 3 4 5 6 7; do sbatch rkv_exp/slurm/diverge_ada.sbatch --shard $i/8; done
$PY rkv_exp/analysis/eviction_analysis.py              # results/eviction/
$PY rkv_exp/analysis/eviction_divergence_analysis.py   # results/eviction/divergence_*
```

Data go to `$RKV_ROOT/eviction/math_b256_lam0.1/` (set `EVICT_NAME` for the analysis scripts if you
use another name).

## Lambda Ablation (MATH-500)

We investigate the trade-off between attention importance and
redundancy by evaluating four values of λ (0, 0.01, 0.1, 1)
at a fixed KV cache budget of 1024 tokens.

Experimental Settings:
- Dataset: randomly selected 100 problems from MATH-500 (seed 55).
- Samples: 8 responses per problem, 800 per configuration.
- Total: 3200 generated responses.
- Model: DeepSeek-R1-Distill-Llama-8B.
- GPU: RTX A6000 (48 GB).
- Temperature: 0.6; top-p: 0.95.
- Observation window: 8; compression interval: 128.
- Maximum sequence length: 16384.
- Generation seed: 42.

### Running the Experiment

Submit from the repository root after setting up the environment,
model and dataset shards.

```bash
mkdir -p logs

sbatch rkv_exp/slurm/lambda_ablation.sbatch 0
sbatch rkv_exp/slurm/lambda_ablation.sbatch 0.01
sbatch rkv_exp/slurm/lambda_ablation.sbatch 0.1
sbatch rkv_exp/slurm/lambda_ablation.sbatch 1
```

Each configuration consists of 10 shards, with 10 problems
and 80 generated responses per shard. Completed shards are
skipped when resubmitting jobs.

### Results

| λ | Pass@1 (%) | SE (pp) | Mean output tokens |
|---|---:|---:|---:|
| 0 | 69.13 | 3.79 | 4506 |
| 0.01 | 74.75 | 3.50 | 3811 |
| 0.1 | 75.88 | 3.48 | 3741 |
| 1 | 72.88 | 3.51 | 3617 |

## Files

```
common.py               paths, prompt, model loading, state reset, sim_chunk patch, compression probe
worker.py               queue worker (claim / generate / resume / OOM halving)
make_queue.py           priority-ordered task lists for each plan
score.py                official extraction + grader -> per-sample rows, pass@1 ± SE
status.py               progress per queue
memory_bench.py         memory / max-batch trials and search
viz_kept_tokens.py      kept-token visualization (paper Fig. 5 / Fig. 7 style)
eviction_steps.py       records when R-KV evicts each token (eviction analysis, GPU)
eviction_divergence.py  FullKV replay of R-KV answers: divergence tokens and evicted attention (GPU)
pilot/                  pilot_checks.py (equivalence, reset, memory), PILOT_NOTES.md (pilot results)
slurm/                  env.sh, worker_ada.sbatch, worker_h200.sbatch, worker_preemptible.sbatch,
                        memory_suite.sh, memory_h200.sbatch, memory_h200_part.sh (80 GB cap, 16 parallel
                        parts), memory_preemptible.sbatch, backup_outputs.sbatch, viz_ada.sbatch,
                        evict_ada.sbatch, diverge_ada.sbatch
analysis/               util.py (shared helpers, paper Table 2 values), tables.py (accuracy tables),
                        memory_table.py (memory benchmark -> table), poster_figs.py (figures),
                        report_aime_fig.py (report AIME24 figure),
                        eviction_analysis.py, eviction_divergence_analysis.py
setup/                  setup_env.sh, requirements_pinned.txt, pip_freeze.txt
queues/                 generated queue files (not in the repository)
```

Output JSON (one file per configuration and problem) contains:
- the full config and the prompt length;
- per sample: text, number of output tokens, whether it finished with EOS, seed;
- per batch: wall time, ms per step, peak memory, compression events and the
  largest KV length in layer 0, host and job ID.
