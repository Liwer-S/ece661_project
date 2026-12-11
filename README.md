# R-KV reproduction

Code for a course project that reproduces R-KV (Cai et al., NeurIPS 2025,
[arXiv:2505.24133](https://arxiv.org/abs/2505.24133)), a KV cache compression method for reasoning
models, with DeepSeek-R1-Distill-Llama-8B on a Slurm cluster. The scripts run the official R-KV,
SnapKV and FullKV code; they do not reimplement the method.

## Contents

Everything is in [`rkv_exp/`](rkv_exp/README.md):

- `rkv_exp/` (top level): shared helpers (`common.py`), the queue worker that runs the official code
  with batched sampling, per-problem saving and resuming (`worker.py`, `make_queue.py`, `status.py`),
  scoring with the official grader (`score.py`), the memory / max-batch benchmark
  (`memory_bench.py`), the kept-token visualization (`viz_kept_tokens.py`) and the eviction recording
  (`eviction_steps.py`, `eviction_divergence.py`).
- `rkv_exp/setup/`: environment setup script and pinned package versions.
- `rkv_exp/slurm/`: Slurm job scripts (partition and account are left for the user to add).
- `rkv_exp/pilot/`: pilot checks (equivalence, state reset, memory) and the pilot results.
- `rkv_exp/analysis/`: tables and figures (AIME24 accuracy, memory) and the eviction analysis.

MATH-500 accuracy runs and the output-length extension are in [`math500/`](math500/README.md), a
separate pipeline that runs the same official code at the same commit.

Not included: the official R-KV code (cloned into `R-KV/` by the setup script at the pinned commit
`a329f2950b5500f245b6e0471cc0f4525a91287c`; it keeps its own license), model weights, generation
outputs (under `$RKV_ROOT`, default `/work/$USER/rkv`), generated queues and the `results/` folder.

## Setup and running

Quick start (from this folder):

```bash
srun -c 8 --mem=32G -t 60 bash rkv_exp/setup/setup_env.sh   # env + official code in R-KV/ (add -p/-A for your cluster)
```

Then follow "How to run" in [`rkv_exp/README.md`](rkv_exp/README.md).

## Reproducing the results

| Result | Scripts |
|---|---|
| AIME24 accuracy vs KV budget (R-KV, SnapKV, FullKV; 32 samples per problem) | `make_queue.py` plans `aime_main`, `tier2_aime`, `aime_ext`, `aime_fullkv_scav` -> `slurm/worker_*.sbatch` -> `score.py --all` -> `analysis/tables.py` -> `analysis/poster_figs.py`, `analysis/report_aime_fig.py` (report figure) |
| Memory and max batch size (H200, memory capped at 80 GB) | `memory_bench.py`, run by `slurm/memory_h200.sbatch` (whole suite) or `slurm/memory_preemptible.sbatch` (parts of `slurm/memory_h200_part.sh`) -> `analysis/memory_table.py` -> `analysis/poster_figs.py` |
| Kept-token visualization | `viz_kept_tokens.py` (`slurm/viz_ada.sbatch`) |
| Eviction analysis (which reasoning steps R-KV evicts when it answers wrong) | `eviction_steps.py` -> `eviction_divergence.py` -> `analysis/eviction_analysis.py`, `analysis/eviction_divergence_analysis.py` |
| MATH-500 accuracy vs KV budget, output length and truncation (8 samples per problem) | `math500/`: `job_fullkv.sh`, `job_gen.sh` -> `job_finalize.sh` (`score.py`) -> `length_stats.py` -> `poster_figures.py` (see [`math500/README.md`](math500/README.md)) |

All paths are relative to `rkv_exp/`. Details and commands are in [`rkv_exp/README.md`](rkv_exp/README.md).

Two implementation fixes from the pilot are kept in every run. Neither changes the compression rule:

1. The compression state is reset between `generate()` calls (upstream issue #67). Without the
   reset, state from the previous problem changes when compression fires.
2. The redundancy score is computed in batch chunks (`sim_chunk=2`). The math is identical to the
   official code (token-identical outputs in the pilot), but peak memory is lower.

## License

MIT (see [LICENSE](LICENSE)). This covers the code in this repository only. The official R-KV code is
not included and keeps its own license.
