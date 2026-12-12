# MATH-500 runs

Scripts and results for the MATH-500 part of the reproduction: DeepSeek-R1-Distill-Llama-8B with
FullKV, and R-KV and SnapKV at KV budgets of 512, 1024, 1536 and 2048 tokens, 8 samples per problem
(500 problems x 8 = 4,000 responses per configuration). Also the extension analysis: output length,
responses cut off at the length limit, and self-checking phrases.

This is a separate pipeline from `rkv_exp/`, written for a Slurm cluster. It runs the
same official R-KV code at the same pinned commit and scores with the same official grader.

## Results

pass@1 (%), standard error about 0.5 for every entry. Paper: Table 2 of Cai et al. (2025).

| Budget | R-KV (ours) | R-KV (paper) | SnapKV (ours) | SnapKV (paper) |
|---|---:|---:|---:|---:|
| 512 | 73.8 | 76.9 | 62.5 | 64.0 |
| 1024 | 78.1 | 81.3 | 73.6 | 74.4 |
| 1536 | 79.6 | 82.3 | 76.5 | 78.4 |
| 2048 | 79.8 | 82.7 | 78.7 | 80.5 |
| FullKV | 80.7 | 82.4 | | |

Output length and truncation (`tables/math500_summary.csv`, `tables/math500_length.csv`):

| Config | Mean output tokens | Cut off at 16K | pass@1, finished | pass@1, cut off | Self-checks / 1k tokens |
|---|---:|---:|---:|---:|---:|
| FullKV | 2902 | 3.1% | 83.1 | 6.4 | 5.04 |
| R-KV 512 | 3743 | 10.9% | 82.3 | 4.8 | 6.47 |
| R-KV 1024 | 3290 | 7.1% | 83.7 | 4.9 | 5.66 |
| R-KV 1536 | 3106 | 5.9% | 84.2 | 4.7 | 5.25 |
| R-KV 2048 | 2966 | 5.1% | 83.8 | 4.0 | 5.15 |
| SnapKV 512 | 3499 | 6.9% | 67.0 | 1.8 | 6.31 |
| SnapKV 1024 | 3238 | 6.3% | 78.4 | 2.4 | 5.50 |
| SnapKV 1536 | 3082 | 5.5% | 80.7 | 4.1 | 5.26 |
| SnapKV 2048 | 2982 | 4.6% | 82.2 | 6.0 | 5.17 |

Self-check phrases: "wait", "let me (double-)check", "let me verify", "double-check" (case-insensitive,
counted per 1,000 output tokens; a phrase can match more than one pattern).

## Environment

| Item | Value |
|---|---|
| Official code | `R-KV/` at commit `a329f2950b5500f245b6e0471cc0f4525a91287c`, unmodified (same as `rkv_exp/`) |
| R-KV / SnapKV runs | official Hugging Face code; transformers 4.55.4, torch 2.10.0+cu128, FlashAttention-2, bfloat16 |
| FullKV run | stock vLLM 0.19.0 (torch 2.10.0+cu128), same prompt, sampling and length limit |
| GPUs | H200 (3,539 of the 4,500 config-problem items) and RTX 5000 Ada (961) |

Note that torch (2.10.0) differs from the `rkv_exp/` environment (2.7.1).

## Settings and differences from `rkv_exp/`

Same as `rkv_exp/`: the official `run_math.py` prompt in the chat template, temperature 0.6, top-p
0.95, `max_length` 16384 including the prompt, lambda 0.1, buffer 128, window 8, compression every 128
steps, official `kv_cluster` classes and grader. Differences:

- **FullKV ran on vLLM**, not on the Hugging Face code, to save GPU time. The gap between FullKV and
  the compressed methods therefore mixes the effect of compression with that of the inference engine.
- **Seeds**: one seed per problem (`42 + problem index`), shared by all compressed configs; all 8
  samples come from one `generate()` call (`num_return_sequences=8`).
- **State reset**: `gen_worker.py` resets `model.length` before every problem but not
  `config.compression` (upstream issue #67). This only matters when the prompt is at least as long as
  the budget, because the prompt is then compressed at prefill only if `config.compression` is `None`.
  That happens for 3 of 500 problems (168, 219, 301), and only at budget 512: there the prompt may be
  compressed up to 128 steps later than in a fresh process. Budgets 1024 and above are not affected
  (the longest prompt is 813 tokens).
- **SE**: Monte Carlo standard error from each problem's success rate,
  `SE = sqrt(sum_i s_i^2 / k) / N`, `s_i^2 = k/(k-1) * p_i (1 - p_i)`.

## Files

```
gen_worker.py        R-KV / SnapKV generation: several workers claim (config, problem) items through lock
                     files, one output file per item (atomic), resumes after preemption, gives the item
                     back and exits on CUDA OOM
gen_fullkv_vllm.py   FullKV with vLLM, same output format, resumable in chunks of 50 problems
job_gen.sh           Slurm job: NW workers sharing one GPU (partition/account/gres/time on the sbatch line)
job_fullkv.sh        Slurm job for the FullKV run (--requeue)
job_finalize.sh      CPU job: waits until all 9 x 500 items exist, then runs score.py (ONCE=1: score now)
status.sh            progress summary
score.py             official eval_math.py on each config -> pass@1 +/- SE, output length, truncation,
                     self-check phrases (math500_summary.{csv,md})
length_stats.py      pass@1 over finished vs cut-off responses (math500_length.csv)
plot_math500.py      bar chart -> figures/math500_pass1.{pdf,png}
poster_figures.py    poster/report figures -> figures/math500_vs_budget.*, figures/length_effect.*
tables/              math500_summary.{csv,md}, math500_length.csv, and the figure inputs
                     math500_data.csv (ours vs paper) and length_data.csv
figures/             math500_vs_budget.pdf, length_effect.pdf (used in the report), math500_pass1.pdf
```

## How to run

The job scripts expect a project directory `$PROJ` containing `code/` (these scripts), `R-KV/`,
`models/DeepSeek-R1-Distill-Llama-8B/`, `envs/rkv-venv/` (base conda env plus transformers 4.55.4)
and `slurm_logs/`, and a base conda env with vLLM. Set these environment variables before submitting
(sbatch passes them to the job), and submit from `$PROJ`:

```bash
export PROJ=/path/to/project
export CONDA_SH=/path/to/conda/etc/profile.d/conda.sh
export CACHE=$PROJ/.cache   # optional; default shown
```

```bash
# FullKV (one GPU)
sbatch -p <partition> -A <account> --gres=gpu:1 -t 4:00:00 code/job_fullkv.sh
# R-KV / SnapKV: any number of jobs; each runs NW workers on one GPU and they share one item pool
sbatch -p <partition> -A <account> --gres=gpu:1 -t 4:00:00 --export=ALL,NW=4 code/job_gen.sh
bash code/status.sh
# score when everything is done (or ONCE=1 for a partial report)
sbatch -p <partition> -A <account> -t 2-00:00:00 code/job_finalize.sh
python code/length_stats.py --work_dir scoring/final
# figures (local, matplotlib only)
python math500/poster_figures.py && python math500/plot_math500.py
```

Five workers on one H200 ran out of memory at budget 2048; a worker that hits OOM returns its item
and exits, and the others continue.
