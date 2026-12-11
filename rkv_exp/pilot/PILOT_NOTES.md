# Pilot results (2026-11-30, RTX 5000 Ada 32 GB)

Produced with `pilot_checks.py` and small pilot queues. Raw records: `$RKV_ROOT/pilot/checks.jsonl`,
`$RKV_ROOT/outputs/*/*_pilot/`, logs in `$RKV_ROOT/logs/`.

## Correctness checks

| Check | Result |
|---|---|
| Smoke test (MATH problem 0, FullKV and R-KV@128) | Runs end to end. Scorer extracts the boxed answer correctly. Chat-template prompt ends with `<think>\n` and outputs contain `</think>` |
| `sim_chunk=2` vs official `cal_similarity` (R-KV@128, 8 samples × 700 tokens) | Token-identical (0 differing tokens); same speed |
| State reset (upstream issue #67) | Reset run is identical to a fresh process. Without the reset, 1134 tokens differ, so the upstream bug changes results |
| Compression actually fires | MATH R-KV@512: largest layer-0 KV length = 640 = 512 + 128 buffer. AIME R-KV@2048: 2176 = 2048 + 128. Event counts match one compression every 128 steps |
| Scoring on MATH pilot (5 problems × 4 samples, FullKV and R-KV@512) | 40/40 correct; predicted and reference answers checked by eye |

## Memory: 32 samples, R-KV, Ada 32 GB

| Budget | Official redundancy | `sim_chunk=8` | `sim_chunk=2` + `expandable_segments` |
|---|---|---|---|
| 1536 | **OOM** | 24.8 GB allocated / 31.1 GB reserved | 22.4 GB / 23.4 GB |
| 2048 | **OOM** | **OOM** | 24.9 GB / 26.9 GB |

Decision: all compressed runs use `sim_chunk=2` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Timing

| Run | Time |
|---|---|
| Model load | 57 s cold, 3–10 s warm (page cache) |
| MATH, 4 samples, FullKV | 0.3–3.2 min per problem (mean 1.3 over 5 problems) |
| MATH, 4 samples, R-KV@512 | 0.3–4.1 min per problem (mean 1.7) |
| AIME, 32 samples, R-KV@2048, problem 0 | 24,525 steps, 46 min, 113 ms/step |
| AIME, 32 samples, R-KV@2048, problem 1 | 32,605 steps (limit), 62 min, 113 ms/step; 24/32 samples hit the length limit |

If most AIME problems have at least one sample that runs to 32K tokens, each AIME configuration
(30 problems × 32 samples) needs about 25–31 GPU-hours on one Ada card.

Not resolved: 113 ms/step in the long runs vs 71–80 ms/step in the short memory test. Possible
causes are the growing attention mask or position overhead in HF `generate`, or other jobs on the
same node.

## Pilot accuracy

Not used for comparison. R-KV@2048 on AIME problems 0–1: pass@1 25.0 ± 4.8,
with 24/64 samples truncated at 32K.
