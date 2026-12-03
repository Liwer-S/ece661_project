# R-KV reproduction

Shared scripts for reproducing R-KV (Cai et al., NeurIPS 2025, arXiv:2505.24133) with
DeepSeek-R1-Distill-Llama-8B on a Slurm cluster.

Everything is in [`rkv_exp/`](rkv_exp/README.md): environment setup, the queue worker that runs the
official R-KV / SnapKV / FullKV code (batched sampling, per-problem saving, resuming), Slurm scripts,
scoring with the official grader, the pilot checks, the AIME24 runs and the memory benchmark.

Quick start (from this folder):

```bash
srun -c 8 --mem=32G -t 60 bash rkv_exp/setup/setup_env.sh   # env + official code in R-KV/ (add -p/-A for your cluster)
```

Then follow "How to run" in [`rkv_exp/README.md`](rkv_exp/README.md).

Not in this repository: the official code (`R-KV/`, cloned at commit
`a329f2950b5500f245b6e0471cc0f4525a91287c` by the setup script), model weights, generation outputs
(under `$RKV_ROOT`, default `/work/$USER/rkv`), generated queues and the `results/` folder.
