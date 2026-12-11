#!/bin/bash
# Kept-token visualizations (Fig 5 / Fig 7) on one RTX 5000 Ada (32 GB); arguments go to viz_kept_tokens.py.
#   sbatch rkv_exp/slurm/viz_ada.sbatch --dataset gsm8k --problem 1281 --budget 128 --seeds 0-15
# Partition, account and QoS are not set here; add them for your cluster, e.g. sbatch -p <partition> -A <account> ...
#SBATCH -J rkv-viz
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /work/%u/rkv/logs/slurm/%x-%j.out
source "$SLURM_SUBMIT_DIR/rkv_exp/slurm/env.sh"
$PY rkv_exp/viz_kept_tokens.py "$@"
