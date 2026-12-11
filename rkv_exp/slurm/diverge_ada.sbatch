#!/bin/bash
# FullKV replay of R-KV outputs (divergence tokens) on one RTX 5000 Ada.
#   sbatch rkv_exp/slurm/diverge_ada.sbatch --shard 0/8
# Partition, account and QoS are not set here; add them for your cluster, e.g. sbatch -p <partition> -A <account> ...
#SBATCH -J rkv-diverge
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /work/%u/rkv/logs/slurm/%x-%j.out
source "$SLURM_SUBMIT_DIR/rkv_exp/slurm/env.sh"
$PY rkv_exp/eviction_divergence.py "$@"
