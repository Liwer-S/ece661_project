#!/bin/bash
# Experiment E on one H200, capped at 80 GB:  sbatch rkv_exp/slurm/memory_h200.sbatch
# On a 32 GB GPU (cap 30 GB):                   sbatch -c 4 rkv_exp/slurm/memory_h200.sbatch 30
# Partition, account and QoS are not set here; add them for your cluster, e.g. sbatch -p <partition> -A <account> ...
#SBATCH -J rkv-mem
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 10:00:00
#SBATCH -o /work/%u/rkv/logs/slurm/%x-%j.out
bash "$SLURM_SUBMIT_DIR/rkv_exp/slurm/memory_suite.sh" ${1:-80}
