#!/bin/bash
# Parts of experiment E (80 GB cap) on a preemptible H200 partition:
#   sbatch --array=1-16 rkv_exp/slurm/memory_preemptible.sbatch
# Partition, account and QoS are not set here; add them for your cluster, e.g. sbatch -p <partition> -A <account> ...
#SBATCH -J rkv-mem
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /work/%u/rkv/logs/slurm/%x-%A_%a.out
bash "$SLURM_SUBMIT_DIR/rkv_exp/slurm/memory_h200_part.sh" "$SLURM_ARRAY_TASK_ID" 80
