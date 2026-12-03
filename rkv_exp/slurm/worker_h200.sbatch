#!/bin/bash
# One worker on one H200 (non-preemptible partition):
#   sbatch rkv_exp/slurm/worker_h200.sbatch rkv_exp/queues/aime_fullkv.jsonl
# Partition, account and QoS are not set here; add them for your cluster, e.g. sbatch -p <partition> -A <account> ...
#SBATCH -J rkv-h200
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 7:30:00
#SBATCH -o /work/%u/rkv/logs/slurm/%x-%A_%a.out
source "$SLURM_SUBMIT_DIR/rkv_exp/slurm/env.sh"
MAXH=$(worker_max_hours)
echo "job end $(squeue -h -j "$SLURM_JOB_ID" -o %e); new tasks allowed for $MAXH h"
if $PY -c "import sys; sys.exit(float('$MAXH') > 0.05)"; then echo "window too short; exiting"; exit 0; fi
$PY rkv_exp/worker.py --queue "$1" --max_hours "$MAXH" "${@:2}"
