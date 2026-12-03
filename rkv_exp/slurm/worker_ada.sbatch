#!/bin/bash
# One worker = one RTX 5000 Ada (32 GB). Start N workers on a queue with an array:
#   sbatch --array=1-16%4 --time-min=1:30:00 rkv_exp/slurm/worker_ada.sbatch rkv_exp/queues/aime_main.jsonl
# --time-min lets Slurm shrink the 5-day limit to fit before a maintenance reservation; the worker
# then stops claiming tasks RKV_MARGIN_H before the end, and the next array task (throttled by %4)
# carries on when a card is free again.
# Partition, account and QoS are not set here; add them for your cluster, e.g. sbatch -p <partition> -A <account> ...
#SBATCH -J rkv-ada
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 5-00:00:00
#SBATCH -o /work/%u/rkv/logs/slurm/%x-%A_%a.out
source "$SLURM_SUBMIT_DIR/rkv_exp/slurm/env.sh"
MAXH=$(worker_max_hours)
echo "job end $(squeue -h -j "$SLURM_JOB_ID" -o %e); new tasks allowed for $MAXH h"
if $PY -c "import sys; sys.exit(float('$MAXH') > 0.05)"; then echo "window too short; exiting"; exit 0; fi
$PY rkv_exp/worker.py --queue "$1" --max_hours "$MAXH" "${@:2}"
