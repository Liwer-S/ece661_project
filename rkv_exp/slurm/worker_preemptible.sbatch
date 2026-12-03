#!/bin/bash
# Workers on a preemptible H200 partition (jobs may be preempted and requeued):
#   sbatch --array=1-3 rkv_exp/slurm/worker_preemptible.sbatch rkv_exp/queues/aime_fullkv_scav.jsonl
# Pack several workers on one H200 for small jobs:
#   sbatch --export=ALL,RKV_NPROC=4,RKV_MARGIN_H=0.15 -c 16 --mem=160G rkv_exp/slurm/worker_preemptible.sbatch rkv_exp/queues/<queue>.jsonl
# After preemption Slurm reruns this script; finished batches are kept and locks go stale after 20 min.
# Partition, account and QoS are not set here; add them for your cluster, e.g. sbatch -p <partition> -A <account> ...
#SBATCH -J rkv-preempt
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /work/%u/rkv/logs/slurm/%x-%A_%a.out
source "$SLURM_SUBMIT_DIR/rkv_exp/slurm/env.sh"
echo "restart count ${SLURM_RESTART_COUNT:-0}"
MAXH=$(worker_max_hours)
echo "job end $(squeue -h -j "$SLURM_JOB_ID" -o %e); new tasks allowed for $MAXH h"
if $PY -c "import sys; sys.exit(float('$MAXH') > 0.05)"; then echo "window too short; exiting"; exit 0; fi
N=${RKV_NPROC:-1}
if [ "$N" -le 1 ]; then
  $PY rkv_exp/worker.py --queue "$1" --max_hours "$MAXH" "${@:2}"
else
  for i in $(seq 1 "$N"); do
    $PY rkv_exp/worker.py --queue "$1" --max_hours "$MAXH" "${@:2}" \
      > "$RKV_ROOT/logs/slurm/${SLURM_JOB_NAME}-${SLURM_JOB_ID}_p${i}.log" 2>&1 &
    sleep 20   # stagger model loading
  done
  wait
fi
