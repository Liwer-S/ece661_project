#!/bin/bash
# Hourly copy of generation outputs, memory results and scores from $RKV_ROOT (scratch) to a
# backed-up directory. Never deletes anything at the destination.
# Partition, account and QoS are not set here; add them for your cluster, e.g. sbatch -p <partition> -A <account> ...
#SBATCH -J rkv-backup
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 5-00:00:00
#SBATCH -o /work/%u/rkv/logs/slurm/%x-%j.out
#   RKV_BACKUP=<backup directory> sbatch rkv_exp/slurm/backup_outputs.sbatch
SRC=${RKV_ROOT:-/work/$USER/rkv}
DST=${RKV_BACKUP:?set RKV_BACKUP to a directory on group storage}
mkdir -p "$DST"
while true; do
  rsync -a "$SRC/outputs" "$SRC/memory" "$SRC/scores" "$DST"/
  echo "$(date '+%m-%d %H:%M') synced $(du -sh "$DST" | cut -f1)"
  sleep 3600
done
