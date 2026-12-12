#!/bin/bash
# Waits (CPU only) until every config has all 500 problem files, then scores
# with the official evaluator and writes $WORK/results/math500_summary.{csv,md}.
# Set ONCE=1 to score whatever exists right now (partial progress report).
#SBATCH -J rkv-finalize
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -uo pipefail

PROJ=${PROJ:?set PROJ to the project directory (see README)}
OUT=$PROJ/outputs/math500
CONFIGS="fullkv rkv_1024 snapkv_1024 rkv_512 snapkv_512 rkv_2048 snapkv_2048 rkv_1536 snapkv_1536"
source "${CONDA_SH:?set CONDA_SH to <conda install>/etc/profile.d/conda.sh}"
conda activate base
source $PROJ/envs/rkv-venv/bin/activate
CACHE=${CACHE:-$PROJ/.cache}   # HF, pip and compile caches
export XDG_CACHE_HOME=$CACHE/xdg HF_HOME=$CACHE/hf

if [ "${ONCE:-0}" != 1 ]; then
    while :; do
        missing=0
        for c in $CONFIGS; do
            n=$(ls "$OUT/$c" 2>/dev/null | grep -c '^[0-9]*\.jsonl$')
            missing=$(( missing + 500 - n ))
        done
        echo "$(date +%T) missing items: $missing"
        [ "$missing" -le 0 ] && break
        sleep 600
    done
fi

WORK=$PROJ/scoring/$( [ "${ONCE:-0}" = 1 ] && echo partial || echo final )
rm -rf "$WORK/merged" "$WORK/scored"
python -u $PROJ/code/score.py --out_root "$OUT" \
    --eval_dir $PROJ/R-KV/HuggingFace/evaluation --work_dir "$WORK"
