#!/bin/bash
# HF R-KV / SnapKV generation workers for one GPU. Partition, account, gres and
# time come from the sbatch command line. NW workers share the GPU and claim
# (config, problem) items from the shared pool until it is empty or the job's
# deadline nears; a preempted job is requeued and simply rejoins the pool.
#SBATCH -J rkv-gen
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --requeue
set -uo pipefail

PROJ=${PROJ:?set PROJ to the project directory (see README)}
NW=${NW:-1}
CONFIGS=${CONFIGS:-rkv_1024,snapkv_1024,rkv_512,snapkv_512,rkv_2048,snapkv_2048,rkv_1536,snapkv_1536}
OUT_ROOT=${OUT_ROOT:-$PROJ/outputs/math500}
MARGIN_MIN=${MARGIN_MIN:-35}
MAX_ITEMS=${MAX_ITEMS:-0}

source "${CONDA_SH:?set CONDA_SH to <conda install>/etc/profile.d/conda.sh}"
conda activate base
source $PROJ/envs/rkv-venv/bin/activate   # base + transformers 4.55.4 (R-KV needs <4.56)
CACHE=${CACHE:-$PROJ/.cache}   # HF, pip and compile caches
export HF_HOME=$CACHE/hf XDG_CACHE_HOME=$CACHE/xdg PIP_CACHE_DIR=$CACHE/pip TOKENIZERS_PARALLELISM=false

left=$(squeue -h -j "$SLURM_JOB_ID" -o %L)
secs() { local t=$1 d=0; [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
         IFS=: read -r a b c <<<"$t"; [ -z "$c" ] && { c=$b; b=$a; a=0; }
         echo $(( d*86400 + 10#$a*3600 + 10#$b*60 + 10#$c )); }
DEADLINE=$(( $(date +%s) + $(secs "$left") - MARGIN_MIN*60 ))
echo "job $SLURM_JOB_ID on $(hostname) restart=${SLURM_RESTART_COUNT:-0} NW=$NW time_left=$left"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
    > "slurm_logs/gpu_${SLURM_JOB_ID}.csv" 2>&1 &
SMI=$!

PIDS=()
for w in $(seq 0 $((NW - 1))); do
    python -u "$PROJ/code/gen_worker.py" \
        --rkv_dir "$PROJ/R-KV/HuggingFace" \
        --model_path "$PROJ/models/DeepSeek-R1-Distill-Llama-8B" \
        --dataset_path "$PROJ/R-KV/HuggingFace/data/math.jsonl" \
        --out_root "$OUT_ROOT" --configs "$CONFIGS" \
        --deadline "$DEADLINE" --max_items "$MAX_ITEMS" --worker_id "$w" \
        > "slurm_logs/rkv-gen_${SLURM_JOB_ID}_w${w}.log" 2>&1 &
    PIDS+=($!)
    sleep 20   # stagger model loading
done
trap 'echo "SIGTERM: forwarding to workers"; kill -TERM "${PIDS[@]}" 2>/dev/null; wait "${PIDS[@]}"; kill $SMI; exit 143' SIGTERM
wait "${PIDS[@]}"
kill $SMI 2>/dev/null
echo "all workers exited"
