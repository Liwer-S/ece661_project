#!/bin/bash
# FullKV MATH-500 baseline with stock vLLM. Resumable; requeued on preemption.
#SBATCH -J rkv-fullkv
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --requeue
set -uo pipefail

PROJ=${PROJ:?set PROJ to the project directory (see README)}
source "${CONDA_SH:?set CONDA_SH to <conda install>/etc/profile.d/conda.sh}"
conda activate base   # vllm 0.19
CACHE=${CACHE:-$PROJ/.cache}   # HF, pip and compile caches
export HF_HOME=$CACHE/hf XDG_CACHE_HOME=$CACHE/xdg VLLM_CACHE_ROOT=$CACHE/xdg/vllm TORCHINDUCTOR_CACHE_DIR=$CACHE/xdg/inductor TRITON_CACHE_DIR=$CACHE/xdg/triton TOKENIZERS_PARALLELISM=false

echo "job $SLURM_JOB_ID on $(hostname) restart=${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 \
    > "slurm_logs/gpu_${SLURM_JOB_ID}.csv" 2>&1 &
SMI=$!

python -u "$PROJ/code/gen_fullkv_vllm.py" \
    --model_path "$PROJ/models/DeepSeek-R1-Distill-Llama-8B" \
    --dataset_path "$PROJ/R-KV/HuggingFace/data/math.jsonl" \
    --out_root "$PROJ/outputs/math500" ${EXTRA:-} &
PID=$!
trap 'echo "SIGTERM: forwarding"; kill -TERM $PID; wait $PID; kill $SMI; exit 143' SIGTERM
wait $PID
rc=$?
kill $SMI 2>/dev/null
exit $rc
