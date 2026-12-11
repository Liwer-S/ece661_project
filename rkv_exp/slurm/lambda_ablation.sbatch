#!/bin/bash

#SBATCH --job-name=rkv_lambda
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --array=0-9%1
#SBATCH --output=logs/ablation_%A_%a.out
#SBATCH --error=logs/ablation_%A_%a.err

set -euo pipefail

export PYTHONNOUSERSITE=1

ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
PY="${PYTHON_BIN:-python}"
RKV_DIR="${RKV_HF_DIR:-$ROOT/R-KV/HuggingFace}"

: "${MODEL_PATH:?Please set MODEL_PATH before submitting the job}"

# Experimental configuration
LAMBDA="${1:-0.1}"
SHARD=$(printf "%02d" "$SLURM_ARRAY_TASK_ID")

DATASET="$ROOT/data/shards/shard_$SHARD/math.jsonl"

OUTDIR="$ROOT/outputs/ablation/lambda_$LAMBDA"
mkdir -p "$OUTDIR"

OUTPUT="$OUTDIR/shard_$SHARD.jsonl"
PARTIAL="$OUTPUT.partial.$SLURM_JOB_ID"

# skip already completed shards
if [[ -f "$OUTPUT" ]] && [[ $(wc -l < "$OUTPUT") -eq 80 ]]; then
    echo "shard already completed."
    exit 0
fi

echo "Lambda: $LAMBDA"
echo "Shard: $SHARD"
echo "Dataset: $DATASET"
echo "Output: $OUTPUT"

REPO="$SLURM_SUBMIT_DIR"

cd "$RKV_DIR"

export PYTHONPATH="$RKV_DIR:${PYTHONPATH:-}"

nvidia-smi

time "$PY" -u "$REPO/rkv_exp/run_ablation.py" \
    --dataset_path "$DATASET" \
    --save_path "$PARTIAL" \
    --model_path "$MODEL_PATH" \
    --method rkv \
    --kv_budget 1024 \
    --mix_lambda "$LAMBDA" \
    --window_size 8 \
    --divide_method step_length \
    --divide_length 128 \
    --eval_batch_size 1 \
    --num_return_sequences 8 \
    --max_length 16384 \
    --do_sample \
    --temperature 0.6 \
    --top_p 0.95 \
    --use_chat_template \
    --seed 42

# verify that all 80 responses were generated
if [[ $(wc -l < "$PARTIAL") -ne 80 ]]; then
    echo "ERROR: incomplete output."
    exit 1
fi

mv "$PARTIAL" "$OUTPUT"
