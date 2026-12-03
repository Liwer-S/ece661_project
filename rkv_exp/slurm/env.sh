# Common environment for all R-KV jobs (sourced by the sbatch scripts).
# Submit jobs from the repository root (the folder that contains rkv_exp/ and R-KV/).
# Override any of these by exporting them before sbatch (sbatch passes the environment through).
export PROJ=${RKV_PROJ:-${SLURM_SUBMIT_DIR:-$(pwd)}}
export PY=${RKV_PY:-/work/$USER/envs/rkv/bin/python}
export RKV_ROOT=${RKV_ROOT:-/work/$USER/rkv}
export HF_HUB_OFFLINE=1   # download the model once beforehand (see README)
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less fragmentation near the 32 GB limit
[ -d "$PROJ/rkv_exp" ] || { echo "PROJ=$PROJ has no rkv_exp/; submit from the repository root or set RKV_PROJ"; exit 1; }
mkdir -p "$RKV_ROOT/logs/slurm"
cd "$PROJ"
echo "host $(hostname)  job ${SLURM_JOB_ID:-}  array ${SLURM_ARRAY_TASK_ID:-}  $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

# Hours this job may still start new tasks: time to the job's end (Slurm may have shortened it
# with --time-min to fit before a maintenance reservation) minus RKV_MARGIN_H, the longest task
# we expect (AIME 32 samples ~65 min; set RKV_MARGIN_H=0.15 for MATH queues).
worker_max_hours() {
  local end
  end=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)
  $PY - "$end" "${RKV_MARGIN_H:-1.2}" <<'PYEOF'
import datetime, sys
try:
    left = (datetime.datetime.fromisoformat(sys.argv[1]) - datetime.datetime.now()).total_seconds() / 3600
except ValueError:
    left = 1e6
print(f"{left - float(sys.argv[2]):.2f}")
PYEOF
}
