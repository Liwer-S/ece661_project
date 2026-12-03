#!/bin/bash
# Build the R-KV environment (same versions as the one used for all runs).
# Run inside a CPU job, from the repository root:
#   srun -c 8 --mem=32G -t 60 bash rkv_exp/setup/setup_env.sh
# It also clones the official R-KV code into R-KV/ at the pinned commit if it is not there yet.
# The environment goes to /work/$USER/envs/rkv; set RKV_ENV=/some/path to put it elsewhere.
# (/work is purged 75 days after last modification; rebuild with this script if that happens.)
set -euo pipefail

ENV=${RKV_ENV:-/work/$USER/envs/rkv}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ=$(cd "$HERE/../.." && pwd)                       # project root (contains R-KV/ and rkv_exp/)
RKV_COMMIT=a329f2950b5500f245b6e0471cc0f4525a91287c
RKV_SRC="$PROJ/R-KV/HuggingFace"                      # official code, pinned commit
if [ ! -d "$PROJ/R-KV" ]; then
  git clone https://github.com/Zefan-Cai/R-KV.git "$PROJ/R-KV"
  git -C "$PROJ/R-KV" checkout "$RKV_COMMIT"
fi
[ "$(git -C "$PROJ/R-KV" rev-parse HEAD)" = "$RKV_COMMIT" ] || echo "WARNING: R-KV/ is not at commit $RKV_COMMIT"
export PIP_CACHE_DIR=/work/$USER/tmp/pip-cache
export TMPDIR=$(mktemp -d /tmp/rkvsetup.XXXXXX)
mkdir -p "$PIP_CACHE_DIR" "$(dirname "$ENV")"

# 1) Python 3.11: micromamba if available, else conda (load your cluster's conda module first)
if [ ! -x "$ENV/bin/python" ]; then
  MM=$(command -v micromamba || ls "$HOME/bin/micromamba" 2>/dev/null || true)
  if [ -n "$MM" ]; then
    export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$HOME/.local/share/mamba}
    "$MM" create -y -p "$ENV" -c conda-forge python=3.11 pip
  else
    conda create -y -p "$ENV" -c conda-forge python=3.11 pip
  fi
fi
PIP="$ENV/bin/pip"

# 2) torch 2.7.1 (CUDA 12.6 build; works on RTX 5000 Ada sm_89 and H200 sm_90)
$PIP install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126

# 3) transformers etc., exact versions
$PIP install -r "$HERE/requirements_pinned.txt"

# 4) flash-attn 2.8.3: prebuilt wheel matching torch 2.7 / cu12 / py311
ABI=$("$ENV/bin/python" -c "import torch;print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')")
WHL="flash_attn-2.8.3+cu12torch2.7cxx11abi${ABI}-cp311-cp311-linux_x86_64.whl"
$PIP install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${WHL}"

# 5) rkv package and latex2sympy from the official repo (editable installs)
$PIP install -e "$RKV_SRC" --no-deps
$PIP install -e "$RKV_SRC/evaluation/latex2sympy" --no-deps

# 6) check
"$ENV/bin/python" - <<'PYEOF'
import torch, transformers, flash_attn, rkv
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("transformers", transformers.__version__)
print("flash_attn", flash_attn.__version__)
assert transformers.__version__ == "4.55.4" and torch.__version__.startswith("2.7.1")
from latex2sympy2 import latex2sympy; print("latex2sympy ok", latex2sympy(r"\frac{1}{2}"))
print("rkv ok")
PYEOF
"$ENV/bin/pip" freeze > "$ENV/pip_freeze.txt"
echo "SETUP_DONE: $ENV  (python: $ENV/bin/python; versions in $ENV/pip_freeze.txt)"
