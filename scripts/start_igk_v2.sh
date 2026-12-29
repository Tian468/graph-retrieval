#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/.deps"
export TMPDIR="$PWD/results-igk-v2/tmp" TORCH_HOME="$PWD/results-igk-v2/torch" XDG_CACHE_HOME="$PWD/results-igk-v2/cache" MPLCONFIGDIR="$PWD/results-igk-v2/mpl" CUDA_CACHE_PATH="$PWD/results-igk-v2/cuda" TRITON_CACHE_DIR="$PWD/results-igk-v2/triton"
mkdir -p results-igk-v2/logs "$TMPDIR" "$CUDA_CACHE_PATH"
exec 9>results-igk-v2/launch.lock
flock -n 9 || exit 3
echo $$ >results-igk-v2/pid
exec python3 -u scripts/igk_v2.py "$@"

