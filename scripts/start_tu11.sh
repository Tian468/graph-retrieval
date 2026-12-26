#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/.deps"
export TMPDIR="$PWD/results-tu11/tmp" TORCH_HOME="$PWD/results-tu11/torch" XDG_CACHE_HOME="$PWD/results-tu11/cache" MPLCONFIGDIR="$PWD/results-tu11/mpl" CUDA_CACHE_PATH="$PWD/results-tu11/cuda" TRITON_CACHE_DIR="$PWD/results-tu11/triton"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
exec 9>results-tu11/launch.lock
flock -n 9 || exit 3
echo $$ >results-tu11/pid
exec python3 -u scripts/tu11.py "$@"

