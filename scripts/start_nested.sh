#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
base="$PWD/results-nested-cv"
mkdir -p "$base"/{logs,cache,tmp,home,torch,mpl}
export PYTHONPATH="$PWD/.deps" PYTHONHASHSEED=0 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export HOME="$base/home" TMPDIR="$base/tmp" TMP="$base/tmp" TEMP="$base/tmp"
export XDG_CACHE_HOME="$base/cache" TORCH_HOME="$base/torch" MPLCONFIGDIR="$base/mpl"
export CUDA_CACHE_PATH="$base/cache/cuda" TRITON_CACHE_DIR="$base/cache/triton" TORCHINDUCTOR_CACHE_DIR="$base/cache/inductor"
export CUDA_VISIBLE_DEVICES=""
export NESTED_GPUS="${NESTED_GPUS-0}"
if [ "$1" = start ]; then
    exec 9>"$base/launch.lock"
    flock -n 9 || exit 3
    echo $$ >"$base/pid"
fi
exec python3 -u scripts/nested_cv.py "$@"
