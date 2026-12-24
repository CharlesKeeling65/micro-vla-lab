# shellcheck shell=bash
# 在 bash 中 source ./env.sh，所有改动只在当前终端内生效。
export MICRO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="$MICRO_ROOT/.uv-cache"
export LIBERO_CONFIG_PATH="$MICRO_ROOT/.local/libero"
export PYTHONPATH="$MICRO_ROOT:$MICRO_ROOT/vendor/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="$MICRO_ROOT/.local/numba"
export MPLCONFIGDIR="$MICRO_ROOT/.local/mpl"
export XDG_CACHE_HOME="$MICRO_ROOT/.local/cache"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM=false
if [ -e "$MICRO_ROOT/.venv/bin/activate" ]; then source "$MICRO_ROOT/.venv/bin/activate"; fi
