#!/usr/bin/env bash
# Linux x86-64, CUDA 11.8 PyTorch wheels. uv manages an isolated .venv.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.uv-cache"
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/' >&2; exit 1; }
if [ ! -x .venv/bin/python ]; then
    uv venv --python 3.11.11 .venv
fi
py="$PWD/.venv/bin/python"
"$py" -c "import sys; assert sys.version_info[:2] == (3,11), 'Use a separate directory with Python 3.11'"
mkdir -p .local
# Keep the PyTorch index scoped to its two CUDA wheels. Install every locked
# dependency and verify dependency constraints afterwards.
grep -v -E '^(torch|torchvision)==' requirements.lock > .local/host-deps.txt
grep -E '^(torch|torchvision)==' requirements.lock > .local/torch-deps.txt
uv pip install --python "$py" --no-deps --index-url https://pypi.org/simple -r .local/host-deps.txt
uv pip install --python "$py" --no-deps --index-url https://download.pytorch.org/whl/cu118 -r .local/torch-deps.txt
uv pip check --python "$py"
"$py" scripts/prepare_sources.py "$@"
echo 'Next: source env.sh'
