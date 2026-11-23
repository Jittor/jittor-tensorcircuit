#!/bin/sh
set -eu

repository=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
JTTC_TORCH_ENV="${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit/torch-reference"
UV_PROJECT_ENVIRONMENT="$JTTC_TORCH_ENV" uv sync \
    --project "$repository/tools/torch-reference" \
    --locked

echo "PyTorch reference Python: $JTTC_TORCH_ENV/bin/python"
