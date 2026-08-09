#!/bin/sh
# Run this script from the jittor-tensorcircuit repository root.
if [ ! -f "tools/torch-reference/pyproject.toml" ]; then
    echo "Run this script from the jittor-tensorcircuit repository root." >&2
    exit 1
fi

JTTC_CACHE_BASE="${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit"
JTTC_TORCH_ENV="$JTTC_CACHE_BASE/torch-reference"
UV_PROJECT_ENVIRONMENT="$JTTC_TORCH_ENV" uv sync \
    --project tools/torch-reference \
    --python 3.11.13 \
    --frozen

echo "PyTorch reference Python: $JTTC_TORCH_ENV/bin/python"
