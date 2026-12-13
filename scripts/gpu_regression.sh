#!/usr/bin/env bash
# Run after activating a CUDA environment with the project's dev dependencies.
# From the repository root: source scripts/activate_gpu.sh && bash scripts/gpu_regression.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python scripts/gpu_smoke.py
python -m pytest -q --jittor-device=cuda \
    tests/unit/test_capture_step.py \
    tests/unit/test_qr_fastpath.py \
    tests/integration/test_mps_qr_regression.py \
    tests/unit/test_chunked_vvag.py \
    tests/unit/test_pauli_cache.py
