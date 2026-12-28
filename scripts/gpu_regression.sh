#!/usr/bin/env bash
# Run after activating a CUDA environment with the project's dev dependencies.
# From the repository root: source scripts/activate_gpu.sh && bash scripts/gpu_regression.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python scripts/gpu_smoke.py
python -m pytest -q --jittor-device=cuda \
    tests/unit/test_perf_branch_compat.py \
    tests/unit/test_capture_step.py \
    tests/unit/test_dm_sampling.py \
    tests/unit/test_measure_sample.py \
    tests/unit/test_tensordot_cuda_plan.py \
    tests/unit/test_tensordot_contracts.py \
    tests/unit/test_tensordot_edges.py \
    tests/unit/test_memory_efficient_grad.py \
    tests/unit/test_qr_fastpath.py \
    tests/unit/test_linearize_grad.py \
    tests/unit/test_tfim_sweep.py \
    tests/integration/test_mps_qr_regression.py \
    tests/unit/test_chunked_vvag.py \
    tests/unit/test_pauli_cache.py \
    tests/unit/test_pauli_weights.py \
    tests/unit/test_auto_pauli.py \
    tests/unit/test_pauli_expectation.py

# Large state vectors require a dedicated device. Keep the default suite small.
if [[ "${JTTC_LARGE_VQE:-0}" == "1" ]]; then
    python scripts/gpu_benchmark.py memory --qubits 24 --max-peak-gib 20
    python scripts/gpu_benchmark.py memory --qubits 26 --reference-group-size 6
    python scripts/gpu_benchmark.py fusion --qubits 24 --max-peak-gib 20 --check-hvp
    python scripts/gpu_benchmark.py fusion --qubits 26 --reference-group-size 6 --max-peak-gib 80 --check-hvp
fi
