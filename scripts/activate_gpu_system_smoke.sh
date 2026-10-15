# Source this file from the jittor-tensorcircuit repository root.
if [ ! -f "../.venv/bin/activate" ]; then
    echo "Run this profile from the jittor-tensorcircuit repository root." >&2
    return 1
fi

. ../.venv/bin/activate

JTTC_NVCC_PATH="${JTTC_NVCC_PATH:-$(command -v nvcc)}"
if [ -z "$JTTC_NVCC_PATH" ]; then
    echo "nvcc was not found." >&2
    return 1
fi

JTTC_CACHE_BASE="${JTTC_CACHE_BASE:-${JITTOR_LAB_ROOT:-$(cd .. && pwd)/jittor-lab}/_state/tensorcircuit-refactor-2.0}"
export JITTOR_HOME="$JTTC_CACHE_BASE/gpu-system-smoke"
export JT_BUILD_NVCC_PATH="$JTTC_NVCC_PATH"
export JT_BUILD_CONV_OPT=1
unset nvcc_path conv_opt
unset JTCUDA_VERSION
