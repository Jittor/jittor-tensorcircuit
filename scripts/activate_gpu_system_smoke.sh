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

JTTC_CACHE_BASE="${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit"
export JITTOR_HOME="$JTTC_CACHE_BASE/gpu-system-smoke"
export nvcc_path="$JTTC_NVCC_PATH"
export conv_opt=1
unset JTCUDA_VERSION
