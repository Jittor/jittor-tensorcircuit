# Reuse a provisioned toolkit; source from the repository root to use its .venv.
if [ -z "${JTTC_CUDA_ROOT:-}" ] || [ ! -x "$JTTC_CUDA_ROOT/bin/nvcc" ]; then
    echo "Set JTTC_CUDA_ROOT to a provisioned CUDA/cuDNN toolkit." >&2
    return 1
fi

if [ -z "${VIRTUAL_ENV:-}" ]; then
    if [ ! -f ".venv/bin/activate" ]; then
        echo "Activate a virtual environment or create .venv in the repository root." >&2
        return 1
    fi
    . ./.venv/bin/activate || return 1
fi

export JITTOR_HOME="${JTTC_CACHE_BASE:-${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit}/cuda"
export JT_BUILD_NVCC_PATH="$JTTC_CUDA_ROOT/bin/nvcc"
unset nvcc_path
# CuPy callbacks and Jittor must resolve libraries from the same toolkit.
# In particular, a newer system cuSOLVER cannot use an older loaded cuBLAS.
export CUDA_PATH="$JTTC_CUDA_ROOT"
export LD_LIBRARY_PATH="$JTTC_CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset JTCUDA_VERSION
unset conv_opt JT_BUILD_CONV_OPT
