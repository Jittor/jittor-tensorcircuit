# Source this file from the jittor-tensorcircuit repository root.
if [ ! -f "../.venv/bin/activate" ]; then
    echo "Run this profile from the jittor-tensorcircuit repository root." >&2
    return 1
fi

. ../.venv/bin/activate

# Reuse a provisioned toolkit; Jittor 2.0 does not download CUDA on import.
JTTC_CUDA_ROOT="${JTTC_CUDA_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit/gpu-jtcuda/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux}"
if [ ! -x "$JTTC_CUDA_ROOT/bin/nvcc" ]; then
    echo "Set JTTC_CUDA_ROOT to a provisioned CUDA/cuDNN toolkit." >&2
    return 1
fi
JTTC_CACHE_BASE="${JTTC_CACHE_BASE:-${JITTOR_LAB_ROOT:-$(cd .. && pwd)/jittor-lab}/_state/tensorcircuit-refactor-2.0}"
export JITTOR_HOME="$JTTC_CACHE_BASE/cuda"
export JT_BUILD_NVCC_PATH="$JTTC_CUDA_ROOT/bin/nvcc"
unset nvcc_path
# CuPy callbacks and Jittor must resolve libraries from the same toolkit.
# In particular, a newer system cuSOLVER cannot use an older loaded cuBLAS.
export CUDA_PATH="$JTTC_CUDA_ROOT"
export LD_LIBRARY_PATH="$JTTC_CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset JTCUDA_VERSION
unset conv_opt JT_BUILD_CONV_OPT
