# Source from the repository root after selecting an idle NPU.
if [ ! -r "${JTTC_CANN_ROOT:-/usr/local/Ascend/ascend-toolkit}/set_env.sh" ]; then
    echo "Set JTTC_CANN_ROOT to the CANN toolkit directory containing set_env.sh." >&2
    return 1
fi
. "${JTTC_CANN_ROOT:-/usr/local/Ascend/ascend-toolkit}/set_env.sh" || return 1

if [ -z "${VIRTUAL_ENV:-}" ]; then
    if [ ! -f ".venv/bin/activate" ]; then
        echo "Activate a virtual environment or create .venv in the repository root." >&2
        return 1
    fi
    . ./.venv/bin/activate || return 1
fi

export JITTOR_HOME="${JTTC_CACHE_BASE:-${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit}/acl"
export JT_BUILD_NVCC_PATH=""
unset nvcc_path CUDA_PATH JTCUDA_VERSION use_cuda
unset conv_opt JT_BUILD_CONV_OPT
export use_acl=1 JT_USE_ACL=1
