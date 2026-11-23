# Source this file from the repository root to use its .venv.
if [ -z "${VIRTUAL_ENV:-}" ]; then
    if [ ! -f ".venv/bin/activate" ]; then
        echo "Activate a virtual environment or create .venv in the repository root." >&2
        return 1
    fi
    . ./.venv/bin/activate || return 1
fi

export JITTOR_HOME="${JTTC_CACHE_BASE:-${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit}/cpu"
# Jittor 2.0 reads build settings from JT_BUILD_*; the unprefixed names are
# deprecated aliases, so clear them to keep a single source of truth.
export JT_BUILD_NVCC_PATH=""
unset nvcc_path
unset JTCUDA_VERSION
unset conv_opt JT_BUILD_CONV_OPT
