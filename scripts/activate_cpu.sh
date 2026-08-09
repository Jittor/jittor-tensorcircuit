# Source this file from the jittor-tensorcircuit repository root.
if [ ! -f "../.venv/bin/activate" ]; then
    echo "Run this profile from the jittor-tensorcircuit repository root." >&2
    return 1
fi

. ../.venv/bin/activate

JTTC_CACHE_BASE="${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit"
export JITTOR_HOME="$JTTC_CACHE_BASE/cpu"
export nvcc_path=""
unset JTCUDA_VERSION
unset conv_opt
