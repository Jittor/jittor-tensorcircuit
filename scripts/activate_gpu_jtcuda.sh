# Source this file from the jittor-tensorcircuit repository root.
if [ ! -f "../.venv/bin/activate" ]; then
    echo "Run this profile from the jittor-tensorcircuit repository root." >&2
    return 1
fi

. ../.venv/bin/activate

JTTC_CACHE_BASE="${XDG_CACHE_HOME:-$HOME/.cache}/jittor-tensorcircuit"
export JITTOR_HOME="$JTTC_CACHE_BASE/gpu-jtcuda"
export JTCUDA_VERSION=12.2
unset nvcc_path
unset conv_opt
