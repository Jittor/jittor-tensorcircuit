# Source this file from the jittor-tensorcircuit repository root.
if [ ! -f "../.venv/bin/activate" ]; then
    echo "Run this profile from the jittor-tensorcircuit repository root." >&2
    return 1
fi

. ../.venv/bin/activate

JTTC_CACHE_BASE="${JTTC_CACHE_BASE:-${JITTOR_LAB_ROOT:-$(cd .. && pwd)/jittor-lab}/_state/tensorcircuit-refactor-2.0}"
export JITTOR_HOME="$JTTC_CACHE_BASE/cpu"
export nvcc_path=""
unset JTCUDA_VERSION
unset conv_opt
