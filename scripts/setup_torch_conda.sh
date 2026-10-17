#!/bin/sh
# Create the PyTorch reference as a conda environment instead of a uv project.
# Run this script from the jittor-tensorcircuit repository root. The versions
# come from tools/torch-reference/uv.lock, so both setups stay identical.
#
# JTTC_TORCH_VARIANT=cu121 installs the same torch release built for CUDA 12.1,
# for performance runs; the default cpu build is the differential reference.
# JTTC_TORCH_EXTRA_PACKAGES adds packages that are not part of the reference.
set -e
if [ ! -f "tools/torch-reference/uv.lock" ]; then
    echo "Run this script from the jittor-tensorcircuit repository root." >&2
    exit 1
fi

JTTC_TORCH_CONDA_ENV="${JTTC_TORCH_CONDA_ENV:-torch_tensorcircuit}"
JTTC_TORCH_VARIANT="${JTTC_TORCH_VARIANT:-cpu}"
JTTC_TORCH_EXTRA_PACKAGES="${JTTC_TORCH_EXTRA_PACKAGES:-}"
JTTC_TC_SOURCE="${JTTC_TC_SOURCE:-$(cd .. && pwd)/tensorcircuit-ng}"
if [ ! -f "$JTTC_TC_SOURCE/pyproject.toml" ]; then
    echo "Set JTTC_TC_SOURCE to a TensorCircuit-NG checkout." >&2
    exit 1
fi

conda create -y -q -n "$JTTC_TORCH_CONDA_ENV" python=3.11.13
python_bin="$(conda run -n "$JTTC_TORCH_CONDA_ENV" python -c 'import sys; print(sys.executable)')"

constraints="$(mktemp "${TMPDIR:-/tmp}/torch-reference-constraints.XXXXXX")"
trap 'rm -f "$constraints"' EXIT
"$python_bin" - tools/torch-reference/uv.lock "$JTTC_TORCH_VARIANT" > "$constraints" <<'EOF'
import sys
import tomllib

with open(sys.argv[1], "rb") as lock:
    packages = tomllib.load(lock)["package"]
for package in packages:
    if "registry" not in package.get("source", {}):
        continue
    if package["name"] == "torch":
        # The lock lists both torch builds; keep its release, pick the build.
        if "+cpu" not in package["version"]:
            continue
        release = package["version"].split("+", 1)[0]
        print(f"torch=={release}+{sys.argv[2]}")
        continue
    print(f"{package['name']}=={package['version']}")
EOF

"$python_bin" -m pip install -q -c "$constraints" \
    --extra-index-url "https://download.pytorch.org/whl/$JTTC_TORCH_VARIANT" \
    torch numpy scipy networkx tensornetwork-ng sympy $JTTC_TORCH_EXTRA_PACKAGES
"$python_bin" -m pip install -q -c "$constraints" --no-build-isolation \
    -e "$JTTC_TC_SOURCE"

echo "PyTorch reference Python: $python_bin"
echo "export JTTC_TORCH_PYTHON=$python_bin"
