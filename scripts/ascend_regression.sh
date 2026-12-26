#!/usr/bin/env bash
# From the repository root: source scripts/activate_ascend.sh && bash scripts/ascend_regression.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python scripts/acl_smoke.py --device acl
python -m pytest -q --jittor-device=acl tests/
