"""Consistency checks for the generated backend capability matrix."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_capability_matrix_is_complete_and_current():
    process = subprocess.run(
        [sys.executable, str(ROOT / "tools/backend_capabilities.py"), "check"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr

    matrix = json.loads(
        (ROOT / "docs/backend-capabilities.json").read_text(encoding="utf-8")
    )
    capabilities = matrix["capabilities"]
    assert "063531e5" in matrix["assessment_baseline"]
    assert "34441610" in matrix["assessment_baseline"]
    assert "659e6a47" in matrix["assessment_baseline"]
    assert "historical" in matrix["verification_notes"]
    assert "34441610" in matrix["verification_notes"]
    assert "659e6a47" in matrix["verification_notes"]
    assert "scoped revisions" in matrix["verification_notes"]
    by_id = {item["id"]: item for item in capabilities}
    for profile in ("cpu-complex64-eager", "cuda-complex64-eager"):
        for method in ("floor", "clip", "mod", "floor_divide", "norm", "tile"):
            assert (
                by_id[f"backend.{method}"]["assessment"][profile]["status"]
                == "verified-pass"
            )
    for profile in ("cpu-complex128-eager", "cuda-complex128-eager"):
        constraint = matrix["profile_constraints"][profile]
        assert "Native complex128 is registered" in constraint
        assert "unregistered" not in constraint
        assert "pending" in constraint
        assert "local operand-cast fix" not in constraint
        assert "development-plan.md" in constraint
        assert "higher-order AD" in constraint
    assert len(capabilities) == matrix["summary"]["contract_methods"]
    assert len({item["id"] for item in capabilities}) == len(capabilities)
    assert all(item["contracts"] for item in capabilities)
    assert matrix["summary"]["pytorch_parity_gaps"] == sum(
        matrix["summary"]["pytorch_gap_priorities"].values()
    )
