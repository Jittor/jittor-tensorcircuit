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
    assert "historical" in matrix["verification_notes"]
    for profile in ("cpu-complex128-eager", "cuda-complex128-eager"):
        assert "unregistered" in matrix["profile_constraints"][profile]
    assert len(capabilities) == matrix["summary"]["contract_methods"]
    assert len({item["id"] for item in capabilities}) == len(capabilities)
    assert all(item["contracts"] for item in capabilities)
    assert matrix["summary"]["pytorch_parity_gaps"] == sum(
        matrix["summary"]["pytorch_gap_priorities"].values()
    )
