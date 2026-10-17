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
    assert matrix["sources"] == {
        "jittor_backend": "jittor-tensorcircuit/src/jittor_tensorcircuit/backend.py",
        "tensorcircuit_extended": (
            "tensorcircuit-ng/tensorcircuit/backends/abstract_backend.py"
        ),
        "tensorcircuit_pytorch": (
            "tensorcircuit-ng/tensorcircuit/backends/pytorch_backend.py"
        ),
        "tensornetwork_abstract": (
            "tensornetwork-ng/tensornetwork/backends/abstract_backend.py"
        ),
        "tensornetwork_pytorch": (
            "tensornetwork-ng/tensornetwork/backends/pytorch/pytorch_backend.py"
        ),
    }
    capabilities = matrix["capabilities"]
    assert "063531e5" in matrix["assessment_baseline"]
    assert "historical" in matrix["verification_notes"]
    assert "316e1fe79" in matrix["verification_notes"]
    assert "scoped revisions" in matrix["verification_notes"]
    assert "b6e54ee" in matrix["assessment_baseline"]
    assert (
        "0a7bb9e3cc1966d3194d1ac9ca2da6c5c4e11ccef511c694ada2e674cd37872a"
        in matrix["assessment_baseline"]
    )
    assert "927-case" in matrix["assessment_baseline"]
    assert (
        "878 previous cases, including 786 beta cases" in matrix["assessment_baseline"]
    )
    assert "919 passed" in matrix["verification_notes"]
    assert "926 passed" in matrix["verification_notes"]
    assert "All 49 added cases pass" in matrix["verification_notes"]
    assert "skip/xfail boundaries are unchanged" in matrix["verification_notes"]
    assert "source regressions, not revalidation" in matrix["verification_notes"]
    assert "releases/0.1.0b1.md" in matrix["verification_notes"]
    by_id = {item["id"]: item for item in capabilities}
    for profile in ("cpu-complex64-eager", "cuda-complex64-eager"):
        for method in ("mod", "floor_divide"):
            assert (
                by_id[f"backend.{method}"]["assessment"][profile]["status"] == "partial"
            )
        for method in ("floor", "clip"):
            assert (
                by_id[f"backend.{method}"]["assessment"][profile]["status"]
                == "verified-pass"
            )
    for profile in ("cpu-complex128-eager", "cuda-complex128-eager"):
        constraint = matrix["profile_constraints"][profile]
        assert "Native complex128 is registered" in constraint
        assert "unregistered" not in constraint
        assert "pending" in constraint
        assert "merged operand-cast fix" in constraint
        assert "development-plan.md" in constraint
        assert "higher-order AD" in constraint
    assert len(capabilities) == matrix["summary"]["contract_methods"]
    assert len({item["id"] for item in capabilities}) == len(capabilities)
    assert all(item["contracts"] for item in capabilities)
    assert matrix["summary"]["pytorch_parity_gaps"] == sum(
        matrix["summary"]["pytorch_gap_priorities"].values()
    )
