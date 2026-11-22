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
    assert "6c0b4c26" in matrix["assessment_baseline"]
    assert "accepted fixed historical P3 combination" in matrix["assessment_baseline"]
    assert "current P3 source" not in matrix["assessment_baseline"]
    assert "does not identify the current working tree" in matrix["assessment_baseline"]
    assert (
        "86cef49700c6ec88e8ae0bb62c5261a2894e656f70390ebcc1bd5d1736a2b64d"
        in matrix["assessment_baseline"]
    )
    assert "guarded equal-batch matmul" in matrix["assessment_baseline"]
    assert "shape metadata fast paths" in matrix["assessment_baseline"]
    assert (
        "CUDA-only bounded tensordot metadata planning" in matrix["assessment_baseline"]
    )
    assert "8657475f510f28a3157d1316b8132b905a081037" in matrix["assessment_baseline"]
    assert "aac8abdcf21fb2ee02d769582a3218d980f7d3f0" in matrix["assessment_baseline"]
    assert "a4d3d41a" in matrix["assessment_baseline"]
    assert "f33ef6b83" in matrix["assessment_baseline"]
    assert "TensorCircuit-NG e606e50b" in matrix["assessment_baseline"]
    assert "CuPy 13.6.0 negative-stride production" in matrix["verification_notes"]
    assert "separate real-device coverage" in matrix["verification_notes"]
    assert "retain their original source identities" in matrix["verification_notes"]
    assert "QR factor reuse" in matrix["verification_notes"]
    assert "was withdrawn" in matrix["verification_notes"]
    assert "rank synchronization" in matrix["verification_notes"]
    assert "first-order-only guard" in matrix["verification_notes"]
    assert (
        "Current candidate scoped results are recorded separately"
        in matrix["verification_notes"]
    )
    assert "not inferred from historical candidates" in matrix["verification_notes"]
    assert "do not automatically replace" in matrix["verification_notes"]
    assert "accepted fixed historical assessment" in matrix["verification_notes"]
    assert "development-plan.md#当前验收" in matrix["verification_notes"]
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
