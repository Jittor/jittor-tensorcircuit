"""Validate the generated capability matrix against the current sources."""

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_capability_matrix_is_complete_and_current():
    process = subprocess.run(
        [sys.executable, str(ROOT / "tools/backend_capabilities.py"), "check"],
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr

    matrix = json.loads(
        (ROOT / "docs/backend-capabilities.json").read_text(encoding="utf-8")
    )
    assert matrix["schema_version"] == 1
    assert matrix["backend"] == "jittor"
    for name, source in matrix["sources"].items():
        if name.startswith("jittor_"):
            project, file = source.split("/", 1)
            assert project == "jittor-tensorcircuit"
            assert (ROOT / file).is_file()
    assert {
        "tensornetwork_abstract",
        "tensornetwork_pytorch",
        "tensorcircuit_extended",
        "tensorcircuit_pytorch",
        "jittor_backend",
    } <= matrix["sources"].keys()

    capabilities = matrix["capabilities"]
    by_id = {item["id"]: item for item in capabilities}
    assert len(by_id) == len(capabilities) == matrix["summary"]["contract_methods"]
    assert all(item["contracts"] for item in capabilities)
    assert matrix["summary"]["pytorch_parity_gaps"] == sum(
        item["pytorch_gap"] for item in capabilities
    )
    assert matrix["summary"]["pytorch_parity_gaps"] == sum(
        matrix["summary"]["pytorch_gap_priorities"].values()
    )
    for item in capabilities:
        assert item["assessment"].keys() == set(matrix["profiles"])
        for assessment in item["assessment"].values():
            assert assessment["status"] in matrix["status_definitions"]
        for test in item.get("tests", []):
            if test.startswith("tests/"):
                assert (ROOT / test.split("::", 1)[0]).is_file(), test

    # These contracts are now implemented by internal mixins. The source
    # scanner must resolve them before looking at upstream fallback methods.
    for method in ("to_dlpack", "qr", "tensordot", "coo_sparse_matrix", "grad"):
        resolution = by_id[f"backend.{method}"]["resolution"]["jittor"]
        assert resolution["kind"] == "direct"
        assert resolution["implementation"] == "concrete"
    assert (
        by_id["backend.vvag"]["resolution"]["jittor"]["target"]
        == "vectorized_value_and_grad"
    )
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
