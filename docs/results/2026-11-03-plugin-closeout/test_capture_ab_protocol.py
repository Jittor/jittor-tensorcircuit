"""Framework-free gates for the local capture/eager experiment."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("capture_ab_under_test", Path(__file__).with_name("capture_ab.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def reports(directory):
    metadata = dict(core={"tree": "core"}, plugin={"source": "candidate"},
                    tensorcircuit={"revision": "tc"}, device="cuda", input_sha256="input", affinity=[40],
                    p50_s=2, p90_s=3, samples_s=[2, 2], stats={"captured": 1, "replayed": 6, "graph": 5},
                    stats_before_samples={"captured": 1, "replayed": 4, "graph": 3}, refused=None)
    for mode in ("eager", "record-true"):
        (directory / (mode + ".json")).write_text(json.dumps(metadata))
        np.savez(directory / (mode + ".npz"), values=np.asarray([1, 2, 1], np.float32), gradients=np.ones((3, 2), np.float32))
    receipts = {mode: dict(exit_code=0, timeout=False, source_unchanged=True) for mode in ("eager", "record-true")}
    return metadata, receipts


@pytest.mark.parametrize("failure", [None, "output", "missing-capture", "fallback", "source", "worker", "metadata"])
def test_capture_ratio_requires_complete_correct_replay(tmp_path, failure):
    metadata, receipts = reports(tmp_path)
    if failure == "output":
        np.savez(tmp_path / "record-true.npz", values=np.asarray([1, 9, 1], np.float32), gradients=np.ones((3, 2), np.float32))
    if failure == "missing-capture":
        metadata["stats"]["captured"] = 0
    if failure == "fallback":
        metadata["stats"]["replayed"] = 5
    if failure == "source":
        receipts["record-true"]["source_unchanged"] = False
    if failure == "worker":
        receipts["record-true"]["exit_code"] = 1
    if failure == "metadata":
        metadata["core"] = {"tree": "other"}
    (tmp_path / "record-true.json").write_text(json.dumps(metadata))
    result = module.compare(tmp_path, "record-true", receipts)
    assert (result["status"] == "passed") == (failure is None)
    assert ("p50_capture_over_eager" in result) == (failure is None)


def test_zero_graph_count_is_only_executor_replay(tmp_path):
    metadata, receipts = reports(tmp_path)
    metadata["stats"]["graph"] = metadata["stats_before_samples"]["graph"] = 0
    (tmp_path / "record-true.json").write_text(json.dumps(metadata))
    result = module.compare(tmp_path, "record-true", receipts)
    assert result["status"] == "passed"
    assert result["graph_samples"] == 0
    assert result["execution"] == "executor replay (not an all-CUDA-graph timing)"
