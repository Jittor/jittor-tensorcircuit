"""Pure JSON/NPZ acceptance-gate tests; never import tensor frameworks."""

import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


STATE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("saved_measurements", STATE / "summarize_measurements.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


@contextlib.contextmanager
def edited(path, change):
    original = path.read_bytes()
    value = json.loads(original)
    change(value)
    write(path, value)
    try:
        yield
    finally:
        path.write_bytes(original)


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="summary-gate-fixtures-", dir=STATE)
        cls.root = Path(cls.temporary.name)
        cls.original_state = audit.STATE
        audit.STATE = cls.root
        cls.label = "synthetic-formal"
        cls.source = dict(core="synthetic-core", core_tree="synthetic-tree", core_status="",
                          plugin="synthetic-plugin", tensorcircuit="synthetic-tc", files={"src/a.py": "hash"})
        cls.receipt = dict(exit_code=0, timeout=False, source_unchanged=True,
                           before=cls.source, after=cls.source)
        names = ["expanded", "scan-ab"] + [
            f"{cls.label}-capture-r{round_number}-n{nqubits}d{depth}"
            for round_number, configs in ((1, ((4, 2), (6, 3))), (2, ((6, 3), (4, 2))))
            for nqubits, depth in configs
        ]
        cls.sequence_path = cls.root / (cls.label + "-sequence.json")
        write(cls.sequence_path, dict(source=cls.source, final_source_unchanged=True,
                                     jobs=[dict(name=name, exit_code=0) for name in names]))
        for name in ("full-cpu-r6", "full-cuda-r3", "docs-cpu-r2", "docs-cuda-r2", cls.label + "-scan-ab"):
            write(cls.root / (name + ".json"), cls.receipt)
        cls.build_scan()
        cls.build_capture()

    @classmethod
    def tearDownClass(cls):
        audit.STATE = cls.original_state
        cls.temporary.cleanup()

    @staticmethod
    def timing(scale=1):
        values = np.linspace(0.01, 0.04, 30) * scale
        return dict(samples_s=values.tolist(), first_call_s=0.1 * scale,
                    p50_s=float(np.percentile(values, 50)), p90_s=float(np.percentile(values, 90)),
                    mean_s=float(values.mean()), max_s=float(values.max()))

    @classmethod
    def build_scan(cls):
        cls.scan_directory = cls.root / (cls.label + "-scan-ab")
        cls.scan_directory.mkdir()
        pairs = []
        for round_number in (1, 2):
            for shape in ((2, 3), (32, 4099)):
                for dtype in ("float32", "complex64"):
                    for workload in ("forward", "ad"):
                        case = f"r{round_number}-{shape[0]}x{shape[1]}-{dtype}-{workload}"
                        data = audit.scan_auditor.make_input(shape, dtype, 20261103)
                        expected = audit.scan_auditor.references(data, workload)
                        gate = audit.scan_auditor.errors(expected, expected)
                        for mode in ("native", "doubling"):
                            output = cls.scan_directory / (case + "-" + mode)
                            output.mkdir()
                            np.savez(output / "input.npz", input=data)
                            np.savez(output / "first-arrays.npz", **expected)
                            np.savez(output / "arrays.npz", **expected)
                            worker = dict(cls.timing(), accepted=True, source_stable=True, mode=mode,
                                          input_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
                                          script_sha256="script", plugin_runtime_sha256="runtime",
                                          core_source=cls.source, plugin_source=cls.source,
                                          dtype=dtype, shape=list(shape), workload=workload, device="cuda",
                                          affinity=[40], environment={}, first_gate=gate, final_gate=gate,
                                          repeat_gate=gate)
                            write(output / "result.json", worker)
                        pairs.append(dict(case=case, round=round_number, accepted=True, failures=[],
                                          invariant_mismatches=[], array_comparison=gate,
                                          native_over_doubling={key: 1.0 for key in ("p50_s", "p90_s", "mean_s", "max_s")}))
        write(cls.scan_directory / "summary.json", dict(complete=True, expected_pairs=16, pairs=pairs))
        cls.scan_worker = cls.scan_directory / "r1-2x3-float32-forward-native/result.json"

    @classmethod
    def build_capture(cls):
        cls.capture_directory = cls.root / (cls.label + "-capture-r1-n4d2")
        cls.capture_directory.mkdir()
        receipts = {}
        for mode in ("eager", "record-false", "record-true"):
            receipt = copy.deepcopy(cls.receipt)
            receipts[mode] = receipt
            write(cls.root / (cls.capture_directory.name + "-" + mode + ".json"), receipt)
            values = np.linspace(0.1, 0.4, 36, dtype=np.float32)
            values[-1] = values[0]
            gradients = np.broadcast_to(values[:, None, None, None], (36, 2, 2, 4)).copy()
            np.savez(cls.capture_directory / (mode + ".npz"), values=values, gradients=gradients)
            worker = dict(cls.timing(), core=cls.source, plugin=cls.source, tensorcircuit=cls.source,
                          device="cuda", input_sha256="input", affinity=[40], refused=None,
                          stats=dict(captured=1, replayed=35, graph=35),
                          stats_before_samples=dict(captured=1, replayed=5, graph=5))
            write(cls.capture_directory / (mode + ".json"), worker)
        comparisons = {mode: audit.capture_auditor.compare(cls.capture_directory, mode, receipts)
                       for mode in ("record-false", "record-true")}
        write(cls.capture_directory / "report.json", dict(workers=receipts, comparisons=comparisons))

    def test_no_framework_imports(self):
        self.assertFalse({"jittor", "torch", "tensorcircuit"} & set(sys.modules))

    def test_complete_sequence_passes(self):
        self.assertEqual(audit.sequence_gate(self.label), self.source)

    def test_incomplete_duplicate_reordered_sequence_rejected(self):
        for change in (lambda value: value["jobs"].pop(),
                       lambda value: value["jobs"].append(value["jobs"][0]),
                       lambda value: value["jobs"].reverse()):
            with self.subTest(change=change), edited(self.sequence_path, change):
                with self.assertRaisesRegex(ValueError, "incomplete, duplicated, or out of order"):
                    audit.sequence_gate(self.label)

    def test_sequence_child_failure_rejected(self):
        with edited(self.sequence_path, lambda value: value["jobs"][0].update(exit_code=1)):
            with self.assertRaisesRegex(ValueError, "failed child"):
                audit.sequence_gate(self.label)

    def test_sequence_source_drift_or_unfinished_rejected(self):
        for change in (lambda value: value.update(final_source_unchanged=False),
                       lambda value: value.pop("final_source_unchanged")):
            with self.subTest(change=change), edited(self.sequence_path, change):
                with self.assertRaisesRegex(ValueError, "unchanged source"):
                    audit.sequence_gate(self.label)

    def test_scan_outer_failure_timeout_drift_rejected(self):
        path = self.root / (self.label + "-scan-ab.json")
        for change in (lambda value: value.update(exit_code=1),
                       lambda value: value.update(timeout=True),
                       lambda value: value.update(source_unchanged=False),
                       lambda value: value["before"].update(plugin="other-source")):
            with self.subTest(change=change), edited(path, change):
                with self.assertRaises(ValueError):
                    audit.sequence_gate(self.label)

    def test_prerequisite_source_drift_rejected(self):
        path = self.root / "full-cpu-r6.json"
        with edited(path, lambda value: value["after"].update(plugin="other-source")):
            with self.assertRaisesRegex(ValueError, "frozen sequence source"):
                audit.sequence_gate(self.label)

    def test_main_rejects_before_loading_results(self):
        with edited(self.sequence_path, lambda value: value.update(final_source_unchanged=False)):
            with patch.object(sys, "argv", ["summarize_measurements.py", "--label", self.label]):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(audit.main(), 1)
        result = audit.read(self.root / (self.label + "-measurements.json"))
        self.assertFalse(result["accepted"])
        self.assertEqual(result["expanded"], [])
        self.assertEqual(result["scan_ab"], [])
        self.assertEqual(result["capture_ab"], [])
        self.assertIn("unchanged source", result["issues"][0])

    def test_stats_pass_and_reject_invalid_samples(self):
        self.assertEqual(audit.stats(self.timing())["mean_s"], self.timing()["mean_s"])
        for change in (lambda value: value["samples_s"].pop(),
                       lambda value: value["samples_s"].__setitem__(0, float("nan")),
                       lambda value: value["samples_s"].__setitem__(0, 0),
                       lambda value: value.update(p90_s=1),
                       lambda value: value.update(mean_s=1),
                       lambda value: value.update(first_call_s=float("inf"))):
            worker = self.timing()
            change(worker)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.stats(worker)

    def test_scan_all_cases_pass(self):
        pairs = audit.scan_audit(self.scan_directory)
        self.assertEqual(len(pairs), 16)
        self.assertIn("recomputed_statistics", pairs[0])

    def test_scan_stale_array_pass_flag_rejected(self):
        path = self.scan_worker.parent / "arrays.npz"
        original = path.read_bytes()
        try:
            value = audit.arrays(path)
            value["value"][0, 0] += 1
            np.savez(path, **value)
            with self.assertRaisesRegex(ValueError, "saved-array audit rejected"):
                audit.scan_audit(self.scan_directory)
        finally:
            path.write_bytes(original)

    def test_scan_input_hash_mismatch_rejected(self):
        with edited(self.scan_worker, lambda value: value.update(input_sha256="wrong")):
            with self.assertRaisesRegex(ValueError, "input hash mismatch"):
                audit.scan_audit(self.scan_directory)

    def test_scan_sample_and_ratio_changes_rejected(self):
        with edited(self.scan_worker, lambda value: value["samples_s"].pop()):
            with self.assertRaisesRegex(ValueError, "30 timing samples"):
                audit.scan_audit(self.scan_directory)
        path = self.scan_directory / "summary.json"
        with edited(path, lambda value: value["pairs"][0]["native_over_doubling"].update(p50_s=0.5)):
            with self.assertRaisesRegex(ValueError, "timing ratios changed"):
                audit.scan_audit(self.scan_directory)

    def test_capture_arrays_and_statistics_pass(self):
        report = audit.capture_audit(self.capture_directory, self.source)
        self.assertEqual(set(report["recomputed_statistics"]), {"eager", "record-false", "record-true"})
        self.assertEqual(report["comparisons"]["record-true"]["recomputed_ratios"]["mean_s"], 1)
        for comparison in report["comparisons"].values():
            self.assertEqual(comparison["timed_samples"], 30)
            self.assertEqual(comparison["replayed_samples"], 30)

    def test_capture_stale_array_pass_flag_rejected(self):
        path = self.capture_directory / "record-true.npz"
        original = path.read_bytes()
        try:
            value = audit.arrays(path)
            value["gradients"][10, 0, 0, 0] += 1
            np.savez(path, **value)
            with self.assertRaisesRegex(ValueError, "saved-array comparison changed"):
                audit.capture_audit(self.capture_directory, self.source)
        finally:
            path.write_bytes(original)

    def test_capture_receipt_stats_and_replay_rejected(self):
        path = self.root / (self.capture_directory.name + "-record-true.json")
        with edited(path, lambda value: value.update(timeout=True)):
            with self.assertRaisesRegex(ValueError, "receipt differs"):
                audit.capture_audit(self.capture_directory, self.source)
        path = self.capture_directory / "record-true.json"
        for change in (lambda value: value["samples_s"].pop(),
                       lambda value: value["stats"].update(replayed=34)):
            with self.subTest(change=change), edited(path, change):
                with self.assertRaises(ValueError):
                    audit.capture_audit(self.capture_directory, self.source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
