"""Synthetic protocol/format tests; no framework imports or actual measurements."""

import ast
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import format_measurements as formatter


def stats(scale=1):
    return {
        key: value * scale
        for key, value in {
            "p50_s": 0.002,
            "p90_s": 0.003,
            "mean_s": 0.0022,
            "max_s": 0.004,
            "first_call_s": 0.1,
        }.items()
    }


def ratios(scale):
    return dict.fromkeys(formatter.STAT_KEYS, scale)


def fixture():
    data = {
        "accepted": True,
        "issues": [],
        "expanded": [],
        "scan_ab": [],
        "capture_ab": [],
    }
    for name, group in formatter.WORKLOADS.items():
        for r in (1, 2):
            data["expanded"].append(
                {
                    "round": r,
                    "workload": name,
                    "group": group,
                    "input_sha256": "a" * 64,
                    "comparison": {
                        "status": "passed",
                        "p50_jittor_over_pytorch": 0.5,
                        "p90_jittor_over_pytorch": 0.5,
                    },
                    "jittor": stats(0.5),
                    "pytorch": stats(),
                    "ratios": ratios(0.5),
                }
            )
    for case in formatter.SCAN_CASES:
        r = int(case[1])
        data["scan_ab"].append(
            {
                "case": case,
                "round": r,
                "accepted": True,
                "failures": [],
                "invariant_mismatches": [],
                "array_comparison": {"passed": True},
                "order": ["doubling", "native"] if r == 1 else ["native", "doubling"],
                "native_over_doubling": ratios(0.5),
                "first_call_s": {"native": 0.05, "doubling": 0.1},
                "recomputed_statistics": {"native": stats(0.5), "doubling": stats()},
            }
        )
    for r in (1, 2):
        for n, d in formatter.CONFIGS:
            comparisons = {}
            for mode in formatter.CAPTURE_MODES:
                graph = 0 if mode == "record-false" else 30
                comparisons[mode] = {
                    "status": "passed",
                    "captured": 1,
                    "replayed": 35,
                    "timed_samples": 30,
                    "replayed_samples": 30,
                    "graph_samples": graph,
                    "execution": (
                        "CUDA graph for every timed sample"
                        if graph
                        else "executor replay (not an all-CUDA-graph timing)"
                    ),
                    "p50_capture_over_eager": 0.5,
                    "p90_capture_over_eager": 0.5,
                    "recomputed_ratios": ratios(0.5),
                }
            data["capture_ab"].append(
                {
                    "round": r,
                    "nqubits": n,
                    "depth": d,
                    "comparisons": comparisons,
                    "recomputed_statistics": {
                        "eager": stats(),
                        "record-false": stats(0.5),
                        "record-true": stats(0.5),
                    },
                }
            )
    return data


class FormatTests(unittest.TestCase):
    def setUp(self):
        self.data = fixture()

    def render(self):
        return formatter.render(self.data, "synthetic-measurements.json", "b" * 64)

    def reject(self, change, pattern=None):
        data = copy.deepcopy(self.data)
        change(data)
        with self.assertRaisesRegex((ValueError, KeyError, TypeError), pattern or ".+"):
            formatter.render(data, "synthetic.json", "b" * 64)

    def test_complete_tables_and_millisecond_units(self):
        text = self.render()
        tables = [part for part in text.split("\n\n") if part.startswith("| ")]
        self.assertEqual(
            [len(part.splitlines()) - 2 for part in tables], [8, 16, 16, 8]
        )
        self.assertIn(
            "| pauli_expectations | 1 | 1.000000 | 2.000000 | 0.500000 |", text
        )
        self.assertIn("p50 J/T", text)
        self.assertIn("低于 1 表示 Jittor 更快", text)

    def test_scope_and_default_native_distinction(self):
        text = self.render()
        for phrase in (
            "strict-cold",
            "共享 performance-cuda",
            "默认 loop",
            "显式 native",
            "批量梯度 batch=4，Pauli 与采样为单线路",
            "int64 输出规范化",
            "不是 PyTorch 比较",
            "不是整个插件版本",
            "不含优化器",
        ):
            self.assertIn(phrase, text)
        self.assertIn("`synthetic-measurements.json`", text)
        self.assertIn("b" * 64, text)

    def test_all_false_or_nonempty_issue_status_rejected(self):
        self.reject(lambda data: data.update(accepted=False), "not accepted")
        self.reject(lambda data: data.update(accepted=1), "not accepted")
        self.reject(lambda data: data.update(issues=["source changed"]), "issues")
        self.reject(lambda data: data.update(issues=None), "issues")

    def test_missing_duplicate_unknown_cases_rejected(self):
        for collection in ("expanded", "scan_ab", "capture_ab"):
            with self.subTest(collection=collection):
                self.reject(lambda data: data[collection].pop(), "missing")
                self.reject(
                    lambda data: data[collection].append(
                        copy.deepcopy(data[collection][0])
                    ),
                    "duplicate",
                )
        self.reject(lambda data: data["expanded"][0].update(workload="svd"), "unknown")
        self.reject(
            lambda data: data["scan_ab"][0].update(case="r3-2x3-float32-forward"),
            "unknown",
        )
        self.reject(lambda data: data["capture_ab"][0].update(nqubits=8), "unknown")

    def test_expanded_groups_rounds_hashes_rejected(self):
        self.reject(lambda data: data["expanded"][0].update(group="scan"), "mismatch")
        self.reject(lambda data: data["expanded"][0].update(round=True), "mismatch")
        self.reject(lambda data: data["expanded"][0].update(input_sha256="bad"), "hash")
        self.reject(
            lambda data: data["expanded"][0].update(input_sha256="b" * 64),
            "different inputs",
        )

    def test_unaccepted_nested_results_rejected(self):
        self.reject(
            lambda data: data["expanded"][0]["comparison"].update(status="failed"),
            "rejected",
        )
        self.reject(lambda data: data["scan_ab"][0].update(accepted=False), "rejected")
        self.reject(
            lambda data: data["scan_ab"][0].update(failures=["timeout"]), "rejected"
        )
        self.reject(
            lambda data: data["scan_ab"][0].update(invariant_mismatches=["dtype"]),
            "rejected",
        )
        self.reject(
            lambda data: data["scan_ab"][0]["array_comparison"].update(passed=False),
            "rejected",
        )
        self.reject(
            lambda data: data["capture_ab"][0]["comparisons"]["record-true"].update(
                status="failed"
            ),
            "rejected",
        )

    def test_nonfinite_zero_negative_boolean_times_rejected(self):
        for value in (float("nan"), float("inf"), 0, -1, True):
            with self.subTest(value=value):
                self.reject(
                    lambda data: data["expanded"][0]["jittor"].update(p50_s=value),
                    "positive finite",
                )
                self.reject(
                    lambda data: data["scan_ab"][0]["recomputed_statistics"][
                        "native"
                    ].update(p90_s=value),
                    "positive finite",
                )
                self.reject(
                    lambda data: data["capture_ab"][0]["recomputed_statistics"][
                        "eager"
                    ].update(first_call_s=value),
                    "positive finite",
                )

    def test_inconsistent_percentiles_rejected(self):
        self.reject(
            lambda data: data["expanded"][0]["jittor"].update(p50_s=0.01), "percentiles"
        )
        self.reject(lambda data: data["expanded"][0]["jittor"].update(mean_s=1), "mean")

    def test_corrupted_ratio_or_saved_comparison_rejected(self):
        self.reject(
            lambda data: data["expanded"][0]["ratios"].update(p50_s=0.25),
            "ratio disagrees",
        )
        self.reject(
            lambda data: data["expanded"][0]["comparison"].update(
                p90_jittor_over_pytorch=0.25
            ),
            "ratio disagrees",
        )
        self.reject(
            lambda data: data["scan_ab"][0]["native_over_doubling"].update(mean_s=0.25),
            "ratio disagrees",
        )
        self.reject(
            lambda data: data["capture_ab"][0]["comparisons"]["record-true"][
                "recomputed_ratios"
            ].update(max_s=0.25),
            "ratio disagrees",
        )
        self.reject(
            lambda data: data["capture_ab"][0]["comparisons"]["record-true"].update(
                p50_capture_over_eager=0.25
            ),
            "ratio disagrees",
        )

    def test_scan_round_order_and_first_call_rejected(self):
        self.reject(lambda data: data["scan_ab"][0].update(round=2), "round mismatch")
        self.reject(
            lambda data: data["scan_ab"][0].update(order=["native", "doubling"]),
            "order mismatch",
        )
        self.reject(
            lambda data: data["scan_ab"][0]["first_call_s"].update(native=1),
            "ratio disagrees",
        )

    def test_capture_missing_or_incomplete_replay_rejected(self):
        for field in ("timed_samples", "replayed_samples"):
            self.reject(
                lambda data: data["capture_ab"][0]["comparisons"]["record-true"].pop(
                    field
                )
            )
            self.reject(
                lambda data: data["capture_ab"][0]["comparisons"]["record-true"].update(
                    {field: 29}
                ),
                "incomplete timed replay",
            )
        self.reject(
            lambda data: data["capture_ab"][0]["comparisons"]["record-true"].update(
                captured=0
            ),
            "no captured",
        )
        self.reject(
            lambda data: data["capture_ab"][0]["comparisons"]["record-true"].update(
                replayed=29
            ),
            "cumulative",
        )

    def test_capture_graph_counts_and_execution_label_rejected(self):
        for value in (-1, True, 31):
            self.reject(
                lambda data: data["capture_ab"][0]["comparisons"]["record-true"].update(
                    graph_samples=value
                )
            )
        self.reject(
            lambda data: data["capture_ab"][0]["comparisons"]["record-false"].update(
                execution="CUDA graph for every timed sample"
            ),
            "incorrect execution",
        )

    def test_capture_zero_and_partial_graph_are_not_all_graph_claims(self):
        text = self.render()
        self.assertIn("| 0/30 | executor replay（非 graph） |", text)
        self.assertIn("| 30/30 | CUDA graph（全部） |", text)
        self.data["capture_ab"][0]["comparisons"]["record-false"]["graph_samples"] = 12
        self.assertIn("| 12/30 | 混合（非全样本 graph） |", self.render())

    def test_capture_modes_and_integer_configuration_rejected(self):
        self.reject(
            lambda data: data["capture_ab"][0]["comparisons"].pop("record-false"),
            "missing modes",
        )
        self.reject(
            lambda data: data["capture_ab"][0]["recomputed_statistics"].pop("eager"),
            "missing statistics",
        )
        self.reject(
            lambda data: data["capture_ab"][0].update(round=True), "configuration"
        )

    def test_cli_refuses_invalid_data_and_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "synthetic.json"
            output = Path(directory) / "preview.md"
            source.write_text(json.dumps(self.data), encoding="utf-8")
            self.assertEqual(formatter.main([str(source), "--output", str(output)]), 0)
            original = output.read_bytes()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                SystemExit
            ) as failure:
                formatter.main([str(source), "--output", str(output)])
            self.assertEqual(failure.exception.code, 1)
            self.assertEqual(output.read_bytes(), original)
            self.data["accepted"] = False
            source.write_text(json.dumps(self.data), encoding="utf-8")
            other = Path(directory) / "invalid.md"
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                SystemExit
            ):
                formatter.main([str(source), "--output", str(other)])
            self.assertFalse(other.exists())

    def test_formatter_only_imports_standard_library(self):
        source = Path(formatter.__file__).read_text(encoding="utf-8")
        modules = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.append(node.module)
        self.assertEqual(
            set(modules), {"argparse", "hashlib", "json", "math", "pathlib"}
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
