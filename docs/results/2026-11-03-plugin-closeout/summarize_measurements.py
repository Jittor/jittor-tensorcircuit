"""Audit formal receipts, saved arrays and 30-sample statistics without frameworks."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

STATE = Path(__file__).resolve().parent
ROOT = STATE.parents[2]
spec = importlib.util.spec_from_file_location("perf_runner", ROOT / "jittor-tensorcircuit/tools/performance/run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# These modules import only standard-library/NumPy helpers at module scope.
# Their framework imports are confined to worker functions, which are not run.
scan_auditor = load("saved_scan_auditor", STATE / "scan_ab.py")
capture_auditor = load("saved_capture_auditor", STATE / "capture_ab.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def receipt_gate(receipt, source, name):
    require(receipt["exit_code"] == 0 and receipt["timeout"] is False,
            name + ": worker failed or timed out")
    require(receipt["source_unchanged"] is True
            and receipt["before"] == receipt["after"] == source,
            name + ": receipt does not match the frozen sequence source")


def sequence_gate(label):
    sequence = read(STATE / (label + "-sequence.json"))
    expected = ["expanded", "scan-ab"] + [
        f"{label}-capture-r{round_number}-n{nqubits}d{depth}"
        for round_number, configs in ((1, ((4, 2), (6, 3))), (2, ((6, 3), (4, 2))))
        for nqubits, depth in configs
    ]
    require([row["name"] for row in sequence["jobs"]] == expected,
            "Formal sequence is incomplete, duplicated, or out of order")
    require(all(row["exit_code"] == 0 for row in sequence["jobs"]),
            "Formal sequence has a failed child")
    require(sequence.get("final_source_unchanged") is True,
            "Formal sequence did not finish with unchanged source")
    source = sequence["source"]
    for name in ("full-cpu-r6", "full-cuda-r3", "docs-cpu-r2", "docs-cuda-r2",
                 label + "-scan-ab"):
        receipt_gate(read(STATE / (name + ".json")), source, name)
    return source


def stats(worker):
    values = np.asarray(worker["samples_s"], dtype=np.float64)
    require(values.ndim == 1 and values.size == 30, "Expected exactly 30 timing samples")
    require(np.isfinite(values).all() and np.all(values > 0), "Invalid timing samples")
    result = {"p50_s": float(np.percentile(values, 50)), "p90_s": float(np.percentile(values, 90)),
              "mean_s": float(values.mean()), "max_s": float(values.max())}
    for key in ("p50_s", "p90_s", "mean_s", "max_s"):
        if key in worker:
            require(np.isclose(worker[key], result[key], rtol=1e-12, atol=1e-15),
                    "Saved timing statistic disagrees with samples: " + key)
    require(np.isfinite(worker["first_call_s"]) and worker["first_call_s"] > 0,
            "Invalid first-call timing")
    result["first_call_s"] = worker["first_call_s"]
    return result


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def scan_audit(directory):
    summary = read(directory / "summary.json")
    expected_cases = {
        f"r{round_number}-{shape[0]}x{shape[1]}-{dtype}-{workload}"
        for round_number in (1, 2)
        for shape in ((2, 3), (32, 4099))
        for dtype in ("float32", "complex64")
        for workload in ("forward", "ad")
    }
    pairs = summary["pairs"]
    require(summary["complete"] is True and summary["expected_pairs"] == 16
            and len(pairs) == 16 and {pair["case"] for pair in pairs} == expected_cases,
            "Scan A/B is missing or duplicating expected cases")
    for pair in pairs:
        require(pair["accepted"] is True and not pair["failures"],
                pair["case"] + ": scan pair was not accepted")
        workers, final, timings = {}, {}, {}
        for mode in ("native", "doubling"):
            output = directory / (pair["case"] + "-" + mode)
            worker = workers[mode] = read(output / "result.json")
            require(worker["accepted"] is True and worker["source_stable"] is True,
                    pair["case"] + ": unstable or rejected scan worker")
            expected_case = (f"r{pair['round']}-{worker['shape'][0]}x{worker['shape'][1]}-"
                             f"{worker['dtype']}-{worker['workload']}")
            require(pair["case"] == expected_case and worker["mode"] == mode
                    and worker["device"] == "cuda", "Scan case metadata mismatch")
            data = arrays(output / "input.npz")["input"]
            require(hashlib.sha256(data.tobytes()).hexdigest() == worker["input_sha256"],
                    pair["case"] + ": saved scan input hash mismatch")
            require(list(data.shape) == worker["shape"] and str(data.dtype) == worker["dtype"],
                    pair["case"] + ": scan input shape/dtype mismatch")
            reference = scan_auditor.references(data, worker["workload"])
            first = arrays(output / "first-arrays.npz")
            final[mode] = arrays(output / "arrays.npz")
            require(set(first) == set(final[mode]) == set(reference), "Incomplete scan arrays")
            for saved, actual, expected in (("first_gate", first, reference),
                                            ("final_gate", final[mode], reference),
                                            ("repeat_gate", final[mode], first)):
                checked = scan_auditor.errors(actual, expected)
                require(checked["passed"] and checked == worker[saved],
                        pair["case"] + ": scan saved-array audit rejected " + saved)
            timings[mode] = stats(worker)
        for key in ("input_sha256", "script_sha256", "plugin_runtime_sha256", "core_source",
                    "plugin_source", "dtype", "shape", "workload", "device", "affinity", "environment"):
            require(workers["native"][key] == workers["doubling"][key],
                    pair["case"] + ": scan worker provenance mismatch: " + key)
        checked = scan_auditor.errors(final["native"], final["doubling"])
        require(checked["passed"] and checked == pair["array_comparison"],
                pair["case"] + ": scan pair saved-array comparison changed")
        ratios = {key: timings["native"][key] / timings["doubling"][key]
                  for key in ("p50_s", "p90_s", "mean_s", "max_s")}
        require(ratios == pair["native_over_doubling"], "Saved scan timing ratios changed")
        pair["recomputed_statistics"] = timings
        pair["native_over_doubling"] = ratios
    return pairs


def capture_audit(directory, source):
    report = read(directory / "report.json")
    require(set(report["comparisons"]) == {"record-false", "record-true"},
            "Incomplete capture comparisons")
    require(set(report["workers"]) == {"eager", "record-false", "record-true"},
            "Incomplete capture worker receipts")
    workers, timings = {}, {}
    for mode, receipt in report["workers"].items():
        # Match the embedded receipt to its separately saved controller receipt.
        require(receipt == read(STATE / (directory.name + "-" + mode + ".json")),
                "Capture embedded receipt differs from original: " + mode)
        receipt_gate(receipt, source, directory.name + "-" + mode)
        workers[mode] = read(directory / (mode + ".json"))
        timings[mode] = stats(workers[mode])
    comparisons = {}
    for mode in ("record-false", "record-true"):
        checked = capture_auditor.compare(directory, mode, report["workers"])
        require(checked["status"] == "passed" and checked == report["comparisons"][mode],
                directory.name + ": capture saved-array comparison changed: " + mode)
        checked["timed_samples"] = len(workers[mode]["samples_s"])
        checked["replayed_samples"] = (
            workers[mode]["stats"].get("replayed", 0)
            - workers[mode]["stats_before_samples"].get("replayed", 0)
        )
        checked["recomputed_ratios"] = {
            key: timings[mode][key] / timings["eager"][key]
            for key in ("p50_s", "p90_s", "mean_s", "max_s")
        }
        comparisons[mode] = checked
    return dict(comparisons=comparisons, recomputed_statistics=timings,
                report=str(directory / "report.json"))


def collect(label, result):
    source = sequence_gate(label)
    series = read(STATE / (label + "-expanded-summary.json"))
    for name, job in series["jobs"].items():
        receipt_gate(read(STATE / (name + ".json")), source, name)
        directory = Path(job["output"])
        report = read(directory / "report.json")
        if job["exit_status"] or not job["source_unchanged"]:
            result["issues"].append(name + " failed or source drifted")
        for workload, row in report["workloads"].items():
            checked = runner.compare_results(row["jittor"], row["pytorch"], directory, workload, report["config"]["forward_mode"])
            entry = dict(round=job["round"], group=job["group"], workload=workload, comparison=checked,
                         input_sha256=report["config"]["input_sha256"], report=str(directory / "report.json"))
            if checked != row["comparison"]:
                result["issues"].append(name + ":" + workload + " comparison changed on saved-array audit")
            if checked["status"] == "passed":
                entry["jittor"], entry["pytorch"] = stats(row["jittor"]), stats(row["pytorch"])
                entry["ratios"] = {key: entry["jittor"][key] / entry["pytorch"][key]
                                   for key in ("p50_s", "p90_s", "mean_s", "max_s")}
            else:
                result["issues"].append(name + ":" + workload + " is not a valid comparison")
            result["expanded"].append(entry)
    if len(result["expanded"]) != 16:
        result["issues"].append("expected 16 expanded comparisons across two rounds")
    by_workload = {}
    for entry in result["expanded"]:
        by_workload.setdefault(entry["workload"], []).append(entry)
    for name, rows in by_workload.items():
        if len(rows) != 2 or rows[0]["input_sha256"] != rows[1]["input_sha256"]:
            result["issues"].append(name + " has different inputs or missing rounds")
    result["scan_ab"] = scan_audit(STATE / (label + "-scan-ab"))
    for round_number, configs in ((1, ((4, 2), (6, 3))), (2, ((6, 3), (4, 2)))):
        for nqubits, depth in configs:
            capture_label = f"{label}-capture-r{round_number}-n{nqubits}d{depth}"
            audited = capture_audit(STATE / capture_label, source)
            result["capture_ab"].append(dict(round=round_number, nqubits=nqubits, depth=depth,
                                             **audited))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="plugin-formal-r1")
    args = parser.parse_args()
    summary_path = STATE / (args.label + "-measurements.json")
    require(not summary_path.exists(), "Refusing to overwrite " + str(summary_path))
    result = dict(scope="GPU only; first-call is not a uniform cold-cache measurement; expanded harness, scan algorithm A/B and capture/eager A/B are separate estimands",
                  audit_scope="Completed sequence and original worker receipts must match one frozen source; expanded, scan and capture saved full arrays and 30-sample statistics are independently rechecked. Scan uses NumPy widened accumulation; capture checks eager versus replay, not an independent physics oracle. Live device placement and execution provenance remain original-worker attestations, not rerun measurements.",
                  expanded=[], scan_ab=[], capture_ab=[], issues=[])
    try:
        collect(args.label, result)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as error:
        result["issues"].append(type(error).__name__ + ": " + str(error))
    result["accepted"] = not result["issues"]
    summary_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    return int(bool(result["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
