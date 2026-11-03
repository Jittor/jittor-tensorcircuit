"""Prepare or explicitly run source-locked candidate eigh native profiles.

Default: print commands only. --run requires an accepted matched A/B first and
starts two serial profile workers. --audit-only reads existing JSON/NPZ/traces,
without importing a tensor framework or querying/starting GPU work.

The hypothesis is fewer Hermitian-projection kernels, not a promised 3->2
result. Native profiles are instrumented evidence, never latency speed ratios.
Actual-device and first/final-array assertions execute in the existing worker.
GPU idle checks plus a namespace-limited process monitor guard this diagnostic.
An unmappable nvidia-smi PID is recorded as unknown, never attributed to us.
Multiple simultaneous compute processes, multiple distinct unmappable PIDs in
one worker, or a visible foreign process reject the observation. A single
unknown PID can pass these checks but is NOT proof of exclusive ownership.
"""

from __future__ import annotations

import argparse
import ast
import csv
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import numpy as np


STATE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("candidate_profile_ab", STATE / "tensor_fastpath_ab.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
validation = ab.validation
WORKLOADS = ("eigh", "eigh_value_and_grad")
REQUEST = ab.OLD_STATE / "plugin-formal-r1-expanded-r2-eigh/request.json"


def all_hashes(root):
    return {path.relative_to(root).as_posix(): ab.digest(path)
            for folder in ("src", "tests", "tools")
            for path in sorted((root / folder).rglob("*.py"))
            if "__pycache__" not in path.parts}


def locked_sources(manifest_path, benchmark_path):
    manifest = json.loads(manifest_path.read_text())
    benchmark = json.loads((benchmark_path / "summary.json").read_text())
    if not benchmark.get("accepted") or not all(job.get("accepted") for job in benchmark["jobs"]):
        raise AssertionError("candidate A/B is incomplete or rejected")
    current = validation.snapshot()
    if current != benchmark["main_source"]:
        raise AssertionError("main checkout/core/TC differs from accepted A/B")
    if Path(manifest["baseline"]).resolve() != validation.PLUGIN.resolve():
        raise AssertionError("wrong baseline checkout")
    for arm in ("baseline", "candidate"):
        root = Path(manifest[arm]).resolve()
        expected = manifest[arm + "_files"]
        if len(expected) != 64 or all_hashes(root) != expected:
            raise AssertionError(("full 64-file source lock mismatch", arm))
        if ab.runtime_snapshot(root) != benchmark["baseline_candidate_sources"][arm]:
            raise AssertionError(("runtime/HEAD/status differs from A/B", arm))
    if current["files"] != manifest["baseline_files"]:
        raise AssertionError("main source lock differs from manifest")
    profile_audit = STATE / "profile-audit.json"
    if ab.digest(profile_audit) != manifest["profile_audit_sha256"]:
        raise AssertionError("baseline profile audit hash mismatch")
    audit = json.loads(profile_audit.read_text())
    if not audit.get("accepted") or audit.get("issues"):
        raise AssertionError("baseline native profile audit failed")
    for workload in WORKLOADS:
        jobs = [job for job in benchmark["jobs"] if job["workload"] == workload]
        if {(job["round"], job["arm"]) for job in jobs} != {(r, a) for r in (1, 2) for a in ("baseline", "candidate")} or len(jobs) != 4:
            raise AssertionError("A/B must contain both complete eigh workloads")
    return manifest, benchmark, {"main": current, "manifest_sha256": ab.digest(manifest_path),
                                 "ab_summary_sha256": ab.digest(benchmark_path / "summary.json"),
                                 "sources": benchmark["baseline_candidate_sources"]}


def projection_site(root):
    path = root / "src/jittor_tensorcircuit/backend.py"
    tree = ast.parse(path.read_text())
    function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "eigh")
    assignments = [node for node in function.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "matrix" for target in node.targets)]
    if len(assignments) != 1:
        raise AssertionError("cannot uniquely identify the Hermitian projection assignment")
    node = assignments[0]
    return {"relative_file": "src/jittor_tensorcircuit/backend.py", "first_line": node.lineno,
            "last_line": node.end_lineno, "source": ast.get_source_segment(path.read_text(), node)}


def projection_kernels(trace_path, site, steps):
    events = json.loads(trace_path.read_text())["traceEvents"]
    operators = {}
    for event in events:
        if event.get("pid") != 1 or event.get("tid") != 2 or event.get("ph") != "X":
            continue
        arguments = event.get("args", {})
        location = arguments.get("site", "")
        file, separator, line = location.rpartition(":")
        if separator and file.endswith(site["relative_file"]) and line.isdigit() and site["first_line"] <= int(line) <= site["last_line"]:
            sequence = arguments.get("seq")
            if sequence in operators:
                raise AssertionError("duplicate operator sequence in trace")
            operators[sequence] = event["name"]
    if not operators:
        raise AssertionError("trace lacks projection source-line attribution")
    kernels = [event for event in events if event.get("pid") == 2 and event.get("ph") == "X"
               and event.get("args", {}).get("seq") in operators]
    if not kernels:
        raise AssertionError("projection operators have no correlated GPU kernel evidence")
    histogram = {}
    for event in kernels:
        sequence = event["args"]["seq"]
        name = operators[sequence]
        duration = float(event["dur"])
        if not np.isfinite(duration) or duration < 0:
            raise AssertionError("invalid GPU kernel duration in trace")
        row = histogram.setdefault(name, {"kernels": 0, "instrumented_device_ns": 0.0})
        row["kernels"] += 1
        row["instrumented_device_ns"] += duration * 1000
    return {"site": site, "steps": steps, "host_operator_events": len(operators),
            "kernel_events": len(kernels), "kernels_per_profile_step": len(kernels) / steps,
            "by_operator": histogram,
            "interpretation": "source-line attributed kernels; AD may include repeated evaluation and derivative operations, not only one forward projection"}


def audit_profile(prefix, workload, source, main_source, candidate, benchmark_path):
    diagnostic = json.loads(prefix.with_suffix(".profile.json").read_text())
    result = json.loads(prefix.with_suffix(".json").read_text())
    config = json.loads(prefix.with_suffix(".request.json").read_text())
    original = json.loads(REQUEST.read_text())
    if (diagnostic.get("status") != "ok" or diagnostic.get("mode") != "native"
            or diagnostic.get("workload") != workload or diagnostic.get("steps") != 10
            or diagnostic.get("formal_comparison") is not False
            or diagnostic.get("sources_unchanged") is not True
            or diagnostic["report"].get("truncated") is not False
            or diagnostic["report"].get("device_timing_available") is not True
            or not diagnostic["report"].get("kernel_stats")
            or diagnostic.get("validation") != "profile final complete outputs match uninstrumented outputs"):
        raise AssertionError("native profile completion/device-attribution gate failed")
    expected = {**original, "plugin_source": source["path"], "workloads": [workload],
                "profile_diagnostic": {"original_request": str(REQUEST.resolve()),
                                       "original_request_sha256": ab.digest(REQUEST),
                                       "mode": "native", "steps": 10, "formal_comparison": False}}
    if config != expected or diagnostic["request"] != str(prefix.with_suffix(".request.json")) or diagnostic["worker_result"] != str(prefix.with_suffix(".json")):
        raise AssertionError("profile request differs from the frozen old input protocol")
    if ab.digest(config["input_file"]) != config["input_sha256"]:
        raise AssertionError("input hash mismatch")
    for item in diagnostic["sources"].values():
        if ab.digest(item["path"]) != item["sha256"]:
            raise AssertionError("profile helper/request changed")
    for key, value in diagnostic["baseline_timing"].items():
        if result[key] != value:
            raise AssertionError("profile uninstrumented timing differs from worker result")
    ab.check_result(result, prefix, config, source, main_source, workload)
    uninstrumented = ab.arrays(prefix.with_suffix(".npz"))
    instrumented = ab.arrays(prefix.with_suffix(".profile.npz"))
    checks = {"profile_vs_uninstrumented": ab.compare_arrays(instrumented, uninstrumented, workload, config["dtype"])}
    oracle_prefix = REQUEST.parent / (workload + "-pytorch")
    oracle = json.loads(oracle_prefix.with_suffix(".json").read_text())
    ab.metadata_match(result, oracle, workload, same_backend=False)
    checks["profile_vs_historical_torch"] = ab.compare_arrays(instrumented, ab.arrays(oracle_prefix.with_suffix(".npz")), workload, config["dtype"])
    if benchmark_path is not None:
        for number in (1, 2):
            for arm in ("baseline", "candidate"):
                reference = benchmark_path / f"r{number}-{workload}" / f"{workload}-{arm}"
                metadata = json.loads(reference.with_suffix(".json").read_text())
                ab.metadata_match(result, metadata, workload, same_backend=True)
                checks[f"profile_vs_ab_r{number}_{arm}"] = ab.compare_arrays(instrumented, ab.arrays(reference.with_suffix(".npz")), workload, config["dtype"])
    factors = ab.arrays(prefix.with_name(prefix.name + "-spectral-validation").with_suffix(".npz"))
    reference_factors = ab.arrays(oracle_prefix.with_name(oracle_prefix.name + "-spectral-validation").with_suffix(".npz"))
    checks["complete_factors_vs_torch"] = ab.compare_arrays(factors, reference_factors, "eigh", config["dtype"])
    with np.load(config["input_file"], allow_pickle=False) as inputs:
        checks["spectral_reconstruction"] = ab.worker.validate_spectral(factors, inputs["eigh_matrix"], rtol=2e-4, atol=2e-5)
        if workload == "eigh":
            checks["instrumented_spectral_reconstruction"] = ab.worker.validate_spectral(instrumented, inputs["eigh_matrix"], rtol=2e-4, atol=2e-5)
    return {"accepted": True, "prefix": str(prefix), "checks": checks,
            "projection": projection_kernels(prefix.with_suffix(".trace.json"), projection_site(candidate), 10)}


def gpu_rows():
    output = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"], text=True, timeout=10)
    return [{"gpu_uuid": row[0].strip(), "pid": int(row[1].strip()), "process": row[2].strip()}
            for row in csv.reader(output.splitlines()) if row]


def descendant(pid, *, read_status=None, owner_pid=None):
    """True: our visible descendant; False: visible foreign; None: unresolved.

The GPU PID may belong to the host namespace. Missing /proc metadata cannot
establish either ownership or foreign origin, including a vanished ancestor.
Optional readers are only for pure offline tests.
"""
    reader = read_status or (lambda value: Path(f"/proc/{value}/status").read_text())
    owner = os.getpid() if owner_pid is None else owner_pid
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == owner:
            return True
        seen.add(pid)
        try:
            status = reader(pid)
        except (FileNotFoundError, ProcessLookupError):
            return None
        pid = int(next(line.split()[1] for line in status.splitlines() if line.startswith("PPid:")))
    return False


class GpuMonitor:
    def __init__(self, *, classify=descendant, query=gpu_rows):
        self.stop = threading.Event()
        self.records, self.issues = [], []
        self.unmapped_pids = set()
        self.classify, self.query = classify, query
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def sample(self):
        rows = self.query()
        classified = []
        if len(rows) > 1:
            self.issues.append({"kind": "multiple_compute_processes", "pids": [row["pid"] for row in rows]})
        for row in rows:
            ownership = self.classify(row["pid"])
            if ownership is None:
                label = "unmapped_pid_origin_unknown"
                self.unmapped_pids.add(row["pid"])
            elif ownership is True:
                label = "visible_descendant"
            elif ownership is False:
                label = "visible_foreign"
                self.issues.append({"kind": "visible_foreign_process", **row})
            else:
                raise AssertionError("PID classification must be True, False or None")
            classified.append({**row, "pid_classification": label})
        self.records.append({"time_ns": time.time_ns(), "processes": classified})
        if len(self.unmapped_pids) > 1:
            self.issues.append({"kind": "multiple_unmapped_pids", "pids": sorted(self.unmapped_pids)})

    def report(self):
        return {"records": self.records, "issues": self.issues,
                "unmapped_pids": sorted(self.unmapped_pids),
                "namespace_limited": bool(self.unmapped_pids),
                "limitation": "sampled namespace-limited observation, not exclusivity proof; an unmappable PID is not claimed as our worker"}

    def watch(self):
        while not self.stop.wait(1):
            try:
                self.sample()
            except Exception as error:
                self.issues.append({"monitor_error": str(error)})


def validate_monitor_report(report):
    """Recheck recorded observations offline, without querying GPU or /proc."""
    unknown = set()
    if report["issues"]:
        raise AssertionError("GPU process monitor recorded a rejected observation")
    for record in report["records"]:
        if len(record["processes"]) > 1:
            raise AssertionError("multiple simultaneous GPU compute processes")
        for row in record["processes"]:
            label = row["pid_classification"]
            if label == "unmapped_pid_origin_unknown":
                unknown.add(row["pid"])
            elif label != "visible_descendant":
                raise AssertionError("foreign or invalid recorded PID classification")
    if (len(unknown) > 1 or sorted(unknown) != report["unmapped_pids"]
            or bool(unknown) != report["namespace_limited"]):
        raise AssertionError("unmapped GPU PID history is inconsistent or changed identity")


def self_test_monitor():
    """Offline mocks only: no threads started, GPU query or framework import."""
    def reader(mapping):
        def read(pid):
            if pid not in mapping:
                raise FileNotFoundError(pid)
            return f"Name:\tmock\nPPid:\t{mapping[pid]}\n"
        return read

    assert descendant(300, read_status=reader({300: 200, 200: 100}), owner_pid=100) is True
    assert descendant(300, read_status=reader({300: 1}), owner_pid=100) is False
    assert descendant(900, read_status=reader({}), owner_pid=100) is None
    assert descendant(300, read_status=reader({300: 999}), owner_pid=100) is None

    def row(pid):
        return {"gpu_uuid": "mock-gpu", "pid": pid, "process": "[Not Found]"}

    scenarios = (
        ([[], []], {}, True),
        ([[row(10)]], {10: True}, True),
        ([[row(20)]], {20: False}, False),
        ([[row(900)], [], [row(900)]], {900: None}, True),
        ([[row(900)], [row(901)]], {900: None, 901: None}, False),
        ([[row(10), row(11)]], {10: True, 11: True}, False),
        ([[row(10), row(900)]], {10: True, 900: None}, False),
        ([[row(900), row(901)]], {900: None, 901: None}, False),
    )
    for samples, ownership, accepted in scenarios:
        stream = iter(samples)
        monitor = GpuMonitor(classify=ownership.__getitem__, query=lambda: next(stream))
        for _ in samples:
            monitor.sample()
        try:
            validate_monitor_report(monitor.report())
        except AssertionError:
            assert not accepted
        else:
            assert accepted
    print("Offline monitor mocks passed: 4 ancestry cases and 8 sampled-observation cases; no GPU query/framework")
    return 0


def protected_hashes(manifest_path, benchmark_path):
    paths = [Path(__file__), STATE / "tensor_fastpath_ab.py", STATE / "run.py", ab.OLD_STATE / "run.py",
             manifest_path, STATE / "profile-audit.json", REQUEST, Path(json.loads(REQUEST.read_text())["input_file"])]
    paths += [path for path in benchmark_path.rglob("*") if path.is_file()]
    for workload in WORKLOADS:
        paths += list((STATE / "profiles").glob(workload + "-native*"))
        paths += list(REQUEST.parent.glob(workload + "-pytorch*"))
    return {str(path): ab.digest(path) for path in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-output", type=Path)
    parser.add_argument("--output", type=Path, help="new profile output directory")
    parser.add_argument("--candidate-source", type=Path, default=STATE / "candidate-source.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--self-test-monitor", action="store_true")
    args = parser.parse_args()
    if args.self_test_monitor:
        return self_test_monitor()
    if args.ab_output is None or args.output is None:
        parser.error("--ab-output and --output are required outside --self-test-monitor")
    args.output, args.ab_output, args.candidate_source = args.output.resolve(), args.ab_output.resolve(), args.candidate_source.resolve()
    manifest = json.loads(args.candidate_source.read_text())
    candidate = Path(manifest["candidate"]).resolve()
    commands = {workload: [str(validation.PYTHON), str(validation.PLUGIN / "tools/performance/profile_workload.py"),
                           "--request", str(REQUEST), "--workload", workload, "--mode", "native", "--steps", "10",
                           "--output", str(args.output / (workload + "-native")), "--plugin-source", str(candidate)]
                for workload in WORKLOADS}
    if not args.run and not args.audit_only:
        print(json.dumps({"mode": "plan-only; no GPU/framework run", "prerequisite": "accepted A/B plus exact 64-file source locks",
                          "commands": commands, "explicit_run": "repeat this command with --run; audit existing results with --audit-only"}, indent=2))
        return 0
    manifest, benchmark, before = locked_sources(args.candidate_source, args.ab_output)
    protected = protected_hashes(args.candidate_source, args.ab_output)
    summary_path = args.output / "audit.json"
    previous = None
    if args.audit_only:
        previous = json.loads(summary_path.read_text())
        if not previous.get("accepted") or previous["source_lock"] != before:
            raise AssertionError("recorded source lock changed or profile run was rejected")
        for path, value in {**previous["protected_sha256"], **previous["artifact_sha256"]}.items():
            if ab.digest(path) != value:
                raise AssertionError("recorded profile artifact/source hash changed")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    summary = {"scope": "candidate native kernel attribution, no latency speed ratio", "source_lock": before,
               "commands": commands, "protected_sha256": protected, "profiles": [], "accepted": False,
               "device_gate": "worker asserts actual CUDA every call; before/after idle checks and 1s namespace-limited monitor; single unmappable PID remains unknown, not exclusivity proof"}
    lock = None
    try:
        if args.run:
            lock = (STATE / ".candidate-eigh-profile.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for workload in WORKLOADS:
            if locked_sources(args.candidate_source, args.ab_output)[2] != before or any(ab.digest(path) != value for path, value in protected.items()):
                raise AssertionError("source/input/baseline evidence changed before profile")
            prefix = args.output / (workload + "-native")
            if args.run:
                if gpu_rows():
                    raise AssertionError("GPU 0 is not idle; refuse to overlap another workload")
                monitor = GpuMonitor()
                monitor.sample()
                monitor.thread.start()
                label = "candidate-profile-" + args.output.name + "-" + workload.replace("_", "-")
                try:
                    code = validation.execute(label, commands[workload], device="cuda", purpose="performance", timeout=1200)
                finally:
                    monitor.stop.set()
                    monitor.thread.join(timeout=30)
                receipt = json.loads((STATE / (label + ".json")).read_text())
                monitor.sample()
                ab.write_json(prefix.with_suffix(".gpu-monitor.json"), monitor.report())
                shutil.copy2(STATE / (label + ".json"), prefix.with_suffix(".receipt.json"))
                shutil.copy2(STATE / (label + ".log"), prefix.with_suffix(".log"))
                if (code or receipt["exit_code"] != 0 or receipt["timeout"] or not receipt["source_unchanged"]
                        or receipt["before"] != before["main"] or receipt["after"] != before["main"]
                        or monitor.issues or monitor.thread.is_alive() or gpu_rows()):
                    raise AssertionError("profile process/source/namespace-limited GPU observation gate failed")
                validate_monitor_report(monitor.report())
            else:
                receipt = json.loads(prefix.with_suffix(".receipt.json").read_text())
                monitor_result = json.loads(prefix.with_suffix(".gpu-monitor.json").read_text())
                if receipt["exit_code"] != 0 or receipt["timeout"] or not receipt["source_unchanged"] or monitor_result["issues"]:
                    raise AssertionError("saved receipt/GPU monitor gate failed")
                validate_monitor_report(monitor_result)
            current = audit_profile(prefix, workload, before["sources"]["candidate"], before["main"], candidate, args.ab_output)
            baseline_prefix = STATE / "profiles" / (workload + "-native")
            old_result = json.loads(baseline_prefix.with_suffix(".json").read_text())
            provenance = old_result["provenance"]
            baseline_source = {**provenance["plugin_source"], "runtime_sha256": provenance["plugin_source_sha256"]}
            if (baseline_source["runtime_sha256"] != before["sources"]["baseline"]["runtime_sha256"]
                    or baseline_source["revision"] != before["sources"]["baseline"]["revision"]):
                raise AssertionError("baseline profile runtime differs from the frozen main checkout")
            baseline = audit_profile(baseline_prefix, workload, baseline_source, before["main"], validation.PLUGIN, None)
            current["baseline_projection"] = baseline["projection"]
            current["projection_kernel_delta_per_step"] = current["projection"]["kernels_per_profile_step"] - baseline["projection"]["kernels_per_profile_step"]
            current["profile_vs_baseline_profile"] = ab.compare_arrays(ab.arrays(prefix.with_suffix(".profile.npz")), ab.arrays(baseline_prefix.with_suffix(".profile.npz")), workload, "complex64")
            summary["profiles"].append(current)
            if args.run:
                ab.write_json(summary_path, summary)
        if locked_sources(args.candidate_source, args.ab_output)[2] != before or any(ab.digest(path) != value for path, value in protected.items()):
            raise AssertionError("source/input/oracle changed during profiling or audit")
        summary["accepted"] = True
        summary["artifact_sha256"] = {str(path): ab.digest(path) for path in args.output.iterdir() if path.is_file() and path != summary_path}
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        if args.run:
            ab.write_json(summary_path, summary)
        raise
    finally:
        if lock is not None:
            lock.close()
    if args.run:
        ab.write_json(summary_path, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
