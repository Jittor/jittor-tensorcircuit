"""Audit completed formal GPU pairs using NumPy/stdlib only, never frameworks.

Run after both formal rounds finish. Missing/failed/timeout rows remain explicit
and have no approved speed ratio. This temporary auditor depends on the original
STATE and pinned source checkout; it is not an archive relocation utility.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

STATE = Path(__file__).resolve().parent
ROOT = STATE.parents[2]
PLUGIN = ROOT / "jittor-tensorcircuit"
CORE = ROOT / "jittor-lab/worktrees/fix-flaw-20261101"
CORE_HEAD = "d373fc34b4a1ad692d43ef104a4ebd9a501279f7"
CORE_TREE = "c2cc198c6518a5f8eff451b7b96bca3d009f6010"
PLUGIN_HEAD = "70fe430da24530f0b204c32137460a4f3573a1b3"
TC_HEAD = "e606e50b3b692315ea67f8c9da0378094570e77c"
RUNTIME = "09cf208cd37782364104283c4537dd288c1011e3a4a0deb6345e845ddcea8571"
GPU_UUID = "GPU-04c7f6a8-7ff5-8cac-32ff-3e838a6f8611"
GPU1_UUID = "GPU-16d54202-c791-a3a4-61ac-282173c8a225"
PYTHON = "/tmp/jttc-fix-flaw-20261101.5msCgF/performance-venv/bin/python"
TORCH = "/tmp/jttc-torch-cuda-20261017.QC3JM8/venv/bin/python"
CACHE = "/tmp/jttc-fix-flaw-20261101.5msCgF/cache-performance-cuda"
TOOL_HASHES = {
    "run.py": "210df1d0f46790e560428a3914db90788b1bce0f0a3fc94a412818c446854710",
    "worker.py": "d9ceb696f8a4d34f9cf262acb555563e87a6d92379f03cba88efd02960d3fb90",
}
LAUNCHER_SHA = "7db480bb81887f7e9e3cf67a74a7343d27e7232c6d3ecf5c10adc8da1b9a5501"
PERFORMANCE_DRIVER_SHA = (
    "a225ef8204d4085882a0aa9c4e5ccb87386b84be181ae7aa7c0c4cac65c047fd"
)
CASES = {
    "dense12": (12, 4, ("vqe_forward", "vqe_value_and_grad")),
    "solve32b4": (None, None, ("solve_value_and_grad",)),
    "mps4": (4, 2, ("mps_value_and_grad",)),
    "mps12": (12, 4, ("mps_value_and_grad",)),
    "mps16": (16, 4, ("mps_value_and_grad",)),
}
GATES = ("completion", "source", "device", "protocol", "numeric", "timing", "artifacts")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Audit:
    def __init__(self, label):
        self.label, self.issues, self.missing, self.artifacts = label, {}, [], {}

    def check(self, gate, condition, message):
        if not condition:
            self.issues.setdefault(gate, []).append(message)

    def file(self, path):
        if not path.is_file():
            self.missing.append(str(path))
            return False
        digest = sha(path)
        previous = self.artifacts.setdefault(str(path), digest)
        self.check(
            "artifacts",
            previous == digest,
            "artifact changed between reads: " + str(path),
        )
        return True

    def verify_artifacts(self):
        for name, digest in self.artifacts.items():
            path = Path(name)
            self.check(
                "artifacts",
                path.is_file() and sha(path) == digest,
                "artifact changed during audit: " + name,
            )

    def read(self, path):
        if not self.file(path):
            return {}
        try:
            value = json.loads(path.read_text())
            if not isinstance(value, dict):
                raise ValueError("expected JSON object")
            return value
        except (OSError, ValueError) as error:
            self.check("artifacts", False, f"{path.name}: {error}")
            return {}

    @property
    def valid(self):
        return not self.issues and not self.missing

    def finish(self, observed="unknown", **fields):
        status = (
            observed
            if observed in ("timeout", "failed", "unavailable")
            else "invalid" if self.issues else "missing" if self.missing else "passed"
        )
        return dict(
            label=self.label,
            status=status,
            observed_status=observed,
            gates={
                gate: {
                    "status": (
                        "failed"
                        if self.issues.get(gate)
                        else "incomplete" if self.missing else "passed"
                    ),
                    "issues": self.issues.get(gate, []),
                }
                for gate in GATES
            },
            missing=sorted(set(self.missing)),
            artifacts_sha256=self.artifacts,
            **fields,
        )


def receipt_gate(audit, receipt, baseline):
    if not receipt:
        return
    audit.check(
        "completion",
        type(receipt.get("exit_code")) is int
        and receipt["exit_code"] == 0
        and receipt.get("timeout") is False,
        "outer launcher failed or timed out",
    )
    audit.check(
        "artifacts", receipt.get("label") == audit.label, "receipt label mismatch"
    )
    audit.check(
        "source",
        receipt.get("launcher_sha256") == LAUNCHER_SHA,
        "receipt launcher hash differs from pinned run.py",
    )
    audit.check(
        "source",
        receipt.get("before") == receipt.get("after") == baseline
        and receipt.get("source_unchanged") is True,
        "source snapshot differs from frozen baseline or changed",
    )
    for side in ("before", "after"):
        hw = receipt.get("hardware_" + side, {})
        identity = hw.get("identity", "")
        audit.check(
            "device",
            hw.get("boundary_valid") is True
            and hw.get("processes") == ""
            and identity.startswith(GPU_UUID + ",")
            and GPU1_UUID + "," in identity,
            f"invalid identity/idle boundary: {side}",
        )
    audit.check(
        "device",
        receipt.get("hardware_before", {}).get("identity")
        == receipt.get("hardware_after", {}).get("identity"),
        "GPU identity changed",
    )
    env = receipt.get("environment", {})
    audit.check(
        "device", env.get("CUDA_VISIBLE_DEVICES") == "0", "launcher is not GPU0-only"
    )
    command = receipt.get("command", [])
    audit.check(
        "protocol",
        command[:5] == ["taskset", "--cpu-list", "40-47", PYTHON, "-B"]
        and len(command) > 5
        and command[5] == str(PLUGIN / "tools/performance/run.py"),
        "outer command is not the maintained formal runner with pinned affinity/interpreter",
    )


def request_gate(audit, request, out, case, workload, round_id):
    if not request:
        return
    n, depth, _ = CASES[case]
    expected = {
        "device": "cuda",
        "cuda_visible_device": "0",
        "threads": 1,
        "dtype": "complex64",
        "seed": 20261016,
        "warmup": 3,
        "repeat": 35 if case == "mps4" else 30,
        "timeout": 900,
        "forward_mode": "inference",
        "jittor_tree": CORE_TREE,
        "tensorcircuit_revision": TC_HEAD,
        "workloads": [workload],
        "jittor_python": PYTHON,
        "torch_python": TORCH,
        "plugin_source": str(PLUGIN),
        "tensorcircuit_source": str(ROOT / "tensorcircuit-ng"),
        "backend_order": "pytorch-first" if round_id == 1 else "jittor-first",
        "input_file": str(out / "inputs.npz"),
        "output": str(out),
    }
    expected.update(
        {"nqubits": n, "depth": depth}
        if n
        else {
            "matrix_shape": [32, 32, 4],
            "matrix_batch": 4,
            "matrix_layout": "contiguous",
        }
    )
    for key, value in expected.items():
        audit.check("protocol", request.get(key) == value, f"unexpected request {key}")
    if audit.file(out / "inputs.npz"):
        audit.check(
            "numeric",
            sha(out / "inputs.npz") == request.get("input_sha256"),
            "input hash mismatch",
        )
    other = out.parent / f"perf-r{3 - round_id}-{case}-{workload}" / "request.json"
    paired = audit.read(other)
    if paired:
        ignored = {"backend_order", "output", "input_file"}
        audit.check(
            "protocol",
            {k: v for k, v in request.items() if k not in ignored}
            == {k: v for k, v in paired.items() if k not in ignored},
            "R1/R2 protocol or exact input hash differs beyond backend order/output",
        )


def output_schema(case, workload, *, dense=False):
    n, depth, _ = CASES[case]
    schema = {"value": ((), "float32")}
    if workload == "solve_value_and_grad":
        schema.update(
            gradient_left=((4, 32, 32), "complex64"),
            gradient_right=((4, 32, 4), "complex64"),
        )
    elif workload.endswith("value_and_grad"):
        schema["gradient"] = ((depth, 2, n), "float32")
    if dense:
        schema.update(
            mps_state=((2**n,), "complex64"), dense_state=((2**n,), "complex64")
        )
    return schema


def execution_gate(audit, worker, workload, backend, schema):
    mode = worker.get("execution", {})
    grad = workload.endswith("value_and_grad")
    audit.check(
        "protocol",
        mode.get("requested_forward_mode") == "inference"
        and mode.get("effective_mode") == ("value-and-grad" if grad else "inference")
        and mode.get("grad_enabled_during_call") is grad,
        f"{backend}: effective mode or AD enablement differs",
    )
    inputs, outputs = mode.get("input_requires_grad"), mode.get("output_requires_grad")
    valid = (
        isinstance(inputs, list)
        and bool(inputs)
        and isinstance(outputs, dict)
        and set(outputs) == set(schema)
    )
    if valid:
        valid = all(
            isinstance(flags, list) and bool(flags) for flags in outputs.values()
        )
    flags = (
        inputs + [flag for group in outputs.values() for flag in group] if valid else []
    )
    audit.check(
        "protocol",
        valid and all(type(flag) is bool for flag in flags),
        f"{backend}: invalid trainability metadata",
    )
    if not grad:
        audit.check(
            "protocol",
            bool(flags) and not any(flags),
            f"{backend}: forward is not inference",
        )


def worker_gate(audit, worker, request, baseline, backend, workload, schema):
    if not worker:
        return
    expected = {
        "status": "ok",
        "backend": backend,
        "workload": workload,
        "precision": "complex64",
        "device": "cuda",
        "threads": 1,
        "affinity": [40],
        "input_sha256": request.get("input_sha256"),
        "tensorcircuit": {"revision": TC_HEAD, "tree": baseline.get("tc_tree")},
        "output_shapes": {key: list(shape) for key, (shape, _) in schema.items()},
        "executable": PYTHON if backend == "jittor" else TORCH,
        "repeatability": "first and final complete outputs/gradients match",
    }
    for key, value in expected.items():
        audit.check(
            "protocol", worker.get(key) == value, f"{backend}: unexpected {key}"
        )
    execution_gate(audit, worker, workload, backend, schema)
    env = worker.get("runtime_environment", {})
    for key, value in {
        "CUDA_VISIBLE_DEVICES": "0",
        "NVIDIA_TF32_OVERRIDE": "0",
        "OMP_NUM_THREADS": "1",
        "OMP_THREAD_LIMIT": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "OMP_PROC_BIND": "close",
        "OMP_PLACES": "cores",
    }.items():
        audit.check(
            "device", env.get(key) == value, f"{backend}: unexpected environment {key}"
        )
    provenance = worker.get("provenance", {})
    if backend == "jittor":
        expected_source = {
            "path": str(PLUGIN),
            "revision": baseline.get("plugin_head"),
            "tree": baseline.get("plugin_tree"),
            "dirty": bool(baseline.get("plugin_status")),
            "status": baseline.get("plugin_status", "").splitlines(),
        }
        runtime = {
            key.removeprefix("src/jittor_tensorcircuit/"): value
            for key, value in baseline.get("runtime_hashes", {}).items()
        }
        audit.check(
            "source",
            provenance.get("core_source") == {"revision": CORE_HEAD, "tree": CORE_TREE}
            and provenance.get("plugin_mode") == "source-candidate"
            and provenance.get("plugin_source") == expected_source
            and provenance.get("plugin_source_sha256") == runtime,
            "Jittor/plugin runtime provenance differs from frozen sources",
        )
        audit.check(
            "source",
            worker.get("framework_file") == str(CORE / "python/jittor/__init__.py")
            and worker.get("framework_version") == "2.0.0",
            "wrong Jittor import",
        )
        audit.check(
            "device",
            env.get("JITTOR_HOME") == CACHE and env.get("JITTOR_TORCH_SHIM") == "0",
            "wrong Jittor cache/shim environment",
        )
    else:
        native = str(
            Path(TORCH).parent.parent / "lib/python3.11/site-packages/torch/__init__.py"
        )
        audit.check(
            "source",
            worker.get("framework_file") == native
            and worker.get("framework_version") == "2.5.1+cu121"
            and bool(provenance.get("torch_config")),
            "wrong genuine PyTorch CUDA oracle",
        )
        audit.check(
            "device",
            provenance.get("device_policy")
            == {
                "policy": "cuda-default-device-context",
                "requested_device": "cuda",
                "actual_default_device": "cuda:0",
            },
            "wrong Torch default device",
        )
        audit.check(
            "device",
            env.get("JITTOR_HOME") is None and env.get("JITTOR_TORCH_SHIM") is None,
            "Jittor environment leaked into Torch",
        )
    if workload == "mps_value_and_grad":
        validation = worker.get("validation", {})
        bonds = validation.get("mps_bond_dimensions", [])
        audit.check(
            "numeric",
            validation.get("mps_split_rules") == {}
            and validation.get("dense_gradient_checked") is True
            and bool(bonds)
            and max(bonds) > 1,
            f"{backend}: missing untruncated dense MPS validation",
        )


def _compare_arrays(audit, paths, schema, *, dense=False, reference_superset=False):
    if not all([audit.file(path) for path in paths]):
        return None
    result = {}
    with np.load(paths[0], allow_pickle=False) as actual, np.load(
        paths[1], allow_pickle=False
    ) as reference:
        audit.check(
            "numeric",
            set(actual.files) == set(schema)
            and (
                set(schema) <= set(reference.files)
                if reference_superset
                else set(reference.files) == set(schema)
            ),
            "incomplete NPZ output keys",
        )
        for key, (shape, dtype) in schema.items():
            if key not in actual.files or key not in reference.files:
                continue
            a, b = actual[key], reference[key]
            good = a.shape == b.shape == shape and str(a.dtype) == str(b.dtype) == dtype
            finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
            error = float(np.max(np.abs(a - b), initial=0)) if good and finite else None
            close = bool(good and finite and np.allclose(a, b, rtol=2e-4, atol=2e-5))
            result[key] = {
                "shape": list(a.shape),
                "dtype": str(a.dtype),
                "finite": finite,
                "max_absolute_error": error,
                "passed": close,
            }
            audit.check("numeric", close, "complete-array mismatch: " + key)
        if dense and {"mps_state", "dense_state"} <= set(actual.files) & set(
            reference.files
        ):
            for name, group in (("jittor", actual), ("pytorch", reference)):
                audit.check(
                    "numeric",
                    np.allclose(
                        group["mps_state"], group["dense_state"], rtol=2e-4, atol=2e-5
                    )
                    and np.isclose(
                        np.sum(np.abs(group["mps_state"]) ** 2), 1, rtol=2e-4, atol=2e-5
                    ),
                    name + ": dense state/norm mismatch",
                )
    return {"rtol": 2e-4, "atol": 2e-5, "outputs": result}


def arrays(audit, paths, schema, *, dense=False, reference_superset=False):
    try:
        return _compare_arrays(
            audit, paths, schema, dense=dense, reference_superset=reference_superset
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        message = f"invalid NPZ: {type(error).__name__}: {error}"
        audit.check("numeric", False, message)
        return {"error": message}


def _statistics(audit, worker, request, backend):
    if not worker or not request:
        return None
    samples = np.asarray(worker.get("samples_s", []), dtype=float)
    warmup = np.asarray(worker.get("warmup_samples_s", []), dtype=float)
    good = (
        samples.ndim == 1 and len(samples) == request.get("repeat") and len(samples) > 1
    )
    good = good and bool(np.isfinite(samples).all() and (samples > 0).all())
    audit.check("timing", good, backend + ": invalid samples/count")
    audit.check(
        "timing",
        warmup.ndim == 1
        and len(warmup) == request.get("warmup")
        and bool(np.isfinite(warmup).all() and (warmup > 0).all()),
        backend + ": invalid warmup",
    )
    for key in ("first_call_s", "setup_s"):
        value = worker.get(key)
        audit.check(
            "timing",
            type(value) in (int, float) and math.isfinite(value) and value > 0,
            backend + ": missing/nonpositive " + key,
        )
    if not good:
        return None
    result = {
        "count": len(samples),
        "p50_s": float(np.percentile(samples, 50)),
        "p90_s": float(np.percentile(samples, 90)),
        "mean_s": float(np.mean(samples)),
        "max_s": float(np.max(samples)),
        "max_sample_1based": int(np.argmax(samples)) + 1,
        "first_call_s": worker.get("first_call_s"),
        "setup_s": worker.get("setup_s"),
        "warmup_samples_s": worker.get("warmup_samples_s"),
    }
    for key in ("p50_s", "p90_s"):
        stored = worker.get(key)
        audit.check(
            "timing",
            type(stored) in (int, float)
            and math.isfinite(stored)
            and np.isclose(stored, result[key], rtol=1e-12, atol=1e-15),
            backend + ": stale " + key,
        )
    return result


def statistics(audit, worker, request, backend):
    try:
        return _statistics(audit, worker, request, backend)
    except (TypeError, ValueError) as error:
        audit.check("timing", False, f"{backend}: invalid timing payload: {error}")
        return None


def stages(audit, log):
    if not audit.file(log):
        return None
    events = [
        dict(stage=match[1], event=match[2])
        for match in re.finditer(
            r"^\[performance\] stage=([^ ]+) event=(begin|end)$",
            log.read_text(errors="replace"),
            re.M,
        )
    ]
    open_stages = []
    for event in events:
        if event["event"] == "begin":
            open_stages.append(event["stage"])
        elif event["stage"] in open_stages:
            open_stages.remove(event["stage"])
    return {
        "events": events,
        "last_marker": events[-1] if events else None,
        "unfinished_stages": open_stages,
        "scope": "Coarse current-worker boundaries only; no per-sample or compile/deadlock attribution.",
    }


def formal(state, case, workload, round_id, baseline, global_issues):
    label = f"perf-r{round_id}-{case}-{workload}"
    audit, out = Audit(label), state / label
    for issue in global_issues:
        audit.check("source", False, issue)
    request = audit.read(out / "request.json")
    receipt = audit.read(state / (label + ".done.json"))
    report = audit.read(out / "report.json")
    record = report.get("workloads", {}).get(workload, {})
    workers = {
        backend: audit.read(out / f"{workload}-{backend}.json")
        for backend in ("jittor", "pytorch")
    }
    schema = output_schema(case, workload)
    receipt_gate(audit, receipt, baseline)
    request_gate(audit, request, out, case, workload, round_id)
    if request and report:
        audit.check(
            "protocol", report.get("config") == request, "report/request mismatch"
        )
    stats, progress = {}, {}
    for backend, worker in workers.items():
        worker_gate(audit, worker, request, baseline, backend, workload, schema)
        stats[backend] = statistics(audit, worker, request, backend)
        progress[backend] = stages(audit, out / f"{workload}-{backend}.log")
        if worker and report:
            reported = dict(record.get(backend, {}))
            reported.pop("process_wall_s", None)
            audit.check("artifacts", worker == reported, f"report/{backend} mismatch")
    if all(workers.values()):
        for key in (
            "input_sha256",
            "tensorcircuit",
            "device",
            "affinity",
            "threads",
            "precision",
            "output_shapes",
            "versions",
        ):
            audit.check(
                "protocol",
                workers["jittor"].get(key) == workers["pytorch"].get(key),
                "cross-framework metadata: " + key,
            )
        for backend, worker in workers.items():
            for package in ("numpy", "scipy", "tensorcircuit-ng", "tensornetwork-ng"):
                value = worker.get("versions", {}).get(package)
                audit.check(
                    "protocol",
                    isinstance(value, str) and bool(value.strip()),
                    backend + ": missing dependency " + package,
                )
    numeric = arrays(
        audit, [out / f"{workload}-{name}.npz" for name in workers], schema
    )
    dense = (
        arrays(
            audit,
            [out / f"{workload}-{name}-dense-validation.npz" for name in workers],
            output_schema(case, workload, dense=True),
            dense=True,
        )
        if case.startswith("mps")
        else None
    )
    own_dense = None
    if case.startswith("mps"):
        own_dense = {
            name: arrays(
                audit,
                [
                    out / f"{workload}-{name}.npz",
                    out / f"{workload}-{name}-dense-validation.npz",
                ],
                schema,
                reference_superset=True,
            )
            for name in workers
        }
    comparison = record.get("comparison", {})
    if report:
        audit.check(
            "numeric",
            comparison.get("status") == "passed",
            "recorded comparison: " + str(comparison.get("status")),
        )
    observed = {
        name: record.get(name, {}).get("status", worker.get("status", "missing"))
        for name, worker in workers.items()
    }
    timed_out = receipt.get("timeout") is True or "timeout" in observed.values()
    failed = receipt.get("exit_code") not in (None, 0) or any(
        value in ("failed", "unavailable") for value in observed.values()
    )
    observation = (
        "timeout"
        if timed_out
        else "failed" if failed else "complete" if receipt else "pending"
    )
    audit.verify_artifacts()
    ratios = None
    if audit.valid and all(stats.values()):
        ratios = {
            key.removesuffix("_s"): stats["jittor"][key] / stats["pytorch"][key]
            for key in ("p50_s", "p90_s", "mean_s", "max_s")
        }
        for key in ("p50", "p90"):
            audit.check(
                "timing",
                math.isclose(
                    comparison.get(key + "_jittor_over_pytorch", -1),
                    ratios[key],
                    rel_tol=1e-12,
                ),
                "stale recorded ratio: " + key,
            )
        if not audit.valid:
            ratios = None
    return audit.finish(
        observation,
        case=case,
        workload=workload,
        round=round_id,
        statistics=stats,
        jittor_over_pytorch=ratios,
        worker_statuses=observed,
        recorded_comparison=comparison,
        complete_output_comparison=numeric,
        dense_validation_comparison=dense,
        own_backend_dense_output_comparison=own_dense,
        progress=progress,
        launcher={key: receipt.get(key) for key in ("exit_code", "timeout", "seconds")},
    )


def aggregation_failure(state, case, workload, round_id, error):
    """Keep launcher/worker failure evidence even for malformed audit inputs."""
    label = f"perf-r{round_id}-{case}-{workload}"
    audit = Audit(label)
    receipt = audit.read(state / (label + ".done.json"))
    report = audit.read(state / label / "report.json")
    workloads = report.get("workloads", {})
    record = workloads.get(workload, {}) if isinstance(workloads, dict) else {}
    statuses = {
        name: (
            record.get(name, {}).get("status", "missing")
            if isinstance(record, dict) and isinstance(record.get(name, {}), dict)
            else "malformed"
        )
        for name in ("jittor", "pytorch")
    }
    observed = (
        "timeout"
        if receipt.get("timeout") is True or "timeout" in statuses.values()
        else (
            "failed"
            if receipt.get("exit_code") not in (None, 0)
            or "failed" in statuses.values()
            else "unknown"
        )
    )
    message = f"{type(error).__name__}: {error}"
    audit.check("artifacts", False, "aggregation error: " + message)
    return audit.finish(
        observed,
        case=case,
        workload=workload,
        round=round_id,
        aggregation_error=message,
        jittor_over_pytorch=None,
        worker_statuses=statuses,
        launcher={key: receipt.get(key) for key in ("exit_code", "timeout", "seconds")},
    )


def environment_gate(audit, state, baseline):
    """Require the corrected installed smoke, not the earlier print-error run."""
    expected_file = str(CORE / "python/jittor/__init__.py")
    preflight = audit.read(state / "performance-environment-preflight.json")
    audit.file(state / "performance-requirements.txt")
    audit.check(
        "source",
        preflight.get("python") == PYTHON
        and preflight.get("cwd") == str(PLUGIN)
        and preflight.get("jittor_spec") == expected_file
        and preflight.get("expected_spec") == expected_file
        and preflight.get("framework_imported") is False
        and preflight.get("jittor_direct_url")
        == {"url": CORE.as_uri(), "dir_info": {"editable": True}}
        and preflight.get("cleared_environment")
        == dict.fromkeys(
            ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT"), True
        ),
        "dedicated interpreter/source preflight did not pass",
    )
    label = "performance-installed-smoke-verified"
    receipt = audit.read(state / (label + ".done.json"))
    audit.check(
        "completion",
        receipt.get("label") == label
        and type(receipt.get("exit_code")) is int
        and receipt["exit_code"] == 0
        and receipt.get("timeout") is False,
        "corrected installed-environment smoke is missing or failed",
    )
    audit.check(
        "source",
        receipt.get("before") == receipt.get("after") == baseline
        and receipt.get("source_unchanged") is True
        and receipt.get("launcher_sha256") == LAUNCHER_SHA
        and receipt.get("command", [])[:3] == [PYTHON, "-B", "-c"],
        "corrected installed smoke used a different interpreter/source",
    )
    hardware = receipt.get("hardware_before", {})
    audit.check(
        "device",
        hardware == receipt.get("hardware_after")
        and hardware.get("boundary_valid") is True
        and hardware.get("processes") == ""
        and hardware.get("identity", "").startswith(GPU_UUID + ",")
        and GPU1_UUID + "," in hardware.get("identity", ""),
        "corrected installed smoke has invalid GPU identity/idle boundaries",
    )
    log = state / (label + ".log")
    records = []
    if audit.file(log):
        for line in log.read_text().splitlines():
            if line.startswith('{"python":'):
                try:
                    records.append(json.loads(line))
                except ValueError:
                    audit.check("artifacts", False, "malformed smoke output JSON")
    observed = records[0] if len(records) == 1 else {}
    audit.check(
        "source",
        observed.get("python") == PYTHON
        and observed.get("file") == expected_file
        and observed.get("cache", "").startswith(CACHE + "/")
        and "/809778f7f99b/" in observed.get("cache", ""),
        "corrected installed smoke did not report the actual new core/cache",
    )
    audit.check(
        "device",
        observed.get("location") == "device"
        and type(observed.get("device_id")) is int
        and observed["device_id"] == 0
        and observed.get("value") == [1.0, 1.0],
        "corrected installed smoke did not confirm physical GPU0/value",
    )
    return {"label": label, "preflight": preflight, "observation": observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=CASES,
        default=["mps4", "dense12", "solve32b4", "mps12"],
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if {"jittor", "torch", "cupy", "tensorcircuit"}.intersection(sys.modules):
        raise RuntimeError("Auditor must run in a framework-free process")
    global np
    import numpy as np

    state = args.state.resolve()
    output = args.output.absolute()
    if (
        output.is_symlink()
        or output.resolve().parent != state
        or not re.fullmatch(r"performance-summary(?:-[a-z0-9_-]+)?\.json", output.name)
    ):
        raise ValueError("Output must be STATE/performance-summary[-label].json")
    anchor_audit = Audit("frozen-anchor")
    anchor = anchor_audit.read(state / "smoke-cuda.done.json")
    baseline = anchor.get("before", {})
    anchor_audit.check(
        "source",
        bool(baseline)
        and baseline == anchor.get("after")
        and anchor.get("source_unchanged") is True
        and anchor.get("exit_code") == 0
        and anchor.get("timeout") is False,
        "missing/failed/unstable source anchor",
    )
    for key, value in {
        "core_head": CORE_HEAD,
        "core_tree": CORE_TREE,
        "core_status": "",
        "plugin_head": PLUGIN_HEAD,
        "tc_head": TC_HEAD,
    }.items():
        anchor_audit.check(
            "source", baseline.get(key) == value, "unexpected anchor " + key
        )
    anchor_audit.check(
        "source",
        baseline.get("runtime_hashes", {}).get("src/jittor_tensorcircuit/backend.py")
        == RUNTIME,
        "unexpected plugin runtime hash",
    )
    for name, digest in TOOL_HASHES.items():
        path = PLUGIN / "tools/performance" / name
        if anchor_audit.file(path):
            anchor_audit.check(
                "source", sha(path) == digest, "maintained tool changed: " + name
            )
    if anchor_audit.file(state / "run.py"):
        anchor_audit.check(
            "source",
            sha(state / "run.py") == LAUNCHER_SHA,
            "STATE launcher changed after receipt pin",
        )
    if anchor_audit.file(state / "performance.py"):
        anchor_audit.check(
            "source",
            sha(state / "performance.py") == PERFORMANCE_DRIVER_SHA,
            "formal performance driver changed after protocol pin",
        )
    environment = environment_gate(anchor_audit, state, baseline)
    global_issues = [
        issue for issues in anchor_audit.issues.values() for issue in issues
    ]
    global_issues.extend(
        "missing anchor/tool: " + path for path in anchor_audit.missing
    )
    planned = {
        (rnd, case, workload)
        for rnd in (1, 2)
        for case in args.cases
        for workload in CASES[case][2]
    }
    for path in state.glob("perf-r[12]-*"):
        match = re.fullmatch(r"perf-r([12])-([^-]+)-(.+)", path.name)
        if (
            path.is_dir()
            and match
            and match[2] in CASES
            and match[3] in CASES[match[2]][2]
        ):
            planned.add((int(match[1]), match[2], match[3]))
    rows = []
    for rnd, case, workload in sorted(planned):
        try:
            rows.append(formal(state, case, workload, rnd, baseline, global_issues))
        except Exception as error:
            rows.append(aggregation_failure(state, case, workload, rnd, error))
    result = {
        "schema_version": 1,
        "state": str(state),
        "device": "cuda:0",
        "gpu_uuid": GPU_UUID,
        "baseline": baseline,
        "anchor_audit": anchor_audit.finish(),
        "installed_environment": environment,
        "global_issues": global_issues,
        "generator_sha256": sha(Path(__file__)),
        "formal": rows,
        "summary": dict(Counter(row["status"] for row in rows)),
        "ratio_definition": "Jittor/PyTorch, <1 faster; all timed samples, no filtering, no cross-round pooling.",
        "first_call_scope": "Preserved separately from steady-state ratios; includes workload cold work with evolving process-shared cache.",
        "source_scope": "Every pair exactly matches the frozen source snapshot, including existing dirty documentation status; tool hashes checked separately.",
        "device_scope": "Workers synchronize/check physical input/output placement before host fetch. UUID and idle checks bracket launches, not continuous exclusivity.",
        "historical_scope": "No new/old core A/B or causal acceleration multiplier. Old reports are separate historical observations only.",
        "profile_scope": "No profile or trace-instrumented sample is included in these formal ratios.",
        "rejected_environment_scope": "The actively terminated old-editable attempt under rejected-performance-environment is separate evidence, not a formal row, a 900-second timeout, or an explanation of historical 10-31 timeouts. Formal rows require the dedicated 11-01 performance interpreter and actual d373 module provenance.",
        "array_scope": "Full exported final outputs/gradients, plus untimed MPS dense states/gradients. First/final equality is enforced inside the pinned worker; every timed step is synchronized/device-checked but its arrays are not separately exported.",
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "summary": result["summary"],
                "global_issues": global_issues,
            }
        )
    )
    return int(args.strict and any(row["status"] != "passed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
