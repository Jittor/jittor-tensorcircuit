"""Offline profile audit: complete numerical outputs, never new speed ratios.

Run with the existing NumPy-only-capable acceptance interpreter. This module
never imports tensor frameworks, executes workers, or changes measured files.
The default twelve profiles must all finish before an accepted report is possible.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

GROUPS = {
    "eigh": "eigh",
    "eigh_value_and_grad": "eigh",
    "cumsum": "scan",
    "cumsum_value_and_grad": "scan",
    "vqe_vvag": "pauli-batching",
    "vqe_vvag_native": "pauli-batching",
}
MODES = ("python", "native")
RTOL, ATOL = 2e-4, 2e-5
CORE = "d373fc34b4a1ad692d43ef104a4ebd9a501279f7"


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reject_constant(item):
    raise AuditError("Nonfinite JSON token: " + item)


def read_json(path, artifacts):
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    value = json.loads(raw, parse_constant=reject_constant)
    require(path.read_bytes() == raw, f"Artifact changed during read: {path}")
    artifacts[str(path)] = hashlib.sha256(raw).hexdigest()
    return value


def read_arrays(path, artifacts):
    path = Path(path).resolve(strict=True)
    before = digest(path)
    with np.load(path, allow_pickle=False) as data:
        require(len(data.files) == len(set(data.files)), f"Duplicate NPZ keys: {path}")
        arrays = {key: np.array(data[key], copy=True) for key in data.files}
    require(digest(path) == before, f"Artifact changed during read: {path}")
    artifacts[str(path)] = before
    return arrays


def required_outputs(workload):
    if workload == "eigh":
        return {"eigenvalues", "eigenvectors"}
    if workload == "cumsum":
        return {"value"}
    return {"value", "gradient"}


def compare_arrays(actual, expected, keys):
    require(set(actual) == set(expected) == keys, "Missing or unexpected output keys")
    errors = {}
    for key in sorted(keys):
        left, right = actual[key], expected[key]
        require(left.shape == right.shape, f"Shape mismatch: {key}")
        require(left.dtype == right.dtype, f"Dtype mismatch: {key}")
        require(
            np.isfinite(left).all() and np.isfinite(right).all(), f"Nonfinite: {key}"
        )
        np.testing.assert_allclose(left, right, rtol=RTOL, atol=ATOL)
        errors[key] = float(np.max(np.abs(left - right), initial=0))
    return errors


def check_dtypes(arrays, workload):
    require(set(arrays) == required_outputs(workload), "Unexpected result family")
    for key, array in arrays.items():
        is_complex = (
            workload == "cumsum"
            or key == "eigenvectors"
            or (key == "gradient" and workload.startswith(("eigh", "cumsum")))
        )
        require(
            array.dtype == np.dtype("complex64" if is_complex else "float32"),
            f"Public dtype contract failed: {key}",
        )
        require(np.isfinite(array).all(), f"Nonfinite output: {key}")
        if key == "gradient":
            require(np.any(np.abs(array) > 1e-8), "Degenerate zero gradient")


def check_execution(result, workload):
    mode = result.get("execution", {})
    gradient = workload not in ("eigh", "cumsum")
    require(mode.get("requested_forward_mode") == "inference", "Wrong requested mode")
    require(
        mode.get("effective_mode") == ("value-and-grad" if gradient else "inference"),
        "Wrong effective mode",
    )
    require(mode.get("grad_enabled_during_call") is gradient, "Wrong global AD mode")
    inputs, outputs = mode.get("input_requires_grad"), mode.get("output_requires_grad")
    require(isinstance(inputs, list) and inputs, "Missing input trainability")
    require(
        isinstance(outputs, dict) and set(outputs) == required_outputs(workload),
        "Missing output trainability",
    )
    flags = list(inputs)
    for values in outputs.values():
        require(isinstance(values, list) and values, "Invalid output trainability")
        flags.extend(values)
    require(all(type(flag) is bool for flag in flags), "Nonboolean trainability")
    # AD flags need not agree across frameworks: Torch's returned gradient may
    # be detached while Jittor deliberately preserves higher-order connection.
    if not gradient:
        require(not any(flags), "Inference unexpectedly tracks gradients")


def check_spectral(factors, matrix):
    check_dtypes(factors, "eigh")
    values, vectors = factors["eigenvalues"], factors["eigenvectors"]
    require(
        values.shape == matrix.shape[:-1] and vectors.shape == matrix.shape,
        "Invalid complete spectral shapes",
    )
    require(np.all(np.diff(values, axis=-1) > 0), "Eigenvalue degeneracy/order changed")
    adjoint = vectors.swapaxes(-1, -2).conj()
    rebuilt = (vectors * values[..., None, :]) @ adjoint
    gram = adjoint @ vectors
    identity = np.broadcast_to(np.eye(values.shape[-1]), gram.shape)
    np.testing.assert_allclose(rebuilt, matrix, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(gram, identity, rtol=RTOL, atol=ATOL)
    return {
        "reconstruction_max_abs": float(np.max(np.abs(rebuilt - matrix))),
        "orthogonality_max_abs": float(np.max(np.abs(gram - identity))),
    }


def check_scan(arrays, matrix, axis):
    expected = np.cumsum(matrix, axis=axis)
    if "gradient" in arrays:
        loss = np.asarray(np.sum(np.abs(expected) ** 2))
        gradient = 2 * np.flip(
            np.cumsum(np.flip(expected, axis=axis), axis=axis), axis=axis
        )
        reference = {"value": loss, "gradient": gradient}
    else:
        reference = {"value": expected}
    return compare_arrays(arrays, reference, set(reference))


def check_current_source(source, plugin):
    require(
        source.get("core") == CORE and source.get("core_status") == "",
        "Core baseline changed",
    )
    paths = sorted(
        path
        for directory in ("src", "tests", "tools")
        for path in (plugin / directory).rglob("*.py")
        if "__pycache__" not in path.parts
    )
    current = {str(path.relative_to(plugin)): digest(path) for path in paths}
    require(
        current == source.get("files"),
        "Current runtime/test/tool source differs from profiles",
    )
    for repository, key in (
        (plugin, "plugin"),
        (plugin.parent / "tensorcircuit-ng", "tensorcircuit"),
    ):
        revision = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
        ).strip()
        require(revision == source.get(key), f"Current {key} revision changed")


def audit_one(state, baseline, source, workload, mode, job, artifacts):
    prefix = state / "profiles" / (workload + "-" + mode)
    old_dir = baseline / ("plugin-formal-r1-expanded-r2-" + GROUPS[workload])
    original_path = old_dir / "request.json"
    original = read_json(original_path, artifacts)
    request = read_json(str(prefix) + ".request.json", artifacts)
    diagnostic = read_json(str(prefix) + ".profile.json", artifacts)
    worker = read_json(str(prefix) + ".json", artifacts)
    oracle = read_json(old_dir / (workload + "-pytorch.json"), artifacts)
    label = "profile-" + workload.replace("_", "-") + "-" + mode
    receipt = read_json(state / (label + ".json"), artifacts)
    require(
        job
        == {
            "label": label,
            "exit_code": 0,
            "source_unchanged": True,
            "prefix": str(prefix),
            "request": str(original_path),
        },
        "Sequence job metadata mismatch",
    )
    require(
        receipt.get("exit_code") == 0
        and receipt.get("timeout") is False
        and receipt.get("source_unchanged") is True,
        "Profile process failed/timed out/drifted",
    )
    require(
        receipt.get("before") == receipt.get("after") == source,
        "Receipt source mismatch",
    )
    require(
        diagnostic.get("status") == "ok"
        and diagnostic.get("sources_unchanged") is True,
        "Profile failed or source changed",
    )
    require(
        diagnostic.get("backend") == "jittor"
        and diagnostic.get("workload") == workload
        and diagnostic.get("mode") == mode
        and diagnostic.get("steps") == 10
        and diagnostic.get("formal_comparison") is False,
        "Profile protocol mismatch",
    )
    require(
        diagnostic.get("validation")
        == "profile final complete outputs match uninstrumented outputs",
        "Missing profile complete-output check",
    )
    require(
        diagnostic.get("request") == str(prefix) + ".request.json"
        and diagnostic.get("worker_result") == str(prefix) + ".json",
        "Profile result path mismatch",
    )
    expected = copy.deepcopy(original)
    expected.update(
        warmup=max(3, original["warmup"]),
        repeat=max(3, original["repeat"]),
        workloads=[workload],
    )
    expected["profile_diagnostic"] = {
        "original_request": str(original_path),
        "original_request_sha256": digest(original_path),
        "mode": mode,
        "steps": 10,
        "formal_comparison": False,
    }
    require(
        request == expected,
        "Profile changed the original numerical/environment request",
    )
    require(
        request["repeat"] == 30 and request["warmup"] == 3,
        "Unexpected baseline sample count",
    )
    plugin = Path(request["plugin_source"]).resolve()
    tool_paths = {
        "original_request": original_path,
        "profile_tool": plugin / "tools/performance/profile_workload.py",
        "worker_tool": plugin / "tools/performance/worker.py",
        "runner_tool": plugin / "tools/performance/run.py",
    }
    require(
        set(diagnostic.get("sources", {})) == set(tool_paths),
        "Missing profile source hashes",
    )
    for key, path in tool_paths.items():
        require(
            diagnostic["sources"][key] == {"path": str(path), "sha256": digest(path)},
            f"Profile tool/source hash mismatch: {key}",
        )
    input_path = Path(request["input_file"])
    require(digest(input_path) == request["input_sha256"], "Input checksum changed")
    inputs = read_arrays(input_path, artifacts)
    for result, backend in ((worker, "jittor"), (oracle, "pytorch")):
        require(
            result.get("status") == "ok"
            and result.get("backend") == backend
            and result.get("workload") == workload,
            "Incomplete/wrong worker",
        )
        require(
            result.get("precision") == "complex64"
            and result.get("device") == "cuda"
            and result.get("threads") == request["threads"] == 1
            and result.get("input_sha256") == request["input_sha256"],
            "Worker contract mismatch",
        )
        check_execution(result, workload)
    for key in (
        "input_sha256",
        "tensorcircuit",
        "device",
        "affinity",
        "threads",
        "versions",
    ):
        require(
            worker.get(key) == oracle.get(key) and worker.get(key) is not None,
            f"Oracle metadata mismatch: {key}",
        )
    require(
        worker["versions"]
        == {
            "numpy": "1.26.4",
            "scipy": "1.17.1",
            "tensorcircuit-ng": "1.8.0",
            "tensornetwork-ng": "0.5.1",
        },
        "Missing or changed dependency versions",
    )
    require(
        worker["affinity"] == receipt["affinity"] == list(range(40, 48)),
        "Affinity mismatch",
    )
    require(
        worker["tensorcircuit"]["revision"] == source["tensorcircuit"],
        "TC source mismatch",
    )
    provenance = worker["provenance"]
    require(
        provenance["core_source"]
        == {"revision": source["core"], "tree": source["core_tree"]},
        "Jittor source mismatch",
    )
    require(
        provenance["plugin_mode"] == "source-candidate"
        and provenance["plugin_source"]["path"] == str(plugin)
        and provenance["plugin_source"]["revision"] == source["plugin"],
        "Plugin source mismatch",
    )
    module_dir = plugin / "src/jittor_tensorcircuit"
    expected_hashes = {
        name.removeprefix("src/jittor_tensorcircuit/"): value
        for name, value in source["files"].items()
        if name.startswith("src/jittor_tensorcircuit/")
    }
    require(
        provenance.get("plugin_source_sha256") == expected_hashes,
        "Plugin module hash mismatch",
    )
    require(
        Path(provenance["plugin_file"]).resolve() == module_dir / "__init__.py",
        "Wrong plugin import",
    )
    core_root = Path(worker["framework_file"]).resolve().parents[2]
    for option, expected_revision in (
        ("HEAD", source["core"]),
        ("HEAD^{tree}", source["core_tree"]),
    ):
        actual = subprocess.check_output(
            ["git", "-C", str(core_root), "rev-parse", option], text=True
        ).strip()
        require(actual == expected_revision, "Current Jittor checkout mismatch")
    require(
        not subprocess.check_output(
            ["git", "-C", str(core_root), "status", "--porcelain"], text=True
        ).strip(),
        "Current Jittor checkout is dirty",
    )
    torch_root = Path(request["torch_python"]).parent.parent.resolve()
    require(
        Path(oracle["framework_file"]).resolve().is_relative_to(torch_root)
        and oracle["framework_version"] == "2.5.1+cu121",
        "Wrong historical Torch CUDA source",
    )
    require(
        provenance.get("vmap_native_opt_in") is (workload == "vqe_vvag_native"),
        "Native/loop path mismatch",
    )
    timing = diagnostic.get("baseline_timing", {})
    require(
        timing and all(worker.get(key) == value for key, value in timing.items()),
        "Baseline timing mutated",
    )
    require(
        len(timing.get("samples_s", [])) == 30
        and len(timing.get("warmup_samples_s", [])) == 3,
        "Incomplete uninstrumented baseline samples",
    )
    require(
        all(np.isfinite(value) and value > 0 for value in timing["samples_s"]),
        "Invalid baseline sample",
    )
    arrays = read_arrays(str(prefix) + ".npz", artifacts)
    profiled = read_arrays(str(prefix) + ".profile.npz", artifacts)
    reference = read_arrays(old_dir / (workload + "-pytorch.npz"), artifacts)
    for value in (arrays, profiled, reference):
        check_dtypes(value, workload)
    require(
        worker["output_shapes"]
        == {key: list(value.shape) for key, value in arrays.items()},
        "Recorded output shapes disagree with arrays",
    )
    require(
        oracle["output_shapes"]
        == {key: list(value.shape) for key, value in reference.items()},
        "Recorded oracle shapes disagree with arrays",
    )
    errors = {
        "baseline_vs_torch": compare_arrays(
            arrays, reference, required_outputs(workload)
        ),
        "profile_vs_torch": compare_arrays(
            profiled, reference, required_outputs(workload)
        ),
        "profile_vs_baseline": compare_arrays(
            profiled, arrays, required_outputs(workload)
        ),
    }
    extra = {}
    if workload.startswith("eigh"):
        factors = read_arrays(str(prefix) + "-spectral-validation.npz", artifacts)
        old_factors = read_arrays(
            old_dir / (workload + "-pytorch-spectral-validation.npz"), artifacts
        )
        extra["spectral"] = check_spectral(factors, inputs["eigh_matrix"])
        check_spectral(old_factors, inputs["eigh_matrix"])
        errors["complete_factors_vs_torch"] = compare_arrays(
            factors, old_factors, required_outputs("eigh")
        )
        if workload == "eigh":
            check_spectral(arrays, inputs["eigh_matrix"])
            check_spectral(profiled, inputs["eigh_matrix"])
    if workload.startswith("cumsum"):
        extra["scan_baseline_numpy"] = check_scan(
            arrays, inputs["left"], request["scan_axis"]
        )
        extra["scan_profile_numpy"] = check_scan(
            profiled, inputs["left"], request["scan_axis"]
        )
    report = diagnostic["report"]
    if mode == "native":
        require(report.get("truncated") is False, "Truncated native attribution")
        require(
            isinstance(report.get("op_stats"), list) and report["op_stats"],
            "Missing native op stats",
        )
        require(isinstance(report.get("kernel_stats"), list), "Missing kernel stats")
        require(
            report.get("device_timing_available") is (report.get("device") is not None),
            "Inconsistent native device timing flag",
        )
        trace = Path(str(prefix) + ".trace.json")
        require(trace.is_file() and trace.stat().st_size > 0, "Missing native trace")
        artifacts[str(trace)] = digest(trace)
    else:
        require(
            report.get("device_timing_available") is False,
            "Python profile claimed device timing",
        )
        require(
            report.get("top_self") and report.get("top_cumulative"),
            "Missing Python attribution",
        )
        raw_profile = Path(str(prefix) + ".prof")
        require(
            raw_profile.is_file() and raw_profile.stat().st_size > 0,
            "Missing raw Python profile",
        )
        artifacts[str(raw_profile)] = digest(raw_profile)
    return {
        "workload": workload,
        "mode": mode,
        "accepted": True,
        "prefix": str(prefix),
        "oracle": str(old_dir / (workload + "-pytorch.npz")),
        "input_sha256": request["input_sha256"],
        "profile_steps": diagnostic["steps"],
        "max_absolute_errors": errors,
        "independent_checks": extra,
        "device_timing_available": report["device_timing_available"],
        "attribution_scope": (
            "instrumented kernel/host"
            if report["device_timing_available"]
            else "host/Python only"
        ),
    }


def audit(state, baseline):
    artifacts, issues, results = {}, [], []
    sequence = read_json(state / "profile-sequence.json", artifacts)
    require(
        sequence.get("final_source_unchanged") is True, "Profile sequence source drift"
    )
    source = sequence["source"]
    jobs = sequence.get("jobs", [])
    labels = [
        "profile-" + workload.replace("_", "-") + "-" + mode
        for workload in GROUPS
        for mode in MODES
    ]
    require(
        len(jobs) == len(labels) and {job["label"] for job in jobs} == set(labels),
        "Missing or duplicate profile jobs",
    )
    old_audit = read_json(baseline / "plugin-formal-r1-measurements.json", artifacts)
    require(
        old_audit.get("accepted") is True and old_audit.get("issues") == [],
        "Historical oracle audit failed",
    )
    by_label = {job["label"]: job for job in jobs}
    plugin = Path(
        read_json(Path(jobs[0]["request"]), artifacts)["plugin_source"]
    ).resolve()
    check_current_source(source, plugin)
    for workload in GROUPS:
        for mode in MODES:
            label = "profile-" + workload.replace("_", "-") + "-" + mode
            try:
                results.append(
                    audit_one(
                        state,
                        baseline,
                        source,
                        workload,
                        mode,
                        by_label[label],
                        artifacts,
                    )
                )
            except (
                AuditError,
                AssertionError,
                KeyError,
                TypeError,
                ValueError,
                OSError,
                subprocess.CalledProcessError,
            ) as error:
                issues.append(f"{label}: {type(error).__name__}: {error}")
                results.append({"workload": workload, "mode": mode, "accepted": False})
    check_current_source(source, plugin)
    for path, fingerprint in artifacts.items():
        require(
            digest(path) == fingerprint, f"Artifact changed during whole audit: {path}"
        )
    return {
        "accepted": not issues,
        "issues": issues,
        "profiles": results,
        "artifacts_sha256": artifacts,
        "source": source,
    }


class SyntheticTests(unittest.TestCase):
    def test_equal_complete_arrays(self):
        array = {"value": np.array([1 + 2j], np.complex64)}
        self.assertEqual(compare_arrays(array, array, {"value"}), {"value": 0})

    def test_bad_arrays_rejected(self):
        expected = {"value": np.array([1 + 2j], np.complex64)}
        cases = [
            {},
            {"value": expected["value"].reshape(1, 1)},
            {"value": expected["value"].astype(np.complex128)},
            {"value": np.array([np.nan], np.complex64)},
            {"value": expected["value"] + 1},
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(
                (AuditError, AssertionError)
            ):
                compare_arrays(case, expected, {"value"})

    def test_real_eigenvalues_required(self):
        with self.assertRaises(AuditError):
            check_dtypes(
                {
                    "eigenvalues": np.array([1], np.complex64),
                    "eigenvectors": np.ones((1, 1), np.complex64),
                },
                "eigh",
            )

    def test_zero_gradient_rejected(self):
        with self.assertRaises(AuditError):
            check_dtypes(
                {
                    "value": np.array(1, np.float32),
                    "gradient": np.zeros(2, np.complex64),
                },
                "eigh_value_and_grad",
            )

    def test_spectral_full_reconstruction(self):
        factors = {
            "eigenvalues": np.array([[1, 3]], np.float32),
            "eigenvectors": np.eye(2, dtype=np.complex64)[None],
        }
        matrix = np.diag(np.array([1, 3], np.complex64))[None]
        self.assertEqual(check_spectral(factors, matrix)["reconstruction_max_abs"], 0)
        with self.assertRaises(AssertionError):
            check_spectral(factors, matrix + 1)

    def test_spectral_degeneracy_rejected(self):
        with self.assertRaises(AuditError):
            check_spectral(
                {
                    "eigenvalues": np.array([1, 1], np.float32),
                    "eigenvectors": np.eye(2, dtype=np.complex64),
                },
                np.eye(2, dtype=np.complex64),
            )

    def test_scan_gradient(self):
        matrix = np.array([[1 + 2j, 2 - 1j]], np.complex64)
        scan = np.cumsum(matrix, axis=-1)
        gradient = 2 * np.flip(np.cumsum(np.flip(scan, axis=-1), axis=-1), axis=-1)
        arrays = {"value": np.asarray(np.sum(np.abs(scan) ** 2)), "gradient": gradient}
        self.assertEqual(check_scan(arrays, matrix, -1)["gradient"], 0)
        arrays["gradient"] = arrays["gradient"].conj()
        with self.assertRaises(AssertionError):
            check_scan(arrays, matrix, -1)

    def test_inference_and_ad_contracts(self):
        inference = {
            "execution": {
                "requested_forward_mode": "inference",
                "effective_mode": "inference",
                "input_requires_grad": [False],
                "output_requires_grad": {"value": [False]},
                "grad_enabled_during_call": False,
            }
        }
        check_execution(inference, "cumsum")
        inference["execution"]["grad_enabled_during_call"] = True
        with self.assertRaises(AuditError):
            check_execution(inference, "cumsum")
        ad = {
            "execution": {
                "requested_forward_mode": "inference",
                "effective_mode": "value-and-grad",
                "input_requires_grad": [True],
                "output_requires_grad": {"value": [True], "gradient": [False]},
                "grad_enabled_during_call": True,
            }
        }
        check_execution(ad, "eigh_value_and_grad")
        ad["execution"]["effective_mode"] = "inference"
        with self.assertRaises(AuditError):
            check_execution(ad, "eigh_value_and_grad")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    require(
        not {"jittor", "torch", "tensorcircuit"}.intersection(sys.modules),
        "Framework unexpectedly imported",
    )
    if args.self_test:
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(SyntheticTests)
        )
        return 0 if result.wasSuccessful() else 1
    state = args.state.resolve(strict=True)
    baseline = (
        args.baseline_root or state.parent / "plugin-closeout-20261103.aon0T8"
    ).resolve(strict=True)
    output = (args.output or state / "profile-audit.json").absolute()
    require(
        not output.exists() and not output.is_symlink(),
        f"Refusing to overwrite: {output}",
    )
    try:
        result = audit(state, baseline)
    except (
        AuditError,
        AssertionError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
        subprocess.CalledProcessError,
    ) as error:
        result = {
            "accepted": False,
            "issues": [f"{type(error).__name__}: {error}"],
            "profiles": [],
        }
    result.update(
        audit_script_sha256=digest(__file__),
        formal_comparison=False,
        rtol=RTOL,
        atol=ATOL,
        scope=[
            "Offline reads only; no framework, GPU, or benchmark execution",
            "Full baseline and final profiled arrays compared with historical matching-input Torch",
            "eigh factors: full dtype/shape, reconstruction, orthogonality and Torch comparison",
            "cumsum: additionally checked against NumPy forward/analytic full gradient",
            "Profile intermediate steps have original device checks, not saved numerical snapshots",
            "eigh AD factor artifact is a separate untimed computation; profiled AD retains complete value/gradient",
            "Device residency and execution observations are from original workers, not replayed offline",
            "Python/native instrumentation includes input/output metadata checks outside baseline timers",
            "Historical Torch times are never combined with these profiles into new performance ratios",
            "Shared performance cache; first-call is not strict cold-cache",
            "Native profiles lacking device timing are explicitly host-only",
        ],
    )
    require(
        not {"jittor", "torch", "tensorcircuit"}.intersection(sys.modules),
        "Framework unexpectedly imported",
    )
    with output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "output": str(output),
                "accepted": result["accepted"],
                "issues": result["issues"],
            }
        )
    )
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
