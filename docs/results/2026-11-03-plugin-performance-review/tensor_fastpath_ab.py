"""Serial matched-source Jittor A/B; historical Torch is a numerical oracle only.

The same current performance worker, interpreter, inputs, dependencies and CUDA
profile run both plugin sources. Each arm has a fresh process, warmup=3 and
repeat=30. Round 2 reverses workload and arm order. Compilation caches are shared;
first_call is not a cold-cache measurement. Ratios are descriptive, not a claim
of statistical significance or a new Jittor/PyTorch performance comparison.

The unmodified worker checks full first/final arrays and actual CUDA placement
on every call; it persists final arrays, not first-call arrays or every sample's
arrays. This orchestrator independently checks saved final arrays, sample
statistics, execution/source metadata and spectral reconstruction/orthogonality.
It does not create or patch a candidate checkout. Running main starts workers;
importing this module only loads Python/NumPy helpers, not tensor frameworks.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np


STATE = Path(__file__).resolve().parent
OLD_STATE = STATE.parent / "plugin-closeout-20261103.aon0T8"
BASELINE_HEAD = "ef66b6cb38bee75a57e4ccd503a5c04b0bcb5a33"
GROUPS = {"cumsum_value_and_grad": "scan", "vqe_vvag": "pauli-batching",
          "vqe_vvag_native": "pauli-batching", "eigh": "eigh",
          "eigh_value_and_grad": "eigh"}
SCOPE = "plugin candidate/baseline CUDA A/B; historical Torch arrays only, no historical timing ratios"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validation = load("tensor_fastpath_validation", STATE / "run.py")
runner = load("tensor_fastpath_runner", validation.PLUGIN / "tools/performance/run.py")
worker = load("tensor_fastpath_worker_helpers", validation.PLUGIN / "tools/performance/worker.py")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def gpu_snapshot():
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
         "--format=csv,noheader"], text=True,
    ).strip()
    if processes:
        raise AssertionError("GPU already has active compute processes: " + processes)
    return inventory


def runtime_snapshot(path):
    path = path.resolve()
    if Path(git(path, "rev-parse", "--show-toplevel")).resolve() != path:
        raise ValueError("plugin source must be a Git checkout root")
    directory = path / "src/jittor_tensorcircuit"
    if not (directory / "__init__.py").is_file():
        raise ValueError("missing plugin runtime")
    return {"path": str(path), "revision": git(path, "rev-parse", "HEAD"),
            "tree": git(path, "rev-parse", "HEAD^{tree}"),
            "status": git(path, "status", "--porcelain", "--untracked-files=all").splitlines(),
            "runtime_sha256": {p.relative_to(directory).as_posix(): digest(p)
                               for p in sorted(directory.rglob("*.py"))}}


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def compare_arrays(actual, expected, workload, precision):
    required = runner.required_outputs(workload)
    if set(actual) != required or set(expected) != required:
        raise AssertionError("missing or unexpected full output arrays")
    rtol, atol = (2e-8, 2e-9) if precision == "complex128" else (2e-4, 2e-5)
    errors = {}
    for key in sorted(required):
        a, b = actual[key], expected[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(("shape/dtype mismatch", key))
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise AssertionError(("nonfinite full output", key))
        if a.dtype.kind in "biu":
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
        errors[key] = float(np.max(np.abs(a - b), initial=0))
    return {"passed": True, "rtol": rtol, "atol": atol, "max_absolute_errors": errors}


def timing_statistics(result):
    for key, length in (("samples_s", 30), ("warmup_samples_s", 3)):
        values = np.asarray(result[key], dtype=np.float64)
        if values.shape != (length,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise AssertionError(("invalid timing samples", key))
    samples = np.asarray(result["samples_s"], dtype=np.float64)
    first = float(result["first_call_s"])
    if not np.isfinite(first) or first <= 0:
        raise AssertionError("invalid first-call timing")
    statistics = {"p50_s": float(np.percentile(samples, 50)),
                  "p90_s": float(np.percentile(samples, 90)),
                  "mean_s": float(np.mean(samples)), "max_s": float(np.max(samples))}
    for key in ("p50_s", "p90_s"):
        if not np.isclose(result[key], statistics[key], rtol=1e-12, atol=1e-15):
            raise AssertionError(("reported statistic differs from raw samples", key))
    return statistics


def metadata_match(left, right, workload, *, same_backend):
    keys = ["workload", "input_sha256", "tensorcircuit", "device", "affinity", "threads",
            "versions", "precision", "matrix_layout", "output_shapes"]
    if same_backend:
        keys += ["backend", "execution", "framework_version", "framework_file", "python",
                 "executable", "runtime_environment", "batching"]
    for key in keys:
        if left.get(key) != right.get(key):
            raise AssertionError(("metadata mismatch", key))
    if same_backend:
        for key in ("plugin_mode", "plugin_version", "core_source", "vmap_native_opt_in"):
            if left["provenance"].get(key) != right["provenance"].get(key):
                raise AssertionError(("provenance mismatch", key))
    error = runner.execution_mismatch(left, right, workload, "inference")
    if error:
        raise AssertionError(error)


def check_result(result, prefix, config, source, main_source, workload):
    if (result.get("status") != "ok" or result.get("backend") != "jittor"
            or result.get("workload") != workload or result.get("device") != "cuda"
            or result.get("precision") != config["dtype"]
            or result.get("input_sha256") != config["input_sha256"]
            or result.get("threads") != 1 or result.get("affinity") != list(range(40, 48))):
        raise AssertionError("worker contract mismatch")
    if result.get("repeatability") != "first and final complete outputs/gradients match":
        raise AssertionError("missing worker first/final complete-array gate")
    if result["tensorcircuit"]["revision"] != config["tensorcircuit_revision"]:
        raise AssertionError("TensorCircuit revision mismatch")
    provenance = result["provenance"]
    selected = provenance["plugin_source"]
    expected_fields = {key: source[key] for key in ("path", "revision", "tree", "status")}
    if any(selected.get(key) != value for key, value in expected_fields.items()):
        raise AssertionError("worker used unexpected plugin checkout/provenance")
    if (provenance.get("plugin_mode") != "source-candidate"
            or provenance["plugin_source_sha256"] != source["runtime_sha256"]
            or Path(provenance["plugin_file"]).resolve() != Path(source["path"]) / "src/jittor_tensorcircuit/__init__.py"
            or provenance["core_source"] != {"revision": main_source["core"], "tree": main_source["core_tree"]}
            or provenance["vmap_native_opt_in"] != (workload == "vqe_vvag_native")
            or not Path(result["framework_file"]).resolve().is_relative_to(validation.CORE.resolve())):
        raise AssertionError("worker runtime hash/core/vmap provenance mismatch")
    output = arrays(prefix.with_suffix(".npz"))
    worker.validate_output_arrays(output, workload, config["dtype"])
    if result["output_shapes"] != {key: list(value.shape) for key, value in output.items()}:
        raise AssertionError("full output shapes do not match metadata")
    error = runner.execution_mismatch(result, result, workload, "inference")
    if error:
        raise AssertionError(error)
    with np.load(config["input_file"], allow_pickle=False) as inputs:
        if workload.startswith("cumsum"):
            worker.validate_scan(output, inputs["left"], config["scan_axis"], rtol=2e-4, atol=2e-5)
        if workload.startswith("eigh"):
            factors = arrays(prefix.with_name(prefix.name + "-spectral-validation").with_suffix(".npz"))
            worker.validate_output_arrays(factors, "eigh", config["dtype"])
            spectral = worker.validate_spectral(factors, inputs["eigh_matrix"], rtol=2e-4, atol=2e-5)
            if "spectral_reconstruction_max_abs" not in result["validation"]:
                raise AssertionError("missing worker spectral-validation metadata")
            if workload == "eigh":
                compare_arrays(output, factors, "eigh", config["dtype"])
        else:
            spectral = None
    return {"statistics": timing_statistics(result), "spectral_recheck": spectral}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workloads", nargs="+", choices=tuple(GROUPS), default=list(GROUPS))
    parser.add_argument("--timeout", type=int, default=1200, help="seconds per isolated worker")
    args = parser.parse_args()
    if len(set(args.workloads)) != len(args.workloads) or args.timeout < 1:
        parser.error("unique workloads and positive timeout required")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.output.name):
        parser.error("output basename must be a simple label")
    args.candidate, args.output = args.candidate.resolve(), args.output.resolve()
    if args.candidate == validation.PLUGIN.resolve():
        parser.error("candidate must be a separate checkout")
    sources = {"baseline": runtime_snapshot(validation.PLUGIN), "candidate": runtime_snapshot(args.candidate)}
    if any(source["revision"] != BASELINE_HEAD for source in sources.values()):
        parser.error("both checkouts must retain the frozen ef66b6cb HEAD")
    if set(sources["baseline"]["runtime_sha256"]) != set(sources["candidate"]["runtime_sha256"]):
        parser.error("candidate runtime module set differs from baseline")
    changes = [key for key, value in sources["baseline"]["runtime_sha256"].items()
               if sources["candidate"]["runtime_sha256"][key] != value]
    if not changes:
        parser.error("candidate has no runtime changes")
    args.output.mkdir(parents=True, exist_ok=False)
    main_source = validation.snapshot()
    gpu_inventory = gpu_snapshot()
    scripts = {str(path): digest(path) for path in (
        Path(__file__), STATE / "run.py", OLD_STATE / "run.py",
        validation.PLUGIN / "tools/performance/run.py", validation.PLUGIN / "tools/performance/worker.py")}
    summary = {"scope": SCOPE, "protocol": "fresh serial arm processes; reverse arms/workloads in round2; shared cache; warmup3/repeat30",
               "baseline_candidate_sources": sources, "changed_runtime_files": changes,
               "main_source": main_source, "gpu_inventory": gpu_inventory,
               "gpu_exclusivity_scope": "idle compute-process checks before and after each isolated worker; not continuous external-process monitoring",
               "script_sha256": scripts, "jobs": [], "pairs": [], "accepted": False,
               "audit_boundary": "all raw timing samples and final arrays rechecked; first/final full-array and per-call actual-device assertions executed inside unchanged worker"}
    summary_path = args.output / "summary.json"
    write_json(summary_path, summary)
    artifacts, configs, oracles = {}, {}, {}
    try:
        oracle_directory = args.output / "historical-oracle"
        oracle_directory.mkdir()
        for workload in args.workloads:
            original = OLD_STATE / ("plugin-formal-r1-expanded-r2-" + GROUPS[workload])
            request = original / "request.json"
            config = json.loads(request.read_text())
            if (config["device"], config["dtype"], config["warmup"], config["repeat"], config["threads"], config["forward_mode"]) != ("cuda", "complex64", 3, 30, 1, "inference"):
                raise AssertionError("historical request no longer matches the fixed protocol")
            if config["jittor_tree"] != main_source["core_tree"] or config["tensorcircuit_revision"] != main_source["tensorcircuit"]:
                raise AssertionError("historical request dependency sources differ")
            if digest(config["input_file"]) != config["input_sha256"]:
                raise AssertionError("historical input hash mismatch")
            input_copy = args.output / (GROUPS[workload] + "-inputs.npz")
            if not input_copy.exists():
                shutil.copy2(config["input_file"], input_copy)
            shutil.copy2(request, oracle_directory / (workload + "-request.json"))
            for suffix in (".json", ".npz", ".log"):
                shutil.copy2(original / (workload + "-pytorch" + suffix), oracle_directory / (workload + "-pytorch" + suffix))
            if workload.startswith("eigh"):
                shutil.copy2(original / (workload + "-pytorch-spectral-validation.npz"), oracle_directory / (workload + "-pytorch-spectral-validation.npz"))
            oracle = json.loads((oracle_directory / (workload + "-pytorch.json")).read_text())
            if oracle["status"] != "ok" or oracle["backend"] != "pytorch" or oracle["input_sha256"] != config["input_sha256"]:
                raise AssertionError("invalid historical numerical oracle")
            config.update(input_file=str(input_copy), output=str(args.output))
            configs[workload], oracles[workload] = config, oracle
            for path in (request, Path(json.loads(request.read_text())["input_file"]), input_copy,
                         *oracle_directory.glob(workload + "-*")):
                artifacts[str(path)] = digest(path)

        # Use run.py's isolated profile and PGID lifecycle, plus the current
        # performance worker's thread/shim/TF32 policy identically for both arms.
        original_environment = validation.base.environment
        overrides = runner.worker_environment("jittor", next(iter(configs.values())))

        def environment(device, purpose="unit"):
            env = original_environment(device, purpose)
            for key in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTHONHASHSEED",
                        "NVIDIA_TF32_OVERRIDE", "JITTOR_TORCH_SHIM"):
                env[key] = overrides[key]
            return env

        validation.base.environment = environment
        measured = {}
        for round_number in (1, 2):
            workloads = args.workloads if round_number == 1 else list(reversed(args.workloads))
            order = ("baseline", "candidate") if round_number == 1 else ("candidate", "baseline")
            for workload in workloads:
                directory = args.output / f"r{round_number}-{workload}"
                directory.mkdir()
                arms = {}
                for arm in order:
                    if gpu_snapshot() != gpu_inventory:
                        raise AssertionError("GPU inventory changed before worker")
                    if (validation.snapshot() != main_source
                            or runtime_snapshot(args.candidate) != sources["candidate"]
                            or any(digest(path) != value for path, value in {**scripts, **artifacts}.items())):
                        raise AssertionError("source or input/oracle changed before worker")
                    config = {**configs[workload], "plugin_source": sources[arm]["path"]}
                    request = directory / (arm + "-request.json")
                    write_json(request, config)
                    request_hash = digest(request)
                    prefix = directory / (workload + "-" + arm)
                    label = f"tensor-fastpath-{args.output.name}-r{round_number}-{workload}-{arm}"
                    code = validation.execute(label, [str(validation.PYTHON), str(validation.PLUGIN / "tools/performance/worker.py"),
                                                       str(request), "jittor", workload, str(prefix)],
                                              device="cuda", purpose="performance", timeout=args.timeout)
                    receipt_path = STATE / (label + ".json")
                    if gpu_snapshot() != gpu_inventory:
                        raise AssertionError("GPU inventory changed after worker")
                    receipt = json.loads(receipt_path.read_text())
                    shutil.copy2(receipt_path, prefix.with_name(prefix.name + "-receipt.json"))
                    shutil.copy2(STATE / (label + ".log"), prefix.with_suffix(".log"))
                    stable = (runtime_snapshot(args.candidate) == sources["candidate"]
                              and runtime_snapshot(validation.PLUGIN) == sources["baseline"]
                              and validation.snapshot() == main_source
                              and all(digest(path) == value for path, value in {**scripts, **artifacts}.items())
                              and digest(request) == request_hash)
                    job = {"round": round_number, "workload": workload, "arm": arm, "label": label,
                           "request_sha256": request_hash, "exit_status": code,
                           "receipt": str(prefix.with_name(prefix.name + "-receipt.json")),
                           "source_stable": stable, "accepted": False}
                    summary["jobs"].append(job)
                    write_json(summary_path, summary)
                    if (code or receipt["exit_code"] != 0 or receipt["timeout"] or not receipt["source_unchanged"]
                            or receipt["before"] != main_source or receipt["after"] != main_source or not stable):
                        raise AssertionError("worker failed, timed out or source changed")
                    result = json.loads(prefix.with_suffix(".json").read_text())
                    checked = check_result(result, prefix, config, sources[arm], main_source, workload)
                    metadata_match(result, oracles[workload], workload, same_backend=False)
                    oracle_comparison = compare_arrays(arrays(prefix.with_suffix(".npz")),
                                                       arrays(oracle_directory / (workload + "-pytorch.npz")), workload, config["dtype"])
                    if workload.startswith("eigh"):
                        factor_path = prefix.with_name(prefix.name + "-spectral-validation").with_suffix(".npz")
                        oracle_factors = arrays(oracle_directory / (workload + "-pytorch-spectral-validation.npz"))
                        with np.load(config["input_file"], allow_pickle=False) as inputs:
                            worker.validate_spectral(oracle_factors, inputs["eigh_matrix"], rtol=2e-4, atol=2e-5)
                        checked["spectral_oracle_comparison"] = compare_arrays(arrays(factor_path), oracle_factors, "eigh", config["dtype"])
                    job.update(accepted=True, oracle_comparison=oracle_comparison, **checked)
                    arms[arm] = (result, prefix, checked["statistics"])
                    write_json(summary_path, summary)
                baseline, candidate = arms["baseline"], arms["candidate"]
                metadata_match(candidate[0], baseline[0], workload, same_backend=True)
                comparison = compare_arrays(arrays(candidate[1].with_suffix(".npz")), arrays(baseline[1].with_suffix(".npz")), workload, configs[workload]["dtype"])
                summary["pairs"].append({"round": round_number, "workload": workload, "order": list(order),
                                         "array_comparison": comparison, "statistics": {arm: value[2] for arm, value in arms.items()},
                                         "first_call_s": {arm: value[0]["first_call_s"] for arm, value in arms.items()}})
                measured[round_number, workload] = arms
                write_json(summary_path, summary)
        for workload in args.workloads:
            for arm in ("baseline", "candidate"):
                first, second = measured[1, workload][arm], measured[2, workload][arm]
                metadata_match(first[0], second[0], workload, same_backend=True)
                compare_arrays(arrays(first[1].with_suffix(".npz")), arrays(second[1].with_suffix(".npz")), workload, configs[workload]["dtype"])
        if (len(summary["jobs"]) != 4 * len(args.workloads) or len(summary["pairs"]) != 2 * len(args.workloads)
                or validation.snapshot() != main_source or runtime_snapshot(args.candidate) != sources["candidate"]
                or any(digest(path) != value for path, value in {**scripts, **artifacts}.items())):
            raise AssertionError("incomplete sequence or final source instability")
        for pair in summary["pairs"]:
            pair["candidate_over_baseline"] = {metric: pair["statistics"]["candidate"][metric] / pair["statistics"]["baseline"][metric]
                                               for metric in ("p50_s", "p90_s", "mean_s", "max_s")}
        summary.update(accepted=True, artifacts_sha256=artifacts,
                       interpretation="candidate/baseline >1 is slower; descriptive only, no statistical-significance claim; no historical Torch timing used")
    except Exception as error:
        summary.update(accepted=False, error=f"{type(error).__name__}: {error}", artifacts_sha256=artifacts)
        write_json(summary_path, summary)
        raise
    write_json(summary_path, summary)
    print(json.dumps({"accepted": summary["accepted"], "pairs": len(summary["pairs"]), "summary": str(summary_path)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
