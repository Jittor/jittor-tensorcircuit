"""Correctness-gated ordinary-Var native/doubling scan A/B, never a Torch ratio.

The suite uses a new process for each algorithm and reverses both algorithm
and case order in round 2. The compilation cache is deliberately shared;
first_call_s is therefore not an isolated cold-cache measurement.

This isolates the scan algorithm: both arms omit the public K.cumsum input,
axis and promotion wrapper. AD uses the same backend.value_and_grad wrapper.
Do not report these ratios as complete public-plugin before/after speedups;
the maintained performance harness measures public K.cumsum against Torch.
The native arm is the raw core scan, not the adapter's CPU widened-accumulator
guard. Its intended performance claim is CUDA only; CPU results, if requested,
must not be relabeled as measurements of the guarded adapter implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("suite", "native", "doubling"), default="suite"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--dtype", choices=("float32", "complex64"), default="complex64"
    )
    parser.add_argument("--shape", type=int, nargs=2, default=(2, 3))
    parser.add_argument("--workload", choices=("forward", "ad"), default="forward")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.repeat < 2 or args.warmup < 1 or min(args.shape) < 1:
        parser.error("repeat >= 2, warmup >= 1 and nonempty shapes are required")
    return args


def source_info(module):
    path = Path(module.__file__).resolve()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(path.parent), *args], text=True
        ).strip()

    root = Path(git("rev-parse", "--show-toplevel"))
    files = {
        p.relative_to(root).as_posix(): sha256(p)
        for p in sorted(path.parent.rglob("*.py"))
    }
    return {
        "root": str(root),
        "module": str(path),
        "revision": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "status": git("status", "--porcelain", "--untracked-files=all"),
        "python_sha256": files,
    }


def make_input(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    data = rng.normal(0.02, 0.2, size=shape)
    if dtype == "complex64":
        data = data + 1j * rng.normal(0.01, 0.2, size=shape)
    return (data / np.sqrt(shape[-1])).astype(dtype)


def references(data, workload):
    # Widened accumulation is independent of both device scan implementations.
    wide = data.astype(np.complex128 if np.iscomplexobj(data) else np.float64)
    cumulative = np.cumsum(wide, axis=-1)
    if workload == "forward":
        return {"value": cumulative.astype(data.dtype)}
    gradient = 2 * np.flip(np.cumsum(np.flip(cumulative, -1), axis=-1), -1)
    loss = np.asarray(np.real(cumulative.conj() * cumulative).sum(), dtype=np.float32)
    return {"value": loss, "gradient": gradient.astype(data.dtype)}


def errors(actual, expected):
    checks = {}
    for name, reference in expected.items():
        value = actual[name]
        shape_equal = value.shape == reference.shape
        finite = bool(np.isfinite(value).all())
        checks[name] = {
            "shape_equal": shape_equal,
            "dtype_equal": value.dtype == reference.dtype,
            "finite": finite,
            "max_absolute_error": (
                float(np.max(np.abs(value - reference)))
                if shape_equal and finite
                else None
            ),
            "allclose": shape_equal
            and finite
            and bool(np.allclose(value, reference, rtol=2e-5, atol=2e-6)),
        }
    passed = all(
        item["shape_equal"]
        and item["dtype_equal"]
        and item["finite"]
        and item["allclose"]
        for item in checks.values()
    )
    return {"passed": passed, "checks": checks, "rtol": 2e-5, "atol": 2e-6}


def run_worker(args):
    import jittor as jt
    import jittor_tensorcircuit as plugin
    import tensorcircuit as tc

    from jittor_tensorcircuit import backend as implementation

    args.output.mkdir(parents=True, exist_ok=False)
    jt.flags.use_cuda = int(args.device == "cuda")
    plugin.enable()
    backend = tc.set_backend("jittor")
    core_source, plugin_source = source_info(jt), source_info(plugin)
    runtime_hash = sha256(implementation.__file__)
    script_hash = sha256(__file__)
    if core_source["revision"] != "d373fc34b4a1ad692d43ef104a4ebd9a501279f7":
        raise RuntimeError("The scan A/B must use the frozen d373fc34b core")
    data = make_input(tuple(args.shape), args.dtype, args.seed)
    np.savez(args.output / "input.npz", input=data)
    input_hash = hashlib.sha256(data.tobytes()).hexdigest()
    x = backend.convert_to_tensor(data)
    x = backend.device_move(x, "gpu:0" if args.device == "cuda" else "cpu")
    x.start_grad()
    jt.sync([x], device_sync=True, weak_sync=False)
    expected_device = "device" if args.device == "cuda" else "cpu"
    if x.location() != expected_device:
        raise AssertionError(("input device", x.location(), expected_device))
    source_flag = int(jt.flags.use_cuda)

    def scan(value):
        if args.mode == "native":
            return jt.cumsum(value, dim=-1)
        result = value
        offset = 1
        shape = tuple(value.shape)
        while offset < shape[-1]:
            coordinates = [f"i{axis}" for axis in range(len(shape))]
            coordinates[-1] = f"i{len(shape) - 1}-{offset}"
            result = (
                result + result.reindex(shape, coordinates, overflow_value=0)
            ).stop_fuse()
            offset *= 2
        return result

    def loss(value):
        scanned = scan(value)
        return backend.sum(backend.real(backend.conj(scanned) * scanned))

    invoke = backend.value_and_grad(loss) if args.workload == "ad" else scan
    expected = references(data, args.workload)
    device_checks = []

    def once():
        start = time.perf_counter()
        result = invoke(x)
        values = list(result) if isinstance(result, tuple) else [result]
        jt.sync(values, device_sync=True, weak_sync=False)
        elapsed = time.perf_counter() - start
        packed = dict(zip(expected, values))
        metadata = {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "location": value.location(),
                "device_id": int(value.device_id),
            }
            for name, value in packed.items()
        }
        for name, item in metadata.items():
            if (
                item["location"] != expected_device
                or tuple(item["shape"]) != expected[name].shape
                or item["dtype"] != str(expected[name].dtype)
            ):
                raise AssertionError(("output contract", name, item))
            if args.device == "cuda" and item["device_id"] != 0:
                raise AssertionError(("unexpected logical GPU", item))
        if int(jt.flags.use_cuda) != source_flag:
            raise AssertionError("scan changed the process device flag")
        device_checks.append(metadata)
        return elapsed, packed

    print(
        json.dumps(
            {
                "stage": "first-call",
                "mode": args.mode,
                "shape": args.shape,
                "dtype": args.dtype,
                "workload": args.workload,
            }
        ),
        flush=True,
    )
    first_call, first_result = once()
    first_arrays = {
        name: np.array(backend.numpy(value), copy=True)
        for name, value in first_result.items()
    }
    np.savez(args.output / "first-arrays.npz", **first_arrays)
    np.savez(args.output / "reference.npz", **expected)
    first_gate = errors(first_arrays, expected)
    if not first_gate["passed"]:
        write_json(args.output / "rejected-first-call.json", first_gate)
        raise AssertionError(first_gate)
    # Materialize original inputs after result host fetches, outside timing.
    x = backend.device_move(x, "gpu:0" if args.device == "cuda" else "cpu")
    jt.sync([x], device_sync=True, weak_sync=False)
    warmup = [once()[0] for _ in range(args.warmup)]
    samples = []
    for _ in range(args.repeat):
        elapsed, final_result = once()
        samples.append(elapsed)
    final_arrays = {name: backend.numpy(value) for name, value in final_result.items()}
    final_gate = errors(final_arrays, expected)
    repeat_gate = errors(final_arrays, first_arrays)
    np.savez(args.output / "arrays.npz", **final_arrays)
    stable_source = (
        core_source == source_info(jt)
        and plugin_source == source_info(plugin)
        and runtime_hash == sha256(implementation.__file__)
        and script_hash == sha256(__file__)
    )
    accepted = final_gate["passed"] and repeat_gate["passed"] and stable_source
    report = {
        "schema_version": 1,
        "scope": "scan algorithm only; common public K.cumsum wrapper omitted",
        "mode": args.mode,
        "device": args.device,
        "dtype": args.dtype,
        "shape": list(args.shape),
        "workload": args.workload,
        "seed": args.seed,
        "input_sha256": input_hash,
        "script_sha256": script_hash,
        "plugin_runtime_sha256": runtime_hash,
        "core_source": core_source,
        "plugin_source": plugin_source,
        "python": platform.python_version(),
        "jittor_version": jt.__version__,
        "numpy_version": np.__version__,
        "affinity": sorted(os.sched_getaffinity(0)),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "CUDA_VISIBLE_DEVICES",
                "JITTOR_HOME",
                "cache_name",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "nvcc_path",
            )
        },
        "trainability": "trainable input for both forward and AD",
        "cache_policy": "fresh process, shared preexisting compilation cache; not isolated cold-cache",
        "first_call_s": first_call,
        "warmup_samples_s": warmup,
        "samples_s": samples,
        "p50_s": float(np.percentile(samples, 50)),
        "p90_s": float(np.percentile(samples, 90)),
        "mean_s": float(np.mean(samples)),
        "max_s": float(np.max(samples)),
        "all_device_checks": device_checks,
        "first_gate": first_gate,
        "final_gate": final_gate,
        "repeat_gate": repeat_gate,
        "source_stable": stable_source,
        "accepted": accepted,
    }
    write_json(args.output / "result.json", report)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "mode",
                    "shape",
                    "dtype",
                    "workload",
                    "p50_s",
                    "p90_s",
                    "first_call_s",
                    "accepted",
                )
            }
        ),
        flush=True,
    )
    return 0 if accepted else 1


def run_suite(args):
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [
        (shape, dtype, workload)
        for shape in ((2, 3), (32, 4099))
        for dtype in ("float32", "complex64")
        for workload in ("forward", "ad")
    ]
    pairs = []

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupt)
    for round_index in range(2):
        current_cases = cases if round_index == 0 else list(reversed(cases))
        order = ("doubling", "native") if round_index == 0 else ("native", "doubling")
        for shape, dtype, workload in current_cases:
            case_id = f"r{round_index + 1}-{shape[0]}x{shape[1]}-{dtype}-{workload}"
            reports = {}
            failures = []
            for mode in order:
                output = args.output / f"{case_id}-{mode}"
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--mode",
                    mode,
                    "--output",
                    str(output),
                    "--device",
                    args.device,
                    "--dtype",
                    dtype,
                    "--shape",
                    *map(str, shape),
                    "--workload",
                    workload,
                    "--warmup",
                    str(args.warmup),
                    "--repeat",
                    str(args.repeat),
                    "--seed",
                    str(args.seed),
                ]
                print(
                    json.dumps({"stage": "worker", "case": case_id, "mode": mode}),
                    flush=True,
                )
                with (args.output / f"{case_id}-{mode}.log").open("w") as log:
                    process = subprocess.Popen(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    try:
                        code = process.wait(timeout=args.timeout)
                    except subprocess.TimeoutExpired:
                        code = "timeout"
                    finally:
                        if process.poll() is None:
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait()
                if code == 0 and (output / "result.json").is_file():
                    reports[mode] = json.loads((output / "result.json").read_text())
                else:
                    failures.append({"mode": mode, "returncode": code})
            pair = {
                "case": case_id,
                "round": round_index + 1,
                "order": order,
                "failures": failures,
                "accepted": False,
            }
            if len(reports) == 2:
                native, doubling = reports["native"], reports["doubling"]
                invariants = (
                    "input_sha256",
                    "script_sha256",
                    "plugin_runtime_sha256",
                    "core_source",
                    "plugin_source",
                    "dtype",
                    "shape",
                    "workload",
                    "device",
                    "affinity",
                    "environment",
                )
                mismatch = [key for key in invariants if native[key] != doubling[key]]
                with np.load(
                    args.output / f"{case_id}-native" / "arrays.npz"
                ) as archive:
                    native_arrays = {name: archive[name] for name in archive.files}
                with np.load(
                    args.output / f"{case_id}-doubling" / "arrays.npz"
                ) as archive:
                    doubling_arrays = {name: archive[name] for name in archive.files}
                pair["array_comparison"] = errors(native_arrays, doubling_arrays)
                pair["invariant_mismatches"] = mismatch
                pair["accepted"] = (
                    native["accepted"]
                    and doubling["accepted"]
                    and not mismatch
                    and pair["array_comparison"]["passed"]
                )
                if pair["accepted"]:
                    pair["native_over_doubling"] = {
                        metric: native[metric] / doubling[metric]
                        for metric in ("p50_s", "p90_s", "mean_s", "max_s")
                    }
                    pair["first_call_s"] = {
                        mode: report["first_call_s"] for mode, report in reports.items()
                    }
            pairs.append(pair)
            write_json(
                args.output / "summary.json",
                {
                    "pairs": pairs,
                    "scope": "scan algorithm only; not a full public-plugin before/after ratio",
                    "passed": sum(pair["accepted"] for pair in pairs),
                    "expected_pairs": 16,
                    "complete": len(pairs) == 16,
                },
            )
            print(json.dumps(pair), flush=True)
    return 0 if len(pairs) == 16 and all(pair["accepted"] for pair in pairs) else 1


if __name__ == "__main__":
    arguments = args_parser()
    raise SystemExit(
        run_suite(arguments) if arguments.mode == "suite" else run_worker(arguments)
    )
