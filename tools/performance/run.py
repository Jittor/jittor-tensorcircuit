"""Run correctness-gated, process-isolated TensorCircuit performance comparisons."""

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

DEFAULT_WORKLOADS = ("matmul", "vqe_forward", "vqe_value_and_grad", "vqe_vvag")
WORKLOADS = DEFAULT_WORKLOADS + ("vqe_vvag_native",)
JITTOR_TREE = "e0d9446028b39d63d5028837db4971c89c6686ef"
TC_REVISION = "e606e50b3b692315ea67f8c9da0378094570e77c"


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jittor-python", required=True, type=Path)
    parser.add_argument("--torch-python", required=True, type=Path)
    parser.add_argument("--tensorcircuit-source", type=Path)
    parser.add_argument(
        "--plugin-source",
        type=Path,
        help="Explicit candidate plugin checkout (not installed-wheel beta acceptance)",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New result directory"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--cuda-visible-device", default="0", help="One GPU index or UUID"
    )
    parser.add_argument(
        "--workloads", nargs="+", choices=WORKLOADS, default=DEFAULT_WORKLOADS
    )
    parser.add_argument("--nqubits", type=positive_int, default=4)
    parser.add_argument("--depth", type=positive_int, default=2)
    parser.add_argument("--batch", type=positive_int, default=2)
    parser.add_argument("--matrix-size", type=positive_int, default=64)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--warmup", type=positive_int, default=2)
    parser.add_argument("--repeat", type=positive_int, default=10)
    parser.add_argument("--timeout", type=positive_int, default=1800)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--jittor-tree", default=JITTOR_TREE)
    parser.add_argument("--tensorcircuit-revision", default=TC_REVISION)
    args = parser.parse_args(argv)
    if args.nqubits < 2:
        parser.error("--nqubits must be at least 2")
    if "," in args.cuda_visible_device or not args.cuda_visible_device.strip():
        parser.error("--cuda-visible-device must select exactly one GPU")
    return args


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_inputs(path, config):
    rng = np.random.default_rng(config["seed"])
    n, depth, batch, size = (
        config[k] for k in ("nqubits", "depth", "batch", "matrix_size")
    )
    matrices = [
        (
            (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size)))
            / size**0.5
        ).astype(np.complex64)
        for _ in range(2)
    ]
    params = rng.uniform(0.05, 0.35, size=(batch, depth, 2, n)).astype(np.float32)
    np.savez(path, left=matrices[0], right=matrices[1], params=params)


def worker_environment(backend, config):
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT"):
        env.pop(key, None)
    if backend == "pytorch":
        # Do not inject the Jittor toolkit or Torch compatibility shim into the oracle.
        for key in tuple(env):
            if key.startswith(("JT_BUILD_", "JITTOR_", "JTCUDA_")):
                env.pop(key)
        for key in (
            "nvcc_path",
            "conv_opt",
            "CUDA_HOME",
            "CUDA_PATH",
            "CPATH",
            "LD_LIBRARY_PATH",
            "LIBRARY_PATH",
        ):
            env.pop(key, None)
    env.update(
        CUDA_VISIBLE_DEVICES=(
            config["cuda_visible_device"] if config["device"] == "cuda" else ""
        ),
        OMP_NUM_THREADS=str(config["threads"]),
        OMP_THREAD_LIMIT=str(config["threads"]),
        MKL_NUM_THREADS=str(config["threads"]),
        OPENBLAS_NUM_THREADS=str(config["threads"]),
        NUMEXPR_NUM_THREADS=str(config["threads"]),
        PYTHONHASHSEED="0",
        NVIDIA_TF32_OVERRIDE="0",
    )
    if backend == "jittor":
        env["JITTOR_TORCH_SHIM"] = "0"
        if config["device"] == "cpu":
            env["JT_BUILD_NVCC_PATH"] = ""
            env.pop("nvcc_path", None)
    return env


def run_worker(python, backend, workload, request, directory, config):
    prefix = directory / f"{workload}-{backend}"
    result_path = prefix.with_suffix(".json")
    command = [
        str(python),
        str(Path(__file__).with_name("worker.py")),
        str(request),
        backend,
        workload,
        str(prefix),
    ]
    started = time.perf_counter()
    with prefix.with_suffix(".log").open("w", encoding="utf8") as log:
        try:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=worker_environment(backend, config),
                start_new_session=True,
            )
        except OSError as error:
            return {"status": "unavailable", "error": str(error), "command": command}
        try:
            returncode = process.wait(timeout=config["timeout"])
        except subprocess.TimeoutExpired:
            # Kill only the process group created for this worker, including compilers.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return {
                "status": "timeout",
                "timeout_s": config["timeout"],
                "log": str(prefix.with_suffix(".log")),
            }
    if returncode or not result_path.is_file():
        return {
            "status": "failed",
            "returncode": returncode,
            "log": str(prefix.with_suffix(".log")),
        }
    result = json.loads(result_path.read_text(encoding="utf8"))
    result["process_wall_s"] = time.perf_counter() - started
    return result


def compare_results(jittor, pytorch, directory, workload):
    if any(result.get("status") != "ok" for result in (jittor, pytorch)):
        return {"status": "not_compared", "reason": "A worker did not complete"}
    for key in ("input_sha256", "tensorcircuit", "device", "affinity", "threads"):
        if jittor[key] != pytorch[key]:
            return {"status": "incomparable", "reason": f"Mismatched {key}"}
    for package in ("numpy", "scipy", "tensorcircuit-ng", "tensornetwork-ng"):
        versions = []
        for name, result in (("jittor", jittor), ("pytorch", pytorch)):
            metadata = result.get("versions")
            version = metadata.get(package) if isinstance(metadata, dict) else None
            if not isinstance(version, str) or not version.strip():
                return {
                    "status": "incomparable",
                    "reason": f"Missing dependency version: {package} ({name})",
                }
            versions.append(version)
        if versions[0] != versions[1]:
            return {
                "status": "incomparable",
                "reason": f"Mismatched dependency version: {package}",
            }
    errors = {}
    with (
        np.load(directory / f"{workload}-jittor.npz") as actual,
        np.load(directory / f"{workload}-pytorch.npz") as expected,
    ):
        keys = (
            {"value", "gradient"}
            if workload in ("vqe_value_and_grad", "vqe_vvag", "vqe_vvag_native")
            else {"value"}
        )
        if set(actual.files) != keys or set(expected.files) != keys:
            return {
                "status": "incorrect",
                "reason": "Required outputs are missing or differ",
            }
        for key in actual.files:
            a, b = actual[key], expected[key]
            if a.shape != b.shape or a.dtype != b.dtype:
                return {"status": "incorrect", "reason": f"Shape/dtype mismatch: {key}"}
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                return {"status": "incorrect", "reason": f"Nonfinite output: {key}"}
            errors[key] = float(np.max(np.abs(a - b), initial=0))
            try:
                np.testing.assert_allclose(a, b, rtol=2e-4, atol=2e-5)
            except AssertionError:
                return {
                    "status": "incorrect",
                    "reason": f"Value mismatch: {key}",
                    "max_absolute_errors": errors,
                }
    return {
        "status": "passed",
        "rtol": 2e-4,
        "atol": 2e-5,
        "max_absolute_errors": errors,
        "p50_jittor_over_pytorch": jittor["p50_s"] / pytorch["p50_s"],
        "p90_jittor_over_pytorch": jittor["p90_s"] / pytorch["p90_s"],
    }


def main(argv=None):
    args = parse_args(argv)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    if args.tensorcircuit_source:
        config["tensorcircuit_source"] = str(args.tensorcircuit_source.resolve())
    if args.plugin_source:
        config["plugin_source"] = str(args.plugin_source.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.output.resolve()
    input_path = directory / "inputs.npz"
    make_inputs(input_path, config)
    config["input_file"] = str(input_path)
    config["input_sha256"] = sha256(input_path)
    request = directory / "request.json"
    write_json(request, config)
    report = {
        "schema_version": 1,
        "config": config,
        "hardware": {"machine": platform.machine(), "platform": platform.platform()},
        "protocol": {
            "dtype": "complex64 states/matrices, float32 parameters/loss/gradients",
            "contractor": "plain (fixed reverse-linear path, no optimizer search)",
            "expectation": "TFIM Pauli-term expectation_ps sum, reuse=True",
            "execution": "eager; fresh invocation and output synchronization per sample",
            "cache": "existing cache; first_call is NOT a guaranteed cold-cache compile",
            "timed_region": "Python dispatch/graph construction + device compute + synchronization",
            "excluded": "import/setup/input transfer/output host fetch; no optimizer step",
            "ratio": "Jittor / PyTorch; >1 means Jittor is slower",
            "plugin": (
                "candidate source; not installed-wheel beta acceptance"
                if args.plugin_source
                else "installed 0.1.0b1 wheel"
            ),
        },
        "workloads": {},
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        report["hardware"]["cpu_model"] = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            "unknown",
        )
    if args.device == "cuda":
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                args.cuda_visible_device,
                "--query-gpu=uuid,name,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        report["hardware"]["gpu"] = gpu.stdout.strip()
        if gpu.returncode:
            raise RuntimeError(f"Cannot identify the requested GPU: {gpu.stderr}")
    for workload in args.workloads:
        row = {}
        # Serial execution avoids contention and shared Jittor configuration races.
        for backend, python in (
            ("pytorch", args.torch_python),
            ("jittor", args.jittor_python),
        ):
            print(f"{workload}: {backend}", flush=True)
            row[backend] = run_worker(
                python.absolute(), backend, workload, request, directory, config
            )
        row["comparison"] = compare_results(
            row["jittor"], row["pytorch"], directory, workload
        )
        report["workloads"][workload] = row
        write_json(directory / "report.json", report)
        print(f"{workload}: {row['comparison']['status']}", flush=True)
    return (
        0
        if all(
            row["comparison"]["status"] == "passed"
            for row in report["workloads"].values()
        )
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
