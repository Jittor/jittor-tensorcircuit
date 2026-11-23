"""Run correctness-gated, process-isolated TensorCircuit performance comparisons."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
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
WORKLOADS = DEFAULT_WORKLOADS + (
    "vqe_vvag_native",
    "matmul_value_and_grad",
    "qr",
    "qr_value_and_grad",
    "solve",
    "solve_value_and_grad",
    "mps_forward",
    "mps_value_and_grad",
    "cumsum",
    "cumsum_value_and_grad",
    "svd",
    "svd_value_and_grad",
    "eigh",
    "eigh_value_and_grad",
    "mps_truncated_forward",
    "mps_truncated_value_and_grad",
    "pauli_expectations",
    "sample_state",
)
JITTOR_TREE = "e0d9446028b39d63d5028837db4971c89c6686ef"
JITTOR_VERSION = "2.0.0"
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
    parser.add_argument("--shots", type=positive_int, default=256)
    parser.add_argument("--matrix-size", type=positive_int, default=64)
    parser.add_argument(
        "--matrix-shape",
        nargs=3,
        type=positive_int,
        metavar=("M", "K", "N"),
        help="Matmul (M,K)@(K,N); QR (M,K); solve (K,K) with RHS (K,N)",
    )
    parser.add_argument("--matrix-batch", type=positive_int, default=1)
    parser.add_argument(
        "--scan-axis",
        type=int,
        default=-1,
        help="cumsum axis; defaults to the last axis",
    )
    parser.add_argument(
        "--mps-max-rank",
        type=positive_int,
        default=1,
        help="Fixed SVD rank cap for explicit mps_truncated_* workloads only",
    )
    parser.add_argument(
        "--matrix-layout",
        choices=("contiguous", "transpose-left", "transpose-right", "transpose-both"),
        default="contiguous",
        help="Matmul/solve logical inputs are prebuilt transpose views; gradients target those inputs",
    )
    parser.add_argument(
        "--dtype", choices=("complex64", "complex128"), default="complex64"
    )
    parser.add_argument(
        "--backend-order",
        choices=("pytorch-first", "jittor-first"),
        default="pytorch-first",
    )
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument(
        "--forward-mode",
        choices=("inference", "trainable", "backend-default"),
        default="backend-default",
        help="Forward trainability policy; gradient workloads are unchanged",
    )
    parser.add_argument("--warmup", type=positive_int, default=2)
    parser.add_argument("--repeat", type=positive_int, default=10)
    parser.add_argument("--timeout", type=positive_int, default=1800)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--jittor-tree", default=JITTOR_TREE)
    parser.add_argument(
        "--jittor-version",
        default=JITTOR_VERSION,
        help="Exact expected Jittor runtime version; independent source-tree checks remain mandatory",
    )
    parser.add_argument("--tensorcircuit-revision", default=TC_REVISION)
    args = parser.parse_args(argv)
    if not args.jittor_version or args.jittor_version != args.jittor_version.strip():
        parser.error("--jittor-version must be a nonempty exact version")
    if args.nqubits < 2:
        parser.error("--nqubits must be at least 2")
    if "sample_state" in args.workloads and args.forward_mode != "inference":
        parser.error(
            "sample_state requires --forward-mode inference (discrete samples)"
        )
    if "," in args.cuda_visible_device or not args.cuda_visible_device.strip():
        parser.error("--cuda-visible-device must select exactly one GPU")
    if any(workload.startswith(("qr", "svd")) for workload in args.workloads):
        if args.matrix_batch != 1 or args.matrix_layout != "contiguous":
            parser.error(
                "QR/SVD workloads currently require unbatched contiguous inputs"
            )
    if any(workload.startswith("eigh") for workload in args.workloads):
        if args.matrix_layout != "contiguous":
            parser.error("eigh workloads currently require contiguous inputs")
    if any(workload.startswith("cumsum") for workload in args.workloads):
        rank = 3 if args.matrix_batch > 1 else 2
        if not -rank <= args.scan_axis < rank:
            parser.error("--scan-axis is out of range for the input rank")
        if args.matrix_layout not in ("contiguous", "transpose-left"):
            parser.error("cumsum has one input: select contiguous or transpose-left")
    if (
        any(
            workload.startswith("mps_")
            or workload in ("pauli_expectations", "sample_state")
            for workload in args.workloads
        )
        and args.nqubits > 16
    ):
        parser.error(
            "MPS/Pauli/sample workloads require nqubits <=16 for full dense-state validation"
        )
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
    m, k, columns = config.get("matrix_shape") or (size, size, size)
    matrix_batch = config.get("matrix_batch", 1)
    leading = (matrix_batch,) if matrix_batch > 1 else ()
    dtype = np.dtype(config.get("dtype", "complex64"))
    real_dtype = np.float64 if dtype == np.complex128 else np.float32
    matrices = [
        ((rng.normal(size=shape) + 1j * rng.normal(size=shape)) / k**0.5).astype(dtype)
        for shape in (leading + (m, k), leading + (k, columns))
    ]
    params = rng.uniform(0.05, 0.35, size=(batch, depth, 2, n)).astype(real_dtype)
    inputs = dict(left=matrices[0], right=matrices[1], params=params)
    workloads = config.get("workloads", DEFAULT_WORKLOADS)
    if "sample_state" in workloads:
        inputs["sample_status"] = rng.uniform(
            0.001, 0.999, size=config.get("shots", 256)
        ).astype(real_dtype)
    if any(workload.startswith("qr") for workload in workloads):
        inputs["qr_matrix"] = (
            (rng.normal(size=(m, k)) + 1j * rng.normal(size=(m, k))) / k**0.5
            + 4 * np.eye(m, k)
        ).astype(dtype)
        rank = min(m, k)
        for key, shape in (("q_weights", (m, rank)), ("r_weights", (rank, k))):
            inputs[key] = rng.uniform(0.5, 1.5, size=shape).astype(real_dtype)
    if any(workload.startswith("solve") for workload in workloads):
        z = (
            (rng.normal(size=leading + (k, k)) + 1j * rng.normal(size=leading + (k, k)))
            / k**0.5
        ).astype(dtype)
        inputs["solve_matrix"] = (z @ z.swapaxes(-1, -2).conj() + 2 * np.eye(k)).astype(
            dtype
        )
    if any(workload.startswith(("svd", "eigh")) for workload in workloads):

        def unitary(shape):
            z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            return np.linalg.qr(z)[0]

        if any(workload.startswith("svd") for workload in workloads):
            rank = min(m, k)
            u, v = unitary((m, rank)), unitary((k, rank))
            s = np.linspace(3, 1, rank)
            inputs["svd_matrix"] = ((u * s) @ v.conj().T).astype(dtype)
            for key, shape in (
                ("svd_u_weights", (m, rank)),
                ("svd_s_weights", (rank,)),
                ("svd_vh_weights", (rank, k)),
            ):
                inputs[key] = rng.uniform(0.5, 1.5, size=shape).astype(real_dtype)
        if any(workload.startswith("eigh") for workload in workloads):
            vectors = unitary(leading + (k, k))
            eigenvalues = np.linspace(1, 3, k)
            matrix = (vectors * eigenvalues) @ vectors.swapaxes(-1, -2).conj()
            inputs["eigh_matrix"] = (
                (matrix + matrix.swapaxes(-1, -2).conj()) / 2
            ).astype(dtype)
            inputs["eigh_values_weights"] = rng.uniform(
                0.5, 1.5, size=leading + (k,)
            ).astype(real_dtype)
            inputs["eigh_vectors_weights"] = rng.uniform(
                0.5, 1.5, size=leading + (k, k)
            ).astype(real_dtype)
    np.savez(path, **inputs)


def required_outputs(workload):
    if workload == "qr":
        return {"q", "r"}
    if workload == "svd":
        return {"u", "s", "vh"}
    if workload == "eigh":
        return {"eigenvalues", "eigenvectors"}
    if workload in ("matmul_value_and_grad", "solve_value_and_grad"):
        return {"value", "gradient_left", "gradient_right"}
    if workload.endswith("value_and_grad") or workload in (
        "vqe_vvag",
        "vqe_vvag_native",
    ):
        return {"value", "gradient"}
    return {"value"}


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


def execution_mismatch(jittor, pytorch, workload, forward_mode=None):
    modes = [result.get("execution") for result in (jittor, pytorch)]
    # Preserve direct comparison of historical reports. New runner invocations
    # always pass forward_mode and therefore require the new metadata.
    if forward_mode is None and modes == [None, None]:
        return None
    gradient = workload.endswith("value_and_grad") or workload in (
        "vqe_vvag",
        "vqe_vvag_native",
    )
    if not all(isinstance(mode, dict) for mode in modes):
        return "Missing execution/trainability metadata"
    requested = forward_mode or modes[0].get("requested_forward_mode")
    expected = "value-and-grad" if gradient else requested
    if requested not in ("inference", "trainable", "backend-default"):
        return "Invalid forward mode metadata"
    for mode in modes:
        if (
            mode.get("requested_forward_mode") != requested
            or mode.get("effective_mode") != expected
        ):
            return "Mismatched effective execution mode"
        inputs = mode.get("input_requires_grad")
        outputs = mode.get("output_requires_grad")
        if (
            not isinstance(inputs, list)
            or not inputs
            or not isinstance(outputs, dict)
            or set(outputs) != required_outputs(workload)
            or not all(isinstance(group, list) and group for group in outputs.values())
            or not isinstance(mode.get("grad_enabled_during_call"), bool)
        ):
            return "Invalid trainability metadata"
        flags = inputs + [flag for group in outputs.values() for flag in group]
        if not all(isinstance(flag, bool) for flag in flags):
            return "Invalid trainability metadata"
        if gradient and not mode["grad_enabled_during_call"]:
            return "Autodiff workload ran with gradient tracking disabled"
        if expected in ("inference", "trainable"):
            enabled = expected == "trainable"
            if (
                any(flag != enabled for flag in flags)
                or mode["grad_enabled_during_call"] != enabled
            ):
                return "Trainability does not match explicit forward mode"
    if expected in ("inference", "trainable") and any(
        modes[0][key] != modes[1][key]
        for key in (
            "input_requires_grad",
            "output_requires_grad",
            "grad_enabled_during_call",
        )
    ):
        return "Mismatched trainability metadata"
    return None


def compare_results(jittor, pytorch, directory, workload, forward_mode=None):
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
    precision = jittor.get("precision", "complex64")
    if precision != pytorch.get("precision", "complex64"):
        return {"status": "incomparable", "reason": "Mismatched precision"}
    execution_error = execution_mismatch(jittor, pytorch, workload, forward_mode)
    if execution_error:
        return {"status": "incomparable", "reason": execution_error}
    rtol, atol = (2e-8, 2e-9) if precision == "complex128" else (2e-4, 2e-5)
    errors = {}
    with ExitStack() as stack:
        actual = stack.enter_context(np.load(directory / f"{workload}-jittor.npz"))
        expected = stack.enter_context(np.load(directory / f"{workload}-pytorch.npz"))
        keys = required_outputs(workload)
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
                if a.dtype.kind in "biu":
                    np.testing.assert_array_equal(a, b)
                else:
                    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
            except AssertionError:
                return {
                    "status": "incorrect",
                    "reason": f"Value mismatch: {key}",
                    "max_absolute_errors": errors,
                }
    if workload.startswith("mps_truncated_"):
        for result in (jittor, pytorch):
            validation = result.get("validation", {})
            if validation.get("truncated_state_energy_checked") is not True:
                return {
                    "status": "incorrect",
                    "reason": "Missing truncated-state energy validation",
                }
            rules = validation.get("mps_split_rules")
            bonds = validation.get("mps_bond_dimensions")
            cap = rules.get("max_singular_values") if isinstance(rules, dict) else None
            if (
                type(cap) is not int
                or cap < 1
                or set(rules) != {"max_singular_values"}
                or not isinstance(bonds, list)
                or not bonds
                or any(type(bond) is not int or not 1 <= bond <= cap for bond in bonds)
            ):
                return {
                    "status": "incorrect",
                    "reason": "Invalid truncation rank metadata",
                }
        for key in ("mps_split_rules", "mps_bond_dimensions"):
            if jittor["validation"].get(key) != pytorch["validation"].get(key):
                return {
                    "status": "incorrect",
                    "reason": f"Mismatched truncation metadata: {key}",
                }
        paths = [
            directory / f"{workload}-{backend}-dense-validation.npz"
            for backend in ("jittor", "pytorch")
        ]
        if not all(path.is_file() for path in paths):
            return {
                "status": "incorrect",
                "reason": "Missing complete truncated-state artifact",
            }
        with np.load(paths[0]) as actual, np.load(paths[1]) as expected:
            for key in ("mps_state", "dense_state"):
                if key not in actual or key not in expected:
                    return {"status": "incorrect", "reason": f"Missing state: {key}"}
                a, b = actual[key], expected[key]
                if (
                    a.shape != b.shape
                    or a.dtype != b.dtype
                    or not np.isfinite(a).all()
                    or not np.isfinite(b).all()
                ):
                    return {
                        "status": "incorrect",
                        "reason": f"Invalid state shape/dtype/finite values: {key}",
                    }
                errors[key] = float(np.max(np.abs(a - b), initial=0))
                try:
                    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
                except AssertionError:
                    return {
                        "status": "incorrect",
                        "reason": f"State mismatch: {key}",
                        "max_absolute_errors": errors,
                    }
    if workload in ("pauli_expectations", "sample_state"):
        state_comparison = compare_state_artifacts(
            jittor, pytorch, directory, workload, precision, rtol=rtol, atol=atol
        )
        if state_comparison["status"] != "passed":
            return state_comparison
        errors.update(state_comparison["max_absolute_errors"])
    return {
        "status": "passed",
        "rtol": rtol,
        "atol": atol,
        "max_absolute_errors": errors,
        "p50_jittor_over_pytorch": jittor["p50_s"] / pytorch["p50_s"],
        "p90_jittor_over_pytorch": jittor["p90_s"] / pytorch["p90_s"],
    }


def compare_state_artifacts(
    jittor, pytorch, directory, workload, precision, *, rtol, atol
):
    """A few equal samples/observables do not establish complete-state agreement."""
    if any(
        result.get("validation", {}).get("complete_state_reference_saved") is not True
        for result in (jittor, pytorch)
    ):
        return {
            "status": "incorrect",
            "reason": "Missing complete-state validation metadata",
        }
    paths = [
        directory / f"{workload}-{backend}-state-validation.npz"
        for backend in ("jittor", "pytorch")
    ]
    if not all(path.is_file() for path in paths):
        return {
            "status": "incorrect",
            "reason": "Missing complete-state validation artifact",
        }
    real_dtype = np.dtype("float64" if precision == "complex128" else "float32")
    errors = {}
    with np.load(paths[0]) as actual, np.load(paths[1]) as expected:
        for archive in (actual, expected):
            if set(archive.files) != {"state", "probability"}:
                return {
                    "status": "incorrect",
                    "reason": "Incomplete state/probability artifact",
                }
            state, probability = archive["state"], archive["probability"]
            if (
                state.ndim != 1
                or state.size < 4
                or state.size & (state.size - 1)
                or state.dtype != np.dtype(precision)
                or probability.dtype != real_dtype
                or probability.shape != state.shape
                or not np.isfinite(state).all()
                or not np.isfinite(probability).all()
                or not np.any(np.abs(state) > 0)
                or np.any(probability < 0)
                or not np.isclose(np.sum(probability), 1, rtol=rtol, atol=atol)
            ):
                return {
                    "status": "incorrect",
                    "reason": "Invalid complete state/probability shape/dtype/domain",
                }
            reference = np.abs(state) ** 2
            reference /= np.sum(reference)
            if not np.allclose(probability, reference, rtol=rtol, atol=atol):
                return {
                    "status": "incorrect",
                    "reason": "Probability does not match complete state",
                }
        for key in ("state", "probability"):
            a, b = actual[key], expected[key]
            if a.shape != b.shape:
                return {
                    "status": "incorrect",
                    "reason": f"Complete {key} shape mismatch",
                }
            errors[key] = float(np.max(np.abs(a - b)))
            if not np.allclose(a, b, rtol=rtol, atol=atol):
                return {
                    "status": "incorrect",
                    "reason": f"Complete {key} mismatch",
                    "max_absolute_errors": errors,
                }
    return {"status": "passed", "max_absolute_errors": errors}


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
            "dtype": args.dtype + " states/matrices; matching real parameters/losses",
            "contractor": "plain (fixed reverse-linear path, no optimizer search)",
            "expectation": "TFIM Pauli-term expectation_ps sum, reuse=True",
            "execution": "eager; fresh invocation and output synchronization per sample",
            "forward_mode": args.forward_mode,
            "autodiff": "Public value_and_grad/vvag; unaffected by --forward-mode",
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
        backend_order = [
            ("pytorch", args.torch_python),
            ("jittor", args.jittor_python),
        ]
        if args.backend_order == "jittor-first":
            backend_order.reverse()
        for backend, python in backend_order:
            print(f"{workload}: {backend}", flush=True)
            row[backend] = run_worker(
                python.absolute(), backend, workload, request, directory, config
            )
        row["comparison"] = compare_results(
            row["jittor"], row["pytorch"], directory, workload, args.forward_mode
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
