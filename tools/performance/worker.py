"""One backend and workload per process; invoke through run.py."""

from __future__ import annotations

import hashlib
from contextlib import nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def source_info(module, revision=None, tree=None):
    directory = Path(module.__file__).resolve().parent

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(directory), *args], text=True
        ).strip()

    commit, actual_tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    if revision and commit != revision:
        raise RuntimeError(
            f"{module.__name__}: expected revision {revision}, got {commit}"
        )
    if tree and actual_tree != tree:
        raise RuntimeError(
            f"{module.__name__}: expected tree {tree}, got {actual_tree}"
        )
    root = Path(git("rev-parse", "--show-toplevel"))
    code_paths = [directory]
    if module.__name__ == "jittor":
        code_paths += [root / "src", root / "python/jittor_utils", root / "backends"]
    if git(
        "status", "--porcelain", "--untracked-files=all", "--", *map(str, code_paths)
    ):
        raise RuntimeError(
            f"{module.__name__}: source directory has uncommitted changes"
        )
    return {"revision": commit, "tree": actual_tree}


def _log_stage(stage, event):
    """Flush coarse progress only outside workload timing and sample loops."""
    print(f"[performance] stage={stage} event={event}", file=sys.stderr, flush=True)


def measure(
    call,
    synchronize,
    check_device,
    capture,
    warmup,
    repeat,
    check_inputs,
    *,
    rtol=2e-4,
    atol=2e-5,
    execution_scope=nullcontext,
):
    def once(snapshot=False):
        # Context management and all metadata assertions stay outside timing.
        with execution_scope():
            check_inputs()
            started = time.perf_counter()
            result = call()
            synchronize(result)
            elapsed = time.perf_counter() - started
            check_device(result)
            arrays = capture(result) if snapshot else None
        # Do not retain the previous lazy graph while constructing the next one.
        return elapsed, arrays

    _log_stage("first-call", "begin")
    first_s, first = once(snapshot=True)
    _log_stage("first-call", "end")
    _log_stage("warmup", "begin")
    warmup_samples = [once()[0] for _ in range(warmup)]
    _log_stage("warmup", "end")
    samples = []
    _log_stage("samples", "begin")
    for index in range(repeat):
        elapsed, final = once(snapshot=index == repeat - 1)
        samples.append(elapsed)
    _log_stage("samples", "end")
    _log_stage("repeatability", "begin")
    for key in first:
        if first[key].dtype.kind in "biu":
            np.testing.assert_array_equal(final[key], first[key])
        else:
            np.testing.assert_allclose(final[key], first[key], rtol=rtol, atol=atol)
        if not np.isfinite(final[key]).all():
            raise ValueError(f"Nonfinite output: {key}")
    _log_stage("repeatability", "end")
    return {
        "first_call_s": first_s,
        "warmup_samples_s": warmup_samples,
        "samples_s": samples,
        "p50_s": float(np.percentile(samples, 50)),
        "p90_s": float(np.percentile(samples, 90)),
        "repeatability": "first and final complete outputs/gradients match",
    }, final


def tfim_circuit(tc, params, nqubits, depth, *, mps=False, split=None):
    # Empty split rules use QR, with no rank cap or discarded singular values.
    circuit = (
        tc.MPSCircuit(nqubits, split={} if split is None else split)
        if mps
        else tc.Circuit(nqubits)
    )
    for index in range(nqubits):
        circuit.h(index)
    for layer in range(depth):
        for index in range(nqubits - 1):
            circuit.rzz(index, index + 1, theta=params[layer, 0, index])
        for index in range(nqubits):
            circuit.rx(index, theta=params[layer, 1, index])
    return circuit


def tfim_energy(circuit, backend, nqubits):
    energy = -circuit.expectation_ps(x=[0])
    for index in range(1, nqubits):
        energy = energy - circuit.expectation_ps(x=[index])
    for index in range(nqubits - 1):
        energy = energy - circuit.expectation_ps(z=[index, index + 1])
    return backend.real(energy)


def vqe(tc, backend, params, nqubits, depth, *, mps=False, split=None):
    return tfim_energy(
        tfim_circuit(tc, params, nqubits, depth, mps=mps, split=split), backend, nqubits
    )


def pauli_expectations(circuit, backend, nqubits):
    """Return every TFIM Pauli term, not just a cancelling scalar sum."""
    return backend.stack(
        [backend.real(circuit.expectation_ps(x=[i])) for i in range(nqubits)]
        + [
            backend.real(circuit.expectation_ps(z=[i, i + 1]))
            for i in range(nqubits - 1)
        ]
    )


def numpy_pauli_expectations(state, nqubits):
    state = np.asarray(state).reshape(-1)
    if state.size != 2 ** nqubits or not np.isfinite(state).all():
        raise ValueError("Invalid complete state for Pauli validation")
    basis = np.arange(state.size)
    x = [
        np.vdot(state, state[basis ^ (1 << (nqubits - i - 1))]).real
        for i in range(nqubits)
    ]
    probabilities = np.abs(state) ** 2
    zz = [
        np.sum(
            probabilities
            * (
                1
                - 2
                * (((basis >> (nqubits - i - 1)) ^ (basis >> (nqubits - i - 2))) & 1)
            )
        )
        for i in range(nqubits - 1)
    ]
    return np.asarray(x + zz)


def numpy_state_samples(state, status):
    """TC's explicit-status inverse CDF, not a cross-framework RNG claim."""
    probability = np.abs(np.asarray(state).reshape(-1)) ** 2
    if not np.isfinite(probability).all() or np.sum(probability) <= 0:
        raise ValueError("Sampling requires a finite nonzero complete state")
    probability /= np.sum(probability)
    cumulative = np.cumsum(probability)
    if not np.isfinite(status).all() or np.any(status <= 0) or np.any(status >= 1):
        raise ValueError("Sampling benchmark statuses must be strictly inside (0, 1)")
    return np.searchsorted(cumulative, cumulative[-1] * (1 - status)).astype(np.int64)


def validate_state_array(state, nqubits, dtype):
    if state.shape != (2**nqubits,) or state.dtype != np.dtype(dtype):
        raise ValueError("Complete state shape/dtype does not match the workload")
    if not np.isfinite(state).all() or not np.any(np.abs(state) > 0):
        raise ValueError("Complete state must be finite and nonzero")


def sample_state_int64(backend, circuit, shots, status):
    """Matched timed public sampling plus explicit integer-width normalization."""
    samples = circuit.sample(
        batch=shots, allow_state=True, format="sample_int", status=status
    )
    native_dtype = backend.dtype(samples)
    if native_dtype not in ("int32", "int64"):
        raise RuntimeError(f"Unexpected native sample dtype: {native_dtype}")
    return backend.cast(samples, "int64"), native_dtype


def leaves(result):
    if isinstance(result, dict):
        return [leaf for value in result.values() for leaf in leaves(value)]
    if isinstance(result, (tuple, list)):
        return [leaf for value in result for leaf in leaves(value)]
    return [result]


def is_gradient_workload(workload):
    return workload.endswith("value_and_grad") or workload in (
        "vqe_vvag",
        "vqe_vvag_native",
    )


def configure_execution(
    name, framework, call, inputs, workload, requested, *, synchronize_inputs=None
):
    """Align forward AD policy without changing public value-and-grad calls."""
    mode = "value-and-grad" if is_gradient_workload(workload) else requested
    explicit = mode in ("inference", "trainable")
    enabled = mode == "trainable"
    if explicit:
        for tensor in leaves(inputs):
            if bool(tensor.requires_grad) == enabled:
                continue
            if name == "jittor":
                tensor.start_grad() if enabled else tensor.stop_grad()
            else:
                tensor.requires_grad_(enabled)
    if synchronize_inputs is not None:
        # start_grad can replace a Var through detach. Restore residency after
        # policy changes, before any timed invocation.
        synchronize_inputs(inputs)

    def grad_enabled():
        return (
            not bool(framework.flags.no_grad)
            if name == "jittor"
            else bool(framework.is_grad_enabled())
        )

    def input_flags():
        return [bool(tensor.requires_grad) for tensor in leaves(inputs)]

    metadata = dict(
        requested_forward_mode=requested,
        effective_mode=mode,
        input_requires_grad=input_flags(),
        grad_enabled_during_call=grad_enabled(),
    )

    def check_inputs():
        metadata["grad_enabled_during_call"] = grad_enabled()
        if explicit and metadata["grad_enabled_during_call"] != enabled:
            raise RuntimeError("Global grad mode does not match forward mode")
        flags = input_flags()
        if flags != metadata["input_requires_grad"]:
            raise RuntimeError("Input trainability changed between calls")
        if explicit and (not flags or any(flag != enabled for flag in flags)):
            raise RuntimeError("Input trainability does not match forward mode")

    def check_outputs(result):
        flags = {
            key: [bool(t.requires_grad) for t in leaves(value)]
            for key, value in result.items()
        }
        if (
            "output_requires_grad" in metadata
            and flags != metadata["output_requires_grad"]
        ):
            raise RuntimeError("Output trainability changed between calls")
        metadata["output_requires_grad"] = flags
        if explicit and any(
            flag != enabled for group in flags.values() for flag in group
        ):
            raise RuntimeError("Output trainability does not match forward mode")

    # measure enters the scope before the timer and all state/device checks.
    # AD never enters no_grad, even when the CLI requests inference.
    context = (
        (framework.enable_grad if enabled else framework.no_grad)
        if explicit
        else nullcontext
    )
    return call, check_inputs, check_outputs, metadata, context


def canonical_qr(arrays):
    """Remove only QR's column phases, after timing and device validation."""
    q, r = arrays["q"], arrays["r"]
    diagonal = np.diag(r)
    if not np.isfinite(diagonal).all() or np.any(np.abs(diagonal) == 0):
        raise ValueError("QR benchmark requires finite full-rank inputs")
    phase = diagonal / np.abs(diagonal)
    return {"q": q * phase[None, :], "r": phase.conj()[:, None] * r}


def validate_qr(arrays, matrix, *, rtol, atol):
    q, r = arrays["q"], arrays["r"]
    reconstruction = q @ r
    np.testing.assert_allclose(reconstruction, matrix, rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        q.conj().T @ q, np.eye(q.shape[-1]), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(np.tril(r, -1), 0, rtol=0, atol=atol)
    return {"qr_reconstruction_max_abs": float(np.max(np.abs(reconstruction - matrix)))}


def canonical_spectral(arrays):
    """Fix column phases only; never rotate eigenspaces or change singular values."""
    key = "u" if "u" in arrays else "eigenvectors"
    vectors = arrays[key]
    pivots = np.argmax(np.abs(vectors), axis=-2)
    entries = np.take_along_axis(vectors, pivots[..., None, :], axis=-2)[..., 0, :]
    if not np.isfinite(entries).all() or np.any(np.abs(entries) == 0):
        raise ValueError("Spectral benchmark has invalid vector columns")
    phase = entries / np.abs(entries)
    result = {**arrays, key: vectors * phase.conj()[..., None, :]}
    if key == "u":
        result["vh"] = arrays["vh"] * phase[..., :, None]
    return result


def validate_spectral(arrays, matrix, *, rtol, atol):
    if "u" in arrays:
        u, values, vh = arrays["u"], arrays["s"], arrays["vh"]
        rank = min(matrix.shape[-2:])
        if (
            u.shape != (matrix.shape[-2], rank)
            or values.shape != (rank,)
            or vh.shape != (rank, matrix.shape[-1])
        ):
            raise ValueError("Unexpected reduced SVD factor shapes")
        reconstruction = (u * values[..., None, :]) @ vh
        np.testing.assert_allclose(
            vh @ vh.swapaxes(-1, -2).conj(),
            np.eye(values.shape[-1]),
            rtol=rtol,
            atol=atol,
        )
        vectors = u
        if np.any(values <= 0) or np.any(np.diff(values, axis=-1) >= 0):
            raise ValueError(
                "SVD workload requires strictly descending positive singular values"
            )
    else:
        values, vectors = arrays["eigenvalues"], arrays["eigenvectors"]
        if values.shape != matrix.shape[:-1] or vectors.shape != matrix.shape:
            raise ValueError("Unexpected eigh factor shapes")
        reconstruction = (vectors * values[..., None, :]) @ vectors.swapaxes(
            -1, -2
        ).conj()
        if np.any(np.diff(values, axis=-1) <= 0):
            raise ValueError("eigh workload requires strictly ascending eigenvalues")
    orthogonality = vectors.swapaxes(-1, -2).conj() @ vectors
    np.testing.assert_allclose(
        orthogonality,
        np.broadcast_to(np.eye(values.shape[-1]), orthogonality.shape),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(reconstruction, matrix, rtol=rtol, atol=atol)
    return {
        "spectral_reconstruction_max_abs": float(
            np.max(np.abs(reconstruction - matrix))
        )
    }


def spectral_factors(backend, workload, matrix):
    if workload.startswith("svd"):
        u, s, vh, _ = backend.svd(matrix)
        # TensorNetwork's historical PyTorch adapter casts s to complex. Its
        # real part is the public numerical singular-value domain on both sides.
        return {"u": u, "s": backend.real(s), "vh": vh}
    eigenvalues, eigenvectors = backend.eigh(matrix)
    return {"eigenvalues": eigenvalues, "eigenvectors": eigenvectors}


def validate_scan(arrays, matrix, axis, *, rtol, atol):
    expected = np.cumsum(matrix, axis=axis)
    if "gradient" in arrays:
        if arrays["value"].shape != () or arrays["gradient"].shape != matrix.shape:
            raise ValueError("Unexpected cumsum loss/gradient shapes")
        loss = np.sum(np.abs(expected) ** 2)
        gradient = 2 * np.flip(
            np.cumsum(np.flip(expected, axis=axis), axis=axis), axis=axis
        )
        np.testing.assert_allclose(arrays["value"], loss, rtol=rtol, atol=atol)
        np.testing.assert_allclose(arrays["gradient"], gradient, rtol=rtol, atol=atol)
    else:
        if arrays["value"].shape != expected.shape:
            raise ValueError("Unexpected cumsum output shape")
        np.testing.assert_allclose(arrays["value"], expected, rtol=rtol, atol=atol)
    return {
        "scan_numpy_reference": "complete output or analytic loss and gradient",
        "scan_axis": axis,
    }


def validate_output_arrays(arrays, workload, dtype):
    complex_dtype = np.dtype(dtype)
    real_dtype = np.dtype("float64" if dtype == "complex128" else "float32")
    for key, array in arrays.items():
        complex_output = (
            workload in ("matmul", "solve", "qr", "cumsum")
            or (workload == "svd" and key in ("u", "vh"))
            or (workload == "eigh" and key == "eigenvectors")
            or (
                key.startswith("gradient")
                and workload.startswith(
                    ("matmul", "qr", "solve", "cumsum", "svd", "eigh")
                )
            )
        )
        expected = complex_dtype if complex_output else real_dtype
        if workload == "sample_state":
            expected = np.dtype("int64")
        if array.dtype != expected:
            raise RuntimeError(
                f"Unexpected {key} dtype: {array.dtype}; expected {expected}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite output: {key}")
        if key.startswith("gradient") and not np.any(np.abs(array) > 1e-8):
            raise ValueError(f"Degenerate benchmark: {key} is zero within 1e-8")


def squared_magnitude_sum(backend, value, weights=None):
    square = backend.real(value * backend.conj(value))
    if weights is not None:
        square = square * weights
    # A mean over large matrices would shrink individual gradients beneath the
    # comparison's absolute tolerance and weaken the correctness gate.
    return backend.sum(square)


def two_input_value_and_grad(backend, function, left, right):
    transformed = backend.value_and_grad(function, argnums=(0, 1))

    def call():
        value, gradients = transformed(left, right)
        return {
            "value": value,
            "gradient_left": gradients[0],
            "gradient_right": gradients[1],
        }

    return call


def one_input_value_and_grad(backend, function, value):
    transformed = backend.value_and_grad(function)

    def call():
        loss, gradient = transformed(value)
        return {"value": loss, "gradient": gradient}

    return call


def validate_jittor_version(framework, expected="2.0.0"):
    """Preserve historical requests while pinning new runtimes explicitly."""
    if not isinstance(expected, str) or not expected or expected != expected.strip():
        raise RuntimeError("Expected a nonempty exact Jittor version")
    actual = getattr(framework, "__version__", None)
    if not isinstance(actual, str) or actual != expected:
        raise RuntimeError(f"Expected Jittor {expected}, got {actual!r}")


def validate_pytorch(framework):
    distribution = importlib.metadata.distribution("torch")
    expected = Path(distribution.locate_file("torch/__init__.py")).resolve()
    actual = getattr(framework, "__file__", None)
    extension = getattr(getattr(framework, "_C", None), "__file__", None)
    if (
        actual is None
        or Path(actual).resolve() != expected
        or str(getattr(framework, "__version__", "")) != distribution.version
        or not callable(getattr(getattr(framework, "__config__", None), "show", None))
        or extension is None
        or Path(extension).resolve().parent != expected.parent
        or not Path(extension).name.startswith("_C.")
        or Path(extension).suffix not in (".so", ".pyd")
    ):
        raise RuntimeError(
            "The oracle must match the installed native PyTorch distribution"
        )


def configure_pytorch_device(framework, device):
    """Keep fresh CPU workers free of per-op default-device dispatch overhead."""
    if device == "cuda":
        # TC internally creates tensors without an explicit device argument.
        framework.set_default_device("cuda")
        policy = "cuda-default-device-context"
    else:
        # Even set_default_device('cpu') installs a TorchFunctionMode. A fresh
        # CPU oracle needs no context; do not silently repair a contaminated one.
        policy = "natural-cpu-default"
    actual = framework.get_default_device()
    if actual.type != device:
        raise RuntimeError(
            f"Unexpected PyTorch default device: requested {device}, got {actual}"
        )
    return {
        "policy": policy,
        "requested_device": device,
        "actual_default_device": str(actual),
    }


def configure_plugin_source(name, source):
    """Inject an explicitly selected candidate only into the Jittor worker."""
    if name != "jittor" or source is None:
        return None
    root = Path(source).resolve()
    if not (root / "src/jittor_tensorcircuit/__init__.py").is_file():
        raise RuntimeError("--plugin-source must contain src/jittor_tensorcircuit")
    sys.path.insert(0, str(root / "src"))
    return root


def validate_plugin_modules(plugin, directory):
    directory = directory.resolve()
    if Path(plugin.__file__).resolve() != directory / "__init__.py":
        raise RuntimeError("Plugin runtime does not match its selected source")
    for name, module in tuple(sys.modules.items()):
        if name == "jittor_tensorcircuit" or name.startswith("jittor_tensorcircuit."):
            path = getattr(module, "__file__", None)
            if path is None or not Path(path).resolve().is_relative_to(directory):
                raise RuntimeError(f"Plugin module outside selected source: {name}")


def plugin_provenance(plugin, source=None):
    if source is None:
        distribution = importlib.metadata.distribution("jittor-tensorcircuit")
        direct = json.loads(distribution.read_text("direct_url.json") or "{}")
        if (
            distribution.version != "0.1.0b1"
            or "archive_info" not in direct
            or "dir_info" in direct
            or distribution.read_text("WHEEL") is None
        ):
            raise RuntimeError("Jittor benchmark requires the installed 0.1.0b1 wheel")
        directory = (
            Path(distribution.locate_file("jittor_tensorcircuit/__init__.py"))
            .resolve()
            .parent
        )
        if (
            Path(plugin.__file__).resolve() != directory / "__init__.py"
            or plugin.__version__ != distribution.version
        ):
            raise RuntimeError("Plugin runtime does not match its installed wheel")
        provenance = {"plugin_mode": "installed-wheel", "plugin_install": direct}
    else:
        source = Path(source).resolve()
        directory = source / "src/jittor_tensorcircuit"

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(source), *args], text=True
            ).strip()

        if Path(git("rev-parse", "--show-toplevel")).resolve() != source:
            raise RuntimeError("--plugin-source must be the plugin Git checkout root")
        status = git("status", "--porcelain", "--untracked-files=all")
        provenance = {
            "plugin_mode": "source-candidate",
            "plugin_source": {
                "path": str(source),
                "revision": git("rev-parse", "HEAD"),
                "tree": git("rev-parse", "HEAD^{tree}"),
                "dirty": bool(status),
                "status": status.splitlines(),
            },
        }
    validate_plugin_modules(plugin, directory)
    provenance.update(
        plugin_version=plugin.__version__,
        plugin_file=plugin.__file__,
        plugin_source_sha256={
            file.relative_to(directory)
            .as_posix(): hashlib.sha256(file.read_bytes())
            .hexdigest()
            for file in sorted(directory.rglob("*.py"))
        },
    )
    return provenance


def vqe_transform(backend, name, workload, value):
    if workload in (
        "vqe_value_and_grad",
        "mps_value_and_grad",
        "mps_truncated_value_and_grad",
    ):
        return backend.value_and_grad(value)
    if workload in ("vqe_vvag", "vqe_vvag_native"):
        options = (
            {"native": True}
            if name == "jittor" and workload == "vqe_vvag_native"
            else {}
        )
        return backend.vvag(value, vectorized_argnums=0, **options)
    return value


def main():
    request, name, workload, prefix_string = sys.argv[1:]
    config = json.loads(Path(request).read_text(encoding="utf8"))
    prefix = Path(prefix_string)
    _log_stage("setup", "begin")
    started = time.perf_counter()
    if config["tensorcircuit_source"]:
        sys.path.insert(0, config["tensorcircuit_source"])
    plugin_source = configure_plugin_source(name, config.get("plugin_source"))
    if name == "jittor":
        import jittor as framework
        import jittor_tensorcircuit as plugin

        provenance = plugin_provenance(plugin, plugin_source)
        expected_jittor_version = config.get("jittor_version", "2.0.0")
        validate_jittor_version(framework, expected_jittor_version)
        provenance["expected_jittor_version"] = expected_jittor_version
        core_source = source_info(framework, tree=config["jittor_tree"])
        if config["device"] == "cuda" and not framework.compiler.has_cuda:
            raise RuntimeError("Requested CUDA, but Jittor has no CUDA compiler")
        framework.flags.use_cuda = int(config["device"] == "cuda")
        if config["device"] == "cuda":
            framework.set_device(0)
        plugin.enable()
        provenance["core_source"] = core_source
    else:
        import torch as framework

        validate_pytorch(framework)
        if config["device"] == "cuda" and not framework.cuda.is_available():
            raise RuntimeError("Requested CUDA, but this PyTorch oracle has no CUDA")
        framework.set_num_threads(config["threads"])
        framework.set_num_interop_threads(1)
        device_policy = configure_pytorch_device(framework, config["device"])
        framework.backends.cuda.matmul.allow_tf32 = False
        framework.backends.cudnn.allow_tf32 = False
        provenance = {
            "torch_config": framework.__config__.show(),
            "device_policy": device_policy,
        }

    import tensorcircuit as tc

    provenance["vmap_native_opt_in"] = (
        name == "jittor" and workload == "vqe_vvag_native"
    )
    backend = tc.set_backend(name)
    dtype = config.get("dtype", "complex64")
    rtol, atol = (2e-8, 2e-9) if dtype == "complex128" else (2e-4, 2e-5)
    tc.set_dtype(dtype)
    tc.set_contractor("plain")
    tc_source = source_info(tc, revision=config["tensorcircuit_revision"])
    if "jittor" in sys.modules and "torch" in sys.modules:
        raise RuntimeError("Jittor and PyTorch must not be imported in the same worker")

    def synchronize(result):
        if name == "jittor":
            framework.sync(leaves(result), device_sync=True, weak_sync=False)
        elif config["device"] == "cuda":
            framework.cuda.synchronize()

    def check_device(result):
        for tensor in leaves(result):
            if name == "jittor":
                actual = tensor.location()
                expected = "device" if config["device"] == "cuda" else "cpu"
                if actual != expected or (
                    expected == "device" and int(tensor.device_id) != 0
                ):
                    raise RuntimeError(
                        f"Output/input not on requested device: {actual}"
                    )
            elif tensor.device.type != config["device"]:
                raise RuntimeError(
                    f"Output/input not on requested device: {tensor.device}"
                )

    def capture(result):
        arrays = {}
        for key, tensor in result.items():
            array = (
                tensor.numpy() if name == "jittor" else tensor.detach().cpu().numpy()
            )
            arrays[key] = np.array(array, copy=True)
        if set(arrays) == {"q", "r"}:
            return canonical_qr(arrays)
        if set(arrays) in ({"u", "s", "vh"}, {"eigenvalues", "eigenvectors"}):
            return canonical_spectral(arrays)
        return arrays

    def convert(array):
        tensor = backend.convert_to_tensor(array)
        tensor = backend.device_move(
            tensor, "gpu:0" if config["device"] == "cuda" else "cpu"
        )
        synchronize(tensor)
        check_device(tensor)
        return tensor

    def matrix_input(array, side):
        layout = config.get("matrix_layout", "contiguous")
        if layout not in (f"transpose-{side}", "transpose-both"):
            return convert(array)
        base = convert(np.ascontiguousarray(np.swapaxes(array, -1, -2)))
        permutation = list(range(len(base.shape)))
        permutation[-2], permutation[-1] = permutation[-1], permutation[-2]
        result = backend.transpose(base, permutation)
        synchronize(result)
        check_device(result)
        return result

    input_path = Path(config["input_file"])
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != config["input_sha256"]:
        raise RuntimeError("Input checksum changed")
    with np.load(input_path) as inputs:
        if workload.startswith("cumsum"):
            scan_numpy = np.array(inputs["left"], copy=True)
            matrix = matrix_input(scan_numpy, "left")
            timed_inputs = (matrix,)
            scan_axis = config.get("scan_axis", -1)
            if workload.endswith("value_and_grad"):
                call = one_input_value_and_grad(
                    backend,
                    lambda a: squared_magnitude_sum(
                        backend, backend.cumsum(a, axis=scan_axis)
                    ),
                    matrix,
                )
            else:
                call = lambda: {"value": backend.cumsum(matrix, axis=scan_axis)}
        elif workload.startswith(("svd", "eigh")):
            family = workload.split("_", 1)[0]
            spectral_numpy = np.array(inputs[f"{family}_matrix"], copy=True)
            matrix = convert(spectral_numpy)
            timed_inputs = (matrix,)
            if workload.endswith("value_and_grad"):
                keys = (
                    ("u", "s", "vh")
                    if family == "svd"
                    else ("eigenvalues", "eigenvectors")
                )
                weight_keys = (
                    ("u", "s", "vh") if family == "svd" else ("values", "vectors")
                )
                spectral_weights = {
                    key: convert(inputs[f"{family}_{weight_key}_weights"])
                    for key, weight_key in zip(keys, weight_keys)
                }
                timed_inputs += tuple(spectral_weights.values())

                def spectral_loss(a):
                    factors = spectral_factors(backend, workload, a)
                    return sum(
                        squared_magnitude_sum(backend, factor, spectral_weights[key])
                        for key, factor in factors.items()
                    )

                call = one_input_value_and_grad(backend, spectral_loss, matrix)
            else:
                call = lambda: spectral_factors(backend, workload, matrix)
        elif workload.startswith(("matmul", "solve")):
            left = matrix_input(
                (
                    inputs["solve_matrix"]
                    if workload.startswith("solve")
                    else inputs["left"]
                ),
                "left",
            )
            right = matrix_input(inputs["right"], "right")
            timed_inputs = (left, right)
            operation = (
                backend.solve if workload.startswith("solve") else backend.matmul
            )
            if workload.endswith("value_and_grad"):
                call = two_input_value_and_grad(
                    backend,
                    lambda a, b: squared_magnitude_sum(backend, operation(a, b)),
                    left,
                    right,
                )
            else:
                call = lambda: {"value": operation(left, right)}
        elif workload.startswith("qr"):
            qr_numpy = np.array(inputs["qr_matrix"], copy=True)
            matrix = convert(qr_numpy)
            timed_inputs = (matrix,)
            if workload == "qr":

                def call():
                    q, r = backend.qr(matrix)
                    return {"q": q, "r": r}

            else:
                q_weights, r_weights = convert(inputs["q_weights"]), convert(
                    inputs["r_weights"]
                )
                timed_inputs += (q_weights, r_weights)

                def qr_loss(a):
                    q, r = backend.qr(a)
                    return squared_magnitude_sum(
                        backend, q, q_weights
                    ) + squared_magnitude_sum(backend, r, r_weights)

                call = one_input_value_and_grad(backend, qr_loss, matrix)
        else:
            params = convert(
                inputs["params"]
                if workload in ("vqe_vvag", "vqe_vvag_native")
                else inputs["params"][0]
            )
            timed_inputs = (params,)
            if workload == "sample_state":
                sample_status_numpy = np.array(inputs["sample_status"], copy=True)
                sample_status = convert(sample_status_numpy)
                timed_inputs += (sample_status,)

            def value(p):
                if workload == "sample_state":
                    return sample_state_int64(
                        backend,
                        tfim_circuit(tc, p, config["nqubits"], config["depth"]),
                        config.get("shots", 256),
                        sample_status,
                    )[0]
                if workload == "pauli_expectations":
                    return pauli_expectations(
                        tfim_circuit(tc, p, config["nqubits"], config["depth"]),
                        backend,
                        config["nqubits"],
                    )
                return vqe(
                    tc,
                    backend,
                    p,
                    config["nqubits"],
                    config["depth"],
                    mps=workload.startswith("mps_"),
                    split=(
                        {"max_singular_values": config.get("mps_max_rank", 1)}
                        if workload.startswith("mps_truncated_")
                        else None
                    ),
                )

            function = vqe_transform(backend, name, workload, value)
            if workload.endswith("value_and_grad") or workload in (
                "vqe_vvag",
                "vqe_vvag_native",
            ):

                def call():
                    value, gradient = function(params)
                    return {"value": value, "gradient": gradient}

            else:
                call = lambda: {"value": function(params)}

    (
        call,
        check_trainable_inputs,
        check_trainable_outputs,
        execution,
        execution_scope,
    ) = configure_execution(
        name,
        framework,
        call,
        timed_inputs,
        workload,
        config.get("forward_mode", "backend-default"),
        synchronize_inputs=synchronize,
    )

    def check_timed_inputs():
        check_device(timed_inputs)
        check_trainable_inputs()

    def check_timed_outputs(result):
        check_device(result)
        check_trainable_outputs(result)

    setup_s = time.perf_counter() - started
    _log_stage("setup", "end")
    timing, arrays = measure(
        call,
        synchronize,
        check_timed_outputs,
        capture,
        config["warmup"],
        config["repeat"],
        check_timed_inputs,
        rtol=rtol,
        atol=atol,
        execution_scope=execution_scope,
    )
    _log_stage("output-validation", "begin")
    # A host fetch of an output must not silently migrate persistent timed inputs.
    check_device(timed_inputs)
    validate_output_arrays(arrays, workload, dtype)
    validation = {}
    if workload == "qr":
        validation.update(validate_qr(arrays, qr_numpy, rtol=rtol, atol=atol))
    if workload.startswith("cumsum"):
        validation.update(
            validate_scan(arrays, scan_numpy, scan_axis, rtol=rtol, atol=atol)
        )
    if workload.startswith(("svd", "eigh")):
        if workload.endswith("value_and_grad"):
            # AD agreement alone would miss a shared phase/conjugation bug in
            # an oracle factor; validate complete factors for AD workloads too.
            factors = spectral_factors(backend, workload, matrix)
            synchronize(factors)
            check_device(factors)
            factor_arrays = capture(factors)
        else:
            factor_arrays = arrays
        validate_output_arrays(factor_arrays, workload.split("_", 1)[0], dtype)
        validation.update(
            validate_spectral(factor_arrays, spectral_numpy, rtol=rtol, atol=atol)
        )
        np.savez(
            prefix.with_name(prefix.name + "-spectral-validation").with_suffix(".npz"),
            **factor_arrays,
        )
    if workload in ("pauli_expectations", "sample_state"):
        reference_circuit = tfim_circuit(tc, params, config["nqubits"], config["depth"])
        state = reference_circuit.state()
        synchronize(state)
        check_device(state)
        state_numpy = capture({"state": state})["state"]
        validate_state_array(state_numpy, config["nqubits"], dtype)
        probability = np.abs(state_numpy) ** 2
        probability /= np.sum(probability)
        np.savez(
            prefix.with_name(prefix.name + "-state-validation").with_suffix(".npz"),
            state=state_numpy,
            probability=probability,
        )
        validation["complete_state_reference_saved"] = True
        if workload == "sample_state":
            normalized_samples, native_dtype = sample_state_int64(
                backend, reference_circuit, config.get("shots", 256), sample_status
            )
            synchronize(normalized_samples)
            check_device(normalized_samples)
            replay_arrays = capture({"value": normalized_samples})
            validate_output_arrays(replay_arrays, workload, dtype)
            np.testing.assert_array_equal(replay_arrays["value"], arrays["value"])
            expected = numpy_state_samples(state_numpy, sample_status_numpy)
            if arrays["value"].shape != expected.shape:
                raise ValueError("Unexpected sample output shape")
            np.testing.assert_array_equal(arrays["value"], expected)
            validation.update(
                sampling="explicit external status; RNG generation excluded",
                sample_count=int(expected.size),
                sample_cdf_checked=True,
                native_sample_dtype=native_dtype,
                sample_output_dtype="int64",
                sample_output_normalization="cast_to_int64_inside_timed_call",
            )
        else:
            expected = numpy_pauli_expectations(state_numpy, config["nqubits"])
            if arrays["value"].shape != expected.shape:
                raise ValueError("Unexpected Pauli output shape")
            np.testing.assert_allclose(arrays["value"], expected, rtol=rtol, atol=atol)
            validation.update(
                pauli_term_count=int(expected.size), pauli_state_reference=True
            )
    _log_stage("output-validation", "end")
    if workload.startswith("mps_"):
        _log_stage("mps-dense-validation", "begin")
        # This validation is untimed and uses the same parameters and ansatz.
        truncated = workload.startswith("mps_truncated_")
        split = (
            {"max_singular_values": config.get("mps_max_rank", 1)} if truncated else {}
        )
        circuit = tfim_circuit(
            tc, params, config["nqubits"], config["depth"], mps=True, split=split
        )
        dense = tfim_circuit(tc, params, config["nqubits"], config["depth"])
        states = {"mps_state": circuit.state(), "dense_state": dense.state()}
        synchronize(states)
        check_device(states)
        state_arrays = capture(states)
        for state_array in state_arrays.values():
            validate_state_array(state_array, config["nqubits"], dtype)
        bonds = circuit.get_bond_dimensions()
        if truncated:
            if circuit.split != split or max(bonds) > split["max_singular_values"]:
                raise ValueError(
                    "MPS truncation did not respect the requested rank cap"
                )
            if np.allclose(
                state_arrays["mps_state"],
                state_arrays["dense_state"],
                rtol=rtol,
                atol=atol,
            ):
                raise ValueError(
                    "Degenerate benchmark: the MPS rank cap did not truncate the state"
                )
            expected_energy = -np.sum(
                numpy_pauli_expectations(state_arrays["mps_state"], config["nqubits"])
            )
            np.testing.assert_allclose(
                arrays["value"], expected_energy, rtol=rtol, atol=atol
            )
        else:
            np.testing.assert_allclose(
                state_arrays["mps_state"],
                state_arrays["dense_state"],
                rtol=rtol,
                atol=atol,
            )
            np.testing.assert_allclose(
                np.sum(np.abs(state_arrays["mps_state"]) ** 2), 1, rtol=rtol, atol=atol
            )
        if not truncated and (circuit.split != {} or max(bonds) <= 1):
            raise ValueError(
                "MPS benchmark requires entangling gates and no truncation"
            )
        if "gradient" in arrays and not truncated:
            dense_call = one_input_value_and_grad(
                backend,
                lambda p: vqe(tc, backend, p, config["nqubits"], config["depth"]),
                params,
            )
            dense_result = dense_call()
        else:
            dense_result = {"value": tfim_energy(dense, backend, config["nqubits"])}
        synchronize(dense_result)
        check_device(dense_result)
        dense_arrays = capture(dense_result)
        if not truncated:
            for key in arrays:
                np.testing.assert_allclose(
                    arrays[key], dense_arrays[key], rtol=rtol, atol=atol
                )
        np.savez(
            prefix.with_name(prefix.name + "-dense-validation").with_suffix(".npz"),
            **state_arrays,
            **dense_arrays,
        )
        validation.update(
            mps_split_rules=split,
            mps_bond_dimensions=list(map(int, bonds)),
            dense_state_max_abs=float(
                np.max(np.abs(state_arrays["mps_state"] - state_arrays["dense_state"]))
            ),
            dense_gradient_checked="gradient" in arrays and not truncated,
            truncated_state_energy_checked=truncated,
        )
        _log_stage("mps-dense-validation", "end")
    _log_stage("finalize", "begin")
    if name == "jittor":
        final_plugin = plugin_provenance(plugin, plugin_source)
        if any(final_plugin[key] != provenance[key] for key in final_plugin):
            raise RuntimeError("Plugin source/provenance changed during measurement")
    np.savez(prefix.with_suffix(".npz"), **arrays)
    result = {
        "status": "ok",
        "backend": name,
        "workload": workload,
        "precision": dtype,
        "execution": execution,
        "validation": validation,
        "matrix_layout": (
            config.get("matrix_layout", "contiguous")
            if workload.startswith(("matmul", "solve", "cumsum"))
            else None
        ),
        "device": config["device"],
        "threads": config["threads"],
        "affinity": (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        "input_sha256": config["input_sha256"],
        "tensorcircuit": tc_source,
        "setup_s": setup_s,
        "python": sys.version,
        "executable": sys.executable,
        "framework_version": framework.__version__,
        "framework_file": framework.__file__,
        "runtime_environment": {
            key: os.environ.get(key)
            for key in (
                "JITTOR_HOME",
                "JT_BUILD_NVCC_PATH",
                "JT_BUILD_USE_MKL",
                "JT_BUILD_USE_BLAS",
                "JT_BUILD_BLAS_LIB_PATH",
                "JT_USE_PARALLEL_OP_COMPILER",
                "JITTOR_TORCH_SHIM",
                "CUDA_PATH",
                "CUDA_VISIBLE_DEVICES",
                "OMP_NUM_THREADS",
                "OMP_THREAD_LIMIT",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "OMP_PROC_BIND",
                "OMP_PLACES",
                "NVIDIA_TF32_OVERRIDE",
            )
        },
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "scipy", "tensorcircuit-ng", "tensornetwork-ng")
        },
        "output_shapes": {key: list(value.shape) for key, value in arrays.items()},
        "batching": (
            (
                "PyTorch native vmap"
                if name == "pytorch"
                else (
                    "Jittor native vmap (explicit opt-in)"
                    if workload == "vqe_vvag_native"
                    else "Jittor loop fallback (default)"
                )
            )
            if workload in ("vqe_vvag", "vqe_vvag_native")
            else None
        ),
        "provenance": provenance,
        **timing,
    }
    prefix.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    _log_stage("finalize", "end")


if __name__ == "__main__":
    main()
