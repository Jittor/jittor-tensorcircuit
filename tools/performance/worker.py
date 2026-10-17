"""One backend and workload per process; invoke through run.py."""

from __future__ import annotations

import hashlib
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


def measure(call, synchronize, check_device, capture, warmup, repeat, check_inputs):
    def once(snapshot=False):
        check_inputs()
        started = time.perf_counter()
        result = call()
        synchronize(result)
        elapsed = time.perf_counter() - started
        check_device(result)
        arrays = capture(result) if snapshot else None
        # Do not retain the previous lazy graph while constructing the next one.
        return elapsed, arrays

    first_s, first = once(snapshot=True)
    warmup_samples = [once()[0] for _ in range(warmup)]
    samples = []
    for index in range(repeat):
        elapsed, final = once(snapshot=index == repeat - 1)
        samples.append(elapsed)
    for key in first:
        np.testing.assert_allclose(final[key], first[key], rtol=2e-4, atol=2e-5)
        if not np.isfinite(final[key]).all():
            raise ValueError(f"Nonfinite output: {key}")
    return {
        "first_call_s": first_s,
        "warmup_samples_s": warmup_samples,
        "samples_s": samples,
        "p50_s": float(np.percentile(samples, 50)),
        "p90_s": float(np.percentile(samples, 90)),
        "repeatability": "first and final complete outputs/gradients match",
    }, final


def vqe(tc, backend, params, nqubits, depth):
    circuit = tc.Circuit(nqubits)
    for index in range(nqubits):
        circuit.h(index)
    for layer in range(depth):
        for index in range(nqubits - 1):
            circuit.rzz(index, index + 1, theta=params[layer, 0, index])
        for index in range(nqubits):
            circuit.rx(index, theta=params[layer, 1, index])
    energy = -circuit.expectation_ps(x=[0])
    for index in range(1, nqubits):
        energy = energy - circuit.expectation_ps(x=[index])
    for index in range(nqubits - 1):
        energy = energy - circuit.expectation_ps(z=[index, index + 1])
    return backend.real(energy)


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
    if workload == "vqe_value_and_grad":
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
    started = time.perf_counter()
    if config["tensorcircuit_source"]:
        sys.path.insert(0, config["tensorcircuit_source"])
    plugin_source = configure_plugin_source(name, config.get("plugin_source"))
    if name == "jittor":
        import jittor as framework
        import jittor_tensorcircuit as plugin

        provenance = plugin_provenance(plugin, plugin_source)
        if framework.__version__ != "2.0.0":
            raise RuntimeError("Expected Jittor 2.0.0")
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
        framework.set_default_device(config["device"])
        framework.backends.cuda.matmul.allow_tf32 = False
        framework.backends.cudnn.allow_tf32 = False
        provenance = {"torch_config": framework.__config__.show()}

    import tensorcircuit as tc

    provenance["vmap_native_opt_in"] = (
        name == "jittor" and workload == "vqe_vvag_native"
    )
    backend = tc.set_backend(name)
    tc.set_dtype("complex64")
    tc.set_contractor("plain")
    tc_source = source_info(tc, revision=config["tensorcircuit_revision"])
    if "jittor" in sys.modules and "torch" in sys.modules:
        raise RuntimeError("Jittor and PyTorch must not be imported in the same worker")

    def leaves(result):
        return list(result) if isinstance(result, tuple) else [result]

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
        names = ("value", "gradient") if isinstance(result, tuple) else ("value",)
        for key, tensor in zip(names, leaves(result)):
            array = (
                tensor.numpy() if name == "jittor" else tensor.detach().cpu().numpy()
            )
            arrays[key] = np.array(array, copy=True)
        return arrays

    def convert(array):
        tensor = backend.convert_to_tensor(array)
        tensor = backend.device_move(
            tensor, "gpu:0" if config["device"] == "cuda" else "cpu"
        )
        synchronize(tensor)
        check_device(tensor)
        return tensor

    input_path = Path(config["input_file"])
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != config["input_sha256"]:
        raise RuntimeError("Input checksum changed")
    with np.load(input_path) as inputs:
        if workload == "matmul":
            left, right = convert(inputs["left"]), convert(inputs["right"])
            call = lambda: backend.matmul(left, right)
        else:
            params = convert(
                inputs["params"]
                if workload in ("vqe_vvag", "vqe_vvag_native")
                else inputs["params"][0]
            )

            def value(p):
                return vqe(tc, backend, p, config["nqubits"], config["depth"])

            function = vqe_transform(backend, name, workload, value)
            call = lambda: function(params)

    setup_s = time.perf_counter() - started
    timing, arrays = measure(
        call,
        synchronize,
        check_device,
        capture,
        config["warmup"],
        config["repeat"],
        lambda: check_device((left, right) if workload == "matmul" else params),
    )
    # A host fetch of an output must not silently migrate persistent timed inputs.
    check_device((left, right) if workload == "matmul" else params)
    if name == "jittor":
        final_plugin = plugin_provenance(plugin, plugin_source)
        if any(final_plugin[key] != provenance[key] for key in final_plugin):
            raise RuntimeError("Plugin source/provenance changed during measurement")
    expected_dtype = np.dtype("complex64" if workload == "matmul" else "float32")
    if any(array.dtype != expected_dtype for array in arrays.values()):
        raise RuntimeError(f"Unexpected output dtype; expected {expected_dtype}")
    np.savez(prefix.with_suffix(".npz"), **arrays)
    result = {
        "status": "ok",
        "backend": name,
        "workload": workload,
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
                "JITTOR_TORCH_SHIM",
                "CUDA_PATH",
                "CUDA_VISIBLE_DEVICES",
                "OMP_NUM_THREADS",
                "OMP_THREAD_LIMIT",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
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


if __name__ == "__main__":
    main()
