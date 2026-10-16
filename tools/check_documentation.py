"""Run the named Jittor quick-start examples from the installed beta wheel.

Activate the CPU or CUDA profile before starting this process. Parsing and CLI
validation use only the standard library; importing this module imports no ML
frameworks. This checks documentation examples, not the full backend test suite.
"""

import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import textwrap
from typing import Any, Dict, List, Optional, Sequence

BLOCK_NAMES = (
    "jittor-setup",
    "jittor-bell",
    "jittor-gradient",
    "jittor-batch",
    "jittor-sampling",
    "jittor-mps",
    "jittor-device",
)
_DIRECTIVE = re.compile(r"^( *)\.\. code-block:: python\s*$")
_OPTION = re.compile(r"^\s*:([\w-]+):\s*(.*?)\s*$")


def parse_named_blocks(source: str) -> Dict[str, str]:
    """Extract the documented Python blocks, rejecting incomplete examples."""
    lines = source.splitlines()
    blocks: Dict[str, str] = {}
    index = 0
    while index < len(lines):
        directive = _DIRECTIVE.match(lines[index])
        index += 1
        if directive is None:
            continue
        indentation = len(directive.group(1))
        body: List[str] = []
        while index < len(lines):
            line = lines[index]
            if line.strip() and len(line) - len(line.lstrip(" ")) <= indentation:
                break
            body.append(line)
            index += 1
        name = None
        code_start = 0
        for code_start, line in enumerate(body):
            if not line.strip():
                continue
            option = _OPTION.match(line)
            if option is None:
                break
            if option.group(1) == "name":
                if name is not None:
                    raise ValueError("A code block has more than one :name: option")
                name = option.group(2)
        else:
            code_start = len(body)
        if name is None or not name.startswith("jittor-"):
            continue
        if name not in BLOCK_NAMES:
            raise ValueError(f"Unknown Jittor example block: {name}")
        if name in blocks:
            raise ValueError(f"Duplicate Jittor example block: {name}")
        code = textwrap.dedent("\n".join(body[code_start:])).strip() + "\n"
        if not code.strip():
            raise ValueError(f"Empty Jittor example block: {name}")
        compile(code, f"<documentation:{name}>", "exec")
        blocks[name] = code
    missing = [name for name in BLOCK_NAMES if name not in blocks]
    if missing:
        raise ValueError(f"Missing Jittor example blocks: {', '.join(missing)}")
    if tuple(blocks) != BLOCK_NAMES:
        raise ValueError("Jittor example blocks are not in the documented order")
    return blocks


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Jittor RST guide")
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    args = parser.parse_args(argv)
    if not args.source.is_file():
        parser.error(f"Documentation source is not a file: {args.source}")
    return args


def require_installed_beta() -> Dict[str, str]:
    """Check distribution metadata and the actual imported plugin location."""
    distribution = metadata.distribution("jittor-tensorcircuit")
    if distribution.version != "0.1.0b1":
        raise RuntimeError(f"Expected plugin 0.1.0b1, got {distribution.version}")
    if metadata.version("jittor") != "2.0.0":
        raise RuntimeError("The beta examples require Jittor 2.0.0")
    if distribution.read_text("WHEEL") is None:
        raise RuntimeError("The plugin must be installed from a wheel")
    direct_url = distribution.read_text("direct_url.json")
    if direct_url is not None and "dir_info" in json.loads(direct_url):
        raise RuntimeError("An editable/source plugin install is not wheel acceptance")

    import jittor_tensorcircuit as plugin

    actual = Path(plugin.__file__).resolve()
    expected = Path(
        distribution.locate_file("jittor_tensorcircuit/__init__.py")
    ).resolve()
    if actual != expected or not expected.is_file():
        raise RuntimeError(f"Plugin import does not come from its wheel: {actual}")
    if plugin.__version__ != distribution.version:
        raise RuntimeError("Plugin runtime and distribution versions disagree")
    return {
        "plugin_version": distribution.version,
        "plugin_file": str(actual),
        "jittor_version": metadata.version("jittor"),
        "tensorcircuit_version": metadata.version("tensorcircuit-ng"),
    }


def check_tensor(
    namespace: Dict[str, Any],
    name: str,
    shape: Sequence[int],
    dtype: str,
    expected: Any = None,
) -> Any:
    """Check public tensor metadata and values, allowing documented host fetch."""
    backend, np = namespace["K"], namespace["np"]
    tensor = namespace[name]
    if tuple(backend.shape_tuple(tensor)) != tuple(shape):
        raise AssertionError(
            f"{name}: expected shape {tuple(shape)}, got {tensor.shape}"
        )
    if backend.dtype(tensor) != dtype:
        raise AssertionError(f"{name}: expected dtype {dtype}, got {tensor.dtype}")
    array = np.asarray(backend.numpy(tensor))
    if array.shape != tuple(shape) or array.dtype != np.dtype(dtype):
        raise AssertionError(f"{name}: host conversion changed shape or dtype")
    if not np.all(np.isfinite(array)):
        raise AssertionError(f"{name}: nonfinite values")
    if expected is not None:
        np.testing.assert_allclose(array, expected, rtol=1e-5, atol=1e-6, err_msg=name)
    return array


def check_example(name: str, namespace: Dict[str, Any]) -> List[str]:
    """Verify the documented examples against independent analytic results."""
    backend, np = namespace["K"], namespace["np"]
    params = np.array([0.2, -0.4], dtype=np.float32)

    def reference(theta: Any) -> Any:
        x, y = theta[..., 0], theta[..., 1]
        return np.cos(x) * (1 + np.cos(y)), np.stack(
            [-np.sin(x) * (1 + np.cos(y)), -np.cos(x) * np.sin(y)], axis=-1
        )

    if name == "jittor-setup":
        if backend.name != "jittor" or namespace["tc"].dtypestr != "complex64":
            raise AssertionError("The guide did not select Jittor complex64")
        return ["backend_registration", "complex64_profile"]
    if name == "jittor-bell":
        state = check_tensor(
            namespace, "state", (4,), "complex64", np.array([1, 0, 0, 1]) / np.sqrt(2)
        )
        check_tensor(namespace, "zz", (), "float32", 1)
        np.testing.assert_allclose(np.vdot(state, state), 1, rtol=1e-5, atol=1e-6)
        return ["bell_state_shape_dtype_value_norm", "bell_zz_scalar_dtype_value"]
    if name == "jittor-gradient":
        check_tensor(namespace, "params", (2,), "float32", params)
        expected_value, expected_gradient = reference(params)
        check_tensor(namespace, "value", (), "float32", expected_value)
        check_tensor(namespace, "gradient", (2,), "float32", expected_gradient)
        return ["real_parameters", "analytic_energy", "analytic_gradient"]
    if name == "jittor-batch":
        batch = np.array([[0.2, -0.4], [0.1, 0.3]], dtype=np.float32)
        check_tensor(namespace, "batch", (2, 2), "float32", batch)
        expected_values, expected_gradients = reference(batch)
        check_tensor(namespace, "values", (2,), "float32", expected_values)
        check_tensor(namespace, "gradients", (2, 2), "float32", expected_gradients)
        return ["batch_inputs", "batched_analytic_values", "batched_analytic_gradients"]
    if name == "jittor-sampling":
        samples = check_tensor(namespace, "samples", (8, 2), "int64")
        if not np.all((samples == 0) | (samples == 1)):
            raise AssertionError("Bell samples are not binary")
        np.testing.assert_array_equal(samples[:, 0], samples[:, 1])
        replay = namespace["bell"].sample(
            batch=8,
            allow_state=True,
            format="sample_bin",
            random_generator=backend.get_random_state(42),
        )
        np.testing.assert_array_equal(samples, backend.numpy(replay))
        return ["sample_shape_dtype", "bell_sample_support", "seeded_sample_replay"]
    if name == "jittor-mps":
        check_tensor(
            namespace, "mps_state", (4,), "complex64", [np.cos(0.3), 0, 0, np.sin(0.3)]
        )
        if namespace["mps"].get_bond_dimensions() != [1, 2, 1]:
            raise AssertionError("The two-qubit MPS did not retain its expected rank")
        return ["mps_state_shape_dtype_value", "mps_bond_rank"]
    if name == "jittor-device":
        expected_value, expected_gradient = reference(params)
        check_tensor(namespace, "gpu_params", (2,), "float32", params)
        check_tensor(namespace, "gpu_value", (), "float32", expected_value)
        check_tensor(namespace, "gpu_gradient", (2,), "float32", expected_gradient)
        # The guide prints numpy(gpu_value); that documented host fetch must
        # not be mistaken for a failure of the preceding CUDA assertions.
        fresh_params = backend.device_move(backend.convert_to_tensor(params), "gpu:0")
        fresh_value, fresh_gradient = backend.value_and_grad(namespace["energy"])(
            fresh_params
        )
        for tensor in (fresh_params, fresh_value, fresh_gradient):
            tensor.sync(device_sync=True, weak_sync=False)
        for tensor in (fresh_params, fresh_value, fresh_gradient):
            if tensor.location() != "device" or backend.device(tensor) != "gpu:0":
                raise AssertionError(
                    "Fresh value/gradient probe did not execute on CUDA"
                )
        np.testing.assert_allclose(
            backend.numpy(fresh_value), expected_value, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            backend.numpy(fresh_gradient), expected_gradient, rtol=1e-5, atol=1e-6
        )
        return ["cuda_analytic_value_gradient", "fresh_cuda_storage_value_gradient"]
    raise ValueError(f"No numerical checks for documentation block {name}")


def execute_examples(
    blocks: Dict[str, str], source: Path, device: str
) -> Dict[str, Any]:
    """Execute the guide in one namespace, with explicit runtime placement."""
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported documentation profile: {device}")
    provenance = require_installed_beta()

    import jittor as jt

    if jt.__version__ != "2.0.0":
        raise RuntimeError(f"Expected Jittor runtime 2.0.0, got {jt.__version__}")
    if device == "cuda" and not jt.compiler.has_cuda:
        raise RuntimeError("CUDA requested, but Jittor has no CUDA compiler")
    jt.flags.use_cuda = int(device == "cuda")
    if device == "cuda":
        jt.flags.device_id = 0
    probe = jt.ones((1,), dtype="float32")
    probe.sync(device_sync=True, weak_sync=False)
    expected_location = "device" if device == "cuda" else "cpu"
    if probe.location() != expected_location:
        raise RuntimeError(f"Expected {expected_location}, got {probe.location()}")

    namespace: Dict[str, Any] = {"__name__": "__documentation__"}
    executed = []
    checks = []
    for name in BLOCK_NAMES:
        if name == "jittor-device" and device == "cpu":
            continue
        exec(compile(blocks[name], f"{source}:{name}", "exec"), namespace)
        if int(jt.flags.use_cuda) != int(device == "cuda"):
            raise RuntimeError(f"{name} changed the requested device profile")
        checks.extend(check_example(name, namespace))
        executed.append(name)
        print(f"DOCUMENTATION_BLOCK_OK {name}", flush=True)
    return {
        "device": device,
        "executed_blocks": executed,
        "numerical_checks": checks,
        "provenance": provenance,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    raw_source = args.source.read_bytes()
    source = raw_source.decode("utf-8")
    blocks = parse_named_blocks(source)
    report = execute_examples(blocks, args.source.resolve(), args.device)
    report["source_sha256"] = hashlib.sha256(raw_source).hexdigest()
    print("DOCUMENTATION_VALIDATION_OK " + json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
