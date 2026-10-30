"""Isolated native-Jittor gap audit; never imports the TensorCircuit adapter.

Run inside an already activated, isolated CPU/CUDA profile, for example::

    python native_gap_probe.py --device cpu --timeout 900
    python native_gap_probe.py --device cuda --group transpose --timeout 900

Each case runs in a fresh subprocess, sequentially, so a native crash or a
poisoned CUDA context cannot hide later cases. A completed audit is NOT a claim
that all contracts pass: read each case's status and comparison booleans. The
parent prints JSON lines (including child logs) followed by one completion JSON.
No framework is imported for --list or by the coordinating parent process.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import warnings

PREFIX = "NATIVE_GAP_CASE_JSON "
DTYPES = ("float32", "float64", "complex64", "complex128")
SAVED_LAYOUTS = (
    "direct",
    "tuple",
    "list",
    "dict",
    "nested_tuple",
    "nested_list",
    "nested_dict",
    "nested_mixed",
)
CASES = (
    ["function:" + dtype for dtype in DTYPES]
    + [
        "function_saved:" + dtype + ":" + layout
        for dtype in ("float32", "complex64")
        for layout in SAVED_LAYOUTS
    ]
    + ["zero:" + name for name in ("fmod", "mod", "floor_divide")]
    + [
        "sgd:" + mode + ":" + fused
        for mode in ("absent", "explicit_zero", "explicit_none")
        for fused in ("false", "auto")
    ]
    + ["capture:external", "capture:internal"]
    + [
        "transpose:" + dtype + ":" + side
        for dtype in DTYPES
        for side in ("left", "right", "both")
    ]
    + [
        "pow:" + dtype + ":" + exponent
        for dtype in ("complex64", "complex128")
        for exponent in ("integer", "fractional", "complex")
    ]
    + [
        group + ":" + dtype + ":" + layout
        for group in ("residency", "clone")
        for dtype in ("float32", "complex64")
        for layout in ("contiguous", "strided")
    ]
)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _child(args):
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # A profile must configure the compiler before this first import.
    import numpy as np
    import jittor as jt

    jt.flags.use_cuda = int(args.device == "cuda")
    if args.device == "cuda":
        jt.flags.device_id = 0
    location = "device" if args.device == "cuda" else "cpu"
    source = Path(jt.__file__).resolve()
    if args.core_root:
        source.relative_to(Path(args.core_root).resolve())
    metadata = {
        "jittor_file": str(source),
        "jittor_version": str(jt.__version__),
        "python": sys.version,
        "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "jittor_home": os.environ.get("JITTOR_HOME"),
        "torch_shim": os.environ.get("JITTOR_TORCH_SHIM"),
        "runtime_flags": {
            key: getattr(jt.flags, key, None)
            for key in (
                "use_cuda",
                "device_id",
                "save_mem",
                "transpose_storage_view",
                "use_cuda_managed_allocator",
                "lazy_execution",
            )
        },
    }
    root = source.parents[2]
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    metadata["core_commit"] = (
        revision.stdout.strip() if revision.returncode == 0 else None
    )
    print(
        "NATIVE_GAP_SOURCE_JSON " + json.dumps(_jsonable(metadata), sort_keys=True),
        flush=True,
    )
    if "torch" in sys.modules or "jittor_tensorcircuit" in sys.modules:
        raise RuntimeError("Native probe unexpectedly imported torch or the adapter")

    def arrays(*values):
        jt.sync(list(values), device_sync=True, weak_sync=False)
        placements = [str(value.location()) for value in values]
        if placements != [location] * len(values):
            raise AssertionError(
                "Wrong physical locations before host fetch: " + str(placements)
            )
        if args.device == "cuda" and any(int(value.device_id) != 0 for value in values):
            raise AssertionError("Wrong CUDA device before host fetch")
        return [np.asarray(value.numpy()).copy() for value in values]

    def storage(value):
        # This is an observation only: never repair placement or synchronize a
        # tensor between the post-read snapshot and these property queries.
        return {
            "location": str(value.location()),
            "device": str(value.device),
            "device_id": int(value.device_id),
            "address": int(value._storage_address),
            "contiguous": bool(value._storage_is_contiguous()),
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }

    def compare(actual, expected):
        actual, expected = np.asarray(actual), np.asarray(expected)
        same_shape = actual.shape == expected.shape
        double = actual.dtype in (np.dtype("float64"), np.dtype("complex128"))
        rtol, atol = (1e-10, 1e-10) if double else (3e-5, 3e-6)
        passed = same_shape and bool(
            np.allclose(actual, expected, rtol=rtol, atol=atol)
        )
        return {
            "actual": _jsonable(actual),
            "expected": _jsonable(expected),
            "dtype": str(actual.dtype),
            "shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "rtol": rtol,
            "atol": atol,
            "max_absolute_error": (
                float(np.max(np.abs(actual - expected))) if same_shape else None
            ),
            "passed": passed,
        }

    # Fail before any operation-specific conclusion if the profile is not real.
    device_probe = jt.ones((2,), dtype="float32") + 1
    arrays(device_probe)
    metadata["physical_device_verified"] = True
    kind, *parts = args.child.split(":")
    data = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if kind == "function":
            dtype = parts[0]

            class Cube(jt.Function):
                def execute(self, x):
                    self.x = x
                    return x * x * x

                def grad(self, g):
                    return 3 * self.x * self.x * g

            x = jt.array([2.0], dtype=dtype).start_grad()
            value = (
                Cube.apply(x).real.sum()
                if dtype.startswith("complex")
                else Cube.apply(x).sum()
            )
            first = jt.grad(value, x)
            second = jt.grad(
                first.real.sum() if dtype.startswith("complex") else first.sum(), x
            )
            first_np, second_np = arrays(first, second)
            data = {
                "first": compare(first_np, np.array([12.0], dtype=dtype)),
                "second": compare(second_np, np.array([12.0], dtype=dtype)),
            }
        elif kind == "function_saved":
            dtype, layout = parts
            is_complex = dtype.startswith("complex")

            def pack(value):
                if layout == "direct":
                    return value
                if layout == "tuple":
                    return (value,)
                if layout == "list":
                    return [value]
                if layout == "dict":
                    return {"x": value}
                if layout == "nested_tuple":
                    return ((value,),)
                if layout == "nested_list":
                    return [[value]]
                if layout == "nested_dict":
                    return {"outer": {"x": value}}
                return ([{"x": [value]}],)

            def unpack(saved):
                if layout == "direct":
                    return saved
                if layout in ("tuple", "list"):
                    return saved[0]
                if layout == "dict":
                    return saved["x"]
                if layout in ("nested_tuple", "nested_list"):
                    return saved[0][0]
                if layout == "nested_dict":
                    return saved["outer"]["x"]
                return saved[0][0]["x"][0]

            class SavedCube(jt.Function):
                def execute(self, x):
                    # Do not save another direct alias: rebinding that alias
                    # would also repair the container and mask the boundary.
                    self.saved = pack(x)
                    return x * x * x

                def grad(self, g):
                    saved_x = unpack(self.saved)
                    derivative = 3 * saved_x * saved_x
                    # For L=Re(z**3), the complex gradient is conj(3*z**2).
                    return (derivative.conj() if is_complex else derivative) * g

            raw = np.array(
                [2 + 1j, -1.5 + 0.5j] if is_complex else [2, -1.5], dtype=dtype
            )
            x = jt.array(raw, dtype=dtype).start_grad()
            output = SavedCube.apply(x)
            loss = output.real.sum() if is_complex else output.sum()
            first = jt.grad(loss, x)
            second_loss = first.real.sum() if is_complex else first.sum()
            second = jt.grad(second_loss, x)
            value_np, first_np, second_np = arrays(output, first, second)
            # d Re(3*conj(z)**2) / dz in the real-loss convention is 6*conj(z).
            data = {
                "saved_layout": layout,
                "input": _jsonable(raw),
                "forward": compare(value_np, raw * raw * raw),
                "first": compare(first_np, np.conj(3 * raw * raw)),
                "second": compare(second_np, 6 * np.conj(raw)),
                "second_loss": "real(first_gradient).sum()",
            }
        elif kind == "zero":
            x = jt.array([7, 9], dtype="int64")
            y = jt.array([0, 2], dtype="int64")
            try:
                result = getattr(jt, parts[0])(x, y)
                result_np = arrays(result)[0]
            except (RuntimeError, ZeroDivisionError) as error:
                # Compilation/unsupported exceptions are not zero-division parity.
                message = str(error)
                data = {
                    "exception_type": type(error).__name__,
                    "exception_message": message,
                    "torch_exception_contract_passed": isinstance(
                        error, ZeroDivisionError
                    )
                    or "ZeroDivisionError" in message
                    or "division by zero" in message.lower(),
                }
            else:
                with np.errstate(all="ignore"):
                    expected = getattr(np, parts[0])(
                        np.array([7, 9], dtype="int64"), np.array([0, 2], dtype="int64")
                    )
                data = {
                    "numpy_result_contract": compare(result_np, expected),
                    "torch_exception_contract_passed": False,
                    "returned_without_process_crash": True,
                }
        elif kind == "sgd":
            mode, fused_name = parts
            fused = False if fused_name == "false" else None
            a, b = [jt.array([1.0], dtype="float32").start_grad() for _ in range(2)]
            opt = jt.optim.SGD([a, b], lr=0.1, momentum=0.8, dampening=0.2, fused=fused)
            rows = []
            # Analytical PyTorch recurrence; a missing grad is not a zero grad.
            expected_b = [1.0, 0.84 if mode == "explicit_zero" else 0.8]
            expected_flags = [[True, mode == "explicit_zero"], [True, True]]
            expected_buffers = [
                [2.0, 0.0],
                [3.2, 1.6 if mode == "explicit_zero" else 2.0],
            ]
            for step in range(2):
                if mode == "explicit_none":
                    opt.param_groups[0]["grads"] = [
                        jt.ones_like(a) * 2,
                        None if step == 0 else jt.ones_like(b) * 2,
                    ]
                    opt.step()
                else:
                    loss = 2 * a
                    if step or mode == "explicit_zero":
                        loss = loss + (2 if step else 0) * b
                    opt.step(loss.sum())
                group = opt.param_groups[0]
                actual = arrays(a, b, *group["values"])
                flags = list(group["momentum_initialized"])
                rows.append(
                    {
                        "step": step,
                        "a": compare(
                            actual[0],
                            np.array([0.8, 0.48][step : step + 1], dtype="float32"),
                        ),
                        "b": compare(
                            actual[1], np.array([expected_b[step]], dtype="float32")
                        ),
                        "buffers": [
                            compare(value, np.array([expected], dtype="float32"))
                            for value, expected in zip(
                                actual[2:], expected_buffers[step]
                            )
                        ],
                        "flags": flags,
                        "expected_flags": expected_flags[step],
                        "flags_passed": flags == expected_flags[step],
                    }
                )
            data = {"fused_requested": fused, "mode": mode, "steps": rows}
        elif kind == "capture":
            internal = parts[0] == "internal"

            def loss(x):
                return (x * x).sum()

            def inside(x):
                value = loss(x)
                return value, jt.grad(value, x)

            captured = jt.capture_step(inside if internal else loss, record=False)
            rows = []
            for number in (2.0, 3.0, 4.0):
                x = jt.array([number], dtype="float32").start_grad()
                arrays(x)
                if internal:
                    value, gradient = captured(x)
                else:
                    value = captured(x)
                    gradient = jt.grad(value, x)
                value_np, gradient_np = arrays(value, gradient)
                rows.append(
                    {
                        "x": number,
                        "value": compare(
                            value_np, np.asarray(number * number, dtype="float32")
                        ),
                        "gradient": compare(
                            gradient_np, np.asarray([2 * number], dtype="float32")
                        ),
                        "stats": dict(captured.stats),
                        "refused": _jsonable(captured.refused),
                    }
                )
            data = {"steps": rows, "replayed": captured.stats.get("replayed", 0) > 0}
        elif kind == "transpose":
            dtype, side = parts
            jt.flags.transpose_storage_view = 0
            raw = [
                np.arange(6).reshape(2, 3) * 0.07 - 0.23,
                np.arange(12).reshape(3, 4) * 0.07 - 0.12,
            ]
            if dtype.startswith("complex"):
                raw = [value + 1j * (0.13 - 0.17 * value) for value in raw]
            raw = [value.astype(dtype) for value in raw]
            sides = [0, 1] if side == "both" else [0 if side == "left" else 1]
            operands = [jt.array(value, dtype=dtype).start_grad() for value in raw]
            bases = []
            for index in sides:
                base = jt.array(raw[index].T.copy(), dtype=dtype).start_grad()
                bases.append(base)
                operands[index] = base.transpose((1, 0))
            view_metadata = [
                {
                    "side": index,
                    "contiguous": bool(operands[index]._storage_is_contiguous()),
                    "transpose_view": bool(operands[index]._is_last2_transpose_view()),
                }
                for index in sides
            ]
            product = jt.matmul(*operands)
            loss = (
                (product * product.conj()).real.sum()
                if dtype.startswith("complex")
                else (product * product).sum()
            )
            gradients = jt.grad(loss, operands + bases)
            actual = arrays(product, *gradients)
            expected_output = raw[0] @ raw[1]
            expected_grads = [
                2 * expected_output @ raw[1].conj().T,
                2 * raw[0].conj().T @ expected_output,
            ]
            expected = expected_grads + [expected_grads[index].T for index in sides]
            data = {
                "view_metadata": view_metadata,
                "forward": compare(actual[0], expected_output),
                "gradients": [
                    compare(value, reference)
                    for value, reference in zip(actual[1:], expected)
                ],
                "target_order": ["left_operand", "right_operand"]
                + ["base_" + str(index) for index in sides],
            }
        elif kind == "pow":
            dtype, exponent_name = parts
            exponent = {"integer": 3, "fractional": 0.5, "complex": 1 + 0.25j}[
                exponent_name
            ]
            raw = np.array([1 + 1j, -2j], dtype=dtype)
            x = jt.array(raw, dtype=dtype).start_grad()
            result = x**exponent
            gradient = jt.grad(result.real.sum(), x)
            value_np, gradient_np = arrays(result, gradient)
            data = {
                "exponent": _jsonable(exponent),
                "forward": compare(value_np, raw**exponent),
                "gradient": compare(
                    gradient_np, np.conj(exponent * raw ** (exponent - 1))
                ),
            }
        elif kind in ("residency", "clone"):
            dtype, layout = parts
            raw = (np.arange(12).reshape(3, 4) * 0.125 - 0.5).astype(dtype)
            if dtype.startswith("complex"):
                raw = raw + np.asarray(0.25j - 0.5j * raw.real, dtype=dtype)
            base = jt.array(raw, dtype=dtype).start_grad()
            source_var = base if layout == "contiguous" else base[:, ::2]
            raw_source = raw if layout == "contiguous" else raw[:, ::2]
            expected_gradient = np.zeros_like(raw)
            if layout == "contiguous":
                expected_gradient[...] = 2 * raw
            else:
                expected_gradient[:, ::2] = 2 * raw[:, ::2]
            jt.sync([base, source_var], device_sync=True, weak_sync=False)
            for value in (base, source_var):
                if str(value.location()) != location:
                    raise AssertionError(
                        "Wrong physical source device before storage probe"
                    )
                if args.device == "cuda" and int(value.device_id) != 0:
                    raise AssertionError(
                        "Wrong source CUDA device before storage probe"
                    )

            if kind == "residency":
                before = {"source": storage(source_var), "base": storage(base)}
                used_before = (
                    int(jt.core.device_memory_used(0))
                    if args.device == "cuda"
                    else None
                )
                host = source_var.numpy()
                # Capture the state immediately, before another device op
                # could silently migrate a host-resident source back to CUDA.
                after = {"source": storage(source_var), "base": storage(base)}
                used_after = (
                    int(jt.core.device_memory_used(0))
                    if args.device == "cuda"
                    else None
                )
                product = (
                    source_var * source_var.conj()
                    if dtype.startswith("complex")
                    else source_var * source_var
                )
                loss = (
                    product.real.sum() if dtype.startswith("complex") else product.sum()
                )
                gradient = jt.grad(loss, base)
                grad_np = arrays(gradient)[0]
                after_consumer = {"source": storage(source_var), "base": storage(base)}
                data = {
                    "layout_requested": layout,
                    "host_value": compare(host, raw_source),
                    "before_numpy": before,
                    "immediately_after_numpy": after,
                    "after_device_consumer": after_consumer,
                    "same_residency_passed": all(
                        after[name]["location"] == before[name]["location"]
                        for name in before
                    ),
                    "same_storage_passed": all(
                        after[name]["address"] == before[name]["address"]
                        for name in before
                    ),
                    "device_memory_used_before": used_before,
                    "device_memory_used_after": used_after,
                    "gradient": compare(grad_np, expected_gradient),
                }
            else:
                cloned = source_var.clone()
                jt.sync([cloned], device_sync=True, weak_sync=False)
                if str(cloned.location()) != location:
                    raise AssertionError("clone did not retain the real source device")
                before = {
                    "source": storage(source_var),
                    "base": storage(base),
                    "clone": storage(cloned),
                }
                product = (
                    cloned * cloned.conj()
                    if dtype.startswith("complex")
                    else cloned * cloned
                )
                loss = (
                    product.real.sum() if dtype.startswith("complex") else product.sum()
                )
                gradient = jt.grad(loss, base)
                cloned_np, gradient_np = arrays(cloned, gradient)

                # Mutation is after the AD observation. Write real storage,
                # not assign/update (which could rebind only a holder and let
                # an aliasing clone look independent).
                replacement_raw = np.full(
                    raw_source.shape,
                    7 + 0.5j if dtype.startswith("complex") else 7,
                    dtype=dtype,
                )
                replacement = jt.array(replacement_raw, dtype=dtype).stop_grad()
                replacement.sync(device_sync=True, weak_sync=False)
                with jt.no_grad():
                    cloned._copy_into(replacement)
                source_after, base_after, clone_after = arrays(source_var, base, cloned)
                data = {
                    "layout_requested": layout,
                    "before_mutation": before,
                    "independent_storage_passed": before["clone"]["address"]
                    != before["source"]["address"]
                    and before["clone"]["address"] != before["base"]["address"],
                    "clone_value": compare(cloned_np, raw_source),
                    "gradient": compare(gradient_np, expected_gradient),
                    "source_after_clone_storage_write": compare(
                        source_after, raw_source
                    ),
                    "base_after_clone_storage_write": compare(base_after, raw),
                    "clone_after_storage_write": compare(clone_after, replacement_raw),
                }
        else:
            raise ValueError("Unknown case: " + args.child)
    return {
        "case": args.child,
        "status": "completed",
        "metadata": metadata,
        "data": data,
        "warnings": [str(item.message) for item in caught],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--core-root", help="Assert imports resolve inside this checkout"
    )
    parser.add_argument(
        "--group",
        action="append",
        choices=(
            "function",
            "function_saved",
            "zero",
            "sgd",
            "capture",
            "transpose",
            "pow",
            "residency",
            "clone",
        ),
    )
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--child", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.child:
        try:
            row = _child(args)
        except Exception as error:
            row = {
                "case": args.child,
                "status": "exception",
                "exception_type": type(error).__name__,
                "exception_message": str(error),
                "traceback": traceback.format_exc(),
            }
        print(
            PREFIX + json.dumps(_jsonable(row), ensure_ascii=False, sort_keys=True),
            flush=True,
        )
        return 0
    selected = [
        case
        for case in CASES
        if (not args.case or case in args.case)
        and (not args.group or case.split(":", 1)[0] in args.group)
    ]
    if not selected:
        parser.error("--case and --group select no cases")
    if args.list:
        print(json.dumps(selected, indent=2))
        return 0
    results = []
    for case in selected:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--device",
            args.device,
            "--child",
            case,
        ]
        if args.core_root:
            command += ["--core-root", args.core_root]
        started = time.monotonic()
        child = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = child.communicate(timeout=args.timeout)
            status = "exited"
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            stdout, stderr = child.communicate()
            status = "timeout"
        payloads = [
            line[len(PREFIX) :]
            for line in stdout.splitlines()
            if line.startswith(PREFIX)
        ]
        result = {
            "case": case,
            "device": args.device,
            "process_status": status,
            "returncode": child.returncode,
            "seconds": time.monotonic() - started,
            "completion_marker": len(payloads) == 1,
            "result": json.loads(payloads[0]) if len(payloads) == 1 else None,
            "stdout": stdout,
            "stderr": stderr,
        }
        results.append(result)
        print(
            json.dumps(_jsonable(result), ensure_ascii=False, sort_keys=True),
            flush=True,
        )
    incomplete = [
        row["case"]
        for row in results
        if row["returncode"] != 0 or not row["completion_marker"]
    ]
    print(
        json.dumps(
            {
                "audit_completed": True,
                "all_contracts_passed": None,
                "note": "Completion means every subprocess was accounted for, not that numerical contracts passed.",
                "device": args.device,
                "case_count": len(results),
                "incomplete_or_crashed_cases": incomplete,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 2 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
