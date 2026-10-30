"""Native complex-pow edge observations; one framework per process.

Run NumPy for forward observations only, then independent Torch and Jittor
processes for forward/AD.  This script records evidence, not parity verdicts.
Activate the intended Jittor profile before starting this interpreter.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import warnings


def cases():
    result = []

    def add(name, dtype, x, exponent, kind="scalar", second=False, grad=True):
        result.append(dict(name=name, dtype=dtype, x=x, exponent=exponent,
                           exponent_kind=kind, second=second, grad=grad))

    for dtype in ("complex64", "complex128"):
        for exponent in (0.0, 1.0, 2.0, 0.5, -1.0):
            for kind in ("scalar", "real_tensor", "complex_tensor"):
                add("zero/%s/%s/%s" % (dtype, exponent, kind), dtype,
                    [0j, 1 + 1j], exponent, kind)
        for exponent in (1 + 0.25j, 0.5j):
            for kind in ("scalar", "complex_tensor"):
                add("zero_complex/%s/%s/%s" % (dtype, exponent, kind), dtype,
                    [0j, 1 + 1j], exponent, kind)
        branch = [complex(-1, 0.0), complex(-1, -0.0),
                  complex(-1, 1e-4), complex(-1, -1e-4)]
        for exponent in (0.5, 1 + 0.25j):
            add("branch/%s/%s" % (dtype, exponent), dtype, branch,
                exponent, "complex_tensor")
        for kind in ("real_tensor", "complex_tensor"):
            exponents = [[0.5], [2.25]] if kind == "real_tensor" else [
                [0.5 + 0.25j], [2.25 - 0.125j]]
            add("broadcast/%s/%s" % (dtype, kind), dtype,
                [[1 + 0.5j, 0.4 - 0.8j, -0.7 + 0.2j]], exponents, kind)
        for exponent in (3.0, 2.25 + 0.125j):
            add("second/%s/%s" % (dtype, exponent), dtype,
                [1 + 0.5j, 0.4 - 0.8j], exponent, "complex_tensor", second=True)
        huge, tiny = ((1e20, 1e-30) if dtype == "complex64" else (1e200, 1e-200))
        for exponent in (0.5, -1.0):
            # Separate magnitude cases from singular-gradient contracts.
            add("magnitude/%s/%s" % (dtype, exponent), dtype,
                [complex(huge, huge), complex(tiny, tiny)], exponent,
                "complex_tensor", grad=False)
    for exponent in (1.2345678901234567,
                     1.2345678901234567 + 0.345678901234567j):
        for kind in ("scalar", "complex_tensor"):
            add("precision/complex128/%s/%s" % (exponent, kind), "complex128",
                [1 + 1j, -0.7 + 0.2j], exponent, kind)
    return result


def jsonable(value):
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def encode_array(value, np):
    arr = np.asarray(value)

    def component(part):
        part = np.asarray(part)
        finite = np.isfinite(part)
        values = [float(v) if ok else None for v, ok in
                  zip(part.reshape(-1), finite.reshape(-1))]
        return {
            "values": values,
            "nan": np.isnan(part).reshape(-1).tolist(),
            "positive_inf": np.isposinf(part).reshape(-1).tolist(),
            "negative_inf": np.isneginf(part).reshape(-1).tolist(),
            "signbit": np.signbit(part).reshape(-1).tolist(),
        }

    return {"shape": list(arr.shape), "dtype": str(arr.dtype),
            "real": component(arr.real), "imag": component(arr.imag)}


def initialise(args):
    import numpy as np

    backend = None
    if args.backend == "torch":
        import torch as backend

        backend.set_num_threads(1)
        if args.device == "cuda" and not backend.cuda.is_available():
            raise RuntimeError("Requested real CUDA but Torch CUDA is unavailable")
        if "jittor" in sys.modules or "jittor.compat.torch" in sys.modules:
            raise RuntimeError("Torch oracle is not an isolated genuine Torch process")
    elif args.backend == "jittor":
        import jittor as backend

        backend.flags.use_cuda = int(args.device == "cuda")
        if args.device == "cuda":
            backend.flags.device_id = 0
        if "torch" in sys.modules or "jittor_tensorcircuit" in sys.modules:
            raise RuntimeError("Native Jittor probe imported an oracle or adapter")
    elif args.device != "cpu":
        raise ValueError("NumPy is a CPU forward reference, not a CUDA backend")
    return np, backend


def run_case(case, args, np, backend):
    dtype = case["dtype"]
    real_dtype = "float32" if dtype == "complex64" else "float64"
    x_np = np.asarray(case["x"], dtype=dtype)
    kind = case["exponent_kind"]
    y = case["exponent"]
    y_np = None if kind == "scalar" else np.asarray(
        y, dtype=real_dtype if kind == "real_tensor" else dtype)
    shape = np.broadcast_shapes(x_np.shape, () if y_np is None else y_np.shape)
    indices = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    weights_np = (0.7 + indices * 0.13 + 1j * (-0.2 + indices * 0.07)).astype(dtype)
    observations = {}

    def record(label, value):
        if value is None:
            observations[label] = {"absent_gradient": True}
            return
        if args.backend == "jittor":
            backend.sync([value], device_sync=True, weak_sync=False)
            device = {"location": str(value.location()),
                      "device_id": int(value.device_id), "dtype": str(value.dtype)}
            expected = "device" if args.device == "cuda" else "cpu"
            if device["location"] != expected:
                raise AssertionError("Wrong physical device before host fetch: %s" % device)
            if args.device == "cuda" and device["device_id"] != 0:
                raise AssertionError("Wrong CUDA device before host fetch: %s" % device)
            value_np = value.numpy()
        elif args.backend == "torch":
            if args.device == "cuda":
                backend.cuda.synchronize()
            device = {"location": value.device.type, "device_id": value.device.index,
                      "dtype": str(value.dtype)}
            if value.device.type != args.device:
                raise AssertionError("Wrong physical Torch device: %s" % device)
            value_np = value.detach().cpu().numpy()
        else:
            device = {"location": "cpu", "device_id": None, "dtype": str(value.dtype)}
            value_np = value
        observations[label] = dict(encode_array(value_np, np), device=device)

    if args.backend == "numpy":
        z = x_np ** (y if y_np is None else y_np)
        record("value", z)
        record("loss", np.asarray((weights_np * z).real.sum()))
        return {"status": "completed", "observations": observations,
                "gradient_reference": "not_provided_numpy_is_forward_only"}

    if args.backend == "torch":
        x = backend.tensor(x_np, dtype=getattr(backend, dtype), device=args.device,
                           requires_grad=case["grad"])
        if y_np is not None:
            y = backend.tensor(y_np, dtype=getattr(backend, str(y_np.dtype)),
                               device=args.device, requires_grad=case["grad"])
        weights = backend.tensor(weights_np, dtype=getattr(backend, dtype), device=args.device)

        def grad(loss, inputs, create_graph=False):
            return backend.autograd.grad(loss, inputs, create_graph=create_graph,
                                         retain_graph=True, allow_unused=True)
    else:
        x = backend.array(x_np, dtype=dtype).start_grad()
        if y_np is not None:
            y = backend.array(y_np, dtype=str(y_np.dtype)).start_grad()
        weights = backend.array(weights_np, dtype=dtype)

        def grad(loss, inputs, create_graph=False):
            return backend.grad(loss, inputs)

    z = x ** y
    loss = (weights * z).real.sum()
    inputs = [x] if y_np is None else [x, y]
    # Build derivatives before any host fetch; reads must not hide lazy AD issues.
    first = grad(loss, inputs, create_graph=case["second"]) if case["grad"] else []
    second = grad(first[0].real.sum(), inputs) if case["second"] else []
    exponent_second = (grad(first[1].real.sum(), [y])[0]
                       if case["second"] and y_np is not None else None)
    record("value", z)
    record("loss", loss)
    if first:
        record("grad_base", first[0])
        if y_np is not None:
            record("grad_exponent", first[1])
    if second:
        record("second_base", second[0])
        if y_np is not None:
            record("mixed_base_exponent", second[1])
            record("second_exponent", exponent_second)
    return {"status": "completed", "observations": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "torch", "jittor"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--filter", default="", help="Optional substring of case name")
    parser.add_argument("--list", action="store_true", help="List cases without framework imports")
    args = parser.parse_args()
    selected = [case for case in cases() if args.filter in case["name"]]
    if args.list:
        print(json.dumps(jsonable(selected), indent=2, allow_nan=False))
        return 0
    if not selected:
        parser.error("No cases match --filter")
    np, backend = initialise(args)
    result = {"schema": 1, "backend": args.backend, "requested_device": args.device,
              "python": sys.version, "numpy_version": np.__version__,
              "framework_file": None if backend is None else str(Path(backend.__file__).resolve()),
              "framework_version": None if backend is None else str(backend.__version__),
              "environment": {key: os.environ.get(key) for key in (
                  "JITTOR_HOME", "cache_name", "JT_BACKEND", "CUDA_VISIBLE_DEVICES",
                  "JITTOR_TORCH_SHIM", "OMP_NUM_THREADS")},
              "complete": False, "cases": []}

    def persist():
        args.output.write_text(json.dumps(jsonable(result), indent=2, sort_keys=True,
                                          allow_nan=False) + "\n", encoding="utf-8")

    persist()
    for case in selected:
        row = {"case": jsonable(case)}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                row.update(run_case(case, args, np, backend))
            except Exception as exc:
                # Preserve failures as failures. No fallback, repair, or retry.
                row.update(status="error", error_type=type(exc).__name__,
                           error=str(exc), traceback=traceback.format_exc())
            row["warnings"] = [str(item.message) for item in caught]
        result["cases"].append(row)
        persist()
        print("POW_EDGE %s %s" % (case["name"], row["status"]), flush=True)
    result["complete"] = True
    result["case_count"] = len(selected)
    result["error_count"] = sum(row["status"] == "error" for row in result["cases"])
    result["imports"] = {name: name in sys.modules for name in (
        "torch", "jittor", "jittor_tensorcircuit", "jittor.compat.torch")}
    persist()
    print("POW_EDGE_DONE " + json.dumps({"case_count": len(selected),
          "error_count": result["error_count"], "output": str(args.output)}), flush=True)
    return int(bool(result["error_count"]))


if __name__ == "__main__":
    raise SystemExit(main())
