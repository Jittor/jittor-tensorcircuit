"""Native GPU-0 interop probes; run in a fresh, preconfigured Jittor process.

No Torch or TensorCircuit imports. --output is mandatory; --case can narrow a
process to one case. Each case records its expected contract and any exception.
"""

import argparse
import ctypes
import gc
import json
from pathlib import Path
import sys
import time


def _gpu(value):
    value.sync(device_sync=True, weak_sync=False)
    actual = {"location": str(value.location()), "device_id": int(value.device_id)}
    assert actual == {"location": "device", "device_id": 0}, actual
    return actual


def _host(value):
    _gpu(value)
    return np.asarray(value.numpy()).copy()


def _exception(error):
    return {"type": type(error).__name__, "message": str(error)}


def _encoded(value):
    array = np.asarray(value)
    if np.iscomplexobj(array):
        return {"real": array.real.tolist(), "imag": array.imag.tolist()}
    return array.tolist()


def _equal(actual, expected):
    return bool(np.allclose(actual, expected, rtol=1e-6, atol=1e-7))


class _Capsule:
    def __init__(self, capsule, device=(2, 0)):
        self.capsule = capsule
        self.device = device

    def __dlpack_device__(self):
        return self.device

    def __dlpack__(self, *args, **kwargs):
        capsule, self.capsule = self.capsule, None
        return capsule


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


def _negative_capsule(view):
    """Use valid signed metadata, explicitly reporting CuPy's old producer bug.

    CuPy 13.6 can divide negative byte strides as unsigned integers. Only that
    exact known encoding is repaired on this probe-owned legacy capsule. Never
    hand malformed huge strides to the consumer or change data/deleter fields.
    """
    capsule = view.__dlpack__()
    shape, strides, aliasable = jt.core.dlpack_peek(capsule)
    expected = tuple(stride // view.itemsize for stride in view.strides)
    metadata = {
        "original_strides": list(strides),
        "expected_strides": list(expected),
        "producer_metadata_repaired": False,
    }
    assert tuple(shape) == tuple(view.shape)
    if tuple(strides) != expected:
        unsigned = tuple(
            (stride % (1 << 64)) // view.itemsize for stride in view.strides
        )
        assert tuple(strides) == unsigned, metadata
        get_pointer = ctypes.PYFUNCTYPE(
            ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p
        )(("PyCapsule_GetPointer", ctypes.pythonapi))
        pointer = get_pointer(capsule, b"dltensor")
        tensor = ctypes.cast(pointer, ctypes.POINTER(_DLTensor)).contents
        assert tensor.ndim == view.ndim
        for axis, stride in enumerate(expected):
            tensor.strides[axis] = stride
        metadata["producer_metadata_repaired"] = True
    assert tuple(jt.core.dlpack_peek(capsule)[1]) == expected
    return capsule, metadata


def _view(value, layout):
    if layout == "positive":
        return value[:, ::2]
    if layout == "zero":
        return cp.broadcast_to(value[:, :1], (3, 4))
    if layout == "offset":
        return value[1:, 1:]
    if layout == "negative":
        return value[::-1, ::-1]
    raise ValueError(layout)


def probe_import(layout, copy):
    source = cp.arange(12, dtype=cp.float64).reshape(3, 4)
    view = _view(source, layout)
    expected = cp.asnumpy(view).copy()
    pointer = int(view.data.ptr)
    metadata = {"producer_metadata_repaired": False}
    producer = view
    if layout == "negative":
        producer, metadata = _negative_capsule(view)
    if layout == "negative" and copy is False:
        try:
            jt.from_dlpack(producer, copy=False)
        except Exception as error:
            live = jt.core.dlpack_peek(producer)
            return {
                "ok": isinstance(error, BufferError),
                "error": _exception(error),
                "capsule_still_live": True,
                "aliasable": bool(live[2]),
                **metadata,
            }
        return {"ok": False, "error": None, **metadata}

    result = jt.from_dlpack(producer, copy=copy)
    device = _gpu(result)
    alias = int(result._storage_address) == pointer
    strides = list(result._storage_strides())
    source[...] += 100
    cp.cuda.get_current_stream().synchronize()
    if not copy:
        expected += 100
    del source, view, producer
    gc.collect()
    actual = _host(result)
    return {
        "ok": alias == (not copy) and _equal(actual, expected),
        "alias": alias,
        "device": device,
        "dtype": str(result.dtype),
        "shape": list(result.shape),
        "strides": strides,
        "actual": _encoded(actual),
        "expected_values": _encoded(expected),
        **metadata,
    }


def probe_export(layout, copy):
    dtype = "complex128" if layout == "zero" else "float64"
    data = np.arange(12).reshape(3, 4).astype(dtype)
    if layout == "zero":
        data += 0.25j
    base = jt.array(data, dtype=dtype).to_device(0)
    if layout == "positive":
        view, expected = base[:, ::2], data[:, ::2].copy()
    elif layout == "offset":
        view, expected = base[1:, 1:], data[1:, 1:].copy()
    else:
        view = base[:, :1].broadcast((3, 4))
        expected = np.broadcast_to(data[:, :1], (3, 4)).copy()
    device = _gpu(view)
    pointer = int(view._storage_address)
    capsule = view.__dlpack__(copy=copy)
    shape, strides, aliasable = jt.core.dlpack_peek(capsule)
    result = cp.from_dlpack(_Capsule(capsule))
    assert result.device.id == 0
    alias = int(result.data.ptr) == pointer
    base._write_inplace(data + 3)
    _gpu(base)
    if not copy:
        expected += 3
    del base, view, capsule
    gc.collect()
    assert result.device.id == 0
    actual = cp.asnumpy(result)
    return {
        "ok": alias == (not copy) and _equal(actual, expected),
        "alias": alias,
        "device": device,
        "shape": list(shape),
        "dtype": str(result.dtype),
        "capsule_strides": None if strides is None else list(strides),
        "aliasable": bool(aliasable),
        "actual": _encoded(actual),
        "expected_values": _encoded(expected),
    }


def probe_capture(mixed):
    step = jt.capture_step(lambda x: (x * x).sum(), record=False)
    rows = []
    for index, value in enumerate((2.0, 3.0, 4.0)):
        x = jt.array([value], dtype="float32").to_device(0)
        _gpu(x)
        y = step(x)
        loss = y + x.sum() if mixed else y
        expected_gradient = 2 * value + int(mixed)
        row = {"input": value, "expected_gradient": expected_gradient}
        try:
            derivative = jt.grad(loss, x)
            actual = _host(derivative)
            row.update(gradient=actual.tolist(), ok=_equal(actual, [expected_gradient]))
        except Exception as error:
            row.update(error=_exception(error))
            # A captured/replayed AD boundary may either differentiate
            # correctly or reject explicitly, never answer a partial zero.
            row["ok"] = (
                index > 0 and "capture_step" in str(error) and "autograd" in str(error)
            )
        row["value"] = _host(loss).tolist()
        row["expected_value"] = value * value + (value if mixed else 0)
        row["ok"] = row["ok"] and _equal(row["value"], row["expected_value"])
        row["stats"] = dict(step.stats)
        row["refused"] = step.refused
        rows.append(row)
    return {"ok": all(row["ok"] for row in rows), "steps": rows}


def probe_export_stream():
    data = np.arange(1 << 18, dtype=np.float32)
    pending = jt.array(data, dtype="float32").to_device(0) * 2 + 1
    stream = cp.cuda.Stream(non_blocking=True)
    # Do not synchronize Jittor before handing its pending value to the
    # consumer; that would conceal a missing producer-to-consumer dependency.
    with stream:
        consumed = cp.from_dlpack(pending)
        result = consumed + 3
    stream.synchronize()
    assert result.device.id == 0
    device = _gpu(pending)
    actual = cp.asnumpy(result)
    return {
        "ok": _equal(actual, data * 2 + 4),
        "device": device,
        "stream": int(stream.ptr),
    }


def probe_import_stream():
    data = np.arange(1 << 18, dtype=np.float32)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        source = cp.asarray(data)
        for _ in range(8):
            source = source + 1
        # Keep the producer's stream current for its __dlpack__ handshake.
        imported = jt.from_dlpack(source, copy=False)
    result = imported * 2 + 1
    device = _gpu(result)
    actual = _host(result)
    return {
        "ok": _equal(actual, (data + 8) * 2 + 1),
        "device": device,
        "stream": int(stream.ptr),
    }


def probe_capsule_once():
    source = jt.array([1.0, 2.0], dtype="float32").to_device(0)
    _gpu(source)
    capsule = source.__dlpack__(max_version=(1, 0), copy=False)
    imported = jt.from_dlpack(capsule)
    error_result = None
    try:
        jt.from_dlpack(capsule)
    except Exception as error:
        error_result = _exception(error)
    del capsule, source
    gc.collect()
    actual = _host(imported)
    return {
        "ok": error_result is not None
        and "consum" in error_result["message"]
        and _equal(actual, [1, 2]),
        "second_import_error": error_result,
        "actual": actual.tolist(),
    }


def probe_callback_retry():
    class Reject(jt.Function):
        def execute(self, x):
            return x * x

        def grad(self, gradient):
            raise RuntimeError("deliberately rejected derivative")

    x = jt.array([2.0], dtype="float32").to_device(0)
    _gpu(x)
    loss = Reject.apply(x).sum()
    attempts = []
    for _ in range(3):
        try:
            jt.grad(loss, x)
        except Exception as error:
            attempts.append(_exception(error))
        else:
            attempts.append(None)
    value = _host(loss)
    normal = _host(jt.grad((x * x).sum(), x))
    return {
        "ok": all(
            error and "deliberately rejected derivative" in error["message"]
            for error in attempts
        )
        and _equal(value, 4)
        and _equal(normal, [4]),
        "attempts": attempts,
        "loss": value.tolist(),
        "normal_gradient": normal.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--case", action="append", help="Run only this case (repeatable)"
    )
    args = parser.parse_args()
    global jt, np, cp
    import jittor as jt
    import numpy as np
    import cupy as cp

    assert "torch" not in sys.modules and "jittor_tensorcircuit" not in sys.modules
    jt.flags.use_cuda = 1
    jt.flags.device_id = 0
    jt.flags.backend_fallback = "error"
    cp.cuda.Device(0).use()
    cases = {
        "capture-direct": (
            lambda: probe_capture(False),
            "first eager grad is correct; captured/replay grad is correct or explicitly rejected",
        ),
        "capture-mixed": (
            lambda: probe_capture(True),
            "grad(step(x)+sum(x),x) equals 2*x+1 or explicitly rejects captured AD",
        ),
        "export-stream": (
            probe_export_stream,
            "nondefault CuPy consumer stream observes pending Jittor values",
        ),
        "import-stream": (
            probe_import_stream,
            "Jittor observes pending CuPy nondefault producer-stream values",
        ),
        "capsule-once": (
            probe_capsule_once,
            "second consumption rejects; first consumer survives producer release",
        ),
        "callback-retry": (
            probe_callback_retry,
            "three retries preserve the user's error; ordinary backward still works",
        ),
    }
    for layout in ("positive", "negative", "zero", "offset"):
        for copy in (False, True):
            expected = (
                "negative stride copy=False rejects before consumption"
                if layout == "negative" and not copy
                else (
                    "independent device copy survives source mutation/release"
                    if copy
                    else "zero-copy alias observes source mutation and survives source release"
                )
            )
            cases[f"import-{layout}-copy-{str(copy).lower()}"] = (
                lambda layout=layout, copy=copy: probe_import(layout, copy),
                expected,
            )
    for layout in ("positive", "zero", "offset"):
        for copy in (False, True):
            cases[f"export-{layout}-copy-{str(copy).lower()}"] = (
                lambda layout=layout, copy=copy: probe_export(layout, copy),
                "independent copy" if copy else "stride-preserving alias",
            )
    selected = args.case or list(cases)
    unknown = sorted(set(selected) - set(cases))
    if unknown:
        parser.error("unknown cases: " + ", ".join(unknown))
    report = {
        "source": str(Path(jt.__file__).resolve()),
        "python": sys.executable,
        "numpy_version": np.__version__,
        "cupy_version": cp.__version__,
        "device": "cuda:0",
        "scope": "native Jittor; TensorCircuit's conservative export guard is not exercised",
        "cases": {},
    }
    for name in selected:
        function, expected = cases[name]
        started = time.monotonic()
        try:
            row = function()
        except Exception as error:
            row = {"ok": False, "error": _exception(error)}
        row.update(expected=expected, seconds=time.monotonic() - started)
        report["cases"][name] = row
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps({"case": name, **row}, ensure_ascii=False), flush=True)
    failures = [name for name, row in report["cases"].items() if not row["ok"]]
    report["failed_cases"] = failures
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
