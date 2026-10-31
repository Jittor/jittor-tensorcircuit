"""GPU-0 controls separating CuPy object export from raw-capsule copying.

Run only through the parent's serialized GPU launcher. The original interop
probe is unchanged. CuPy 13.6's direct copy=True refusal is an expected producer
control, not evidence that Jittor's raw-capsule clone failed.
"""

import argparse
import gc
import json
from pathlib import Path
import sys
import traceback

import cupy as cp
import jittor as jt
import numpy as np


def view_of(source, layout):
    if layout == "positive":
        return source[:, ::2]
    if layout == "zero":
        return cp.broadcast_to(source[:, :1], (3, 4))
    if layout == "offset":
        return source[1:, 1:]
    raise ValueError(layout)


def device_record(value):
    jt.sync([value], device_sync=True, weak_sync=False)
    result = {"location": str(value.location()), "device_id": int(value.device_id)}
    if result != {"location": "device", "device_id": 0}:
        raise AssertionError(result)
    return result


def producer_refusal(layout):
    source = cp.arange(12, dtype=cp.float64).reshape(3, 4)
    view = view_of(source, layout)
    try:
        capsule = view.__dlpack__(max_version=(1, 0), copy=True)
    except BufferError as error:
        return {
            "ok": "copy=True only supported for copy to CPU" in str(error),
            "exception_type": type(error).__name__,
            "exception": str(error),
            "expected": "CuPy 13.6 producer rejects same-device copy=True before a capsule exists",
        }
    del capsule
    return {
        "ok": False,
        "expected": "CuPy 13.6 producer refusal",
        "unexpected_success": True,
    }


def raw_capsule_copy(layout):
    source = cp.arange(12, dtype=cp.float64).reshape(3, 4)
    view = view_of(source, layout)
    expected = cp.asnumpy(view).copy()
    producer_pointer = int(view.data.ptr)
    # No copy request to CuPy: this capsule aliases the producer. The explicit
    # copy request below can only be fulfilled by the Jittor consumer.
    capsule = view.__dlpack__(max_version=(1, 0))
    metadata = jt.core.dlpack_peek(capsule)
    result = jt.from_dlpack(capsule, copy=True)
    before = device_record(result)
    pointer_before = int(result._storage_address)
    shape, dtype = list(result.shape), str(result.dtype)
    source[...] += 100
    cp.cuda.get_current_stream().synchronize()
    del source, view, capsule
    gc.collect()
    device_record(result)
    actual = np.array(result.numpy(), copy=True)
    after = device_record(result)
    pointer_after = int(result._storage_address)
    return {
        "ok": bool(
            pointer_before != producer_pointer
            and pointer_after == pointer_before
            and shape == list(expected.shape)
            and dtype == "float64"
            and np.array_equal(actual, expected)
        ),
        "expected": "Jittor creates an independent same-device copy; source mutation/release cannot change it",
        "capsule_shape": list(metadata[0]),
        "capsule_strides": None if metadata[1] is None else list(metadata[1]),
        "capsule_aliasable": bool(metadata[2]),
        "producer_pointer": producer_pointer,
        "result_pointer_before_fetch": pointer_before,
        "result_pointer_after_fetch": pointer_after,
        "device_before_fetch": before,
        "device_after_fetch": after,
        "dtype": dtype,
        "shape": shape,
        "actual": actual.tolist(),
        "expected_values": expected.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if "torch" in sys.modules:
        raise RuntimeError("Do not import genuine Torch in this process")
    jt.flags.use_cuda = 1
    jt.flags.auto_convert_64_to_32 = 0
    jt.set_device(0)
    cp.cuda.Device(0).use()
    result = {
        "source": jt.__file__,
        "cupy_version": cp.__version__,
        "numpy_version": np.__version__,
        "device": "cuda:0",
        "complete": False,
        "cases": [],
    }
    with args.output.open("x", encoding="utf8") as stream:

        def publish():
            stream.seek(0)
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.truncate()
            stream.flush()

        publish()
        for layout in ("positive", "zero", "offset"):
            for name, function in (
                ("producer-copy-true", producer_refusal),
                ("raw-capsule-copy-true", raw_capsule_copy),
            ):
                case_name = f"{layout}/{name}"
                try:
                    row = {"name": case_name, **function(layout)}
                except Exception as error:
                    row = {
                        "name": case_name,
                        "ok": False,
                        "exception_type": type(error).__name__,
                        "exception": str(error),
                        "traceback": traceback.format_exc(),
                    }
                result["cases"].append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
                publish()
        result["complete"] = True
        result["failed_cases"] = [
            row["name"] for row in result["cases"] if not row["ok"]
        ]
        publish()
    return int(bool(result["failed_cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
