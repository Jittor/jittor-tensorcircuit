"""Isolated DLPack probes for refactor-2.0; run one case per process.

Activate the desired CPU/CUDA profile before invoking this script. The final
stdout line is JSON, and a failed contract returns exit status 1. ``--help``
does not import Jittor. No PyTorch is imported, and device assertions precede
all host reads.

Only small, valid buffers are consumed. Deliberately oversized spans are NOT
sent to the current core: its unchecked PyLong_AsLongLong conversion can
consume the capsule before rejecting it. Such a case is unsafe until the core
has a proven pre-consumption validation boundary.
"""

import argparse
import json

import numpy as np


class _CapsuleProvider:
    """Let NumPy/CuPy consume an already exported legacy capsule once."""

    def __init__(self, capsule, device):
        self.capsule = capsule
        self.device = device

    def __dlpack__(self, stream=None, **kwargs):
        capsule, self.capsule = self.capsule, None
        if capsule is None:
            raise RuntimeError("probe capsule has already been requested")
        return capsule

    def __dlpack_device__(self):
        return self.device


def _capture(report, name, function):
    try:
        value = function()
        report[name] = value
        return value
    except Exception as error:
        report[name] = {"error_type": type(error).__name__, "error": str(error)}
        report["pass"] = False
        return None


def _source_device(jt, value, device, report):
    value.sync()
    report["location"] = value.location()
    report["device_id"] = value.device_id
    expected_location = "device" if device == "cuda" else "cpu"
    report["location_matches"] = report["location"] == expected_location
    actual = _capture(report, "dlpack_device", lambda: list(value.__dlpack_device__()))
    report["device_matches"] = actual == ([2, 0] if device == "cuda" else [1, 0])
    report["pass"] &= report["location_matches"] and report["device_matches"]
    return actual


def _export(jt, xp, value, expected, args, report):
    device = _source_device(jt, value, args.device, report)
    report["shape"] = list(value.shape)
    report["dtype"] = str(value.dtype)
    report["storage_strides"] = list(value._storage_strides())
    report["storage_contiguous"] = bool(value._storage_is_contiguous())
    copy = {"none": None, "false": False, "true": True}[args.copy]
    capsule = value.__dlpack__(copy=copy)
    shape, strides = jt.core.dlpack_peek(capsule)
    report["capsule_shape"] = list(shape)
    report["capsule_strides"] = None if strides is None else list(strides)
    # This provider does not pretend to produce a versioned capsule: consumers
    # are allowed to receive a legacy capsule even after advertising a version.
    foreign = xp.from_dlpack(_CapsuleProvider(capsule, tuple(device)))
    report["consumer_strides_elements"] = [
        int(stride // foreign.itemsize) for stride in foreign.strides
    ]
    report["consumer_device"] = list(foreign.__dlpack_device__())
    report["consumer_device_matches"] = report["consumer_device"] == device
    actual = xp.asnumpy(foreign) if args.device == "cuda" else np.asarray(foreign)
    report["actual"] = actual.tolist()
    report["expected"] = expected.tolist()
    report["values_match"] = bool(np.array_equal(actual, expected))
    report["pass"] &= report["consumer_device_matches"] and report["values_match"]
    return True


def probe(jt, xp, args):
    report = {"pass": True}
    if args.case == "empty":
        expected = np.empty((0, 3), dtype=np.float64)
        producer = xp.asarray(expected)
        report["producer_device"] = list(producer.__dlpack_device__())
        report["producer_pointer"] = (
            int(producer.data.ptr)
            if args.device == "cuda"
            else int(producer.__array_interface__["data"][0])
        )
        value = jt.from_dlpack(producer)
        report["imported_shape"] = list(value.shape)
        report["imported_dtype"] = str(value.dtype)
        report["pass"] &= tuple(value.shape) == (0, 3)
        _capture(
            report,
            "export_completed",
            lambda: _export(jt, xp, value, expected, args, report),
        )
    else:
        base = np.arange(12, dtype=np.float64).reshape(3, 4)
        source = jt.array(base, dtype="float64")
        if args.device == "cuda":
            source = source.to_device(0)
        if args.case == "export-slice":
            value, expected = source[:, ::2], base[:, ::2]
        else:
            value, expected = source.transpose(1, 0), base.T
        _capture(
            report,
            "export_completed",
            lambda: _export(jt, xp, value, expected, args, report),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=("export-slice", "export-transpose", "empty"), required=True
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--copy", choices=("none", "false", "true"), default="none")
    args = parser.parse_args()
    report = {"case": args.case, "device": args.device, "copy": args.copy, "pass": True}
    try:
        import jittor as jt

        report["jittor_version"] = jt.__version__
        report["jittor_path"] = jt.__file__
        if args.device == "cuda":
            if not jt.compiler.has_cuda:
                raise RuntimeError("CUDA requires an enabled CUDA build profile")
            import cupy as xp
        else:
            xp = np
        jt.flags.use_cuda = int(args.device == "cuda")
        report.update(probe(jt, xp, args))
    except Exception as error:
        report.update(
            {"pass": False, "error_type": type(error).__name__, "error": str(error)}
        )
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
