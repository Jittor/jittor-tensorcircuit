"""Run one native placement control per fresh process; output is observation only.

Use separate genuine Jittor and Torch interpreters. No framework is imported
until main runs; the shared probe helper imports only the standard library.
"""

import argparse
import json
from pathlib import Path
import sys
import traceback

from pow_device_probe import Driver, encode_array

CASES = ("scalar-loss", "float-sum", "complex-real-sum", "clone-real-sum", "ones-like")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jittor", "torch"), required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--source", type=int, choices=(0, 1), default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "backend": args.backend,
        "case": args.case,
        "source_device": args.source,
        "ambient_device": 1 - args.source,
        "status": "started",
        "observations": {},
        "verdict": "completed does not mean placement passed",
    }
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream)
    try:
        import numpy as np

        if args.backend == "torch":
            import torch as framework

            assert "jittor" not in sys.modules and hasattr(framework, "_C")
            framework.set_num_threads(1)
            set_device = framework.cuda.set_device
            current_device = framework.cuda.current_device
        else:
            import jittor as framework

            assert (
                "torch" not in sys.modules and "jittor_tensorcircuit" not in sys.modules
            )
            framework.flags.use_cuda = 1
            set_device = framework.set_device
            current_device = framework.current_device
        result["framework"] = {
            "file": str(framework.__file__),
            "version": str(framework.__version__),
        }
        driver = Driver()
        assert driver.count() >= 2

        def current():
            return {"framework": int(current_device()), "driver": driver.current()}

        def metadata(value):
            if args.backend == "torch":
                framework.cuda.synchronize(value.device)
                index, location, pointer = (
                    value.device.index,
                    value.device.type,
                    value.data_ptr(),
                )
            else:
                framework.sync([value], device_sync=True, weak_sync=False)
                index, location, pointer = (
                    int(value.device_id),
                    str(value.location()),
                    value.device_raw_ptr,
                )
            return {
                "device_id": index,
                "location": location,
                "driver_allocation_device": driver.allocation(pointer),
            }

        def record(name, value, expected):
            device = metadata(value)
            ambient_after_sync = current()
            raw = (
                value.detach().cpu().numpy()
                if args.backend == "torch"
                else value.numpy()
            )
            result["observations"][name] = {
                "actual": encode_array(raw, np),
                "expected": encode_array(expected, np),
                "shape_equal": raw.shape == expected.shape,
                "dtype_equal": raw.dtype == expected.dtype,
                "numeric_equal": raw.shape == expected.shape
                and raw.dtype == expected.dtype
                and bool(np.array_equal(raw, expected)),
                "device": device,
                "device_correct": device["location"] in ("cuda", "device")
                and device["device_id"] == args.source
                and device["driver_allocation_device"] == args.source,
                "ambient_after_sync": ambient_after_sync,
                "ambient_after_fetch": current(),
            }

        dtype = "float64" if args.case in ("scalar-loss", "float-sum") else "complex128"
        raw = np.asarray(
            (
                2.0
                if args.case == "scalar-loss"
                else (
                    [0.0, 1.0, -0.75]
                    if dtype == "float64"
                    else [0j, 1 + 1j, -0.75 + 0.25j]
                )
            ),
            dtype=dtype,
        )
        set_device(args.source)
        source = (
            framework.tensor(
                raw, dtype=getattr(framework, dtype), device=f"cuda:{args.source}"
            )
            if args.backend == "torch"
            else framework.array(raw, dtype=dtype)
        )
        result["source_before_import"] = metadata(source)
        x = (
            framework.utils.dlpack.from_dlpack(source)
            if args.backend == "torch"
            else framework.from_dlpack(source)
        )
        if args.backend == "torch":
            x.requires_grad_(True)
        else:
            x.start_grad()
        result["import_before_switch"] = metadata(x)
        set_device(1 - args.source)
        result["ambient_before"] = current()
        if args.case == "ones-like":
            value = framework.ones_like(x)
            record("ones_like", value, np.ones_like(raw))
        else:
            value = x.clone() if args.case == "clone-real-sum" else x
            loss = (
                value
                if args.case == "scalar-loss"
                else (value.real.sum() if "complex" in dtype else value.sum())
            )
            gradient = (
                framework.autograd.grad(loss, x)[0]
                if args.backend == "torch"
                else framework.grad(loss, x)
            )
            record("value", value, raw)
            # Build AD before reading the loss: this observes its actual
            # placement without altering the original lazy differentiation.
            record("loss", loss, np.asarray(raw.real.sum(), dtype="float64"))
            record("gradient", gradient, np.ones_like(raw))
        record("source", source, raw)
        record("import", x, raw)
        result["ambient_after"] = current()
        result["all_numeric_equal"] = all(
            v["numeric_equal"] for v in result["observations"].values()
        )
        result["all_devices_correct"] = all(
            v["device_correct"] for v in result["observations"].values()
        )
        result["status"] = "completed"
    except Exception as error:
        result.update(
            status="exception",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
