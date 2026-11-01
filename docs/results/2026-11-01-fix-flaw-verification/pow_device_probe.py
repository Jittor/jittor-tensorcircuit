"""Isolated native CUDA placement/pow and integer-zero observations.

The coordinator imports neither framework and launches ONE case per child,
sequentially. A CUDA abort therefore cannot erase other cases. Run once with
--backend jittor and once with --backend torch using their separate interpreters.
CUDA integer-zero results are observations, NOT a CPU exception-parity verdict.
The truncation-related native interface tested here is fmod (truncated remainder),
not a truncated quotient: native Jittor div has no rounding_mode parameter.

Examples (activate the intended environment before each invocation):
  python pow_device_probe.py --backend jittor --suite pow --output jt-pow.json
  python pow_device_probe.py --backend torch --suite zero --output torch-zero.json
  python pow_device_probe.py --backend torch --case zero/cuda0/int64/fmod/tensor \
      --output torch-one.json

--list only lists cases, without importing NumPy or either framework.
Exit 0 means complete observations, including recorded native exceptions; it
does NOT mean numerical parity. Exit 2 indicates a crash/timeout/setup/probe error.
"""

import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback


def cases():
    result = []
    for source in (0, 1):
        for dtype in ("complex64", "complex128"):
            for exponent in ("int0", "complex0", "int1", "complex1"):
                result.append({
                    "name": "pow/cuda%d-to-current%d/%s/%s" %
                            (source, 1 - source, dtype, exponent),
                    "suite": "pow", "source_device": source,
                    "current_device": 1 - source, "dtype": dtype,
                    "exponent": exponent,
                })
    for device in (0, 1):
        for dtype in ("int32", "int64"):
            for operation in ("floor_divide", "mod", "fmod"):
                for divisor_kind in ("tensor", "python_zero"):
                    result.append({
                        "name": "zero/cuda%d/%s/%s/%s" %
                                (device, dtype, operation, divisor_kind),
                        "suite": "zero", "source_device": device,
                        "current_device": device, "dtype": dtype,
                        "operation": operation, "divisor_kind": divisor_kind,
                    })
    return result


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class Driver:
    """Ask the CUDA driver about the allocation, not only framework metadata."""

    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.lib.cuInit.argtypes = [ctypes.c_uint]
        self.lib.cuInit.restype = ctypes.c_int
        self.lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.lib.cuDeviceGetCount.restype = ctypes.c_int
        self.lib.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.lib.cuCtxGetDevice.restype = ctypes.c_int
        self.lib.cuPointerGetAttribute.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.lib.cuPointerGetAttribute.restype = ctypes.c_int
        self.check(self.lib.cuInit(0), "cuInit")

    @staticmethod
    def check(code, operation):
        if code:
            raise RuntimeError("%s returned CUDA driver error %d" % (operation, code))

    def count(self):
        result = ctypes.c_int(-1)
        self.check(self.lib.cuDeviceGetCount(ctypes.byref(result)), "cuDeviceGetCount")
        return result.value

    def current(self):
        result = ctypes.c_int(-1)
        code = self.lib.cuCtxGetDevice(ctypes.byref(result))
        return {"ordinal": result.value if code == 0 else None, "query_code": code}

    def allocation(self, pointer):
        result = ctypes.c_int(-1)
        # CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL is 9, not 15.
        self.check(self.lib.cuPointerGetAttribute(
            ctypes.byref(result), 9, ctypes.c_void_p(int(pointer))),
            "cuPointerGetAttribute(DEVICE_ORDINAL)")
        return result.value


def encode_array(value, np):
    value = np.asarray(value)

    def component(part):
        part = np.asarray(part)
        return {
            "values": [item.item() if np.isfinite(item) else None
                       for item in part.reshape(-1)],
            "nan": np.isnan(part).reshape(-1).tolist(),
            "positive_inf": np.isposinf(part).reshape(-1).tolist(),
            "negative_inf": np.isneginf(part).reshape(-1).tolist(),
            "signbit": np.signbit(part).reshape(-1).tolist(),
        }

    return {"dtype": str(value.dtype), "shape": list(value.shape),
            "real": component(value.real), "imag": component(value.imag)}


def worker(args, case):
    result = {"schema": 1, "backend": args.backend, "case": case,
              "status": "started", "phase": "initialization", "observations": {},
              "python": sys.version, "pid": os.getpid(),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    save(args.output, result)
    try:
        import numpy as np

        if args.backend == "torch":
            import torch as backend

            if "jittor" in sys.modules or not hasattr(backend, "_C"):
                raise RuntimeError("Expected genuine PyTorch, not Jittor's Torch shim")
            if not backend.cuda.is_available():
                raise RuntimeError("Genuine PyTorch CUDA is unavailable")
            backend.set_num_threads(1)
        else:
            import jittor as backend

            if "torch" in sys.modules or "jittor_tensorcircuit" in sys.modules:
                raise RuntimeError("Native Jittor child imported Torch or the adapter")
            backend.flags.use_cuda = 1

        result["framework"] = {"version": str(getattr(backend, "__version__", "unknown")),
                               "file": str(backend.__file__)}
        result["numpy_version"] = np.__version__
        driver = Driver()
        result["visible_device_count"] = driver.count()
        required = max(case["source_device"], case["current_device"]) + 1
        if result["visible_device_count"] < required:
            raise RuntimeError("Case requires %d visible CUDA devices; got %d" %
                               (required, result["visible_device_count"]))

        def set_device(device):
            if args.backend == "torch":
                backend.cuda.set_device(device)
            else:
                backend.set_device(device)

        def current():
            logical = (backend.cuda.current_device() if args.backend == "torch"
                       else backend.current_device())
            return {"framework": int(logical), "driver": driver.current()}

        def tensor(raw, dtype, device):
            if args.backend == "torch":
                return backend.tensor(raw, dtype=getattr(backend, dtype),
                                      device="cuda:%d" % device)
            return backend.array(np.asarray(raw, dtype=dtype), dtype=dtype)

        def metadata(value):
            if args.backend == "torch":
                backend.cuda.synchronize(value.device)
                location = value.device.type
                device = value.device.index
                pointer = value.data_ptr()
            else:
                backend.sync([value], device_sync=True, weak_sync=False)
                location = str(value.location())
                device = int(value.device_id)
                pointer = value.device_raw_ptr
            return {"location": location, "device_id": device,
                    "driver_allocation_device": driver.allocation(pointer),
                    "dtype": str(value.dtype)}

        def record(label, value, expected_device):
            where = metadata(value)  # Must precede the host fetch.
            after_sync = current()
            valid = (where["location"] in ("cuda", "device") and
                     where["device_id"] == expected_device and
                     where["driver_allocation_device"] == expected_device)
            if args.backend == "torch":
                raw = value.detach().cpu().numpy()
            else:
                raw = value.numpy()
            result["observations"][label] = dict(
                encode_array(raw, np), device=where, device_check_passed=valid,
                current_after_device_sync=after_sync,
                current_after_host_fetch=current())
            return raw

        def phase(name):
            result["phase"] = name
            save(args.output, result)

        device = case["source_device"]
        dtype = case["dtype"]
        set_device(device)
        if case["suite"] == "pow":
            phase("prepare_dlpack_source")
            source = tensor([0j, 1 + 1j, -0.75 + 0.25j], dtype, device)
            result["source_before_import"] = metadata(source)
            phase("dlpack_import")
            # Keep source alive; this is same-framework DLPack interchange,
            # intentionally creating Jittor's explicit placement without Torch.
            x = (backend.utils.dlpack.from_dlpack(source) if args.backend == "torch"
                 else backend.from_dlpack(source))
            if args.backend == "torch":
                x.requires_grad_(True)
            else:
                x.start_grad()
            result["import_before_switch"] = metadata(x)
            set_device(case["current_device"])
            result["current_before_operation"] = current()
            exponent = {"int0": 0, "complex0": 0j,
                        "int1": 1, "complex1": 1 + 0j}[case["exponent"]]
            phase("pow_and_gradient")
            y = x ** exponent
            loss = y.real.sum()
            gradient = (backend.autograd.grad(loss, x)[0] if args.backend == "torch"
                        else backend.grad(loss, x))
            phase("synchronize_and_record")
            record("value", y, device)
            record("base_gradient", gradient, device)
            result["current_after_operation"] = current()
            record("source_after_operation", source, device)
            record("import_after_operation", x, device)
        else:
            phase("prepare_integer_inputs")
            raw_x = np.asarray([7, -7, 0, 9, -9, -7], dtype=dtype)
            raw_y = np.asarray([0, 0, 0, 4, -4, 4], dtype=dtype)
            x = tensor(raw_x, dtype, device)
            y = (tensor(raw_y, dtype, device)
                 if case["divisor_kind"] == "tensor" else 0)
            record("input", x, device)
            if case["divisor_kind"] == "tensor":
                record("divisor", y, device)
            result["current_before_operation"] = current()
            result["zero_divisor_indices"] = ([0, 1, 2] if
                case["divisor_kind"] == "tensor" else list(range(len(raw_x))))
            result["zero_contract"] = (
                "native_cuda_observation_only; no CPU-exception assumption; "
                "zero-divisor values may be unspecified by the framework")
            phase("integer_zero_operation")
            name = case["operation"]
            operation = (backend.remainder if args.backend == "torch" and name == "mod"
                         else getattr(backend, name))
            value = operation(x, y)
            phase("synchronize_and_record")
            record("value", value, device)
            result["current_after_operation"] = current()
        result["status"] = "completed"
        result["phase"] = "done"
        result["all_recorded_devices_correct"] = all(
            value["device_check_passed"] for value in result["observations"].values())
    except Exception as error:
        result["status"] = ("setup_error" if result["phase"] == "initialization"
                            else "observed_exception")
        result["exception"] = {"type": type(error).__name__, "message": str(error),
                               "traceback": traceback.format_exc()}
    save(args.output, result)
    return 0


def coordinate(args, selected):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    children = Path(tempfile.mkdtemp(prefix=args.output.stem + "-children-",
                                     dir=str(args.output.parent)))
    result = {"schema": 1, "backend": args.backend, "requested_device": "cuda",
              "python_executable": sys.executable, "cases": [],
              "execution": "sequential child process per case; no framework in coordinator",
              "verdict": "observations only, no numerical or exception parity asserted"}
    save(args.output, result)
    for index, case in enumerate(selected):
        child_output = children / ("%02d.json" % index)
        stdout_path = children / ("%02d.stdout.log" % index)
        stderr_path = children / ("%02d.stderr.log" % index)
        command = [sys.executable, str(Path(__file__).resolve()), "--backend", args.backend,
                   "--worker-case", case["name"], "--output", str(child_output)]
        started = time.monotonic()
        timed_out = False
        # A fresh process group lets timeout kill a JIT compiler child as well.
        with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout,
                                       stderr=stderr, start_new_session=True)
            try:
                returncode = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGKILL)
                returncode = process.wait()
        entry = {"case": case, "returncode": returncode, "timed_out": timed_out,
                 "elapsed_seconds": time.monotonic() - started,
                 "stdout": str(stdout_path), "stderr": str(stderr_path)}
        if child_output.exists():
            try:
                entry["result"] = json.loads(child_output.read_text())
            except (OSError, ValueError) as error:
                entry["result_read_error"] = str(error)
        if timed_out:
            entry["status"] = "timeout"
        elif returncode != 0:
            entry["status"] = "process_failure"
        else:
            entry["status"] = entry.get("result", {}).get("status", "missing_result")
        result["cases"].append(entry)
        counts = {}
        for item in result["cases"]:
            counts[item["status"]] = counts.get(item["status"], 0) + 1
        result["summary"] = {"selected": len(selected), "recorded": len(result["cases"]),
                             "statuses": counts}
        save(args.output, result)
        print("%s: %s" % (case["name"], entry["status"]), flush=True)
    incomplete = {"timeout", "process_failure", "missing_result", "setup_error"}
    return 2 if any(item["status"] in incomplete for item in result["cases"]) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jittor", "torch"), required=True)
    parser.add_argument("--suite", choices=("all", "pow", "zero"), default="all")
    parser.add_argument("--case", help="One exact case name, still isolated in a child")
    parser.add_argument("--worker-case", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=600,
                        help="Timeout per child, including cold import/JIT (seconds)")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    selected = [case for case in cases() if args.suite == "all" or case["suite"] == args.suite]
    name = args.worker_case or args.case
    if name:
        selected = [case for case in selected if case["name"] == name]
    if not selected:
        parser.error("No matching case")
    if args.list:
        print(json.dumps(selected, indent=2))
        return 0
    if args.output is None:
        parser.error("--output is required unless --list is specified")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    args.output = args.output.resolve()
    if args.worker_case:
        return worker(args, selected[0])
    return coordinate(args, selected)


if __name__ == "__main__":
    raise SystemExit(main())
