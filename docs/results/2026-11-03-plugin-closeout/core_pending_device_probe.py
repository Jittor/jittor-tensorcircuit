"""Pure-core pending-device metadata controls; requires the CUDA profile.

Record explicit CPU under ambient CUDA, explicit CUDA under ambient CPU,
and .cpu() copies of both a legacy and an explicitly placed CUDA tensor.
Native device metadata never decides where operations should execute.
No plugin/TensorCircuit imports, source edits, or monkeypatches.
"""

import hashlib
import json
from pathlib import Path
import sys

import jittor as jt
import numpy as np

CORE = (
    Path(__file__).resolve().parent.parents[2]
    / "jittor-lab/worktrees/fix-flaw-20261101"
)
assert Path(jt.__file__).resolve().is_relative_to(CORE)
assert jt.compiler.has_cuda and jt.get_device_count() > 0
assert not any(
    name == "tensorcircuit" or name.startswith("jittor_tensorcircuit")
    for name in sys.modules
)
data = np.asarray([0.25, -1.5, 2.0], dtype=np.float32)
records = []


def metadata(value):
    backend, device_id = jt.core.dispatch_context([value])
    return {
        "location": value.location(),
        "device": str(value.device),
        "device_id": int(value.device_id),
        "placement_backend": int(value.placement_backend),
        "pending_host_copy": bool(getattr(value, "_pending_host_copy", False)),
        "dispatch_backend": backend,
        "dispatch_device_id": int(device_id),
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "ambient_use_cuda": int(jt.flags.use_cuda),
        "ambient_device_id": int(jt.flags.device_id),
    }


def explicit_array(backend):
    # BackendId::Cpu=0, BackendId::Cuda=1 in src/runtime/backend.h.
    previous = jt.core._set_construction_placement(backend, 0)
    try:
        return jt.array(data, dtype="float32")
    finally:
        jt.core._restore_construction_placement(previous)


def run_case(label, ambient_cuda, source_backend, host_copy=False):
    with jt.flag_scope(use_cuda=ambient_cuda, device_id=0):
        flags = (int(jt.flags.use_cuda), int(jt.flags.device_id))
        source = (
            jt.array(data, dtype="float32")
            if source_backend is None
            else explicit_array(source_backend)
        )
        entry = {
            "case": label,
            "source_pending": metadata(source),
        }
        value = source.cpu() if host_copy else source
        entry["pending"] = metadata(value)
        value.sync(weak_sync=False)
        entry["synchronized"] = metadata(value)
        # Keep the operation tiny and deterministic; this is a metadata probe,
        # not a broader device/AD/linalg acceptance test.
        result = value * 2 + 1
        entry["arithmetic_pending"] = metadata(result)
        result.sync(weak_sync=False)
        entry["arithmetic_synchronized"] = metadata(result)
        actual = np.array(result.numpy(), copy=True)
        entry["arithmetic_after_host_fetch"] = metadata(result)
        entry["actual_output"] = actual.tolist()
        entry["expected_output"] = (data * 2 + 1).tolist()
        original = np.array(value.numpy(), copy=True)
        entry["source_actual_output"] = original.tolist()
        entry["source_after_host_fetch"] = metadata(value)
        entry["ambient_unchanged"] = flags == (
            int(jt.flags.use_cuda),
            int(jt.flags.device_id),
        )
        entry["value_exact"] = bool(np.array_equal(original, data))
        entry["arithmetic_exact"] = bool(np.array_equal(actual, data * 2 + 1))
        # DeviceCopyOp preserves FollowRuntime for legacy tensors, but an
        # explicitly placed input makes .cpu() an explicit CPU placement too.
        explicit_host_copy = host_copy and source_backend is not None
        expected_dispatch = (
            "cpu" if source_backend == 0 or explicit_host_copy else "cuda"
        )
        expected_location = "cpu" if host_copy or source_backend == 0 else "device"
        expected_pending_device = "cpu" if expected_location == "cpu" else "cuda:0"
        entry["expected_pending_device"] = expected_pending_device
        entry["native_pending_device_matches_destination"] = (
            entry["pending"]["device"] == expected_pending_device
        )
        entry["expected_execution_backend"] = expected_dispatch
        entry["expected_synchronized_location"] = expected_location
        entry["placement_and_execution_correct"] = (
            entry["pending"]["dispatch_backend"] == expected_dispatch
            and entry["synchronized"]["location"] == expected_location
            and entry["arithmetic_synchronized"]["location"]
            == ("cpu" if expected_dispatch == "cpu" else "device")
        )
        records.append(entry)


with jt.flag_scope(use_cuda=1, device_id=0):
    # Initialize the CUDA runtime before the intentional ambient-CPU control.
    warmup = explicit_array(1)
    warmup.sync(weak_sync=False)
    assert warmup.location() == "device"

run_case("explicit_cpu_under_ambient_cuda", 1, 0)
run_case("explicit_cuda_under_ambient_cpu", 0, 1)
run_case("legacy_cuda_host_staging_under_ambient_cuda", 1, None, host_copy=True)
run_case("explicit_cuda_host_copy_under_ambient_cuda", 1, 1, host_copy=True)

sources = [
    CORE / "python/jittor/_core/var.py",
    CORE / "src/runtime/dispatch_context.cc",
    CORE / "src/core/var_holder.h",
    CORE / "src/ops/composite/device_copy_op.cc",
]
print(
    json.dumps(
        {
            "core_module": jt.__file__,
            "core_source_hashes": {
                str(path.relative_to(CORE)): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in sources
            },
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "records": records,
        },
        indent=2,
    ),
    flush=True,
)
# The metadata mismatches are intentionally logged, not hidden by corrective
# code or counted as execution failures. Execution/residency must remain right.
assert all(
    record["value_exact"]
    and record["arithmetic_exact"]
    and record["ambient_unchanged"]
    and record["placement_and_execution_correct"]
    for record in records
)
