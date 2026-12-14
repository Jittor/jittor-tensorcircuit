"""Warm a persistent Jittor cache or shard independent TFIM samples across GPUs."""

import argparse
import json
import multiprocessing as mp
import os
import time


def resolve_devices(request, visible):
    """Resolve logical ordinals before narrowing each child's CUDA visibility."""
    if request == "cpu":
        return [None]
    fields = [x.strip() for x in request.split(",")]
    if not all(x.isdecimal() for x in fields):
        raise ValueError("expected cpu or comma-separated GPU ordinals")
    indices = [int(x) for x in fields]
    if visible is None:
        devices = [str(i) for i in indices]
    else:
        available = [x.strip() for x in visible.split(",")]
        if any(x in ("", "-1") for x in available) or max(indices) >= len(available):
            raise ValueError("requested GPU outside CUDA_VISIBLE_DEVICES")
        devices = [available[i] for i in indices]
    if len(set(devices)) != len(devices):
        raise ValueError("duplicate GPU")
    return devices


def shards(devices, samples):
    """Disjoint, contiguous ranges preserve input order on collection."""
    count = min(len(devices), samples)
    for i in range(count):
        yield devices[i], range(i * samples // count, (i + 1) * samples // count)


def run_shard(device, indices, args):
    # The child must set its visibility before the first Jittor import.
    os.environ["CUDA_VISIBLE_DEVICES"] = device if device is not None else ""
    start = time.perf_counter()
    import jittor as jt
    import numpy as np
    import tensorcircuit as tc
    from gpu_benchmark import tfim, tfim_codes

    import jittor_tensorcircuit as jtc

    jt.flags.use_cuda = int(device is not None)
    jtc.enable()
    k = tc.set_backend("jittor")
    tc.set_dtype(args.dtype)
    real = np.float64 if args.dtype == "complex128" else np.float32
    codes = tfim_codes(args.qubits)
    measure = k.pauli_expectation(codes, -np.ones(len(codes), dtype=real))
    energy = tfim(k, args.qubits, measurement=measure)
    step = k.capture_step(k.value_and_grad(energy), record=device is not None)
    ready = time.perf_counter()
    results = []
    try:
        for index in indices:
            rng = np.random.default_rng([args.seed, index])
            data = rng.uniform(-0.6, 0.6, (4, 2, args.qubits)).astype(real)
            value, grad = step(k.convert_to_tensor(data))
            jt.sync([value, grad], device_sync=True, weak_sync=False)
            if index == indices.start:
                first = time.perf_counter()
            for output in (value, grad):
                if str(output.dtype) != data.dtype.name or output.location() != (
                    "cpu" if device is None else "device"
                ):
                    raise RuntimeError("unexpected TFIM precision or placement")
            if not args.warmup_only:
                results.append(
                    dict(
                        index=index, energy=value.item(), gradient=grad.numpy().tolist()
                    )
                )
        timing = dict(
            device=device,
            setup_s=ready - start,
            first_step_s=first - ready,
            stats=step.stats,
        )
        return timing, results
    finally:
        step.invalidate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--devices", default="0", help="cpu or logical CUDA IDs, e.g. 0,1"
    )
    parser.add_argument(
        "--dtype", choices=("complex64", "complex128"), default="complex64"
    )
    parser.add_argument("--qubits", type=int, default=6)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--warmup-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.qubits <= 30 or args.samples < 1 or args.seed < 0:
        parser.error("require 1–30 qubits, positive samples and a nonnegative seed")
    try:
        devices = resolve_devices(args.devices, os.getenv("CUDA_VISIBLE_DEVICES"))
    except ValueError as exc:
        parser.error(str(exc))
    samples = len(devices) if args.warmup_only else args.samples
    jobs = [(device, indices, args) for device, indices in shards(devices, samples)]
    if len(jobs) == 1:
        outputs = [run_shard(*jobs[0])]
    else:
        with mp.get_context("spawn").Pool(len(jobs), maxtasksperchild=1) as pool:
            outputs = pool.starmap(run_shard, jobs, chunksize=1)
    timings, batches = zip(*outputs)
    print(
        json.dumps(
            dict(
                config=vars(args),
                timings=timings,
                results=[row for batch in batches for row in batch],
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
