"""Measure TFIM gradients, fused measurements, batching, sparse reuse and MPS on CUDA."""

import argparse
import json
import time
from contextlib import nullcontext

import jittor as jt
import jittor_core
import numpy as np
import tensorcircuit as tc

import jittor_tensorcircuit as jtc


def measure(name, fn, repeats, reference=None, max_peak_gib=None):
    times = []
    live_ops = []
    jittor_core.reset_device_memory_peak(0)
    for i in range(repeats + 1):
        if i == 1:
            first_peak = jittor_core.device_memory_peak(0)
            first_reserved = jittor_core.device_memory_reserved_peak(0)
            jittor_core.reset_device_memory_peak(0)
        start = time.perf_counter()
        result = fn()
        jt.sync(list(result), device_sync=True, weak_sync=False)
        times.append((time.perf_counter() - start) * 1000)
        live_ops.append(jt.number_of_lived_ops())
        if i == repeats:
            peak = jittor_core.device_memory_peak(0)
            reserved = jittor_core.device_memory_reserved_peak(0)
            assert all(x.location() == "device" for x in result)
            actual = [x.numpy().copy() for x in result]
        del result
    if reference is not None:
        assert len(reference) == len(actual)
        for x, y in zip(actual, reference):
            assert x.shape == y.shape and x.dtype == y.dtype
            if np.issubdtype(x.dtype, np.integer):
                np.testing.assert_array_equal(x, y)
            else:
                np.testing.assert_allclose(x, y, rtol=2e-4, atol=2e-5, equal_nan=False)
    print(
        json.dumps(
            dict(
                name=name,
                first_ms=times[0],
                first_peak_mib=first_peak / 2**20,
                first_reserved_mib=first_reserved / 2**20,
                median_ms=float(np.median(times[1:])),
                samples_ms=times[1:],
                live_ops=live_ops,
                peak_mib=peak / 2**20,
                reserved_mib=reserved / 2**20,
            )
        ),
        flush=True,
    )
    if max_peak_gib is not None and max(first_peak, peak) > max_peak_gib * 2**30:
        raise AssertionError(f"{name} exceeded {max_peak_gib} GiB")
    return actual


def tfim(k, n, mps=False, term_indices=None, measurement=None, split=None, auto=False):
    if term_indices is None:
        term_indices = range(2 * n - 1)

    def energy(p):
        c = (
            tc.MPSCircuit(
                n, split={"max_singular_values": 16} if split is None else split
            )
            if mps
            else tc.Circuit(n)
        )
        for i in range(n):
            c.h(i)
        for layer in range(4):
            for i in range(n - 1):
                c.rzz(i, i + 1, theta=p[layer, 0, i])
            for i in range(n):
                c.rx(i, theta=p[layer, 1, i])
        if measurement is not None:
            return measurement(c.state())
        # Keep the per-term baseline independent of automatic fusion.
        with nullcontext() if auto else jtc.disable_pauli_fusion():
            terms = [
                (
                    c.expectation_ps(z=[i, i + 1])
                    if i < n - 1
                    else c.expectation_ps(x=[i - n + 1])
                )
                for i in term_indices
            ]
            return -k.real(sum(terms[1:], terms[0]))

    return energy


def tfim_codes(n):
    x = np.eye(n, dtype=np.int32)
    return np.vstack((3 * (x[1:] + x[:-1]), x))


def check_retained_gradients(k, energy, params):
    """Exercise a second backward on the same graph, then check its curvature."""
    params = params.clone().start_grad()
    loss = energy(params)
    first = jt.grad(loss, params, retain_graph=True)
    jt.sync([loss, first], device_sync=True, weak_sync=False)
    direction = np.random.default_rng(510).normal(size=tuple(params.shape))
    v = k.convert_to_tensor((direction / np.linalg.norm(direction)).astype(np.float32))
    second = jt.grad(loss, params, retain_graph=True)
    hvp = jt.grad((second * v).sum(), params)
    jt.sync([second, hvp], device_sync=True, weak_sync=False)
    a, b, actual = (x.numpy().copy() for x in (first, second, hvp))
    np.testing.assert_allclose(a, b, rtol=2e-4, atol=2e-5, equal_nan=False)

    def gradient_at(offset):
        grad = k.grad(energy)(params + offset * v)
        jt.sync([grad], device_sync=True, weak_sync=False)
        return grad.numpy().copy()

    delta = 0.005
    reference = (gradient_at(delta) - gradient_at(-delta)) / (2 * delta)
    # Use an absolute tolerance near zero (e.g. the one-qubit X eigenstate).
    error = np.linalg.norm(actual - reference) / max(np.linalg.norm(reference), 1.0)
    print(
        json.dumps(
            dict(max_repeat_error=float(np.max(np.abs(a - b))), hvp_error=float(error))
        ),
        flush=True,
    )
    if not np.isfinite(error) or error >= 2e-3:
        raise AssertionError("Hessian-vector product disagrees with finite differences")


def memory_benchmark(k, args):
    n = args.qubits
    data = np.random.default_rng(1234).uniform(-0.6, 0.6, (4, 2, n))
    params = k.convert_to_tensor(data.astype(np.float32))
    params.sync()
    energy = tfim(k, n)
    if args.workload == "fusion":
        if args.auto_fusion:
            fused_energy = tfim(k, n, auto=True)
            name = "auto_fused_retain_graph"
        else:
            codes = tfim_codes(n)
            measurement = k.pauli_expectation(codes, -np.ones(len(codes)))
            fused_energy = tfim(k, n, measurement=measurement)
            name = "fused_retain_graph"
        step = k.value_and_grad(fused_energy)
    else:
        step = k.value_and_grad(energy, memory_efficient=True)
        name = "memory_efficient"
    actual = measure(
        name,
        lambda: step(params),
        args.repeats,
        max_peak_gib=args.max_peak_gib,
    )
    group = args.reference_group_size
    if group:
        # A full default backward may OOM. Only the independent reference
        # splits the sum. Finish each group before building the next graph.
        parts = []
        for start in range(0, 2 * n - 1, group):
            indices = range(start, min(start + group, 2 * n - 1))
            outputs = k.value_and_grad(tfim(k, n, term_indices=indices))(params)
            parts.append([x.numpy().copy() for x in outputs])
            del outputs
        reference = [np.sum(xs, axis=0) for xs in zip(*parts)]
    else:
        default = k.value_and_grad(energy)
        reference = measure("default", lambda: default(params), args.repeats)
    errors = []
    for x, y in zip(actual, reference):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert np.isfinite(x).all() and np.isfinite(y).all()
        np.testing.assert_allclose(x, y, rtol=2e-4, atol=2e-5)
        errors.append(float(np.max(np.abs(x - y))))
    print(json.dumps(dict(energy_error=errors[0], max_grad_error=errors[1])))
    if args.workload == "fusion" and args.check_hvp:
        check_retained_gradients(k, fused_energy, params)


def batch_benchmark(k, args):
    n = args.qubits
    data = np.random.default_rng(1234).uniform(-0.6, 0.6, (args.batch, 4, 2, n))
    params = k.convert_to_tensor(data.astype(np.float32))
    params.sync()
    energy = tfim(k, n)
    reference = None
    for name, options in [
        ("native", dict(native=True)),
        ("chunked", dict(chunk_size=args.chunk_size)),
        ("loop", dict(native=False)),
    ]:
        vag = k.vvag(energy, **options)
        result = measure(name, lambda: vag(params), args.repeats, reference)
        if reference is None:
            reference = result


def mps_benchmark(k, args):
    graph = args.workload == "mps_graph"
    data = np.random.default_rng(0).uniform(-0.6, 0.6, (4, 2, args.qubits))
    params = k.convert_to_tensor(data.astype(np.float32))
    params.sync()
    vag = k.value_and_grad(tfim(k, args.qubits, mps=True, split={} if graph else None))
    reference = measure("eager", lambda: vag(params), args.repeats)
    step = k.capture_step(vag, record=graph, regularize_qr=True)
    try:
        measure("mps_replay", lambda: step(params), args.repeats, reference)
        print(json.dumps(dict(stats=step.stats, refused=step.refused)))
        assert step.stats["replayed"] >= args.repeats - 1 and not step.refused
        if graph and args.repeats >= 5:
            assert step.stats["graph"] > 0
    finally:
        step.invalidate()


def hvp_benchmark(k, args):
    rng = np.random.default_rng(32)
    data = rng.normal(size=(5, 4, 2, args.qubits)).astype(np.float32)
    p, *directions = [k.convert_to_tensor(x) for x in data]
    codes = tfim_codes(args.qubits)
    energy = tfim(
        k, args.qubits, measurement=k.pauli_expectation(codes, -np.ones(len(codes)))
    )
    grad = k.grad(energy)

    def rebuild():
        return [k.grad(lambda x: (grad(x) * v).sum())(p) for v in directions]

    def reuse():
        _, _, apply = k.linearize_grad(energy, p)
        return [apply(v) for v in directions]

    reference = measure("rebuild_4_hvp", rebuild, args.repeats)
    measure("reuse_4_hvp", reuse, args.repeats, reference)


def sparse_benchmark(k, args):
    n = args.qubits
    codes = tfim_codes(n)
    weights = -np.ones(len(codes), np.float32)
    for fmt in ("coo", "csr"):
        cache = k.pauli_sum_cache()

        def build():
            h = cache.get(codes, weights, format=fmt)
            if fmt == "csr":
                return h.crow_indices, h.col_indices, h.values
            return h.indices, h.values

        def rebuild():
            cache.clear()
            return build()

        reference = measure(fmt + "_rebuild", rebuild, args.repeats)
        cache.clear()
        measure(fmt + "_reuse", build, args.repeats, reference)
        cache.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "workload",
        choices=["batch", "sparse", "mps", "mps_graph", "hvp", "memory", "fusion"],
    )
    parser.add_argument("--qubits", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference-group-size", type=int, default=0)
    parser.add_argument("--max-peak-gib", type=float)
    parser.add_argument(
        "--auto-fusion",
        action="store_true",
        help="use the original expectation_ps expression for fusion",
    )
    parser.add_argument(
        "--check-hvp",
        action="store_true",
        help="check repeated backward and curvature after fusion timing",
    )
    args = parser.parse_args()
    if min(args.qubits, args.batch, args.chunk_size, args.repeats) < 1:
        parser.error("sizes and repeats must be positive")
    if args.reference_group_size < 0:
        parser.error("reference group size must be nonnegative")
    if args.check_hvp and args.workload != "fusion":
        parser.error("--check-hvp requires fusion")
    if args.auto_fusion and args.workload != "fusion":
        parser.error("--auto-fusion requires fusion")
    if args.max_peak_gib is not None and not 0 < args.max_peak_gib < np.inf:
        parser.error("peak memory limit must be finite and positive")
    if args.workload not in ("memory", "fusion") and (
        args.reference_group_size or args.max_peak_gib
    ):
        parser.error("reference groups and peak limits apply to memory or fusion only")
    jt.flags.use_cuda = 1
    jtc.enable()
    backend = tc.set_backend("jittor")
    tc.set_dtype("complex64")
    print(json.dumps(vars(args)), flush=True)
    if args.workload == "batch":
        batch_benchmark(backend, args)
    elif args.workload in ("memory", "fusion"):
        memory_benchmark(backend, args)
    elif args.workload == "hvp":
        hvp_benchmark(backend, args)
    elif args.workload in ("mps", "mps_graph"):
        mps_benchmark(backend, args)
    else:
        sparse_benchmark(backend, args)
