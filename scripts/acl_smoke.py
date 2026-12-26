"""Functional VQE checks. Select an idle NPU before running with --device acl."""

import argparse
import traceback

import jittor as jt
import numpy as np
import tensorcircuit as tc

import jittor_tensorcircuit as jtc


def reference(params):
    # Pull Z_last and Z0 Z1 through the pairwise CNOTs. Their input
    # expectations are cos(a) cos(b) and cos(b), respectively.
    a, b = params.astype(np.float64).T
    value = (1 + np.cos(a)) * np.cos(b)
    gradient = np.stack((-np.sin(a) * np.cos(b), -(1 + np.cos(a)) * np.sin(b)), axis=-1)
    return value, gradient


def run(backend, cls, n, dtype, device):
    tc.set_dtype(dtype)
    real = np.float32 if dtype == "complex64" else np.float64
    tol = 3e-5 if dtype == "complex64" else 2e-10
    batch = np.array([[0.62, -0.41], [-0.48, 0.75], [0.39, 0.22]], dtype=real)
    name = "DMCircuit" if cls is tc.DMCircuit else cls.__name__
    label = f"{name}({n}) {dtype}"

    def energy(x):
        circuit = cls(n)
        for i in range(0, n, 2):
            circuit.rx(i, theta=x[0])
            circuit.ry(i + 1, theta=x[1])
            circuit.cnot(i, i + 1)
        return backend.real(
            circuit.expectation_ps(z=[n - 1]) + circuit.expectation_ps(z=[0, 1])
        )

    def check(name, outputs, params):
        results = []
        for output, expected in zip(outputs, reference(params)):
            output.sync()
            if device == "acl" and output.location() != "device":
                raise AssertionError(f"{name}: output on {output.location()}")
            actual = backend.numpy(output)
            np.testing.assert_equal(actual.dtype, real)
            np.testing.assert_allclose(
                actual.reshape(np.shape(expected)), expected, atol=tol, rtol=tol
            )
            results.append(actual.tolist())
        print(label, name, results, flush=True)

    tensor = backend.convert_to_tensor
    check("energy", (energy(tensor(batch[0])),), batch[0])
    eager = backend.value_and_grad(energy)
    check("value_and_grad", eager(tensor(batch[0])), batch[0])
    check("vvag", backend.vvag(energy)(tensor(batch)), batch)
    step = backend.capture_step(eager, record=False)
    try:
        for row in batch:
            check("capture_step", step(tensor(row)), row)
        if not step.stats["replayed"]:
            raise AssertionError(f"No replay: {step.stats}, {step.refused}")
    finally:
        step.invalidate()
    print(label, "PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("acl", "cpu"), required=True)
    parser.add_argument("--dtype", choices=("complex64", "complex128"))
    parser.add_argument("--case", choices=("c4", "c12", "dm2", "mps4"))
    args = parser.parse_args()
    if args.device == "acl":
        if not getattr(jt.compiler, "has_acl", False):
            raise RuntimeError("ACL unavailable")
        jt.flags.use_acl = 1
        probe = jt.ones((1,)) * 2
        probe.sync()
        if (
            probe.location() != "device"
            or jt.core.dispatch_context([probe])[0] != "acl"
        ):
            raise RuntimeError("Probe did not run on ACL")
    else:
        jt.flags.use_cuda = 0
    jtc.enable()
    backend = tc.set_backend("jittor")
    tc.set_contractor("greedy")
    cases = {
        "c4": (tc.Circuit, 4),
        "c12": (tc.Circuit, 12),
        "dm2": (tc.DMCircuit, 2),
        "mps4": (tc.MPSCircuit, 4),
    }
    failed = []
    for dtype in [args.dtype] if args.dtype else ("complex64", "complex128"):
        for case in [args.case] if args.case else cases:
            try:
                run(backend, *cases[case], dtype, args.device)
            except Exception:
                traceback.print_exc()
                failed.append((case, dtype))
    if failed:
        raise SystemExit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
