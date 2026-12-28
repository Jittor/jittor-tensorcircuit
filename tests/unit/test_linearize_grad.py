"""A retained first gradient can serve multiple curvature directions."""

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc


def test_linearize_grad_reuses_one_evaluation_and_preserves_derivatives(jittorb):
    calls = []

    def loss(p):
        calls.append(1)
        x, y = p["x"], p["y"]
        return x**3 + x * y + 2 * y**2

    x = jittorb.convert_to_tensor(np.float64(2))
    p = {"x": x, "y": x}
    value, grad, apply = jittorb.linearize_grad(loss, p)
    a = apply({"x": x, "y": x * 0})
    b = apply({"x": x * 0, "y": x})
    third = jt.grad(a["x"], x)
    results = [value, *grad.values(), *a.values(), *b.values(), third]
    jt.sync(results, device_sync=True, weak_sync=False)
    np.testing.assert_allclose(
        [z.item() for z in results], [20, 14, 10, 24, 2, 2, 8, 12]
    )
    assert len(calls) == 1
    with pytest.raises(ValueError, match="structure"):
        apply([x, x])
    with pytest.raises(ValueError, match="shape"):
        apply({"x": x, "y": jt.ones((2,), dtype="float64")})
    with pytest.raises(TypeError, match="dtype"):
        apply({"x": x, "y": jt.ones((), dtype="float32")})
    with jt.no_grad(), pytest.raises(RuntimeError, match="grad mode"):
        apply(p)


def test_linearize_constant_gradient_and_unused_leaf(jittorb):
    p = (jt.ones((2,)), jt.ones((3,)))
    _, _, apply = jittorb.linearize_grad(lambda x: x[0].sum(), p)
    for _ in range(2):
        out = apply(p)
        jt.sync(list(out), device_sync=True, weak_sync=False)
        for actual, expected in zip(out, p):
            np.testing.assert_array_equal(
                actual.numpy(), np.zeros(tuple(expected.shape))
            )


def test_linearize_complex_and_rank_boundary(jittorb):
    z = jittorb.convert_to_tensor(np.array([1.5j, -2 + 0.5j], np.complex128))
    _, _, apply = jittorb.linearize_grad(lambda t: (jt.conj(t) * t).real.sum(), z)
    np.testing.assert_allclose(apply(z).numpy(), 2 * z.numpy())
    full = jittorb.convert_to_tensor(np.diag([2.0, 1.0]))
    deficient = jittorb.convert_to_tensor(np.diag([2.0, 0.0]))

    def fn(t):
        _, r = jittorb.qr(t)
        return (r * r).sum()

    _, _, product = jittorb.linearize_grad(fn, full)
    np.testing.assert_allclose(product(full).numpy(), 2 * full.numpy())
    _, _, product = jittorb.linearize_grad(fn, deficient)
    with pytest.raises(RuntimeError, match="first-order-only"):
        product(full)

    def curvature(x):
        return jittorb.linearize_grad(fn, x)[2](x)

    with pytest.raises(RuntimeError, match="first-order-only"):
        jittorb.capture_step(curvature, record=False)(full)
    step = jittorb.capture_step(curvature, regularize_qr=False, record=False)
    try:
        np.testing.assert_allclose(step(full).numpy(), 2 * full.numpy())
    finally:
        step.invalidate()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_linearize_circuit_hvp_in_replay(jittorb, jittor_device, dtype):
    tc.set_dtype("complex128" if dtype == np.float64 else "complex64")
    measure = jittorb.pauli_expectation([[3, 0], [0, 3]], [1, 2])

    def energy(p):
        c = tc.Circuit(2)
        c.ry(0, theta=p[0])
        c.rx(1, theta=p[1])
        return measure(c.state())

    def curvature(p, v):
        _, _, apply = jittorb.linearize_grad(energy, p)
        return apply(v)

    step = jittorb.capture_step(curvature, record=jittor_device == "cuda")
    try:
        for i in range(7):
            p = np.array([0.1 * i, -0.2], dtype)
            v = np.array([0.3, 0.15 * i], dtype)
            out = step(jittorb.convert_to_tensor(p), jittorb.convert_to_tensor(v))
            out.sync(device_sync=True, weak_sync=False)
            assert str(out.dtype) == p.dtype.name
            tol = 2e-12 if dtype == np.float64 else 2e-6
            np.testing.assert_allclose(
                out.numpy(), -np.cos(p) * v * [1, 2], atol=tol, rtol=tol
            )
        assert step.stats["replayed"] >= 5
        if jittor_device == "cuda":
            assert step.stats["graph"] >= 3
    finally:
        step.invalidate()
