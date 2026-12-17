"""Fused Pauli measurements must preserve the graph of the state vector."""

from functools import reduce

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc


def test_fixed_measurement_reduces_a_flat_state(jittorb, monkeypatch):
    from jittor_tensorcircuit._quantum import _FixedPauliExpectation, _PauliProduct

    # The fixed path should never specialize its reduction on qubit count.
    measure = jittorb.pauli_expectation([[3] + [0] * 11])
    state = jittorb.ones((2,) * 12, dtype="complex64")
    seen = []
    original = _FixedPauliExpectation.execute

    def record(self, x):
        seen.append(tuple(x.shape))
        return original(self, x)

    def unexpected_product(self, x):
        pytest.fail("fixed forward materialized H|psi>")

    monkeypatch.setattr(_FixedPauliExpectation, "execute", record)
    monkeypatch.setattr(_PauliProduct, "execute", unexpected_product)
    energy = measure(state)
    assert seen == [(1, 4096)]
    assert energy.item() == 0


@pytest.mark.parametrize(
    "dtype, shape, tol",
    [("complex64", (8,), 2e-5), ("complex128", (2, 2, 2), 2e-12)],
)
def test_pauli_expectation_repeated_backward_and_hvp(jittorb, dtype, shape, tol):
    tc.set_dtype(dtype)
    strings = [[2, 0, 3], [2, 1, 2], [2, 2, 2], [0, 0, 0], [2, 0, 3], [0, 1, 0]]
    weights = [0.3, -0.5, 0.75, 0.15, -0.2, 0.4]
    paulis = (
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    )
    h = sum(
        w * reduce(np.kron, (paulis[i] for i in row))
        for w, row in zip(weights, strings)
    )
    rng = np.random.default_rng(37)
    x, v = (rng.normal(size=(2, 8)) + 1j * rng.normal(size=(2, 8))).astype(dtype)
    psi = jittorb.convert_to_tensor(x.reshape(shape))
    direction = jittorb.convert_to_tensor(v.reshape(shape))
    apply = jittorb.pauli_mvp(strings, weights)
    product = apply(psi)
    assert str(product.dtype) == dtype
    np.testing.assert_allclose(
        product.numpy(), (h @ x).reshape(shape), rtol=tol, atol=tol
    )
    _, _, hv = jittorb.linearize_grad(
        lambda z: (jt.conj(apply(z)) * apply(z)).real.sum(), psi
    )
    np.testing.assert_allclose(
        hv(direction).numpy(), (2 * h @ h @ v).reshape(shape), rtol=tol, atol=tol
    )
    measure = jittorb.pauli_expectation(strings, weights)
    energy = measure(psi)
    assert tuple(energy.shape) == ()
    assert str(energy.dtype) == str(x.real.dtype)
    np.testing.assert_allclose(
        energy.item(), np.vdot(x, h @ x).real, rtol=tol, atol=tol
    )
    for _ in range(2):
        gradient = jt.grad(energy, psi, retain_graph=True)
        np.testing.assert_allclose(
            jittorb.numpy(gradient), (2 * h @ x).reshape(shape), rtol=tol, atol=tol
        )
    projection = jittorb.real(jittorb.sum(jittorb.conj(direction) * gradient))
    hvp = jt.grad(projection, psi)
    np.testing.assert_allclose(
        jittorb.numpy(hvp), (2 * h @ v).reshape(shape), rtol=tol, atol=tol
    )


def test_pauli_expectation_matches_circuit_derivatives(jittorb):
    import jittor_tensorcircuit as jtc

    strings = [[2, 0], [3, 3], [1, 2], [0, 1]]
    measure = jittorb.pauli_expectation(strings)

    def energy(theta, fused):
        c = tc.Circuit(2)
        c.rx(0, theta=theta[0])
        c.ry(1, theta=theta[1])
        c.cnot(0, 1)
        if fused:
            return measure(c.state())
        with jtc.disable_pauli_fusion():
            return jittorb.real(sum(c.expectation_ps(ps=row) for row in strings))

    def derivatives(fused):
        theta = jittorb.convert_to_tensor(np.array([0.37, -0.82], np.float32))
        value, grad = jittorb.value_and_grad(energy)(theta, fused)
        hvp = jittorb.grad(lambda t: jittorb.sum(jittorb.grad(energy)(t, fused)))(theta)
        # Finish both lazy derivative graphs before reading individual CUDA results.
        jt.sync([value, grad, hvp], device_sync=True, weak_sync=False)
        return [jittorb.numpy(x) for x in (value, grad, hvp)]

    for actual, expected in zip(derivatives(True), derivatives(False)):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


def test_pauli_expectation_fixed_inputs_and_state_validation(jittorb):
    for strings in ([], [[4]], [[-1]], [[1.5]], [[0] * 31]):
        with pytest.raises(ValueError):
            jittorb.pauli_expectation(strings)
    for weights in ([0.5, 0.25], [np.inf], [np.nan]):
        with pytest.raises(ValueError, match="weight"):
            jittorb.pauli_expectation([[1]], weights)
    with pytest.raises(TypeError, match="host"):
        jittorb.pauli_expectation(jt.ones((1, 1)))
    with pytest.raises(TypeError, match="stack"):
        jittorb.pauli_expectation([[1]], [jt.ones(())])
    measure = jittorb.pauli_expectation([[1]])
    with pytest.raises(ValueError, match="weight"):
        measure(jittorb.ones((2,)), jt.ones((2,)))
    with pytest.raises(TypeError, match="weight"):
        measure(jittorb.ones((2,)), jt.ones((1,), dtype="int32"))
    codes, coefs = np.array([[3]]), np.array([-0.5])
    measure = jittorb.pauli_expectation(codes, coefs)
    codes.fill(1)
    coefs.fill(0)
    with pytest.raises(TypeError, match="complex"):
        measure(jt.ones((2,)))
    with pytest.raises(ValueError, match="state"):
        measure(jittorb.ones((4,)))
    for state, expected in (([1, 0], -0.5), ([0, 1], 0.5)):
        assert (
            measure(jittorb.convert_to_tensor(state, dtype="complex64")).item()
            == expected
        )
