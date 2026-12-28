"""Dense, non-Hermitian references for the matrix-free density primitives."""

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc

from jittor_tensorcircuit._quantum import PauliSum


# Repeated flip masks and repeated strings exercise column-local accumulation.
CODES = np.array([[0, 0], [2, 0], [1, 3], [2, 2], [3, 1], [2, 0]])
PAULIS = (np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1, -1]))
MATRICES = np.stack([np.kron(PAULIS[a], PAULIS[b]) for a, b in CODES])
WEIGHTS = np.array([0.5, 0.7, -0.3, 0.2, -0.8, 0.1])


def random_complex(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    "imag,real_only", [(False, False), (True, False), (False, True)]
)
def test_fixed_trace_and_adjoint(jittorb, dtype, imag, real_only):
    data = random_complex(np.random.default_rng(17), (4, 4)).astype(dtype)
    rho = jittorb.convert_to_tensor(data.reshape((2,) * 4))
    plan = PauliSum(CODES, WEIGHTS)
    moments = plan.moments_dm(rho)
    value = plan.measure_dm(rho, real_only=real_only)
    grad = jt.grad(value.imag if imag else jittorb.real(value), rho)
    jt.sync([value, moments, grad], device_sync=True, weak_sync=False)
    expected = np.einsum("tij,ji->t", MATRICES, data)
    derivative = np.einsum("t,tij->ji", WEIGHTS, MATRICES).conj()
    tol = 2e-6 if dtype == np.complex64 else 2e-12
    assert str(value.dtype) == (data.real.dtype if real_only else data.dtype).name
    assert tuple(value.shape) == ()
    np.testing.assert_allclose(moments.numpy(), expected, atol=tol)
    np.testing.assert_allclose(
        value.item(), WEIGHTS @ (expected.real if real_only else expected), atol=tol
    )
    np.testing.assert_allclose(
        grad.numpy().reshape(4, 4), derivative * (1j if imag else 1), atol=tol
    )


@pytest.mark.parametrize("mode", ["fixed", "real", "complex"])
@pytest.mark.parametrize("projection", ["complex", "real", "auto"])
def test_gradient_and_mixed_hvp_against_dense_finite_differences(
    jittorb, mode, projection
):
    real_only = projection != "complex"
    if projection == "auto":
        tc.set_dtype("complex128")
    rng = np.random.default_rng(29)
    data, direction = (random_complex(rng, (4, 4)) for _ in range(2))
    weights, vector = WEIGHTS, WEIGHTS[::-1].copy()
    if mode == "complex":
        weights, vector = weights + 1j * vector, vector - 1j * weights
    if mode == "fixed":
        vector = np.zeros_like(weights)
    plan = PauliSum(CODES, WEIGHTS)

    def loss(pair):
        x, w = pair
        if projection == "auto":
            circuit = tc.DMCircuit(2, dminputs=x)
            coeff = WEIGHTS.tolist() if mode == "fixed" else w
            terms = [
                circuit.expectation_ps(ps=ps) * coeff[i] for i, ps in enumerate(CODES)
            ]
            energy = jittorb.real(sum(terms))
            return energy * energy
        z = plan.measure_dm(x, None if mode == "fixed" else w, real_only=real_only)
        if real_only:
            return z * z
        return (jt.conj(z) * z).real

    def reference(step):
        x, w = data + step * direction, weights + step * vector
        moments = np.einsum("tij,ji->t", MATRICES, x)
        z = w @ moments
        if real_only:
            z = z.real
        dx = 2 * z * np.einsum("t,tij->ji", w, MATRICES).conj()
        dw = 2 * z * moments.conj()
        if mode == "fixed":
            dw = np.zeros_like(weights)
        return abs(z) ** 2, dx, dw if mode == "complex" else dw.real

    pair = tuple(map(jittorb.convert_to_tensor, (data, weights)))
    tangent = tuple(map(jittorb.convert_to_tensor, (direction, vector)))
    value, grad, hvp = jittorb.linearize_grad(loss, pair)
    second = hvp(tangent)
    jt.sync([value, *grad, *second], device_sync=True, weak_sync=False)
    eps = 1e-5
    plus, minus = reference(eps), reference(-eps)
    expected = reference(0)
    np.testing.assert_allclose(value.item(), expected[0], atol=1e-11)
    slope = 0.0
    for i, (g, h, v) in enumerate(zip(grad, second, (direction, vector)), 1):
        slope += np.vdot(g.numpy(), v).real
        np.testing.assert_allclose(g.numpy(), expected[i], atol=1e-11)
        np.testing.assert_allclose(
            h.numpy(), (plus[i] - minus[i]) / (2 * eps), atol=1e-7
        )
    np.testing.assert_allclose(slope, (plus[0] - minus[0]) / (2 * eps), atol=1e-7)


@pytest.mark.parametrize("real_only", [False, True])
def test_native_shared_and_batched_complex_weights(jittorb, real_only):
    rng = np.random.default_rng(31)
    data, coeff = random_complex(rng, (3, 4, 4)), random_complex(rng, (3, len(CODES)))
    states, weights = map(jittorb.convert_to_tensor, (data, coeff))
    plan = PauliSum(CODES, None)
    moments = np.einsum("tij,bji->bt", MATRICES, data)

    def measure(x, w):
        return plan.measure_dm(x, w, real_only=real_only)

    def project(z):
        return z.real if real_only else z

    mapped = jittorb.vmap(measure, vectorized_argnums=(0, 1), native=True)
    shared = jittorb.vmap(measure, vectorized_argnums=0, native=True)
    out = mapped(states, weights)
    shared_out = shared(states, weights[0])
    grad = jt.grad((shared_out if real_only else shared_out.real).sum(), weights)
    jt.sync([out, shared_out, grad], device_sync=True, weak_sync=False)
    np.testing.assert_allclose(
        out.numpy(), project((moments * coeff).sum(-1)), atol=1e-11
    )
    np.testing.assert_allclose(
        shared_out.numpy(), project(moments @ coeff[0]), atol=1e-11
    )
    expected = np.zeros_like(coeff)
    expected[0] = moments.sum(0).conj()
    np.testing.assert_allclose(grad.numpy(), expected, atol=1e-11)
    np.testing.assert_allclose(
        measure(states[0], weights).numpy(), project(coeff @ moments[0]), atol=1e-11
    )


def test_density_guards(jittorb):
    plan = PauliSum(CODES, None)
    with pytest.raises(TypeError, match="complex"):
        plan.measure_dm(jt.ones((4, 4)))
    wrong = jt.ones((2, 2), dtype="complex64")
    with pytest.raises(ValueError, match="density matrix"):
        plan.moments_dm(wrong)
    with pytest.raises(ValueError, match="15 qubits"):
        PauliSum(np.zeros((1, 16), dtype=int), None).measure_dm(wrong)
