"""Compare fused coefficients and mixed derivatives with independent oracles."""

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc
import jittor_tensorcircuit as jtc


STRINGS = [[2, 0], [3, 3], [1, 2], [0, 1], [2, 0]]


def circuit(theta):
    c = tc.Circuit(2)
    c.rx(0, theta=theta[0])
    c.ry(1, theta=theta[1])
    c.cnot(0, 1)
    return c


@jtc.disable_pauli_fusion()
def explicit(theta, weights):
    c = circuit(theta)
    return sum(weights[i] * c.expectation_ps(ps=row) for i, row in enumerate(STRINGS))


def snapshot(*args):
    jt.sync(list(args), device_sync=True, weak_sync=False)
    return [x.numpy().copy() for x in args]


@pytest.mark.parametrize("complex_weights", [False, True])
def test_mixed_hvp_and_repeated_backward(jittorb, complex_weights):
    k = jittorb
    tc.set_dtype("complex128")
    measure = k.pauli_expectation(STRINGS)
    theta = k.convert_to_tensor(np.array([0.37, -0.82]))
    w = np.array([0.25, -0.5, 0.7, 0.32, -0.1])
    weights = k.convert_to_tensor(w + 1j * w[::-1] if complex_weights else w)

    def derivatives(fused):
        def loss(pair):
            x, a = pair
            y = measure(circuit(x).state(), a) if fused else explicit(x, a)
            return (jt.conj(y) * y).real if complex_weights else k.real(y) ** 2

        value, g, apply = k.linearize_grad(loss, (theta, weights))
        h1 = apply((theta, weights * 0))
        h2 = apply((theta * 0, weights))
        third = jt.grad(h2[0].sum(), theta)
        return snapshot(value, *g, *h1, *h2, third)

    expected = derivatives(False)
    assert np.linalg.norm(expected[4]) > 0.01 and np.linalg.norm(expected[5]) > 0.01
    for actual, ref in zip(derivatives(True), expected):
        np.testing.assert_allclose(actual, ref, atol=2e-10, rtol=2e-10)
    psi = circuit(theta).state()
    y = k.pauli_expectation(STRINGS, weights)(psi)
    loss = k.real(y)
    for _ in range(2):
        g = jt.grad(loss, weights, retain_graph=True)
        np.testing.assert_allclose(
            g.numpy(),
            [circuit(theta).expectation_ps(ps=s).real.item() for s in STRINGS],
            atol=2e-12,
        )


def test_complex_products_batches_and_adjoints(jittorb):
    k = jittorb
    tc.set_dtype("complex128")
    pauli = [
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    ]
    matrices = np.stack([np.kron(pauli[i], pauli[j]) for i, j in STRINGS])
    rng = np.random.default_rng(5)
    x = rng.normal(size=4) + 1j * rng.normal(size=4)
    w = rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))
    psi = k.convert_to_tensor(x.reshape(2, 2))
    weights = k.convert_to_tensor(w)
    h = np.einsum("bt,tij->bij", w, matrices)
    hx = h @ x
    ref = hx @ x.conj()
    measure, apply = k.pauli_expectation(STRINGS), k.pauli_mvp(STRINGS)
    for y in (measure(psi, weights), k.pauli_expectation(STRINGS, w)(psi)):
        np.testing.assert_allclose(y.numpy(), ref, rtol=1e-12, atol=1e-12)
    fixed = k.pauli_mvp(STRINGS, w[0])
    np.testing.assert_allclose(fixed(psi).numpy(), hx[0].reshape(2, 2), atol=1e-12)
    np.testing.assert_allclose(
        k.pauli_expectation(STRINGS, w[0])(psi).item(), ref[0], atol=1e-12
    )
    product = apply(psi, weights)
    loss = (jt.conj(product) * product).real.sum()
    dx, dw = jt.grad(loss, [psi, weights], retain_graph=True)
    out, gx, gw = snapshot(product, dx, dw)
    np.testing.assert_allclose(out, hx.reshape(3, 2, 2), atol=1e-12)
    np.testing.assert_allclose(
        gx.reshape(-1), 2 * np.einsum("bij,bi->j", h.conj(), hx), atol=1e-11
    )
    np.testing.assert_allclose(gw, 2 * hx @ (matrices @ x).conj().T, atol=1e-11)
    # The cross derivative of a linear probe of H(w)x is H(v)†probe.
    probe = k.convert_to_tensor(hx[1].reshape(2, 2))
    _, _, hvp = k.linearize_grad(
        lambda pair: (jt.conj(probe) * apply(*pair)).real.sum(), (psi, weights[0])
    )
    dx, dw = snapshot(*hvp((probe, weights[2])))
    np.testing.assert_allclose(dx.reshape(-1), h[2].conj().T @ hx[1], atol=1e-11)
    np.testing.assert_allclose(dw, (matrices @ hx[1]).conj() @ hx[1], atol=1e-11)


def test_shared_state_batch_and_fixed_fast_path(jittorb, monkeypatch):
    from jittor_tensorcircuit import _quantum

    k = jittorb
    rng = np.random.default_rng(14)
    codes = rng.integers(0, 4, (9, 11))
    data = rng.normal(size=2048) + 1j * rng.normal(size=2048)
    psi = k.convert_to_tensor((data / np.linalg.norm(data)).astype(np.complex64))
    weights = rng.normal(size=(3, 9)).astype(np.float32)
    w = k.convert_to_tensor(weights)
    measure = k.pauli_expectation(codes)
    values = measure(psi, w)
    grad = jt.grad(values.sum(), w)
    actual, g = snapshot(values, grad)

    def fail(*args):
        raise AssertionError("fixed real weights must use the original fast path")

    monkeypatch.setattr(_quantum, "_PauliOverlaps", fail)
    ref = [k.pauli_expectation(codes, row)(psi).item() for row in weights]
    np.testing.assert_allclose(actual, ref, atol=3e-6)
    np.testing.assert_allclose((weights * g).sum(axis=-1), ref, atol=3e-6)


def test_native_vmap_coefficients_and_states(jittorb):
    k = jittorb
    measure = k.pauli_expectation(STRINGS)
    apply = k.pauli_mvp(STRINGS)
    weights = jt.array([[0.1, 0.3, 0.4, -0.2, 0.3], [0.5, 0.7, -0.1, 0.8, 0.9]])
    states = k.convert_to_tensor(np.array([[1, 0, 0, 1j], [1j, 1, 2, 0]], np.complex64))
    for fn in (apply, measure):
        expected = jt.stack([fn(states[i], weights[i]) for i in range(2)])
        actual = k.vmap(fn, vectorized_argnums=(0, 1), native=True)(states, weights)
        np.testing.assert_allclose(*snapshot(actual, expected), atol=2e-6)
    shared = k.vmap(lambda w: measure(states[1], w), native=True)(weights)
    np.testing.assert_allclose(
        *snapshot(shared, measure(states[1], weights)), atol=2e-6
    )
    results = []
    for native in (False, True):
        y, (dx, dw) = k.vvag(
            measure, argnums=(0, 1), vectorized_argnums=(0, 1), native=native
        )(states, weights)
        results.append(snapshot(y, dx, dw))
    for actual, ref in zip(results[1], results[0]):
        np.testing.assert_allclose(actual, ref, atol=2e-6)


def test_replay_trains_detached_coefficients(jittorb, jittor_device):
    k = jittorb
    measure = k.pauli_expectation([[3], [1]])
    psi = k.convert_to_tensor(np.array([1, 0], np.complex64))
    weights = jt.array([1.0, 0.5])
    step = k.capture_step(
        k.value_and_grad(measure, argnums=1), record=jittor_device == "cuda"
    )
    try:
        for _ in range(7):
            _, dw = step(psi, weights)
            weights = k.stop_gradient(weights - 0.1 * dw)
        np.testing.assert_allclose(weights.numpy(), [0.3, 0.5], atol=2e-6)
        assert weights.is_stop_grad()
        assert step.stats["replayed"] >= 5
        if jittor_device == "cuda":
            assert step.stats["graph"] >= 3
    finally:
        step.invalidate()


def test_override_weights_without_changing_fixed_default(jittorb, jittor_device):
    k = jittorb
    measure = k.pauli_expectation([[3], [1]], [1, 0])
    apply = k.pauli_mvp([[3], [1]], [1, 0])
    state = k.convert_to_tensor(np.array([1, 0], np.complex64))

    def loss(x, w):
        return k.imag(measure(x, weights=w)) + k.real(apply(x, w)[1])

    step = k.capture_step(
        k.value_and_grad(loss, argnums=(0, 1)), record=jittor_device == "cuda"
    )
    try:
        for i in range(7):
            w = k.convert_to_tensor(np.array([1j * i, 2 * i + 1j], np.complex64))
            y, (dx, dw) = step(state, w)
            value, gx, gw = snapshot(y, dx, dw)
            np.testing.assert_allclose(value, 3 * i)
            np.testing.assert_allclose(gw, [1j, 1])
            np.testing.assert_allclose(gx, [4 * i - 1j, 2 + 1j * i])
        assert step.stats["replayed"] >= 5
        if jittor_device == "cuda":
            assert step.stats["graph"] >= 3
    finally:
        step.invalidate()
    assert measure(state).item() == 1
    np.testing.assert_allclose(apply(state).numpy(), [1, 0])


@pytest.mark.parametrize("complex_weights", [False, True])
def test_changing_weights_in_graph(jittorb, jittor_device, complex_weights):
    k = jittorb
    measure = k.pauli_expectation(STRINGS)

    def step_fn(x, w):
        def energy(pair):
            p, a = pair
            y = measure(circuit(p).state(), a)
            return (jt.conj(y) * y).real if complex_weights else y

        value, gradients, hvp = k.linearize_grad(energy, (x, w))
        return value, *gradients, *hvp((x, w))

    step = k.capture_step(step_fn, record=jittor_device == "cuda")
    try:
        for i in range(7):
            x = jt.array([0.12 * i, -0.2])
            w = jt.array([0.2, -0.7, 0.3 * i, 0.11, 0.1 * i])
            if complex_weights:
                w = w + 1j * (w + 0.1 * i)
            expected = snapshot(*step_fn(x, w))
            for actual, ref in zip(snapshot(*step(x, w)), expected):
                np.testing.assert_allclose(actual, ref, rtol=3e-5, atol=3e-6)
        assert step.stats["replayed"] >= 5
        if jittor_device == "cuda":
            assert step.stats["graph"] >= 3
    finally:
        step.invalidate()
