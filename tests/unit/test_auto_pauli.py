"""Legacy TensorCircuit expressions must fuse without changing the AD contract."""

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc
import jittor_tensorcircuit as jtc


def circuit(x):
    c = tc.Circuit(2)
    c.rx(0, theta=x[0])
    c.ry(1, theta=x[1])
    c.cnot(0, 1)
    return c


def values(*xs):
    jt.sync(list(xs), device_sync=True, weak_sync=False)
    return [x.numpy().copy() for x in xs]


def monitor(monkeypatch):
    from jittor_tensorcircuit._quantum import PauliSum

    calls = []
    original = PauliSum.measure

    def measure(self, psi, weights=None):
        calls.append((self.count, weights is None and self.fixed is not None))
        return original(self, psi, weights)

    monkeypatch.setattr(PauliSum, "measure", measure)
    return calls


def test_original_syntax_and_state_boundaries(jittorb, monkeypatch):
    calls = monitor(monkeypatch)
    c = circuit(jt.array([0.31, -0.52]))
    a = c.expectation_ps(x=[0], y=[1])
    b = c.expectation_ps(z=[0, 1])
    y = sum([a, -0.25 * b]) - c.expectation_ps(ps=np.array([0, 1])) * 0.5
    assert isinstance(y, jt.Var) and str(y.dtype) == "complex64"
    assert tc.interfaces.which_backend(y) is jittorb
    assert (3, True) in calls
    with jtc.disable_pauli_fusion():
        ref = (
            c.expectation_ps(ps=[1, 2])
            - 0.25 * c.expectation_ps(z=[0, 1])
            - 0.5 * c.expectation_ps(x=[1])
        )
    np.testing.assert_allclose(*values(y, ref), atol=1e-6)
    calls.clear()
    c.x(0)
    z = c.expectation_ps(z=[0, 1])
    np.testing.assert_allclose((b + z).item(), 0, atol=1e-6)
    np.testing.assert_allclose((z * z).item(), b.item() ** 2, atol=1e-6)
    c.expectation_ps(x=[0], reuse=False) + z
    c.expectation_ps(x=[0], enable_lightcone=True) + z
    assert all(n == 1 for n, _ in calls)


def test_real_accumulation(jittorb, monkeypatch):
    calls = monitor(monkeypatch)
    c = circuit(jt.array([0.24, 0.1]))
    total = 0.0
    total -= jittorb.real(c.expectation_ps(z=[0]))
    alias = total
    total += c.expectation_ps(z=[0, 1]).real
    total -= 0.5 * c.expectation_ps(x=[1]).real
    assert alias is total
    assert (3, True) in calls
    with jtc.disable_pauli_fusion():
        ref = (
            -c.expectation_ps(z=[0])
            + c.expectation_ps(z=[0, 1])
            - 0.5 * c.expectation_ps(x=[1])
        ).real
    np.testing.assert_allclose(*values(total, ref), atol=1e-6)


def test_stacked_moments_and_gradients(jittorb, monkeypatch):
    from jittor_tensorcircuit import _quantum

    seen = []
    original = _quantum._PauliOverlaps.execute

    def record(self, left, right=None):
        if right is None:  # The mixed derivative also needs a two-state overlap.
            seen.append(self.plan.count)
        return original(self, left, right)

    monkeypatch.setattr(_quantum._PauliOverlaps, "execute", record)
    x = jt.array([0.35, -0.67])
    w = jt.array([0.12, -0.43, 0.8])

    def evaluate():
        c = circuit(x)
        rows = [[1, 2], [3, 3], [0, 1]]
        terms = [w[i] * c.expectation_ps(ps=row) for i, row in enumerate(rows)]
        y = jittorb.stack(terms, axis=-1)
        dx, dw = jt.grad(jittorb.sum(y.real**2), [x, w], retain_graph=True)
        return values(y, dx, dw, jt.grad(dx.sum(), w))

    with jtc.disable_pauli_fusion():
        ref = evaluate()
    for actual, expected in zip(evaluate(), ref):
        np.testing.assert_allclose(actual, expected, atol=2e-6)
    assert seen == [3]


def energy(x, w):
    c = circuit(x)
    rows = [[1, 2], [3, 3], [0, 1], [1, 2]]
    return sum(w[i] * c.expectation_ps(ps=row) for i, row in enumerate(rows))


@pytest.mark.parametrize("complex_weights", [False, True])
def test_legacy_sum_higher_grad(jittorb, monkeypatch, complex_weights):
    calls = monitor(monkeypatch)
    tc.set_dtype("complex128")
    x = jittorb.convert_to_tensor(np.array([0.42, -0.75]))
    w = np.array([0.8, -0.14, 0.3, 0.12])
    w = jittorb.convert_to_tensor(w + 1j * w[::-1] if complex_weights else w)

    def derivatives():
        def loss(pair):
            y = energy(*pair)
            return (jt.conj(y) * y).real

        v, grad, hvp = jittorb.linearize_grad(loss, (x, w))
        a, b = hvp((x, w * 0)), hvp((x * 0, w))
        third = jt.grad(b[0].sum(), x, retain_graph=True)
        again = jt.grad(v, w, retain_graph=True)
        return values(v, *grad, *a, *b, third, again)

    with jtc.disable_pauli_fusion():
        ref = derivatives()
    assert not calls
    result = derivatives()
    assert (4, False) in calls
    for actual, expected in zip(result, ref):
        np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=2e-10)


def test_mixed_coefficients_and_mutation(jittorb, monkeypatch):
    calls = monitor(monkeypatch)
    x = jt.array([0.31, -0.52])
    c = circuit(x)
    w = jt.array(0.7)
    a = c.expectation_ps(z=[0, 1])
    b = c.expectation_ps(ps=[0, 1])
    term = a * w
    w.assign(jt.array(2.0))
    total = (0.5 + 0.2j) * b + term - a
    assert (3, False) in calls
    with jtc.disable_pauli_fusion():
        ref = (0.5 + 0.2j) * c.expectation_ps(x=[1]) - 0.3 * c.expectation_ps(z=[0, 1])
    np.testing.assert_allclose(*values(total, ref), atol=1e-6)
    calls.clear()
    a.assign(b * 2)
    np.testing.assert_allclose((a + b).item(), 3 * b.item(), atol=1e-6)
    assert not calls


def test_backend_and_grad_boundaries(jittorb, monkeypatch):
    calls = monitor(monkeypatch)
    wrapper = tc.Circuit.expectation_ps
    jtc.enable()
    assert tc.Circuit.expectation_ps is wrapper
    with tc.runtime_backend("numpy"):
        assert tc.Circuit(1).expectation_ps(z=[0]) == 1
    assert not calls
    x = jt.array([0.31, -0.52])
    c = circuit(x)
    a = c.expectation_ps(z=[0])
    with jt.no_grad():
        b = c.expectation_ps(x=[1])
    y = (a + b).real
    actual = jt.grad(y, x, retain_graph=True)
    expected = jt.grad(a.real, x, retain_graph=True)
    np.testing.assert_allclose(*values(actual, expected), atol=1e-6)
    assert all(n == 1 for n, _ in calls)


@pytest.mark.parametrize("complex_weights", [False, True])
def test_legacy_replay(jittorb, jittor_device, monkeypatch, complex_weights):
    calls = monitor(monkeypatch)

    def loss(x, w):
        y = energy(x, w)
        return (jt.conj(y) * y).real if complex_weights else y.real

    fn = jittorb.value_and_grad(loss, argnums=(0, 1))
    step = jittorb.capture_step(fn, record=jittor_device == "cuda")
    try:
        for i in range(7):
            x = jt.array([0.42 + i * 0.02, -0.75])
            w = jt.array([0.8, -0.14, 0.3 + i * 0.1, 0.12])
            if complex_weights:
                w = w + (0.1j * i) * w
            with jtc.disable_pauli_fusion():
                y, g = fn(x, w)
                ref = values(y, *g)
            y, g = step(x, w)
            for actual, expected in zip(values(y, *g), ref):
                np.testing.assert_allclose(actual, expected, atol=2e-6)
        assert (4, False) in calls
        assert step.stats["replayed"] >= 5
        if jittor_device == "cuda":
            assert step.stats["graph"] >= 3
    finally:
        step.invalidate()
