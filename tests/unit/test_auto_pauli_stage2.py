"""Automatic Pauli sums and stacks on density matrices and native vmap levels."""

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc

import jittor_tensorcircuit as jtc
from jittor_tensorcircuit import _auto_pauli
from jittor_tensorcircuit._native_vmap import unwrap_batched
from jittor_tensorcircuit._quantum import PauliSum


WEIGHTS = (0.7, -0.3, 0.5, 0.2)


def circuit(cls, x):
    c = cls(2)
    c.rx(0, theta=x[0])
    c.ry(1, theta=x[1])
    c.cnot(0, 1)
    return c


def terms(c, w):
    return [
        c.expectation_ps(x=[1]) * w[0],
        c.expectation_ps(y=[0]) * w[1],
        c.expectation_ps(z=[0, 1]) * w[2],
        c.expectation_ps(ps=[2, 1]) * w[3],
    ]


def monitor(monkeypatch, cls):
    """Check the fused path actually ran, including under nested transforms."""
    calls = []
    name = "measure_dm" if cls is tc.DMCircuit else "measure"
    measure = getattr(PauliSum, name)
    stack = _auto_pauli.stack_measurements

    def record(plan, state, weights=None, **kwargs):
        if plan.count == len(WEIGHTS):
            kind = "dynamic" if weights is not None else "fixed"
            calls.append((kind, len(unwrap_batched(state)[1])))
            if kwargs.get("real_only"):
                calls.append(("real", len(unwrap_batched(state)[1])))
        return measure(plan, state, weights, **kwargs)

    def record_stack(items):
        result = stack(items)
        if result is not None and len(items) == len(WEIGHTS):
            calls.append(("stack", len(unwrap_batched(result)[1])))
        return result

    monkeypatch.setattr(PauliSum, name, record)
    monkeypatch.setattr(_auto_pauli, "stack_measurements", record_stack)
    return calls


def snapshot(*tensors):
    jt.sync(list(tensors), device_sync=True, weak_sync=False)
    return [t.numpy().copy() for t in tensors]


def gradients(result):
    value, (dx, dw) = result
    return snapshot(value, dx, dw)


def check(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a.shape == b.shape and a.dtype == b.dtype
        np.testing.assert_allclose(a, b, atol=3e-6, rtol=2e-5)


def test_dm_depolarizing_sum_and_stack(jittorb, monkeypatch):
    k = jittorb
    calls = monitor(monkeypatch, tc.DMCircuit)

    def loss(x):
        c = circuit(tc.DMCircuit, x)
        c.depolarizing(0, px=0.03, py=0.07, pz=0.11)
        items = terms(c, WEIGHTS)
        return -k.real(sum(items)), k.stack(items, axis=-1)

    def evaluate():
        (value, moments), dx = k.value_and_grad(loss, has_aux=True)(
            jt.array([0.32, -0.61])
        )
        return snapshot(value, moments, dx)

    with jtc.disable_pauli_fusion():
        expected = evaluate()
    assert not calls
    check(evaluate(), expected)
    assert ("real", 0) in calls
    assert ("fixed", 0) in calls and ("stack", 0) in calls


@pytest.mark.parametrize("complex_weights", [False, True])
@pytest.mark.parametrize("project", [False, True])
def test_dm_dynamic_weights(jittorb, monkeypatch, complex_weights, project):
    calls = monitor(monkeypatch, tc.DMCircuit)
    x = jt.array([0.42, -0.75])
    w = jt.array(list(WEIGHTS))
    if complex_weights:
        w = w + 1j * jt.array([0.1, -0.4, 0.3, 0.6])

    def loss(x, w):
        c = circuit(tc.DMCircuit, x)
        items = terms(c, w)
        energy = sum(items)
        loss_value = (
            jittorb.real(energy) if project else (jt.conj(energy) * energy).real
        )
        return loss_value, (energy, jittorb.stack(items))

    def evaluate():
        (value, (energy, moments)), (dx, dw) = jittorb.value_and_grad(
            loss, argnums=(0, 1), has_aux=True
        )(x, w)
        return snapshot(value, energy, moments, dx, dw)

    with jtc.disable_pauli_fusion():
        expected = evaluate()
    check(evaluate(), expected)
    if project:
        assert ("real", 0) in calls
    assert ("dynamic", 0) in calls and ("stack", 0) in calls


@pytest.mark.parametrize("cls", [tc.Circuit, tc.DMCircuit])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("shared", [False, True])
def test_native_weighted_vvag(jittorb, monkeypatch, cls, batch, shared):
    k = jittorb
    calls = monitor(monkeypatch, cls)
    rng = np.random.default_rng(42)
    x = jt.array(rng.normal(size=(batch, 2)).astype(np.float32))
    w = jt.array(rng.normal(size=(4,) if shared else (batch, 4)).astype(np.float32))

    def loss(x, w):
        c = circuit(cls, x)
        items = terms(c, w)
        energy = sum(k.real(t) for t in items)
        return -energy, k.stack(items, axis=-1)

    def evaluate(native):
        (value, moments), (dx, dw) = k.vvag(
            loss,
            argnums=(0, 1),
            vectorized_argnums=0 if shared else (0, 1),
            native=native,
            has_aux=True,
        )(x, w)
        return snapshot(value, moments, dx, dw)

    with jtc.disable_pauli_fusion():
        reference = evaluate(False)
        unfused = evaluate(True)
    assert not calls
    actual = evaluate(True)
    assert ("dynamic", 1) in calls and ("stack", 1) in calls
    check(actual, reference)
    check(actual, unfused)


@pytest.mark.parametrize("cls", [tc.Circuit, tc.DMCircuit])
def test_nested_native_vmap(jittorb, monkeypatch, cls):
    k = jittorb
    calls = monitor(monkeypatch, cls)
    x = jt.array(np.linspace(-0.7, 0.9, 12, dtype=np.float32).reshape(2, 3, 2))

    def measure(x):
        c = circuit(cls, x)
        items = terms(c, WEIGHTS)
        return -k.real(sum(items)), k.stack(items)

    def evaluate(native):
        mapped = k.vmap(k.vmap(measure, native=native), native=native)
        return snapshot(*mapped(x))

    with jtc.disable_pauli_fusion():
        expected = evaluate(False)
    check(evaluate(True), expected)
    assert ("fixed", 2) in calls and ("stack", 2) in calls


@pytest.mark.parametrize(
    "cls,mapped", [(tc.DMCircuit, False), (tc.Circuit, True), (tc.DMCircuit, True)]
)
def test_capture_replay(jittorb, jittor_device, monkeypatch, cls, mapped):
    k = jittorb
    calls = monitor(monkeypatch, cls)

    def loss(x, w):
        c = circuit(cls, x)
        return -k.real(sum(terms(c, w)))

    if mapped:
        fn = k.vvag(loss, argnums=(0, 1), vectorized_argnums=(0, 1), native=True)
    else:
        fn = k.value_and_grad(loss, argnums=(0, 1))
    step = k.capture_step(fn, record=jittor_device == "cuda")
    rng = np.random.default_rng(12)
    batch = (4,) if mapped else ()
    try:
        for _ in range(7):
            x = jt.array(rng.normal(size=batch + (2,)).astype(np.float32))
            w = jt.array(rng.normal(size=batch + (4,)).astype(np.float32))
            with jtc.disable_pauli_fusion():
                expected = gradients(fn(x, w))
            check(gradients(step(x, w)), expected)
        assert ("dynamic", int(mapped)) in calls
        if cls is tc.DMCircuit:
            assert ("real", int(mapped)) in calls
        assert step.stats["replayed"] >= 5
    finally:
        step.invalidate()
