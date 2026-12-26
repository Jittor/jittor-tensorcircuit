"""Opt-in first-order differentiation with limited graph retention."""

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc


def test_memory_efficient_vqe_matches_eager_updates(jittorb, jittor_device):
    def energy(theta):
        c = tc.Circuit(2)
        c.h(0)
        c.h(1)
        c.rzz(0, 1, theta=theta[0])
        c.rx(0, theta=theta[1])
        return -jittorb.real(c.expectation_ps(z=[0, 1]) + c.expectation_ps(x=[0]))

    def descend(step):
        theta = jittorb.convert_to_tensor(np.array([0.4, -0.3], np.float32))
        history = []
        for _ in range(4):
            value, gradient = step(theta)
            jt.sync([value, gradient], device_sync=True, weak_sync=False)
            for output in (value, gradient):
                assert jittorb.device(output) == (
                    "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
                )
            theta = theta - 0.1 * jittorb.stop_gradient(gradient)
            history.append([value.item(), *jittorb.numpy(gradient)])
        return np.asarray(history)

    reference = descend(jittorb.value_and_grad(energy))
    actual = descend(jittorb.value_and_grad(energy, memory_efficient=True))
    assert reference[0, 0] != reference[-1, 0]
    np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-6)


def test_memory_efficient_aliases_aux_and_derivative_boundary(jittorb):
    x = jittorb.convert_to_tensor(np.float32(2)).stop_grad()
    other = jittorb.convert_to_tensor(np.float32(3))

    def loss(tree, shared, *, scale):
        value = tree["x"] ** 2 + scale * tree["y"][0] + 4 * shared
        return value, {"meta": ("ok", None), "alias": other}

    step = jittorb.value_and_grad(
        loss, argnums=(-1, 0), has_aux=True, memory_efficient=True
    )
    (value, aux), (shared, tree) = step({"x": x, "y": [x]}, x, scale=7)
    assert x.is_stop_grad()
    assert aux["meta"] == ("ok", None)
    outputs = (value, aux["alias"], shared, tree["x"], tree["y"][0])
    np.testing.assert_allclose([v.item() for v in outputs], [26, 3, 4, 4, 7])
    for v in outputs:
        with pytest.raises(RuntimeError, match="first-order-only"):
            jt.grad(v + other, other)
    # Guarding an auxiliary tensor must not mutate its caller-owned alias.
    assert jt.grad(other**2, other).item() == 6
    assert jittorb.grad(jittorb.grad(lambda t: t**3))(other).item() == 18


def test_memory_efficient_grad_scopes_flush_and_releases_graph(jittorb, monkeypatch):
    original = jt.grad
    calls = []

    def grad(loss, targets, retain_graph=True):
        calls.append(retain_graph)
        return original(loss, targets, retain_graph=retain_graph)

    def objective(t, fail=False):
        assert jt.flags.auto_flush_ops == 0
        if fail:
            raise RuntimeError("objective failed")
        return t**2

    monkeypatch.setattr(jt, "grad", grad)
    step = jittorb.grad(objective, memory_efficient=True)
    x = jittorb.convert_to_tensor(np.float32(0.5))
    with jt.flag_scope(auto_flush_ops=77):
        with pytest.raises(RuntimeError, match="objective failed"):
            step(x, fail=True)
        assert jt.flags.auto_flush_ops == 77
        assert step(x).item() == 1
        assert jt.flags.auto_flush_ops == 77
    assert calls == [False]


def test_memory_efficient_grad_rejects_nested_native_vmap(jittorb):
    calls = []

    def objective(t):
        calls.append(1)
        return t**2

    step = jittorb.grad(objective, memory_efficient=True)
    with pytest.raises(NotImplementedError, match="native vmap"):
        jittorb.vmap(step, native=True)(jt.ones((2,)))
    assert not calls


def test_memory_efficient_complex_gradient_and_reusable_input_graph(jittorb):
    with pytest.raises(TypeError, match="memory_efficient"):
        jittorb.grad(lambda p: p, memory_efficient="false")
    x = jittorb.convert_to_tensor(np.array([0.2 + 0.7j, -1.5j], np.complex64))
    y = 2 * x

    def loss(z):
        return jittorb.sum(jittorb.real(jittorb.conj(z) * z))

    before = loss(y)
    step = jittorb.grad(loss, memory_efficient=True)
    for _ in range(2):
        np.testing.assert_allclose(jittorb.numpy(step(y)), 2 * jittorb.numpy(y))
    np.testing.assert_allclose(jittorb.numpy(jt.grad(before, x)), 8 * jittorb.numpy(x))
