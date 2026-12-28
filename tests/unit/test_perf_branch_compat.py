"""Compatibility and numerical regression checks for the GPU performance branch."""

from functools import partial
from types import SimpleNamespace

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc
import tensornetwork as tn
from tensornetwork import network_components as nc

import jittor_tensorcircuit as jtc
from jittor_tensorcircuit import _quantum as quantum
from jittor_tensorcircuit._auto_pauli import _Measurement
from jittor_tensorcircuit._contraction import _tensordot_plan
from jittor_tensorcircuit._linalg import _RegularizedQR, _replay_qr
from jittor_tensorcircuit._native_vmap import (
    clone_batched_gradient_target,
    clone_gradient_target,
)
from jittor_tensorcircuit.backend import JittorBackend


def test_legacy_grad_and_clone_alias(jittorb):
    class Legacy(JittorBackend):
        def value_and_grad(self, f, argnums=0, has_aux=False):
            return super().value_and_grad(f, argnums, has_aux)

    k = Legacy()
    assert clone_batched_gradient_target is clone_gradient_target
    assert k.grad(lambda x: (x * x).sum())(jt.array([3.0])).item() == 6
    with pytest.raises(TypeError, match="memory_efficient"):
        k.grad(lambda x: x, memory_efficient="no")


def test_trace_exports_and_order(jittorb, monkeypatch):
    patched = nc.flatten_edges_between
    jtc.enable()
    jtc.enable()
    assert patched is nc.flatten_edges_between is tn.flatten_edges_between
    assert patched._jittor_trace_order
    data = np.arange(36, dtype=np.float32).reshape(2, 3, 2, 3)

    def traces(backend):
        node = tn.Node(
            data.copy() if backend == "numpy" else jt.array(data), backend=backend
        )
        e2 = node[1] ^ node[3]
        e1 = node[0] ^ node[2]
        return node, e1, e2

    for _ in range(3):
        node, _, _ = traces("jittor")
        tn.flatten_edges_between(node, node)
        np.testing.assert_array_equal(node.tensor.numpy(), data.reshape(6, 6))
    node, e1, e2 = traces("jittor")
    tn.flatten_edges([e2, e1])
    np.testing.assert_array_equal(
        node.tensor.numpy(), data.transpose(1, 0, 3, 2).reshape(6, 6)
    )
    node, e1, e2 = traces("numpy")
    # Supply a known iteration order to the original backend.
    monkeypatch.setattr(nc, "get_shared_edges", lambda a, b: [e2, e1])
    tn.flatten_edges_between(node, node)
    np.testing.assert_array_equal(node.tensor, data.transpose(1, 0, 3, 2).reshape(6, 6))


@pytest.mark.parametrize("kind", ["list", "np32", "np64", "jt32", "jt64"])
def test_sampling_inputs_and_stream(jittorb, kind):
    k = jittorb
    dtype = "float64" if kind.endswith("64") else "float32"
    p = [0.25, 0.75]
    if kind != "list":
        p = np.asarray(p, dtype=dtype)
    if kind.startswith("jt"):
        p = k.convert_to_tensor(p)
    g = k.set_random_state(43, get_only=True)
    ref = k.set_random_state(43, get_only=True)
    sample = k.probability_sample(17, p, g=g)
    status = k.stateful_randu(ref, (17,), dtype=dtype)
    np.testing.assert_array_equal(sample.numpy(), status.numpy() < 0.75)
    np.testing.assert_array_equal(
        k.stateful_randu(g, (9,)).numpy(), k.stateful_randu(ref, (9,)).numpy()
    )
    u = np.array([0.1, 0.8, 0.5, 0.9], np.float32)
    for s in (u, np.stack([u, 1 - u], axis=1)):
        np.testing.assert_array_equal(
            k.probability_sample(4, p, status=jt.array(s)).numpy(), u < 0.75
        )


@pytest.mark.parametrize("two_columns", [False, True])
def test_status_replay(jittorb, jittor_device, two_columns):
    k = jittorb
    step = k.capture_step(
        lambda p, s: k.probability_sample(4, p, status=s),
        record=jittor_device == "cuda",
    )
    try:
        for i in range(7):
            u = np.roll(np.array([0.1, 0.8, 0.5, 0.9], np.float32), i)
            s = np.stack([u, 1 - u], axis=1) if two_columns else u
            actual = step(jt.array([0.25, 0.75]), jt.array(s))
            np.testing.assert_array_equal(actual.numpy(), u < 0.75)
        assert step.stats["replayed"] >= 3
    finally:
        step.invalidate()


def _z(theta):
    c = tc.Circuit(1)
    c.ry(0, theta=theta)
    return c, c.expectation_ps(z=[0])


def test_measurement_interop(jittorb, jittor_device):
    k = jittorb
    theta = k.convert_to_tensor(np.float32(0.4))
    c, m = _z(theta)
    assert isinstance(m, _Measurement)
    assert tc.interfaces.which_backend(m) is k
    c.rx(0, theta=k.real(m))
    np.testing.assert_allclose(
        c.expectation_ps(z=[0]).item(), np.cos(0.4) * np.cos(np.cos(0.4)), atol=2e-6
    )
    m.sync()
    assert k.device(m) == ("gpu:0" if jittor_device in ("cuda", "acl") else "cpu")
    assert k.stop_gradient(m).is_stop_grad()
    assert k.to_dlpack(m.contiguous()) is not None
    np.testing.assert_allclose(k.numpy(m), np.cos(0.4), atol=1e-6)
    with jtc.disable_pauli_fusion():
        _, m = _z(theta)
        m_real = k.real(m)
        assert jt.grad(m_real + m_real, m_real).item() == 2
        assert jt.grad(k.real(m + m), m).item() == 2


def test_measurement_transforms(jittorb, jittor_device):
    k = jittorb

    def loss(t):
        c, m = _z(t)
        return k.real(m)

    x = k.convert_to_tensor(np.float32(0.4))
    value, grad, hvp = k.linearize_grad(loss, x)
    np.testing.assert_allclose(
        [value.item(), grad.item(), hvp(jt.ones_like(x)).item()],
        [np.cos(0.4), -np.sin(0.4), -np.cos(0.4)],
        atol=2e-6,
    )
    vg = k.value_and_grad(loss)
    step = k.capture_step(vg, record=jittor_device == "cuda")
    try:
        for t in np.linspace(0.1, 0.7, 7):
            v, g = step(k.convert_to_tensor(np.float32(t)))
            np.testing.assert_allclose(
                [v.item(), g.item()], [np.cos(t), -np.sin(t)], atol=2e-6
            )
        assert step.stats["replayed"] >= 3
    finally:
        step.invalidate()
    _, g = vg(x)
    opt = k.optimizer(partial(jt.optim.SGD, lr=0.1))
    opt.update([g], [x])
    np.testing.assert_allclose(x.item(), 0.4 + 0.1 * np.sin(0.4), atol=1e-6)


def test_wide_ratio_cancellation(jittorb):
    def energy(c):
        return ((2**25) * c.expectation_ps(z=[0]) + c.expectation_ps(x=[0])).real

    def evaluate():
        psi = jittorb.convert_to_tensor(np.ones(2, np.complex64))
        assert energy(tc.Circuit(1, inputs=psi)).item() == 2.0
        x = jt.array([0.37])
        c = tc.Circuit(1)
        c.ry(0, theta=x[0])
        return jt.grad(energy(c), x).item()

    with jtc.disable_pauli_fusion():
        ref = evaluate()
    np.testing.assert_allclose(evaluate(), ref, rtol=2e-6)


@pytest.mark.parametrize("op", ["add", "sub", "real", 2.0, 1 + 1j, 0.0, np.nan, True])
def test_measurement_scalar_arithmetic(jittorb, op):
    def evaluate():
        c, m = _z(jt.array([0.32])[0])
        if op == "add":
            y = 0j + m
        elif op == "sub":
            y = 0j - m
        elif op == "real":
            y = 0j + m.real
            assert not isinstance(y, _Measurement)
        else:
            y = m / op
        assert "complex" in str(y.dtype)
        return y.item()

    try:
        with jtc.disable_pauli_fusion():
            ref = evaluate()
    except (ZeroDivisionError, TypeError, RuntimeError) as exc:
        if op != 0.0 and op is not True:
            raise
        with pytest.raises(type(exc)):
            evaluate()
    else:
        np.testing.assert_allclose(evaluate(), ref, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize("divisor", [2.0, 1 + 1j, np.float32(2), np.complex64(1 + 1j)])
def test_dynamic_quotient_gradients(jittorb, divisor):
    def evaluate():
        t = jt.array([0.37])
        w = jittorb.convert_to_tensor(np.float32(0.6))
        c, m = _z(t[0])
        y = (w * m) / divisor + c.expectation_ps(x=[0])
        dt, dw = jt.grad(y.real + y.imag, [t, w])
        return y.item(), dt.item(), dw.item()

    with jtc.disable_pauli_fusion():
        ref = evaluate()
    np.testing.assert_allclose(evaluate(), ref, atol=2e-6)


def test_kernel_bounds_before_codegen(jittorb, monkeypatch):
    limit = (1 << 31) - 1
    quantum._check_kernel_bounds(1, limit, grid_blocks=limit)
    monkeypatch.setattr(jt, "code", lambda *a, **kw: pytest.fail("unexpected kernel"))
    with pytest.raises(ValueError, match="state length"):
        quantum._check_kernel_bounds(2, 1 << 30)
    with pytest.raises(ValueError, match="grid"):
        quantum._check_kernel_bounds(1, 1, grid_blocks=limit + 1)
    with pytest.raises(ValueError, match="state length"):
        quantum._FixedPauliExpectation(None).execute(
            SimpleNamespace(shape=(2, 1 << 30))
        )
    with pytest.raises(ValueError, match="grid"):
        quantum._PauliOverlaps(SimpleNamespace(count=1 << 16)).execute(
            SimpleNamespace(shape=(1 << 15, 2))
        )


_PAULI = [
    np.eye(2),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
]
_MIXED = [[3, 3], [3, 0], [0, 0], [1, 0], [0, 2], [1, 1], [2, 2], [2, 3]]


def _dense(rows):
    return np.stack([np.kron(_PAULI[i], _PAULI[j]) for i, j in rows])


def _states(dtype):
    rng = np.random.default_rng(47)
    return ((rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))) / 3).astype(
        dtype
    )


@pytest.fixture(params=["complex64", "complex128"])
def precision(jittorb, request):
    tc.set_dtype(request.param)
    return request.param, 2e-5 if request.param == "complex64" else 2e-12


@pytest.mark.parametrize(
    "rows",
    [_MIXED[:2] + [[0, 3]], _MIXED[5:7] + [[3, 3]], _MIXED],
    ids=["diagonal", "heisenberg", "mixed"],
)
def test_fixed_dense_forward(jittorb, precision, rows, monkeypatch):
    dtype, tol = precision
    x = _states(dtype)[0, 0]
    w = np.linspace(-0.7, 0.8, len(rows))
    h = np.einsum("t,tij->ij", w, _dense(rows))
    monkeypatch.setattr(
        quantum._PauliProduct,
        "execute",
        lambda *args: pytest.fail("forward formed H psi"),
    )
    e = jittorb.pauli_expectation(rows, w)(jittorb.convert_to_tensor(x))
    np.testing.assert_allclose(e.item(), np.vdot(x, h @ x), rtol=tol, atol=tol)


def test_fixed_nonlinear_third_derivative(jittorb, precision):
    dtype, tol = precision
    k = jittorb
    x, v = _states(dtype)[0, :2]
    psi, d = map(k.convert_to_tensor, (x, v))
    w = np.linspace(0.8, -0.4, len(_MIXED))
    h = np.einsum("t,tij->ij", w, _dense(_MIXED))
    measure = k.pauli_expectation(_MIXED, w)

    def loss(z):
        return measure(z) ** 2

    def project(g):
        return (jt.conj(d) * g).real.sum()

    e = np.vdot(x, h @ x).real
    de = 2 * np.vdot(v, h @ x).real
    dde = 2 * np.vdot(v, h @ v).real
    y = loss(psi)
    g = jt.grad(y, psi, retain_graph=True)
    again = jt.grad(y, psi, retain_graph=True)
    second = jt.grad(project(g), psi, retain_graph=True)
    third = jt.grad(project(second), psi)
    value, grad, hvp = k.linearize_grad(loss, psi)
    for a, b in [
        (value, e**2),
        (g, 4 * e * (h @ x)),
        (again, 4 * e * (h @ x)),
        (grad, 4 * e * (h @ x)),
        (hvp(d), 4 * (de * (h @ x) + e * (h @ v))),
        (third, 4 * (dde * (h @ x) + 2 * de * (h @ v))),
    ]:
        np.testing.assert_allclose(a.numpy(), b, atol=tol, rtol=tol)


@pytest.mark.parametrize("weights", [[1.0 + 0j], np.array([1.0, -0.5], np.complex64)])
def test_complex_host_fixed_native(jittorb, precision, weights, monkeypatch):
    dtype, tol = precision
    k = jittorb
    rows = _MIXED[: len(weights)]
    h = np.einsum("t,tij->ij", weights, _dense(rows))
    monkeypatch.setattr(
        quantum, "_PauliOverlaps", lambda *args: pytest.fail("lost fixed path")
    )
    measure = k.pauli_expectation(rows, weights)
    x = _states(dtype)
    states = k.convert_to_tensor(x)
    ref = np.einsum("...i,ij,...j->...", x.conj(), h, x)
    mapped = k.vmap(measure, native=True)
    for actual, expected in [
        (measure(states[0, 0]), ref[0, 0]),
        (mapped(states[0]), ref[0]),
        (k.vmap(mapped, native=True)(states), ref),
    ]:
        assert str(actual.dtype) == dtype
        np.testing.assert_allclose(actual.numpy(), expected, atol=tol, rtol=tol)

    def loss(z):
        return k.real(measure(z))

    _, _, hv = k.linearize_grad(loss, states[0, 0])
    np.testing.assert_allclose(
        hv(states[0, 1]).numpy(), 2 * h @ x[0, 1], atol=tol, rtol=tol
    )
    for batch, f, expected in [
        (x[0], loss, ref[0]),
        (x, lambda z: k.sum(mapped(z).real), ref.sum(axis=1)),
    ]:
        values, grad = k.vvag(f, native=True)(k.convert_to_tensor(batch))
        np.testing.assert_allclose(values.numpy(), expected, atol=tol, rtol=tol)
        np.testing.assert_allclose(grad.numpy(), 2 * batch @ h.T, atol=tol, rtol=tol)


def test_fixed_capture_grad(jittorb, jittor_device):
    k = jittorb
    w = np.linspace(0.7, -0.8, len(_MIXED))
    h = np.einsum("t,tij->ij", w, _dense(_MIXED))
    measure = k.pauli_expectation(_MIXED, w)
    step = k.capture_step(k.value_and_grad(measure), record=jittor_device == "cuda")
    try:
        for i in range(8):
            x = _states("complex64")[0, 0] * (1 + i / 8)
            value, g = step(k.convert_to_tensor(x))
            jt.sync([value, g], device_sync=True, weak_sync=False)
            np.testing.assert_allclose(value.item(), np.vdot(x, h @ x), atol=2e-5)
            np.testing.assert_allclose(g.numpy(), 2 * h @ x, atol=2e-5)
        assert step.stats["replayed"] >= 3
        if jittor_device == "cuda":
            assert step.stats["graph"] >= 3, step.refused
    finally:
        step.invalidate()


@pytest.mark.parametrize("mode", ["moments", "real", "complex"])
def test_diagonal_overlaps_and_mixed_hvp(jittorb, precision, mode):
    dtype, tol = precision
    k = jittorb
    x, v = _states(dtype)[0, :2]
    matrices = _dense(_MIXED)
    moments = np.einsum("i,tij,j->t", x.conj(), matrices, x).real
    dm = 2 * np.einsum("i,tij,j->t", v.conj(), matrices, x).real
    plan = quantum.PauliSum(np.asarray(_MIXED), None)
    measure = k.pauli_expectation(_MIXED)
    w = np.linspace(0.2, 1.0, len(_MIXED)).astype(x.real.dtype)
    dw = w[::-1].copy()
    if mode == "complex":
        w, dw = w + 1j * dw, dw - 1j * w
    psi, weights = map(k.convert_to_tensor, (x, w))

    def evaluate(z, a):
        if mode == "moments":
            return (plan.moments(z) * a).sum()
        return measure(z, a)

    if mode == "moments":
        np.testing.assert_allclose(
            plan.moments(psi).numpy(), moments, atol=tol, rtol=tol
        )
    np.testing.assert_allclose(
        evaluate(psi, weights).item(), w @ moments, atol=tol, rtol=tol
    )

    def loss(pair):
        y = evaluate(*pair)
        return y.real + y.imag if mode == "complex" else y

    _, (gx, gw), hv = k.linearize_grad(loss, (psi, weights))
    hx, hw = hv(tuple(map(k.convert_to_tensor, (v, dw))))

    def matrix(a):
        return np.einsum("t,tij->ij", a.real + a.imag, matrices)

    factor = 1 + 1j if mode == "complex" else 1
    for a, b in [
        (gx, 2 * matrix(w) @ x),
        (gw, factor * moments),
        (hx, 2 * (matrix(w) @ v + matrix(dw) @ x)),
        (hw, factor * dm),
    ]:
        np.testing.assert_allclose(a.numpy(), b, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "options, expected",
    [({}, True), ({"regularize_qr": True}, True), ({"regularize_qr": False}, False)],
)
def test_qr_regularization_is_scoped_to_capture(jittorb, options, expected):
    def trace(x):
        assert _replay_qr.get() is expected
        return x + 1

    assert not _replay_qr.get()
    step = jittorb.capture_step(trace, record=False, **options)
    try:
        assert step(jt.array([1.0])).item() == 2
        assert not _replay_qr.get()
    finally:
        step.invalidate()


@pytest.mark.parametrize("shape", [(2, 3), (3, 4), (3, 2), (4, 3)])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("regularize_qr", [False, True])
def test_qr_backward_outside_forward_context(jittorb, shape, dtype, regularize_qr):
    rng = np.random.default_rng(30)
    data = rng.normal(size=shape).astype(dtype)
    if dtype == "complex128":
        data += 1j * rng.normal(size=shape)

    def loss(q, r):
        return jittorb.real(0.3 * q.sum() + 0.7 * r.sum())

    def gradient(qr, replay):
        x = jittorb.convert_to_tensor(data.copy())
        token = _replay_qr.set(replay)
        try:
            q, r = qr(x)
        finally:
            _replay_qr.reset(token)
        result = jt.grad(loss(q, r), x)
        assert not _replay_qr.get()
        return result.numpy().copy()

    expected = gradient(jt.linalg.qr, False)
    for qr in (jittorb.qr, _RegularizedQR.apply):
        np.testing.assert_allclose(
            gradient(qr, regularize_qr), expected, atol=2e-10, rtol=2e-10
        )


def test_chunked_native_var_tree_shared_aux(jittorb):
    k = jittorb
    x = k.convert_to_tensor(np.arange(10, dtype=np.float32).reshape(5, 2) / 8)
    tree = {"a": x + 0.25, "b": [x - 0.5]}
    shared = jt.array([0.25, 0.5])

    def loss(row, params, w):
        y = row * w + params["a"] * params["b"][0]
        return k.sum(y**2), {"output": y}

    def run(size):
        f = k.vvag(
            loss,
            argnums=(0, 1, 2),
            vectorized_argnums=(0, 1),
            has_aux=True,
            native=True,
            chunk_size=size,
        )
        (values, aux), (dx, dtree, dw) = f(x, tree, shared)
        return values, aux["output"], dx, dtree["a"], dtree["b"][0], dw

    expected = run(None)
    actual = run(2)
    for a, b in zip(actual, expected):
        assert tuple(a.shape) == tuple(b.shape)
        np.testing.assert_allclose(a.numpy(), b.numpy(), atol=2e-6, rtol=2e-6)


def test_flat_cached_plans(jittorb):
    ordinary = _tensordot_plan((2, 3), (3, 17), (1,), (0,))
    grouped = _tensordot_plan((2,) * 4, (2,) * 8, (1, 2, 3), (4, 1, 6))
    for plan in (ordinary, grouped):
        assert len(plan) == 9
        assert all(type(part) is tuple for part in plan)
        assert all(type(value) is int for part in plan for value in part)
    assert ordinary[2:6] == ((),) * 4
    assert grouped[2:4] == ((), ())
    assert len(grouped[4]) == len(grouped[5]) == 12
