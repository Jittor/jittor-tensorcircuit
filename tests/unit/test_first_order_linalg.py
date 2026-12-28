"""Replay VJPs, independently sliced native references, and AD boundaries."""

from contextlib import contextmanager
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest

from jittor_tensorcircuit._linalg import _FirstOrderSVD, _replay_qr


_DTYPES = ["float32", "float64", "complex64", "complex128"]
_SHAPES = [(5, 3), (3, 3), (3, 5)]


@contextmanager
def _replay():
    token = _replay_qr.set(True)
    try:
        yield
    finally:
        _replay_qr.reset(token)


def _random(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=shape)
    if "complex" in dtype:
        x = x + 1j * rng.normal(size=shape)
    return x.astype(dtype)


def _vjp(k, x, factors, active):
    # Independent complex cotangents expose conjugation and phase errors.
    terms = []
    for i in active:
        y = factors[i]
        w = k.convert_to_tensor(_random(tuple(y.shape), str(y.dtype), 103 + i))
        terms.append(k.real(y * k.conj(w)).sum())
    gradient = jt.grad(sum(terms[1:], terms[0]), x)
    assert str(gradient.dtype) == str(x.dtype)
    result = gradient.numpy().copy()
    assert np.all(np.isfinite(result))
    return result


def _compare(actual, expected, dtype):
    tol = 1e-5 if dtype in ("float32", "complex64") else 1e-10
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("factor", ["qr", "rq"])
@pytest.mark.parametrize("active", [(0,), (1,), (0, 1)])
def test_replay_qr_vjp(jittorb, dtype, shape, factor, active):
    # Well-conditioned leading block for both QR and QR of the adjoint.
    data = _random(shape, dtype, 51) * 0.2 + np.eye(*shape, dtype=dtype) * 2
    decompose = getattr(jittorb, factor)
    x = jittorb.convert_to_tensor(data)
    expected = _vjp(jittorb, x, decompose(x), active)
    x = jittorb.convert_to_tensor(data)
    with _replay():
        factors = decompose(x)
    # Backward can occur after the forward replay context exits.
    _compare(_vjp(jittorb, x, factors, active), expected, dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("factor", ["qr", "rq"])
def test_replay_clamps_zero_and_tiny_diagonals(jittorb, dtype, shape, factor):
    data = np.zeros(shape, dtype=dtype)
    np.fill_diagonal(data, [2, 1e-11, 0])
    # A nonnegative diagonal has the same factors after clamping except for
    # the diagonal itself. Its native VJP is the regularized VJP oracle.
    clamped = data.copy()
    np.fill_diagonal(clamped, [2, 1e-8, 1e-8])
    decompose = getattr(jittorb, factor)
    with _replay():
        x = jittorb.convert_to_tensor(data)
        actual = _vjp(jittorb, x, decompose(x), (0, 1))
    y = jittorb.convert_to_tensor(clamped)
    expected = _vjp(jittorb, y, decompose(y), (0, 1))
    _compare(actual, expected, dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("keep", [None, 2])
@pytest.mark.parametrize("active", [(0,), (1,), (2,), (0, 2), (0, 1, 2)])
def test_replay_svd_vjp(jittorb, dtype, shape, keep, active):
    data = _random(shape, dtype, 23)
    x = jittorb.convert_to_tensor(data)
    u, s, vh = jt.linalg.svd(x, full_matrices=False)
    reference = (u[:, :keep], s[:keep], vh[:keep, :])
    expected = _vjp(jittorb, x, reference, active)
    x = jittorb.convert_to_tensor(data)
    with _replay():
        result = jittorb.svd(x, max_singular_values=keep)
    _compare(_vjp(jittorb, x, result, active), expected, dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", _SHAPES)
def test_replay_svd_degenerate_vjp(jittorb, dtype, shape):
    data = np.zeros(shape, dtype=dtype)
    for spectrum in ([2, 2, 0], [1, 1e-13, 0], [1, 1 + 1e-13, 0.5]):
        np.fill_diagonal(data, spectrum)
        x = jittorb.convert_to_tensor(data.copy())
        expected = _vjp(jittorb, x, jt.linalg.svd(x, full_matrices=False), (0, 1, 2))
        x = jittorb.convert_to_tensor(data.copy())
        actual = _vjp(jittorb, x, _FirstOrderSVD.apply(x), (0, 1, 2))
        _compare(actual, expected, dtype)


def test_error_truncation_uses_saved_factors_and_discarded_cotangent(jittorb):
    data = np.diag([4, 2, 0.1]).astype("complex128")
    x = jittorb.convert_to_tensor(data)
    u, s, vh = jt.linalg.svd(x, full_matrices=False)
    reference = u[:, :2], s[:2], vh[:2, :], s[2:]
    expected = _vjp(jittorb, x, reference, (0, 1, 2, 3))
    x = jittorb.convert_to_tensor(data)
    with _replay():
        factors = jittorb.svd(x, max_truncation_error=0.05, relative=True)
    assert tuple(factors[1].shape) == (2,)
    assert tuple(factors[3].shape) == (1,)
    with patch("jittor.linalg.decompositions._svd_reduced", side_effect=AssertionError):
        actual = _vjp(jittorb, x, factors, (0, 1, 2, 3))
    _compare(actual, expected, "complex128")


def test_replay_svd_keeps_native_vmap(jittorb):
    data = _random((2, 4, 3), "float64", 39)
    x = jittorb.convert_to_tensor(data)
    mapped = jittorb.vmap(lambda a: jittorb.svd(a)[1], native=True)
    with _replay(), patch.object(_FirstOrderSVD, "apply", side_effect=AssertionError):
        values = mapped(x)
    np.testing.assert_allclose(values.numpy(), np.linalg.svd(data, compute_uv=False))


@pytest.mark.parametrize("mode", ["no_grad", "stopped"])
def test_capture_forward_svd_skips_custom_vjp(jittorb, mode):
    data = _random((3, 7), "float64", 77)
    x = jittorb.convert_to_tensor(data).start_grad()

    def forward(a):
        if mode == "stopped":
            return jittorb.svd(a.stop_grad())[1]
        with jt.no_grad():
            return jittorb.svd(a)[1]

    step = jittorb.capture_step(forward, record=False)
    try:
        with patch.object(_FirstOrderSVD, "apply", side_effect=AssertionError):
            result = step(x)
        np.testing.assert_allclose(
            result.numpy(), np.linalg.svd(data, compute_uv=False)
        )
    finally:
        step.invalidate()


@pytest.mark.parametrize("dtype", _DTYPES)
def test_wide_svd_right_factor_only(jittorb, dtype):
    data = _random((2, 11), dtype, 42)
    x = jittorb.convert_to_tensor(data)
    expected = _vjp(jittorb, x, jt.linalg.svd(x, full_matrices=False), (2,))
    x = jittorb.convert_to_tensor(data)
    _compare(_vjp(jittorb, x, _FirstOrderSVD.apply(x), (2,)), expected, dtype)


@pytest.mark.parametrize("factor", ["qr", "rq", "svd"])
def test_replay_guard_and_native_hessian_products(jittorb, factor):
    def loss(x):
        factors = getattr(jittorb, factor)(x)
        # ||R||_F^2 or ||S||_F^2 = ||x||_F^2.
        y = factors[0 if factor == "rq" else 1]
        return jittorb.real(y * jittorb.conj(y)).sum()

    def hvp(x, v):
        return jittorb.linearize_grad(loss, x)[2](v)

    x = jittorb.convert_to_tensor(np.array([[2.0, 0.25], [-0.5, 1.0]]))
    v = jittorb.convert_to_tensor(_random((2, 2), "float64", 37))
    with _replay(), pytest.raises(RuntimeError, match="first-order-only"):
        hvp(x, v)
    expected = 2 * v.numpy()
    _compare(hvp(x, v).numpy(), expected, "float64")
    step = jittorb.capture_step(hvp, record=False, regularize_qr=False)
    try:
        _compare(step(x, v).numpy(), expected, "float64")
    finally:
        step.invalidate()
