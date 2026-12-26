"""QR rank dispatch, numerical gradients, and higher-order boundaries."""

from contextlib import ExitStack
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest

import jittor_tensorcircuit as jtc
from jittor_tensorcircuit import backend as module


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_replay_qr_rank_changes_without_host_dispatch(jittorb, jittor_device, dtype):
    def energy(x):
        q, r = jittorb.qr(x)
        return jittorb.real((r * jittorb.conj(r)).sum())

    step = jittorb.capture_step(
        jittorb.value_and_grad(energy),
        record=jittor_device == "cuda",
    )
    try:
        for i in range(8):
            data = np.array([[1.5, 0.2], [0, i % 2]], dtype=dtype)
            x = jittorb.convert_to_tensor(data)
            before = step.stats["graph"]
            y, g = step(x)
            jt.sync([y, g], device_sync=True, weak_sync=False)
            np.testing.assert_allclose(g.numpy(), 2 * data, atol=1e-8)
            if i >= 4 and jittor_device == "cuda":
                assert step.stats["graph"] > before
        assert step.stats["replayed"] >= 6
    finally:
        step.invalidate()


@pytest.mark.parametrize("shape", [(4, 3), (3, 4)])
@pytest.mark.parametrize("decomposition", ["qr", "rq"])
def test_complex_qr_replay_matches_native_vjp(
    jittorb, jittor_device, shape, decomposition
):
    rng = np.random.default_rng(88)
    factor = getattr(jittorb, decomposition)

    def loss(x):
        left, right = factor(x)
        return jittorb.real((0.3 + 0.2j) * left.sum() + (0.7 - 1j) * right.sum())

    grad = jittorb.grad(loss)
    step = jittorb.capture_step(grad, record=jittor_device == "cuda")
    try:
        for _ in range(6):
            x = jittorb.convert_to_tensor(
                rng.normal(size=shape) + 1j * rng.normal(size=shape)
            )
            expected, actual = grad(x), step(x)
            jt.sync([expected, actual], device_sync=True, weak_sync=False)
            np.testing.assert_allclose(
                actual.numpy(), expected.numpy(), atol=2e-11, rtol=2e-11
            )
        assert step.stats["replayed"] >= 4
    finally:
        step.invalidate()


def test_qr_capture_flag_is_local_even_when_trace_raises(jittorb):
    def fail(x):
        jittorb.qr(x)
        raise ValueError("deliberate failure")

    x = jittorb.convert_to_tensor(np.eye(2, dtype=np.float64))
    with pytest.raises(ValueError, match="deliberate failure"):
        jittorb.capture_step(fail)(x)
    with patch.object(module._RegularizedQR, "apply", side_effect=AssertionError):
        jittorb.qr(x)
    with pytest.raises(TypeError, match="regularize_qr"):
        jittorb.capture_step(fail, regularize_qr="false")


def _check_device(jittorb, jittor_device, *tensors):
    jt.sync(tensors, device_sync=True, weak_sync=False)
    for tensor in tensors:
        assert tensor.location() == (
            "device" if jittor_device in ("cuda", "acl") else "cpu"
        )
        if jittor_device in ("cuda", "acl"):
            assert int(tensor.device_id) == 0
        assert jittorb.device(tensor) == (
            "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
        )


def test_registration_does_not_run_qr(jittorb):
    with patch.object(
        jt.linalg, "qr", side_effect=AssertionError("registration must not run QR")
    ):
        with jt.no_grad():
            jtc.enable()
            module.JittorBackend()


@pytest.mark.parametrize("decomposition", ["qr", "rq"])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("shape", [(3, 2), (2, 3)], ids=["tall", "wide"])
@pytest.mark.parametrize(
    "rank_deficient", [False, True], ids=["full-rank", "rank-deficient"]
)
def test_qr_factorization_route_with_gradient(
    jittorb, jittor_device, decomposition, dtype, shape, rank_deficient
):
    data = np.zeros(shape, dtype=dtype)
    data[0, 0] = 1.3 + (0.2j if dtype == "complex128" else 0)
    data[1, 1] = 0 if rank_deficient else 2.1
    matrix = jittorb.convert_to_tensor(data)
    # Count native factorizations during the public decomposition only. The
    # native higher-order backward is free to reconnect its own factor graph.
    with patch.object(jt.linalg, "qr", wraps=jt.linalg.qr) as factorization:
        left, right = getattr(jittorb, decomposition)(matrix)
    assert factorization.call_count == (2 if rank_deficient else 1)
    triangular = right if decomposition == "qr" else left
    # ||R||_F^2 = ||A||_F^2 gives an independent exact first-gradient oracle.
    # This diagonal rank-deficient input also has a finite regularized VJP.
    loss = jittorb.sum(jittorb.real(triangular * jittorb.conj(triangular)))
    gradient = jt.grad(loss, matrix)
    reconstructed = jittorb.matmul(left, right)
    _check_device(jittorb, jittor_device, left, right, gradient, reconstructed)
    for value in (left, right, gradient, reconstructed):
        assert str(value.dtype) == dtype
    actual_gradient = jittorb.numpy(gradient)
    assert actual_gradient.shape == shape
    assert np.isfinite(actual_gradient).all()
    np.testing.assert_allclose(actual_gradient, 2 * data, rtol=2e-8, atol=2e-9)
    np.testing.assert_allclose(jittorb.numpy(reconstructed), data, rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("decomposition", ["qr", "rq"])
def test_qr_no_grad_bypasses_regularized_path(jittorb, jittor_device, decomposition):
    data = np.zeros((2, 3), dtype=np.complex128)
    data[0, 0] = 1.0 + 0.2j
    matrix = jittorb.convert_to_tensor(data)
    with ExitStack() as stack:
        factorization = stack.enter_context(
            patch.object(jt.linalg, "qr", wraps=jt.linalg.qr)
        )
        stack.enter_context(
            patch.object(
                module._RegularizedQR,
                "apply",
                side_effect=AssertionError("no_grad must bypass regularized AD"),
            )
        )
        stack.enter_context(jt.no_grad())
        left, right = getattr(jittorb, decomposition)(matrix)
        reconstructed = jittorb.matmul(left, right)
    assert factorization.call_count == 1
    assert left.is_stop_grad() and right.is_stop_grad()
    _check_device(jittorb, jittor_device, left, right, reconstructed)
    np.testing.assert_allclose(jittorb.numpy(reconstructed), data, rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("decomposition", ["qr", "rq"])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_rank_guard_repeated_backward_keeps_prebuilt_losses(
    jittorb, decomposition, dtype
):
    matrix = jittorb.convert_to_tensor(np.diag(np.array([1.0, 0.0], dtype=dtype)))
    left, right = getattr(jittorb, decomposition)(matrix)
    first = jt.grad(jittorb.real(left + right).sum(), matrix)
    assert np.all(np.isfinite(jittorb.numpy(first)))
    # Build every consumer before the first rejected backward. Marking only
    # newly constructed losses after an exception would not protect these.
    losses = [
        jittorb.real(value).sum()
        for value in (first, first.reshape((-1,)), first.clone())
    ]
    for _ in range(2):
        for loss in losses:
            with pytest.raises(
                RuntimeError, match="Higher-order gradients.*first-order-only"
            ):
                jt.grad(loss, matrix)
    detached = jittorb.stop_gradient(first)
    parameter = jittorb.convert_to_tensor(np.float64(2.0))
    gradient = jt.grad((parameter * jittorb.real(detached)).sum(), parameter)
    np.testing.assert_allclose(
        jittorb.numpy(gradient), np.real(jittorb.numpy(first)).sum(), atol=1e-6
    )
    for loss in losses:
        with pytest.raises(
            RuntimeError, match="Higher-order gradients.*first-order-only"
        ):
            jt.grad(loss, matrix)
