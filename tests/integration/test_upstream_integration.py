"""Boundary regressions for the upstream backend integration."""

import jittor as jt
import numpy as np
import pytest


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("exponent", [1, 1.0])
def test_complex_power_scalar_one_preserves_zero_gradient(jittorb, dtype, exponent):
    # Unlike a tensor exponent, torch.pow(x, Python scalar 1) has derivative
    # one even at a complex zero. Keep this distinct from the singular cases.
    base = jittorb.convert_to_tensor(np.array([0, 2j], dtype=dtype))
    gradient = jittorb.grad(
        lambda x: jittorb.sum(jittorb.real(jittorb.power(x, exponent)))
    )(base)
    np.testing.assert_allclose(jittorb.numpy(gradient), [1, 1], atol=1e-7)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("case", ["base_tensor", "exponent", "scalar_fractional"])
def test_complex_power_zero_logarithmic_gradient_fails_explicitly(jittorb, dtype, case):
    base = jittorb.convert_to_tensor(np.array([0, 2j], dtype=dtype))
    exponent = jittorb.convert_to_tensor(np.ones(2, dtype=dtype))

    def loss(x, y):
        return jittorb.real(
            jittorb.power(x, 0.5 if case == "scalar_fractional" else y)
        ).sum()

    # Zero-base forward remains available; this is a backward-only boundary.
    expected = (
        np.real(np.sqrt(np.array([0, 2j]))).sum() if case == "scalar_fractional" else 0
    )
    np.testing.assert_allclose(jittorb.numpy(loss(base, exponent)), expected, atol=1e-6)
    with pytest.raises(NotImplementedError, match="complex power.*zero base"):
        jittorb.grad(loss, argnums=1 if case == "exponent" else 0)(base, exponent)


def test_native_vmap_complex_power_integer_and_principal_branch(jittorb):
    source = jittorb.convert_to_tensor(np.array([[0, 2j], [1j, 3]], np.complex64))
    integer = jittorb.vmap(lambda row: jittorb.power(row, 2), native=True)
    np.testing.assert_allclose(jittorb.numpy(integer(source)), [[0, -4], [-1, 9]])
    general = jittorb.vmap(lambda row: jittorb.power(row, 0.5), native=True)
    np.testing.assert_allclose(
        jittorb.numpy(general(source)), np.sqrt(jittorb.numpy(source)), atol=1e-6
    )


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_nonzero_complex_power_preserves_second_order(jittorb, dtype):
    source = jittorb.convert_to_tensor(np.array([4, 9], dtype=dtype))
    first = jt.grad(jittorb.real(jittorb.power(source, 0.5)).sum(), source)
    second = jt.grad(jittorb.real(first).sum(), source)
    np.testing.assert_allclose(jittorb.numpy(first), [0.25, 1 / 6], atol=1e-7)
    np.testing.assert_allclose(jittorb.numpy(second), [-1 / 32, -1 / 108], atol=1e-7)


@pytest.mark.parametrize("origin", ["numpy_fetch", "native_cpu", "backend_cpu"])
def test_move_host_buffer_to_cuda_is_physical(jittorb, jittor_device, origin):
    if jittor_device == "cpu":
        pytest.skip("Requires a physical accelerator destination")
    source = jittorb.ones((3,), dtype="float32") * 2
    source.sync()
    assert source.location() == "device"
    source_location = "device"
    if origin == "numpy_fetch":
        np.testing.assert_array_equal(source.numpy(), [2, 2, 2])
        source_location = source.location()
        assert source_location in ("cpu", "device")
        assert jittorb.device(source) == (
            "gpu:0" if source_location == "device" else "cpu"
        )
        # Old cores migrate the read source; new ones need an explicit host
        # copy. Both paths must still exercise a physical host-to-CUDA move.
        host = source if source_location == "cpu" else source.cpu()
    elif origin == "native_cpu":
        host = source.cpu()
    else:
        host = jittorb.device_move(source, "cpu")
    host.sync()
    assert host.location() == "cpu"
    assert jittorb.device(host) == "cpu"
    assert source.location() == source_location
    if source_location == "device":
        assert host is not source
    moved = jittorb.device_move(host, "gpu:0")
    assert moved is not host
    moved.sync()
    assert moved.location() == "device"
    assert jittorb.device(moved) == "gpu:0"
    assert host.location() == "cpu"
    assert source.location() == source_location
    np.testing.assert_array_equal(jittorb.numpy(moved), [2, 2, 2])


@pytest.mark.parametrize("decomposition", ["qr", "rq"])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("view", ["identity", "reshape", "clone"])
def test_rank_deficient_qr_rejects_unsupported_second_order(
    jittorb, decomposition, dtype, view
):
    matrix = jittorb.convert_to_tensor(np.array([[1.0, 0.0], [0.0, 0.0]], dtype))
    q, r = getattr(jittorb, decomposition)(matrix)
    first = jt.grad(jittorb.real(q + r).sum(), matrix)
    assert np.all(np.isfinite(jittorb.numpy(first)))
    transformed = (
        first.reshape((-1,))
        if view == "reshape"
        else first.clone() if view == "clone" else first
    )
    with pytest.raises(RuntimeError, match="Higher-order gradients.*first-order-only"):
        jt.grad(jittorb.real(transformed).sum(), matrix)
    detached = jittorb.stop_gradient(first)
    parameter = jittorb.convert_to_tensor(np.float64(2.0))
    gradient = jt.grad((parameter * jittorb.real(detached)).sum(), parameter)
    np.testing.assert_allclose(
        jittorb.numpy(gradient), np.real(jittorb.numpy(first)).sum(), atol=1e-6
    )
    # Clearing the flag on the detached copy must not mutate the source.
    with pytest.raises(RuntimeError, match="Higher-order gradients.*first-order-only"):
        jt.grad(jittorb.real(first).sum(), matrix)


@pytest.mark.parametrize("reps,error", [([1.5], TypeError), ([-1], ValueError)])
def test_tile_rejects_invalid_repeats(jittorb, reps, error):
    with pytest.raises(error):
        jittorb.tile(jittorb.ones((2,), dtype="float32"), reps)


def test_optimizer_consumes_first_order_gradient_without_mutating_it(jittorb):
    parameter = jittorb.convert_to_tensor(np.array([1.0, 2.0], np.float32))
    gradient = (2 * parameter)._set_first_order_only()
    optimizer = jittorb.optimizer(lambda leaves: jt.optim.SGD(leaves, lr=0.1))
    updated = optimizer.update(gradient, parameter)
    next_gradient = jittorb.grad(lambda x: jittorb.sum(x * x))(updated)
    np.testing.assert_allclose(jittorb.numpy(next_gradient), [1.6, 3.2], atol=1e-6)
    with pytest.raises(RuntimeError, match="Higher-order gradients.*first-order-only"):
        jt.grad(gradient.sum(), parameter)


@pytest.mark.parametrize("decomposition", ["qr", "rq"])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_nested_backend_grad_rejects_rank_deficient_qr(jittorb, decomposition, dtype):
    base = jittorb.convert_to_tensor(np.diag(np.array([1.0, 0.0], dtype=dtype)))
    direction = jittorb.convert_to_tensor(np.ones((2, 2), dtype=dtype))

    def loss(parameter):
        q, r = getattr(jittorb, decomposition)(
            base + jittorb.cast(parameter, dtype) * direction
        )
        return jittorb.sum(jittorb.real(q + r))

    parameter = jittorb.convert_to_tensor(np.float64(0.0))
    assert np.isfinite(jittorb.numpy(jittorb.grad(loss)(parameter)))
    with pytest.raises(RuntimeError, match="Higher-order gradients.*first-order-only"):
        jittorb.grad(jittorb.grad(loss))(parameter)


def test_stop_gradient_inside_native_vmap_preserves_source(jittorb):
    source = jittorb.convert_to_tensor(np.arange(6, dtype=np.float64).reshape(2, 3))
    mapped = jittorb.vmap(lambda row: 2 * jittorb.stop_gradient(row), native=True)
    np.testing.assert_array_equal(
        jittorb.numpy(mapped(source)), np.arange(6).reshape(2, 3) * 2
    )
    assert not source.is_stop_grad()
    gradient = jittorb.grad(lambda x: jittorb.sum(mapped(x)))(source)
    np.testing.assert_array_equal(jittorb.numpy(gradient), np.zeros((2, 3)))
    assert not source.is_stop_grad()
