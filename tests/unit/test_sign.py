"""Real sign semantics without the optional Torch compatibility namespace."""

import numpy as np
import pytest


def _materialized_numpy(backend, value, device):
    value.sync()
    assert value.location() == ("device" if device in ("cuda", "acl") else "cpu")
    return backend.numpy(value)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("shape", [(), (3,), (2, 3)])
def test_sign_preserves_real_dtype_and_shape(jittorb, jittor_device, dtype, shape):
    data = np.resize(np.asarray([-2, 0, 3], dtype=dtype), shape)
    result = jittorb.sign(jittorb.convert_to_tensor(data))
    assert tuple(result.shape) == shape
    assert jittorb.dtype(result) == dtype
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device), np.sign(data)
    )


@pytest.mark.parametrize("dtype", ["bool", "uint8"])
def test_sign_nonnegative_dtypes(jittorb, jittor_device, dtype):
    data = np.asarray([0, 1, 0, 1], dtype=dtype)
    result = jittorb.sign(jittorb.convert_to_tensor(data))
    assert jittorb.dtype(result) == dtype
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device), data
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_sign_nan_infinity_and_signed_zero(jittorb, jittor_device, dtype):
    data = np.asarray([-np.inf, -0.0, 0.0, np.inf, np.nan], dtype=dtype)
    result = jittorb.sign(jittorb.convert_to_tensor(data))
    # Torch sign maps NaN to zero, unlike NumPy sign or native nn.sign.
    expected = np.asarray([-1, 0, 0, 1, 0], dtype=dtype)
    actual = _materialized_numpy(jittorb, result, jittor_device)
    np.testing.assert_array_equal(actual, expected)
    assert not np.signbit(actual[1:3]).any()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_sign_has_zero_gradient_including_at_zero(jittorb, jittor_device, dtype):
    data = np.asarray([-2.0, -0.0, 0.0, 3.0], dtype=dtype)
    gradient = jittorb.grad(lambda value: jittorb.sum(jittorb.sign(value)))(
        jittorb.convert_to_tensor(data)
    )
    assert jittorb.dtype(gradient) == dtype
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, gradient, jittor_device), np.zeros_like(data)
    )


@pytest.mark.parametrize("native", [False, True], ids=["loop", "native"])
def test_sign_vmap(jittorb, jittor_device, native):
    data = np.asarray([[-2.0, 0.0, 3.0], [0.0, -1.0, 2.0]], dtype=np.float32)
    result = jittorb.vmap(jittorb.sign, native=native)(jittorb.convert_to_tensor(data))
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device), np.sign(data)
    )


def test_sign_rejects_complex_like_tensor_network_pytorch(jittorb):
    tensor = jittorb.convert_to_tensor(np.asarray([1 + 2j], dtype=np.complex64))
    with pytest.raises(NotImplementedError, match="complex"):
        jittorb.sign(tensor)
