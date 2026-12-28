"""Native refactor-2.0 result structures at the TensorCircuit boundary."""

import numpy as np
import pytest


def _materialized_numpy(backend, value, device):
    value.sync()
    if device in ("cuda", "acl"):
        assert value.location() == "device"
    return backend.numpy(value)


def _data(mapped):
    values = np.asarray([[1, 4, 7], [3, 2, 5]], dtype=np.float32)
    return np.stack([values, values[::-1], values * 2 - 10]) if mapped else values


@pytest.mark.parametrize("operation", ["sum", "mean"])
@pytest.mark.parametrize("axis", [None, 0, -1, ()])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_scalar_sum_mean_values_and_gradients(
    jittorb, jittor_device, operation, axis, keepdims, mapped
):
    data = np.asarray([1.0, 2.0, 3.0] if mapped else 2.0, dtype=np.float32)
    function = lambda value: getattr(jittorb, operation)(
        value, axis=axis, keepdims=keepdims
    )
    if mapped:
        function = jittorb.vmap(function, native=True)
    x = jittorb.convert_to_tensor(data)
    result = function(x)
    gradient = jittorb.grad(lambda value: jittorb.sum(function(value)))(x)
    # keepdims cannot add an axis to a logical scalar.
    assert tuple(result.shape) == data.shape
    assert jittorb.dtype(result) == "float32"
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device), data
    )
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, gradient, jittor_device), np.ones_like(data)
    )


@pytest.mark.parametrize("operation", ["sum", "mean"])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_complex_scalar_sum_mean(jittorb, jittor_device, operation, mapped):
    data = np.asarray([1 + 2j, -3 + 0.5j] if mapped else 2 + 0.25j, dtype=np.complex64)
    function = lambda value: getattr(jittorb, operation)(
        value, axis=(0,), keepdims=True
    )
    if mapped:
        function = jittorb.vmap(function, native=True)
    x = jittorb.convert_to_tensor(data)
    result = function(x)

    def loss(value):
        output = function(value)
        return jittorb.sum(jittorb.real(output * jittorb.conj(output)))

    gradient = jittorb.grad(loss)(x)
    assert tuple(result.shape) == data.shape
    assert jittorb.dtype(result) == "complex64"
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device), data
    )
    np.testing.assert_allclose(
        _materialized_numpy(jittorb, gradient, jittor_device), 2 * data, atol=1e-6
    )


@pytest.mark.parametrize("dtype", ["bool", "int32", "int64"])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_scalar_sum_preserves_integer_promotion(jittorb, jittor_device, dtype, mapped):
    data = np.asarray([1, 0, 1] if mapped else 1, dtype=dtype)
    function = lambda value: jittorb.sum(value, axis=(-1,), keepdims=True)
    mean = jittorb.mean
    if mapped:
        function = jittorb.vmap(function, native=True)
        mean = jittorb.vmap(mean, native=True)
    x = jittorb.convert_to_tensor(data)
    result = function(x)
    assert tuple(result.shape) == data.shape
    assert jittorb.dtype(result) == "int64"
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device), data.astype(np.int64)
    )
    with pytest.raises(TypeError, match="floating-point or complex"):
        mean(x)


@pytest.mark.parametrize("operation", ["sum", "mean"])
@pytest.mark.parametrize("axis", [-2, 1])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_scalar_sum_mean_reject_invalid_axis(jittorb, operation, axis, mapped):
    data = np.asarray([1.0, 2.0] if mapped else 1.0, dtype=np.float32)
    function = lambda value: getattr(jittorb, operation)(value, axis=axis)
    if mapped:
        function = jittorb.vmap(function, native=True)
    with pytest.raises(ValueError, match="out of range"):
        function(jittorb.convert_to_tensor(data))


@pytest.mark.parametrize("operation", ["min", "max"])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_native_extrema_values_and_gradients(
    jittorb, jittor_device, operation, axis, mapped
):
    data = _data(mapped)
    reference = getattr(np, operation)
    reduce = lambda value: getattr(jittorb, operation)(value, axis=axis)
    if mapped:
        function = jittorb.vmap(reduce, native=True)
        expected = np.stack([reference(row, axis=axis) for row in data])
        expected_gradient = np.stack(
            [row == reference(row, axis=axis, keepdims=True) for row in data]
        )
    else:
        function = reduce
        expected = reference(data, axis=axis)
        expected_gradient = data == reference(data, axis=axis, keepdims=True)
    x = jittorb.convert_to_tensor(data)
    result = function(x)
    gradient = jittorb.grad(lambda value: jittorb.sum(function(value)))(x)
    assert tuple(result.shape) == expected.shape
    assert jittorb.dtype(result) == "float32"
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device), expected
    )
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, gradient, jittor_device),
        expected_gradient.astype(np.float32),
    )


@pytest.mark.parametrize("operation", ["argmin", "argmax"])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_native_arg_extrema_indices_only_int64(
    jittorb, jittor_device, operation, axis, mapped
):
    # Include ties: arg reductions select the first index, unlike a general
    # unstable sort. NumPy supplies an independent value/shape reference.
    values = np.asarray([[3, 1, 3], [0, 2, 0]], dtype=np.float32)
    data = np.stack([values, values[::-1]]) if mapped else values
    reference = getattr(np, operation)
    function = lambda value: getattr(jittorb, operation)(value, axis=axis)
    if mapped:
        function = jittorb.vmap(function, native=True)
        expected = np.stack([reference(row, axis=axis) for row in data])
    else:
        expected = reference(data, axis=axis)
    result = function(jittorb.convert_to_tensor(data))
    assert tuple(result.shape) == expected.shape
    assert jittorb.dtype(result) == "int64"
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device), expected
    )


@pytest.mark.parametrize("operation", ["min", "max"])
@pytest.mark.parametrize("axis", [None, 0, 1, -1, -2])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_extrema_ties_follow_global_or_single_axis_gradient_contract(
    jittorb, jittor_device, operation, axis, mapped
):
    values = np.asarray([[3, 3, 1], [3, 2, 1]], dtype=np.float32)
    if operation == "min":
        values = -values
    data = np.stack([values, values[::-1]]) if mapped else values
    reference = getattr(np, operation)

    def reference_gradient(sample):
        if axis is None:
            mask = (sample == reference(sample)).astype(np.float32)
            return mask / mask.sum()
        indices = getattr(np, f"arg{operation}")(sample, axis=axis)
        gradient = np.zeros_like(sample)
        np.put_along_axis(gradient, np.expand_dims(indices, axis), 1, axis=axis)
        return gradient

    function = lambda value: getattr(jittorb, operation)(value, axis=axis)
    if mapped:
        function = jittorb.vmap(function, native=True)
        expected = np.stack([reference(row, axis=axis) for row in data])
        expected_gradient = np.stack([reference_gradient(row) for row in data])
    else:
        expected = reference(data, axis=axis)
        expected_gradient = reference_gradient(data)
    x = jittorb.convert_to_tensor(data)
    result = function(x)
    gradient = jittorb.grad(lambda value: jittorb.sum(function(value)))(x)
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device), expected
    )
    np.testing.assert_allclose(
        _materialized_numpy(jittorb, gradient, jittor_device),
        expected_gradient,
        atol=1e-7,
    )


@pytest.mark.parametrize("operation", ["min", "max"])
@pytest.mark.parametrize("axis", [None, 0, -1])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_scalar_extrema_value_and_gradient(
    jittorb, jittor_device, operation, axis, mapped
):
    data = np.asarray([2.0, -3.0, 0.0] if mapped else 2.0, dtype=np.float32)
    function = lambda value: getattr(jittorb, operation)(value, axis=axis)
    if mapped:
        function = jittorb.vmap(function, native=True)
    x = jittorb.convert_to_tensor(data)
    result = function(x)
    gradient = jittorb.grad(lambda value: jittorb.sum(function(value)))(x)
    assert tuple(result.shape) == data.shape
    assert jittorb.dtype(result) == "float32"
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device), data
    )
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, gradient, jittor_device), np.ones_like(data)
    )


@pytest.mark.parametrize("operation", ["min", "max"])
@pytest.mark.parametrize("axis", [-2, 1])
@pytest.mark.parametrize("scalar", [False, True], ids=["vector", "scalar"])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_extrema_reject_invalid_logical_axis(jittorb, operation, axis, scalar, mapped):
    data = np.asarray(2.0 if scalar else [2.0, -3.0], dtype=np.float32)
    if mapped:
        data = np.stack([data, data])
    function = lambda value: getattr(jittorb, operation)(value, axis=axis)
    if mapped:
        function = jittorb.vmap(function, native=True)
    with pytest.raises(IndexError, match="out of range"):
        function(jittorb.convert_to_tensor(data))


@pytest.mark.parametrize("operation", ["argmin", "argmax"])
@pytest.mark.parametrize("axis", [None, 0, -1])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_scalar_arg_extrema(jittorb, jittor_device, operation, axis, mapped):
    data = np.asarray([2.0, -3.0, 0.0] if mapped else 2.0, dtype=np.float32)
    function = lambda value: getattr(jittorb, operation)(value, axis=axis)
    if mapped:
        function = jittorb.vmap(function, native=True)
    result = function(jittorb.convert_to_tensor(data))
    assert tuple(result.shape) == data.shape
    assert jittorb.dtype(result) == "int64"
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, result, jittor_device),
        np.zeros(data.shape, dtype=np.int64),
    )


@pytest.mark.parametrize("operation", ["argmin", "argmax"])
@pytest.mark.parametrize("axis", [-2, 1])
@pytest.mark.parametrize("scalar", [False, True], ids=["vector", "scalar"])
@pytest.mark.parametrize("mapped", [False, True], ids=["plain", "native-vmap"])
def test_arg_extrema_reject_invalid_logical_axis(
    jittorb, operation, axis, scalar, mapped
):
    data = np.asarray(2.0 if scalar else [2.0, -3.0, 0.0], dtype=np.float32)
    if mapped:
        data = np.stack([data, data])
    function = lambda value: getattr(jittorb, operation)(value, axis=axis)
    if mapped:
        function = jittorb.vmap(function, native=True)
    with pytest.raises(IndexError, match="out of range"):
        function(jittorb.convert_to_tensor(data))


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_native_sort_values_and_argsort_indices(jittorb, jittor_device, axis):
    data = _data(False)
    x = jittorb.convert_to_tensor(data)
    values = jittorb.sort(x, axis=axis)
    indices = jittorb.argsort(x, axis=axis)
    assert tuple(values.shape) == data.shape
    assert tuple(indices.shape) == data.shape
    assert jittorb.dtype(values) == "float32"
    assert jittorb.dtype(indices) == "int64"
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, values, jittor_device), np.sort(data, axis=axis)
    )
    np.testing.assert_array_equal(
        _materialized_numpy(jittorb, indices, jittor_device),
        np.argsort(data, axis=axis),
    )
