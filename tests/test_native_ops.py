"""Parity tests for TensorCircuit methods backed by native Jittor ops."""

import numpy as np
import pytest


def _numpy(backend, value):
    return np.asarray(backend.numpy(value))


def test_real_unary_math(jittorb):
    unit_domain = np.array([-0.75, -0.2, 0.3, 0.8], dtype=np.float32)
    positive = np.array([1.1, 1.5, 2.0, 3.0], dtype=np.float32)
    general = np.array([-1.5, -0.4, 0.6, 1.8], dtype=np.float32)

    for method, reference, values in (
        (jittorb.acos, np.arccos, unit_domain),
        (jittorb.asin, np.arcsin, unit_domain),
        (jittorb.atan, np.arctan, general),
        (jittorb.acosh, np.arccosh, positive),
        (jittorb.asinh, np.arcsinh, general),
        (jittorb.atanh, np.arctanh, unit_domain),
        (jittorb.cosh, np.cosh, general),
        (jittorb.sinh, np.sinh, general),
        (jittorb.tan, np.tan, unit_domain),
        (jittorb.tanh, np.tanh, general),
    ):
        actual = method(jittorb.convert_to_tensor(values))
        np.testing.assert_allclose(
            _numpy(jittorb, actual), reference(values), rtol=1e-5
        )

    y = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float32)
    x = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float32)
    actual = jittorb.atan2(
        jittorb.convert_to_tensor(y),
        jittorb.convert_to_tensor(x),
    )
    np.testing.assert_allclose(_numpy(jittorb, actual), np.arctan2(y, x), atol=1e-6)

    complex_values = np.array([0.2 + 0.1j, -0.3 + 0.25j], dtype=np.complex64)
    complex_tensor = jittorb.convert_to_tensor(complex_values)
    for method, reference in (
        (jittorb.cosh, np.cosh),
        (jittorb.sinh, np.sinh),
        (jittorb.tan, np.tan),
        (jittorb.tanh, np.tanh),
    ):
        np.testing.assert_allclose(
            _numpy(jittorb, method(complex_tensor)),
            reference(complex_values),
            rtol=1e-5,
            atol=1e-6,
        )

    for method in (
        jittorb.acos,
        jittorb.acosh,
        jittorb.asin,
        jittorb.asinh,
        jittorb.atan,
        jittorb.atanh,
    ):
        with pytest.raises(NotImplementedError, match="real tensors only"):
            method(complex_tensor)


def test_reductions_sorting_and_counts(jittorb):
    values = np.array([[3.0, 1.0, 4.0], [2.0, 5.0, 0.0]], dtype=np.float32)
    tensor = jittorb.convert_to_tensor(values)

    np.testing.assert_allclose(_numpy(jittorb, jittorb.min(tensor)), np.min(values))
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.min(tensor, axis=0)), np.min(values, axis=0)
    )
    np.testing.assert_allclose(_numpy(jittorb, jittorb.max(tensor)), np.max(values))
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.max(tensor, axis=1)), np.max(values, axis=1)
    )
    np.testing.assert_array_equal(
        _numpy(jittorb, jittorb.argmax(tensor, axis=0)), np.argmax(values, axis=0)
    )
    np.testing.assert_array_equal(
        _numpy(jittorb, jittorb.argmin(tensor, axis=1)), np.argmin(values, axis=1)
    )
    np.testing.assert_array_equal(
        _numpy(jittorb, jittorb.argsort(tensor)), np.argsort(values, axis=-1)
    )
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.sort(tensor)), np.sort(values, axis=-1)
    )

    top_values, top_indices = jittorb.top_k(tensor, 2)
    np.testing.assert_allclose(
        _numpy(jittorb, top_values), np.array([[4.0, 3.0], [5.0, 2.0]])
    )
    np.testing.assert_array_equal(
        _numpy(jittorb, top_indices), np.array([[2, 0], [1, 0]])
    )

    repeated = jittorb.convert_to_tensor(np.array([3, 1, 3, 2, 1, 3], dtype=np.int32))
    unique, counts = jittorb.unique_with_counts(repeated)
    np.testing.assert_array_equal(_numpy(jittorb, unique), np.array([1, 2, 3]))
    np.testing.assert_array_equal(_numpy(jittorb, counts), np.array([2, 1, 3]))


def test_activation_encoding_and_cumulative_ops(jittorb):
    values = np.array([[-2.0, 0.0], [1.0, 3.0]], dtype=np.float32)
    tensor = jittorb.convert_to_tensor(values)

    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.sigmoid(tensor)),
        1.0 / (1.0 + np.exp(-values)),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.relu(tensor)), np.maximum(values, 0.0)
    )

    flattened = np.exp(values.reshape(-1) - np.max(values))
    flattened /= np.sum(flattened)
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.softmax(tensor)),
        flattened.reshape(values.shape),
        rtol=1e-5,
    )
    row_softmax = np.exp(values - np.max(values, axis=1, keepdims=True))
    row_softmax /= np.sum(row_softmax, axis=1, keepdims=True)
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.softmax(tensor, axis=1)), row_softmax, rtol=1e-5
    )

    indices = jittorb.convert_to_tensor(np.array([[0, 2], [1, 0]], dtype=np.int32))
    expected_onehot = np.eye(3, dtype=np.int64)[np.array([[0, 2], [1, 0]])]
    actual_onehot = jittorb.onehot(indices, 3)
    np.testing.assert_array_equal(_numpy(jittorb, actual_onehot), expected_onehot)
    assert jittorb.dtype(actual_onehot) == "int64"

    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.cumsum(tensor)), np.cumsum(values.reshape(-1))
    )
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.cumsum(tensor, axis=0)), np.cumsum(values, axis=0)
    )


def test_integer_floor_clip_and_boolean_ops(jittorb):
    x_values = np.array([12, 7, -4], dtype=np.int32)
    y_values = np.array([10, 5, 1], dtype=np.int32)
    x = jittorb.convert_to_tensor(x_values)
    y = jittorb.convert_to_tensor(y_values)

    for method, expected in (
        (jittorb.bitwise_and, np.bitwise_and(x_values, y_values)),
        (jittorb.bitwise_xor, np.bitwise_xor(x_values, y_values)),
        (jittorb.bitwise_or, np.bitwise_or(x_values, y_values)),
        (jittorb.left_shift, np.left_shift(x_values, y_values)),
        (jittorb.right_shift, np.right_shift(x_values, y_values)),
    ):
        np.testing.assert_array_equal(_numpy(jittorb, method(x, y)), expected)

    dividend_values = np.array([-7.5, -3.0, 3.0, 7.5], dtype=np.float32)
    divisor_values = np.array([2.0, -2.0, 2.0, -2.0], dtype=np.float32)
    dividend = jittorb.convert_to_tensor(dividend_values)
    divisor = jittorb.convert_to_tensor(divisor_values)
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.mod(dividend, divisor)),
        np.fmod(dividend_values, divisor_values),
    )
    exact_dividend_values = np.array([4.0, -4.0, 4.0, -4.0], dtype=np.float32)
    exact_divisor_values = np.array([2.0, 2.0, -2.0, -2.0], dtype=np.float32)
    np.testing.assert_array_equal(
        _numpy(
            jittorb,
            jittorb.mod(
                jittorb.convert_to_tensor(exact_dividend_values),
                jittorb.convert_to_tensor(exact_divisor_values),
            ),
        ),
        np.fmod(exact_dividend_values, exact_divisor_values),
    )
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.floor_divide(dividend, divisor)),
        np.floor_divide(dividend_values, divisor_values),
    )
    integer_dividend_values = np.array([-3, -4, 3, 4], dtype=np.int32)
    integer_divisor_values = np.array([2, -2, 2, -2], dtype=np.int32)
    integer_result = jittorb.floor_divide(
        jittorb.convert_to_tensor(integer_dividend_values),
        jittorb.convert_to_tensor(integer_divisor_values),
    )
    np.testing.assert_array_equal(
        _numpy(jittorb, integer_result),
        np.floor_divide(integer_dividend_values, integer_divisor_values),
    )
    assert jittorb.dtype(integer_result) == "int32"
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.floor(dividend)), np.floor(dividend_values)
    )

    lower = jittorb.convert_to_tensor(np.array(-2.0, dtype=np.float32))
    upper = jittorb.convert_to_tensor(np.array(3.0, dtype=np.float32))
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.clip(dividend, lower, upper)),
        np.clip(dividend_values, -2.0, 3.0),
    )

    boolean = jittorb.convert_to_tensor(
        np.array([[True, True], [True, False]], dtype=np.bool_)
    )
    assert _numpy(jittorb, jittorb.any(boolean)).item() is True
    assert _numpy(jittorb, jittorb.all(boolean)).item() is False
    np.testing.assert_array_equal(
        _numpy(jittorb, jittorb.all(boolean, axis=(0,))),
        np.array([True, False]),
    )


def test_index_grid_repeat_and_linear_algebra(jittorb):
    edges_values = np.array([0.0, 1.0, 3.0, 5.0], dtype=np.float32)
    query_values = np.array([0.5, 1.0, 6.0], dtype=np.float32)
    edges = jittorb.convert_to_tensor(edges_values)
    query = jittorb.convert_to_tensor(query_values)
    np.testing.assert_array_equal(
        _numpy(jittorb, jittorb.searchsorted(edges, query)),
        np.searchsorted(edges_values, query_values, side="left"),
    )
    np.testing.assert_array_equal(
        _numpy(jittorb, jittorb.searchsorted(edges, query, side="right")),
        np.searchsorted(edges_values, query_values, side="right"),
    )

    condition_values = np.array([[True, False], [False, True]])
    condition = jittorb.convert_to_tensor(condition_values)
    left = jittorb.convert_to_tensor(np.ones((2, 2), dtype=np.float32))
    right = jittorb.convert_to_tensor(np.zeros((2, 2), dtype=np.float32))
    np.testing.assert_array_equal(
        _numpy(jittorb, jittorb.where(condition, left, right)),
        np.where(condition_values, 1.0, 0.0),
    )
    actual_indices = jittorb.where(condition)
    assert isinstance(actual_indices, tuple)
    for actual, expected in zip(actual_indices, np.where(condition_values)):
        np.testing.assert_array_equal(_numpy(jittorb, actual), expected)
    actual_indices = jittorb.where(condition)
    expected_indices = np.where(condition_values)
    assert isinstance(actual_indices, tuple)
    assert len(actual_indices) == len(expected_indices)
    for actual, expected in zip(actual_indices, expected_indices):
        np.testing.assert_array_equal(_numpy(jittorb, actual), expected)

    grid_x = jittorb.convert_to_tensor(np.array([1, 2], dtype=np.int32))
    grid_y = jittorb.convert_to_tensor(np.array([3, 4, 5], dtype=np.int32))
    actual_x, actual_y = jittorb.meshgrid(grid_x, grid_y, indexing="ij")
    expected_x, expected_y = np.meshgrid(
        np.array([1, 2]), np.array([3, 4, 5]), indexing="ij"
    )
    np.testing.assert_array_equal(_numpy(jittorb, actual_x), expected_x)
    np.testing.assert_array_equal(_numpy(jittorb, actual_y), expected_y)

    repeated = jittorb.repeat(grid_x, 3)
    np.testing.assert_array_equal(_numpy(jittorb, repeated), np.repeat([1, 2], 3))

    a_values = np.array([[2.0, 1.0], [1.0, 3.0]], dtype=np.float32)
    b_values = np.array([1.0, 2.0], dtype=np.float32)
    a = jittorb.convert_to_tensor(a_values)
    b = jittorb.convert_to_tensor(b_values)
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.eigvalsh(a)), np.linalg.eigvalsh(a_values), atol=1e-5
    )
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.solve(a, b)), np.linalg.solve(a_values, b_values)
    )

    kron_left_values = np.array([[1.0, 2.0]], dtype=np.float32)
    kron_right_values = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    kron_left = jittorb.convert_to_tensor(kron_left_values)
    kron_right = jittorb.convert_to_tensor(kron_right_values)
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.kron(kron_left, kron_right)),
        np.kron(kron_left_values, kron_right_values),
    )

    complex_hermitian_values = np.array(
        [[2.0, 1.0 + 0.5j], [1.0 - 0.5j, 3.0]], dtype=np.complex64
    )
    complex_rhs_values = np.array([1.0 + 0.25j, 2.0 - 0.5j], dtype=np.complex64)
    complex_hermitian = jittorb.convert_to_tensor(complex_hermitian_values)
    complex_rhs = jittorb.convert_to_tensor(complex_rhs_values)
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.eigvalsh(complex_hermitian)),
        np.linalg.eigvalsh(complex_hermitian_values),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.solve(complex_hermitian, complex_rhs)),
        np.linalg.solve(complex_hermitian_values, complex_rhs_values),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        _numpy(jittorb, jittorb.kron(complex_hermitian, complex_rhs)),
        np.kron(complex_hermitian_values, complex_rhs_values),
        atol=1e-5,
    )


def test_machine_epsilon_and_serialization(jittorb):
    assert jittorb.eps(np.float32) == np.finfo(np.float32).eps
    assert jittorb.eps("float64") == np.finfo(np.float64).eps

    values = np.array(
        [[1.0 + 2.0j, -3.0 + 0.5j], [0.0 - 1.0j, 4.0 + 0.0j]],
        dtype=np.complex64,
    )
    serialized = jittorb.serialize_tensor(jittorb.convert_to_tensor(values))
    restored = jittorb.deserialize_tensor(serialized)
    assert jittorb.dtype(restored) == "complex64"
    assert jittorb.shape_tuple(restored) == values.shape
    np.testing.assert_array_equal(_numpy(jittorb, restored), values)


def test_vjp_real_multi_output_and_complex(jittorb):
    inputs = jittorb.ones([2, 2], dtype="float32")
    value, gradient = jittorb.vjp(lambda x: x**2, inputs, inputs)
    np.testing.assert_allclose(_numpy(jittorb, value), np.ones((2, 2)))
    np.testing.assert_allclose(_numpy(jittorb, gradient), 2 * np.ones((2, 2)))

    pair = [jittorb.ones([2], dtype="float32") for _ in range(2)]
    tangents = [2.0 * tensor for tensor in pair]
    values, gradients = jittorb.vjp(lambda x, y: (x + y, x - y), pair, tangents)
    np.testing.assert_allclose(_numpy(jittorb, values[1]), np.zeros(2))
    np.testing.assert_allclose(_numpy(jittorb, gradients[0]), 4 * np.ones(2))
    np.testing.assert_allclose(_numpy(jittorb, gradients[1]), np.zeros(2))

    complex_input = jittorb.ones([1]) + 1.0j * jittorb.ones([1])
    complex_tangent = jittorb.ones([1], dtype="complex64")
    _, conjugate_gradient = jittorb.vjp(
        lambda x: jittorb.conj(x), complex_input, complex_tangent
    )
    np.testing.assert_allclose(_numpy(jittorb, conjugate_gradient), np.ones(1))
    _, square_gradient = jittorb.vjp(lambda x: x**2, complex_input, complex_tangent)
    np.testing.assert_allclose(
        _numpy(jittorb, square_gradient), np.array([2.0 - 2.0j]), atol=1e-5
    )
