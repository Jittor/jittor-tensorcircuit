"""Logical axes and shared operands under native (including nested) vmap."""

import numpy as np
import pytest
from scipy.special import softmax


def _compare(backend, outputs, expected):
    assert len(outputs) == len(expected)
    for tensor, reference in zip(outputs, expected):
        assert tuple(tensor.shape) == np.shape(reference)
        np.testing.assert_allclose(backend.numpy(tensor), reference, atol=2e-6)


def test_native_nested_elementwise_and_reductions(jittorb):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2) - 10
    limits = np.array([2, 4], dtype=np.float32)
    shared = jittorb.convert_to_tensor([1.0, 2.0])

    def outer(rows, limit):
        def inner(x):
            positive = x > 0
            return (
                jittorb.copy(x),
                jittorb.where(positive, x, shared),
                jittorb.index_update(x, positive, limit),
                jittorb.clip(x, -1.0, limit),
                jittorb.atan2(x, shared),
                jittorb.relu(x),
                jittorb.any(positive),
                jittorb.all(positive),
                jittorb.all(positive, axis=(0,)),
                jittorb.std(x, axis=(-1,)),
                jittorb.softmax(x),
                jittorb.softmax(x, axis=0),
            )

        return jittorb.vmap(inner, native=True)(rows)

    result = jittorb.vmap(outer, (0, 1), native=True)(
        jittorb.convert_to_tensor(data), jittorb.convert_to_tensor(limits)
    )
    cap = limits[:, None, None, None]
    _compare(
        jittorb,
        result,
        (
            data,
            np.where(data > 0, data, [1, 2]),
            np.where(data > 0, cap, data),
            np.clip(data, -1, cap),
            np.arctan2(data, [1, 2]),
            np.maximum(data, 0),
            np.any(data > 0, axis=(2, 3)),
            np.all(data > 0, axis=(2, 3)),
            np.all(data > 0, axis=2),
            data.std(axis=-1),
            softmax(data, axis=(2, 3)),
            softmax(data, axis=2),
        ),
    )


def test_native_scalar_where_and_onehot(jittorb):
    data = np.array([0, 1, 3, 2], np.int32)

    def scalar(x):
        value = jittorb.where(x > 0, x, x + 1)
        assert tuple(value.shape) == ()
        return value, jittorb.onehot(x, 4), jittorb.popc(x), jittorb.any(x > 0)

    outputs = jittorb.vmap(scalar, native=True)(jittorb.convert_to_tensor(data))
    _compare(
        jittorb,
        outputs,
        (np.maximum(data, 1), np.eye(4)[data], [0, 1, 2, 1], data > 0),
    )


def test_native_mixed_levels_join_and_grid(jittorb):
    left = np.array([[1, 2], [3, 4]], np.int32)
    right = np.array([[5, 6], [7, 8], [9, 10]], np.int32)
    vectors = jittorb.convert_to_tensor(right)
    shared = jittorb.convert_to_tensor([10, 20], dtype="int32")

    def outer(x):
        def inner(y):
            return (
                jittorb.stack([x, y, shared], axis=-1),
                jittorb.concat([y, x], axis=0),
                *jittorb.meshgrid(x, y, indexing="xy"),
                jittorb.shape_prod(y),
            )

        return jittorb.vmap(inner, native=True)(vectors)

    outputs = jittorb.vmap(outer, native=True)(jittorb.convert_to_tensor(left))
    x, y, z = np.broadcast_arrays(left[:, None], right, [10, 20])
    _compare(
        jittorb,
        outputs,
        (
            np.stack([x, y, z], axis=-1),
            np.concatenate([y, x], axis=-1),
            np.repeat(x[..., None, :], 2, axis=-2),
            np.repeat(y[..., None], 2, axis=-1),
            np.prod(y, axis=-1),
        ),
    )


def test_native_sorting_and_repeat(jittorb):
    data = np.array([[[3, 0, 1], [2, 1, 4]], [[0, 2, 3], [1, 4, 2]]], np.float32)
    key = np.array([[1, 1, 0], [0, 1, 0]], np.int32)
    shared = jittorb.convert_to_tensor(key)

    def ordered(x):
        return (
            jittorb.sort(x, axis=0),
            jittorb.argsort(x),
            *jittorb.top_k(x, 2),
            jittorb.lexsort((x, shared)),
            jittorb.repeat(x, 2),
            jittorb.repeat(x, 2, axis=0),
        )

    result = jittorb.vmap(ordered, native=True)(jittorb.convert_to_tensor(data))
    _compare(
        jittorb,
        result,
        (
            np.sort(data, axis=1),
            np.argsort(data),
            np.sort(data)[..., ::-1][..., :2],
            np.argsort(-data)[..., :2],
            np.lexsort((data, np.broadcast_to(key, data.shape))),
            np.repeat(data.reshape(2, -1), 2, axis=1),
            np.repeat(data, 2, axis=1),
        ),
    )


@pytest.mark.parametrize("side", ["left", "right"])
def test_native_nested_searchsorted_and_gather(jittorb, side):
    rows = np.arange(24, dtype=np.int32).reshape(2, 3, 4)
    queries = np.array([[[0, 1], [2, 3]], [[13, 15], [20, 25]]], np.int32)
    source = jittorb.convert_to_tensor(np.arange(10).reshape(2, 5))

    def outer(matrix, q):
        def inner(row):
            index = jittorb.searchsorted(row, q, side)
            return index, jittorb.gather(source, index, axis=-1)

        return jittorb.vmap(inner, native=True)(matrix)

    outputs = jittorb.vmap(outer, (0, 1), native=True)(
        jittorb.convert_to_tensor(rows), jittorb.convert_to_tensor(queries)
    )
    indices = np.array(
        [[np.searchsorted(row, q, side) for row in m] for m, q in zip(rows, queries)]
    )
    expected = np.stack((indices, indices + 5), axis=2)
    _compare(jittorb, outputs, (indices, expected))


@pytest.mark.parametrize("mode", ["update", "add", "sub"])
def test_native_scatter_slice_updates(jittorb, mode):
    data = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    indices = np.array([[[0], [2]], [[1], [0]]], np.int64)
    updates = np.array([[10, 20], [30, 40]], np.float32)
    shared = jittorb.convert_to_tensor(updates)
    operand = jittorb.convert_to_tensor(data)
    result = jittorb.vmap(
        lambda x, idx: jittorb.scatter(x, idx, shared, mode), (0, 1), native=True
    )(operand, jittorb.convert_to_tensor(indices))
    expected = data.copy()
    at = (np.arange(2)[:, None], indices[..., 0])
    if mode == "update":
        expected[at] = updates
    else:
        expected[at] += updates if mode == "add" else -updates
    _compare(jittorb, (result, operand), (expected, data))


def test_native_power_tensor_exponents_and_zero_rules(jittorb):
    bases = np.array([[0], [1j], [2 + 1j]], np.complex64)
    powers = np.array([0, 0.5, -1, 1j, 2 + 1j], np.complex64)
    inputs = jittorb.convert_to_tensor(bases)
    exponents = jittorb.convert_to_tensor(powers)

    def outer(base):
        return jittorb.vmap(lambda b: jittorb.power(base, b), native=True)(exponents)

    result = jittorb.numpy(jittorb.vmap(outer, native=True)(inputs))
    assert result.shape == (3, 5, 1)
    np.testing.assert_array_equal(result[0, [0, 1, 4], 0], [1, 0, 0])
    assert np.isnan(result[0, 2:4].real).all()
    assert np.isnan(result[0, 2:4].imag).all()
    np.testing.assert_allclose(result[1:, :, 0], bases[1:] ** powers, atol=2e-6)


def test_native_copy_and_power_keep_gradients_and_zero_guard(jittorb):
    def loss(x):
        def root(row):
            return jittorb.power(jittorb.copy(row), 0.5)

        return jittorb.sum(jittorb.real(jittorb.vmap(root, native=True)(x)))

    gradient = jittorb.grad(loss)
    inputs = jittorb.convert_to_tensor([[4], [9]], dtype="complex64")
    np.testing.assert_allclose(jittorb.numpy(gradient(inputs)), [[0.25], [1 / 6]])
    with pytest.raises(NotImplementedError, match="complex power.*zero base"):
        gradient(jittorb.convert_to_tensor([[0], [9]], dtype="complex64"))


@pytest.mark.parametrize("operation", ["unique_with_counts", "where"])
def test_native_data_dependent_outputs_are_rejected(jittorb, operation):
    mapped = jittorb.vmap(getattr(jittorb, operation), native=True)
    with pytest.raises(NotImplementedError, match="data-dependent"):
        mapped(jittorb.convert_to_tensor([[0, 1], [0, 0]]))


@pytest.mark.parametrize("operation", ["mod", "floor_divide"])
def test_native_integer_zero_divisor(jittorb, operation):
    x = jittorb.convert_to_tensor([[1, 2], [3, 0]])
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        jittorb.vmap(getattr(jittorb, operation), (0, 1), native=True)(x, x)
