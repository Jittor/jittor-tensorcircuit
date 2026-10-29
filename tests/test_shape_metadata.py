"""Shape metadata stays eager-free and preserves native vmap logical axes."""

from types import SimpleNamespace
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest


def _assert_python_shape(actual, expected):
    assert type(actual) is tuple
    assert actual == expected
    assert all(type(dimension) is int for dimension in actual)


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize(
    "shape",
    [(), (2, 0, 3), (2,) + (1,) * 11 + (3,)],
    ids=["scalar", "empty", "high-rank"],
)
def test_shape_metadata_native_dimensions_are_python_ints(jittorb, dtype, shape):
    tensor = jittorb.zeros(shape, dtype=dtype)
    assert str(tensor.dtype) == dtype
    _assert_python_shape(jittorb.shape_tuple(tensor), shape)
    _assert_python_shape(jittorb.sparse_shape(tensor), shape)


def test_shape_metadata_does_not_fetch_or_materialize_lazy_tensor(jittorb):
    tensor = jittorb.ones((2, 3), dtype="float32") * 2
    assert tensor.location() == "none"
    with (
        patch.object(jittorb, "numpy", side_effect=AssertionError("host fallback")),
        patch.object(jt.Var, "numpy", side_effect=AssertionError("host fetch")),
        patch.object(jt.Var, "item", side_effect=AssertionError("host scalar")),
        patch.object(jt.Var, "sync", side_effect=AssertionError("tensor sync")),
        patch.object(jt, "sync", side_effect=AssertionError("tensor group sync")),
        patch.object(jt, "sync_all", side_effect=AssertionError("global sync")),
    ):
        _assert_python_shape(jittorb.shape_tuple(tensor), (2, 3))
        _assert_python_shape(jittorb.sparse_shape(tensor), (2, 3))
    assert tensor.location() == "none"


def test_shape_metadata_is_not_cached_across_inputs_or_reshapes(jittorb):
    original = jittorb.ones((2, 3), dtype="float32")
    original_shape = jittorb.shape_tuple(original)
    reshaped = jittorb.reshape(original, (6,))
    other = jittorb.ones((4, 2), dtype="float32")
    _assert_python_shape(jittorb.shape_tuple(reshaped), (6,))
    _assert_python_shape(jittorb.shape_tuple(other), (4, 2))
    _assert_python_shape(jittorb.shape_tuple(original), (2, 3))
    _assert_python_shape(original_shape, (2, 3))


@pytest.mark.parametrize("logical_shape", [(), (4,)], ids=["scalar", "vector"])
def test_shape_metadata_native_and_nested_vmap_logical_axes(
    jittorb, jittor_device, logical_shape
):
    observed = []

    def inner(value):
        # Native BatchedVar is not a Var: both must take the metadata fast path.
        assert jittorb.is_tensor(value) and not isinstance(value, jt.Var)
        _assert_python_shape(jittorb.shape_tuple(value), logical_shape)
        _assert_python_shape(jittorb.sparse_shape(value), logical_shape)
        observed.append(logical_shape)
        return value + 1

    def outer(value):
        _assert_python_shape(jittorb.shape_tuple(value), (3,) + logical_shape)
        return jittorb.vmap(inner, native=True)(value)

    for batch_shape, function in (((2,), inner), ((2, 3), outer)):
        shape = batch_shape + logical_shape
        data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        inputs = jittorb.convert_to_tensor(data)
        observed.clear()
        result = jittorb.vmap(function, native=True)(inputs)
        assert observed == [logical_shape]
        _assert_python_shape(jittorb.shape_tuple(result), shape)
        result.sync()
        assert jittorb.device(result) == ("gpu:0" if jittor_device == "cuda" else "cpu")
        np.testing.assert_array_equal(jittorb.numpy(result), data + 1)


def test_shape_metadata_non_jittor_inputs_keep_integer_normalization(jittorb):
    calls = []

    class Dimension:
        def __int__(self):
            calls.append("converted")
            return 5

    metadata = SimpleNamespace(shape=(np.int32(2), np.int64(3), Dimension()))
    assert not jittorb.is_tensor(metadata)
    shape = jittorb.shape_tuple(metadata)
    _assert_python_shape(shape, (2, 3, 5))
    _assert_python_shape(jittorb.sparse_shape(metadata), (2, 3, 5))
    assert calls == ["converted", "converted"]
    metadata.shape = (np.int64(7),)
    _assert_python_shape(jittorb.shape_tuple(metadata), (7,))
    _assert_python_shape(shape, (2, 3, 5))


def test_shape_metadata_non_jittor_invalid_dimension_still_raises(jittorb):
    with pytest.raises(TypeError):
        jittorb.shape_tuple(SimpleNamespace(shape=(None,)))
