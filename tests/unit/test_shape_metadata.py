"""Shape metadata stays eager-free and preserves native vmap logical axes."""

from contextlib import ExitStack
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
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(jittorb, "numpy", side_effect=AssertionError("host fallback"))
        )
        stack.enter_context(
            patch.object(jt.Var, "numpy", side_effect=AssertionError("host fetch"))
        )
        stack.enter_context(
            patch.object(jt.Var, "item", side_effect=AssertionError("host scalar"))
        )
        stack.enter_context(
            patch.object(jt.Var, "sync", side_effect=AssertionError("tensor sync"))
        )
        stack.enter_context(
            patch.object(jt, "sync", side_effect=AssertionError("tensor group sync"))
        )
        stack.enter_context(
            patch.object(jt, "sync_all", side_effect=AssertionError("global sync"))
        )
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
        assert jittorb.device(result) == (
            "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
        )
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


def test_shape_vector_helpers_stay_on_host(jittorb):
    tensor = jittorb.ones((2, 3, 4), dtype="complex64") * 2
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(jt.Var, "numpy", side_effect=AssertionError("host fetch"))
        )
        stack.enter_context(
            patch.object(jt.Var, "item", side_effect=AssertionError("host scalar"))
        )
        shape = jittorb.shape_tensor(tensor)
        assert isinstance(shape, np.ndarray) and shape.dtype == np.int32
        np.testing.assert_array_equal(shape, [2, 3, 4])
        prod = jittorb.shape_prod(shape[1:])
        assert type(prod) is int and prod == 12
        joined = jittorb.shape_concat([shape[:1], [prod]], axis=-1)
        np.testing.assert_array_equal(joined, [2, 12])
        assert jittorb.shape_tuple(jittorb.reshape(tensor, joined)) == (2, 12)
    assert jittorb.shape_tensor(jittorb.ones((), dtype="float32")).shape == (0,)
    # Large flattened axes must not overflow an int32 product.
    assert jittorb.shape_prod(np.asarray([2**20, 2**12], np.int32)) == 2**32
    # Device integer vectors keep their tensor results.
    device = jittorb.convert_to_tensor(np.asarray([2, 3], np.int32))
    np.testing.assert_array_equal(jittorb.numpy(jittorb.shape_prod(device)), 6)
    np.testing.assert_array_equal(
        jittorb.numpy(jittorb.shape_concat([device, [4]], axis=-1)), [2, 3, 4]
    )


def test_trace_edge_flattening_needs_no_host_reads(jittorb):
    """DMCircuit expectations flatten parallel trace edges in TensorNetwork."""
    import tensorcircuit as tc

    def energy(theta):
        circuit = tc.DMCircuit(3)
        for qubit in range(3):
            circuit.h(qubit)
        circuit.rzz(0, 1, theta=theta[0])
        circuit.rx(2, theta=theta[1])
        circuit.depolarizing(1, px=0.02, py=0.02, pz=0.02)
        return jittorb.real(
            circuit.expectation_ps(z=[0, 1]) + circuit.expectation_ps(x=[2])
        )

    theta = jittorb.convert_to_tensor(np.asarray([0.3, -0.2], np.float32))
    reference = [jittorb.numpy(v) for v in jittorb.value_and_grad(energy)(theta)]
    reads = []
    original_item = jt.Var.item

    def counted_item(self, *args, **kwargs):
        reads.append("item")
        return original_item(self, *args, **kwargs)

    with patch.object(jt.Var, "item", counted_item):
        value, gradient = jittorb.value_and_grad(energy)(theta)
    assert reads == []
    np.testing.assert_allclose(jittorb.numpy(value), reference[0], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(
        jittorb.numpy(gradient), reference[1], rtol=2e-5, atol=2e-6
    )

    step = jittorb.capture_step(jittorb.value_and_grad(energy), record=False)
    try:
        for index in range(4):
            point = np.asarray([0.3 + 0.05 * index, -0.2], np.float32)
            got = step(jittorb.convert_to_tensor(point))
            want = jittorb.value_and_grad(energy)(jittorb.convert_to_tensor(point))
            for actual, expected in zip(got, want):
                np.testing.assert_allclose(
                    jittorb.numpy(actual), jittorb.numpy(expected), rtol=2e-4, atol=2e-5
                )
        assert step.refused is None
        assert step.stats["replayed"] >= 2
    finally:
        step.invalidate()
