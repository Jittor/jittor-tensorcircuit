"""Creation precision and reduction contracts, including empty/scalar tensors."""

import numpy as np
import pytest


def test_tensor_conversion_negative_stride_values(jittorb):
    original = np.arange(6, dtype=np.float64).reshape(2, 3)[:, ::-1]
    actual = jittorb.convert_to_tensor(original)
    assert jittorb.dtype(actual) == "float64"
    np.testing.assert_array_equal(jittorb.numpy(actual), original)


@pytest.mark.parametrize("operation", ["sum", "mean", "std"])
def test_reduction_rejects_invalid_axes(jittorb, operation):
    x = jittorb.convert_to_tensor(np.ones((2, 3), np.float32))
    for axes in ((0, 0), (1, -1), (2,), (-3,)):
        with pytest.raises((ValueError, IndexError, RuntimeError)):
            getattr(jittorb, operation)(x, axis=axes)


@pytest.mark.parametrize("operation", ["mean", "std"])
def test_statistical_reduction_rejects_integer_inputs(jittorb, operation):
    x = jittorb.convert_to_tensor(np.asarray([1, 2], np.int32))
    with pytest.raises((TypeError, RuntimeError)):
        getattr(jittorb, operation)(x)
