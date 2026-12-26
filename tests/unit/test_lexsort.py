"""Device-resident lexsort uses NumPy's axis and total-order contract."""

from contextlib import ExitStack
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest


def _check(backend, device, keys, axis):
    expected = np.lexsort(keys, axis=axis)
    tensors = tuple(backend.convert_to_tensor(key) for key in keys)
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(backend, "numpy", side_effect=AssertionError("host fallback"))
        )
        stack.enter_context(
            patch.object(jt.Var, "numpy", side_effect=AssertionError("host fetch"))
        )
        stack.enter_context(
            patch.object(jt.Var, "item", side_effect=AssertionError("host scalar"))
        )
        stack.enter_context(
            patch.object(jt.Var, "sync", side_effect=AssertionError("forced sync"))
        )
        actual = backend.lexsort(tensors, axis=axis)
    assert tuple(actual.shape) == expected.shape
    assert backend.dtype(actual) == "int64"
    actual.sync()
    if expected.size:
        assert backend.device(actual) == (
            "gpu:0" if device in ("cuda", "acl") else "cpu"
        )
    np.testing.assert_array_equal(backend.numpy(actual), expected)


@pytest.mark.parametrize("dtype", ["int64", "float32", "complex64"])
@pytest.mark.parametrize(
    "shape,axis",
    [((7,), -1), ((3, 4), 0), ((3, 4), -1), ((2, 3, 4), 1)],
)
def test_lexsort_axes_duplicates_and_dtype(jittorb, jittor_device, dtype, shape, axis):
    rng = np.random.default_rng(41)
    keys = []
    for _ in range(3):
        key = rng.integers(-2, 3, size=shape).astype(dtype)
        if dtype == "complex64":
            key += 1j * rng.integers(-1, 2, size=shape)
        elif dtype == "int64":
            key += 2**40
        keys.append(key)
    _check(jittorb, jittor_device, tuple(keys), axis)


@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("complex_keys", [False, True])
def test_lexsort_nan_inf_and_signed_zero(jittorb, jittor_device, axis, complex_keys):
    primary = np.asarray([0.0, np.nan, -np.inf, -0.0, np.inf, 1.0, np.nan, 1.0])
    if complex_keys:
        primary = np.asarray(
            [
                complex(0, 2),
                complex(np.nan, 1),
                complex(2, np.nan),
                complex(-0.0, 2),
                complex(np.inf, 1),
                complex(-np.inf, 2),
                complex(np.nan, np.nan),
                complex(np.nan, -1),
            ],
            dtype=np.complex128,
        )
    secondary = np.asarray([2, 1, 1, 1, 0, 2, 0, 2], dtype=primary.dtype)
    keys = tuple(np.stack([key, key[::-1]]) for key in (secondary, primary))
    _check(jittorb, jittor_device, keys, axis)


@pytest.mark.parametrize(
    "shape,axis", [((0,), 0), ((2, 0, 3), 1), ((2, 0, 3), 0), ((), -1)]
)
def test_lexsort_empty_and_scalar(jittorb, jittor_device, shape, axis):
    _check(jittorb, jittor_device, (np.zeros(shape, dtype=np.float32),), axis)


def test_lexsort_boolean_keys(jittorb, jittor_device):
    primary = np.asarray([[True, False, True, False], [False, True, True, False]])
    _check(jittorb, jittor_device, (primary[:, ::-1], primary), -1)


def test_lexsort_rejects_invalid_inputs(jittorb):
    x = jittorb.convert_to_tensor(np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="at least one"):
        jittorb.lexsort(())
    with pytest.raises(ValueError, match="identical shapes"):
        jittorb.lexsort((x, x.reshape((3, 2))))
    for axis in (2, -3):
        with pytest.raises(ValueError, match="axis"):
            jittorb.lexsort((x,), axis=axis)
    with pytest.raises(TypeError):
        jittorb.lexsort((x,), axis=0.5)
