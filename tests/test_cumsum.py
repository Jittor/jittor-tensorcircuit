"""Device-resident inclusive prefix-sum fallback and differentiation contracts."""

import jittor as jt
import numpy as np
import pytest


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64"])
@pytest.mark.parametrize("axis", [None, 0, -1])
def test_cumsum_values_first_and_second_gradients(
    jittorb, jittor_device, pytorch_reference, dtype, axis
):
    data = np.array([[0.2, -0.3, 0.1], [0.5, 0.1, -0.2]], dtype=dtype)
    if "complex" in dtype:
        data += np.array([[0.1j, -0.2j, 0.3j], [-0.2j, 0.1j, 0.2j]], dtype=dtype)
    _compare(jittorb, jittor_device, pytorch_reference, data, axis, 2)


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64"])
def test_cumsum_long_rows(jittorb, jittor_device, pytorch_reference, dtype):
    # Exceed the native CUB row kernel's 1024 threads * 4 items tile.
    data = np.linspace(0.01, 0.02, 8198).reshape(2, 4099).astype(dtype)
    if "complex" in dtype:
        data += 0.03j
    _compare(jittorb, jittor_device, pytorch_reference, data, 1, 1)


@pytest.mark.reference
@pytest.mark.parametrize(
    "data,axis",
    [
        (np.asarray(0.7, np.float64), None),
        (np.asarray(0.7, np.float64), 0),
        (np.asarray(0.7, np.float64), -1),
        (np.array([[2**30, 2**30, 2**30]], np.int32), 1),
        (np.array([[True, False], [True, True]]), None),
        (np.empty((2, 0), np.float32), 1),
        (np.empty((0, 3), np.complex64), 0),
        (np.array([[0.2], [0.7]], np.float64), 1),
    ],
)
def test_cumsum_scalar_empty_and_integer_shapes(
    jittorb, jittor_device, pytorch_reference, data, axis
):
    _compare(jittorb, jittor_device, pytorch_reference, data, axis, 0)


def test_cumsum_rejects_invalid_axes_and_inputs(jittorb):
    x = jittorb.convert_to_tensor(np.ones((2, 3), np.float32))
    for axis in (2, -3):
        with pytest.raises((ValueError, IndexError)):
            jittorb.cumsum(x, axis)
    for axis in (True, 0.5, "0", (0,), [0]):
        with pytest.raises(TypeError):
            jittorb.cumsum(x, axis)
    with pytest.raises(TypeError):
        jittorb.cumsum(np.ones((2, 3), np.float32))


def test_cumsum_does_not_call_native_scan_or_numpy_code(jittorb, monkeypatch):
    def unsupported(*args, **kwargs):
        pytest.fail(
            "the differentiable fallback must not call native cumsum/numpy_code"
        )

    x = jittorb.convert_to_tensor(np.array([[0.2, 0.3], [0.1, 0.5]], np.float64))
    monkeypatch.setattr(jt, "cumsum", unsupported)
    monkeypatch.setattr(jt, "numpy_code", unsupported)
    result = jittorb.cumsum(x, 1)
    np.testing.assert_allclose(jittorb.numpy(result), [[0.2, 0.5], [0.1, 0.6]])


def _compare(backend, device, reference, data, axis, order):
    direction = np.full(data.shape, 0.3, dtype=data.dtype)
    if np.iscomplexobj(direction):
        direction += 0.2j
    expected, _ = reference(
        "cumsum_contract",
        {
            "data": data,
            "axis": np.asarray([] if axis is None else [axis], np.int64),
            "order": np.asarray(order),
            "direction": direction,
        },
    )
    x = backend.convert_to_tensor(data)
    actual = {"value": backend.cumsum(x, axis)}

    def loss(value):
        cumulative = backend.cumsum(value, axis)
        return backend.sum(backend.real(backend.conj(cumulative) * cumulative))

    if order:
        first = backend.grad(loss)
        actual["gradient"] = first(x)
        if order > 1:
            tangent = backend.convert_to_tensor(direction)
            actual["second"] = backend.grad(
                lambda value: backend.sum(
                    backend.real(backend.conj(first(value)) * tangent)
                )
            )(x)
    for name, value in actual.items():
        value.sync()
        assert backend.dtype(value) == str(expected[name].dtype), name
        assert tuple(value.shape) == expected[name].shape, name
        if expected[name].size:
            assert backend.device(value) == ("gpu:0" if device == "cuda" else "cpu")
        atol, rtol = (2e-12, 2e-12) if data.dtype == np.float64 else (2e-6, 2e-5)
        np.testing.assert_allclose(
            backend.numpy(value), expected[name], atol=atol, rtol=rtol, err_msg=name
        )
