"""Creation precision and reduction contracts, including empty/scalar tensors."""

import numpy as np
import pytest


@pytest.mark.reference
@pytest.mark.parametrize(
    "data,form",
    [
        (np.asarray(True), "python"),
        (np.asarray(2**40 + 1, np.int64), "python"),
        (np.asarray(0.7, np.float64), "python"),
        (np.asarray(0.7 + 0.2j, np.complex128), "python"),
        (np.asarray([1, 2**40 + 1], np.int64), "python"),
        (np.asarray([[1.0, -0.7]], np.float64), "python"),
        (np.asarray([1 + 0j, 0.7 + 0.2j], np.complex128), "python"),
        (np.empty((0,), np.float64), "python"),
        (np.empty((2, 0), np.float64), "python"),
        (np.asarray(0.7, np.float64), "numpy_scalar"),
        (np.asarray(2**40 + 1, np.int64), "numpy_scalar"),
        (np.asarray([0.7, -0.2], np.float64), "numpy_list"),
        (np.asarray([1, 2], np.int32), "numpy_list"),
        (np.asarray([0.7 + 0.2j], np.complex128), "numpy_list"),
        (np.arange(6, dtype=np.float64).reshape(2, 3), "numpy"),
    ],
)
def test_tensor_conversion_defaults(jittorb, pytorch_reference, data, form):
    expected, _ = pytorch_reference(
        "tensor_conversion", {"data": data, "form": np.asarray(form)}
    )
    if form == "python":
        original = data.tolist()
    elif form == "numpy_scalar":
        original = data[()]
    elif form == "numpy_list":
        original = list(data)
    else:
        original = data
    actual = jittorb.convert_to_tensor(original)
    assert jittorb.dtype(actual) == str(expected["value"].dtype)
    assert tuple(actual.shape) == expected["value"].shape
    np.testing.assert_array_equal(jittorb.numpy(actual), expected["value"])
    assert jittorb.convert_to_tensor(actual) is actual


def test_tensor_conversion_negative_stride_values(jittorb):
    # NPZ transport discards strides; this is a NumPy value check, not a claim
    # that PyTorch accepts the same negative-stride host layout.
    original = np.arange(6, dtype=np.float64).reshape(2, 3)[:, ::-1]
    actual = jittorb.convert_to_tensor(original)
    assert jittorb.dtype(actual) == "float64"
    np.testing.assert_array_equal(jittorb.numpy(actual), original)


@pytest.mark.reference
@pytest.mark.parametrize("operation", ["sum", "mean", "std"])
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("axes,keepdims", [((), False), ((0, -1), True)])
def test_reductions_values_and_gradients(
    jittorb, pytorch_reference, jittor_device, operation, dtype, axes, keepdims
):
    data = np.arange(12, dtype=np.float32).reshape(2, 2, 3) * 0.2 - 0.7
    if "complex" in dtype:
        data = data + 1j * (0.3 - data * 0.4)
    data = data.astype(dtype)
    if operation == "std" and not axes:
        x = jittorb.convert_to_tensor(data)
        analytic = (data - data.mean()) / (data.size * data.std())
        actual = jittorb.grad(lambda value: jittorb.std(value, axis=()))(x)
        np.testing.assert_allclose(jittorb.numpy(actual), analytic, atol=2e-6)
    _compare_reduction(
        jittorb, pytorch_reference, jittor_device, data, operation, axes, keepdims, True
    )


@pytest.mark.reference
@pytest.mark.parametrize(
    "data,operation,axes,gradient",
    [
        (np.asarray(0.7, np.float32), "sum", (0,), True),
        (np.asarray(0.7, np.float32), "mean", (-1,), True),
        (np.ones((2, 3), np.float32), "std", (1,), True),
        (np.ones((2, 3), np.complex64) * (1 + 2j), "std", (1,), True),
        (np.ones((2, 3), np.int32) * 2**30, "sum", (1,), False),
        (np.asarray([[True, False, True]]), "sum", (1,), False),
        (np.empty((2, 0, 3), np.float32), "sum", (1,), False),
        (np.empty((2, 0, 3), np.float32), "mean", (1,), False),
        (np.empty((2, 0, 3), np.float32), "std", (1,), False),
        (np.empty((2, 0, 3), np.complex64), "mean", (1,), False),
        (np.empty((2, 0, 3), np.complex64), "std", (1,), False),
    ],
)
def test_reduction_scalar_empty_and_integer_boundaries(
    jittorb, pytorch_reference, jittor_device, data, operation, axes, gradient
):
    _compare_reduction(
        jittorb,
        pytorch_reference,
        jittor_device,
        data,
        operation,
        axes,
        False,
        gradient,
    )


def _compare_reduction(
    backend, reference, device, data, operation, axes, keepdims, gradient
):
    expected, _ = reference(
        "tensor_array_contract",
        {
            "data": data,
            "operation": np.asarray(operation),
            "axes": np.asarray(axes, np.int64),
            "keepdims": np.asarray(keepdims),
            "gradient": np.asarray(gradient),
        },
    )
    x = backend.convert_to_tensor(data)
    method = getattr(backend, operation)
    actual = {"value": method(x, axis=axes, keepdims=keepdims)}
    if gradient:
        actual["gradient"] = backend.grad(
            lambda value: backend.sum(
                backend.real(method(value, axis=axes, keepdims=keepdims))
            )
        )(x)
    for name, value in actual.items():
        assert backend.dtype(value) == str(expected[name].dtype), name
        assert tuple(value.shape) == expected[name].shape, name
        value.sync()
        if expected[name].size:
            assert backend.device(value) == ("gpu:0" if device == "cuda" else "cpu")
        array = backend.numpy(value)
        if np.iscomplexobj(expected[name]):
            # equal_nan alone treats a NaN in either complex component as equal.
            np.testing.assert_array_equal(
                np.isnan(array.real), np.isnan(expected[name].real)
            )
            np.testing.assert_array_equal(
                np.isnan(array.imag), np.isnan(expected[name].imag)
            )
        np.testing.assert_allclose(
            array, expected[name], rtol=2e-5, atol=2e-6, equal_nan=True
        )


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
