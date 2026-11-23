"""Population standard deviation without input-dtype squared overflow/underflow."""

import numpy as np
import pytest


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("scale", [1e-30, 1e20, 1e37])
@pytest.mark.parametrize("axes,keepdims", [((1,), False), ((0, -1), True)])
def test_std_extreme_scale_values_and_gradients(
    jittorb, jittor_device, pytorch_reference, dtype, scale, axes, keepdims
):
    data = np.array([[0.2, -0.5, 0.8], [-0.7, 0.4, 0.1]], np.float64)
    if "complex" in dtype:
        data = data + 1j * np.array([[0.6, 0.4, -0.3], [0.2, -0.5, 0.7]])
    data = (data * scale).astype(dtype)
    _compare(jittorb, jittor_device, pytorch_reference, data, axes, keepdims)


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize(
    "data,axes,keepdims",
    [
        (np.asarray(1e30), (), False),
        (np.full((2, 3), 1e30), (1,), True),
        (np.full((2, 7), -1e30), (1,), False),
        (np.zeros((2, 3)), (1,), False),
        (np.empty((2, 0, 3)), (1,), True),
        (np.empty((2, 0, 3)), (0,), False),
    ],
)
def test_std_stability_scalar_constant_and_empty(
    jittorb, jittor_device, pytorch_reference, dtype, data, axes, keepdims
):
    _compare(
        jittorb,
        jittor_device,
        pytorch_reference,
        data.astype(dtype),
        axes,
        keepdims,
    )


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_std_scaled_expression_preserves_second_derivative(
    jittorb, pytorch_reference, dtype
):
    data = np.array([0.4, -0.7, 0.2], dtype=dtype)
    direction = np.array([-0.2, 0.4, 0.7], dtype=dtype)
    if "complex" in dtype:
        data += np.array([0.3j, -0.1j, 0.6j], dtype=dtype)
        direction += np.array([0.2j, -0.5j, 0.1j], dtype=dtype)
    expected, _ = pytorch_reference(
        "std_stability",
        {
            "data": data,
            "direction": direction,
            "axes": np.asarray([0], np.int64),
            "keepdims": np.asarray(False),
        },
    )
    x = jittorb.convert_to_tensor(data)
    tangent = jittorb.convert_to_tensor(direction)
    first = jittorb.grad(lambda value: jittorb.std(value, axis=(0,)))
    second = jittorb.grad(
        lambda value: jittorb.sum(jittorb.real(jittorb.conj(first(value)) * tangent))
    )(x)
    np.testing.assert_allclose(jittorb.numpy(second), expected["second"], atol=3e-6)


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_std_large_offset_small_spread(
    jittorb, jittor_device, pytorch_reference, dtype
):
    data = 1e20 * (1 + np.array([0, 1e-6, 2e-6], np.float64))
    if "complex" in dtype:
        data = data + 1j * (1e20 * (1 + np.array([2e-6, 1e-6, 0])))
    _compare(
        jittorb,
        jittor_device,
        pytorch_reference,
        data.astype(dtype),
        (0,),
        False,
    )


def _compare(backend, device, reference, data, axes, keepdims):
    expected, _ = reference(
        "std_stability",
        {
            "data": data,
            "axes": np.asarray(axes, np.int64),
            "keepdims": np.asarray(keepdims),
        },
    )
    x = backend.convert_to_tensor(data)
    wide_data = data.astype(np.complex128 if np.iscomplexobj(data) else np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        analytic_value = np.std(wide_data, axis=axes or None, keepdims=keepdims)
    np.testing.assert_allclose(
        expected["value"], analytic_value, rtol=2e-5, atol=0, equal_nan=True
    )
    actual = {
        "value": backend.std(x, axes, keepdims),
        "gradient": backend.grad(lambda a: backend.sum(backend.std(a, axes, keepdims)))(
            x
        ),
    }
    for name, value in actual.items():
        value.sync()
        assert backend.dtype(value) == str(expected[name].dtype)
        assert tuple(value.shape) == expected[name].shape
        if expected[name].size:
            assert backend.device(value) == ("gpu:0" if device == "cuda" else "cpu")
        # Relative-only std comparison must not accept zero for tiny nonzero std.
        np.testing.assert_allclose(
            backend.numpy(value),
            expected[name],
            rtol=2e-5,
            atol=2e-6 if name == "gradient" else 0,
            equal_nan=True,
        )
