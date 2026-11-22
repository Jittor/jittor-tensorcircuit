"""Device-resident native prefix sums and differentiation contracts."""

import jittor as jt
import numpy as np
import pytest


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("axis", [None, 0, -1])
def test_cumsum_values_first_and_second_gradients(
    jittorb, jittor_device, pytorch_reference, dtype, axis
):
    data = np.array([[0.2, -0.3, 0.1], [0.5, 0.1, -0.2]], dtype=dtype)
    if "complex" in dtype:
        data += np.array([[0.1j, -0.2j, 0.3j], [-0.2j, 0.1j, 0.2j]], dtype=dtype)
    _compare(jittorb, jittor_device, pytorch_reference, data, axis, 2)


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_cumsum_long_rows(jittorb, jittor_device, pytorch_reference, dtype):
    # Exceed the native CUB row kernel's 1024 threads * 4 items tile.
    data = np.linspace(0.01, 0.02, 8198).reshape(2, 4099).astype(dtype)
    if "complex" in dtype:
        data += 0.03j
    _compare(jittorb, jittor_device, pytorch_reference, data, 1, 1)


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_cumsum_long_constants_keep_accumulation_precision(
    jittorb, jittor_device, pytorch_reference, dtype
):
    data = np.full((2, 4099), 0.03, dtype=dtype)
    if np.iscomplexobj(data):
        data.imag = 0.03
    _compare(jittorb, jittor_device, pytorch_reference, data, 1, 2)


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
        (np.empty((2, 0, 3), np.complex128), None),
        (np.empty((0, 2, 3), np.float64), -1),
        (np.empty((2, 0, 3), np.float32), -3),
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


def test_cumsum_uses_native_scan_without_numpy_code(jittorb, monkeypatch):
    native = jt.cumsum
    calls = []

    def scan(value, dim=None):
        calls.append((tuple(value.shape), dim, value._storage_is_contiguous()))
        return native(value, dim)

    def unsupported(*args, **kwargs):
        pytest.fail("the native scan must not call numpy_code")

    x = jittorb.convert_to_tensor(np.array([[0.2, 0.3], [0.1, 0.5]], np.float64))
    monkeypatch.setattr(jt, "cumsum", scan)
    monkeypatch.setattr(jt, "numpy_code", unsupported)
    result = jittorb.cumsum(x, 1)
    assert calls == [((2, 2), 1, True)]
    np.testing.assert_allclose(jittorb.numpy(result), [[0.2, 0.5], [0.1, 0.6]])


def _adjoint_scan(value, axis):
    return np.flip(np.cumsum(np.flip(value, axis=axis), axis=axis), axis=axis)


def _assert_scan(backend, device, value, expected):
    value.sync()
    assert tuple(value.shape) == expected.shape
    assert backend.dtype(value) == str(expected.dtype)
    if expected.size:
        assert backend.device(value) == ("gpu:0" if device == "cuda" else "cpu")
    tolerance = 2e-11 if expected.dtype in (np.float64, np.complex128) else 3e-5
    np.testing.assert_allclose(
        backend.numpy(value), expected, rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("axis", [None, 0, -1])
@pytest.mark.parametrize("layout", ["slice", "transpose", "reverse", "broadcast"])
def test_cumsum_view_values_and_base_gradients(
    jittorb, jittor_device, dtype, axis, layout
):
    data = (np.arange(24).reshape(4, 6) / 31 - 0.3).astype(dtype)
    if np.iscomplexobj(data):
        data += (0.2j * data[::-1] + 0.1j).astype(dtype)
    base = jittorb.convert_to_tensor(data)
    if layout == "slice":
        value, reference = base[:, ::2], data[:, ::2]
    elif layout == "transpose":
        with jt.flag_scope(transpose_storage_view=1):
            value = base.transpose((1, 0))
        reference = data.T
    elif layout == "reverse":
        value, reference = base[:, ::-1], data[:, ::-1]
    else:
        value = base[:1].broadcast((4, 6))
        reference = np.broadcast_to(data[:1], (4, 6))
    if layout != "reverse":
        assert not value._storage_is_contiguous()
    cumulative = jittorb.cumsum(value, axis)
    expected = np.cumsum(reference, axis=axis)
    gradient = jt.grad(jittorb.sum(jittorb.real(cumulative * cumulative.conj())), base)
    view_gradient = (2 * _adjoint_scan(expected, 0 if axis is None else axis)).reshape(
        reference.shape
    )
    if layout == "slice":
        base_gradient = np.zeros_like(data)
        base_gradient[:, ::2] = view_gradient
    elif layout == "transpose":
        base_gradient = view_gradient.T
    elif layout == "reverse":
        base_gradient = view_gradient[:, ::-1]
    else:
        base_gradient = np.zeros_like(data)
        base_gradient[:1] = view_gradient.sum(axis=0, keepdims=True)
    # Complete both graph/device checks before either host transfer.
    for tensor in (cumulative, gradient):
        tensor.sync()
        assert jittorb.device(tensor) == ("gpu:0" if jittor_device == "cuda" else "cpu")
    _assert_scan(jittorb, jittor_device, cumulative, expected)
    _assert_scan(jittorb, jittor_device, gradient, base_gradient)


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
@pytest.mark.parametrize("layout", ["transpose", "broadcast"])
def test_cumsum_noncontiguous_output_cotangent(jittorb, jittor_device, dtype, layout):
    data = (np.arange(24).reshape(2, 3, 4) / 31 - 0.3).astype(dtype)
    x = jittorb.convert_to_tensor(data)
    with jt.flag_scope(transpose_storage_view=1):
        value = jittorb.cumsum(x, -1)
        if layout == "transpose":
            viewed = value.transpose((0, 2, 1))
            weights = np.linspace(0.1, 0.8, 24).reshape(2, 4, 3).astype(dtype)
            expected_seed = weights.transpose(0, 2, 1)
        else:
            viewed = jittorb.sum(value, axis=1)
            weights = np.linspace(0.1, 0.8, 8).reshape(2, 4).astype(dtype)
            expected_seed = np.broadcast_to(weights[:, None, :], data.shape)
        if np.iscomplexobj(weights):
            weights += 0.13j
        loss = jittorb.real(
            jittorb.sum(viewed * jittorb.conj(jittorb.convert_to_tensor(weights)))
        )
        seed, gradient = jt.grad(loss, [value, x])
    assert not seed._storage_is_contiguous()
    for tensor in (seed, gradient):
        tensor.sync()
        assert jittorb.device(tensor) == ("gpu:0" if jittor_device == "cuda" else "cpu")
    _assert_scan(jittorb, jittor_device, seed, expected_seed)
    _assert_scan(jittorb, jittor_device, gradient, _adjoint_scan(expected_seed, -1))


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_cumsum_quartic_third_derivative(jittorb, jittor_device, dtype, axis):
    arrays = []
    for offset in (0.1, 0.2, 0.3):
        array = (np.arange(24).reshape(2, 3, 4) / 100 + offset).astype(dtype)
        if np.iscomplexobj(array):
            array += (0.2j * array[..., ::-1]).astype(dtype)
        arrays.append(array)
    data, direction, second_direction = arrays
    x, v, w = [jittorb.convert_to_tensor(array) for array in arrays]

    def inner(left, right):
        return jittorb.sum(jittorb.real(left.conj() * right))

    def loss(value):
        cumulative = jittorb.cumsum(value, axis)
        magnitude = jittorb.real(cumulative.conj() * cumulative)
        return jittorb.sum(magnitude * magnitude)

    first = jittorb.grad(loss)
    second = jittorb.grad(lambda value: inner(first(value), v))
    third = jittorb.grad(lambda value: inner(second(value), w))
    actual = (jittorb.cumsum(x, axis), first(x), second(x), third(x))
    y, sv, sw = [np.cumsum(array, axis=axis) for array in arrays]
    magnitude = np.real(y.conj() * y)
    mixed = np.real(y.conj() * sv)
    expected = (
        y,
        _adjoint_scan(4 * magnitude * y, axis),
        _adjoint_scan(4 * magnitude * sv + 8 * mixed * y, axis),
        _adjoint_scan(
            8
            * (np.real(y.conj() * sw) * sv + mixed * sw + np.real(sv.conj() * sw) * y),
            axis,
        ),
    )
    for tensor in actual:
        tensor.sync()
        assert jittorb.device(tensor) == ("gpu:0" if jittor_device == "cuda" else "cpu")
    for tensor, reference in zip(actual, expected):
        _assert_scan(jittorb, jittor_device, tensor, reference.astype(dtype))


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("axis", [0, 1])
def test_cumsum_nonfinite_components_remain_independent(
    jittorb, jittor_device, dtype, axis
):
    data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=dtype)
    if np.iscomplexobj(data):
        data.imag = np.arange(9).reshape(3, 3) / 10
        data.real[0, 1], data.imag[1, 0] = np.inf, -np.inf
        data.real[2, 2] = np.nan
    else:
        data[0, 1], data[1, 0], data[2, 2] = np.inf, -np.inf, np.nan
    with np.errstate(invalid="ignore"):
        expected = np.cumsum(data, axis=axis)
    result = jittorb.cumsum(jittorb.convert_to_tensor(data), axis)
    _assert_scan(jittorb, jittor_device, result, expected)
    actual = jittorb.numpy(result)
    # Complex equal_nan alone can hide a corrupted finite component when the
    # other component is NaN; check the two IEEE propagation paths separately.
    np.testing.assert_allclose(actual.real, expected.real, rtol=3e-6, atol=3e-6)
    if np.iscomplexobj(data):
        np.testing.assert_allclose(actual.imag, expected.imag, rtol=3e-6, atol=3e-6)


@pytest.mark.parametrize(
    "dtype",
    ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"],
)
def test_cumsum_all_integer_inputs_promote_to_int64(jittorb, jittor_device, dtype):
    data = (np.arange(15).reshape(3, 5) % 4).astype(dtype)
    if dtype in ("int32", "int64", "uint32", "uint64"):
        data += np.array(2**30, dtype=dtype)
    result = jittorb.cumsum(jittorb.convert_to_tensor(data), -1)
    expected = np.cumsum(data, axis=-1, dtype=np.int64)
    _assert_scan(jittorb, jittor_device, result, expected)
    np.testing.assert_array_equal(jittorb.numpy(result), expected)


@pytest.mark.parametrize("constant", [1.0, 0.03])
def test_cumsum_float16_uses_wide_accumulation(jittorb, jittor_device, constant):
    data = np.full((2, 4099), constant, dtype=np.float16)
    value = jittorb.cumsum(jittorb.convert_to_tensor(data), -1)
    expected = np.cumsum(data.astype(np.float64), axis=-1).astype(np.float16)
    _assert_scan(jittorb, jittor_device, value, expected)
    np.testing.assert_array_equal(jittorb.numpy(value), expected)


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
@pytest.mark.parametrize("axis", [0, 1])
def test_cumsum_native_matches_previous_doubling_scan(
    jittorb, jittor_device, dtype, axis
):
    """Retain an independent composition oracle, not a runtime fallback."""
    data = np.linspace(-0.2, 0.6, 35).reshape(5, 7).astype(dtype)
    if np.iscomplexobj(data):
        data += (0.3j * data[::-1]).astype(dtype)
    x = jittorb.convert_to_tensor(data)
    previous = x
    offset = 1
    while offset < data.shape[axis]:
        coordinates = [f"i{dim}" for dim in range(data.ndim)]
        coordinates[axis] = f"i{axis}-{offset}"
        previous = (
            previous + previous.reindex(data.shape, coordinates, overflow_value=0)
        ).stop_fuse()
        offset *= 2
    native = jittorb.cumsum(x, axis)
    gradients = [
        jt.grad(jittorb.sum(jittorb.real(value.conj() * value)), x)
        for value in (native, previous)
    ]
    for value in (native, previous, *gradients):
        value.sync()
        assert jittorb.device(value) == ("gpu:0" if jittor_device == "cuda" else "cpu")
    expected = np.cumsum(data, axis=axis)
    for value in (native, previous):
        _assert_scan(jittorb, jittor_device, value, expected)
    expected_gradient = 2 * _adjoint_scan(expected, axis)
    for value in gradients:
        _assert_scan(jittorb, jittor_device, value, expected_gradient)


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
        atol, rtol = (
            (2e-12, 2e-12)
            if data.dtype in (np.float64, np.complex128)
            else (2e-6, 2e-5)
        )
        np.testing.assert_allclose(
            backend.numpy(value), expected[name], atol=atol, rtol=rtol, err_msg=name
        )
