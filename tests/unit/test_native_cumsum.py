"""Opt-in scan batching: values, dtype promotion and first-order AD only."""

import jittor as jt
import numpy as np
import pytest


def _scan_reference(data, axis, batch_shape):
    samples = data.reshape((-1,) + data.shape[len(batch_shape) :])
    cumulative = [np.cumsum(sample, axis=axis) for sample in samples]
    gradients = []
    for sample, scanned in zip(samples, cumulative):
        dim = 0 if axis is None else axis
        reverse_sum = np.flip(np.cumsum(np.flip(scanned, dim), axis=dim), dim)
        gradients.append((2 * reverse_sum).reshape(sample.shape))
    return (
        np.stack(cumulative).reshape(batch_shape + cumulative[0].shape),
        np.stack(gradients).reshape(data.shape),
    )


def _check(backend, device, value, expected):
    assert tuple(value.shape) == expected.shape
    assert backend.dtype(value) == str(expected.dtype)
    value.sync()
    if expected.size:
        assert backend.device(value) == (
            "gpu:0" if device in ("cuda", "acl") else "cpu"
        )
    tolerance = 2e-12 if expected.dtype in (np.float64, np.complex128) else 3e-6
    np.testing.assert_allclose(
        backend.numpy(value), expected, atol=tolerance, rtol=tolerance
    )


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("axis", [None, -1, 0])
@pytest.mark.parametrize("nested", [False, True])
def test_native_cumsum_values_and_first_gradient(
    jittorb, jittor_device, dtype, axis, nested
):
    batch_shape = (2, 3) if nested else (3,)
    shape = batch_shape + (2, 3)
    data = (np.arange(np.prod(shape)).reshape(shape) / 17 - 0.4).astype(dtype)
    if "complex" in dtype:
        data += (0.2j * data[..., ::-1] + 0.1j).astype(dtype)
    expected, expected_gradient = _scan_reference(data, axis, batch_shape)
    calls = []

    def scan(sample):
        calls.append(tuple(sample.shape))
        return jittorb.cumsum(sample, axis)

    mapped = jittorb.vmap(scan, native=True)
    if nested:
        mapped = jittorb.vmap(mapped, native=True)
    x = jittorb.convert_to_tensor(data)
    value = mapped(x)
    assert calls == [(2, 3)]
    calls.clear()

    def loss(inputs):
        scanned = mapped(inputs)
        return jittorb.sum(jittorb.real(scanned * jittorb.conj(scanned)))

    gradient = jittorb.grad(loss)(x)
    assert calls == [(2, 3)]
    # Check both devices before host fetches change storage residency.
    for tensor in (value, gradient):
        tensor.sync()
        assert jittorb.device(tensor) == (
            "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
        )
    _check(jittorb, jittor_device, value, expected)
    _check(jittorb, jittor_device, gradient, expected_gradient)


@pytest.mark.parametrize("dtype", ["bool", "int32", "uint32"])
@pytest.mark.parametrize("axis", [None, -1, 0])
def test_native_cumsum_promotes_integer_and_boolean_inputs(
    jittorb, jittor_device, dtype, axis
):
    if dtype == "bool":
        data = (np.arange(12).reshape(2, 2, 3) % 3 != 0).astype(dtype)
    else:
        data = np.full((2, 2, 3), 2**30, dtype=dtype)
    expected = np.stack(
        [np.cumsum(sample, axis=axis, dtype=np.int64) for sample in data]
    )
    result = jittorb.vmap(lambda sample: jittorb.cumsum(sample, axis), native=True)(
        jittorb.convert_to_tensor(data)
    )
    assert jittorb.dtype(result) == "int64"
    result.sync()
    assert jittorb.device(result) == (
        "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
    )
    np.testing.assert_array_equal(jittorb.numpy(result), expected)


@pytest.mark.parametrize("axis", [None, -1, 0])
def test_native_cumsum_logical_scalars(jittorb, jittor_device, axis):
    data = np.array([0.3, -0.2, 0.7], dtype=np.float32)
    result = jittorb.vmap(lambda sample: jittorb.cumsum(sample, axis), native=True)(
        jittorb.convert_to_tensor(data)
    )
    expected = data[:, None] if axis is None else data
    _check(jittorb, jittor_device, result, expected)


def test_native_cumsum_validates_logical_axis(jittorb):
    x = jittorb.convert_to_tensor(np.ones((2, 2, 3), dtype=np.float32))
    for axis in (-3, 2):
        with pytest.raises(ValueError, match="axis is out of range"):
            jittorb.vmap(lambda sample: jittorb.cumsum(sample, axis), native=True)(x)
    for axis in (True, 0.5, "0"):
        with pytest.raises(TypeError, match="axis must be an integer"):
            jittorb.vmap(lambda sample: jittorb.cumsum(sample, axis), native=True)(x)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("component", ["real", "imag"])
@pytest.mark.parametrize("special", [np.inf, np.nan])
def test_native_cumsum_nonfinite_components_do_not_mix(
    jittorb, jittor_device, dtype, component, special
):
    data = np.empty((2, 3), dtype=dtype)
    data.real = np.arange(6).reshape(2, 3) + 1
    data.imag = 0.5
    getattr(data, component)[0, 0] = special
    expected = np.cumsum(data, axis=1)
    value = jittorb.vmap(lambda x: jittorb.cumsum(x, -1), native=True)(
        jittorb.convert_to_tensor(data)
    )
    value.sync()
    assert jittorb.device(value) == (
        "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
    )
    actual = jittorb.numpy(value)
    np.testing.assert_array_equal(actual.real, expected.real)
    np.testing.assert_array_equal(actual.imag, expected.imag)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("axis", [None, -1])
@pytest.mark.parametrize("nesting", [0, 1, 2])
@pytest.mark.parametrize("materialized", [False, True])
@pytest.mark.parametrize("placement_kind", ["host-copy", "explicit-cpu"])
def test_cumsum_cpu_accumulation_uses_input_device_under_cuda(
    jittorb,
    jittor_device,
    monkeypatch,
    dtype,
    axis,
    nesting,
    materialized,
    placement_kind,
):
    if jittor_device != "cuda":
        pytest.skip("CPU inputs under an ambient CUDA runtime require the CUDA profile")
    data = np.full((2, 3, 4099), 0.03, dtype=dtype)
    if np.iscomplexobj(data):
        data.imag = 0.03
    if placement_kind == "host-copy":
        # .cpu() stages bytes on the host, but preserves CUDA execution intent.
        x = jittorb.convert_to_tensor(data).cpu()
    else:
        placement = jt.core._set_construction_placement(0, 0)
        try:
            x = jittorb.convert_to_tensor(data)
        finally:
            jt.core._restore_construction_placement(placement)
        assert x.placement_backend == 0
    if materialized:
        x.sync()
        assert x.location() == "cpu"
    else:
        assert x.location() == "none"
        assert jittorb.device(x) == "cpu"
        if placement_kind == "host-copy":
            assert x.device == "cpu"
    assert jt.flags.use_cuda == 1
    execution_backend = "cpu" if placement_kind == "explicit-cpu" else "cuda"
    assert jt.core.dispatch_context([x])[0] == execution_backend
    cast = jittorb.cast
    calls = []

    def checked_cast(value, target):
        calls.append(str(target))
        return cast(value, target)

    # Do not replace jt.cumsum: native vmap installs its wrappers once, and
    # pytest restoring a pre-install entry point would invalidate that state.
    monkeypatch.setattr(jittorb, "cast", checked_cast)

    def scan(value):
        return jittorb.cumsum(value, axis)

    mapped = scan
    for _ in range(nesting):
        mapped = jittorb.vmap(mapped, native=True)
    result = mapped(x)
    result.sync()
    assert result.location() == ("cpu" if execution_backend == "cpu" else "device")
    assert jt.flags.use_cuda == 1
    accumulator = (
        ("complex128" if dtype == "complex64" else "float64")
        if execution_backend == "cpu"
        else dtype
    )
    assert calls == ([accumulator, dtype] if execution_backend == "cpu" else [])
    wide = data.astype(np.complex128 if np.iscomplexobj(data) else np.float64)
    if nesting == 0:
        expected = np.cumsum(wide, axis=axis)
    elif nesting == 1:
        expected = np.stack([np.cumsum(sample, axis=axis) for sample in wide])
    else:
        expected = np.stack(
            [np.stack([np.cumsum(row, axis=axis) for row in sample]) for sample in wide]
        )
    expected = expected.astype(dtype)
    assert tuple(result.shape) == expected.shape
    assert str(result.dtype) == dtype
    np.testing.assert_allclose(jittorb.numpy(result), expected, atol=2e-6, rtol=2e-5)
