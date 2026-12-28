"""Division contracts for native IEEE floor_divide and truncated fmod."""

import numpy as np
import pytest


def _operands(dtype, layout):
    # Values remain exact int64 throughout construction; a float32 detour would
    # discard the low bits that distinguish exact and nonexact division.
    base = 2**40 if dtype == "int64" else 0
    nonexact = base + (7.5 if dtype.startswith("float") else 7)
    exact = base + 8
    if layout == "vector":
        left = [-nonexact, -exact, nonexact, exact] * 2
        right = [2, 2, 2, 2, -2, -2, -2, -2]
    elif layout == "broadcast":
        left = [[-nonexact], [exact]]
        right = [[2, -2, 4, -4]]
    else:
        left, right = -nonexact, 2
    return np.asarray(left, dtype=dtype), np.asarray(right, dtype=dtype)


def _check_pairs(backend, pairs, device, *, signed_zero=False):
    for actual, expected in pairs:
        actual.sync()
        observed = (tuple(actual.shape), backend.dtype(actual), backend.device(actual))
        required = (
            expected.shape,
            str(expected.dtype),
            "gpu:0" if device in ("cuda", "acl") else "cpu",
        )
        if observed != required:
            raise RuntimeError(f"division tensor contract: {observed} != {required}")
    # Do not fetch any graph output to the host before all residency assertions.
    for actual, expected in pairs:
        actual_numpy = np.asarray(backend.numpy(actual))
        if np.issubdtype(expected.dtype, np.integer):
            np.testing.assert_array_equal(actual_numpy, expected)
        else:
            tolerance = 2e-6 if expected.dtype == np.float32 else 2e-12
            np.testing.assert_allclose(
                actual_numpy, expected, rtol=tolerance, atol=tolerance
            )
        if signed_zero:
            zeros = expected == 0
            np.testing.assert_array_equal(actual_numpy[zeros], expected[zeros])
            np.testing.assert_array_equal(
                np.signbit(actual_numpy[zeros]), np.signbit(expected[zeros])
            )


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("layout", ["vector", "broadcast", "scalar"])
def test_division_finite_values(jittorb, jittor_device, dtype, layout):
    left, right = _operands(dtype, layout)
    x, y = jittorb.convert_to_tensor(left), jittorb.convert_to_tensor(right)
    pairs = [
        (jittorb.floor_divide(x, y), np.asarray(np.floor_divide(left, right))),
        (jittorb.mod(x, y), np.asarray(np.fmod(left, right))),
    ]
    _check_pairs(jittorb, pairs, jittor_device)


def _unbroadcast(value, shape):
    while value.ndim > len(shape):
        value = value.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and value.shape[axis] != 1:
            value = value.sum(axis=axis, keepdims=True)
    return np.asarray(value).reshape(shape)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("layout", ["broadcast", "scalar"])
def test_mod_weighted_two_input_gradients(jittorb, jittor_device, dtype, layout):
    if layout == "broadcast":
        left = np.asarray([[-7.5], [8.5]], dtype=dtype)
        right = np.asarray([[2, -3, 4, -5]], dtype=dtype)
        weights = np.asarray(
            [[0.25, -1.5, 2, 0.75], [-0.5, 1.25, -2.5, 3]], dtype=dtype
        )
    else:
        left, right, weights = (
            np.asarray(value, dtype=dtype) for value in (-7.5, 2, -1.75)
        )
    # No exact quotient: fmod is locally x - trunc(x/y)*y, with derivatives
    # 1 and -trunc(x/y). Nonunit weights catch a missing upstream cotangent.
    quotient = np.trunc(left / right)
    assert np.all(left / right != quotient)
    expected_x = _unbroadcast(weights, left.shape)
    expected_y = _unbroadcast(-weights * quotient, right.shape)
    x, y, w = (jittorb.convert_to_tensor(value) for value in (left, right, weights))

    def loss(a, b):
        return jittorb.sum(jittorb.mod(a, b) * w)

    gradients = jittorb.grad(loss, argnums=(0, 1))(x, y)
    value = jittorb.mod(x, y)
    pairs = [
        (value, np.asarray(np.fmod(left, right))),
        (gradients[0], expected_x),
        (gradients[1], expected_y),
    ]
    _check_pairs(jittorb, pairs, jittor_device)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("operation", ["floor_divide", "mod"])
@pytest.mark.parametrize("case", ["signed-zero", "finite-over-inf", "decimal-divisor"])
def test_float_division_special_values(jittorb, jittor_device, dtype, operation, case):
    # Separate rounding/IEEE probes: exactly representable binary inputs do not
    # establish decimal-divisor, zero-sign or infinite-divisor behavior.
    if case == "signed-zero":
        left = np.asarray([0.0, -0.0, 0.0, -0.0, 4, -4, 4, -4], dtype=dtype)
        right = np.asarray([2, 2, -2, -2, 2, 2, -2, -2], dtype=dtype)
    elif case == "finite-over-inf":
        left = np.asarray([3, -3, 3, -3, 0.0, -0.0], dtype=dtype)
        right = np.asarray(
            [np.inf, np.inf, -np.inf, -np.inf, np.inf, np.inf], dtype=dtype
        )
    else:
        left = np.asarray([1, -1, 1, -1], dtype=dtype)
        right = np.asarray([0.1, 0.1, -0.1, -0.1], dtype=dtype)
    reference = np.fmod if operation == "mod" else np.floor_divide
    expected = np.asarray(reference(left, right))
    actual = getattr(jittorb, operation)(
        jittorb.convert_to_tensor(left), jittorb.convert_to_tensor(right)
    )
    _check_pairs(jittorb, [(actual, expected)], jittor_device, signed_zero=True)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_vmap_mod_shared_divisor_gradients(jittorb, jittor_device, dtype):
    left = np.asarray([[-4.5, -1.25, 3.75], [2.75, 5.5, -2.25]], dtype=dtype)
    right = np.asarray([1.25, -2.0, 1.5], dtype=dtype)
    weights = np.asarray([[0.5, 0.75, 1.0], [1.25, 1.5, 1.75]], dtype=dtype)
    x, y, w = map(jittorb.convert_to_tensor, (left, right, weights))
    calls = []

    def remainder(a, b):
        calls.append(1)
        return jittorb.mod(a, b)

    mapped = jittorb.vmap(remainder, vectorized_argnums=0, native=True)

    def loss(a, b):
        output = mapped(a, b)
        return jittorb.sum(output * w), output

    (value, output), (gx, gy) = jittorb.value_and_grad(
        loss, argnums=(0, 1), has_aux=True
    )(x, y)
    assert calls == [1]
    expected = np.fmod(left, right)
    _check_pairs(
        jittorb,
        [
            (output, expected),
            (value, np.asarray(np.sum(expected * weights), dtype=dtype)),
            (gx, weights),
            (gy, np.sum(-np.trunc(left / right) * weights, axis=0)),
        ],
        jittor_device,
    )


@pytest.mark.parametrize("operation", ["floor_divide", "mod"])
def test_integer_division_by_zero_raises_like_pytorch(jittorb, operation):
    # A native integer division by zero raises SIGFPE and kills the process;
    # PyTorchBackend raises RuntimeError("ZeroDivisionError") instead.
    x = jittorb.convert_to_tensor(np.asarray([7, 8], dtype=np.int64))
    y = jittorb.convert_to_tensor(np.asarray([2, 0], dtype=np.int64))
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        getattr(jittorb, operation)(x, y)
