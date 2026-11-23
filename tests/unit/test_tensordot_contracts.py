"""Tensor contraction values, differentiation and transform contracts."""

from contextlib import ExitStack
import json
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest


def _data(shape, dtype, offset=0):
    values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape) * 0.03
    values = values - 0.2 + offset
    if "complex" in dtype:
        values = values + 1j * (0.1 - 0.2 * values)
    return values.astype(dtype)


def _check(backend, result, expected, device):
    result.sync()
    assert tuple(result.shape) == expected.shape
    assert str(result.dtype) == str(expected.dtype)
    if expected.size:
        assert backend.device(result) == ("gpu:0" if device == "cuda" else "cpu")
    double = expected.dtype in (np.dtype("float64"), np.dtype("complex128"))
    np.testing.assert_allclose(
        backend.numpy(result),
        expected,
        rtol=1e-10 if double else 3e-5,
        atol=1e-11 if double else 3e-6,
    )


CASES = [
    ((2, 3, 4), (4, 5, 3), [[-1, 1], [0, -1]]),
    ((2, 3), (2, 3), [[0, 1], [0, 1]]),
    ((2, 3), (4,), [[], []]),
]


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("left,right,axes", CASES, ids=["permuted", "scalar", "outer"])
def test_tensordot_values_operand_and_public_gradients(
    jittorb, jittor_device, pytorch_reference, dtype, left, right, axes
):
    arrays = [_data(left, dtype), _data(right, dtype, 0.1)]
    expected, _ = pytorch_reference(
        "contraction_contract",
        {
            "operation": np.asarray("tensordot"),
            "specification": np.asarray(json.dumps(axes)),
            "count": np.asarray(2),
            "operand_0": arrays[0],
            "operand_1": arrays[1],
        },
    )
    operands = [jittorb.convert_to_tensor(x) for x in arrays]

    def apply(a, b):
        return jittorb.tensordot(a, b, axes)

    def loss(a, b):
        value = apply(a, b)
        return jittorb.sum(jittorb.real(value * jittorb.conj(value)))

    value = apply(*operands)
    gradients = jt.grad(
        jittorb.sum(jittorb.real(value * jittorb.conj(value))), operands
    )
    public_gradients = jittorb.grad(loss, (0, 1))(*operands)
    _check(jittorb, value, expected["value"], jittor_device)
    for results in (gradients, public_gradients):
        for index, gradient in enumerate(results):
            _check(jittorb, gradient, expected[f"gradient_{index}"], jittor_device)


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
def test_tensordot_hvp_and_alias_targets(jittorb, jittor_device, dtype):
    a, b, direction = [_data((3, 3), dtype, shift) for shift in (0, 0.1, 0.2)]
    x, y, tangent = [jittorb.convert_to_tensor(value) for value in (a, b, direction)]
    axes = [[1], [0]]

    def loss(left, right):
        value = jittorb.tensordot(left, right, axes)
        return jittorb.sum(jittorb.real(value * jittorb.conj(value)))

    first = jittorb.grad(lambda value: loss(value, y))
    hvp = jittorb.grad(
        lambda value: jittorb.sum(jittorb.real(first(value) * jittorb.conj(tangent)))
    )(x)
    _check(jittorb, hvp, 2 * (direction @ b) @ b.conj().T, jittor_device)
    independent = jittorb.grad(loss, (0, 1))(x, x)
    value = a @ a
    for actual, expected in zip(
        independent, (2 * value @ a.conj().T, 2 * a.conj().T @ value)
    ):
        _check(jittorb, actual, expected, jittor_device)


@pytest.mark.parametrize("storage_view", [0, 1])
@pytest.mark.parametrize("side", [0, 1])
def test_tensordot_transpose_keeps_operand_and_base_ad(
    jittorb, jittor_device, storage_view, side
):
    arrays = [_data((2, 3), "complex64"), _data((3, 4), "complex64", 0.1)]
    base = jittorb.convert_to_tensor(arrays[side].T.copy())
    with jt.flag_scope(transpose_storage_view=storage_view):
        transposed = base.transpose((1, 0))
    operands = [jittorb.convert_to_tensor(value) for value in arrays]
    operands[side] = transposed
    result = jittorb.tensordot(*operands, [[1], [0]])
    gradients = jt.grad(
        jittorb.sum(jittorb.real(result * jittorb.conj(result))),
        [*operands, base],
    )
    value = arrays[0] @ arrays[1]
    expected = [2 * value @ arrays[1].conj().T, 2 * arrays[0].conj().T @ value]
    for actual, reference in zip(
        (result, *gradients), (value, *expected, expected[side].T)
    ):
        _check(jittorb, actual, reference, jittor_device)


def test_tensordot_uses_current_shapes_and_axes(jittorb, jittor_device):
    a = jittorb.convert_to_tensor(_data((2, 3), "float32"))
    b = jittorb.convert_to_tensor(_data((3, 2), "float32"))
    axes = [[1], [0]]
    first = jittorb.tensordot(a, b, axes)
    _check(
        jittorb,
        first,
        _data((2, 3), "float32") @ _data((3, 2), "float32"),
        jittor_device,
    )
    # Identical Var identities can change shape after assign.
    a.assign(jittorb.convert_to_tensor(_data((4, 5), "float32")))
    b.assign(jittorb.convert_to_tensor(_data((5, 4), "float32")))
    second = jittorb.tensordot(a, b, axes)
    _check(
        jittorb,
        second,
        _data((4, 5), "float32") @ _data((5, 4), "float32"),
        jittor_device,
    )
    axes[0][0], axes[1][0] = 0, 1
    third = jittorb.tensordot(a, b, axes)
    _check(
        jittorb,
        third,
        _data((4, 5), "float32").T @ _data((5, 4), "float32").T,
        jittor_device,
    )


def test_tensordot_does_not_fetch_data(jittorb):
    a = jittorb.ones((2, 3, 4), dtype="complex64") * 0.2
    b = jittorb.ones((4, 5, 3), dtype="complex64") * 0.3
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(jt.Var, "numpy", side_effect=AssertionError("host fetch"))
        )
        stack.enter_context(
            patch.object(jt.Var, "item", side_effect=AssertionError("scalar fetch"))
        )
        stack.enter_context(
            patch.object(jt.Var, "sync", side_effect=AssertionError("tensor sync"))
        )
        stack.enter_context(
            patch.object(jt, "sync_all", side_effect=AssertionError("global sync"))
        )
        result = jittorb.tensordot(a, b, [[2, 1], [0, 2]])
        assert tuple(result.shape) == (2, 5)
    assert result.location() == "none"


@pytest.mark.parametrize("nested", [False, True])
def test_tensordot_native_vmap_retains_logical_shapes(jittorb, jittor_device, nested):
    shape = (2, 3, 2, 3) if nested else (3, 2, 3)
    a, b = _data(shape, "complex64"), _data((3, 4), "complex64", 0.1)
    weights = jittorb.convert_to_tensor(b)
    function = lambda x: jittorb.tensordot(x, weights, [[1], [0]])
    mapped = jittorb.vmap(function, native=True)
    if nested:
        mapped = jittorb.vmap(mapped, native=True)
    value = mapped(jittorb.convert_to_tensor(a))
    _check(jittorb, value, a @ b, jittor_device)
