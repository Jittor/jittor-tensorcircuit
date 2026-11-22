"""Tensor contraction contracts for scalar, empty and strided operands."""

import jittor as jt
import numpy as np
import pytest

from test_tensordot_contracts import _check, _data


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
@pytest.mark.parametrize(
    "left,right,axes",
    [((), (), [[], []]), ((), (2, 3), [[], []]), ((2, 0), (0, 3), [[1], [0]])],
    ids=["scalar-scalar", "scalar-tensor", "explicit-empty"],
)
def test_tensordot_scalar_and_empty_values_and_gradients(
    jittorb, jittor_device, dtype, left, right, axes
):
    a, b = _data(left, dtype), _data(right, dtype, 0.1)
    x, y = jittorb.convert_to_tensor(a), jittorb.convert_to_tensor(b)
    value = jittorb.tensordot(x, y, axes)
    expected = np.tensordot(a, b, axes)
    _check(jittorb, value, expected, jittor_device)

    def loss(first, second):
        result = jittorb.tensordot(first, second, axes)
        return jittorb.sum(jittorb.real(result * jittorb.conj(result)))

    gradients = jittorb.grad(loss, (0, 1))(x, y)
    if not a.size:
        references = (np.zeros_like(a), np.zeros_like(b))
    else:
        references = (2 * a * np.sum(np.abs(b) ** 2), 2 * np.abs(a) ** 2 * b)
    for actual, reference in zip(gradients, references):
        _check(jittorb, actual, np.asarray(reference, dtype=dtype), jittor_device)


@pytest.mark.parametrize("side", [0, 1])
def test_tensordot_strided_slice_and_base_gradient(jittorb, jittor_device, side):
    arrays = [_data((2, 3), "complex64"), _data((3, 4), "complex64", 0.1)]
    shape = arrays[side].shape
    wide = np.zeros((shape[0], shape[1] * 2), dtype="complex64")
    wide[:, ::2] = arrays[side]
    base = jittorb.convert_to_tensor(wide)
    sliced = base[:, ::2]
    assert not sliced._storage_is_contiguous()
    assert not sliced._is_last2_transpose_view()
    operands = [jittorb.convert_to_tensor(a) for a in arrays]
    operands[side] = sliced
    value = jittorb.tensordot(*operands, [[1], [0]])
    gradients = jt.grad(
        jittorb.sum(jittorb.real(value * jittorb.conj(value))), [*operands, base]
    )
    expected = arrays[0] @ arrays[1]
    refs = [2 * expected @ arrays[1].conj().T, 2 * arrays[0].conj().T @ expected]
    base_ref = np.zeros_like(wide)
    base_ref[:, ::2] = refs[side]
    for actual, reference in zip((value, *gradients), (expected, *refs, base_ref)):
        _check(jittorb, actual, reference, jittor_device)


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
def test_tensordot_permuted_hvp_and_strided_cotangent(jittorb, jittor_device, dtype):
    a, b = _data((2, 3, 4), dtype), _data((4, 5, 3), dtype, 0.1)
    direction = _data(a.shape, dtype, 0.2)
    x, y, tangent = [jittorb.convert_to_tensor(v) for v in (a, b, direction)]
    axes = [[2, 1], [0, 2]]

    def loss(value):
        result = jittorb.tensordot(value, y, axes)
        return jittorb.sum(jittorb.real(result * jittorb.conj(result)))

    first = jittorb.grad(loss)
    hvp = jittorb.grad(
        lambda value: jittorb.sum(jittorb.real(first(value) * jittorb.conj(tangent)))
    )(x)
    am, bm = a.transpose(0, 2, 1).reshape(2, 12), b.transpose(0, 2, 1).reshape(12, 5)
    dm = direction.transpose(0, 2, 1).reshape(2, 12)
    hvp_ref = (2 * (dm @ bm) @ bm.conj().T).reshape(2, 4, 3).transpose(0, 2, 1)
    _check(jittorb, hvp, hvp_ref, jittor_device)

    weights = _data((2, 10), dtype, 0.2)
    cotangent = jittorb.convert_to_tensor(weights)[:, ::2]
    assert not cotangent._storage_is_contiguous()
    result = jittorb.tensordot(x, y, axes)
    gradients = jt.grad(
        jittorb.sum(jittorb.real(result * jittorb.conj(cotangent))), [x, y]
    )
    expected = (
        (weights[:, ::2] @ bm.conj().T).reshape(2, 4, 3).transpose(0, 2, 1),
        (am.conj().T @ weights[:, ::2]).reshape(4, 3, 5).transpose(0, 2, 1),
    )
    for actual, reference in zip(gradients, expected):
        _check(jittorb, actual, reference, jittor_device)


def test_tensordot_native_vvag_mapped_and_shared_gradients(jittorb, jittor_device):
    a, b = _data((3, 2, 3), "complex64"), _data((3, 4), "complex64", 0.1)
    x, y = jittorb.convert_to_tensor(a), jittorb.convert_to_tensor(b)

    def loss(left, right):
        value = jittorb.tensordot(left, right, [[1], [0]])
        return jittorb.sum(jittorb.real(value * jittorb.conj(value)))

    values, gradients = jittorb.vvag(loss, argnums=(0, 1), native=True)(x, y)
    output = a @ b
    expected_values = np.sum(np.real(output * output.conj()), axis=(1, 2))
    _check(jittorb, values, expected_values, jittor_device)
    references = (
        2 * output @ b.conj().T,
        np.sum(2 * a.conj().swapaxes(-1, -2) @ output, axis=0),
    )
    for actual, reference in zip(gradients, references):
        _check(jittorb, actual, reference, jittor_device)
