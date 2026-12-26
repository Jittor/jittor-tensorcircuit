"""Physical permutations and matrix products underlying native batched contractions."""

from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest

from jittor_tensorcircuit._contraction import _qubit_plan, _qubit_permutation
from test_tensordot_contracts import _check, _data


@pytest.mark.parametrize(
    "shape,axes,groups",
    [
        ((2,) * 8, (3, 4, 5, 6, 7, 0, 1, 2), 2),
        ((2,) * 8, (0, 1, 4, 5, 6, 7, 2, 3), 3),
        ((3, 2, 2, 2, 2, 4), (0, 3, 4, 1, 2, 5), 4),
        ((3, 2, 4, 2, 2, 2), (0, 2, 3, 5, 1, 4), 12),
    ],
)
def test_collapsed_blocks_preserve_element_order(shape, axes, groups):
    blocks, order = _qubit_plan(shape, axes)
    assert len(blocks) == len(order) == groups
    data = np.arange(np.prod(shape)).reshape(shape)
    np.testing.assert_array_equal(
        data.reshape(blocks).transpose(order).ravel(), data.transpose(axes).ravel()
    )


@pytest.mark.parametrize("n", [4, 6, 8, 10, 12, 15])
def test_dm_channel_buckets(n):
    for site in range(1, n - 1):
        contracted = (site, n + site)
        free = tuple(i for i in range(2 * n) if i not in contracted)
        blocks, order = _qubit_plan((2,) * (2 * n), free + contracted)
        assert blocks == (2**site, 2, 2 ** (n - 1), 2, 2 ** (n - 1 - site)) + (1,) * 7
        assert order == (0, 2, 4, 1, 3, *range(5, 12))


@pytest.mark.parametrize("rank", range(5, 25))
def test_reverse_axes_bucket_limits(rank):
    axes = tuple(reversed(range(rank)))
    blocks, order = _qubit_permutation(axes)
    target = 12 if rank <= 12 else (16 if rank <= 16 else 24)
    assert blocks == (2,) * rank + (1,) * (target - rank)
    assert order == axes + tuple(range(rank, target))


def test_no_plan_for_identity_or_ineligible_ranks():
    assert _qubit_plan((2,) * 5, tuple(range(5))) == ((), ())
    for rank in (4, 25, 31):
        assert _qubit_plan((2,) * rank, tuple(reversed(range(rank)))) == ((), ())
    assert _qubit_plan((2,) * 31, (*range(1, 31), 0)) == ((), ())


@pytest.mark.parametrize(
    "mapped,m,n",
    [((0,), 2, 4), ((1,), 1, 4), ((1,), 2, 4), ((1,), 5, 2), ((0, 1), 2, 4)],
)
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_native_matrix_products_and_shared_gradients(
    jittorb, jittor_device, mapped, m, n, dtype
):
    batch = (2, 3)
    a = _data((batch if 0 in mapped else ()) + (3, m), dtype)
    b = _data((batch if 1 in mapped else ()) + (n, 3), dtype, 0.1)
    x, y = map(jittorb.convert_to_tensor, (a, b))

    def contract(left, right):
        return jittorb.tensordot(left, right, [[0], [-1]])

    inner = jittorb.vmap(contract, mapped, native=True)
    with patch.object(jt.nn, "tensordot", wraps=jt.nn.tensordot) as native:
        result = jittorb.vmap(inner, mapped, native=True)(x, y)
    assert native.call_count == (1 if jittor_device == "cpu" else 0)
    gradients = jt.grad(
        jittorb.sum(jittorb.real(result * jittorb.conj(result))), [x, y]
    )
    expected = a.swapaxes(-1, -2) @ b.swapaxes(-1, -2)
    da = (2 * expected @ b.conj()).swapaxes(-1, -2)
    db = (2 * a.conj() @ expected).swapaxes(-1, -2)
    _check(jittorb, result, expected, jittor_device)
    for i, (actual, reference) in enumerate(zip(gradients, (da, db))):
        if i not in mapped:
            reference = reference.sum(axis=(0, 1))
        _check(jittorb, actual, reference, jittor_device)


def test_native_cross_levels_moving_tail(jittorb, jittor_device):
    a = _data((3, 2, 2, 2, 2, 2, 2), "complex64")
    b = _data((4, 2, 2, 3), "complex64", 0.1)
    axes = [[1, 4], [1, 0]]
    gates = jittorb.convert_to_tensor(b)

    def outer(state):
        return jittorb.vmap(
            lambda gate: jittorb.tensordot(state, gate, axes), native=True
        )(gates)

    result = jittorb.vmap(outer, native=True)(jittorb.convert_to_tensor(a))
    expected = np.array([[np.tensordot(x, y, axes) for y in b] for x in a])
    _check(jittorb, result, expected, jittor_device)


@pytest.mark.parametrize("axes", [1, [[1], [0]]])
@pytest.mark.parametrize("k", [0, 1])
def test_empty_native_contraction_with_broadcast(jittorb, axes, k):
    x = jittorb.ones((2, 3, 0))
    y = jittorb.ones((k, 4))
    result = jittorb.vmap(lambda a: jittorb.tensordot(a, y, axes), native=True)(x)
    np.testing.assert_array_equal(jittorb.numpy(result), np.zeros((2, 3, 4)))


def test_native_tensordot_validation_and_fallback(jittorb, jittor_device):
    x = jittorb.ones((2, 2, 3))
    y = jittorb.ones((3, 4))
    for axes in ([[2], [0]], [[1, 1], [0, 1]], [[0]]):
        with pytest.raises(ValueError):
            jittorb.vmap(lambda a: jittorb.tensordot(a, y, axes), native=True)(x)

    for k in (0, 1):
        x = jittorb.ones((2, 2, k))
        y = jittorb.ones((k, 4))
        with patch.object(jt.nn, "tensordot", wraps=jt.nn.tensordot) as native:
            result = jittorb.vmap(
                lambda a: jittorb.tensordot(a, y, [[1], [0]]), native=True
            )(x)
        assert native.call_count == (0 if k == 0 or jittor_device == "acl" else 1)
        np.testing.assert_array_equal(jittorb.numpy(result), np.full((2, 2, 4), k))

    empty = jittorb.ones((2, 2, 0))
    mismatch = jittorb.ones((3, 4))
    for axes in ([[1], [0]], [[1], []]):
        with pytest.raises(ValueError, match="contracted dimensions"):
            jittorb.vmap(lambda a: jittorb.tensordot(a, mismatch, axes), native=True)(
                empty
            )
    other = jittorb.ones((0, 4), dtype="float32")
    with pytest.raises(RuntimeError, match="same dtype"):
        jittorb.vmap(lambda a: jittorb.tensordot(a, other, [[1], [0]]), native=True)(
            empty
        )
