"""A guarded dense-matrix shortcut must preserve the einsum contract."""

import json

import jittor as jt
import numpy as np
import pytest


def _data(shape, dtype, offset=0):
    value = np.arange(np.prod(shape), dtype=np.float64).reshape(shape) * 0.07
    value = value - 0.23 + offset
    if "complex" in dtype:
        value = value + 1j * (0.13 - 0.17 * value)
    return value.astype(dtype)


def _assert_tensor(backend, tensor, expected, device):
    tensor.sync(device_sync=True, weak_sync=False)
    assert tuple(tensor.shape) == expected.shape
    assert str(tensor.dtype) == str(expected.dtype)
    if expected.size:
        assert backend.device(tensor) == ("gpu:0" if device == "cuda" else "cpu")
    double = str(expected.dtype) in ("float64", "complex128")
    np.testing.assert_allclose(
        backend.numpy(tensor),
        expected,
        rtol=1e-10 if double else 3e-5,
        atol=1e-11 if double else 3e-6,
    )


def _operand(backend, array, layout, keepalive):
    if layout == "dense":
        return backend.convert_to_tensor(array)
    # Jittor's default transpose is a dense copy, not a strided storage view.
    # Exercise both policies explicitly without leaking a process-wide flag.
    with jt.flag_scope(transpose_storage_view=int(layout == "strided_transpose")):
        base = backend.convert_to_tensor(array.T.copy())
        if layout != "orphaned_transpose":
            # The core's view record only holds a weak reference to the base.
            keepalive.append(base)
        return backend.transpose(base, (1, 0))


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize(
    "layout", ["dense", "dense_transpose", "strided_transpose", "orphaned_transpose"]
)
def test_matmul_route_values_and_both_gradients(
    jittorb, pytorch_reference, jittor_device, monkeypatch, dtype, layout
):
    arrays = [_data((2, 3), dtype), _data((3, 4), dtype, 0.11)]
    expected, _ = pytorch_reference(
        "contraction_contract",
        {
            "operation": np.asarray("matmul"),
            "specification": np.asarray(json.dumps(None)),
            "count": np.asarray(2),
            "operand_0": arrays[0],
            "operand_1": arrays[1],
        },
    )
    keepalive = []
    operands = [_operand(jittorb, a, layout, keepalive) for a in arrays]
    is_strided = layout == "strided_transpose"
    assert all(x._storage_is_contiguous() != is_strided for x in operands)
    live_transpose = layout in ("dense_transpose", "strided_transpose")
    assert all(x._is_last2_transpose_view() == live_transpose for x in operands)
    original = jittorb.einsum
    calls = []

    def tracked(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(jittorb, "einsum", tracked)
    value = jittorb.matmul(*operands)

    def loss(a, b):
        result = jittorb.matmul(a, b)
        return jittorb.sum(jittorb.real(result * jittorb.conj(result)))

    gradients = jittorb.grad(loss, argnums=(0, 1))(*operands)
    # grad prepares cloned targets, which retain strides but not transpose
    # holder identity. The original dense transpose still needs the fallback.
    expected_calls = {
        "dense": 0,
        "dense_transpose": 1,
        "strided_transpose": 2,
        "orphaned_transpose": 0,
    }
    assert calls == ["...ab,...bc->...ac"] * expected_calls[layout]
    for name, tensor in zip(("value", "gradient_0", "gradient_1"), (value, *gradients)):
        _assert_tensor(jittorb, tensor, expected[name], jittor_device)


@pytest.mark.parametrize(
    "shapes,dtypes",
    [
        ([(2, 1), (3, 4)], ["complex64"] * 2),
        ([(2, 0), (0, 3)], ["float32"] * 2),
        ([(0, 2), (2, 3)], ["complex64"] * 2),
        ([(2, 3), (3, 0)], ["complex64"] * 2),
        ([(2, 3, 4), (4, 2)], ["complex64"] * 2),
        ([(2, 3), (3, 4)], ["float32", "complex64"]),
        ([(2, 3), (3, 4)], ["int32"] * 2),
        ([(2, 3), (3, 4)], ["float16"] * 2),
    ],
)
def test_matmul_exceptional_cases_retain_einsum(jittorb, monkeypatch, shapes, dtypes):
    operands = [
        jittorb.convert_to_tensor(_data(shape, dtype))
        for shape, dtype in zip(shapes, dtypes)
    ]
    sentinel = object()
    calls = []

    def fallback(expression, a, b):
        calls.append((expression, a, b))
        return sentinel

    monkeypatch.setattr(jittorb, "einsum", fallback)
    assert jittorb.matmul(*operands) is sentinel
    assert len(calls) == 1
    assert calls[0][0] == "...ab,...bc->...ac"
    assert calls[0][1] is operands[0] and calls[0][2] is operands[1]


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
def test_matmul_fastpath_preserves_second_derivative(
    jittorb, jittor_device, monkeypatch, dtype
):
    a, b = _data((2, 3), dtype), _data((3, 4), dtype, 0.11)
    direction = _data((2, 3), dtype, 0.2)
    x, y, tangent = [jittorb.convert_to_tensor(v) for v in (a, b, direction)]

    def no_einsum(*args, **kwargs):
        raise AssertionError("Dense rank-two inputs should use the direct path")

    monkeypatch.setattr(jittorb, "einsum", no_einsum)

    def loss(value):
        result = jittorb.matmul(value, y)
        return jittorb.sum(jittorb.real(result * jittorb.conj(result)))

    first = jittorb.grad(loss)
    hvp = jittorb.grad(
        lambda value: jittorb.sum(jittorb.real(first(value) * jittorb.conj(tangent)))
    )(x)
    expected = (2 * (direction @ b) @ b.conj().T).astype(dtype)
    _assert_tensor(jittorb, hvp, expected, jittor_device)


@pytest.mark.parametrize("side", [0, 1])
def test_matmul_either_strided_operand_retains_einsum(jittorb, monkeypatch, side):
    arrays = [_data((2, 3), "complex64"), _data((3, 4), "complex64")]
    keepalive = []
    operands = [
        _operand(
            jittorb, a, "strided_transpose" if index == side else "dense", keepalive
        )
        for index, a in enumerate(arrays)
    ]
    assert not operands[side]._storage_is_contiguous()
    assert operands[1 - side]._storage_is_contiguous()
    sentinel = object()
    monkeypatch.setattr(jittorb, "einsum", lambda *args: sentinel)
    assert jittorb.matmul(*operands) is sentinel


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("side", [0, 1])
def test_matmul_dense_transpose_preserves_intermediate_gradient(
    jittorb, jittor_device, monkeypatch, dtype, side
):
    arrays = [_data((2, 3), dtype), _data((3, 4), dtype, 0.11)]
    base = jittorb.convert_to_tensor(arrays[side].T.copy())
    with jt.flag_scope(transpose_storage_view=0):
        transposed = jittorb.transpose(base, (1, 0))
    assert transposed._storage_is_contiguous()
    assert transposed._is_last2_transpose_view()
    operands = [jittorb.convert_to_tensor(a) for a in arrays]
    operands[side] = transposed
    original = jittorb.einsum
    calls = []

    def tracked(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(jittorb, "einsum", tracked)
    value = jittorb.matmul(*operands)
    # Do not use K.grad here: its target clones would hide the native CUDA
    # GEMM bug that disconnects AD from the intermediate transpose itself.
    gradients = jt.grad(jittorb.sum(value * value), [*operands, base])
    expected_value = arrays[0] @ arrays[1]
    expected = [2 * expected_value @ arrays[1].T, 2 * arrays[0].T @ expected_value]
    assert calls == ["...ab,...bc->...ac"]
    for actual, reference in zip(
        (value, *gradients), (expected_value, *expected, expected[side].T)
    ):
        _assert_tensor(jittorb, actual, reference, jittor_device)


@pytest.mark.parametrize(
    "shared,extra_axis", [(False, False), (True, False), (False, True)]
)
def test_matmul_native_vmap_stays_on_einsum(
    jittorb, jittor_device, monkeypatch, shared, extra_axis
):
    left_shape = (3, 2, 2, 3) if extra_axis else (3, 2, 3)
    a = _data(left_shape, "complex64")
    b = _data((3, 4) if shared else (3, 3, 4), "complex64", 0.11)
    expected = np.stack([a[i] @ (b if shared else b[i]) for i in range(3)])
    original = jittorb.einsum
    calls = []

    def tracked(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(jittorb, "einsum", tracked)
    value = jittorb.vmap(
        jittorb.matmul, vectorized_argnums=0 if shared else (0, 1), native=True
    )(jittorb.convert_to_tensor(a), jittorb.convert_to_tensor(b))
    assert calls == ["...ab,...bc->...ac"]
    _assert_tensor(jittorb, value, expected, jittor_device)


def test_matmul_nested_native_vmap_retains_batch_axes(jittorb, jittor_device):
    a = _data((2, 3, 2, 3), "complex64")
    b = _data((3, 4), "complex64", 0.11)
    weights = jittorb.convert_to_tensor(b)
    transformed = jittorb.vmap(
        jittorb.vmap(lambda x: jittorb.matmul(x, weights), native=True), native=True
    )
    _assert_tensor(
        jittorb, transformed(jittorb.convert_to_tensor(a)), a @ b, jittor_device
    )
