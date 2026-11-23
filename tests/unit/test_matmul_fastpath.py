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
    forward_calls = int(live_transpose)
    assert calls == ["...ab,...bc->...ac"] * forward_calls
    gradient_layouts = []

    def loss(a, b):
        assert all(isinstance(x, jt.Var) for x in (a, b))
        assert [tuple(x.shape) for x in (a, b)] == [x.shape for x in arrays]
        gradient_layouts.append(
            [(x._storage_is_contiguous(), x._is_last2_transpose_view()) for x in (a, b)]
        )
        result = jittorb.matmul(a, b)
        return jittorb.sum(jittorb.real(result * jittorb.conj(result)))

    gradients = jittorb.grad(loss, argnums=(0, 1))(*operands)
    # Legacy target clones retain strides; newer public clones materialize
    # contiguous storage. Require the exact route for the targets loss saw,
    # without weakening the fixed route check for the original operands above.
    assert len(gradient_layouts) == 1
    gradient_calls = int(
        any(
            not contiguous or transpose for contiguous, transpose in gradient_layouts[0]
        )
    )
    assert calls == ["...ab,...bc->...ac"] * (forward_calls + gradient_calls)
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


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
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
    gradients = jt.grad(
        jittorb.sum(jittorb.real(value * jittorb.conj(value))), [*operands, base]
    )
    expected_value = arrays[0] @ arrays[1]
    expected = [
        2 * expected_value @ arrays[1].conj().T,
        2 * arrays[0].conj().T @ expected_value,
    ]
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


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("batch_shape", [(2,), (2, 3)], ids=["batch", "nested-batch"])
def test_matmul_matching_batches_values_and_both_gradients(
    jittorb, pytorch_reference, jittor_device, monkeypatch, dtype, batch_shape
):
    arrays = [_data(batch_shape + (2, 3), dtype), _data(batch_shape + (3, 4), dtype)]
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
    operands = [jittorb.convert_to_tensor(array) for array in arrays]
    assert all(x._storage_is_contiguous() for x in operands)
    assert all(not x._is_last2_transpose_view() for x in operands)

    def no_einsum(*args, **kwargs):
        raise AssertionError("Dense matching batches should use the direct path")

    monkeypatch.setattr(jittorb, "einsum", no_einsum)
    value = jittorb.matmul(*operands)
    gradients = jt.grad(
        jittorb.sum(jittorb.real(value * jittorb.conj(value))), operands
    )

    def loss(a, b):
        result = jittorb.matmul(a, b)
        return jittorb.sum(jittorb.real(result * jittorb.conj(result)))

    wrapped_gradients = jittorb.grad(loss, (0, 1))(*operands)
    _assert_tensor(jittorb, value, expected["value"], jittor_device)
    for actual in (gradients, wrapped_gradients):
        for index, gradient in enumerate(actual):
            _assert_tensor(
                jittorb, gradient, expected[f"gradient_{index}"], jittor_device
            )


@pytest.mark.parametrize(
    "shapes,dtypes",
    [
        pytest.param(
            [(2, 2, 1), (2, 3, 4)], ["complex64"] * 2, id="singleton-contraction"
        ),
        pytest.param([(2, 2, 0), (2, 0, 4)], ["float32"] * 2, id="empty-contraction"),
        pytest.param([(2, 0, 3), (2, 3, 4)], ["complex64"] * 2, id="empty-rows"),
        pytest.param([(2, 2, 3), (2, 3, 0)], ["complex64"] * 2, id="empty-columns"),
        pytest.param([(0, 2, 3), (0, 3, 4)], ["complex64"] * 2, id="empty-batch"),
        pytest.param(
            [(2, 1, 2, 3), (1, 4, 3, 4)], ["complex64"] * 2, id="broadcast-batch"
        ),
        pytest.param([(2, 2, 3), (3, 4)], ["complex64"] * 2, id="mixed-rank"),
        pytest.param(
            [(2, 2, 3), (2, 3, 4)], ["float32", "complex64"], id="mixed-dtype"
        ),
    ],
)
def test_matmul_batch_exceptional_cases_retain_einsum(
    jittorb, monkeypatch, shapes, dtypes
):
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
    assert len(calls) == 1 and calls[0][0] == "...ab,...bc->...ac"
    assert calls[0][1] is operands[0] and calls[0][2] is operands[1]


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("side", [0, 1])
def test_matmul_batch_transpose_preserves_intermediate_and_base_gradients(
    jittorb, jittor_device, monkeypatch, dtype, side
):
    arrays = [_data((2, 2, 3), dtype), _data((2, 3, 4), dtype, 0.11)]
    base = jittorb.convert_to_tensor(arrays[side].swapaxes(-1, -2).copy())
    with jt.flag_scope(transpose_storage_view=0):
        transposed = jittorb.transpose(base, (0, 2, 1))
    assert transposed._storage_is_contiguous()
    assert transposed._is_last2_transpose_view()
    operands = [jittorb.convert_to_tensor(array) for array in arrays]
    operands[side] = transposed
    original = jittorb.einsum
    calls = []

    def tracked(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(jittorb, "einsum", tracked)
    value = jittorb.matmul(*operands)
    # Target the actual transpose and its base; K.grad's clones could hide
    # the native GEMM shortcut's disconnected intermediate-gradient bug.
    gradients = jt.grad(
        jittorb.sum(jittorb.real(value * jittorb.conj(value))), [*operands, base]
    )
    expected_value = arrays[0] @ arrays[1]
    expected = [
        2 * expected_value @ arrays[1].conj().swapaxes(-1, -2),
        2 * arrays[0].conj().swapaxes(-1, -2) @ expected_value,
    ]
    assert calls == ["...ab,...bc->...ac"]
    for actual, reference in zip(
        (value, *gradients),
        (expected_value, *expected, expected[side].swapaxes(-1, -2)),
    ):
        _assert_tensor(jittorb, actual, reference, jittor_device)


@pytest.mark.parametrize("side", [0, 1])
def test_matmul_batch_strided_operand_retains_einsum(jittorb, monkeypatch, side):
    arrays = [_data((2, 2, 3), "complex64"), _data((2, 3, 4), "complex64")]
    base = jittorb.convert_to_tensor(arrays[side].swapaxes(-1, -2).copy())
    with jt.flag_scope(transpose_storage_view=1):
        transposed = jittorb.transpose(base, (0, 2, 1))
    assert not transposed._storage_is_contiguous()
    operands = [jittorb.convert_to_tensor(array) for array in arrays]
    operands[side] = transposed
    sentinel = object()
    monkeypatch.setattr(jittorb, "einsum", lambda *args: sentinel)
    assert jittorb.matmul(*operands) is sentinel


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
def test_matmul_nested_batch_fastpath_preserves_second_derivative(
    jittorb, jittor_device, monkeypatch, dtype
):
    a, b = _data((2, 3, 2, 3), dtype), _data((2, 3, 3, 4), dtype, 0.11)
    direction = _data(a.shape, dtype, 0.2)
    x, y, tangent = [jittorb.convert_to_tensor(value) for value in (a, b, direction)]

    def no_einsum(*args, **kwargs):
        raise AssertionError("Dense matching batches should use the direct path")

    monkeypatch.setattr(jittorb, "einsum", no_einsum)

    def loss(value):
        result = jittorb.matmul(value, y)
        return jittorb.sum(jittorb.real(result * jittorb.conj(result)))

    first = jittorb.grad(loss)
    hvp = jittorb.grad(
        lambda value: jittorb.sum(jittorb.real(first(value) * jittorb.conj(tangent)))
    )(x)
    expected = (2 * (direction @ b) @ b.conj().swapaxes(-1, -2)).astype(dtype)
    _assert_tensor(jittorb, hvp, expected, jittor_device)


def test_matmul_native_vmap_matching_logical_batches_retain_einsum(
    jittorb, jittor_device, monkeypatch
):
    a, b = _data((3, 2, 2, 3), "complex64"), _data((3, 2, 3, 4), "complex64")
    original = jittorb.einsum
    calls = []

    def tracked(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(jittorb, "einsum", tracked)
    value = jittorb.vmap(jittorb.matmul, (0, 1), native=True)(
        jittorb.convert_to_tensor(a), jittorb.convert_to_tensor(b)
    )
    assert calls == ["...ab,...bc->...ac"]
    _assert_tensor(jittorb, value, a @ b, jittor_device)


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
@pytest.mark.parametrize(
    "loss_kind", ["sum", "broadcast", "transpose", "transpose-slice"]
)
def test_matmul_batch_backward_accepts_noncontiguous_output_cotangents(
    jittorb, jittor_device, monkeypatch, dtype, loss_kind
):
    a, b = _data((2, 2, 3), dtype), _data((2, 3, 4), dtype, 0.11)
    operands = [jittorb.convert_to_tensor(array) for array in (a, b)]

    def no_einsum(*args, **kwargs):
        raise AssertionError("Dense matching batches should use the direct path")

    monkeypatch.setattr(jittorb, "einsum", no_einsum)
    # Only the output view changes layout. The forward operands remain dense
    # and the backward must adapt the resulting strided/stride-zero cotangent.
    with jt.flag_scope(transpose_storage_view=1):
        value = jittorb.matmul(*operands)
        if loss_kind == "sum":
            loss = jittorb.real(jittorb.sum(value))
            expected_cotangent = np.ones((2, 2, 4), dtype=dtype)
        elif loss_kind == "broadcast":
            weights = _data((2, 4), dtype, 0.2)
            loss = jittorb.real(
                jittorb.sum(
                    jittorb.sum(value, axis=(1,))
                    * jittorb.conj(jittorb.convert_to_tensor(weights))
                )
            )
            expected_cotangent = np.broadcast_to(weights[:, None, :], (2, 2, 4))
        else:
            viewed = jittorb.transpose(value, (0, 2, 1))
            sliced = loss_kind == "transpose-slice"
            if sliced:
                viewed = viewed[:, ::2, :]
            weights = _data(tuple(viewed.shape), dtype, 0.2)
            loss = jittorb.real(
                jittorb.sum(viewed * jittorb.conj(jittorb.convert_to_tensor(weights)))
            )
            if sliced:
                transposed_cotangent = np.zeros((2, 4, 2), dtype=dtype)
                transposed_cotangent[:, ::2, :] = weights
            else:
                transposed_cotangent = weights
            expected_cotangent = transposed_cotangent.swapaxes(-1, -2)
        cotangent, left_gradient, right_gradient = jt.grad(loss, [value, *operands])
    # The core deliberately materializes scalar broadcasts for fusion, so
    # sum(output) alone is not evidence of stride-zero gradient coverage.
    if loss_kind != "sum":
        assert not cotangent._storage_is_contiguous()
    if loss_kind == "broadcast":
        assert tuple(cotangent._storage_strides()) == (4, 0, 1)
    expected = (
        a @ b,
        expected_cotangent,
        expected_cotangent @ b.conj().swapaxes(-1, -2),
        a.conj().swapaxes(-1, -2) @ expected_cotangent,
    )
    for actual, reference in zip(
        (value, cotangent, left_gradient, right_gradient), expected
    ):
        _assert_tensor(jittorb, actual, reference, jittor_device)


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
def test_matmul_singleton_batch_aliases_keep_gradient_contracts(
    jittorb, jittor_device, monkeypatch, dtype
):
    array = _data((2, 1, 3, 3), dtype)
    operand = jittorb.convert_to_tensor(array)

    def no_einsum(*args, **kwargs):
        raise AssertionError("Dense matching batches should use the direct path")

    monkeypatch.setattr(jittorb, "einsum", no_einsum)
    value = jittorb.matmul(operand, operand)
    shared_gradient = jt.grad(
        jittorb.sum(jittorb.real(value * jittorb.conj(value))), [operand]
    )[0]

    def loss(a, b):
        result = jittorb.matmul(a, b)
        return jittorb.sum(jittorb.real(result * jittorb.conj(result)))

    positional_gradients = jittorb.grad(loss, (0, 1))(operand, operand)
    expected_value = array @ array
    adjoint = array.conj().swapaxes(-1, -2)
    left_gradient = 2 * expected_value @ adjoint
    right_gradient = 2 * adjoint @ expected_value
    for actual, reference in zip(
        (value, shared_gradient, *positional_gradients),
        (
            expected_value,
            left_gradient + right_gradient,
            left_gradient,
            right_gradient,
        ),
    ):
        _assert_tensor(jittorb, actual, reference, jittor_device)
