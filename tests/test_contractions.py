"""TensorCircuit contraction values, gradients and input contracts."""

import json

import numpy as np
import pytest

CONTRACTIONS = [
    pytest.param("matmul", None, [(2, 3), (3, 4)], id="matrix"),
    pytest.param("matmul", None, [(2, 0), (0, 3)], id="matrix-empty-contraction"),
    pytest.param("matmul", None, [(2, 0), (1, 3)], id="matrix-empty-broadcast"),
    pytest.param("matmul", None, [(2, 1), (3, 4)], id="matrix-singleton-contraction"),
    pytest.param("matmul", None, [(2, 3, 4), (4, 2)], id="matrix-batch"),
    pytest.param("matmul", None, [(2, 1, 3, 4), (1, 5, 4, 2)], id="broadcast-batch"),
    pytest.param("tensordot", 0, [(), (2, 3)], id="scalar-outer"),
    pytest.param("tensordot", 1, [(2, 0), (0, 3)], id="empty-tensordot"),
    pytest.param("tensordot", 1, [(2, 0), (1, 3)], id="empty-broadcast-tensordot"),
    pytest.param(
        "tensordot",
        [[-1, 1], [0, -1]],
        [(2, 3, 4), (4, 5, 3)],
        id="negative-contraction-axes",
    ),
    pytest.param("tensordot", 1, [(2, 1), (3, 4)], id="broadcast-contraction"),
    pytest.param("tensordot", 2, [(2, 3), (2, 3)], id="full-contraction"),
    pytest.param("einsum", "ii->", [(3, 3)], id="trace"),
    pytest.param("einsum", "ij,jk->ik", [(2, 0), (0, 3)], id="empty-einsum"),
    pytest.param("einsum", "...i,...i->", [(2, 3), (1, 3)], id="ellipsis-sum"),
    pytest.param(
        "einsum", "ab,bc,cd->ad", [(2, 3), (3, 4), (4, 2)], id="three-operands"
    ),
    pytest.param("einsum", "ji", [(2, 3)], id="implicit-transpose"),
]


def _operation(backend, operation, specification, operands):
    if operation == "einsum":
        return backend.einsum(specification, *operands)
    if operation == "tensordot":
        return backend.tensordot(*operands, axes=specification)
    return backend.matmul(*operands)


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("operation,specification,shapes", CONTRACTIONS)
def test_contraction_values_and_gradients(
    jittorb, pytorch_reference, jittor_device, operation, specification, shapes, dtype
):
    arrays = []
    for i, shape in enumerate(shapes):
        data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) * 0.07
        data = data - 0.23 + 0.11 * i
        if "complex" in dtype:
            data = data + 1j * (0.13 - 0.17 * data + 0.03 * i)
        arrays.append(data.astype(dtype))
    expected, _ = pytorch_reference(
        "contraction_contract",
        {
            "operation": np.asarray(operation),
            "specification": np.asarray(json.dumps(specification)),
            "count": np.asarray(len(arrays)),
            **{f"operand_{i}": value for i, value in enumerate(arrays)},
        },
    )
    operands = [jittorb.convert_to_tensor(value) for value in arrays]

    def apply(*values):
        return _operation(jittorb, operation, specification, values)

    def loss(*values):
        result = apply(*values)
        return jittorb.sum(jittorb.real(result * jittorb.conj(result)))

    actual = {"value": apply(*operands)}
    if operation == "einsum" and specification == "ab,bc,cd->ad":
        actual["packed_value"] = jittorb.einsum(specification, operands)
        expected["packed_value"] = expected["value"]
    gradients = jittorb.grad(loss, argnums=tuple(range(len(operands))))(*operands)
    actual.update({f"gradient_{i}": value for i, value in enumerate(gradients)})
    for name, value in actual.items():
        assert jittorb.dtype(value) == str(expected[name].dtype), name
        assert tuple(value.shape) == expected[name].shape, name
        value.sync()
        if expected[name].size:
            assert jittorb.device(value) == (
                "gpu:0" if jittor_device == "cuda" else "cpu"
            )
        np.testing.assert_allclose(
            jittorb.numpy(value), expected[name], rtol=3e-5, atol=3e-6, err_msg=name
        )


@pytest.mark.reference
@pytest.mark.parametrize(
    "operation,specifications,shapes",
    [
        (
            "matmul",
            [None] * 5,
            [
                [(), (2, 3)],
                [(3,), (3, 2)],
                [(2, 3), (3,)],
                [(2, 3), (4, 2)],
                [(2, 2, 3), (3, 3, 2)],
            ],
        ),
        (
            "tensordot",
            [
                -1,
                3,
                [[0, 0], [0, 1]],
                [[1, -1], [0, 1]],
                [[0], [0, 1]],
                [[2], [0]],
                [[-3], [0]],
                [[1], [0]],
            ],
            [[(2, 3), (2, 3)]] * 8,
        ),
        (
            "einsum",
            ["ii->i", "i->ii", "ij->k", "ij,jk->ik", "i,j->i"],
            [
                [(2, 3)],
                [(3,)],
                [(2, 3)],
                [(2, 3), (4, 2)],
                [(3,)],
            ],
        ),
    ],
)
def test_contractions_reject_invalid_inputs(
    jittorb, pytorch_reference, operation, specifications, shapes
):
    expected, _ = pytorch_reference(
        "contraction_errors",
        {
            "operation": np.asarray(operation),
            "specifications": np.asarray(json.dumps(specifications)),
            "shapes": np.asarray(json.dumps(shapes)),
        },
    )
    assert expected["rejected"].all()
    for specification, operand_shapes in zip(specifications, shapes):
        operands = [
            jittorb.convert_to_tensor(np.ones(shape, np.float32))
            for shape in operand_shapes
        ]
        with pytest.raises((ValueError, IndexError, RuntimeError, TypeError)):
            _operation(jittorb, operation, specification, operands).sync()


@pytest.mark.reference
def test_tensordot_rejects_mixed_dtypes(jittorb, pytorch_reference):
    expected, _ = pytorch_reference(
        "contraction_errors",
        {
            "operation": np.asarray("tensordot"),
            "specifications": np.asarray(json.dumps([0, 1])),
            "shapes": np.asarray(json.dumps([[(2, 3), (3, 2)]] * 2)),
            "dtypes": np.asarray(["float32", "complex64"]),
        },
    )
    assert expected["rejected"].all()
    a = jittorb.convert_to_tensor(np.ones((2, 3), np.float32))
    b = jittorb.convert_to_tensor(np.ones((3, 2), np.complex64))
    for axes in (0, 1):
        with pytest.raises((ValueError, TypeError, RuntimeError), match="dtype"):
            jittorb.tensordot(a, b, axes=axes)
