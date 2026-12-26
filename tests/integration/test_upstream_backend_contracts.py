"""Focused contracts used by the newer TensorCircuit gather and CSR callers."""

import jittor as jt
from jittor.sparse import SparseCSR
import numpy as np
import pytest
from scipy.sparse import csr_matrix
import tensorcircuit as tc


def _check(backend, device, actual, expected):
    actual.sync(device_sync=True, weak_sync=False)
    assert tuple(actual.shape) == expected.shape
    assert backend.dtype(actual) == str(expected.dtype)
    if expected.size:
        assert actual.location() == ("device" if device in ("cuda", "acl") else "cpu")
    np.testing.assert_allclose(backend.numpy(actual), expected, rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize(
    "axis,index,index_dtype",
    [
        (1, [[2, 0], [2, 1]], "int32"),
        (-1, 2, "int64"),
        (0, np.empty((2, 0), dtype=np.int32), "int32"),
        (-3, [1, 0, 1], "int64"),
    ],
)
def test_gather_shapes_dtype_and_device(
    jittorb, jittor_device, monkeypatch, dtype, axis, index, index_dtype
):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4).astype(dtype)
    if dtype == "complex64":
        data += 0.25j * data
    host_indices = np.asarray(index, dtype=index_dtype)
    operand = jittorb.convert_to_tensor(data)
    indices = jittorb.convert_to_tensor(host_indices)

    def forbidden(*args, **kwargs):
        raise AssertionError("gather must not fetch arrays to the host")

    with monkeypatch.context() as guard:
        guard.setattr(jt.Var, "numpy", forbidden)
        guard.setattr(jittorb, "numpy", forbidden)
        actual = jittorb.gather(operand, indices, axis=axis)
    _check(jittorb, jittor_device, actual, np.take(data, host_indices, axis=axis))


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("axis", [0, 1])
def test_gather_duplicate_gradients_and_shared_vvag(
    jittorb, jittor_device, dtype, axis
):
    data = (np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 10).astype(dtype)
    if dtype == "complex64":
        data += 0.2j * (data + 1)
    index = np.array([data.shape[axis] - 1, 0, data.shape[axis] - 1], dtype=np.int32)
    operand = jittorb.convert_to_tensor(data)
    indices = jittorb.convert_to_tensor(index)

    def loss(value, selected):
        result = jittorb.gather(value, selected, axis=axis)
        return jittorb.sum(jittorb.real(result * jittorb.conj(result)))

    weights = np.bincount(index, minlength=data.shape[axis]).astype(np.float32)
    weight_shape = [1] * data.ndim
    weight_shape[axis] = data.shape[axis]
    expected_gradient = 2 * data * weights.reshape(weight_shape)
    _, gradient = jittorb.value_and_grad(loss)(operand, indices)
    _check(jittorb, jittor_device, gradient, expected_gradient)
    _, shared_gradient = jittorb.vvag(loss, vectorized_argnums=1)(
        operand, jittorb.stack([indices, indices])
    )
    _check(jittorb, jittor_device, shared_gradient, 2 * expected_gradient)


def test_gather_paired_loop_vmap(jittorb, jittor_device):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    indices = np.array([2, 0], dtype=np.int64)
    select = jittorb.vmap(
        lambda value, index: jittorb.gather(value, index),
        vectorized_argnums=(0, 1),
        native=False,
    )
    actual = select(jittorb.convert_to_tensor(data), jittorb.convert_to_tensor(indices))
    _check(jittorb, jittor_device, actual, data[np.arange(2), indices])


@pytest.mark.parametrize("axis", [-3, 2])
def test_gather_rejects_invalid_axis(jittorb, axis):
    operand = jittorb.ones((2, 3), dtype="float32")
    indices = jittorb.convert_to_tensor(np.array([0], dtype=np.int32))
    with pytest.raises(ValueError, match="axis"):
        jittorb.gather(operand, indices, axis)


def test_gather_rejects_noninteger_indices_and_scalar_operand(jittorb):
    with pytest.raises(TypeError, match="indices"):
        jittorb.gather(
            jittorb.ones((2,), dtype="float32"),
            jittorb.convert_to_tensor(np.array([0.0], dtype=np.float32)),
        )
    with pytest.raises(ValueError, match="axis"):
        jittorb.gather(
            jittorb.convert_to_tensor(np.array(1.0, dtype=np.float32)),
            jittorb.convert_to_tensor(np.array(0, dtype=np.int32)),
        )


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_csr_constructor_duplicates_empty_rows_and_gradients(
    jittorb, jittor_device, monkeypatch, dtype, index_dtype
):
    indptr = np.array([0, 3, 3, 5], dtype=index_dtype)
    indices = np.array([2, 0, 2, 3, 1], dtype=index_dtype)
    values = np.array([1.2, 0.4, -0.2, 0.7, -0.3], dtype=dtype)
    rhs = (np.arange(8, dtype=np.float32).reshape(4, 2) / 10 + 0.1).astype(dtype)
    if dtype == "complex64":
        values += 0.3j * values
        rhs += 0.2j * rhs
    reference = csr_matrix((values, indices, indptr), shape=(3, 4))
    dense = reference.toarray()
    product = dense @ rhs
    dense_gradient = 2 * product @ rhs.conj().T
    expected_values_gradient = dense_gradient[np.array([0, 0, 0, 2, 2]), indices]
    expected_rhs_gradient = 2 * dense.conj().T @ product
    pointers = jittorb.convert_to_tensor(indptr)
    columns = jittorb.convert_to_tensor(indices)
    entries = jittorb.convert_to_tensor(values)
    right = jittorb.convert_to_tensor(rhs)

    def objective(v, r):
        sparse = jittorb.csr_sparse_matrix(pointers, columns, v, (3, 4))
        assert isinstance(sparse, SparseCSR)
        assert jittorb.dtype(sparse.crow_indices) == index_dtype
        result = jittorb.sparse_dense_matmul(sparse, r)
        loss = jittorb.sum(jittorb.real(result * jittorb.conj(result)))
        return loss, (jittorb.to_dense(sparse), result)

    def forbidden(*args, **kwargs):
        raise AssertionError("native CSR construction must not fetch arrays")

    with monkeypatch.context() as guard:
        guard.setattr(jt.Var, "numpy", forbidden)
        guard.setattr(jittorb, "numpy", forbidden)
        (_, outputs), gradients = jittorb.value_and_grad(
            objective, argnums=(0, 1), has_aux=True
        )(entries, right)
        imported = jittorb.csr_sparse_matrix_from_numpy(reference)
        imported_dense = jittorb.to_dense(imported)
    for actual, expected in zip(
        (*outputs, *gradients, imported_dense),
        (dense, product, expected_values_gradient, expected_rhs_gradient, dense),
    ):
        _check(jittorb, jittor_device, actual, expected)


@pytest.mark.parametrize("shape", [(3, 4), (0, 4), (3, 0)])
def test_empty_csr_constructor(jittorb, jittor_device, shape):
    reference = csr_matrix(shape, dtype=np.complex64)
    sparse = jittorb.csr_sparse_matrix_from_numpy(reference)
    dense = jittorb.to_dense(sparse)
    right = jittorb.convert_to_tensor(np.ones(shape[1], dtype=np.complex64))
    product = jittorb.sparse_dense_matmul(sparse, right)
    _check(jittorb, jittor_device, dense, reference.toarray())
    _check(jittorb, jittor_device, product, np.zeros(shape[0], dtype=np.complex64))


@pytest.mark.parametrize(
    "indptr,indices,values,shape,error",
    [
        ([0, 1], [0], [1.0], (1, 1, 1), NotImplementedError),
        ([0, 1], [0], [[1.0]], (1, 1), ValueError),
        ([[0, 1]], [0], [1.0], (1, 1), ValueError),
        ([0, 1], [[0]], [1.0], (1, 1), ValueError),
        ([0, 1], [0], [1.0], (-1, 1), ValueError),
        ([0, 1], [0.0], [1.0], (1, 1), TypeError),
        ([0.0, 1.0], [0], [1.0], (1, 1), TypeError),
        ([0, 1], [0], [1.0], (2, 1), ValueError),
        ([0, 1], [0, 0], [1.0], (1, 1), ValueError),
    ],
)
def test_csr_constructor_rejects_invalid_metadata(
    jittorb, indptr, indices, values, shape, error
):
    with pytest.raises(error):
        jittorb.csr_sparse_matrix(indptr, indices, values, shape)


def test_mps_normalized_expectation_on_unnormalized_state(jittorb, jittor_device):
    state = 2.1 * np.array([1.0 + 0.1j, 0.4j, 0.3 + 0.7j, -0.2], dtype=np.complex64)
    # The wavefunction= constructor normalizes by default; preserve this norm
    # explicitly so the old sqrt(norm1 * norm2) denominator cannot pass.
    tensors = tc.MPSCircuit.wavefunction_to_tensors(
        jittorb.convert_to_tensor(state), norm=False
    )
    circuit = tc.MPSCircuit(2, tensors=tensors, center_position=0)
    operator = np.kron(np.diag([1, -1]), np.array([[0, 1], [1, 0]])).astype(
        np.complex64
    )
    raw = np.vdot(state, operator @ state)
    norm_squared = np.vdot(state, state).real
    assert not np.isclose(norm_squared, 1.0)
    ops = ((tc.gates.z(), [0]), (tc.gates.x(), [1]))
    _check(
        jittorb,
        jittor_device,
        circuit.expectation(*ops),
        np.asarray(raw, dtype=np.complex64),
    )
    _check(
        jittorb,
        jittor_device,
        circuit.expectation(*ops, normalize=True),
        np.asarray(raw / norm_squared, dtype=np.complex64),
    )
