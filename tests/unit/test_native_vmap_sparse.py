"""Native sparse products preserve each logical matrix and its gradients."""

import numpy as np
import pytest


@pytest.mark.parametrize("csr", [False, True])
@pytest.mark.parametrize("vector", [False, True])
def test_native_nested_spmm_shared_matrix(jittorb, csr, vector):
    dense = np.array([[0, 2, 0], [-1, 0, 3]], np.float32)
    matrix = jittorb.coo_sparse_matrix(
        [[0, 1], [1, 0], [1, 2]], [2.0, -1.0, 3.0], dense.shape
    )
    if csr:
        matrix = jittorb.sparse_csr_from_coo(matrix)
    rhs = np.arange(36, dtype=np.float32).reshape(2, 3, 3, 2)
    if vector:
        rhs = rhs[..., 0].copy()
    calls = []

    def multiply(b):
        calls.append(tuple(b.shape))
        return jittorb.sparse_dense_matmul(matrix, b)

    mapped = jittorb.vmap(jittorb.vmap(multiply, native=True), native=True)
    inputs = jittorb.convert_to_tensor(rhs)
    result = mapped(inputs)
    assert calls == [rhs.shape[2:]]
    expected = rhs @ dense.T if vector else dense @ rhs
    np.testing.assert_allclose(jittorb.numpy(result), expected)
    gradient = jittorb.grad(lambda x: jittorb.sum(mapped(x)))(inputs)
    column_sums = dense.sum(axis=0)
    if not vector:
        column_sums = column_sums[:, None]
    np.testing.assert_allclose(
        jittorb.numpy(gradient), np.broadcast_to(column_sums, rhs.shape)
    )


@pytest.mark.parametrize("csr", [False, True])
@pytest.mark.parametrize("shared_rhs", [False, True])
def test_native_spmm_duplicate_values_and_gradients(jittorb, csr, shared_rhs):
    # Unsorted rectangular COO with an empty row and a cancelling duplicate.
    coords = np.array([[2, 1], [0, 1], [2, 1], [0, 0]], np.int32)
    weights = np.array([[2, 3, -2, 5], [-1, 4, 6, 7]], np.float32)
    rhs = np.array([[2, 5], [-3, 4]], np.float32)
    dense = np.array(
        [[[5, 3], [0, 0], [0, 0]], [[7, 4], [0, 0], [0, 5]]], dtype=np.float32
    )

    def multiply(values, b):
        matrix = jittorb.coo_sparse_matrix(coords, values, (3, 2))
        if csr:
            matrix = jittorb.sparse_csr_from_coo(matrix, strict=True)
        assert jittorb.is_sparse(matrix)
        assert jittorb.sparse_shape(matrix) == (3, 2)
        return jittorb.to_dense(matrix), jittorb.sparse_dense_matmul(matrix, b)

    mapped = jittorb.vmap(multiply, 0 if shared_rhs else (0, 1), native=True)

    def loss(values, b):
        matrices, products = mapped(values, b)
        return jittorb.sum(products), (matrices, products)

    (_, (matrices, products)), (dw, db) = jittorb.value_and_grad(
        loss, argnums=(0, 1), has_aux=True
    )(
        jittorb.convert_to_tensor(weights),
        jittorb.convert_to_tensor(rhs[0] if shared_rhs else rhs),
    )
    vectors = np.broadcast_to(rhs[0], rhs.shape) if shared_rhs else rhs
    np.testing.assert_allclose(jittorb.numpy(matrices), dense)
    expected = np.einsum("bij,bj->bi", dense, vectors)
    np.testing.assert_allclose(jittorb.numpy(products), expected)
    np.testing.assert_allclose(jittorb.numpy(dw), vectors[:, coords[:, 1]])
    db_expected = dense.sum(axis=1)
    if shared_rhs:
        db_expected = db_expected.sum(axis=0)
    np.testing.assert_allclose(jittorb.numpy(db), db_expected)


@pytest.mark.parametrize("reuse", [False, True])
def test_native_csr_values_outer_level_and_inner_rhs(jittorb, reuse):
    indptr = np.array([0, 1, 3], np.int32)
    indices = np.array([1, 0, 2], np.int32)
    values = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    pattern = jittorb.csr_sparse_matrix(indptr, indices, values[0], (2, 3))
    rhs = np.arange(18, dtype=np.float32).reshape(3, 3, 2)
    inputs = jittorb.convert_to_tensor(rhs)

    def outer(weights):
        if reuse:
            matrix = jittorb.sparse_with_values(pattern, weights)
        else:
            matrix = jittorb.csr_sparse_matrix(indptr, indices, weights, (2, 3))
        doubled = jittorb.sparse_with_values(matrix, 2 * weights)

        def inner(b):
            return jittorb.sparse_dense_matmul(doubled, b)

        return jittorb.to_dense(matrix), jittorb.vmap(inner, native=True)(inputs)

    matrices, products = jittorb.vmap(outer, native=True)(
        jittorb.convert_to_tensor(values)
    )
    dense = np.array([[[0, 1, 0], [2, 0, 3]], [[0, 4, 0], [5, 0, 6]]], np.float32)
    np.testing.assert_allclose(jittorb.numpy(matrices), dense)
    np.testing.assert_allclose(jittorb.numpy(products), 2 * dense[:, None] @ rhs)
