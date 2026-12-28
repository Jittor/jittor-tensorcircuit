"""Native batching of matrix operations with logical reduction axes."""

import numpy as np
import pytest
from scipy.linalg import expm


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_nested_native_diagonals_and_norm(jittorb, offset):
    data = np.arange(72, dtype=np.float32).reshape(2, 3, 2, 2, 3)

    def operations(x):
        return (
            jittorb.norm(x),
            jittorb.diagflat(x, offset),
            jittorb.diagonal(x, offset, 0, -1),
            jittorb.trace(x, offset, 0, -1),
        )

    mapped = jittorb.vmap(jittorb.vmap(operations, native=True), native=True)
    norm, flat, diagonal, trace = mapped(jittorb.convert_to_tensor(data))
    expected = np.diagonal(data, offset=offset, axis1=2, axis2=-1)
    matrices = [[np.diagflat(x, offset) for x in row] for row in data]
    np.testing.assert_array_equal(jittorb.numpy(flat), matrices)
    np.testing.assert_array_equal(jittorb.numpy(diagonal), expected)
    np.testing.assert_array_equal(jittorb.numpy(trace), expected.sum(axis=-1))
    np.testing.assert_allclose(
        jittorb.numpy(norm), np.linalg.norm(data.reshape(2, 3, -1), axis=-1), rtol=1e-6
    )


def test_native_det_and_expm_share_scale(jittorb):
    data = np.asarray(
        [[[0.1, 0.0], [0.1, -0.2]], [[0.0, 3.0], [-3.0, 0.0]]], np.float32
    )
    det, exponential = jittorb.vmap(
        lambda x: (jittorb.det(x), jittorb.expm(x)), native=True
    )(jittorb.convert_to_tensor(data))
    np.testing.assert_allclose(jittorb.numpy(det), np.linalg.det(data), atol=1e-6)
    np.testing.assert_allclose(
        jittorb.numpy(exponential), np.stack([expm(x) for x in data]), atol=1e-5
    )


@pytest.mark.parametrize("operation", ["qr", "rq"])
def test_native_non_negative_diagonal(jittorb, operation):
    data = np.asarray([[[1j, 2], [1, -3j]], [[-1, 1j], [2j, 4]]], dtype=np.complex64)
    factorize = getattr(jittorb, operation)
    left, right = jittorb.vmap(
        lambda x: factorize(x, non_negative_diagonal=True), native=True
    )(jittorb.convert_to_tensor(data))
    left, right = jittorb.numpy(left), jittorb.numpy(right)
    np.testing.assert_allclose(left @ right, data, atol=2e-5)
    triangular = right if operation == "qr" else left
    diagonal = np.diagonal(triangular, axis1=-2, axis2=-1)
    np.testing.assert_allclose(diagonal, np.abs(diagonal), atol=2e-6)


@pytest.mark.parametrize("sparse", [False, True])
def test_native_lobpcg_standard(jittorb, sparse):
    diagonal = np.asarray([[1, 4, 2], [7, 3, 5]], np.float32)
    matrices = np.stack([np.diag(row) for row in diagonal])
    initial = jittorb.ones((3, 2), dtype="float32")

    def solve(x):
        if sparse:
            x = jittorb.coo_sparse_matrix([[0, 0], [1, 1], [2, 2]], x, (3, 3))
        return jittorb.lobpcg_standard(x, initial)

    values, vectors, iterations = jittorb.vmap(solve, native=True)(
        jittorb.convert_to_tensor(diagonal if sparse else matrices)
    )
    values, vectors = jittorb.numpy(values), jittorb.numpy(vectors)
    np.testing.assert_array_equal(jittorb.numpy(iterations), [1, 1])
    np.testing.assert_allclose(values, [[4, 2], [7, 5]], atol=1e-6)
    np.testing.assert_allclose(matrices @ vectors, vectors * values[:, None], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)


def test_native_lobpcg_shared_matrix(jittorb):
    matrix = jittorb.convert_to_tensor(np.diag([1, 3, 2]).astype(np.float32))
    initial = jittorb.ones((4, 3, 2), dtype="float32")
    solve = jittorb.vmap(jittorb.lobpcg_standard, 1, native=True)
    values, _, _ = solve(matrix, initial)
    np.testing.assert_allclose(jittorb.numpy(values), np.tile([3, 2], (4, 1)))


def test_native_svd_rejects_data_dependent_truncation(jittorb):
    data = jittorb.ones((2, 3, 3), dtype="float32")
    mapped = jittorb.vmap(
        lambda x: jittorb.svd(x, max_truncation_error=0.1), native=True
    )
    with pytest.raises(NotImplementedError, match="max_truncation_error"):
        mapped(data)
