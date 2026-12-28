"""Native batching and sparse regressions with independent complex oracles.

For real losses, gradients use the conjugate-Wirtinger convention: a weighted
squared norm has cotangent ``2 * weights * output``. References below use
NumPy solves and explicit adjoints, never a loop over the Jittor operation.
"""

import jittor as jt
import numpy as np
import pytest


def _check_results(backend, device, actual, expected):
    # Check all physical locations before any numpy() call can fetch storage.
    for name, value in actual.items():
        value.sync()
        assert value.location() == (
            "device" if device in ("cuda", "acl") else "cpu"
        ), name
        assert backend.device(value) == (
            "gpu:0" if device in ("cuda", "acl") else "cpu"
        ), name
        assert tuple(value.shape) == expected[name].shape, name
        assert backend.dtype(value) == str(expected[name].dtype), name
    for name, value in actual.items():
        np.testing.assert_allclose(
            backend.numpy(value), expected[name], atol=5e-6, rtol=5e-5, err_msg=name
        )


def _weighted_norm(backend, value, weights):
    return backend.sum(weights * backend.real(backend.conj(value) * value))


@pytest.mark.parametrize("shared", ["matrix", "rhs"])
@pytest.mark.parametrize("rhs_kind", ["vector", "matrix"])
def test_native_vmap_complex_solve_shared_inputs(
    jittorb, jittor_device, shared, rhs_kind
):
    rng = np.random.default_rng(821)

    def complex_data(shape):
        return (rng.normal(size=shape) + 0.3j * rng.normal(size=shape)).astype(
            np.complex64
        )

    matrices = 0.15 * complex_data((3, 2, 2)) + 2 * np.eye(2, dtype=np.complex64)
    rhs_shape = (2,) if rhs_kind == "vector" else (2, 3)
    rhs_batch = complex_data((3,) + rhs_shape)
    a_np = matrices[0] if shared == "matrix" else matrices
    b_np = rhs_batch[0] if shared == "rhs" else rhs_batch

    # Explicit column matrices avoid NumPy 1.x/2.x vector-RHS ambiguity.
    solutions, a_grads, b_grads = [], [], []
    output_shape = (3,) + rhs_shape
    weights_np = np.linspace(0.6, 1.4, np.prod(output_shape), dtype=np.float32).reshape(
        output_shape
    )
    for i in range(3):
        a = np.asarray(a_np if shared == "matrix" else a_np[i], dtype=np.complex128)
        b = np.asarray(b_np if shared == "rhs" else b_np[i], dtype=np.complex128)
        b_column = b[:, None] if rhs_kind == "vector" else b
        x = np.linalg.solve(a, b_column)
        weight = weights_np[i, :, None] if rhs_kind == "vector" else weights_np[i]
        # dB = A^-H dX; dA = -dB X^H, with dX = 2 W X.
        gb = np.linalg.solve(a.conj().T, 2 * weight * x)
        a_grads.append(-gb @ x.conj().T)
        b_grads.append(gb[:, 0] if rhs_kind == "vector" else gb)
        solutions.append(x[:, 0] if rhs_kind == "vector" else x)
    solutions = np.stack(solutions)
    a_grads, b_grads = np.stack(a_grads), np.stack(b_grads)
    if shared == "matrix":
        a_grads = a_grads.sum(axis=0)
    else:
        b_grads = b_grads.sum(axis=0)

    calls = []

    def solve(a, b):
        calls.append(1)
        return jittorb.solve(a, b)

    mapped = jittorb.vmap(solve, 1 if shared == "matrix" else 0, native=True)
    weights = jittorb.convert_to_tensor(weights_np)

    def loss(a, b):
        output = mapped(a, b)
        return _weighted_norm(jittorb, output, weights), output

    (value, output), (ga, gb) = jittorb.value_and_grad(
        loss, argnums=(0, 1), has_aux=True
    )(jittorb.convert_to_tensor(a_np), jittorb.convert_to_tensor(b_np))
    assert calls == [1]
    _check_results(
        jittorb,
        jittor_device,
        {"output": output, "value": value, "matrix_grad": ga, "rhs_grad": gb},
        {
            "output": solutions.astype(np.complex64),
            "value": np.asarray(
                np.sum(weights_np * np.abs(solutions) ** 2), np.float32
            ),
            "matrix_grad": a_grads.astype(np.complex64),
            "rhs_grad": b_grads.astype(np.complex64),
        },
    )


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_native_vmap_shared_target_has_per_example_gradient(
    jittorb, jittor_device, dtype
):
    data = np.asarray([[0.4, -0.7], [1.2, 0.3], [-0.2, 0.9]], dtype=dtype)
    weights_np = np.asarray([0.8, -0.6], dtype=dtype)
    if dtype == "complex64":
        data += np.asarray([[0.3j, -0.2j], [0.1j, 0.4j], [-0.5j, 0.2j]], dtype=dtype)
        weights_np += np.asarray([0.2j, -0.4j], dtype=dtype)
    inputs = jittorb.convert_to_tensor(data)
    shared = jittorb.convert_to_tensor(weights_np)

    def loss(row, weight):
        return _weighted_norm(jittorb, row * weight, 1)

    calls = []

    def sample_gradient(row):
        calls.append("per-example")
        return jittorb.grad(lambda weight: loss(row, weight))(shared)

    def sample_loss(row, weight):
        calls.append("sum")
        return loss(row, weight)

    per_example = jittorb.vmap(sample_gradient, native=True)(inputs)
    # Differentiating outside vmap still sums the shared parameter's uses.
    mapped_loss = jittorb.vmap(sample_loss, native=True)
    total = jittorb.grad(lambda weight: jittorb.sum(mapped_loss(inputs, weight)))(
        shared
    )
    assert calls == ["per-example", "sum"]
    expected = (2 * np.abs(data) ** 2 * weights_np).astype(dtype)
    _check_results(
        jittorb,
        jittor_device,
        {"per_example": per_example, "total": total},
        {"per_example": expected, "total": expected.sum(axis=0)},
    )


@pytest.mark.parametrize("rhs_kind", ["vector", "matrix"])
def test_complex_coalesce_spmm_values_and_two_input_gradients(
    jittorb, jittor_device, monkeypatch, rhs_kind
):
    # Unsorted duplicates, rectangular shape, and two completely empty rows.
    indices_np = np.asarray([[2, 1], [0, 2], [2, 1], [3, 0], [0, 2], [2, 3]], np.int32)
    values_np = np.asarray(
        [0.8 + 0.2j, -0.4 + 0.5j, 0.3 - 0.6j, 1.1 + 0.3j, 0.7 - 0.1j, -0.2 + 0.4j],
        np.complex64,
    )
    rng = np.random.default_rng(822)
    rhs_shape = (4,) if rhs_kind == "vector" else (4, 3)
    rhs_np = (rng.normal(size=rhs_shape) + 0.4j * rng.normal(size=rhs_shape)).astype(
        np.complex64
    )
    rows, cols = indices_np.T
    dense = np.zeros((5, 4), dtype=np.complex128)
    np.add.at(dense, (rows, cols), values_np)
    rhs = rhs_np.astype(np.complex128)
    product = dense @ rhs
    weights_np = np.linspace(0.7, 1.6, product.size, dtype=np.float32).reshape(
        product.shape
    )
    cotangent = 2 * weights_np * product
    cotangent_matrix = cotangent[:, None] if rhs_kind == "vector" else cotangent
    rhs_matrix = rhs[:, None] if rhs_kind == "vector" else rhs
    # Every original duplicate receives the same merged-coordinate gradient.
    value_grads = (cotangent_matrix[rows] * rhs_matrix[cols].conj()).sum(axis=1)
    rhs_grads = dense.conj().T @ cotangent
    unique_keys = np.unique(rows * 4 + cols)
    merged_indices = np.stack([unique_keys // 4, unique_keys % 4])
    merged_values = dense[merged_indices[0], merged_indices[1]]

    indices = jittorb.convert_to_tensor(indices_np)
    weights = jittorb.convert_to_tensor(weights_np)

    def loss(values, b):
        coalesced = jittorb.coo_sparse_matrix(indices, values, (5, 4)).coalesce()
        result = jittorb.sparse_dense_matmul(coalesced, b)
        return _weighted_norm(jittorb, result, weights), (
            result,
            coalesced.indices,
            coalesced.values,
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("coalesce/spmm must not fetch arrays to host")

    with monkeypatch.context() as guard:
        guard.setattr(jt.Var, "numpy", forbidden)
        guard.setattr(jittorb, "numpy", forbidden)
        (value, (output, out_indices, out_values)), (gv, gb) = jittorb.value_and_grad(
            loss, argnums=(0, 1), has_aux=True
        )(jittorb.convert_to_tensor(values_np), jittorb.convert_to_tensor(rhs_np))
    _check_results(
        jittorb,
        jittor_device,
        {
            "value": value,
            "output": output,
            "indices": out_indices,
            "merged_values": out_values,
            "values_grad": gv,
            "rhs_grad": gb,
        },
        {
            "value": np.asarray(np.sum(weights_np * np.abs(product) ** 2), np.float32),
            "output": product.astype(np.complex64),
            "indices": merged_indices.astype(np.int32),
            "merged_values": merged_values.astype(np.complex64),
            "values_grad": value_grads.astype(np.complex64),
            "rhs_grad": rhs_grads.astype(np.complex64),
        },
    )
