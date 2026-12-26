"""Bounded higher-AD, optimizer-group and empty-sparse integration contracts."""

from collections import OrderedDict

import jittor as jt
import numpy as np
import pytest


def _check(backend, device, tensor, expected, tolerance=3e-6):
    tensor.sync(device_sync=True, weak_sync=False)
    assert tuple(tensor.shape) == expected.shape
    assert backend.dtype(tensor) == str(expected.dtype)
    if expected.size:
        assert tensor.location() == ("device" if device in ("cuda", "acl") else "cpu")
        assert backend.device(tensor) == (
            "gpu:0" if device in ("cuda", "acl") else "cpu"
        )
    # Leave live optimizer storage on its original device.
    snapshot = backend.device_move(tensor, "cpu")
    snapshot.sync(device_sync=True, weak_sync=False)
    np.testing.assert_allclose(
        backend.numpy(snapshot), expected, rtol=tolerance, atol=tolerance
    )


def _complex_coordinates(backend, value):
    return backend.cast(value[0], "complex128") + 1j * backend.cast(
        value[1], "complex128"
    )


def test_complex128_jacobians_in_explicit_real_coordinates(jittorb, jittor_device):
    # Non-holomorphic/general complex Jacobians need 2n real coordinates;
    # this test deliberately does not impose a complex-only Jacobian convention.
    data = np.asarray([[0.4, -0.7], [0.2, 0.3]], dtype=np.float64)
    inputs = jittorb.convert_to_tensor(data)
    scale = 0.7

    def function(value, *, scale):
        z = _complex_coordinates(jittorb, value)
        return scale * jittorb.stack([jittorb.real(z**2), jittorb.imag(z**2)])

    expected = np.zeros((2, 2, 2, 2), dtype=np.float64)
    for i in range(2):
        expected[0, i, 0, i] = 2 * scale * data[0, i]
        expected[0, i, 1, i] = -2 * scale * data[1, i]
        expected[1, i, 0, i] = 2 * scale * data[1, i]
        expected[1, i, 1, i] = 2 * scale * data[0, i]
    for mode in ("jacfwd", "jacrev"):
        actual = getattr(jittorb, mode)(function)(inputs, scale=scale)
        _check(jittorb, jittor_device, actual, expected, tolerance=2e-11)


def test_complex128_real_loss_hessian_has_cross_components(jittorb, jittor_device):
    data = np.asarray([[0.4, -0.7], [0.2, 0.3]], dtype=np.float64)

    def loss(value):
        z = _complex_coordinates(jittorb, value)
        magnitude = jittorb.real(z * jittorb.conj(z))
        return jittorb.sum(magnitude**2)

    expected = np.zeros((2, 2, 2, 2), dtype=np.float64)
    for i in range(2):
        x, y = data[:, i]
        expected[0, i, 0, i] = 12 * x**2 + 4 * y**2
        expected[1, i, 1, i] = 4 * x**2 + 12 * y**2
        expected[0, i, 1, i] = expected[1, i, 0, i] = 8 * x * y
    actual = jittorb.hessian(loss)(jittorb.convert_to_tensor(data))
    _check(jittorb, jittor_device, actual, expected, tolerance=2e-11)


def test_optimizer_many_group_leaves_and_independent_snapshot(jittorb, jittor_device):
    target = "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
    initial = [
        np.linspace(-0.4, 0.7, (1, 3, 17, 257)[i % 4], dtype=np.float32) + i / 100
        for i in range(24)
    ]
    hyperparameters = [(0.03, 0.0, 0.0), (0.05, 0.8, 0.2), (0.02, 0.9, 0.0)]
    decay = 0.04

    def parameter(data):
        value = jittorb.device_move(jittorb.convert_to_tensor(data), target)
        value.sync(device_sync=True, weak_sync=False)
        return value

    def factory(leaves):
        groups = [
            {
                "params": leaves[index * 8 : (index + 1) * 8],
                "lr": lr,
                "momentum": momentum,
                "dampening": dampening,
            }
            for index, (lr, momentum, dampening) in enumerate(hyperparameters)
        ]
        return jt.optim.SGD(groups, lr=0.1, weight_decay=decay)

    def tree(leaves):
        return OrderedDict([("weights", tuple(leaves)), ("empty", [None, {}])])

    params = tree([parameter(data) for data in initial])
    optimizer = jittorb.optimizer(factory)
    expected = [data.copy() for data in initial]
    buffers = [None] * len(initial)

    def advance(step, adapter, current):
        gradients = [
            np.full_like(data, (step + 1) * 0.03 + (index - 12) * 0.01)
            for index, data in enumerate(initial)
        ]
        previous = current["weights"]
        result = adapter.update(tree([parameter(g) for g in gradients]), current)
        assert all(a is b for a, b in zip(previous, result["weights"]))
        assert result["empty"] == [None, {}]
        return result, gradients

    def advance_reference(gradients):
        for index, gradient in enumerate(gradients):
            lr, momentum, dampening = hyperparameters[index // 8]
            update = gradient + decay * expected[index]
            if momentum:
                buffers[index] = (
                    update.copy()
                    if buffers[index] is None
                    else momentum * buffers[index] + (1 - dampening) * update
                )
                update = buffers[index]
            expected[index] -= lr * update

    for step in range(2):
        params, gradients = advance(step, optimizer, params)
        advance_reference(gradients)
        for actual, reference in zip(params["weights"], expected):
            _check(jittorb, jittor_device, actual, reference)

    def copy_state(value):
        if isinstance(value, jt.Var):
            value = value.copy().stop_grad()
            value.sync(device_sync=True, weak_sync=False)
        return value

    saved_state = jittorb.tree_map(copy_state, optimizer.optimizer.state_dict())
    saved_leaves, _ = jittorb.tree_flatten(saved_state)
    snapshot_tensors = [value for value in saved_leaves if isinstance(value, jt.Var)]
    snapshot_arrays = [
        jittorb.numpy(jittorb.device_move(value, "cpu")).copy()
        for value in snapshot_tensors
    ]
    saved_step = optimizer.optimizer.n_step

    def restored_factory(leaves):
        native = factory(leaves)
        native.load_state_dict(saved_state)
        native.n_step = saved_step
        return native

    restored = jittorb.optimizer(restored_factory)
    restored_params = tree([parameter(data.copy()) for data in expected])
    for step in range(2, 4):
        params, gradients = advance(step, optimizer, params)
        advance_reference(gradients)
        # Updating the original alone must not mutate the saved checkpoint.
        for tensor, snapshot in zip(snapshot_tensors, snapshot_arrays):
            _check(jittorb, jittor_device, tensor, snapshot, tolerance=0)
        restored_params, _ = advance(step, restored, restored_params)
        for actual, resumed, reference in zip(
            params["weights"], restored_params["weights"], expected
        ):
            _check(jittorb, jittor_device, actual, reference)
            _check(jittorb, jittor_device, resumed, reference)
        assert optimizer.optimizer.n_step == restored.optimizer.n_step == step + 1
    for tensor, snapshot in zip(snapshot_tensors, snapshot_arrays):
        _check(jittorb, jittor_device, tensor, snapshot, tolerance=0)


@pytest.mark.parametrize(
    "shape,dtype,csr",
    [
        ((3, 4), "complex64", False),
        ((3, 4), "complex128", True),
        ((0, 4), "float32", False),
        ((3, 0), "float64", True),
    ],
)
def test_empty_sparse_coo_csr_products_and_gradients(
    jittorb, jittor_device, monkeypatch, shape, dtype, csr
):
    rows, columns = shape
    indices = jittorb.convert_to_tensor(np.empty((0, 2), dtype=np.int32))
    values = jittorb.convert_to_tensor(np.empty((0,), dtype=dtype))
    vector = jittorb.convert_to_tensor(np.ones(columns, dtype=dtype))
    matrix = jittorb.convert_to_tensor(np.ones((columns, 2), dtype=dtype))

    def objective(entries, rhs_vector, rhs_matrix):
        sparse = jittorb.coo_sparse_matrix(indices, entries, shape).coalesce()
        if csr:
            sparse = jittorb.sparse_csr_from_coo(sparse, strict=True)
        dense = jittorb.to_dense(sparse)
        product_vector = jittorb.sparse_dense_matmul(sparse, rhs_vector)
        product_matrix = jittorb.sparse_dense_matmul(sparse, rhs_matrix)
        loss = jittorb.sum(jittorb.real(product_vector))
        loss += jittorb.sum(jittorb.real(product_matrix))
        return loss, (dense, product_vector, product_matrix)

    def forbidden(*args, **kwargs):
        raise AssertionError("empty sparse computation must not fetch arrays")

    with monkeypatch.context() as guard:
        guard.setattr(jt.Var, "numpy", forbidden)
        guard.setattr(jittorb, "numpy", forbidden)
        (loss, outputs), gradients = jittorb.value_and_grad(
            objective, argnums=(0, 1, 2), has_aux=True
        )(values, vector, matrix)
    real_dtype = "float64" if dtype in ("float64", "complex128") else "float32"
    expected = [
        np.asarray(0, dtype=real_dtype),
        np.zeros(shape, dtype=dtype),
        np.zeros(rows, dtype=dtype),
        np.zeros((rows, 2), dtype=dtype),
        np.zeros(0, dtype=dtype),
        np.zeros(columns, dtype=dtype),
        np.zeros((columns, 2), dtype=dtype),
    ]
    for actual, reference in zip((loss, *outputs, *gradients), expected):
        _check(jittorb, jittor_device, actual, reference)
