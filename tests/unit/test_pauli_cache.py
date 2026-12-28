"""Pauli sums are cached by value, separately from trainable sparse entries."""

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc


@pytest.mark.parametrize("fmt", ["coo", "csr"])
def test_pauli_cache_reuses_one_fixed_hamiltonian(jittorb, jittor_device, fmt):
    cache = jittorb.pauli_sum_cache()
    codes = np.array([[1], [2], [3]], dtype=np.int32)
    weights = np.array([1.0, 0.25, -0.5])
    h = cache.get(codes, weights, format=fmt)
    assert cache.get(codes.tolist(), weights.tolist(), format=fmt) is h
    assert h.values.is_stop_grad()
    h.values.sync()
    assert jittorb.device(h.values) == (
        "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
    )
    np.testing.assert_allclose(
        jittorb.numpy(jittorb.to_dense(h)),
        [[-0.5, 1 - 0.25j], [1 + 0.25j, 0.5]],
    )
    weights[0] = 0
    changed = cache.get(codes, weights, format=fmt)
    assert changed is not h
    codes[1, 0] = 1
    current = cache.get(codes, weights, format=fmt)
    assert current is not changed
    assert cache.get([[1], [2], [3]], [1, 0.25, -0.5], format=fmt) is not h
    cache.clear()
    again = cache.get(codes, weights, format=fmt)
    assert cache.get(codes, weights, format=fmt) is again
    cache.clear()
    assert cache.get(codes, weights, format=fmt) is not again
    np.testing.assert_allclose(
        jittorb.numpy(jittorb.to_dense(again)), [[-0.5, 0.25], [0.25, 0.5]]
    )


def test_pauli_cache_separates_format_precision_and_owner(jittorb):
    cache = jittorb.pauli_sum_cache()
    h = cache.get([[1]])
    assert cache.get([[1]], [1.0]) is h
    assert jittorb.pauli_sum_cache().get([[1]]) is not h
    csr = cache.get([[1]], format="csr")
    assert hasattr(csr, "crow_indices")
    tc.set_dtype("complex128")
    double = cache.get([[1]], format="csr")
    assert double is not csr
    assert str(double.values.dtype) == "complex128"


@pytest.mark.parametrize("fmt", ["coo", "csr"])
def test_cached_hamiltonian_survives_repeated_circuit_gradients(jittorb, fmt):
    cache = jittorb.pauli_sum_cache()
    h = cache.get([[3, 3], [1, 0]], [-1, 0.5], format=fmt)

    def energy(theta):
        circuit = tc.Circuit(2)
        circuit.ry(0, theta=theta)
        return tc.templates.measurements.operator_expectation(circuit, h)

    vag = jittorb.value_and_grad(energy)
    for angle in (0.3, -0.55):
        value, gradient = vag(jittorb.convert_to_tensor(np.float32(angle)))
        np.testing.assert_allclose(
            jittorb.numpy(value), -np.cos(angle) + 0.5 * np.sin(angle), atol=2e-6
        )
        np.testing.assert_allclose(
            jittorb.numpy(gradient), np.sin(angle) + 0.5 * np.cos(angle), atol=2e-6
        )


def test_pauli_cache_rejects_invalid_or_trainable_inputs(jittorb):
    cache = jittorb.pauli_sum_cache()
    for codes in ([], [0, 1], [[4]], [[-1]], [[1.5]]):
        with pytest.raises(ValueError, match="Pauli codes"):
            cache.get(codes)
    with pytest.raises(ValueError, match="weight"):
        cache.get([[1]], [1, 2])
    with pytest.raises(ValueError, match="format"):
        cache.get([[1]], format="dense")
    for weights in (jt.ones((1,)), [jt.ones(())]):
        with pytest.raises(TypeError, match="host"):
            cache.get([[1]], weights)


@pytest.mark.parametrize("fmt", ["coo", "csr"])
def test_reuse_sparse_indices_preserves_gradients(jittorb, fmt):
    h = jittorb.pauli_sum_cache().get([[1]], format=fmt)
    x = jt.array([3.0, 5.0], dtype="float32")

    def loss(values, rhs):
        updated = jittorb.sparse_with_values(h, values)
        if fmt == "csr":
            assert updated.crow_indices is h.crow_indices
            assert updated.col_indices is h.col_indices
        else:
            assert updated.indices is h.indices
        return jittorb.sum(jittorb.sparse_dense_matmul(updated, rhs))

    vag = jittorb.value_and_grad(loss, argnums=(0, 1))
    for weight in (2.0, -1.0):
        value, (dw, dx) = vag(jt.array([weight, 4.0], dtype="float32"), x)
        np.testing.assert_allclose(jittorb.numpy(value), 5 * weight + 12)
        np.testing.assert_allclose(jittorb.numpy(dw), [5, 3])
        np.testing.assert_allclose(jittorb.numpy(dx), [4, weight])
    np.testing.assert_allclose(jittorb.numpy(h.values), [1, 1])
    with pytest.raises(ValueError, match="shape"):
        jittorb.sparse_with_values(h, x[:1])
    with pytest.raises(TypeError, match="pattern"):
        jittorb.sparse_with_values(x, x)
