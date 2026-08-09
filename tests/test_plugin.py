from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc
from tensorcircuit.backends import backend_factory as tc_backend_factory
from tensornetwork.backends import backend_factory as tn_backend_factory

import jittor_tensorcircuit as jtc


class TestPlugin:
    def test_enable_is_idempotent_and_registers_both_factories(self, jittorb):
        backend_type = jtc.enable()
        assert jtc.enable() is backend_type
        assert tc_backend_factory._BACKENDS["jittor"] is backend_type
        assert tn_backend_factory._BACKENDS["jittor"] is backend_type
        assert jittorb.name == "jittor"

    def test_circuit_value_and_gradient(self, jittorb):
        backend = jittorb
        params = backend.convert_to_tensor(
            np.array([[0.2, -0.4], [0.1, 0.3]], dtype=np.float32)
        )

        def loss(p):
            circuit = tc.Circuit(2)
            circuit.rx(0, theta=p[0, 0])
            circuit.rx(1, theta=p[0, 1])
            circuit.rz(0, theta=p[1, 0])
            circuit.rz(1, theta=p[1, 1])
            return backend.real(
                circuit.expectation((tc.gates.z(), [0]))
                + circuit.expectation((tc.gates.z(), [1]))
            )

        value, gradient = backend.value_and_grad(loss)(params)
        np.testing.assert_allclose(backend.numpy(value), 1.9011276, rtol=1e-5)
        np.testing.assert_allclose(
            backend.numpy(gradient),
            np.array([[-0.19866933, 0.38941833], [0.0, 0.0]], dtype=np.float32),
            atol=1e-5,
        )

    def test_shape_distinguishes_scalar_from_length_one_vector(self, jittorb):
        backend = jittorb
        scalar = backend.convert_to_tensor(np.asarray(3.0, dtype=np.float32))
        vector = backend.convert_to_tensor(np.asarray([3.0], dtype=np.float32))
        cast_vector = backend.convert_to_tensor(vector, dtype="float64")

        assert backend.shape_tuple(scalar) == ()
        assert backend.shape_tuple(vector) == (1,)
        assert backend.shape_tuple(cast_vector) == (1,)
        np.testing.assert_array_equal(backend.numpy(backend.shape_tensor(vector)), [1])
        assert backend.shape_tuple(backend.reshape(vector, ())) == ()
        with pytest.raises(NotImplementedError, match="empty shape tensor"):
            backend.shape_tensor(scalar)

    def test_broadcast_multiplication_contract(self, jittorb):
        backend = jittorb
        left = backend.convert_to_tensor(np.array([1.0, 2.0, 3.0]))
        tensor = backend.convert_to_tensor(np.arange(12.0).reshape(3, 2, 2))
        right = backend.convert_to_tensor(np.array([1.0, 2.0]))

        np.testing.assert_allclose(
            backend.numpy(backend.broadcast_left_multiplication(left, tensor)),
            np.asarray([1.0, 2.0, 3.0]).reshape(3, 1, 1)
            * np.arange(12.0).reshape(3, 2, 2),
        )
        np.testing.assert_allclose(
            backend.numpy(backend.broadcast_right_multiplication(tensor, right)),
            np.arange(12.0).reshape(3, 2, 2) * np.asarray([1.0, 2.0]),
        )
        with pytest.raises(ValueError):
            backend.broadcast_left_multiplication(tensor, tensor)
        with pytest.raises(ValueError):
            backend.broadcast_right_multiplication(tensor, tensor)

    def test_complex_qr_with_non_negative_diagonal(self, jittorb):
        backend = jittorb
        matrix = np.array(
            [[1.0 + 2.0j, 2.0 - 1.0j], [3.0 + 0.5j, -1.0 + 4.0j]],
            dtype=np.complex64,
        )
        q, r = backend.qr(
            backend.convert_to_tensor(matrix),
            pivot_axis=1,
            non_negative_diagonal=True,
        )
        qn, rn = backend.numpy(q), backend.numpy(r)

        np.testing.assert_allclose(qn @ rn, matrix, atol=1e-5)
        np.testing.assert_allclose(qn.conj().T @ qn, np.eye(2), atol=1e-5)
        np.testing.assert_allclose(np.imag(np.diag(rn)), 0.0, atol=1e-5)
        assert np.all(np.real(np.diag(rn)) >= 0.0)

        r, q = backend.rq(
            backend.convert_to_tensor(matrix),
            pivot_axis=1,
            non_negative_diagonal=True,
        )
        rn, qn = backend.numpy(r), backend.numpy(q)
        np.testing.assert_allclose(rn @ qn, matrix, atol=1e-5)
        np.testing.assert_allclose(qn @ qn.conj().T, np.eye(2), atol=1e-5)
        np.testing.assert_allclose(np.imag(np.diag(rn)), 0.0, atol=1e-5)
        assert np.all(np.real(np.diag(rn)) >= 0.0)

    def test_complex_qr_rq_phase_direction(self, jittorb):
        backend = jittorb
        identity = np.eye(2, dtype=np.complex64)
        triangular = np.array([[1.0j, 2.0 + 3.0j], [0.0, -1.0j]], dtype=np.complex64)
        mocked_q = backend.convert_to_tensor(identity)
        mocked_r = backend.convert_to_tensor(triangular)

        with patch.object(jt.linalg, "qr", return_value=(mocked_q, mocked_r)):
            q, r = backend.qr(
                backend.convert_to_tensor(triangular),
                pivot_axis=1,
                non_negative_diagonal=True,
            )
        qn, rn = backend.numpy(q), backend.numpy(r)
        np.testing.assert_allclose(qn @ rn, triangular, atol=1e-5)
        np.testing.assert_allclose(np.imag(np.diag(rn)), 0.0, atol=1e-5)
        assert np.all(np.real(np.diag(rn)) >= 0.0)

        rq_input = (identity @ triangular).conj().T
        with patch.object(jt.linalg, "qr", return_value=(mocked_q, mocked_r)):
            r, q = backend.rq(
                backend.convert_to_tensor(rq_input),
                pivot_axis=1,
                non_negative_diagonal=True,
            )
        rn, qn = backend.numpy(r), backend.numpy(q)
        np.testing.assert_allclose(rn @ qn, rq_input, atol=1e-5)
        np.testing.assert_allclose(np.imag(np.diag(rn)), 0.0, atol=1e-5)
        assert np.all(np.real(np.diag(rn)) >= 0.0)
