from functools import partial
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

    def test_mps_rank_truncation_state_and_expectation_are_consistent(self, jittorb):
        params = jittorb.convert_to_tensor(np.array([0.23, -0.41], dtype=np.float32))
        circuit = tc.MPSCircuit(4, split={"max_singular_values": 1})
        circuit.ry(0, theta=0.37)
        circuit.rx(1, theta=params[0])
        circuit.cnot(0, 2)
        circuit.ry(3, theta=params[1])
        circuit.cnot(1, 3)
        circuit.rxx(1, 2, theta=params[0] - 0.3 * params[1])

        state = np.asarray(jittorb.numpy(circuit.state()))
        z = np.diag([1.0, -1.0]).astype(np.complex64)
        observable = np.kron(np.kron(np.kron(z, np.eye(2)), np.eye(2)), z)
        expected = np.vdot(state, observable @ state)
        actual = circuit.expectation_ps(z=[0, 3])

        assert all(
            tensor.shape[0] <= 1 and tensor.shape[-1] <= 1
            for tensor in circuit._mps.tensors
        )
        assert np.isfinite(np.linalg.norm(state)) and np.linalg.norm(state) > 0
        np.testing.assert_allclose(jittorb.numpy(actual), expected, atol=2e-5)

    @pytest.mark.parametrize(
        "split,expected_rank",
        [
            ({"max_truncation_err": 0.3}, 1),
            ({"max_truncation_err": 0.3, "relative": True}, 2),
            ({"max_truncation_err": 0.35, "relative": True}, 1),
            ({"max_singular_values": 1, "max_truncation_err": 0.1}, 1),
            (
                {
                    "max_singular_values": 1,
                    "max_truncation_err": 0.1,
                    "relative": True,
                },
                1,
            ),
        ],
        ids=[
            "absolute",
            "relative-keep",
            "relative-truncate",
            "rank-absolute",
            "rank-relative",
        ],
    )
    def test_mps_error_truncation_applies_requested_bound(
        self, jittorb, jittor_device, split, expected_rank
    ):
        theta = 0.6
        # The Schmidt values are cos(theta/2) and sin(theta/2). Relative
        # thresholds use the largest value, so 0.3 keeps both only in that mode.
        # All cases remain away from a rank transition at this parameter.

        def build_circuit(angle):
            result = tc.MPSCircuit(2, split=split)
            result.ry(0, theta=angle)
            result.cnot(0, 1)
            return result

        circuit = build_circuit(theta)
        state = circuit.state()
        assert [tuple(tensor.shape) for tensor in circuit._mps.tensors] == [
            (1, 2, expected_rank),
            (expected_rank, 2, 1),
        ]

        parameter = jittorb.convert_to_tensor(np.asarray([theta], dtype=np.float32))

        def retained_norm(values):
            truncated_state = build_circuit(values[0]).state()
            norm = jittorb.real(
                jittorb.sum(truncated_state * jittorb.conj(truncated_state))
            )
            return norm, truncated_state

        (value, gradient_state), gradient = jittorb.value_and_grad(
            retained_norm, has_aux=True
        )(parameter)
        expected_device = "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
        expected_location = "device" if jittor_device in ("cuda", "acl") else "cpu"
        for tensor, dtype, shape in (
            (state, "complex64", (4,)),
            (gradient_state, "complex64", (4,)),
            (value, "float32", ()),
            (gradient, "float32", (1,)),
        ):
            tensor.sync(device_sync=True, weak_sync=False)
            assert tensor.location() == expected_location
            assert jittorb.device(tensor) == expected_device
            assert jittorb.dtype(tensor) == dtype
            assert tuple(tensor.shape) == shape

        expected_state = np.asarray(
            [np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)], dtype=np.complex64
        )
        expected_norm = 1.0
        expected_gradient = 0.0
        if expected_rank == 1:
            expected_state[-1] = 0.0
            expected_norm = np.cos(theta / 2) ** 2
            expected_gradient = -0.5 * np.sin(theta)
        for output_state in (state, gradient_state):
            np.testing.assert_allclose(
                jittorb.numpy(output_state), expected_state, atol=2e-5
            )
        np.testing.assert_allclose(jittorb.numpy(value), expected_norm, atol=2e-5)
        np.testing.assert_allclose(
            jittorb.numpy(gradient), [expected_gradient], atol=2e-4
        )

    def test_pytree_grad_has_aux_and_optimizer(self, jittorb):
        backend = jittorb
        params = {
            "a": backend.convert_to_tensor(np.array([2.0, -1.0], np.float32)),
            "b": [backend.convert_to_tensor(np.array([0.5], np.float32))],
        }

        def objective(tree, scale):
            value = scale * (
                backend.sum(tree["a"] ** 2) + backend.sum(tree["b"][0] ** 2)
            )
            return value, backend.sum(tree["a"]), backend.sum(tree["b"][0])

        scale = backend.convert_to_tensor(np.asarray(3.0, np.float32))
        result, (tree_gradient, scale_gradient) = backend.value_and_grad(
            objective, argnums=(0, 1), has_aux=True
        )(params, scale)
        np.testing.assert_allclose(backend.numpy(result[0]), 15.75)
        np.testing.assert_allclose(backend.numpy(tree_gradient["a"]), [12.0, -6.0])
        np.testing.assert_allclose(backend.numpy(tree_gradient["b"][0]), [3.0])
        np.testing.assert_allclose(backend.numpy(scale_gradient), 5.25)

        gradient, auxiliary = backend.grad(objective, has_aux=True)(params, scale)
        assert isinstance(auxiliary, tuple) and len(auxiliary) == 2
        np.testing.assert_allclose(backend.numpy(gradient["a"]), [12.0, -6.0])
        np.testing.assert_allclose(backend.numpy(auxiliary[0]), 1.0)
        np.testing.assert_allclose(backend.numpy(auxiliary[1]), 0.5)

        trainable = {
            "a": backend.convert_to_tensor(np.array([2.0, -1.0], np.float32)),
            "b": [backend.convert_to_tensor(np.array([0.5], np.float32))],
        }
        optimizer = backend.optimizer(partial(jt.optim.Adam, lr=0.1))
        value_and_grad = backend.value_and_grad(
            lambda tree: backend.sum(tree["a"] ** 2) + backend.sum(tree["b"][0] ** 2)
        )
        initial, _ = value_and_grad(trainable)
        initial_value = float(backend.numpy(initial))
        for _ in range(8):
            _, gradients = value_and_grad(trainable)
            trainable = optimizer.update(gradients, trainable)
        final, _ = value_and_grad(trainable)
        assert float(backend.numpy(final)) < initial_value

    def test_random_dtype_aliases_and_seeded_high_precision(self, jittorb):
        backend = jittorb
        generator = backend.set_random_state(9, get_only=True)
        stateful_normal = backend.stateful_randn(generator, (4,), dtype="64")
        stateful_uniform = backend.stateful_randu(generator, (4,), dtype="32")
        assert backend.dtype(stateful_normal) == "float64"
        assert backend.dtype(stateful_uniform) == "float32"

        for dtype in ("float64", "complex64", "complex128"):
            first = backend.randn((8,), dtype=dtype, seed=17)
            second = backend.randn((8,), dtype=dtype, seed=17)
            assert backend.dtype(first) == dtype
            np.testing.assert_array_equal(backend.numpy(first), backend.numpy(second))

        uniform = backend.random_uniform(
            (8,), boundaries=(1.0, 2.0), dtype="complex128", seed=23
        )
        assert backend.dtype(uniform) == "complex128"
        values = backend.numpy(uniform)
        assert np.all((values.real >= 1.0) & (values.real < 2.0))
        assert np.all((values.imag >= 1.0) & (values.imag < 2.0))

    def test_shape_distinguishes_scalar_from_length_one_vector(self, jittorb):
        backend = jittorb
        scalar = backend.convert_to_tensor(np.asarray(3.0, dtype=np.float32))
        vector = backend.convert_to_tensor(np.asarray([3.0], dtype=np.float32))
        cast_vector = backend.convert_to_tensor(vector, dtype="float64")

        assert backend.shape_tuple(scalar) == ()
        assert backend.shape_tuple(vector) == (1,)
        assert backend.shape_tuple(cast_vector) == (1,)
        np.testing.assert_array_equal(backend.shape_tensor(vector), [1])
        scalar_shape = backend.shape_tensor(scalar)
        assert backend.shape_tuple(scalar_shape) == (0,)
        np.testing.assert_array_equal(scalar_shape, [])
        assert backend.shape_tuple(backend.reshape(vector, ())) == ()

    def test_zero_dimensional_contract_survives_native_ops(self, jittorb):
        backend = jittorb
        vector = backend.convert_to_tensor(np.array([2.0, 3.0], dtype=np.float32))

        reduced = backend.sum(vector)
        indexed = vector[0]
        contracted = backend.tensordot(vector, vector, axes=1)
        einsum = backend.einsum("i,i->", vector, vector)
        reshaped = backend.reshaped(backend.ones([], dtype="float32"), 2)

        for scalar in (reduced, indexed, contracted, einsum, reshaped):
            assert backend.shape_tuple(scalar) == ()
            assert backend.numpy(scalar).shape == ()

        broadcast = backend.addition(reduced, vector)
        assert backend.shape_tuple(broadcast) == (2,)
        np.testing.assert_allclose(backend.numpy(broadcast), [7.0, 8.0])

        restored = backend.deserialize_tensor(backend.serialize_tensor(reduced))
        assert backend.shape_tuple(restored) == ()
        np.testing.assert_allclose(backend.numpy(restored), 5.0)

        x = backend.convert_to_tensor(np.asarray(2.0, dtype=np.float32))
        value, gradient = backend.value_and_grad(lambda a: a**3)(x)
        assert backend.shape_tuple(value) == ()
        assert backend.shape_tuple(gradient) == ()
        np.testing.assert_allclose(backend.numpy(value), 8.0)
        np.testing.assert_allclose(backend.numpy(gradient), 12.0)

    def test_complex128_dtype_and_circuit_gradient(self, jittorb):
        backend = jittorb
        tc.set_dtype("complex128")

        complex_values = backend.convert_to_tensor(
            np.array([1.0 + 2.0j, 3.0 - 4.0j], dtype=np.complex128)
        )
        assert backend.dtype(complex_values) == "complex128"
        assert backend.dtype(backend.ones([2], dtype="complex128")) == "complex128"
        assert backend.dtype(backend.cast(complex_values, "complex64")) == "complex64"
        assert backend.dtype(backend.randn((2,), dtype="complex128")) == "complex128"
        np.testing.assert_array_equal(backend.numpy(complex_values), [1 + 2j, 3 - 4j])

        parameter = backend.convert_to_tensor(np.asarray(0.2, dtype=np.float64))

        def loss(theta):
            circuit = tc.Circuit(1)
            circuit.rx(0, theta=theta)
            return backend.real(circuit.expectation((tc.gates.z(), [0])))

        value, gradient = backend.value_and_grad(loss)(parameter)
        np.testing.assert_allclose(backend.numpy(value), np.cos(0.2), rtol=1e-9)
        np.testing.assert_allclose(backend.numpy(gradient), -np.sin(0.2), rtol=1e-8)

    def test_real_and_complex_jvp(self, jittorb):
        backend = jittorb
        inputs = backend.convert_to_tensor(np.array([1.0, 2.0], dtype=np.float32))
        tangents = backend.convert_to_tensor(np.array([3.0, 4.0], dtype=np.float32))

        value, tangent = backend.jvp(lambda x: x**2, inputs, tangents)
        np.testing.assert_allclose(backend.numpy(value), [1.0, 4.0])
        np.testing.assert_allclose(backend.numpy(tangent), [6.0, 16.0])

        values, tangents = backend.jvp(
            lambda x, y: (x + y, x - y),
            [inputs, inputs * 2.0],
            [tangents, tangents * 2.0],
        )
        np.testing.assert_allclose(backend.numpy(values[0]), [3.0, 6.0])
        np.testing.assert_allclose(backend.numpy(values[1]), [-1.0, -2.0])
        np.testing.assert_allclose(backend.numpy(tangents[0]), [9.0, 12.0])
        np.testing.assert_allclose(backend.numpy(tangents[1]), [-3.0, -4.0])

        for dtype, tolerance in ((np.complex64, 1e-5), (np.complex128, 1e-10)):
            complex_inputs = backend.convert_to_tensor(
                np.array([1.0 + 2.0j, -0.5 + 0.25j], dtype=dtype)
            )
            complex_tangents = backend.convert_to_tensor(
                np.array([3.0 - 1.0j, 2.0 + 0.5j], dtype=dtype)
            )
            _, complex_jvp = backend.jvp(
                lambda x: x**2, complex_inputs, complex_tangents
            )
            np.testing.assert_allclose(
                backend.numpy(complex_jvp),
                2 * backend.numpy(complex_inputs) * backend.numpy(complex_tangents),
                atol=tolerance,
            )

    def test_native_vmap_builds_parameterized_gate(self, jittorb):
        angles_numpy = np.asarray([0.0, 0.3, -0.7], dtype=np.float32)
        angles = jittorb.convert_to_tensor(angles_numpy)

        matrices = jt.vmap(lambda theta: tc.gates.rx_gate(theta).tensor)(angles)
        expected = np.stack(
            [
                np.asarray(
                    [
                        [np.cos(theta / 2), -1.0j * np.sin(theta / 2)],
                        [-1.0j * np.sin(theta / 2), np.cos(theta / 2)],
                    ],
                    dtype=np.complex64,
                )
                for theta in angles_numpy
            ]
        )

        np.testing.assert_allclose(jittorb.numpy(matrices), expected, atol=1e-6)

    def test_jacfwd_and_hessian(self, jittorb):
        backend = jittorb
        inputs = backend.convert_to_tensor(np.array([1.0, 2.0], dtype=np.float32))
        jacobian = backend.jacfwd(lambda x: x**2)(inputs)
        hessian = backend.hessian(lambda x: backend.sum(x**3))(inputs)

        np.testing.assert_allclose(backend.numpy(jacobian), np.diag([2.0, 4.0]))
        np.testing.assert_allclose(backend.numpy(hessian), np.diag([6.0, 12.0]))

    def test_vectorized_value_and_grad(self, jittorb):
        backend = jittorb
        samples = backend.convert_to_tensor(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        )
        weights = backend.convert_to_tensor(np.array([0.5, 2.0], dtype=np.float32))

        def loss(sample, weight):
            return backend.sum((sample * weight) ** 2)

        values, (sample_gradients, weight_gradient) = backend.vvag(
            loss, argnums=(0, 1), vectorized_argnums=0
        )(samples, weights)

        expected_values = np.sum(
            (backend.numpy(samples) * backend.numpy(weights)) ** 2, axis=1
        )
        expected_sample_gradients = (
            2 * backend.numpy(samples) * backend.numpy(weights) ** 2
        )
        expected_weight_gradient = np.sum(
            2 * backend.numpy(samples) ** 2 * backend.numpy(weights), axis=0
        )
        np.testing.assert_allclose(backend.numpy(values), expected_values)
        np.testing.assert_allclose(
            backend.numpy(sample_gradients), expected_sample_gradients
        )
        np.testing.assert_allclose(
            backend.numpy(weight_gradient), expected_weight_gradient
        )

        def loss_with_aux(sample, weight):
            value = loss(sample, weight)
            return value, backend.sum(sample)

        (aux_values, auxiliary), aux_gradient = backend.vvag(
            loss_with_aux,
            argnums=1,
            vectorized_argnums=0,
            has_aux=True,
        )(samples, weights)
        np.testing.assert_allclose(backend.numpy(aux_values), expected_values)
        np.testing.assert_allclose(
            backend.numpy(auxiliary), np.sum(backend.numpy(samples), axis=1)
        )
        np.testing.assert_allclose(
            backend.numpy(aux_gradient), expected_weight_gradient
        )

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

    def test_rectangular_complex_qr_and_rq_forward_and_backward(self, jittorb):
        backend = jittorb
        wide_numpy = np.arange(6, dtype=np.float32).reshape(2, 3).astype(np.complex64)
        wide_numpy += 0.25j
        wide = backend.convert_to_tensor(wide_numpy)

        q, r = backend.qr(wide, pivot_axis=1)
        np.testing.assert_allclose(backend.numpy(q @ r), wide_numpy, atol=1e-5)
        r, q = backend.rq(wide, pivot_axis=1)
        np.testing.assert_allclose(backend.numpy(r @ q), wide_numpy, atol=1e-5)

        tall_numpy = wide_numpy.T
        tall = backend.convert_to_tensor(tall_numpy)
        q, r = backend.qr(tall, pivot_axis=1)
        np.testing.assert_allclose(backend.numpy(q @ r), tall_numpy, atol=1e-5)
        r, q = backend.rq(tall, pivot_axis=1)
        np.testing.assert_allclose(backend.numpy(r @ q), tall_numpy, atol=1e-5)

        wide_weight_numpy = np.asarray(
            [
                [0.5 + 0.2j, -0.3 + 0.1j, 0.7 - 0.4j],
                [0.2 - 0.6j, 0.9 + 0.3j, -0.1 + 0.8j],
            ],
            dtype=np.complex64,
        )
        wide_weight = backend.convert_to_tensor(wide_weight_numpy)
        wide.start_grad()
        q, r = backend.qr(wide, pivot_axis=1)
        wide_gradient = jt.grad(
            backend.sum(backend.real((q @ r) * backend.conj(wide_weight))), wide
        )
        wide_gradient.sync()
        assert tuple(wide_gradient.shape) == tuple(wide.shape)
        np.testing.assert_allclose(
            backend.numpy(wide_gradient), wide_weight_numpy, atol=2e-4
        )

        tall_weight_numpy = wide_weight_numpy.T.copy()
        tall_weight = backend.convert_to_tensor(tall_weight_numpy)
        tall.start_grad()
        r, q = backend.rq(tall, pivot_axis=1)
        tall_gradient = jt.grad(
            backend.sum(backend.real((r @ q) * backend.conj(tall_weight))), tall
        )
        tall_gradient.sync()
        assert tuple(tall_gradient.shape) == tuple(tall.shape)
        np.testing.assert_allclose(
            backend.numpy(tall_gradient), tall_weight_numpy, atol=2e-4
        )

    def test_jit_and_device_move_contract(self, jittorb):
        backend = jittorb
        tensor = backend.ones([2], dtype="float32")
        current_device = "gpu:0" if jt.flags.use_cuda else "cpu"
        other_device = "cpu" if jt.flags.use_cuda else "gpu:0"

        assert backend.device(tensor) == current_device
        tensor.sync()
        assert backend.device_move(tensor, current_device) is tensor
        lazy_array = backend.convert_to_tensor(np.asarray([1.0, 2.0], dtype=np.float32))
        pinned_array = backend.device_move(lazy_array, current_device)
        pinned_array.sync()
        assert backend.device(pinned_array) == current_device
        np.testing.assert_array_equal(backend.numpy(pinned_array), [1.0, 2.0])
        assert backend._str2dev("cuda:1") == "gpu:1"
        if jt.compiler.has_cuda or getattr(jt.compiler, "has_acl", False):
            tensor.sync()
            moved = backend.device_move(tensor, other_device)
            moved.sync()
            assert backend.device(moved) == other_device
            assert backend.device(tensor) == current_device
        else:
            with pytest.raises((IndexError, RuntimeError)):
                backend.device_move(tensor, other_device)
        with pytest.raises(NotImplementedError, match="function-level"):
            backend.jit(lambda x: x, jit_compile=True)

    def test_stateful_random_choice_accepts_python_sequences(self, jittorb):
        backend = jittorb
        generator = backend.set_random_state(7, get_only=True)
        values = backend.stateful_randc(
            generator,
            [10, 20],
            shape=(8,),
            p=[0.0, 1.0],
        )
        np.testing.assert_array_equal(backend.numpy(values), np.full(8, 20))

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
