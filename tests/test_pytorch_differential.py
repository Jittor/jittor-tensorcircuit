"""Cross-process differential tests against the pinned PyTorch backend."""

import numpy as np
import pytest
import tensorcircuit as tc

pytestmark = pytest.mark.reference


def _assert_output_metadata(backend, device, actual, expected):
    # Check the complete lazy result set before any host fetch can migrate a
    # shared Var. Do not repair output placement by moving it to the device.
    for result in actual.values():
        result.sync(device_sync=True, weak_sync=False)
    for name, result in actual.items():
        assert tuple(result.shape) == expected[name].shape, name
        assert backend.dtype(result) == str(expected[name].dtype), name
        assert result.location() == ("device" if device == "cuda" else "cpu"), name
        assert backend.device(result) == ("gpu:0" if device == "cuda" else "cpu"), name


def test_circuit_value_and_gradient_matches_pytorch(
    jittorb, jittor_device, pytorch_reference
):
    params_numpy = np.array([[0.2, -0.4], [0.1, 0.3]], dtype=np.float32)
    expected, metadata = pytorch_reference(
        "circuit_value_and_grad", {"params": params_numpy}
    )
    params = jittorb.convert_to_tensor(params_numpy)

    def loss(values):
        circuit = tc.Circuit(2)
        circuit.rx(0, theta=values[0, 0])
        circuit.rx(1, theta=values[0, 1])
        circuit.rz(0, theta=values[1, 0])
        circuit.rz(1, theta=values[1, 1])
        return jittorb.real(
            circuit.expectation((tc.gates.z(), [0]))
            + circuit.expectation((tc.gates.z(), [1]))
        )

    value, gradient = jittorb.value_and_grad(loss)(params)
    _assert_output_metadata(
        jittorb, jittor_device, {"value": value, "gradient": gradient}, expected
    )
    np.testing.assert_allclose(jittorb.numpy(value), expected["value"], rtol=1e-5)
    np.testing.assert_allclose(
        jittorb.numpy(gradient), expected["gradient"], rtol=1e-5, atol=1e-5
    )
    assert metadata["versions"]["torch"] == "2.5.1+cpu"
    assert metadata["versions"]["torch_cuda"] is None
    assert metadata["jittor_available"] is False


def test_broadcast_matches_pytorch(jittorb, pytorch_reference):
    inputs = {
        "left": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "tensor": np.arange(12.0, dtype=np.float32).reshape(3, 2, 2),
        "right": np.array([1.0, 2.0], dtype=np.float32),
    }
    expected, _ = pytorch_reference("broadcast", inputs)
    left = jittorb.convert_to_tensor(inputs["left"])
    tensor = jittorb.convert_to_tensor(inputs["tensor"])
    right = jittorb.convert_to_tensor(inputs["right"])

    np.testing.assert_allclose(
        jittorb.numpy(jittorb.broadcast_left_multiplication(left, tensor)),
        expected["left"],
    )
    np.testing.assert_allclose(
        jittorb.numpy(jittorb.broadcast_right_multiplication(tensor, right)),
        expected["right"],
    )


def test_complex_solve_gradient_matches_pytorch(jittorb, pytorch_reference):
    cases = (
        {
            "matrix": np.array(
                [[2.0 + 1.0j, 0.2 - 0.1j], [0.3 + 0.4j, 1.5 - 0.2j]],
                dtype=np.complex64,
            ),
            "rhs": np.array([1.0 - 0.3j, 0.2 + 0.7j], dtype=np.complex64),
        },
        {
            "matrix": np.array(
                [
                    [[2.0 + 0.3j, 0.1 - 0.2j], [0.4 + 0.1j, 1.7 - 0.4j]],
                    [[1.8 - 0.2j, -0.3 + 0.2j], [0.2 - 0.5j, 2.2 + 0.1j]],
                ],
                dtype=np.complex64,
            ),
            "rhs": np.array(
                [
                    [
                        [1.0 + 0.2j, -0.3 + 0.4j, 0.5 - 0.1j],
                        [0.2 - 0.6j, 0.7 + 0.3j, -0.4 + 0.8j],
                    ],
                    [
                        [-0.2 + 0.5j, 0.9 - 0.1j, 0.3 + 0.2j],
                        [0.6 + 0.4j, -0.5 + 0.7j, 1.1 - 0.3j],
                    ],
                ],
                dtype=np.complex64,
            ),
        },
    )

    for inputs in cases:
        expected, _ = pytorch_reference("complex_solve_gradient", inputs)
        matrix = jittorb.convert_to_tensor(inputs["matrix"])
        rhs = jittorb.convert_to_tensor(inputs["rhs"])

        def loss(a, b):
            solution = jittorb.solve(a, b)
            return jittorb.sum(jittorb.abs(solution) ** 2)

        value, (gradient_matrix, gradient_rhs) = jittorb.value_and_grad(
            loss, argnums=(0, 1)
        )(matrix, rhs)
        actual = {
            "value": value,
            "gradient_matrix": gradient_matrix,
            "gradient_rhs": gradient_rhs,
        }
        for name, result in actual.items():
            np.testing.assert_allclose(
                jittorb.numpy(result), expected[name], rtol=1e-4, atol=1e-4
            )


def test_complex_spectral_value_dtypes_match_pytorch(jittorb, pytorch_reference):
    matrix = np.array(
        [[1.0 + 2.0j, -0.5 + 0.25j], [0.3 - 0.7j, 2.0 + 0.1j], [1.5j, -1.0]],
        dtype=np.complex64,
    )
    hermitian = np.array([[2.0, 0.5 + 0.25j], [0.5 - 0.25j, -1.0]], dtype=np.complex64)
    inputs = {"matrix": matrix, "hermitian": hermitian}
    expected, _ = pytorch_reference("complex_spectral_values", inputs)

    tensor = jittorb.convert_to_tensor(matrix)
    hermitian_tensor = jittorb.convert_to_tensor(hermitian)
    _, singular_values, _, discarded = jittorb.svd(tensor, pivot_axis=1)
    eigenvalues, _ = jittorb.eigh(hermitian_tensor)
    actual = {
        "singular_values": singular_values,
        "discarded_singular_values": discarded,
        "eigenvalues": eigenvalues,
        "eigenvalues_only": jittorb.eigvalsh(hermitian_tensor),
    }
    for name, result in actual.items():
        result_numpy = jittorb.numpy(result)
        np.testing.assert_allclose(result_numpy, expected[name], rtol=1e-5, atol=1e-5)
        expected_dtype = (
            np.dtype("complex64")
            if name in ("singular_values", "discarded_singular_values")
            else np.dtype("float32")
        )
        assert result_numpy.dtype == expected[name].dtype == expected_dtype
        assert result_numpy.shape == expected[name].shape


def test_batched_complex_eigh_gradients_match_pytorch(jittorb, pytorch_reference):
    inputs = {
        "hermitian": np.asarray(
            [
                [[2.0, 0.5 + 0.2j], [0.5 - 0.2j, -1.0]],
                [[1.2, -0.3 + 0.4j], [-0.3 - 0.4j, 2.5]],
            ],
            dtype=np.complex64,
        ),
        "eigenvalue_weights": np.asarray([[0.7, -0.2], [0.3, 0.9]], np.float32),
        "eigenvector_weights": np.asarray(
            [
                [[0.1, 0.4], [0.8, -0.3]],
                [[-0.2, 0.6], [0.5, 0.9]],
            ],
            dtype=np.float32,
        ),
    }
    expected, _ = pytorch_reference("complex_eigh_gradients", inputs)
    hermitian = jittorb.convert_to_tensor(inputs["hermitian"])
    eigenvalue_weights = jittorb.convert_to_tensor(inputs["eigenvalue_weights"])
    eigenvector_weights = jittorb.convert_to_tensor(inputs["eigenvector_weights"])

    def combined_loss(matrix):
        eigenvalues, eigenvectors = jittorb.eigh(matrix)
        vector_probabilities = jittorb.real(eigenvectors * jittorb.conj(eigenvectors))
        return jittorb.sum(eigenvalues * eigenvalue_weights) + jittorb.sum(
            vector_probabilities * eigenvector_weights
        )

    def eigenvalue_loss(matrix):
        return jittorb.sum(jittorb.eigvalsh(matrix) * eigenvalue_weights)

    combined_value, combined_gradient = jittorb.value_and_grad(combined_loss)(hermitian)
    eigenvalue_value, eigenvalue_gradient = jittorb.value_and_grad(eigenvalue_loss)(
        hermitian
    )
    actual = {
        "combined_value": combined_value,
        "combined_gradient": combined_gradient,
        "eigenvalue_value": eigenvalue_value,
        "eigenvalue_gradient": eigenvalue_gradient,
    }
    for name, result in actual.items():
        np.testing.assert_allclose(
            jittorb.numpy(result), expected[name], rtol=2e-4, atol=2e-4
        )


def test_tensorcircuit_workflows_match_pytorch(
    jittorb, jittor_device, pytorch_reference
):
    params_numpy = np.array([0.2, -0.3], dtype=np.float32)
    ket = np.asarray([1.0, 1.0j, -0.2, 0.4j], dtype=np.complex64)
    ket /= np.linalg.norm(ket)
    mixed_input = 0.7 * np.outer(ket, ket.conj()) + 0.3 * np.diag(
        np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.complex64)
    )
    expected, _ = pytorch_reference(
        "tensorcircuit_workflows",
        {"params": params_numpy, "density_matrix": mixed_input},
    )
    params = jittorb.convert_to_tensor(params_numpy)

    def dense_loss(values):
        circuit = tc.Circuit(3)
        circuit.rx(0, theta=values[0])
        circuit.cnot(0, 1)
        circuit.ry(2, theta=values[1])
        circuit.cnot(1, 2)
        return jittorb.real(circuit.expectation_ps(z=[0, 2]))

    def mps_loss(values):
        circuit = tc.MPSCircuit(3, split={"max_singular_values": 4})
        circuit.rx(0, theta=values[0])
        circuit.cnot(0, 1)
        circuit.ry(2, theta=values[1])
        circuit.cnot(1, 2)
        return jittorb.real(circuit.expectation_ps(z=[0, 2]))

    dense_value, dense_gradient = jittorb.value_and_grad(dense_loss)(params)
    mps_value, mps_gradient = jittorb.value_and_grad(mps_loss)(params)

    dense = tc.Circuit(3)
    mps = tc.MPSCircuit(3, split={"max_singular_values": 4})
    for circuit in (dense, mps):
        circuit.rx(0, theta=params[0])
        circuit.cnot(0, 1)
        circuit.ry(2, theta=params[1])
        circuit.cnot(1, 2)

    density_matrix = tc.DMCircuit(2, dminputs=mixed_input)
    density_matrix.H(0)
    density_matrix.general_kraus(
        [
            np.sqrt(0.7) * tc.gates._i_matrix,
            np.sqrt(0.3) * tc.gates._x_matrix,
        ],
        1,
    )

    u1 = tc.U1Circuit(4, k=2, filled=[0, 1])
    u1.swap(1, 2)
    u1.rzz(0, 2, theta=params[0])

    actual = {
        "dense_state": dense.state(),
        "dense_value": dense_value,
        "dense_gradient": dense_gradient,
        "mps_state": mps.state(),
        "mps_value": mps_value,
        "mps_gradient": mps_gradient,
        "dm_state": density_matrix.densitymatrix(),
        "dm_expectation": density_matrix.expectation_ps(z=[0]),
        "u1_state": u1.to_dense(),
        "u1_expectation": u1.expectation_ps(z=[0, 2]),
    }
    _assert_output_metadata(jittorb, jittor_device, actual, expected)
    for name, result in actual.items():
        np.testing.assert_allclose(
            jittorb.numpy(result), expected[name], rtol=2e-5, atol=2e-5
        )

    np.testing.assert_allclose(
        jittorb.numpy(dense.state()), jittorb.numpy(mps.state()), atol=2e-5
    )


def test_common_gate_circuit_matches_pytorch(jittorb, jittor_device, pytorch_reference):
    params_numpy = np.array([0.21, -0.34, 0.18, 0.47, -0.29], dtype=np.float32)
    expected, _ = pytorch_reference("common_gate_circuit", {"params": params_numpy})
    params = jittorb.convert_to_tensor(params_numpy)

    def build(values):
        circuit = tc.Circuit(4)
        circuit.H(0)
        circuit.x(1)
        circuit.rx(2, theta=values[0])
        circuit.ry(3, theta=values[1])
        circuit.rz(0, theta=values[2])
        circuit.cnot(0, 1)
        circuit.cz(1, 2)
        circuit.swap(2, 3)
        circuit.rxx(0, 2, theta=values[3])
        circuit.ryy(1, 3, theta=values[4])
        circuit.rzz(0, 3, theta=values[0] - values[1])
        circuit.iswap(1, 2, theta=values[2])
        return circuit

    def loss(values):
        circuit = build(values)
        observable = (
            circuit.expectation_ps(z=[0, 2])
            + 0.3 * circuit.expectation_ps(x=[1])
            - 0.2 * circuit.expectation_ps(y=[3])
        )
        return jittorb.real(observable)

    value, gradient = jittorb.value_and_grad(loss)(params)
    actual = {"state": build(params).state(), "value": value, "gradient": gradient}
    _assert_output_metadata(jittorb, jittor_device, actual, expected)
    for name, result in actual.items():
        np.testing.assert_allclose(
            jittorb.numpy(result), expected[name], rtol=2e-5, atol=2e-5
        )


def test_dmcircuit_noise_gradient_matches_pytorch(
    jittorb, jittor_device, pytorch_reference
):
    probability_numpy = np.asarray(0.12, dtype=np.float32)
    expected, _ = pytorch_reference(
        "dmcircuit_noise_gradient", {"probability": probability_numpy}
    )
    probability = jittorb.convert_to_tensor(probability_numpy)

    def loss(p):
        circuit = tc.DMCircuit(2)
        circuit.X(1)
        circuit.ry(0, theta=0.2)
        circuit.depolarizing(1, px=p, py=0.5 * p, pz=0.25 * p)
        return jittorb.real(circuit.expectation_ps(z=[1]))

    value, gradient = jittorb.value_and_grad(loss)(probability)
    _assert_output_metadata(
        jittorb, jittor_device, {"value": value, "gradient": gradient}, expected
    )
    np.testing.assert_allclose(jittorb.numpy(value), expected["value"], atol=2e-5)
    np.testing.assert_allclose(jittorb.numpy(gradient), expected["gradient"], atol=2e-5)


def test_u1_gradient_matches_pytorch_and_analytic(
    jittorb, jittor_device, pytorch_reference
):
    theta_numpy = np.asarray(0.37, dtype=np.float32)
    expected, _ = pytorch_reference("u1_gradient", {"theta": theta_numpy})
    theta = jittorb.convert_to_tensor(theta_numpy)

    def loss(value):
        circuit = tc.U1Circuit(2, 1, filled=[0])
        circuit.iswap(0, 1, theta=value)
        return jittorb.real(circuit.expectation_z(0))

    value, gradient = jittorb.value_and_grad(loss)(theta)
    circuit = tc.U1Circuit(2, 1, filled=[0])
    circuit.iswap(0, 1, theta=theta)
    actual = {"state": circuit.to_dense(), "value": value, "gradient": gradient}
    _assert_output_metadata(jittorb, jittor_device, actual, expected)
    for name, result in actual.items():
        np.testing.assert_allclose(
            jittorb.numpy(result), expected[name], rtol=2e-5, atol=2e-5
        )

    np.testing.assert_allclose(
        jittorb.numpy(value), -np.cos(float(theta_numpy) * np.pi), atol=2e-5
    )
    np.testing.assert_allclose(
        jittorb.numpy(gradient),
        np.pi * np.sin(float(theta_numpy) * np.pi),
        atol=2e-5,
    )


def test_native_array_ops_match_pytorch(jittorb, pytorch_reference):
    inputs = {
        "values": np.array([[3.0, 1.0, 4.0], [2.0, 5.0, 0.0]], dtype=np.float32),
        "dividend": np.array(
            [-7.5, -3.0, 3.0, 7.5, 4.0, -4.0, 4.0, -4.0], dtype=np.float32
        ),
        "divisor": np.array(
            [2.0, -2.0, 2.0, -2.0, 2.0, 2.0, -2.0, -2.0], dtype=np.float32
        ),
        "integer_dividend": np.array([-3, -4, 3, 4], dtype=np.int32),
        "integer_divisor": np.array([2, -2, 2, -2], dtype=np.int32),
    }
    expected, metadata = pytorch_reference("native_array_ops", inputs)
    values = jittorb.convert_to_tensor(inputs["values"])
    dividend = jittorb.convert_to_tensor(inputs["dividend"])
    divisor = jittorb.convert_to_tensor(inputs["divisor"])
    integer_dividend = jittorb.convert_to_tensor(inputs["integer_dividend"])
    integer_divisor = jittorb.convert_to_tensor(inputs["integer_divisor"])
    top_values, top_indices = jittorb.top_k(values, 2)
    actual = {
        "min_axis0": jittorb.min(values, axis=0),
        "argmax_axis0": jittorb.argmax(values, axis=0),
        "argsort": jittorb.argsort(values),
        "top_values": top_values,
        "top_indices": top_indices,
        "softmax": jittorb.softmax(values),
        "mod": jittorb.mod(dividend, divisor),
        "floor_divide_float": jittorb.floor_divide(dividend, divisor),
        "floor_divide_int": jittorb.floor_divide(integer_dividend, integer_divisor),
    }

    for name, result in actual.items():
        result_numpy = jittorb.numpy(result)
        np.testing.assert_allclose(result_numpy, expected[name], rtol=1e-6, atol=1e-6)
        assert result_numpy.dtype == expected[name].dtype
        assert result_numpy.shape == expected[name].shape
    assert metadata["versions"]["torch"] == "2.5.1+cpu"


def test_advanced_backend_ops_match_pytorch(jittorb, pytorch_reference):
    inputs = {
        "matrices": np.array(
            [
                [[0.0, 1.0], [-1.0, 0.0]],
                [[1.0, 0.25], [0.0, -0.5]],
            ],
            dtype=np.float32,
        ),
        "operand": np.ones((3, 3), dtype=np.float32),
        "indices": np.array([[0, 0], [2, 2]], dtype=np.int64),
        "updates": np.array([2.0, 3.0], dtype=np.float32),
        "sparse_indices": np.array([[0, 0], [1, 1], [2, 0]], dtype=np.int64),
        "sparse_values": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "rhs": np.array([[2.0], [5.0]], dtype=np.float32),
        "key_0": np.array([1, 2, 1, 2], dtype=np.int32),
        "key_1": np.array([2, 2, 1, 1], dtype=np.int32),
        "integers": np.array([1, 3, 7, 15], dtype=np.int32),
        "parameter": np.asarray(0.4, dtype=np.float32),
        "diagonal": np.diag([1.0, 4.0, 2.0, 3.0]).astype(np.float32),
        "lanczos_initial": np.array([1.0, 0.5, -0.25, 0.75], dtype=np.float32),
    }
    expected, _ = pytorch_reference("advanced_backend_ops", inputs)

    matrices = jittorb.convert_to_tensor(inputs["matrices"])
    operand = jittorb.convert_to_tensor(inputs["operand"])
    indices = jittorb.convert_to_tensor(inputs["indices"], dtype="int32")
    updates = jittorb.convert_to_tensor(inputs["updates"])
    sparse_indices = jittorb.convert_to_tensor(inputs["sparse_indices"], dtype="int32")
    sparse_values = jittorb.convert_to_tensor(inputs["sparse_values"])
    sparse = jittorb.coo_sparse_matrix(sparse_indices, sparse_values, (3, 2))
    rhs = jittorb.convert_to_tensor(inputs["rhs"])
    keys = tuple(jittorb.convert_to_tensor(inputs[name]) for name in ("key_0", "key_1"))
    integers = jittorb.convert_to_tensor(inputs["integers"], dtype="int32")

    parameter = jittorb.convert_to_tensor(inputs["parameter"])

    def exponential_loss(value):
        zero = jittorb.zeros([], dtype="float32")
        matrix = jittorb.stack((value, zero, zero, -value)).reshape((2, 2))
        return jittorb.sum(jittorb.expm(matrix))

    exponential_value, exponential_gradient = jittorb.value_and_grad(exponential_loss)(
        parameter
    )
    diagonal = jittorb.convert_to_tensor(inputs["diagonal"])
    lanczos_initial = jittorb.convert_to_tensor(inputs["lanczos_initial"])
    lanczos_values, _ = jittorb.eigsh_lanczos(
        lambda vector: diagonal @ vector,
        initial_state=lanczos_initial,
        num_krylov_vecs=4,
        numeig=2,
        ndiag=2,
        reorthogonalize=True,
    )
    actual = {
        "expm": jittorb.expm(matrices),
        "expm_value": exponential_value,
        "expm_gradient": exponential_gradient,
        "scatter_update": jittorb.scatter(operand, indices, updates),
        "scatter_add": jittorb.scatter(operand, indices, updates, mode="add"),
        "sparse_dense": jittorb.to_dense(sparse),
        "sparse_product": jittorb.sparse_dense_matmul(sparse, rhs),
        "lexsort": jittorb.lexsort(keys),
        "popc": jittorb.popc(integers),
        "lanczos_values": lanczos_values,
    }
    for name, result in actual.items():
        result_numpy = np.asarray(jittorb.numpy(result))
        np.testing.assert_allclose(result_numpy, expected[name], rtol=2e-5, atol=2e-5)
        assert result_numpy.shape == expected[name].shape
