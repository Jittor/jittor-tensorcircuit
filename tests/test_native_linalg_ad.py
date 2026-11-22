"""Higher-order regressions for native linalg and the backend's RQ composition.

QR exercises Jittor's matrix-batched API. Native ``jt.linalg.rq`` is absent on
refactor-2.0: RQ instead exercises the existing backend's unflipped QR-adjoint
composition, with backend vmap for batches rather than pivot-axis flattening.
This is not a native batched-RQ test. Complex inv, tall QR/SVD and Hermitian
eigh have separate phase-invariant first-order and Hessian-vector comparisons;
they do not claim wide complex QR or arbitrary callback higher derivatives.
"""

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc


def _real_inner(backend, left, right):
    return backend.sum(backend.real(backend.conj(left) * right))


def _single_derivatives(backend, loss, x, direction):
    value, gradient = backend.value_and_grad(loss)(x)
    first = backend.grad(loss)
    second = backend.grad(
        lambda argument: _real_inner(backend, first(argument), direction)
    )(x)
    return {"value": value, "gradient": gradient, "second": second}


def _compare(backend, device, actual, expected):
    # CUDA's current matmul path does not always preserve full float64
    # precision. These remain direct AD comparisons, not noise-amplifying
    # finite differences with relaxed percent-level tolerances.
    for name, value in actual.items():
        value.sync()
        assert backend.device(value) == ("gpu:0" if device == "cuda" else "cpu")
        result = np.asarray(backend.numpy(value))
        reference = expected[name]
        assert result.shape == reference.shape, name
        assert result.dtype == reference.dtype, name
        low_precision = result.dtype in (np.dtype("float32"), np.dtype("complex64"))
        atol, rtol = (5e-6, 5e-5) if device == "cuda" or low_precision else (2e-9, 2e-8)
        np.testing.assert_allclose(
            result, reference, atol=atol, rtol=rtol, err_msg=name
        )


@pytest.mark.reference
@pytest.mark.parametrize("operation", ["inv", "det"])
@pytest.mark.parametrize("batched", [False, True])
def test_real_inv_det_hessian_vector_product(
    jittorb, jittor_device, pytorch_reference, operation, batched
):
    shape = (2, 2, 2) if batched else (2, 2)
    rng = np.random.default_rng(712)
    matrix = 1.7 * np.eye(2) + 0.15 * rng.normal(size=shape)
    direction = rng.normal(size=shape) * 0.2
    expected, _ = pytorch_reference(
        "native_linalg_higher_ad",
        {"operation": np.asarray(operation), "matrix": matrix, "direction": direction},
    )
    x = jittorb.convert_to_tensor(matrix)
    tangent = jittorb.convert_to_tensor(direction)
    function = getattr(jittorb, operation)

    def loss(argument):
        value = function(argument)
        return _real_inner(jittorb, value, value)

    _compare(
        jittorb,
        jittor_device,
        _single_derivatives(jittorb, loss, x, tangent),
        expected,
    )


@pytest.mark.reference
@pytest.mark.parametrize("operation", ["qr", "backend_rq"])
@pytest.mark.parametrize("shape", [(2, 2), (3, 2), (2, 3), (2, 3, 2), (2, 2, 3)])
def test_real_native_qr_backend_rq_hessian_vector_product(
    jittorb, jittor_device, pytorch_reference, operation, shape
):
    rng = np.random.default_rng(713)
    matrix = 0.15 * rng.normal(size=shape) + 1.5 * np.eye(shape[-2], shape[-1])
    direction = 0.2 * rng.normal(size=shape)
    m, n = shape[-2:]
    k = min(m, n)
    left_shape, right_shape = shape[:-2] + (m, k), shape[:-2] + (k, n)
    # Nonuniform weights make the loss genuinely depend on both factors;
    # ||Q||_F^2 + ||R||_F^2 alone has an almost trivial input Hessian.
    left_weights = np.linspace(0.5, 1.3, np.prod(left_shape)).reshape(left_shape)
    right_weights = np.linspace(0.8, 1.7, np.prod(right_shape)).reshape(right_shape)
    expected, _ = pytorch_reference(
        "native_linalg_higher_ad",
        {
            "operation": np.asarray(operation),
            "matrix": matrix,
            "direction": direction,
            "left_weights": left_weights,
            "right_weights": right_weights,
        },
    )
    x = jittorb.convert_to_tensor(matrix)
    tangent = jittorb.convert_to_tensor(direction)
    wl = jittorb.convert_to_tensor(left_weights)
    wr = jittorb.convert_to_tensor(right_weights)
    if operation == "qr":
        factorize = jt.linalg.qr
    else:
        factorize = jittorb.rq
        if len(shape) > 2:
            # Backend RQ is a tensor-network pivot-axis factorization, not a
            # matrix-batched API. Map it over individual matrices explicitly.
            factorize = jittorb.vmap(factorize)

    def loss(argument):
        left, right = factorize(argument)
        return jittorb.sum(left * left * wl) + jittorb.sum(right * right * wr)

    _compare(
        jittorb,
        jittor_device,
        _single_derivatives(jittorb, loss, x, tangent),
        expected,
    )
    left, right = factorize(x)
    left, right = jittorb.numpy(left), jittorb.numpy(right)
    np.testing.assert_allclose(left @ right, matrix, atol=2e-6, rtol=2e-6)
    gram = (
        left.swapaxes(-1, -2) @ left
        if operation == "qr"
        else right @ right.swapaxes(-1, -2)
    )
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(k), gram.shape), atol=2e-6)


@pytest.mark.reference
@pytest.mark.parametrize("operation", ["inv", "qr", "svd", "eigh"])
@pytest.mark.parametrize("batched", [False, True])
def test_complex_native_linalg_hessian_vector_product(
    jittorb, jittor_device, pytorch_reference, operation, batched
):
    rng = np.random.default_rng(715)
    matrix_shape = (4, 2) if operation in ("qr", "svd") else (3, 3)
    shape = ((2,) if batched else ()) + matrix_shape
    m, n = matrix_shape
    k = min(m, n)
    # Separated positive diagonal scales and a small complex perturbation
    # avoid singular inverses, repeated spectra and unstable QR pivots.
    scales = np.linspace(1.25, 4.0, n, dtype=np.float32)
    matrix = (
        np.eye(m, n, dtype=np.complex64) * scales
        + 0.08 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    ).astype(np.complex64)
    direction = (0.2 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))).astype(
        np.complex64
    )
    if operation == "eigh":
        spectrum = np.linalg.eigvalsh((matrix + matrix.conj().swapaxes(-1, -2)) * 0.5)
    else:
        spectrum = np.linalg.svd(matrix, compute_uv=False)[..., ::-1]
    assert np.min(spectrum) > 0.8
    assert np.min(np.diff(spectrum, axis=-1)) > 0.8

    # Random, nonseparable weights keep the vector terms nonconstant even
    # for square unitary factors. Magnitude squares are phase invariant and
    # smooth at zero, unlike directly comparing QR/eigenvector phases or abs.
    left_shape = shape[:-2] + (m, k)
    right_shape = shape[:-2] + (k, n)
    inputs = {
        "operation": np.asarray(operation),
        "matrix": matrix,
        "direction": direction,
        "left_weights": rng.uniform(0.5, 1.5, left_shape).astype(np.float32),
        "right_weights": rng.uniform(0.5, 1.5, right_shape).astype(np.float32),
        "spectrum_weights": rng.uniform(0.5, 1.5, shape[:-2] + (k,)).astype(np.float32),
    }
    expected, _ = pytorch_reference("native_linalg_higher_ad", inputs)
    x = jittorb.convert_to_tensor(matrix)
    tangent = jittorb.convert_to_tensor(direction)
    wl, wr, ws = (
        jittorb.convert_to_tensor(inputs[name])
        for name in ("left_weights", "right_weights", "spectrum_weights")
    )

    def weighted_magnitude(value, weights):
        return jittorb.sum(jittorb.real(jittorb.conj(value) * value) * weights)

    def loss(argument):
        if operation == "inv":
            value = jittorb.inv(argument)
            return _real_inner(jittorb, value, value)
        if operation == "qr":
            # Use native matrix batching, not the adapter's pivot flattening.
            left, right = jt.linalg.qr(argument)
            return weighted_magnitude(left, wl) + weighted_magnitude(right, wr)
        if operation == "svd":
            left, values, right = jt.linalg.svd(argument, full_matrices=False)
            values = jittorb.real(values)
            return (
                weighted_magnitude(left, wl)
                + weighted_magnitude(right, wr)
                + jittorb.sum(values * values * ws)
            )
        # The adapter projects argument onto the Hermitian subspace. The
        # tangent is deliberately not Hermitian, testing that full pullback.
        values, vectors = jittorb.eigh(argument)
        return weighted_magnitude(vectors, wl) + jittorb.sum(values * values * ws)

    _compare(
        jittorb,
        jittor_device,
        _single_derivatives(jittorb, loss, x, tangent),
        expected,
    )


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float64", "complex64"])
@pytest.mark.parametrize("rhs_kind", ["vector", "matrix", "batched_matrix"])
def test_solve_two_argument_hessian_vector_product(
    jittorb, jittor_device, pytorch_reference, dtype, rhs_kind
):
    rng = np.random.default_rng(714)
    matrix_shape = (2, 2, 2) if rhs_kind == "batched_matrix" else (2, 2)
    rhs_shape = {"vector": (2,), "matrix": (2, 3), "batched_matrix": (2, 2, 3)}[
        rhs_kind
    ]

    def random(shape):
        value = rng.normal(size=shape).astype(dtype)
        if dtype == "complex64":
            value += (0.3j * rng.normal(size=shape)).astype(dtype)
        return value

    matrix = 0.15 * random(matrix_shape) + np.eye(2, dtype=dtype) * 1.7
    rhs = random(rhs_shape)
    direction_matrix = random(matrix_shape) * 0.2
    direction_rhs = random(rhs_shape) * 0.2
    expected, _ = pytorch_reference(
        "native_solve_higher_ad",
        {
            "matrix": matrix,
            "rhs": rhs,
            "direction_matrix": direction_matrix,
            "direction_rhs": direction_rhs,
        },
    )
    a, b, da, db = map(
        jittorb.convert_to_tensor, (matrix, rhs, direction_matrix, direction_rhs)
    )

    def loss(matrix_value, rhs_value):
        solution = jittorb.solve(matrix_value, rhs_value)
        return _real_inner(jittorb, solution, solution)

    value, (ga, gb) = jittorb.value_and_grad(loss, argnums=(0, 1))(a, b)
    first = jittorb.grad(loss, argnums=(0, 1))

    def directional_gradient(matrix_value, rhs_value):
        gradient_a, gradient_b = first(matrix_value, rhs_value)
        return _real_inner(jittorb, gradient_a, da) + _real_inner(
            jittorb, gradient_b, db
        )

    ha, hb = jittorb.grad(directional_gradient, argnums=(0, 1))(a, b)
    _compare(
        jittorb,
        jittor_device,
        {
            "value": value,
            "gradient_matrix": ga,
            "gradient_rhs": gb,
            "second_matrix": ha,
            "second_rhs": hb,
        },
        expected,
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_cumsum_one_dimensional_higher_ad(jittorb, jittor_device, dtype):
    # This one-dimensional CUDA case exercises DeviceScan; multi-row scan
    # correctness is covered by the separate cumsum regressions.
    data = np.asarray([0.2, -0.3, 0.5, 0.7], dtype=dtype)
    direction = np.asarray([0.4, -0.2, 0.1, 0.3], dtype=dtype)
    x = jittorb.convert_to_tensor(data)
    tangent = jittorb.convert_to_tensor(direction)

    def loss(argument):
        cumulative = jt.cumsum(argument, dim=0)
        return jittorb.sum(cumulative * cumulative)

    cumulative = np.cumsum(data)
    expected = {
        "value": np.asarray(np.sum(cumulative**2), dtype=dtype),
        "gradient": 2 * np.cumsum(cumulative[::-1])[::-1],
        "second": 2 * np.cumsum(np.cumsum(direction)[::-1])[::-1],
    }
    _compare(
        jittorb, jittor_device, _single_derivatives(jittorb, loss, x, tangent), expected
    )


@pytest.mark.reference
def test_entangled_circuit_hessian(jittorb, jittor_device, pytorch_reference):
    parameters = np.asarray([0.37, -0.29], dtype=np.float32)
    expected, _ = pytorch_reference(
        "entangled_circuit_hessian", {"parameters": parameters}
    )
    x = jittorb.convert_to_tensor(parameters)

    def loss(values):
        circuit = tc.Circuit(2)
        circuit.ry(0, theta=values[0])
        circuit.cnot(0, 1)
        circuit.ry(1, theta=values[1])
        return jittorb.real(circuit.expectation_ps(z=[1]))

    value, gradient = jittorb.value_and_grad(loss)(x)
    hessian = jittorb.hessian(loss)(x)
    _compare(
        jittorb,
        jittor_device,
        {"value": value, "gradient": gradient, "hessian": hessian},
        expected,
    )
    a, b = parameters.astype(np.float64)
    diagonal = -np.cos(a) * np.cos(b)
    cross = np.sin(a) * np.sin(b)
    np.testing.assert_allclose(
        jittorb.numpy(hessian),
        [[diagonal, cross], [cross, diagonal]],
        atol=3e-6,
        rtol=3e-6,
    )
