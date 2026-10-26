"""Gaps found by running TensorCircuit's official tests on both backends.

Each case was green on PyTorchBackend and red on JittorBackend before the
adapter fix it guards; expected values come from PyTorchBackend or closed forms.
"""

import importlib.util

import numpy as np
import pytest
import tensorcircuit as tc


def test_norm_flattens_every_axis(jittorb):
    # jt.norm reduces dim=-1 only; torch.norm reduces the whole tensor.
    matrix = jittorb.convert_to_tensor(np.asarray([[3.0, 0.0], [0.0, 4.0]], np.float32))
    assert jittorb.numpy(jittorb.norm(matrix)) == pytest.approx(5.0)
    complex_matrix = np.asarray([[1j, 1], [1, 1]], np.complex64)
    value = jittorb.norm(jittorb.convert_to_tensor(complex_matrix))
    assert jittorb.dtype(value) == "float32"
    assert jittorb.numpy(value) == pytest.approx(2.0)
    scalar = jittorb.norm(jittorb.convert_to_tensor(np.float32(-3.0)))
    assert jittorb.shape_tuple(scalar) == ()
    assert jittorb.numpy(scalar) == pytest.approx(3.0)
    gradient = jittorb.grad(jittorb.norm)(matrix)
    np.testing.assert_allclose(jittorb.numpy(gradient), [[0.6, 0], [0, 0.8]], atol=1e-6)
    zero = jittorb.convert_to_tensor(np.zeros(3, np.float32))
    np.testing.assert_array_equal(jittorb.numpy(jittorb.grad(jittorb.norm)(zero)), 0)


@pytest.mark.parametrize(
    "shape,reps",
    [((2,), [3]), ((2, 3), [2, 1]), ((2,), [2, 2]), ((2, 1, 3), [2]), ((3,), [0])],
)
def test_tile_matches_numpy_alignment(jittorb, shape, reps):
    data = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    result = jittorb.tile(jittorb.convert_to_tensor(data), reps)
    np.testing.assert_array_equal(jittorb.numpy(result), np.tile(data, reps))


def test_tile_gradient_accumulates_copies(jittorb):
    weights = jittorb.convert_to_tensor(np.arange(6, dtype=np.float32))

    def loss(x):
        return jittorb.sum(jittorb.tile(x, [3]) * weights)

    x = jittorb.convert_to_tensor(np.ones(2, np.float32))
    np.testing.assert_allclose(jittorb.numpy(jittorb.grad(loss)(x)), [6, 9])


def test_sample_expectation_uses_tile(jittorb):
    circuit = tc.Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    value = circuit.sample_expectation_ps(
        z=[0, 1], shots=256, random_generator=jittorb.get_random_state(7)
    )
    assert float(jittorb.numpy(value)) == pytest.approx(1.0)


def test_sparse_shape_is_python_ints_for_tensornetwork_eye(jittorb):
    tensor = jittorb.convert_to_tensor(np.zeros((1, 2, 3), np.complex64))
    shape = jittorb.sparse_shape(tensor)
    assert shape == (1, 2, 3) and all(type(item) is int for item in shape)
    identity = jittorb.eye(N=jittorb.convert_to_tensor(np.int64(3)))
    np.testing.assert_array_equal(jittorb.numpy(identity), np.eye(3))


def test_mps_local_operator_and_tensors_input(jittorb):
    base = tc.MPSCircuit(3)
    base.h(0)
    base.cx(0, 1)
    base.cx(1, 2)
    value = base.expectation((tc.gates.z(), [1]))
    np.testing.assert_allclose(jittorb.numpy(value), 0, atol=1e-6)
    tensors = [jittorb.numpy(t) for t in base.get_tensors()]
    rebuilt = tc.MPSCircuit(3, tensors=tensors)
    assert [jittorb.shape_tuple(t) for t in rebuilt.get_tensors()] == [
        (1, 2, 2),
        (2, 2, 2),
        (2, 2, 1),
    ]
    for circuit in (base, rebuilt):
        circuit.cz(2, 0)
        circuit.rx(1, theta=0.6)
    np.testing.assert_allclose(
        jittorb.numpy(rebuilt.wavefunction()),
        jittorb.numpy(base.wavefunction()),
        atol=1e-5,
    )


def test_projected_subsystem_is_normalized(jittorb):
    circuit = tc.Circuit(3)
    circuit.h(0)
    circuit.cnot(0, 1)
    circuit.rx(1, theta=0.9)
    circuit.cy(1, 2)
    zeros = jittorb.convert_to_tensor(np.asarray([0, 0, 0.0]))
    projected = jittorb.numpy(circuit.projected_subsystem(zeros, (0, 2)))
    np.testing.assert_allclose(projected, [0.900447, 0, -0.434966j, 0], atol=1e-5)


def test_searchsorted_accepts_python_sequences(jittorb):
    values = jittorb.convert_to_tensor(np.asarray([0.0, 4.1, 12.0], np.float32))
    result = jittorb.searchsorted([-1, 3.3, 9.1, 10.0], values)
    np.testing.assert_array_equal(jittorb.numpy(result), [1, 2, 4])


@pytest.mark.parametrize(
    "decomposition,shape,expected",
    [
        # PyTorchBackend (TensorCircuit-NG 1.8.0, torch 2.5.1) on the same data.
        # At these rank-deficient points a finite difference is not a reference:
        # torch gives 1.77752 where the central difference is about 2.690.
        ("qr", (2, 2), 0.96425),
        ("qr", (2, 3), 2.69028),
        ("qr", (3, 2), 1.77752),
        ("rq", (2, 2), 0.96425),
        ("rq", (2, 3), 1.77752),
        ("rq", (3, 2), 2.69028),
    ],
)
def test_rank_deficient_qr_gradient_matches_pytorch(
    jittorb, decomposition, shape, expected
):
    # PyTorchBackend clamps |diag(R)| < 1e-8 in its QR backward.
    rng = np.random.default_rng(0)
    base = np.zeros(shape, np.complex64)
    base[0, 0] = 1
    direction = (rng.random(shape) * (1 + 1j)).astype(np.complex64)
    a = jittorb.convert_to_tensor(base)
    x = jittorb.convert_to_tensor(direction)

    def loss(t):
        left, right = getattr(jittorb, decomposition)(
            a + x * jittorb.cast(t, "complex64")
        )
        return jittorb.real(jittorb.sum(jittorb.matmul(left, right)))

    gradient = jittorb.grad(loss)(jittorb.convert_to_tensor(np.float32(0.0)))
    np.testing.assert_allclose(jittorb.numpy(gradient), expected, atol=1e-4)


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("shape", [(3, 2), (2, 2), (2, 3)])
def test_regularized_qr_backward_matches_native_when_well_conditioned(
    jittorb, dtype, shape
):
    import jittor as jt
    from jittor_tensorcircuit.backend import _RegularizedQR

    rng = np.random.default_rng(5)
    data = rng.normal(size=shape) + 1.5 * np.eye(*shape)
    if dtype == "complex128":
        data = data + 0.3j * rng.normal(size=shape)
    data = data.astype(dtype)
    weights = [
        rng.normal(size=s) for s in ((shape[0], min(shape)), (min(shape), shape[1]))
    ]

    def loss(factorize, a):
        q, r = factorize(a)
        left = jittorb.real(q * jittorb.conj(q)) * jittorb.convert_to_tensor(weights[0])
        right = jittorb.real(r * jittorb.conj(r)) * jittorb.convert_to_tensor(
            weights[1]
        )
        return jittorb.sum(left) + jittorb.sum(right)

    a = jittorb.convert_to_tensor(data)
    native = jittorb.grad(lambda m: loss(jt.linalg.qr, m))(a)
    regularized = jittorb.grad(lambda m: loss(_RegularizedQR.apply, m))(a)
    np.testing.assert_allclose(
        jittorb.numpy(regularized), jittorb.numpy(native), atol=1e-9, rtol=1e-9
    )


def test_tracked_qr_has_no_rank_check_sync_when_function_ad_is_higher_order(
    jittorb,
):
    from unittest.mock import patch

    import jittor as jt
    from jittor_tensorcircuit import backend as module

    if not module._function_grad_is_differentiable():
        pytest.skip("this core loses higher-order AD through jt.Function")
    a = jittorb.convert_to_tensor(np.eye(3, dtype=np.complex64))
    assert not a.is_stop_grad()
    # The old rank check read diag(R) back to the host on every tracked QR.
    with patch.object(jt, "diagonal", side_effect=AssertionError("rank check")):
        q, r = jittorb.qr(a)
    np.testing.assert_allclose(jittorb.numpy(q @ r), np.eye(3), atol=1e-6)


@pytest.mark.parametrize("qubits", [12, 16])
def test_dense_circuit_beyond_ten_axes(jittorb, qubits):
    angles = np.linspace(0.1, 1.0, qubits).astype(np.float32)

    def energy(theta):
        circuit = tc.Circuit(qubits)
        for i in range(qubits):
            circuit.rx(i, theta=theta[i])
        return jittorb.real(circuit.expectation_ps(z=[qubits - 1]))

    value, gradient = jittorb.value_and_grad(energy)(jittorb.convert_to_tensor(angles))
    # complex64 accumulates over 2**qubits amplitudes.
    np.testing.assert_allclose(jittorb.numpy(value), np.cos(angles[-1]), atol=1e-4)
    expected = np.zeros(qubits)
    expected[-1] = -np.sin(angles[-1])
    np.testing.assert_allclose(jittorb.numpy(gradient), expected, atol=1e-4)


def test_interfaces_recognize_jittor_tensors(jittorb):
    tensor = jittorb.ones([2])
    assert tc.interfaces.which_backend(tensor, return_backend=False) == "jittor"
    converted = tc.interfaces.general_args_to_numpy([tensor, (tensor,)])
    assert isinstance(converted[0], np.ndarray)
    assert isinstance(converted[1][0], np.ndarray)
    counts = tc.quantum.count_vector2dict(
        jittorb.convert_to_tensor(np.asarray([1, 0, 2, 0])), 2
    )
    assert counts == {"00": 1, "01": 0, "10": 2, "11": 0}

    def f(x):
        return jittorb.sum(jittorb.sin(x))

    numpy_f = tc.interfaces.numpy_interface(f)
    assert isinstance(numpy_f(np.ones(2, np.float32)), np.ndarray)


@pytest.mark.skipif(
    importlib.util.find_spec("cotengra") is None, reason="cotengra not installed"
)
def test_strip_exponent_contraction_through_autoray(jittorb):
    # Mirrors TensorCircuit's test_strip_exponent underflow case: cotengra asks
    # autoray for log10, which the jittor module does not provide.
    import tensornetwork as tn

    nodes = [tn.Node(jittorb.convert_to_tensor(0.1, tc.rdtypestr)) for _ in range(400)]
    old_contractor = tc.cons.contractor
    tc.set_contractor("cotengra", strip_exponent=True)
    try:
        result, exponent = tc.cons.contractor(nodes)
    finally:
        tc.cons._set_global_contractor(old_contractor)
    np.testing.assert_allclose(jittorb.numpy(result.tensor), 1.0, atol=1e-5)
    np.testing.assert_allclose(float(exponent), -400.0, atol=1e-4)
