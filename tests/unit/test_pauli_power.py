"""Complex power and public dense/COO/CSR Pauli-string Hamiltonian contracts."""

from functools import reduce

from jittor.sparse import SparseCSR
import numpy as np
import pytest
import tensorcircuit as tc

PAULIS = [
    np.eye(2),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
]
# Every Y count modulo 4 and every single-qubit Pauli in each position.
STRINGS = [[3, 3, 0, 0], [0, 2, 2, 0], [2, 2, 2, 1], [2, 2, 2, 2], [1, 0, 2, 3]]
WEIGHTS = [1.0, -0.5, 0.25, 2.0, -0.7]


def _dense_pauli_sum(strings, weights):
    return sum(
        weight * reduce(np.kron, [PAULIS[code] for code in string])
        for string, weight in zip(strings, weights)
    )


def test_pauli_sum_builders_match_kronecker_oracle(jittorb, jittor_device):
    expected = _dense_pauli_sum(STRINGS, WEIGHTS)

    def check(actual):
        assert jittorb.is_tensor(actual)
        assert jittorb.dtype(actual) == "complex64"
        actual.sync(device_sync=True, weak_sync=False)
        assert actual.location() == (
            "device" if jittor_device in ("cuda", "acl") else "cpu"
        )
        np.testing.assert_allclose(jittorb.numpy(actual), expected, atol=1e-6)

    dense = tc.quantum.PauliStringSum2Dense(STRINGS, WEIGHTS)
    check(dense)

    sparse = tc.quantum.PauliStringSum2COO(STRINGS, WEIGHTS)
    assert jittorb.is_sparse(sparse)
    check(jittorb.to_dense(sparse))
    csr = tc.quantum.PauliStringSum2CSR(STRINGS, WEIGHTS)
    assert isinstance(csr, SparseCSR)
    check(jittorb.to_dense(csr))
    np.testing.assert_allclose(
        tc.quantum.PauliStringSum2COO(STRINGS, WEIGHTS, numpy=True).toarray(),
        expected,
        atol=1e-6,
    )


def test_hamiltonian_template_and_sparse_expectation_gradient(jittorb):
    tc.set_dtype("complex128")
    graph = tc.templates.graphs.Line1D(4, pbc=False)
    hamiltonian = tc.quantum.heisenberg_hamiltonian(
        graph, hzz=1.0, hxx=0.5, hyy=0.3, sparse=True
    )
    pairs = [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]
    expected = sum(
        _dense_pauli_sum([[code * bit for bit in pair]], [weight])
        for pair in pairs
        for code, weight in ((1, 0.5), (2, 0.3), (3, 1.0))
    )
    np.testing.assert_allclose(
        jittorb.numpy(jittorb.to_dense(hamiltonian)), expected, atol=1e-12
    )

    def energy(params):
        circuit = tc.Circuit(4)
        for index in range(4):
            circuit.rx(index, theta=params[index])
        circuit.cnot(0, 1)
        circuit.cnot(2, 3)
        return jittorb.real(
            tc.templates.measurements.operator_expectation(circuit, hamiltonian)
        )

    params = np.array([0.3, 0.5, 0.7, 0.9])
    value, gradient = jittorb.value_and_grad(energy)(jittorb.convert_to_tensor(params))
    state = tc.Circuit(4)
    for index, theta in enumerate(params):
        state.rx(index, theta=theta)
    state.cnot(0, 1)
    state.cnot(2, 3)
    psi = jittorb.numpy(state.state())
    assert jittorb.numpy(value) == pytest.approx(np.real(psi.conj() @ expected @ psi))
    step = 1e-6
    finite = [
        (
            jittorb.numpy(energy(jittorb.convert_to_tensor(params + step * unit)))
            - jittorb.numpy(energy(jittorb.convert_to_tensor(params - step * unit)))
        )
        / (2 * step)
        for unit in np.eye(4)
    ]
    np.testing.assert_allclose(jittorb.numpy(gradient), finite, atol=1e-8)


@pytest.mark.parametrize(
    "base,exponent",
    [
        (np.array([1 + 1j, -2j, 0.5 - 0.25j], np.complex64), np.complex64(0.5 + 1j)),
        (np.array([1 + 1j, -2j, 0.5 - 0.25j], np.complex64), 0.5),
        (np.array([[1 + 1j], [-2j]], np.complex64), np.array([2.0, -1.5], np.float32)),
        (np.array([-2.0, 3.0], np.float32), np.array([0.5 + 1j, 2.0], np.complex64)),
        (np.complex64(-1j), np.array([0, 1, 2, 3, 5], np.int64)),
    ],
)
def test_complex_power_matches_numpy(jittorb, base, exponent):
    def tensor(value):
        return jittorb.convert_to_tensor(value) if np.ndim(value) else value

    result = jittorb.power(tensor(base), tensor(exponent))
    assert jittorb.dtype(result) == "complex64"
    np.testing.assert_allclose(
        jittorb.numpy(result), np.power(base, exponent), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("exponent", [0, 1, 2, 3, 7, -1, -2])
def test_complex_integer_power_is_exact_product(jittorb, exponent):
    base = np.array([1 + 1j, -2j, 0.5 - 0.25j], np.complex64)
    result = jittorb.power(jittorb.convert_to_tensor(base), exponent)
    np.testing.assert_allclose(
        jittorb.numpy(result), base.astype(np.complex128) ** exponent, rtol=1e-6
    )


def test_complex_power_promotion_and_zero_base(jittorb):
    base = jittorb.convert_to_tensor(np.array([0, 0, 0, 2j], np.complex64))
    wide = jittorb.power(
        base, jittorb.convert_to_tensor(np.array([0.0, 2.0, -1.0, 0.5]))
    )
    assert jittorb.dtype(wide) == "complex128"
    values = jittorb.numpy(wide)
    assert values[0] == 1 and values[1] == 0
    assert not np.isfinite(values[2])
    assert values[3] == pytest.approx((2j) ** 0.5)


def test_complex_power_gradients_match_finite_differences(jittorb):
    tc.set_dtype("complex128")
    base = np.array([0.7 + 0.4j, -1.2 + 0.3j])
    exponent = np.array([1.3 - 0.2j, 0.6 + 0.5j])

    def loss(x, y):
        value = jittorb.power(x, y)
        return jittorb.sum(
            jittorb.real(value * jittorb.conj(value)) + jittorb.real(value)
        )

    def numeric(x, y):
        return float(
            jittorb.numpy(
                loss(jittorb.convert_to_tensor(x), jittorb.convert_to_tensor(y))
            )
        )

    gradients = jittorb.grad(loss, argnums=(0, 1))(
        jittorb.convert_to_tensor(base), jittorb.convert_to_tensor(exponent)
    )
    step = 1e-6
    for argnum, gradient in enumerate(gradients):
        for direction, part in ((1.0, np.real), (1j, np.imag)):
            finite = []
            for unit in np.eye(2):
                shift = step * direction * unit
                plus, minus = [base, exponent], [base, exponent]
                plus[argnum] = plus[argnum] + shift
                minus[argnum] = minus[argnum] - shift
                finite.append((numeric(*plus) - numeric(*minus)) / (2 * step))
            # The adapter reports d/dRe + i d/dIm for complex leaves.
            np.testing.assert_allclose(part(jittorb.numpy(gradient)), finite, atol=1e-7)
