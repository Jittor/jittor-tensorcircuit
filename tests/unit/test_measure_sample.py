"""Beta acceptance tests for basic measurement and sampling workflows."""

import numpy as np
import pytest
import tensorcircuit as tc


def _numpy(backend, value):
    return np.asarray(backend.numpy(value))


def _check_outputs(backend, device, *outputs):
    # Validate all lazy outputs before host fetch can migrate shared storage.
    for value, _, _ in outputs:
        value.sync(device_sync=True, weak_sync=False)
    for value, shape, dtype in outputs:
        assert tuple(value.shape) == shape
        assert backend.dtype(value) == dtype
        assert value.location() == ("device" if device in ("cuda", "acl") else "cpu")
        assert backend.device(value) == (
            "gpu:0" if device in ("cuda", "acl") else "cpu"
        )


def _bell_circuit(circuit_type):
    circuit = circuit_type(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    return circuit


def test_circuit_measure_returns_outcome_and_realized_probability(
    jittorb, jittor_device
):
    circuit = _bell_circuit(tc.Circuit)

    for status, expected in (([0.25, 0.25], [0.0, 0.0]), ([0.75, 0.75], [1.0, 1.0])):
        outcome, probability = circuit.measure(
            0,
            1,
            with_prob=True,
            status=jittorb.convert_to_tensor(np.asarray(status, dtype=np.float32)),
        )
        _check_outputs(
            jittorb,
            jittor_device,
            (outcome, (2,), "float32"),
            (probability, (), "float32"),
        )
        np.testing.assert_array_equal(_numpy(jittorb, outcome), expected)
        np.testing.assert_allclose(_numpy(jittorb, probability), 0.5, atol=1e-6)


def test_circuit_sample_covers_tensor_network_and_state_paths(jittorb, jittor_device):
    circuit = _bell_circuit(tc.Circuit)
    network_status = jittorb.convert_to_tensor(
        np.asarray(
            [
                [0.1, 0.3],
                [0.2, 0.8],
                [0.3, 0.1],
                [0.4, 0.9],
                [0.6, 0.2],
                [0.7, 0.7],
                [0.8, 0.4],
                [0.9, 0.6],
            ],
            dtype=np.float32,
        )
    )
    state_status = jittorb.convert_to_tensor(
        np.asarray([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9], dtype=np.float32)
    )

    network_samples = circuit.sample(
        batch=8,
        allow_state=False,
        format="sample_bin",
        status=network_status,
    )
    state_samples = circuit.sample(
        batch=8,
        allow_state=True,
        format="sample_bin",
        status=state_status,
    )
    _check_outputs(
        jittorb,
        jittor_device,
        (network_samples, (8, 2), "int32"),
        (state_samples, (8, 2), "int64"),
    )
    for samples in (network_samples, state_samples):
        samples_numpy = _numpy(jittorb, samples)
        assert samples_numpy.shape == (8, 2)
        np.testing.assert_array_equal(samples_numpy[:, 0], samples_numpy[:, 1])
        np.testing.assert_array_equal(np.sum(samples_numpy, axis=0), [4, 4])

    first = circuit.sample(
        batch=32,
        allow_state=False,
        format="sample_int",
        random_generator=jittorb.get_random_state(17),
    )
    second = circuit.sample(
        batch=32,
        allow_state=False,
        format="sample_int",
        random_generator=jittorb.get_random_state(17),
    )
    _check_outputs(
        jittorb,
        jittor_device,
        (first, (32,), "int64"),
        (second, (32,), "int64"),
    )
    np.testing.assert_array_equal(_numpy(jittorb, first), _numpy(jittorb, second))
    assert set(_numpy(jittorb, first).tolist()) <= {0, 3}

    counts = circuit.sample(
        batch=8,
        allow_state=True,
        format="count_dict_bin",
        status=state_status,
        jittable=False,
    )
    assert counts == {"00": 4, "11": 4}


def test_dmcircuit_measure_and_sample_mixed_state(jittorb, jittor_device):
    circuit = tc.DMCircuit(1)
    circuit.depolarizing(0, px=0.2, py=0.2, pz=0.2)

    for status, expected_outcome, expected_probability in (
        (0.2, 0.0, 0.6),
        (0.8, 1.0, 0.4),
    ):
        outcome, probability = circuit.measure(
            0,
            with_prob=True,
            status=jittorb.convert_to_tensor(np.asarray([status], dtype=np.float32)),
        )
        _check_outputs(
            jittorb,
            jittor_device,
            (outcome, (1,), "float32"),
            (probability, (), "float32"),
        )
        np.testing.assert_array_equal(_numpy(jittorb, outcome), [expected_outcome])
        np.testing.assert_allclose(
            _numpy(jittorb, probability), expected_probability, atol=1e-6
        )

    statuses = jittorb.convert_to_tensor(
        np.asarray(
            [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
            dtype=np.float32,
        )
    )
    network_statuses = jittorb.reshape(statuses, (10, 1))
    network_samples = circuit.sample(
        batch=10,
        allow_state=False,
        format="sample_bin",
        status=network_statuses,
    )
    state_samples = circuit.sample(
        batch=10,
        allow_state=True,
        format="sample_bin",
        status=statuses,
    )
    _check_outputs(
        jittorb,
        jittor_device,
        (network_samples, (10, 1), "int32"),
        (state_samples, (10, 1), "int64"),
    )
    for samples in (network_samples, state_samples):
        samples_numpy = _numpy(jittorb, samples)
        assert samples_numpy.shape == (10, 1)
        assert int(np.sum(samples_numpy)) == 4


@pytest.mark.parametrize("nqubits", [2, 3, 5])
def test_mpscircuit_measure_and_sample_preserve_bell_correlations(
    jittorb, jittor_device, nqubits
):
    # c8cc3c26 includes the live-consumer lifetime fix in the default build.
    # Keep all measurement graphs lazy until the final output checks: an
    # index-by-index sync would hide the original use-after-free regression.
    for _ in range(2):
        circuit = tc.MPSCircuit(nqubits)
        circuit.h(0)
        for site in range(1, nqubits):
            circuit.cnot(site - 1, site)
        statuses = np.full((4, nqubits), 0.3, dtype=np.float32)
        statuses[:, 0] = [0.1, 0.2, 0.6, 0.9]
        status = jittorb.convert_to_tensor(statuses)
        first = circuit.measure(*range(nqubits), with_prob=True, status=status[0])
        second = circuit.measure(*range(nqubits), with_prob=True, status=status[2])
        samples = circuit.sample(batch=4, format="sample_bin", status=status)

        _check_outputs(
            jittorb,
            jittor_device,
            (first[0], (nqubits,), "int32"),
            (first[1], (), "float32"),
            (second[0], (nqubits,), "int32"),
            (second[1], (), "float32"),
            (samples, (4, nqubits), "int32"),
        )
        for (outcome, probability), bit in ((first, 0), (second, 1)):
            np.testing.assert_array_equal(_numpy(jittorb, outcome), [bit] * nqubits)
            np.testing.assert_allclose(_numpy(jittorb, probability), 0.5, atol=1e-6)
        samples_numpy = _numpy(jittorb, samples)
        np.testing.assert_array_equal(
            samples_numpy,
            np.repeat(np.asarray([[0], [0], [1], [1]]), nqubits, axis=1),
        )


def test_u1circuit_measure_and_sample_preserve_particle_number(jittorb, jittor_device):
    known = tc.U1Circuit(4, 2, filled=[0, 1])
    outcome, probability = known.measure(
        0,
        1,
        with_prob=True,
        status=jittorb.convert_to_tensor(np.asarray([0.25], dtype=np.float32)),
    )
    _check_outputs(
        jittorb,
        jittor_device,
        (outcome, (2,), "float32"),
        (probability, (), "float32"),
    )
    np.testing.assert_array_equal(_numpy(jittorb, outcome), [1, 1])
    np.testing.assert_allclose(_numpy(jittorb, probability), 1.0, atol=1e-6)

    circuit = tc.U1Circuit(4, 2, filled=[0, 1])
    circuit.iswap(0, 2, theta=np.pi / 4)
    statuses = jittorb.convert_to_tensor(
        np.asarray([0.05, 0.15, 0.25, 0.35, 0.55, 0.65, 0.75, 0.95], dtype=np.float32)
    )
    samples = circuit.sample(
        batch=8,
        format="sample_bin",
        status=statuses,
    )
    _check_outputs(jittorb, jittor_device, (samples, (8, 4), "int64"))
    samples_numpy = _numpy(jittorb, samples)
    assert samples_numpy.shape == (8, 4)
    np.testing.assert_array_equal(np.sum(samples_numpy, axis=1), np.full(8, 2))

    integer_samples = circuit.sample(
        batch=8,
        format="sample_int",
        status=statuses,
    )
    _check_outputs(jittorb, jittor_device, (integer_samples, (8,), "int32"))
    assert all(
        bin(int(value)).count("1") == 2 for value in _numpy(jittorb, integer_samples)
    )
