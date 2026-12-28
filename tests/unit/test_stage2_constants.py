"""Cold-start constant conversion and inverse-CDF rounding contracts."""

from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc
from tensorcircuit.backends.abstract_backend import ExtendedBackend

import jittor_tensorcircuit as jtc


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("operation", ["num", "array", "rx", "rzz", "depolarizing"])
def test_gate_constant_uploads(jittorb, dtype, operation):
    tc.set_dtype(dtype)
    theta = jt.array(0.3, dtype="float32")
    matrix = np.eye(2, dtype=np.float64)
    operations = {
        "num": lambda: tc.gates.num_to_tensor(np.float64(0.3)),
        "array": lambda: tc.gates.array_to_tensor(matrix),
        "rx": lambda: tc.gates.rx_gate(theta),
        "rzz": lambda: tc.gates.rzz_gate(theta=theta),
        "depolarizing": lambda: tc.channels.depolarizingchannel(0.01, 0.01, 0.01),
    }
    array = jt.array
    uploads = []

    def record_upload(*args, **kwargs):
        result = array(*args, **kwargs)
        uploads.append(str(result.dtype))
        return result

    with (
        patch.object(jt, "array", record_upload),
        patch.object(jittorb, "cast", wraps=jittorb.cast) as cast,
    ):
        result = operations[operation]()
    assert uploads and set(uploads) == {dtype}
    for call in cast.call_args_list:
        source = call.args[0]
        if jittorb.is_tensor(source) and str(source.dtype) == "float64":
            assert call.kwargs.get("dtype", call.args[-1]) != "complex64"
    if operation == "depolarizing":
        for gate, probability in zip(result, [0.97, 0.01, 0.01, 0.01]):
            m = gate.tensor.numpy()
            np.testing.assert_allclose(m.conj().T @ m, probability * matrix, atol=1e-7)


def test_gate_conversion_aliases_and_dtype(jittorb):
    convert = tc.gates.num_to_tensor
    jtc.enable()
    assert convert._jittor_host_cast
    assert tc.gates.num_to_tensor is tc.gates.array_to_tensor is convert
    assert tc.num_to_tensor is tc.array_to_tensor is convert
    assert tc.channels.array_to_tensor is tc.quantum.num_to_tensor is convert
    original = convert.__wrapped__
    assert convert() == original() == []
    tensor = convert(0.25)
    assert str(tensor.dtype) == "complex64"
    assert convert(tensor) is tensor
    tc.set_dtype("complex128")
    assert str(convert(0.25).dtype) == "complex128"
    assert str(convert(1, dtype="int32").dtype) == "int32"
    args = (tensor, np.eye(2), 0.5)
    actual = convert(*args)
    expected = original(*args)
    assert isinstance(actual, list) and len(actual) == len(expected) == 3
    for item, ref in zip(actual, expected):
        assert item.dtype == ref.dtype
        np.testing.assert_array_equal(item.numpy(), ref.numpy())


def test_numpy_gate_conversion_delegates(jittorb):
    convert = tc.gates.num_to_tensor
    with tc.runtime_backend("numpy") as backend:
        matrix = np.eye(2).tolist()
        expected = convert.__wrapped__(matrix, dtype="complex128")
        with patch.object(
            backend, "convert_to_tensor", wraps=backend.convert_to_tensor
        ) as upload:
            actual = convert(matrix, dtype="complex128")
        upload.assert_called_once_with(matrix)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


CHANNELS = [
    ("depolarizing", dict(px=0.03, py=0.07, pz=0.11)),
    ("amplitudedamping", dict(gamma=0.31, p=0.62)),
    ("phasedamping", dict(gamma=0.27)),
    ("reset", {}),
]


@pytest.mark.parametrize("name,params", CHANNELS)
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_constant_kraus_and_superoperator(jittorb, name, params, dtype):
    tc.set_dtype(dtype)
    factory = getattr(tc.channels, name + "channel")
    convert = tc.channels.kraus_to_super_gate
    jtc.enable()
    assert getattr(tc.channels, name + "channel") is factory
    assert tc.densitymatrix.kraus_to_super_gate is convert
    reference = factory.__wrapped__(**params)
    expected = convert.__wrapped__(reference)
    tol = 3e-6 if dtype == "complex64" else 2e-13
    circuit = tc.DMCircuit(1)
    with (
        patch.object(jittorb, "kron", side_effect=AssertionError),
        patch.object(jittorb, "conj", side_effect=AssertionError),
    ):
        gates = factory(**params)
        with patch.object(jt, "array", wraps=jt.array) as upload:
            result = convert(gates)
        upload.assert_called_once()
        assert isinstance(upload.call_args.args[0], np.ndarray)
        getattr(circuit, name)(0, name="noise", status=0.2, **params)
    assert type(gates) is type(reference) is tc.channels.KrausList
    assert (gates.name, gates.is_unitary) == (reference.name, reference.is_unitary)
    assert len(gates) == len(reference)
    for gate, ref in zip(gates, reference):
        t = gate.tensor
        stamp, matrix = t._jittor_host_matrix
        assert stamp == (t.id, t._autograd_version()) and t.is_stop_grad()
        assert not matrix.flags.writeable and matrix.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(t.numpy(), matrix)
        np.testing.assert_allclose(matrix, ref.tensor.numpy(), atol=tol, rtol=tol)
    assert str(result.dtype) == dtype
    np.testing.assert_array_equal(upload.call_args.args[0], result.numpy())
    np.testing.assert_allclose(result.numpy(), expected.numpy(), atol=tol, rtol=tol)
    assert circuit._qir[-1] == {
        "index": (0,),
        "name": "noise",
        "is_channel": True,
        "channel_f": factory,
        "channel_parameters": params,
        "channel_unitary": False,
    }
    if params:
        dynamic = factory(
            **{k: jt.array(v, dtype="float32") for k, v in params.items()}
        )
        assert any(not hasattr(g.tensor, "_jittor_host_matrix") for g in dynamic)
        np.testing.assert_allclose(
            convert(dynamic).numpy(), expected.numpy(), atol=3e-6
        )


def test_numpy_kraus_and_scalar_parameters(jittorb):
    circuit = tc.DMCircuit(1)
    with (
        patch.object(jittorb, "kron", side_effect=AssertionError),
        patch.object(jittorb, "conj", side_effect=AssertionError),
    ):
        gates = tc.channels.depolarizingchannel(
            np.float32(0.1), np.float64(0.2), np.int32(0)
        )
        tc.channels.kraus_to_super_gate(gates)
        matrices = [np.array([[0, -1j], [1j, 0]])]
        result = tc.channels.kraus_to_super_gate(matrices)
        circuit.apply_general_kraus(matrices, 0)
    np.testing.assert_array_equal(
        result.numpy(), np.kron(matrices[0], matrices[0].conj())
    )
    np.testing.assert_array_equal(circuit.densitymatrix().numpy(), np.diag([0, 1]))


@pytest.mark.parametrize("mutate", [False, True])
def test_invalidated_or_trainable_host_kraus_falls_back(jittorb, mutate):
    gates = tc.channels.depolarizingchannel(0.1, 0.2, 0.3)
    t = gates[0].tensor
    if mutate:
        t.assign(jt.zeros_like(t))
    else:
        t.start_grad()
    convert = tc.channels.kraus_to_super_gate
    with patch.object(jittorb, "kron", wraps=jittorb.kron) as kron:
        result = convert(gates)
    assert kron.called
    np.testing.assert_allclose(result.numpy(), convert.__wrapped__(gates).numpy())


def test_depolarizing_tensor_grad_and_native_probabilities(jittorb):
    def loss(p):
        gates = tc.channels.depolarizingchannel(p[0], p[1], p[2])
        s = tc.channels.kraus_to_super_gate(gates)
        return (s[1, 1] + 2 * s[1, 2]).real

    p = jt.array([0.03, 0.07, 0.11])
    value, grad = jittorb.value_and_grad(loss)(p)
    np.testing.assert_allclose(value.item(), 0.60, atol=2e-6)
    np.testing.assert_allclose(grad.numpy(), [1, -3, -2], atol=2e-6)

    def probability(px):
        gates = tc.channels.depolarizingchannel(px, 0.07, 0.11)
        return gates[1].tensor[0, 1].real ** 2

    values, grads = jittorb.vvag(probability, native=True)(p)
    np.testing.assert_allclose(values.numpy(), p.numpy(), atol=2e-6)
    np.testing.assert_allclose(grads.numpy(), np.ones(3), atol=2e-6)


@pytest.mark.parametrize("name,params", CHANNELS)
def test_numpy_backend_channel_delegation(jittorb, name, params):
    with tc.runtime_backend("numpy") as backend:
        factory = getattr(tc.channels, name + "channel")
        convert = tc.channels.kraus_to_super_gate
        expected = convert.__wrapped__(factory.__wrapped__(**params))
        with patch.object(backend, "kron", wraps=backend.kron) as kron:
            result = convert(factory(**params))
        assert kron.called and isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, expected)


def test_constant_depolarizing_capture_replay(jittorb, jittor_device):
    def loss(theta):
        circuit = tc.DMCircuit(1)
        circuit.ry(0, theta=theta)
        circuit.depolarizing(0, px=0.03, py=0.07, pz=0.11)
        return jittorb.real(circuit.expectation_ps(z=[0]))

    step = jittorb.capture_step(
        jittorb.value_and_grad(loss), record=jittor_device == "cuda"
    )
    try:
        for angle in np.linspace(-0.7, 0.9, 7):
            value, grad = step(jt.array(angle, dtype="float32"))
            np.testing.assert_allclose(value.item(), 0.8 * np.cos(angle), atol=2e-6)
            np.testing.assert_allclose(grad.item(), -0.8 * np.sin(angle), atol=2e-6)
        assert step.stats["replayed"] >= 5
    finally:
        step.invalidate()


@pytest.mark.parametrize(
    "dtype", ["bool", "int32", "int64", "float32", "float64", "complex64", "complex128"]
)
@pytest.mark.parametrize(
    "value",
    [
        True,
        -3,
        0.1,
        2j,
        1.2 - 0.4j,
        [],
        [[], []],
        [(True, 0), (2, -3)],
        [[0.1, 1j], [3.5 - 4j, 2]],
        np.float64(0.1),
        np.int64(2**60 + 3),
        np.complex128(0.1j),
        np.array([0j, 2j, -3.5 + 1j], dtype=np.complex128),
        np.arange(12, dtype=np.float64).reshape(3, 4).T,
    ],
)
def test_host_cast_uploads_final_dtype_only(jittorb, value, dtype):
    source = jittorb.convert_to_tensor(value)
    if "complex" in str(source.dtype) and "complex" not in dtype:
        source = source.real
    expected = source.astype(dtype).numpy()
    with patch.object(jt, "array", wraps=jt.array) as upload:
        result = jittorb.cast(value, dtype)
    upload.assert_called_once()
    assert upload.call_args.args[0].dtype == np.dtype(dtype)
    assert str(result.dtype) == dtype
    assert jittorb.cast(result, dtype) is result
    np.testing.assert_array_equal(result.numpy(), expected)


@pytest.mark.parametrize(
    "value", [2**63, [-(2**63) - 1], np.array([object()], dtype=object)]
)
def test_invalid_host_input_never_uploaded(jittorb, value):
    with patch.object(jt, "array", side_effect=AssertionError):
        with pytest.raises((OverflowError, TypeError)):
            jittorb.cast(value, "int64")


@pytest.mark.parametrize("n", [4, 4096, 4097, 8192])
@pytest.mark.parametrize("two_columns", [False, True])
@pytest.mark.parametrize("host", [False, True])
def test_status_matches_extended_backend(jittorb, n, two_columns, host):
    p = jittorb.convert_to_tensor(np.linspace(1, 2, n, dtype=np.float32))
    status = np.array([0, 2**-31, 0.25, 0.5, 0.75, 1 - 2**-24, 1], np.float32)
    if two_columns:
        status = np.stack((status, status[::-1]), axis=1)
    shots = len(status)
    if not host:
        status = jittorb.convert_to_tensor(status)
    expected = ExtendedBackend.probability_sample(
        jittorb, shots, p.astype("float64"), status
    )
    actual = jittorb.probability_sample(shots, p, status)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())
