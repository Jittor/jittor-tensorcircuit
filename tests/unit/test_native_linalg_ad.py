"""Higher-order regressions for native cumsum and entangled circuit Hessians."""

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
    for name, value in actual.items():
        value.sync()
        assert backend.device(value) == (
            "gpu:0" if device in ("cuda", "acl") else "cpu"
        )
        result = np.asarray(backend.numpy(value))
        reference = expected[name]
        assert result.shape == reference.shape, name
        assert result.dtype == reference.dtype, name
        low_precision = result.dtype in (np.dtype("float32"), np.dtype("complex64"))
        atol, rtol = (5e-6, 5e-5) if device == "cuda" or low_precision else (2e-9, 2e-8)
        np.testing.assert_allclose(
            result, reference, atol=atol, rtol=rtol, err_msg=name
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


def test_entangled_circuit_hessian(jittorb, jittor_device):
    parameters = np.asarray([0.37, -0.29], dtype=np.float32)
    x = jittorb.convert_to_tensor(parameters)

    def loss(values):
        circuit = tc.Circuit(2)
        circuit.ry(0, theta=values[0])
        circuit.cnot(0, 1)
        circuit.ry(1, theta=values[1])
        return jittorb.real(circuit.expectation_ps(z=[1]))

    value, gradient = jittorb.value_and_grad(loss)(x)
    hessian = jittorb.hessian(loss)(x)
    a, b = parameters.astype(np.float64)
    expected = {
        "value": np.asarray(np.cos(a) * np.cos(b), dtype=np.float32),
        "gradient": np.asarray(
            [-np.sin(a) * np.cos(b), -np.cos(a) * np.sin(b)], dtype=np.float32
        ),
        "hessian": np.asarray(
            [
                [-np.cos(a) * np.cos(b), np.sin(a) * np.sin(b)],
                [np.sin(a) * np.sin(b), -np.cos(a) * np.cos(b)],
            ],
            dtype=np.float32,
        ),
    }
    _compare(
        jittorb,
        jittor_device,
        {"value": value, "gradient": gradient, "hessian": hessian},
        expected,
    )
