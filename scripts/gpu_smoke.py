"""Fail-fast GPU smoke test for the Jittor TensorCircuit backend."""

import numpy as np
import tensorcircuit as tc

import jittor as jt
import jittor_tensorcircuit as jtc


def require_device(var: jt.Var, name: str) -> None:
    """Materialize a variable and verify that its allocation is on CUDA."""
    var.sync()
    location = var.location()
    if location != "device":
        raise RuntimeError(f"{name} is allocated on {location}, not CUDA")


if not jt.compiler.has_cuda:
    raise RuntimeError("Jittor did not detect a CUDA compiler")

jt.flags.use_cuda = 1
probe = jt.array([1.0, 2.0]) * 2.0
require_device(probe, "Jittor arithmetic probe")

jtc.enable()
backend = tc.set_backend("jittor")
params = backend.convert_to_tensor(
    np.array([[0.2, -0.4], [0.1, 0.3]], dtype=np.float32)
)


def loss(values):
    circuit = tc.Circuit(2)
    circuit.rx(0, theta=values[0, 0])
    circuit.rx(1, theta=values[0, 1])
    circuit.rz(0, theta=values[1, 0])
    circuit.rz(1, theta=values[1, 1])
    return backend.real(
        circuit.expectation((tc.gates.z(), [0]))
        + circuit.expectation((tc.gates.z(), [1]))
    )


value, gradient = backend.value_and_grad(loss)(params)
require_device(value, "TensorCircuit value")
require_device(gradient, "TensorCircuit gradient")

np.testing.assert_allclose(backend.numpy(value), 1.9011276, rtol=1e-5)
np.testing.assert_allclose(
    backend.numpy(gradient),
    np.array([[-0.19866933, 0.38941833], [0.0, 0.0]], dtype=np.float32),
    atol=1e-5,
)

print("backend:", backend.name)
print("CUDA compiler:", jt.compiler.nvcc_path)
print("value and gradient: ok")
