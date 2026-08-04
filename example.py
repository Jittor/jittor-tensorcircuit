"""Small differentiable TensorCircuit example using the Jittor backend."""

import numpy as np
import tensorcircuit as tc

import jittor_tensorcircuit as jtc

jtc.enable()
K = tc.set_backend("jittor")

N = 2
PARAMETERS = np.array([[0.2, -0.4], [0.1, 0.3]], dtype=np.float32)


def loss(params, n):
    circuit = tc.Circuit(n)
    for i in range(n):
        circuit.rx(i, theta=params[0, i])
    for i in range(n):
        circuit.rz(i, theta=params[1, i])
    return K.real(
        sum(circuit.expectation((tc.gates.z(), [i])) for i in range(n))
    )


value_and_grad = K.jit(K.value_and_grad(loss), static_argnums=1)
value, gradient = value_and_grad(K.convert_to_tensor(PARAMETERS), N)

print("backend:", K.name)
print("value:", K.numpy(value))
print("gradient:\n", K.numpy(gradient))

