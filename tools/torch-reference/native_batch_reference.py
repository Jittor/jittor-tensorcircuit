"""Independent PyTorch process oracle for nontrivial native-batched circuits."""

from typing import Any, Dict

import numpy as np
import tensorcircuit as tc


def native_batch_circuit(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    tc.set_dtype("complex64")
    params = backend.convert_to_tensor(inputs["params"])
    shared = backend.convert_to_tensor(inputs["shared"])
    initial = backend.convert_to_tensor(inputs["initial"])
    factor = backend.convert_to_tensor(inputs["scale"])
    _, depth, nqubits, _ = params.shape

    def objective(theta: Any, weight: Any, state: Any, *, factor: Any) -> Any:
        circuit = tc.Circuit(nqubits, inputs=state)
        for layer in range(depth):
            for qubit in range(nqubits):
                circuit.rx(qubit, theta=theta[layer, qubit, 0])
                circuit.ry(qubit, theta=theta[layer, qubit, 1] + weight[qubit])
                circuit.rz(qubit, theta=theta[layer, qubit, 2])
            for qubit in range(nqubits - 1):
                circuit.cnot(qubit, qubit + 1)
            circuit.cnot(nqubits - 1, 0)
        energy = 0.6 * circuit.expectation_ps(z=[0, nqubits - 1], reuse=True)
        energy += 0.4 * circuit.expectation_ps(x=[1], reuse=True)
        energy -= 0.2 * circuit.expectation_ps(y=[0], reuse=True)
        return factor * backend.real(energy), {"state": circuit.state()}

    (values, aux), (gradient, shared_gradient) = backend.vvag(
        objective, argnums=(0, 1), vectorized_argnums=(0, 2), has_aux=True
    )(params, shared, initial, factor=factor)
    return {
        name: value.detach().cpu().numpy()
        for name, value in {
            "values": values,
            "state": aux["state"],
            "gradient": gradient,
            "shared_gradient": shared_gradient,
        }.items()
    }
