"""Isolated TensorCircuit/PyTorch oracles for contraction semantics."""

import json
from typing import Dict

import numpy as np
import tensorcircuit as tc


def _operation(backend, operation, specification, operands):
    if operation == "einsum":
        return backend.einsum(specification, *operands)
    if operation == "tensordot":
        return backend.tensordot(*operands, axes=specification)
    return backend.matmul(*operands)


def contraction_contract(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    operation = str(inputs["operation"].item())
    specification = json.loads(str(inputs["specification"].item()))
    operands = [
        backend.convert_to_tensor(inputs[f"operand_{i}"])
        for i in range(int(inputs["count"].item()))
    ]

    def apply(*values):
        return _operation(backend, operation, specification, values)

    def loss(*values):
        result = apply(*values)
        return backend.sum(backend.real(result * backend.conj(result)))

    outputs = {"value": apply(*operands)}
    gradients = backend.grad(loss, argnums=tuple(range(len(operands))))(*operands)
    outputs.update({f"gradient_{i}": value for i, value in enumerate(gradients)})
    return {name: value.detach().numpy() for name, value in outputs.items()}


def contraction_errors(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    operation = str(inputs["operation"].item())
    specifications = json.loads(str(inputs["specifications"].item()))
    shapes = json.loads(str(inputs["shapes"].item()))
    rejected = []
    for specification, operand_shapes in zip(specifications, shapes):
        operands = [
            backend.convert_to_tensor(
                np.ones(
                    shape, str(inputs["dtypes"][i]) if "dtypes" in inputs else "float32"
                )
            )
            for i, shape in enumerate(operand_shapes)
        ]
        try:
            _operation(backend, operation, specification, operands)
        except (ValueError, IndexError, RuntimeError, TypeError):
            rejected.append(True)
        else:
            rejected.append(False)
    return {"rejected": np.asarray(rejected)}
