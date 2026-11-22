"""Isolated PyTorch oracles for tensor creation and reduction semantics."""

from typing import Dict

import numpy as np
import tensorcircuit as tc


def tensor_conversion(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    data = inputs["data"]
    form = str(inputs["form"].item())
    if form == "python":
        original = data.tolist()
    elif form == "numpy_scalar":
        original = data[()]
    elif form == "numpy_list":
        original = list(data)
    else:
        original = data
    value = backend.convert_to_tensor(original)
    return {"value": value.detach().numpy()}


def tensor_array_contract(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    x = backend.convert_to_tensor(inputs["data"])
    axes = tuple(int(i) for i in inputs["axes"])
    operation = str(inputs["operation"].item())
    keepdims = bool(inputs["keepdims"].item())
    method = getattr(backend, operation)
    outputs = {"value": method(x, axis=axes, keepdims=keepdims)}
    if bool(inputs["gradient"].item()):
        # PyTorch 2.5.1 std(dim=(), correction=0) reduces all axes forward,
        # but its backward misses the division by numel. Explicit full axes
        # agree with the analytic population-std gradient. Keep the raw
        # empty-axis forward oracle and use equivalent axes for backward.
        gradient_axes = (
            tuple(range(x.ndim)) if operation == "std" and not axes else axes
        )

        def loss(value):
            return backend.sum(
                backend.real(method(value, axis=gradient_axes, keepdims=keepdims))
            )

        outputs["gradient"] = backend.grad(loss)(x)
    return {name: value.detach().numpy() for name, value in outputs.items()}
