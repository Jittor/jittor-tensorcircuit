"""Isolated prefix-sum values and higher-order derivative reference."""

from typing import Dict

import numpy as np
import tensorcircuit as tc
import torch


def cumsum_contract(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    x = backend.convert_to_tensor(inputs["data"])
    axes = inputs["axis"]
    axis = int(axes[0]) if axes.size else None
    order = int(inputs["order"])
    if order:
        x.requires_grad_(True)
    value = backend.cumsum(x, axis)
    result = {"value": value.detach().numpy()}
    if order:
        loss = (value.conj() * value).real.sum()
        gradient = torch.autograd.grad(loss, x, create_graph=order > 1)[0]
        result["gradient"] = gradient.detach().numpy()
        if order > 1:
            direction = backend.convert_to_tensor(inputs["direction"])
            second = torch.autograd.grad((gradient.conj() * direction).real.sum(), x)[0]
            result["second"] = second.detach().numpy()
    return result
