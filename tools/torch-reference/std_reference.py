"""Isolated references for stable standard deviation and SGD dampening."""

from typing import Dict

import numpy as np
import tensorcircuit as tc
import torch


def std_stability(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    x = backend.convert_to_tensor(inputs["data"])
    axes = tuple(int(axis) for axis in inputs["axes"])
    if not axes and x.ndim:
        axes = tuple(range(x.ndim))
    keepdims = bool(inputs["keepdims"].item())
    x.requires_grad_(True)
    native_value = torch.std(x, dim=axes, correction=0, keepdim=keepdims)
    # PyTorch 2.5.1 combines complex64 component variances in float32 and can
    # itself overflow/underflow at these scales. A widened, still-autograd
    # reference avoids adopting that limitation as the numerical contract.
    widened = x.to(torch.complex128 if x.is_complex() else torch.float64)
    value = torch.std(widened, dim=axes, correction=0, keepdim=keepdims)
    value = value.to(x.real.dtype)
    gradient = torch.autograd.grad(value.sum(), x, create_graph="direction" in inputs)[
        0
    ]
    result = {
        "value": value.detach().numpy(),
        "gradient": gradient.detach().numpy(),
        "native_value": native_value.detach().numpy(),
    }
    if "direction" in inputs:
        direction = backend.convert_to_tensor(inputs["direction"])
        second = torch.autograd.grad((gradient.conj() * direction).real.sum(), x)[0]
        result["second"] = second.detach().numpy()
    return result


def sgd_dampening(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    parameter = torch.tensor(1.0)
    optimizer = torch.optim.SGD(
        [parameter], lr=0.1, momentum=float(inputs["momentum"]), dampening=0.2
    )
    history = []
    for _ in range(3):
        parameter.grad = torch.tensor(2.0)
        optimizer.step()
        history.append(parameter.detach().numpy().copy())
    return {"parameters": np.asarray(history)}
