"""Isolated PyTorch references for native linalg and backend RQ composition."""

from typing import Dict

import numpy as np
import tensorcircuit as tc
import torch


def _array(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def _qr(matrix: torch.Tensor):
    # PyTorch does not implement backward for wide reduced QR. On the
    # tested full-rank leading square block, factor A=[A1,A2] as
    # Q,R1=qr(A1), R2=Q^T A2. This is the same reduced factorization with
    # a supported, independently differentiable PyTorch expression.
    m, n = matrix.shape[-2:]
    if m < n:
        q, r1 = torch.linalg.qr(matrix[..., :m])
        return q, torch.cat((r1, q.mT @ matrix[..., m:]), dim=-1)
    return torch.linalg.qr(matrix)


def _rq(matrix: torch.Tensor):
    # Legacy native Jittor RQ is upper-triangular (flip/transpose QR), unlike
    # the backend convention. refactor-2.0 no longer exports this native API.
    q, r = _qr(torch.flip(matrix, (-2, -1)).mT)
    return torch.flip(r.mT, (-2, -1)), torch.flip(q.mT, (-2, -1))


def _backend_rq(matrix: torch.Tensor):
    # TensorNetwork/backend.rq uses QR of the adjoint without axis flips;
    # these higher-order cases are real, so the adjoint is a plain transpose.
    q, r = _qr(matrix.mT)
    return r.mT, q.mT


def _magnitude_squared(value: torch.Tensor) -> torch.Tensor:
    return (value.conj() * value).real


def native_linalg_higher_ad(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    matrix = torch.tensor(inputs["matrix"], requires_grad=True)
    direction = torch.tensor(inputs["direction"])
    operation = str(inputs["operation"].item())
    if operation in ("qr", "rq", "backend_rq"):
        factorize = {"qr": _qr, "rq": _rq, "backend_rq": _backend_rq}[operation]
        left, right = factorize(matrix)
        wl, wr = torch.tensor(inputs["left_weights"]), torch.tensor(
            inputs["right_weights"]
        )
        loss = (_magnitude_squared(left) * wl).sum() + (
            _magnitude_squared(right) * wr
        ).sum()
    elif operation == "svd":
        left, spectrum, right = torch.linalg.svd(matrix, full_matrices=False)
        wl = torch.tensor(inputs["left_weights"])
        wr = torch.tensor(inputs["right_weights"])
        ws = torch.tensor(inputs["spectrum_weights"])
        loss = (
            (_magnitude_squared(left) * wl).sum()
            + (_magnitude_squared(right) * wr).sum()
            + (spectrum.square() * ws).sum()
        )
    elif operation == "eigh":
        # Match the adapter's explicit Hermitian projection, including its
        # pullback to arbitrary complex input perturbations at both orders.
        spectrum, vectors = torch.linalg.eigh((matrix + matrix.mH) * 0.5)
        wv = torch.tensor(inputs["left_weights"])
        ws = torch.tensor(inputs["spectrum_weights"])
        loss = (_magnitude_squared(vectors) * wv).sum() + (spectrum.square() * ws).sum()
    else:
        value = getattr(torch.linalg, operation)(matrix)
        loss = _magnitude_squared(value).sum()
    gradient = torch.autograd.grad(loss, matrix, create_graph=True)[0]
    directional = (gradient.conj() * direction).real.sum()
    second = torch.autograd.grad(directional, matrix)[0]
    return {
        "value": _array(loss),
        "gradient": _array(gradient),
        "second": _array(second),
    }


def native_solve_higher_ad(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    matrix = torch.tensor(inputs["matrix"], requires_grad=True)
    rhs = torch.tensor(inputs["rhs"], requires_grad=True)
    direction_matrix = torch.tensor(inputs["direction_matrix"])
    direction_rhs = torch.tensor(inputs["direction_rhs"])
    solution = torch.linalg.solve(matrix, rhs)
    loss = (solution.conj() * solution).real.sum()
    ga, gb = torch.autograd.grad(loss, (matrix, rhs), create_graph=True)
    directional = (ga.conj() * direction_matrix).real.sum() + (
        gb.conj() * direction_rhs
    ).real.sum()
    ha, hb = torch.autograd.grad(directional, (matrix, rhs))
    return {
        "value": _array(loss),
        "gradient_matrix": _array(ga),
        "gradient_rhs": _array(gb),
        "second_matrix": _array(ha),
        "second_rhs": _array(hb),
    }


def entangled_circuit_hessian(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    backend = tc.set_backend("pytorch")
    parameters = torch.tensor(inputs["parameters"], requires_grad=True)

    def loss(values):
        circuit = tc.Circuit(2)
        circuit.ry(0, theta=values[0])
        circuit.cnot(0, 1)
        circuit.ry(1, theta=values[1])
        return backend.real(circuit.expectation_ps(z=[1]))

    value = loss(parameters)
    gradient = torch.autograd.grad(value, parameters)[0]
    # Use PyTorch's actual Hessian implementation, not TensorCircuit's
    # inherited backend Hessian with its separately documented vmap issue.
    hessian = torch.autograd.functional.hessian(loss, parameters)
    return {
        "value": _array(value),
        "gradient": _array(gradient),
        "hessian": _array(hessian),
    }
