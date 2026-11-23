"""TensorCircuit optimizer adapter for Jittor."""

from typing import Any

import jittor as jt
from tensorcircuit.backends.abstract_backend import ExtendedBackend


class jittor_optimizer:
    """Adapt a factory to explicit gradients over stable parameter identities.

    The factory may restore a native optimizer state before returning it. Native
    optimizer hyperparameter semantics are retained; this is not a cross-backend
    checkpoint format or a differentiable optimizer transform.
    """

    def __init__(self, optimizer: Any) -> None:
        self.optimizer = optimizer
        self.is_init = False

    def update(self, grads: Any, params: Any) -> Any:
        try:
            ExtendedBackend.tree_map(None, lambda _p, _g: None, params, grads)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "optimizer gradients and parameters must share a pytree"
            ) from error
        flat_params, treedef = ExtendedBackend.tree_flatten(None, params)
        flat_grads, _ = ExtendedBackend.tree_flatten(None, grads)
        if not flat_params:
            raise ValueError("optimizer parameters must not be empty")
        for parameter, gradient in zip(flat_params, flat_grads):
            if not isinstance(parameter, jt.Var) or not isinstance(gradient, jt.Var):
                raise TypeError("optimizer leaves must be Jittor Vars")
            if tuple(parameter.shape) != tuple(gradient.shape):
                raise ValueError("optimizer gradient and parameter shapes differ")
            if parameter.dtype != gradient.dtype:
                raise ValueError("optimizer gradient and parameter dtypes differ")
            if parameter.is_stop_grad():
                raise ValueError("optimizer parameters must have gradients enabled")
        if len({id(parameter) for parameter in flat_params}) != len(flat_params):
            raise ValueError("optimizer parameters must not contain aliased leaves")

        optimizer = self.optimizer if self.is_init else self.optimizer(flat_params)
        if not hasattr(optimizer, "param_groups") or not hasattr(optimizer, "step"):
            raise TypeError("optimizer must be a Jittor optimizer factory")
        managed_params = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        if len(managed_params) != len(flat_params) or any(
            managed is not supplied
            for managed, supplied in zip(managed_params, flat_params)
        ):
            raise ValueError(
                "optimizer updates must use the same parameter Vars in the same order"
            )

        # Validate the entire update before initializing the adapter or replacing
        # any group gradients. Detach a new view, not the caller's gradient Var.
        self.optimizer = optimizer
        self.is_init = True
        offset = 0
        for group in self.optimizer.param_groups:
            count = len(group["params"])
            group["grads"] = [
                gradient.detach().stop_grad()
                for gradient in flat_grads[offset : offset + count]
            ]
            offset += count

        # Jittor normally advances n_step in Optimizer.backward(loss). The
        # TensorCircuit contract supplies external gradients and calls step(None),
        # so the adapter must advance it explicitly (Adam's bias correction uses it).
        if hasattr(self.optimizer, "n_step"):
            self.optimizer.n_step += 1
            # Newer Jittor installs torch-style step wrappers, which also advance
            # n_step. Use their native-backward marker to avoid a second advance.
            if getattr(self.optimizer, "_torch_backward_step_marker", False):
                self.optimizer._torch_backward_advanced_n_step = True
        self.optimizer.step()
        return ExtendedBackend.tree_unflatten(None, treedef, flat_params)
