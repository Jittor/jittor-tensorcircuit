"""Scoped host scans and lazy stable index sorting for Ascend."""

from typing import Any, Sequence

import jittor as jt

from ._acl import _dense
from ._types import Tensor


class ACLScan(jt.Function):
    """The adjoint of a prefix scan is a suffix scan, and conversely."""

    def __init__(self, dim: int, device: int, reverse: bool = False):
        self.dim = dim
        self.device = device
        self.reverse = reverse

    def execute(self, x: Tensor) -> Tensor:
        x.sync()
        with jt.flag_scope(use_acl=0):
            value = x.cpu().contiguous()
            dtype = str(x.dtype)
            if dtype in ("float16", "float32", "complex64"):
                value = value.astype(
                    "complex128" if dtype == "complex64" else "float64"
                )
            if self.reverse:
                value = jt.flip(value, dim=self.dim)
            value = jt.cumsum(value, self.dim)
            if self.reverse:
                value = jt.flip(value, dim=self.dim)
            if str(value.dtype) != dtype:
                value = value.astype(dtype)
            value.sync()
        return value.to_device(self.device)

    def grad(self, cotangent: Tensor) -> Tensor:
        if cotangent is None:
            return None
        return ACLScan(self.dim, self.device, not self.reverse)(_dense(cotangent))


def stable_indices(keys: Sequence[Tensor], dim: int) -> Tensor:
    """Order successive keys lazily without fetching any tensor into Python."""
    device = jt.core.dispatch_context(list(keys))[1]

    def order(np: Any, data: Any) -> None:
        key, *previous = data["inputs"]
        if previous:
            key = np.take_along_axis(key, previous[0], axis=dim)
        indices = np.argsort(key, axis=dim, kind="stable")
        if previous:
            indices = np.take_along_axis(previous[0], indices, axis=dim)
        np.copyto(data["outputs"][0], indices)

    with jt.flag_scope(use_acl=0):
        first, *rest = keys
        indices = jt.numpy_code(first.shape, "int64", [first.cpu().contiguous()], order)
        for key in rest:
            indices = jt.numpy_code(
                key.shape, "int64", [key.cpu().contiguous(), indices], order
            )
    return indices.to_device(device)
