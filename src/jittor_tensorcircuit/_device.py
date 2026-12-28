"""DLPack interoperability and device placement."""

from typing import Any, Tuple

import jittor as jt
from tensorcircuit.backends.abstract_backend import ExtendedBackend
from tensornetwork.backends.abstract_backend import AbstractBackend

from ._native_vmap import unwrap_batched, wrap_batched
from ._types import Tensor


class _BatchedDLPack:
    """Expose physical storage to DLPack while retaining adapter batch metadata."""

    def __init__(self, physical: jt.Var, levels: Tuple[int, ...]) -> None:
        self._physical = physical
        self._levels = levels

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        if args or kwargs:
            return self._physical.__dlpack__(*args, **kwargs)
        return jt.to_dlpack(self._physical)

    def __dlpack_device__(self) -> Tuple[int, int]:
        if self._physical.location() == "device":
            return 2, int(self._physical.device_id)
        return 1, 0


class _Device(AbstractBackend, ExtendedBackend):
    def to_dlpack(self, a: Tensor) -> Any:
        a, levels = unwrap_batched(a)
        if isinstance(a, jt.Var):
            # Keep the adapter's conservative contiguous-only beta contract,
            # even when newer Jittor versions support strided DLPack export.
            # Diagnose here without a host fetch or implicit copy.
            a.sync()
            if not a._storage_is_contiguous():
                raise NotImplementedError(
                    "This adapter's DLPack export requires contiguous storage; "
                    "call .contiguous() explicitly before to_dlpack()."
                )
        if levels:
            return _BatchedDLPack(a, levels)
        return jt.to_dlpack(a)

    def from_dlpack(self, a: Any) -> Tensor:
        if isinstance(a, _BatchedDLPack):
            return wrap_batched(jt.from_dlpack(a), a._levels)
        return jt.from_dlpack(a)

    def device(self, a: Tensor) -> str:
        a, _ = unwrap_batched(a)
        location = a.location()
        if location == "device":
            return f"gpu:{int(a.device_id)}"
        if location == "cpu":
            # Explicit CPU copies and legacy/allocator-specific host reads can
            # reside here. A logical GPU label would skip a necessary copy.
            return "cpu"
        if location == "none":
            # A host staging copy keeps its execution placement, but its
            # pending allocation destination is CPU. Other explicitly placed
            # tensors must use that placement: native Var.device currently
            # falls back to the ambient flag before materialization.
            if getattr(a, "_pending_host_copy", False):
                return "cpu"
            if int(getattr(a, "placement_backend", -1)) >= 0:
                backend, index = jt.core.dispatch_context([a])
                return self._dev2str(
                    "cpu" if backend == "cpu" else f"{backend}:{index}"
                )
            # Preserve the native legacy tensor's own CUDA index.
            return self._dev2str(a.device)
        if location == "disk":
            raise NotImplementedError(
                "JittorBackend cannot determine the execution device of a "
                "tensor swapped to disk."
            )
        raise ValueError(f"Unsupported Jittor tensor location: {location!r}")

    def device_move(self, a: Tensor, dev: Any) -> Tensor:
        physical, levels = unwrap_batched(a)
        if levels:
            return wrap_batched(self.device_move(physical, dev), levels)
        target = self._dev2str(dev)
        device_id = -1 if target == "cpu" else int(target.split(":", 1)[1])
        if target != "cpu":
            if device_id < 0:
                raise IndexError("GPU index must be non-negative")
            if not jt.compiler.has_cuda:
                raise RuntimeError(
                    "Cannot move a tensor to GPU in a CPU-only Jittor build"
                )
            if device_id >= int(jt.get_device_count()):
                raise IndexError(f"GPU index {device_id} is not visible to Jittor")
        if target == self.device(a) and a.location() != "none":
            return a
        # Both native paths create differentiable device_copy nodes without
        # moving the source Var. Public to_device accepts CUDA indices only;
        # cpu() owns the internal -1 target and its pending-host marker.
        # Even a same-device lazy Var needs the copy to pin its placement:
        # otherwise pending scalar-derived constants can follow another GPU.
        if target != "cpu":
            return a.to_device(device_id)
        return a.cpu()

    def _dev2str(self, dev: Any) -> str:
        if isinstance(dev, str):
            if dev in ("cpu", "cpu:0"):
                return "cpu"
            if dev == "cuda":
                return "gpu:0"
            if dev.startswith("cuda:") or dev.startswith("gpu:"):
                index = dev.split(":", 1)[1]
                return f"gpu:{int(index)}"
        raise ValueError(f"Unsupported Jittor device: {dev!r}")

    def _str2dev(self, str_: str) -> str:
        return self._dev2str(str_)
