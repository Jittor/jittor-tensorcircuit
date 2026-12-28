"""DLPack interoperability and device placement."""

from typing import Any, Tuple

import jittor as jt
from tensorcircuit.backends.abstract_backend import ExtendedBackend
from tensornetwork.backends.abstract_backend import AbstractBackend

from ._acl import has_acl_backend, is_acl_active
from ._native_vmap import unwrap_batched, wrap_batched
from ._types import Tensor


class _BatchedDLPack:
    """Expose physical storage to DLPack while retaining adapter batch metadata."""

    def __init__(self, physical: jt.Var, levels: Tuple[int, ...]) -> None:
        self._physical = physical
        self._levels = levels
        # The native exporter labels every accelerator pointer as kDLCUDA.
        # Capture the provider at export, independent of later flag changes.
        self._acl = has_acl_backend() and physical.location() == "device"

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        if self._acl:
            raise BufferError("Jittor ACL storage cannot be exported as CUDA DLPack")
        if args or kwargs:
            return self._physical.__dlpack__(*args, **kwargs)
        return jt.to_dlpack(self._physical)

    def __dlpack_device__(self) -> Tuple[int, int]:
        if self._acl:
            return 12, int(self._physical.device_id)  # kDLExtDev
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
        if levels or (has_acl_backend() and a.location() == "device"):
            return _BatchedDLPack(a, levels)
        return jt.to_dlpack(a)

    def from_dlpack(self, a: Any) -> Tensor:
        if isinstance(a, _BatchedDLPack):
            if a._acl:
                # Consume the capsule internally, never exposing it to CuPy.
                return wrap_batched(
                    jt.from_dlpack(jt.to_dlpack(a._physical)), a._levels
                )
            return wrap_batched(jt.from_dlpack(a), a._levels)
        if is_acl_active():
            # Native DLPack has no ACL device code. External host producers
            # need the negative-stride gather on their own device, too.
            with jt.flag_scope(use_acl=0):
                return jt.from_dlpack(a)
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
            if not (jt.compiler.has_cuda or has_acl_backend()):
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
            if dev in ("cuda", "acl", "npu"):
                return "gpu:0"
            if dev.startswith(("cuda:", "gpu:", "acl:", "npu:")):
                index = dev.split(":", 1)[1]
                return f"gpu:{int(index)}"
        raise ValueError(f"Unsupported Jittor device: {dev!r}")

    def _str2dev(self, str_: str) -> str:
        return self._dev2str(str_)
