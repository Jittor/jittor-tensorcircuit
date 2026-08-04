"""Jittor backend plugin for TensorCircuit-NG."""

from importlib.metadata import PackageNotFoundError, version
from typing import Any

try:
    __version__ = version("jittor-tensorcircuit")
except PackageNotFoundError:
    __version__ = "0.1.0"


def enable() -> Any:
    """Register the Jittor backend with TensorCircuit and TensorNetwork."""
    from tensornetwork.backends import backend_factory as tn_backend_factory
    from tensorcircuit.backends import backend_factory as tc_backend_factory

    from .backend import JittorBackend

    registries = (tc_backend_factory, tn_backend_factory)
    for registry in registries:
        if registry._BACKENDS.get("jittor") is not JittorBackend:
            registry._BACKENDS["jittor"] = JittorBackend
            registry._INSTANTIATED_BACKENDS.pop("jittor", None)
    return JittorBackend


__all__ = ["enable", "__version__"]

