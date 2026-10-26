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

    from .backend import JittorBackend, _function_grad_is_differentiable

    registries = (tc_backend_factory, tn_backend_factory)
    for registry in registries:
        if registry._BACKENDS.get("jittor") is not JittorBackend:
            registry._BACKENDS["jittor"] = JittorBackend
            registry._INSTANTIATED_BACKENDS.pop("jittor", None)
    _register_interfaces()
    _register_autoray()
    _register_quantum()
    # Probe outside any traced function; QR picks its backward from it.
    _function_grad_is_differentiable()
    return JittorBackend


def _register_interfaces() -> None:
    """Let ``tc.interfaces`` map Jittor tensors to this backend."""
    from tensorcircuit.interfaces import tensortrans

    # Var reports module "jittor" (older cores: "jittor_core"); BatchedVar
    # lives in jittor.vmap. which_backend keys on the top-level module name.
    for module in ("jittor", "jittor_core"):
        tensortrans.module2backend[module] = "jittor"


def _register_quantum() -> None:
    """Route ``PauliStringSum2COO`` around Jittor's missing complex pow."""
    from tensorcircuit import quantum

    from ._quantum import pauli_string_to_coo

    # PauliStringSum2COO looks up its per-backend builder in this table and
    # only creates a jitted ps2coo_core when the backend has no entry.
    quantum.PauliString2COO_jit["jittor"] = pauli_string_to_coo


def _register_autoray() -> None:
    """Fill autoray gaps used by cotengra's exponent-stripping contraction."""
    try:
        import autoray
    except ImportError:
        return
    import math

    import jittor as jt

    autoray.register_function("jittor", "log10", lambda x: jt.log(x) / math.log(10))
    autoray.register_function("jittor", "log2", lambda x: jt.log(x) / math.log(2))


__all__ = ["enable", "__version__"]
