"""Jittor backend plugin for TensorCircuit-NG."""

from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Iterator

try:
    __version__ = version("jittor-tensorcircuit")
except PackageNotFoundError:
    __version__ = "0.1.0"


_TENSOR_MODULES = ("jittor", "jittor_core", "jittor_tensorcircuit")
_auto_pauli_enabled = ContextVar("auto_pauli", default=True)


@contextmanager
def disable_pauli_fusion() -> Iterator[None]:
    """Use TensorCircuit's original per-term measurement in this context."""
    token = _auto_pauli_enabled.set(False)
    try:
        yield
    finally:
        _auto_pauli_enabled.reset(token)


def enable() -> Any:
    """Register the Jittor backend with TensorCircuit and TensorNetwork."""
    from tensorcircuit import backends as tc_backends

    from .backend import JittorBackend
    from ._acl import install_acl_operators
    from ._auto_pauli import install
    from ._contraction import install_trace_order
    from ._host_casts import install_host_casts
    from ._mps import install_mps

    register_backend = getattr(tc_backends, "register_backend", None)
    if register_backend is not None:
        register_backend(
            "jittor",
            JittorBackend,
            tensor_modules=_TENSOR_MODULES,
        )
    else:
        _register_legacy_backends(JittorBackend)
        _register_interfaces()
    _register_autoray()
    _register_quantum()
    install_acl_operators()
    install_trace_order()
    install_host_casts()
    install_mps()
    install()
    return JittorBackend


def _register_legacy_backends(backend_cls: Any) -> None:
    """Fallback registration for TensorCircuit releases without ``register_backend``."""
    from tensornetwork.backends import backend_factory as tn_backend_factory
    from tensorcircuit.backends import backend_factory as tc_backend_factory

    for registry in (tc_backend_factory, tn_backend_factory):
        if registry._BACKENDS.get("jittor") is not backend_cls:
            registry._BACKENDS["jittor"] = backend_cls
            registry._INSTANTIATED_BACKENDS.pop("jittor", None)


def _register_interfaces() -> None:
    """Let ``tc.interfaces`` map Jittor tensors to this backend."""
    from tensorcircuit.interfaces import tensortrans

    # Var reports module "jittor" (older cores: "jittor_core"); BatchedVar
    # lives in jittor.vmap. which_backend keys on the top-level module name.
    for module in _TENSOR_MODULES:
        tensortrans.module2backend[module] = "jittor"


def _register_quantum() -> None:
    """Register the host-built Pauli COO path on older TensorCircuit releases."""
    from tensorcircuit import quantum

    from ._quantum import pauli_string_to_coo

    # Recent TensorCircuit uses backend COO/CSR constructors directly. Older
    # releases still dispatch through this table; do not recreate it upstream.
    builders = getattr(quantum, "PauliString2COO_jit", None)
    if builders is not None:
        builders["jittor"] = pauli_string_to_coo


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


__all__ = ["enable", "disable_pauli_fusion", "__version__"]
