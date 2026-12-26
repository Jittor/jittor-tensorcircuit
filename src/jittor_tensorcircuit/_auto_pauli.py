"""Combine lazy scalar Pauli expressions on one cached Circuit state."""

from functools import wraps
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple
from weakref import ref

import jittor as jt
import numpy as np

from . import _auto_pauli_enabled as _enabled
from ._acl import acl_device, acl_sequence
from ._native_vmap import align_batched, is_batched_var, unwrap_batched, wrap_batched
from ._types import JITTOR_TENSOR_TYPES
from ._quantum import PauliSum

_Packed = Tuple[Tuple[int, int, int], ...]
_Terms = Tuple[Any, int, str, _Packed, tuple]


def _encode_term(n: int, ps: Any, *xyz: Any) -> Optional[Tuple[int, int, int]]:
    flip = sign = y_count = used_mask = 0
    for axis, sites in enumerate((ps,) if ps is not None else xyz, 1):
        if sites is None:
            continue
        if not isinstance(sites, (tuple, list, range, np.ndarray)) or (
            isinstance(sites, np.ndarray) and sites.ndim != 1
        ):
            return None
        for pos, i in enumerate(sites):
            if not isinstance(i, (int, np.integer)) or isinstance(i, bool):
                return None
            i = int(i)
            if ps is not None:
                if pos >= n or not 0 <= i <= 3:
                    return None
                site, code = pos, i
            else:
                if not 0 <= i < n:
                    return None
                site, code = i, axis
            bit = 1 << (n - 1 - site)
            if ps is None:
                if used_mask & bit:
                    return None
                used_mask |= bit
            if code == 1:
                flip |= bit
            elif code == 2:
                flip |= bit
                sign |= bit
                y_count += 1
            elif code == 3:
                sign |= bit
    return flip, sign, y_count & 3


def _version(x: Any) -> tuple:
    if is_batched_var(x):
        physical, levels = unwrap_batched(x)
        return _version(physical), levels
    return (x.id, x._autograd_version(), x.is_stop_grad())


def _remember(
    result: Any, node: Any, n: int, kind: str, packed: _Packed, weights: tuple
) -> Any:
    # Saving a scalar after inference must not pin an entire state vector.
    result._terms = ref(node), n, kind, packed, weights
    result._stamp = _version(result), _version(node.tensor), jt.flags.no_grad
    return result


def _tag(
    value: Any, node: Any, n: int, kind: str, packed: _Packed, weights: tuple
) -> Any:
    if is_batched_var(value):
        result = _BatchedMeasurement(value.value, value.level)
        return _remember(result, node, n, kind, packed, weights)
    # Like Jittor Parameter, keep a real Var with ordinary dispatch for every
    # operation we do not specialize. clone preserves the backward edge.
    token = jt.core._set_tensor_frontend_type(_Measurement)
    try:
        result = jt.Var.clone(value)
    finally:
        jt.core._reset_tensor_frontend_type(token)
    return _remember(result, node, n, kind, packed, weights)


def _tag_cast(
    value: Any,
    dtype: Any,
    node: Any,
    n: int,
    kind: str,
    packed: _Packed,
    weights: tuple,
) -> Any:
    if is_batched_var(value):
        return _tag(
            value if value.dtype == dtype else value.cast(dtype),
            node,
            n,
            kind,
            packed,
            weights,
        )
    # Only a dtype change guarantees a fresh handle for measurement metadata.
    if value.dtype == dtype:
        return _tag(value, node, n, kind, packed, weights)
    token = jt.core._set_tensor_frontend_type(_Measurement)
    try:
        result = value.cast(dtype)
    finally:
        jt.core._reset_tensor_frontend_type(token)
    return _remember(result, node, n, kind, packed, weights)


def _coefficients(weights: Sequence[Any], dtype: Any) -> Any:
    values = [
        (
            w.cast(dtype)
            if isinstance(w, JITTOR_TENSOR_TYPES)
            else jt.array(w, dtype=dtype)
        )
        for w in weights
    ]
    if any(is_batched_var(w) for w in values):
        tensors, levels, _ = align_batched(*values)
        return wrap_batched(acl_sequence(jt.stack, list(tensors), -1), levels)
    return acl_sequence(jt.stack, values, 0)


def _measure(
    node: Any, n: int, kind: str, packed: _Packed, weights: tuple, dtype: Any
) -> Any:
    dynamic = any(isinstance(w, JITTOR_TENSOR_TYPES) for w in weights)
    if not dynamic and str(dtype) in ("complex64", "float32") and len(weights) > 1:
        # Small terms can disappear in H|psi> before large contributions cancel.
        nonzero = [abs(w) for w in weights if w != 0]
        if nonzero and max(nonzero) > 1024.0 * min(nonzero):
            dynamic = True
    # Each graph owns its constants. Sharing Jittor buffers between eager
    # execution and CUDA capture can block graph pool creation.
    if dynamic:
        plan = PauliSum._from_packed(n, packed, None, need_phases=True)
        coefficients = _coefficients(
            weights, node.tensor.dtype if kind == "dm" else dtype
        )
    else:
        need_phases = any(w.imag != 0 for w in weights)
        plan = PauliSum._from_packed(
            n,
            packed,
            weights,
            need_phases=need_phases,
            coeff_dtype=str(node.tensor.dtype),
        )
        coefficients = None
    if kind == "dm":
        value = plan.measure_dm(
            node.tensor, coefficients, real_only="complex" not in str(dtype)
        )
    else:
        value = plan.measure(node.tensor, coefficients)
    return _tag_cast(value, dtype, node, n, kind, packed, weights)


# The mixin calls native operators through super() on either tensor class.
if TYPE_CHECKING:
    from jittor import Var as _TensorBase
else:
    _TensorBase = object


class _MeasurementOps(_TensorBase):
    __slots__ = ()

    def _live_terms(self) -> Optional[_Terms]:
        if not _enabled.get() or not hasattr(self, "_terms"):
            return None
        owner, n, kind, packed, weights = self._terms
        node = owner()
        if node is None or self._stamp != (
            _version(self),
            _version(node.tensor),
            jt.flags.no_grad,
        ):
            return None
        return node, n, kind, packed, weights

    def _combine(self, other: Any, subtract: bool) -> Any:
        left = self._live_terms()
        right = other._live_terms() if isinstance(other, _MeasurementOps) else None
        if left and right:
            node, n, kind, packed, weights = left
            rhs, rhs_n, rhs_kind, more, coeff = right
            if (
                node is rhs
                and n == rhs_n
                and kind == rhs_kind
                and self.dtype == other.dtype
                and type(self) is type(other)
                and (
                    not is_batched_var(self)
                    or unwrap_batched(self)[1] == unwrap_batched(other)[1]
                )
            ):
                if subtract:
                    coeff = tuple(-w for w in coeff)
                return _measure(
                    node, n, kind, packed + more, weights + coeff, self.dtype
                )
        return super().__sub__(other) if subtract else super().__add__(other)

    def __add__(self, other: Any) -> Any:
        return self._combine(other, False)

    def __sub__(self, other: Any) -> Any:
        return self._combine(other, True)

    def _neutral_zero(self, other: Any) -> bool:
        return (
            type(other) in (float, int, complex)
            and other == 0
            and (not isinstance(other, complex) or "complex" in str(self.dtype))
        )

    def __radd__(self, other: Any) -> Any:
        if self._neutral_zero(other) and (terms := self._live_terms()):
            return _tag(self, *terms)
        return super().__radd__(other)

    def __rsub__(self, other: Any) -> Any:
        if self._neutral_zero(other) and self._live_terms():
            return -self
        return super().__rsub__(other)

    def _accumulate(self, other: Any, subtract: bool) -> Any:
        if is_batched_var(self):
            # Native wrappers do not have Var.assign; += rebinds the wrapper.
            return self._combine(other, subtract)
        if isinstance(other, _MeasurementOps):
            result = self._combine(other, subtract)
            if isinstance(result, _MeasurementOps) and (terms := result._live_terms()):
                # Jittor += mutates the existing handle, including its aliases.
                self.assign(result)
                return _remember(self, *terms)
        return super().__isub__(other) if subtract else super().__iadd__(other)

    def __iadd__(self, other: Any) -> Any:
        return self._accumulate(other, False)

    def __isub__(self, other: Any) -> Any:
        return self._accumulate(other, True)

    @property
    def real(self) -> Any:
        terms = self._live_terms()
        if not terms or "complex" not in str(self.dtype):
            return super().real
        node, n, kind, packed, weights = terms
        if kind == "dm":
            # Project inside the reduction, after applying complex weights.
            dtype = "float32" if str(self.dtype) == "complex64" else "float64"
            return _measure(*terms, dtype)
        # State-vector moments are real, so only real weights contribute.
        # Restore placement before tagging the new scalar. A device copy
        # afterwards would drop the frontend subclass and its fusion terms.
        return _tag(
            acl_device(super().real),
            node,
            n,
            kind,
            packed,
            tuple(
                (
                    w
                    if isinstance(w, JITTOR_TENSOR_TYPES)
                    and "complex" not in str(w.dtype)
                    else w.real
                )
                for w in weights
            ),
        )

    def __mul__(self, other: Any) -> Any:
        value = super().__mul__(other)
        terms = self._live_terms()
        if not terms or value.dtype != self.dtype:
            return value
        if type(other) is jt.Var and not other.shape:
            other = other.clone()
        elif is_batched_var(other) and not other.shape and is_batched_var(self):
            physical, levels = unwrap_batched(other)
            if levels != unwrap_batched(self)[1]:
                return value
            other = wrap_batched(physical.clone(), levels)
        elif not isinstance(other, (float, int, complex, np.number)) or not np.isfinite(
            other
        ):
            return value
        node, n, kind, packed, weights = terms
        return _tag(value, node, n, kind, packed, tuple(w * other for w in weights))

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> Any:
        value = super().__truediv__(other)
        if (
            (terms := self._live_terms())
            and value.dtype == self.dtype
            and isinstance(other, (float, int, complex, np.number))
            and not isinstance(other, bool)
            and np.isfinite(other)
            and other != 0
        ):
            node, n, kind, packed, weights = terms
            # A real tensor coefficient need not support the same scalar
            # promotion as the complex measurement. Keep the native quotient.
            if isinstance(other, (complex, np.number)) and any(
                isinstance(w, JITTOR_TENSOR_TYPES) for w in weights
            ):
                return value
            return _tag(value, node, n, kind, packed, tuple(w / other for w in weights))
        return value

    def __neg__(self) -> Any:
        value = super().__neg__()
        if terms := self._live_terms():
            node, n, kind, packed, weights = terms
            return _tag(value, node, n, kind, packed, tuple(-w for w in weights))
        return value


class _Measurement(_MeasurementOps, jt.Var):  # type: ignore[misc]
    __slots__ = ()
    _frontend_result_type = jt.Var


try:
    from jittor.vmap import BatchedVar
except ImportError:
    pass
else:

    class _BatchedMeasurement(_MeasurementOps, BatchedVar):  # type: ignore[misc]
        __slots__ = ("_terms", "_stamp")


def stack_measurements(items: Sequence[Any]) -> Any:
    """Fuse a vector of single terms without reducing or reordering them."""
    packed: list[Tuple[int, int, int]] = []
    weights: list[Any] = []
    node = None
    n = 0
    kind = ""
    levels: Tuple[int, ...] = ()
    for item in items:
        terms = item._live_terms() if isinstance(item, _MeasurementOps) else None
        if not terms or len(terms[3]) != 1 or item.dtype != items[0].dtype:
            return None
        owner, qubits, mode, term, coeff = terms
        if node is None:
            node, n, kind = owner, qubits, mode
            levels = unwrap_batched(item)[1]
        elif (
            node is not owner
            or n != qubits
            or kind != mode
            or levels != unwrap_batched(item)[1]
        ):
            return None
        packed.append(term[0])
        weights.append(coeff[0])
    if node is None:
        return None
    plan = PauliSum._from_packed(n, packed, None, need_phases=True)
    dtype = items[0].dtype
    if kind == "dm":
        result = plan.moments_dm(node.tensor)
        if not all(not isinstance(w, JITTOR_TENSOR_TYPES) and w == 1 for w in weights):
            result = result * _coefficients(weights, result.dtype)
        return result if dtype == result.dtype else result.real
    result = plan.moments(node.tensor).cast(dtype)
    if all(not isinstance(w, JITTOR_TENSOR_TYPES) and w == 1 for w in weights):
        return result
    return result * _coefficients(weights, dtype)


def install() -> None:
    import tensorcircuit as tc

    _install(tc, tc.Circuit, "sv")
    _install(tc, tc.DMCircuit, "dm")


def _install(tc: Any, cls: Any, kind: str) -> None:
    original = cls.expectation_ps
    if getattr(original, "_jittor_pauli", False):
        return

    @wraps(original)
    def expectation_ps(
        self: Any,
        x: Any = None,
        y: Any = None,
        z: Any = None,
        ps: Any = None,
        reuse: bool = True,
        noise_conf: Any = None,
        nmc: int = 1000,
        status: Any = None,
        **kws: Any,
    ) -> Any:
        if (
            type(self) is cls
            and tc.backend.name == "jittor"
            and _enabled.get()
            and reuse is True
            and noise_conf is None
            and status is None
            and not kws
            and self._d == 2
            and 0 < self._nqubits <= (15 if kind == "dm" else 30)
        ):
            n = self._nqubits
            term = _encode_term(n, ps, x, y, z)
            if term is not None:
                if getattr(self, "state_tensor", None) is None:
                    self._copy_state_tensor()
                state = self.state_tensor.tensor
                if (
                    type(unwrap_batched(state)[0]) is jt.Var
                    and tuple(state.shape) == (2,) * (2 * n if kind == "dm" else n)
                    and str(state.dtype) in ("complex64", "complex128")
                ):
                    return _measure(
                        self.state_tensor, n, kind, (term,), (1,), state.dtype
                    )
        return original(self, x, y, z, ps, reuse, noise_conf, nmc, status, **kws)

    setattr(expectation_ps, "_jittor_pauli", True)
    cls.expectation_ps = expectation_ps
