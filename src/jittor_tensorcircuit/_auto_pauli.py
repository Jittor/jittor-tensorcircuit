"""Combine lazy scalar Pauli expressions on one cached Circuit state."""

from functools import wraps
from typing import Any, Optional, Sequence
from weakref import ref

import jittor as jt
import numpy as np

from . import _auto_pauli_enabled as _enabled
from ._native_vmap import is_native_vmap_active
from ._quantum import PauliSum


def _codes(n: int, ps: Any, *xyz: Any) -> Optional[tuple]:
    row = [0] * n
    for code, sites in enumerate((ps,) if ps is not None else xyz, 1):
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
                row[pos] = i
            elif 0 <= i < n and not row[i]:
                row[i] = code
            else:
                return None
    return tuple(row)


def _version(x: Any) -> tuple:
    return (x.id, x._autograd_version(), x.is_stop_grad())


def _remember(result: Any, node: Any, rows: tuple, weights: tuple) -> Any:
    # Saving a scalar after inference must not pin an entire state vector.
    result._terms = ref(node), rows, weights
    result._stamp = _version(result), _version(node.tensor), jt.flags.no_grad
    return result


def _tag(value: Any, node: Any, rows: tuple, weights: tuple) -> Any:
    # Like Jittor Parameter, keep a real Var with ordinary dispatch for every
    # operation we do not specialize. clone preserves the backward edge.
    token = jt.core._set_tensor_frontend_type(_Measurement)
    try:
        result = jt.Var.clone(value)
    finally:
        jt.core._reset_tensor_frontend_type(token)
    return _remember(result, node, rows, weights)


def _coefficients(weights: Sequence[Any], dtype: Any) -> Any:
    return jt.stack(
        [
            w.cast(dtype) if isinstance(w, jt.Var) else jt.array(w, dtype=dtype)
            for w in weights
        ]
    )


def _measure(node: Any, rows: tuple, weights: tuple, dtype: Any) -> Any:
    dynamic = any(isinstance(w, jt.Var) for w in weights)
    # Each graph owns its constants. Sharing Jittor buffers between eager
    # execution and CUDA capture can block graph pool creation.
    plan = PauliSum(np.asarray(rows, np.uint8), None if dynamic else weights)
    if dynamic:
        value = plan.measure(node.tensor, _coefficients(weights, dtype))
    else:
        value = plan.measure(node.tensor)
    return _tag(value.cast(dtype), node, rows, weights)


class _Measurement(jt.Var):  # type: ignore[misc]
    __slots__ = ()
    _frontend_result_type = jt.Var

    def _live_terms(self) -> Optional[tuple]:
        if not _enabled.get() or not hasattr(self, "_terms"):
            return None
        owner, rows, weights = self._terms
        node = owner()
        if node is None or self._stamp != (
            _version(self),
            _version(node.tensor),
            jt.flags.no_grad,
        ):
            return None
        return node, rows, weights

    def _combine(self, other: Any, subtract: bool) -> Any:
        left = self._live_terms()
        right = other._live_terms() if isinstance(other, _Measurement) else None
        if left and right:
            node, rows, weights = left
            rhs, more, coeff = right
            if node is rhs and self.dtype == other.dtype:
                if subtract:
                    coeff = tuple(-w for w in coeff)
                return _measure(node, rows + more, weights + coeff, self.dtype)
        return super().__sub__(other) if subtract else super().__add__(other)

    def __add__(self, other: Any) -> Any:
        return self._combine(other, False)

    def __sub__(self, other: Any) -> Any:
        return self._combine(other, True)

    def __radd__(self, other: Any) -> Any:
        if type(other) in (float, int) and other == 0 and (terms := self._live_terms()):
            return _tag(self, *terms)
        return super().__radd__(other)

    def __rsub__(self, other: Any) -> Any:
        if type(other) in (float, int) and other == 0 and self._live_terms():
            return -self
        return super().__rsub__(other)

    def _accumulate(self, other: Any, subtract: bool) -> Any:
        if isinstance(other, _Measurement):
            result = self._combine(other, subtract)
            if isinstance(result, _Measurement) and (terms := result._live_terms()):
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
        value = super().real
        terms = self._live_terms()
        if not terms or self.dtype == value.dtype:
            return value
        # Each Pauli moment is real, so projection distributes over the sum.
        node, rows, weights = terms
        return _tag(
            value,
            node,
            rows,
            tuple(
                w if isinstance(w, jt.Var) and "complex" not in str(w.dtype) else w.real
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
        elif not isinstance(other, (float, int, complex, np.number)) or not np.isfinite(
            other
        ):
            return value
        node, rows, weights = terms
        return _tag(value, node, rows, tuple(w * other for w in weights))

    __rmul__ = __mul__

    def __neg__(self) -> Any:
        return self * -1


def stack_measurements(items: Sequence[Any]) -> Any:
    """Fuse a vector of single terms without reducing or reordering them."""
    rows: list[tuple] = []
    weights: list[Any] = []
    node = None
    for item in items:
        terms = item._live_terms() if isinstance(item, _Measurement) else None
        if not terms or len(terms[1]) != 1 or item.dtype != items[0].dtype:
            return None
        if node is None:
            node = terms[0]
        elif node is not terms[0]:
            return None
        rows.append(terms[1][0])
        weights.append(terms[2][0])
    if node is None:
        return None
    plan = PauliSum(np.asarray(rows, np.uint8), None)
    dtype = items[0].dtype
    result = plan.moments(node.tensor).cast(dtype)
    if all(not isinstance(w, jt.Var) and w == 1 for w in weights):
        return result
    return result * _coefficients(weights, dtype)


def install() -> None:
    import tensorcircuit as tc

    original = tc.Circuit.expectation_ps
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
            type(self) is tc.Circuit
            and tc.backend.name == "jittor"
            and _enabled.get()
            and reuse is True
            and noise_conf is None
            and status is None
            and not kws
            and self._d == 2
            and 0 < self._nqubits <= 30
            and not is_native_vmap_active()
        ):
            row = _codes(self._nqubits, ps, x, y, z)
            if row is not None:
                if getattr(self, "state_tensor", None) is None:
                    self._copy_state_tensor()
                state = self.state_tensor.tensor
                if (
                    type(state) is jt.Var
                    and tuple(state.shape) == (2,) * len(row)
                    and str(state.dtype) in ("complex64", "complex128")
                ):
                    return _measure(self.state_tensor, (row,), (1,), state.dtype)
        return original(self, x, y, z, ps, reuse, noise_conf, nmc, status, **kws)

    setattr(expectation_ps, "_jittor_pauli", True)
    tc.Circuit.expectation_ps = expectation_ps
