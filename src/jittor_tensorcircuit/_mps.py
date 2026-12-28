"""Jittor-only fast paths for TensorNetwork and TensorCircuit MPS chains."""

from functools import wraps
from typing import Any, Optional

import jittor as jt
from tensorcircuit import gates
from tensornetwork import Edge, ops as tn_ops

from ._acl import acl_complex_div, acl_matmul, acl_transpose, is_acl_tensors
from ._types import Tensor


def _is_jittor(mps: Any) -> bool:
    return getattr(getattr(mps, "backend", None), "name", None) == "jittor"


class _MPSGate(gates.Gate):  # type: ignore[misc]
    """A factory-created QIR gate needs edges only if inspected as a TN node."""

    def __getattr__(self, name: str) -> Any:
        if name != "_edges":
            raise AttributeError(name)
        self._edges = [Edge(self, i, label) for i, label in enumerate(self._edge_names)]
        return self._edges


def _defer_edges(gate: Any) -> None:
    # MPS applies only gate.tensor. Keeping the unused dangling edges would
    # keep the entire parameter graph alive until a cyclic collection.
    if (
        type(gate) is gates.Gate
        and tn_ops.get_current_collection() is None
        and all(e.is_dangling() for e in gate.edges)
    ):
        gate._edge_names = tuple(e.name for e in gate.edges)
        gate.__class__ = _MPSGate
        del gate._edges


def _absorb_right(rest: Tensor, tensor: Tensor) -> Tensor:
    left, physical, right = tensor.shape
    return acl_matmul(rest, tensor.reshape((left, physical * right))).reshape(
        (rest.shape[0], physical, right)
    )


def _absorb_left(tensor: Tensor, rest: Tensor) -> Tensor:
    left, physical, right = tensor.shape
    return acl_matmul(tensor.reshape((left * physical, right)), rest).reshape(
        (left, physical, rest.shape[1])
    )


def _normalize(tensors: Any, site: int, norm: Tensor) -> None:
    if is_acl_tensors([tensors[site]]):
        tensors[site] = acl_complex_div(tensors[site], norm)
    else:
        tensors[site] /= norm


def _sweep(mps: Any, site: int, normalize: Optional[bool], return_norm: bool) -> Tensor:
    center = mps.center_position
    if center is None:
        raise ValueError(
            "BaseMPS.center_position is `None`, cannot shift `center_position`."
            "Reset `center_position` manually or use `canonicalize`"
        )
    tensors = mps.tensors
    if site >= len(tensors) or site < 0:
        raise ValueError(f"site = {site} not between values 0 < site < N = {len(mps)}")

    direction = 1 if site > center else -1
    for n in range(center, site, direction):
        if direction == 1:
            tensors[n], rest = mps.qr(tensors[n])
            tensors[n + 1] = _absorb_right(rest, tensors[n + 1])
        else:
            rest, tensors[n] = mps.rq(tensors[n])
            tensors[n - 1] = _absorb_left(tensors[n - 1], rest)
        if normalize:
            norm = mps.norm(tensors[n + direction])
            _normalize(tensors, n + direction, norm)

    # Upstream also normalizes a stationary center and returns its original norm.
    if center == site and normalize:
        norm = mps.norm(tensors[site])
        _normalize(tensors, site, norm)
    mps.center_position = site
    if not return_norm:
        return None
    return norm if normalize else mps.norm(tensors[site])


def install_mps() -> None:
    """Install once, preserving the original operations for other backends."""
    from tensorcircuit.mpscircuit import MPSCircuit
    from tensornetwork.matrixproductstates.base_mps import BaseMPS
    from tensornetwork.ncon_interface import ncon

    original_position = BaseMPS.position
    if getattr(original_position, "_jittor_mps", False):
        return
    original_gate = BaseMPS.apply_two_site_gate
    original_circuit_position = MPSCircuit.position
    original_projection = MPSCircuit.proj_with_mps
    original_apply = MPSCircuit.apply_general_gate
    original_pauli = MPSCircuit.expectation_ps

    @wraps(original_apply)
    def apply_general_gate(self: Any, gate: Any, *index: int, **kwargs: Any) -> None:
        if _is_jittor(self._mps):
            # Only built-in named methods create a fresh gate with this factory.
            # Leave explicit apply(gate, ...) and custom factories alone.
            factory = (kwargs.get("ir_dict") or {}).get("gatef")
            name = getattr(factory, "n", None)
            # set_dtype regenerates constant GateF objects, so the class
            # methods may still hold the previous factory for the same gate.
            if type(factory) is gates.GateF or (
                isinstance(name, str) and getattr(gates, name, None) is factory
            ):
                _defer_edges(gate)
        return original_apply(self, gate, *index, **kwargs)

    @wraps(original_pauli)
    def expectation_ps(
        self: Any,
        x: Any = None,
        y: Any = None,
        z: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        if not _is_jittor(self._mps) or args or "ps" in kwargs:
            return original_pauli(self, x, y, z, *args, **kwargs)
        ops = []
        for sites, factory in ((x, gates.x), (y, gates.y), (z, gates.z)):
            if sites is not None:
                for site in sites:
                    gate = factory()
                    _defer_edges(gate)
                    ops.append((gate, [site]))
        return self.expectation(*ops, **kwargs)

    @wraps(original_position)
    def position(
        self: Any,
        site: int,
        normalize: Optional[bool] = True,
        D: Optional[int] = None,
        max_truncation_err: Optional[float] = None,
    ) -> Tensor:
        if not _is_jittor(self) or max_truncation_err is not None:
            return original_position(self, site, normalize, D, max_truncation_err)
        if D is not None:
            # The upstream QR-only sweep still uses tensor /= norm. On ACL
            # use our division when the bond limit cannot trigger an SVD.
            if (
                not normalize
                or not is_acl_tensors(self.tensors)
                or any(t.shape[-1] > D for t in self.tensors[:-1])
            ):
                return original_position(self, site, normalize, D, max_truncation_err)
        return _sweep(self, site, normalize, return_norm=True)

    @wraps(original_circuit_position)
    def circuit_position(self: Any, site: int) -> None:
        if not _is_jittor(self._mps):
            return original_circuit_position(self, site)
        _sweep(self._mps, site, normalize=False, return_norm=False)

    @wraps(original_gate)
    def apply_two_site_gate(
        self: Any,
        gate: Tensor,
        site1: int,
        site2: int,
        max_singular_values: Optional[int] = None,
        max_truncation_err: Optional[float] = None,
        center_position: Optional[int] = None,
        relative: bool = False,
    ) -> Tensor:
        # Leave QR/RQ and all validation errors to the installed TN version.
        if (
            not _is_jittor(self)
            or (max_singular_values is None and max_truncation_err is None)
            or len(gate.shape) != 4
            or not 0 <= site1 < len(self) - 1
            or site2 != site1 + 1
            or center_position not in (None, site1, site2)
            or (
                (max_singular_values or max_truncation_err)
                and self.center_position not in (site1, site2)
            )
        ):
            return original_gate(
                self,
                gate,
                site1,
                site2,
                max_singular_values,
                max_truncation_err,
                center_position,
                relative,
            )
        backend = self.backend
        tensor = ncon(
            [self.tensors[site1], self.tensors[site2], backend.convert_to_tensor(gate)],
            [[-1, 1, 2], [2, 3, -4], [-2, -3, 1, 3]],
            backend=backend,
        )
        u, s, v, tw = backend.svd(
            tensor,
            pivot_axis=2,
            max_singular_values=max_singular_values,
            max_truncation_error=max_truncation_err,
            relative=relative,
        )
        if s.dtype != u.dtype:
            s = s.cast(str(u.dtype))
        if center_position is None:
            center_position = site1
        if center_position == site2:
            v = s.reshape((-1, 1, 1)) * v
        else:
            u = u * s
        self.center_position = (
            center_position if self.center_position in (site1, site2) else None
        )
        self.tensors[site1], self.tensors[site2] = u, v
        return tw

    @wraps(original_projection)
    def proj_with_mps(self: Any, other: Any, conj: bool = True) -> Tensor:
        if not (
            _is_jittor(self._mps)
            and isinstance(other, MPSCircuit)
            and _is_jittor(other._mps)
        ):
            return original_projection(self, other, conj)
        assert other._nqubits == self._nqubits
        bra, ket = other._mps.tensors, self._mps.tensors
        # Keep TensorCircuit's right-to-left order. Slices can have non-unit
        # exterior bonds, and the two chains need not share internal ranks.
        current = ket[-1]
        for n in range(self._nqubits - 1, 0, -1):
            b = bra[n]
            if b.shape[1:] != current.shape[1:] or b.dtype != current.dtype:
                # Preserve einsum broadcasting and shape diagnostics.
                return original_projection(self, other, conj)
            if conj:
                b = jt.conj(b)
            # (l,b,m) (k,b,m) -> (l,k), then (j,a,l) (l,k) -> (j,a,k)
            width = b.shape[1] * b.shape[2]
            env = acl_matmul(
                current.reshape((current.shape[0], width)),
                acl_transpose(b.reshape((b.shape[0], width)), (1, 0)),
            )
            current = _absorb_left(ket[n - 1], env)
        if bra[0].shape != current.shape or bra[0].dtype != current.dtype:
            return original_projection(self, other, conj)
        product = (jt.conj(bra[0]) if conj else bra[0]) * current
        if is_acl_tensors((product,)):
            # The native sum VJP uses Expand on a complex scalar.
            return self._mps.backend.sum(product)
        return jt.sum(product)

    setattr(position, "_jittor_mps", True)
    BaseMPS.position = position
    BaseMPS.apply_two_site_gate = apply_two_site_gate
    MPSCircuit.position = circuit_position
    MPSCircuit.proj_with_mps = proj_with_mps
    MPSCircuit.apply_general_gate = apply_general_gate
    MPSCircuit.expectation_ps = expectation_ps
