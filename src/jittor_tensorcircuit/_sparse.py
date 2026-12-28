"""Sparse tensor conversion and linear operations."""

from dataclasses import dataclass
from math import prod
from typing import Any, Callable, Optional, Tuple, Union

import jittor as jt
import numpy as np
from jittor.sparse import SparseCSR, SparseVar, sparse_array, spmm
from tensorcircuit.backends.abstract_backend import ExtendedBackend
from tensornetwork.backends.abstract_backend import AbstractBackend

from ._acl import acl_cpu, is_acl_active, is_acl_tensors
from ._native_vmap import align_batched, is_batched_var, unwrap_batched, wrap_batched
from ._quantum import PauliSum
from ._types import JITTOR_TENSOR_TYPES, Tensor


def _pauli_codes(strings: Any) -> np.ndarray:
    import tensorcircuit as tc

    if any(tc.backend.is_tensor(x) for x in tc.backend.tree_flatten(strings)[0]):
        raise TypeError("Pauli strings require host inputs")
    codes = np.asarray(strings)
    if (
        codes.ndim != 2
        or not codes.size
        or codes.dtype.kind not in "iu"
        or np.any((codes < 0) | (codes > 3))
    ):
        raise ValueError("expected a nonempty matrix of Pauli codes 0 through 3")
    return codes.astype(np.uint8, copy=False)


def _fixed_pauli_inputs(strings: Any, weights: Any) -> Tuple[np.ndarray, np.ndarray]:
    import tensorcircuit as tc

    codes = _pauli_codes(strings)
    if any(tc.backend.is_tensor(x) for x in tc.backend.tree_flatten(weights)[0]):
        raise TypeError("fixed Pauli sums require host inputs")
    coefs = np.ones(len(codes)) if weights is None else np.asarray(weights)
    if coefs.shape != (len(codes),) or coefs.dtype.kind not in "iufc":
        raise ValueError("expected one numeric weight per Pauli string")
    return codes, coefs


def _pauli_plan(strings: Any, weights: Any) -> PauliSum:
    import tensorcircuit as tc

    jt.graph_replay_barrier("build Pauli measurements outside capture_step")
    # Never let np.asarray silently detach tensors nested in Python containers.
    if not isinstance(weights, JITTOR_TENSOR_TYPES) and any(
        tc.backend.is_tensor(x) for x in tc.backend.tree_flatten(weights)[0]
    ):
        raise TypeError("use host weights or stack tensor weights into one Jittor Var")
    return PauliSum(_pauli_codes(strings), weights)


class PauliSumCache:
    """One caller-owned, read-only Pauli sum. Build outside a recorded step."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        """Release the cache's reference. Existing users keep their matrix."""
        self._key: Any = None
        self._matrix: Any = None

    def get(self, strings: Any, weights: Any = None, *, format: str = "coo") -> Tensor:
        """Reuse a fixed host specification on the current device and dtype."""
        import tensorcircuit as tc

        if tc.backend.name != "jittor":
            raise RuntimeError("PauliSumCache requires the active Jittor backend")
        if format not in ("coo", "csr"):
            raise ValueError("format must be 'coo' or 'csr'")
        jt.graph_replay_barrier("build cached Pauli sums outside capture_step")
        codes, coefs = _fixed_pauli_inputs(strings, weights)
        dtype = tc.cons.dtypestr
        coefs = coefs.astype(dtype, copy=False)
        device = (
            ("acl" if is_acl_active() else "cuda", int(jt.flags.device_id))
            if jt.flags.use_cuda
            else None
        )
        key = (format, dtype, device, codes.shape, codes.tobytes(), coefs.tobytes())
        if key != self._key:
            # Drop a potentially large operator before constructing its replacement.
            self.clear()
            build = (
                tc.quantum.PauliStringSum2COO
                if format == "coo"
                else tc.quantum.PauliStringSum2CSR
            )
            with jt.no_grad():
                self._matrix = build(codes, coefs)
            self._key = key
        return self._matrix


@dataclass(frozen=True)
class _BatchedSparse:
    """Shared matrix structure with physical values of shape (*batch, nnz)."""

    pattern: Union[SparseVar, SparseCSR]
    values: jt.Var
    levels: Tuple[int, ...]

    @property
    def shape(self) -> Tuple[int, int]:
        return int(self.pattern.shape[0]), int(self.pattern.shape[1])

    @property
    def indices(self) -> jt.Var:
        if isinstance(self.pattern, SparseCSR):
            return self.pattern.to_coo().indices
        return self.pattern.indices

    def coalesce(self) -> "_BatchedSparse":
        """Sum duplicate values in the shared row-major COO ordering."""
        if not isinstance(self.pattern, SparseVar):
            raise TypeError("coalesce requires a COO pattern")
        nnz = int(self.values.shape[-1])
        if not nnz:
            return self
        # Use nonzero markers so the pattern is independent of all weights.
        indices = self.indices
        markers = jt.ones((nnz,), dtype="float32")
        unique = sparse_array(indices, markers, self.pattern.shape).coalesce()

        def keys(coords: jt.Var) -> jt.Var:
            return coords[0].int64() * self.shape[1] + coords[1].int64()

        destinations = jt.searchsorted(keys(unique.indices), keys(indices))
        batch = tuple(self.values.shape)[:-1]
        count = int(unique.values.shape[0])
        merged = self.values.reshape((prod(batch), nnz)).reindex_reduce(
            "add", [prod(batch), count], ["i0", "@e0(i1)"], extras=[destinations]
        )
        return _BatchedSparse(unique, merged.reshape(batch + (count,)), self.levels)

    def to_dense(self) -> Tensor:
        batch = tuple(self.values.shape)[:-1]
        total = prod(batch)
        dense = self.values.reshape((total, self.values.shape[-1])).reindex_reduce(
            "add",
            [total, *self.shape],
            ["i0", "@e0(0, i1)", "@e0(1, i1)"],
            extras=[self.indices],
        )
        return wrap_batched(dense.reshape(batch + self.shape), self.levels)

    def matmul(self, b: Tensor) -> Tensor:
        (values, rhs), levels, batch = align_batched(
            wrap_batched(self.values, self.levels), b
        )
        total = prod(batch)
        rows, cols = self.shape
        width = 1 if len(b.shape) == 1 else int(b.shape[1])
        nnz = int(values.shape[-1])
        indices = self.indices
        gathered = rhs.reshape((total, cols, width)).reindex(
            [total, nnz, width], ["i0", "@e0(1, i1)", "i2"], extras=[indices]
        )
        scaled = gathered * values.reshape((total, nnz, 1))
        result = scaled.reindex_reduce(
            "add",
            [total, rows, width],
            ["i0", "@e0(0, i1)", "i2"],
            extras=[indices],
        )
        output_shape = batch + (rows,) + tuple(b.shape)[1:]
        return wrap_batched(result.reshape(output_shape), levels)


def _shared_spmm(matrix: Tensor, b: Tensor) -> Tensor:
    """Pack all right-hand sides as columns of one differentiable spmm."""
    rhs, levels = unwrap_batched(b)
    batch = tuple(rhs.shape)[: len(levels)]
    rows, cols = matrix.shape
    width = 1 if len(b.shape) == 1 else int(b.shape[1])
    total = prod(batch)
    packed = rhs.reshape((total, cols, width)).transpose((1, 0, 2))
    result = spmm(matrix, packed.reshape((cols, total * width)))
    result = result.reshape((rows, total, width)).transpose((1, 0, 2))
    output_shape = batch + (rows,) + tuple(b.shape)[1:]
    return wrap_batched(result.reshape(output_shape), levels)


class _ACLCOO(SparseVar):
    """Keep coalescing and its complex index-select adjoint in one scope."""

    def coalesce(self) -> SparseVar:
        shape = self.shape

        def merge(indices: Tensor, values: Tensor) -> Tuple[Tensor, Tensor]:
            result = sparse_array(indices, values, shape).coalesce()
            return result.indices, result.values

        coords, entries = acl_cpu(merge, self.indices, self.values)
        return _ACLCOO(coords, entries, shape)

    def to_csr(self) -> SparseCSR:
        shape = self.shape

        def convert(indices: Tensor, values: Tensor) -> Tuple[Tensor, ...]:
            result = sparse_array(indices, values, shape).to_csr()
            return result.crow_indices, result.col_indices, result.values

        rows, cols, entries = acl_cpu(convert, self.indices, self.values)
        return SparseCSR(rows, cols, entries, shape)


def _acl_sparse(matrix: Tensor, *rhs: Tensor) -> Tensor:
    """Scope reindex/reindex_reduce together, without densifying a product."""
    shape = matrix.shape
    csr = isinstance(matrix, SparseCSR)
    indices = (matrix.crow_indices, matrix.col_indices) if csr else (matrix.indices,)

    def run(*args: Tensor) -> Tensor:
        a = (
            SparseCSR(args[0], args[1], args[2], shape)
            if csr
            else sparse_array(args[0], args[1], shape)
        )
        if not rhs:
            return a.to_dense()
        b = args[-1]
        if len(b.shape) == 1:
            return spmm(a, b.reshape((b.shape[0], 1))).reshape((shape[0],))
        return spmm(a, b)

    return acl_cpu(run, *indices, matrix.values, *rhs)


class _Sparse(AbstractBackend, ExtendedBackend):
    def pauli_mvp(self, strings: Any, weights: Any = None) -> Callable[..., Tensor]:
        """Build a matrix-free product apply(psi, weights=None) for fixed Pauli codes."""
        return _pauli_plan(strings, weights).apply

    def pauli_expectation(
        self, strings: Any, weights: Any = None
    ) -> Callable[..., Tensor]:
        """Build measure(psi, weights=None) for I=0, X=1, Y=2, Z=3 in circuit order.

        Tensor weights override the defaults and can be differentiated. Leading
        dimensions index independent sums. Complex weights yield complex results.
        No normalization is applied.
        """
        return _pauli_plan(strings, weights).measure

    def pauli_sum_cache(self) -> PauliSumCache:
        """Create an independent single-entry cache for constant Hamiltonians."""
        return PauliSumCache()

    def sparse_with_values(self, pattern: Tensor, values: Tensor) -> Tensor:
        """Reuse COO/CSR indices with differentiable values in stored entry order."""
        if not self.is_sparse(pattern):
            raise TypeError("expected a COO or CSR pattern")
        if isinstance(pattern, _BatchedSparse):
            pattern = pattern.pattern
        values = self.convert_to_tensor(values)
        if tuple(values.shape) != tuple(pattern.values.shape):
            raise ValueError("new values must match the stored values shape")
        if is_batched_var(values):
            return _BatchedSparse(pattern, *unwrap_batched(values))
        if isinstance(pattern, SparseCSR):
            return SparseCSR(
                pattern.crow_indices, pattern.col_indices, values, pattern.shape
            )
        return sparse_array(pattern.indices, values, pattern.shape)

    def sparse_shape(self, tensor: Tensor) -> Tuple[Optional[int], ...]:
        return self.shape_tuple(tensor)

    def coo_sparse_matrix(
        self, indices: Tensor, values: Tensor, shape: Tensor
    ) -> Union[SparseVar, _BatchedSparse]:
        indices = self.convert_to_tensor(indices, dtype="int32")
        values = self.convert_to_tensor(values)
        if is_batched_var(indices) or is_batched_var(shape):
            raise NotImplementedError(
                "native vmap requires shared COO indices and shape"
            )
        if isinstance(shape, jt.Var):
            sparse_dims = tuple(int(i) for i in self.numpy(shape).tolist())
        else:
            sparse_dims = tuple(int(i) for i in shape)
        if len(sparse_dims) != 2:
            raise NotImplementedError(
                "JittorBackend currently exposes rank-2 COO matrices only."
            )
        if len(indices.shape) != 2 or indices.shape[1] != 2:
            raise ValueError("COO indices must have shape (nonzero_count, 2)")
        coords = indices.transpose((1, 0))
        dims = jt.NanoVector(sparse_dims)
        if is_batched_var(values):
            if tuple(values.shape) != (indices.shape[0],):
                raise ValueError("COO requires one value per coordinate")
            pattern = sparse_array(coords, jt.ones(values.shape), dims)
            return _BatchedSparse(pattern, *unwrap_batched(values))
        if is_acl_tensors((coords, values)):
            return _ACLCOO(coords, values, dims)
        return sparse_array(coords, values, dims)

    def csr_sparse_matrix(
        self, indptr: Tensor, indices: Tensor, values: Tensor, shape: Tensor
    ) -> Union[SparseCSR, _BatchedSparse]:
        """Construct native CSR storage, retaining the values' gradient graph."""
        indptr = self.convert_to_tensor(indptr)
        indices = self.convert_to_tensor(indices)
        values = self.convert_to_tensor(values)
        if any(is_batched_var(x) for x in (indptr, indices, shape)):
            raise NotImplementedError(
                "native vmap requires shared CSR indices and shape"
            )
        if isinstance(shape, jt.Var):
            sparse_dims = tuple(int(i) for i in self.numpy(shape).tolist())
        else:
            sparse_dims = tuple(int(i) for i in shape)
        if len(sparse_dims) != 2:
            raise NotImplementedError(
                "JittorBackend currently exposes rank-2 CSR matrices only."
            )
        if any(size < 0 for size in sparse_dims):
            raise ValueError("CSR dimensions must be nonnegative")
        if any(len(array.shape) != 1 for array in (indptr, indices, values)):
            raise ValueError("CSR indptr, indices and values must be rank-1 tensors")
        if any(
            self.dtype(array) not in ("int32", "int64") for array in (indptr, indices)
        ):
            raise TypeError("CSR indptr and indices must have int32 or int64 dtype")
        dims = jt.NanoVector(sparse_dims)
        if is_batched_var(values):
            pattern = SparseCSR(indptr, indices, jt.ones(values.shape), dims)
            return _BatchedSparse(pattern, *unwrap_batched(values))
        return SparseCSR(indptr, indices, values, dims)

    def csr_sparse_matrix_from_numpy(self, a: Tensor) -> SparseCSR:
        """Import a SciPy CSR matrix through its row pointers and stored values."""
        return self.csr_sparse_matrix(a.indptr, a.indices, a.data, a.shape)

    def sparse_dense_matmul(self, sp_a: Tensor, b: Tensor) -> Tensor:
        if not self.is_sparse(sp_a):
            raise TypeError("`sp_a` must be a Jittor SparseVar")
        if isinstance(sp_a, _BatchedSparse) or is_batched_var(b):
            if len(b.shape) not in (1, 2) or b.shape[0] != sp_a.shape[1]:
                raise ValueError("expected a compatible vector or matrix for spmm")
            if isinstance(sp_a, _BatchedSparse):
                return sp_a.matmul(b)
            return _shared_spmm(sp_a, b)
        if is_acl_tensors((sp_a.values, b)):
            return _acl_sparse(sp_a, b)
        if len(b.shape) == 1:
            return spmm(sp_a, b.reshape((-1, 1))).reshape((-1,))
        return spmm(sp_a, b)

    def sparse_csr_from_coo(self, coo: Tensor, strict: bool = False) -> Tensor:
        del strict
        if isinstance(coo, _BatchedSparse):
            merged = coo.coalesce()
            return _BatchedSparse(merged.pattern.to_csr(), merged.values, merged.levels)
        if not isinstance(coo, SparseVar):
            raise TypeError("`coo` must be a Jittor SparseVar")
        return coo.to_csr()

    def to_dense(self, sp_a: Tensor) -> Tensor:
        if not self.is_sparse(sp_a):
            raise TypeError("`sp_a` must be a Jittor SparseVar")
        if not isinstance(sp_a, _BatchedSparse) and is_acl_tensors((sp_a.values,)):
            return _acl_sparse(sp_a)
        return sp_a.to_dense()

    def is_sparse(self, a: Tensor) -> bool:
        return isinstance(a, (SparseVar, SparseCSR, _BatchedSparse))
