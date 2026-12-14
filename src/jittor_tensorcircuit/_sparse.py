"""Sparse tensor conversion and linear operations."""

from typing import Any, Callable, Optional, Tuple

import jittor as jt
import numpy as np
from jittor.sparse import SparseCSR, SparseVar, sparse_array, spmm
from tensorcircuit.backends.abstract_backend import ExtendedBackend
from tensornetwork.backends.abstract_backend import AbstractBackend

from ._quantum import build_pauli_mvp
from ._types import Tensor


def _fixed_pauli_inputs(strings: Any, weights: Any) -> Tuple[np.ndarray, np.ndarray]:
    import tensorcircuit as tc

    for arg in (strings, weights):
        if any(tc.backend.is_tensor(x) for x in tc.backend.tree_flatten(arg)[0]):
            raise TypeError("fixed Pauli sums require host inputs")
    codes = np.asarray(strings)
    if (
        codes.ndim != 2
        or not codes.size
        or codes.dtype.kind not in "iu"
        or np.any((codes < 0) | (codes > 3))
    ):
        raise ValueError("expected a nonempty matrix of Pauli codes 0 through 3")
    coefs = np.ones(len(codes)) if weights is None else np.asarray(weights)
    if coefs.shape != (len(codes),) or coefs.dtype.kind not in "iufc":
        raise ValueError("expected one numeric weight per Pauli string")
    return codes.astype(np.uint8, copy=False), coefs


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
        device = int(jt.flags.device_id) if jt.flags.use_cuda else None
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


class _Sparse(AbstractBackend, ExtendedBackend):
    def pauli_mvp(
        self, strings: Any, weights: Any = None
    ) -> Callable[[Tensor], Tensor]:
        """Build a differentiable, matrix-free H|psi> for fixed real weights."""
        jt.graph_replay_barrier("build Pauli measurements outside capture_step")
        return build_pauli_mvp(*_fixed_pauli_inputs(strings, weights))

    def pauli_expectation(
        self, strings: Any, weights: Any = None
    ) -> Callable[[Tensor], Tensor]:
        """Build a state-vector measurement for fixed, real-weighted Pauli terms.

        Codes are I=0, X=1, Y=2, Z=3 in circuit order. The callable returns
        real(psi† H psi) without normalizing psi and supports higher-order AD.
        """
        apply = self.pauli_mvp(strings, weights)

        def measure(psi: Tensor) -> Tensor:
            product = apply(psi)
            return (jt.conj(psi) * product).real.sum()

        return measure

    def pauli_sum_cache(self) -> PauliSumCache:
        """Create an independent single-entry cache for constant Hamiltonians."""
        return PauliSumCache()

    def sparse_with_values(self, pattern: Tensor, values: Tensor) -> Tensor:
        """Reuse COO/CSR indices with differentiable values in stored entry order."""
        if not self.is_sparse(pattern):
            raise TypeError("expected a COO or CSR pattern")
        values = self.convert_to_tensor(values)
        if tuple(values.shape) != tuple(pattern.values.shape):
            raise ValueError("new values must match the stored values shape")
        if isinstance(pattern, SparseCSR):
            return SparseCSR(
                pattern.crow_indices, pattern.col_indices, values, pattern.shape
            )
        return sparse_array(pattern.indices, values, pattern.shape)

    def sparse_shape(self, tensor: Tensor) -> Tuple[Optional[int], ...]:
        return self.shape_tuple(tensor)

    def coo_sparse_matrix(
        self, indices: Tensor, values: Tensor, shape: Tensor
    ) -> SparseVar:
        indices = self.convert_to_tensor(indices, dtype="int32")
        values = self.convert_to_tensor(values)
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
        return sparse_array(
            indices.transpose((1, 0)), values, jt.NanoVector(sparse_dims)
        )

    def csr_sparse_matrix(
        self, indptr: Tensor, indices: Tensor, values: Tensor, shape: Tensor
    ) -> SparseCSR:
        """Construct native CSR storage, retaining the values' gradient graph."""
        indptr = self.convert_to_tensor(indptr)
        indices = self.convert_to_tensor(indices)
        values = self.convert_to_tensor(values)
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
        return SparseCSR(indptr, indices, values, jt.NanoVector(sparse_dims))

    def csr_sparse_matrix_from_numpy(self, a: Tensor) -> SparseCSR:
        """Import a SciPy CSR matrix through its row pointers and stored values."""
        return self.csr_sparse_matrix(a.indptr, a.indices, a.data, a.shape)

    def sparse_dense_matmul(self, sp_a: Tensor, b: Tensor) -> Tensor:
        if not self.is_sparse(sp_a):
            raise TypeError("`sp_a` must be a Jittor SparseVar")
        if len(b.shape) == 1:
            return spmm(sp_a, b.reshape((-1, 1))).reshape((-1,))
        return spmm(sp_a, b)

    def sparse_csr_from_coo(self, coo: Tensor, strict: bool = False) -> Tensor:
        del strict
        if not isinstance(coo, SparseVar):
            raise TypeError("`coo` must be a Jittor SparseVar")
        return coo.to_csr()

    def to_dense(self, sp_a: Tensor) -> Tensor:
        if not self.is_sparse(sp_a):
            raise TypeError("`sp_a` must be a Jittor SparseVar")
        return sp_a.to_dense()

    def is_sparse(self, a: Tensor) -> bool:
        return isinstance(a, (SparseVar, SparseCSR))
