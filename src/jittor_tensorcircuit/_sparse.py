"""Sparse tensor conversion and linear operations."""

from typing import Optional, Tuple

import jittor as jt
from jittor.sparse import SparseCSR, SparseVar, sparse_array, spmm
from tensorcircuit.backends.abstract_backend import ExtendedBackend
from tensornetwork.backends.abstract_backend import AbstractBackend

from ._types import Tensor


class _Sparse(AbstractBackend, ExtendedBackend):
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
