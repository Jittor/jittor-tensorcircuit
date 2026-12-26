"""Tensor contraction and CUDA tensordot planning."""

from functools import lru_cache, reduce, wraps
from operator import index as integer_index, mul
from typing import Any, Optional, Sequence, Tuple, Union

import jittor as jt

from ._acl import acl_matmul, is_acl_tensors, is_actual_cuda
from ._acl_einsum import acl_einsum, acl_tensordot
from ._native_vmap import align_batched, is_batched_var, unwrap_batched, wrap_batched
from ._types import JITTOR_TENSOR_TYPES, Tensor

_Dims = Tuple[int, ...]
_QubitPlan = Tuple[_Dims, _Dims]
_TensordotPlan = Tuple[_Dims, _Dims, _Dims, _Dims, _Dims, _Dims, _Dims, _Dims, _Dims]


def install_trace_order() -> None:
    """Stabilize the permutation used by TensorNetwork for automatic traces."""
    import tensornetwork as tn
    from tensornetwork import network_components as nc

    original = nc.flatten_edges_between
    if getattr(original, "_jittor_trace_order", False):
        return

    @wraps(original)
    def flatten_edges_between(node1: Any, node2: Any) -> Any:
        if node1 is not node2 or node1.backend.name != "jittor":
            return original(node1, node2)
        # A set of trace edges can change order at every contraction. Each
        # pair must move together, but their common order is immaterial to
        # the trace. Match TensorNetwork's lower-axis-first convention.
        edges = nc.get_shared_edges(node1, node2)
        if not edges:
            return None
        return nc.flatten_edges(sorted(edges, key=lambda e: min(e.axis1, e.axis2)))

    setattr(flatten_edges_between, "_jittor_trace_order", True)
    nc.flatten_edges_between = flatten_edges_between
    if getattr(tn, "flatten_edges_between", None) is original:
        tn.flatten_edges_between = flatten_edges_between


def _qubit_plan(shape: _Dims, axes: _Dims) -> _QubitPlan:
    # Keep absent permutations and plans as empty tuples in the metadata cache.
    rank = len(axes)
    if 5 <= rank <= 30 and rank == len(shape) and 0 not in shape:
        return _qubit_permutation(axes, shape) or ((), ())
    return (), ()


@lru_cache(maxsize=256)
def _tensordot_plan(
    shape1: Tuple[int, ...],
    shape2: Tuple[int, ...],
    axes1: Tuple[int, ...],
    axes2: Tuple[int, ...],
    *,
    batched: bool = False,
) -> Optional[_TensordotPlan]:
    """Reuse immutable contraction metadata, never tensors or graph results."""
    # Keep native reductions, empty products and validation on their own paths.
    if len(axes1) != len(axes2) or 0 in shape1 or 0 in shape2:
        return None
    contracted = 1
    for axis1, axis2 in zip(axes1, axes2):
        size = shape1[axis1]
        if size <= 1 or size != shape2[axis2]:
            return None
        contracted *= size
    free1 = tuple(i for i in range(len(shape1)) if i not in axes1)
    free2 = tuple(i for i in range(len(shape2)) if i not in axes2)
    left = tuple(shape1[i] for i in free1)
    right = tuple(shape2[i] for i in free2)
    perm1, perm2 = free1 + axes1, axes2 + free2
    if perm1 == tuple(range(len(shape1))):
        perm1 = ()
    if perm2 == tuple(range(len(shape2))):
        perm2 = ()
    return (
        perm1,
        perm2,
        *(((), ()) if batched else _qubit_plan(shape1, perm1)),
        *(((), ()) if batched else _qubit_plan(shape2, perm2)),
        (reduce(mul, left, 1), contracted),
        (contracted, reduce(mul, right, 1)),
        left + right,
    )


@lru_cache(maxsize=256)
def _qubit_permutation(
    axes: _Dims, shape: Optional[_Dims] = None
) -> Optional[_QubitPlan]:
    # Consecutive axes in the same order move as one contiguous block.
    rank = len(axes)
    if not 5 <= rank <= 30:
        return None
    if shape is None:
        shape = (2,) * rank
    starts = [axes[0]] + [b for a, b in zip(axes, axes[1:]) if b != a + 1]
    groups = len(starts)
    if groups == 1 or groups > 24:
        return None
    # Leave the established small, fixed-tail statevector path alone.
    if groups <= 4 and axes[-1] == rank - 1 and shape == (2,) * rank:
        return None
    ordered = sorted(starts)
    ends = ordered[1:] + [rank]
    blocks = tuple(reduce(mul, shape[a:b], 1) for a, b in zip(ordered, ends))
    perm = tuple(ordered.index(i) for i in starts)
    if groups <= 4:
        return blocks, perm
    # Trailing unit axes keep the final axis fixed whenever padding is needed.
    target = 12 if groups <= 12 else ((groups + 7) // 8) * 8
    return blocks + (1,) * (target - groups), perm + tuple(range(groups, target))


def _permute_operand(x: Tensor, axes: _Dims, qshape: _Dims, qperm: _Dims) -> Tensor:
    """Return the permuted element order for the subsequent matrix reshape."""
    if (
        qshape
        and str(x.dtype) == "complex64"
        and not jt.flags.transpose_storage_view
        and x._storage_is_contiguous()
    ):
        return x.reshape(qshape).permute(qperm)
    return x.permute(axes)


def _permute_batched(x: Tensor, perm: _Dims, depth: int, cuda: bool = True) -> Tensor:
    if not perm:
        return x
    axes = tuple(range(depth)) + tuple(i + depth for i in perm)
    if not cuda:
        return x.permute(axes)
    return _permute_operand(x, axes, *_qubit_plan(tuple(x.shape), axes))


def _batched_tensordot(
    a: Tensor, b: Tensor, axes1: _Dims, axes2: _Dims
) -> Optional[Tensor]:
    left, levels1 = unwrap_batched(a)
    right, levels2 = unwrap_batched(b)
    if is_acl_tensors((left, right)):
        return acl_tensordot(a, b, axes1, axes2)
    cuda = is_actual_cuda() and jt.core.dispatch_context([left, right])[0] == "cuda"
    # Native CPU matmul cannot align operands from different nested maps.
    cross_levels = levels1 and levels2 and levels1 != levels2
    if not axes1 or not (cuda or cross_levels):
        return None
    plan = _tensordot_plan(tuple(a.shape), tuple(b.shape), axes1, axes2, batched=True)
    if plan is None:
        return None
    perm1, perm2, _, _, _, _, matrix1, matrix2, output = plan
    m, k = matrix1
    n = matrix2[1]
    levels = levels1 or levels2
    batch = tuple((left if levels1 else right).shape[: len(levels)])
    if not levels2:
        # Fold the batch into rows, sharing the right operand in one GEMM.
        left = _permute_batched(left, perm1, len(levels))
        right = _permute_batched(right, perm2, 0)
        result = jt.matmul(left.reshape((-1, k)), right.reshape(matrix2))
    elif not levels1 and (m == 1 or m > n):
        # Share a large left operand instead of replicating it across the
        # batch. A fully contracted left operand needs no output transpose.
        left = _permute_batched(left, perm1, 0)
        depth = len(levels)
        contracted = tuple(i + depth for i in axes2)
        free = tuple(i for i in range(len(right.shape)) if i not in contracted)
        axes = contracted + free
        right = _permute_operand(right, axes, *_qubit_plan(tuple(right.shape), axes))
        result = jt.matmul(left.reshape(matrix1), right.reshape((k, -1)))
        if m != 1:
            result = result.reshape((m, -1, n)).permute((1, 0, 2))
    else:
        # For a small shared left gate, broadcasting the gate avoids a full
        # statevector transpose. Different nested levels also align here.
        (left, right), levels, batch = align_batched(a, b)
        size = reduce(mul, batch, 1)
        left = _permute_batched(left, perm1, len(levels), cuda)
        right = _permute_batched(right, perm2, len(levels), cuda)
        result = jt.matmul(left.reshape((size, m, k)), right.reshape((size, k, n)))
    return wrap_batched(result.reshape(batch + output), levels)


class _Contraction:
    def tensordot(
        self,
        a: Tensor,
        b: Tensor,
        axes: Union[int, Sequence[Sequence[int]]],
    ) -> Tensor:
        empty_batched = (0 in a.shape or 0 in b.shape) and (
            is_batched_var(a) or is_batched_var(b)
        )
        acl = is_acl_tensors((a, b))
        if (
            (empty_batched or acl)
            and isinstance(axes, int)
            and 0 <= axes <= min(len(a.shape), len(b.shape))
        ):
            # Route valid integer contractions through the same empty-product path.
            axes = (range(len(a.shape) - axes, len(a.shape)), range(axes))
        if isinstance(axes, (tuple, list)):
            if len(axes) != 2:
                raise ValueError("tensordot axes must contain two dimension lists")
            normalized = []
            for tensor, dimensions in zip((a, b), axes):
                ndim = len(tensor.shape)
                current = []
                for dimension in dimensions:
                    dimension = integer_index(dimension)
                    if not -ndim <= dimension < ndim:
                        raise ValueError("tensordot axis is out of range")
                    dimension %= ndim
                    if dimension in current:
                        raise ValueError("tensordot axes must not contain duplicates")
                    current.append(dimension)
                normalized.append(current)
            # Jittor's native tensordot forwards these axes to TransposeOp,
            # which accepts positive permutation axes only.
            axes = normalized
            if acl:
                return acl_tensordot(a, b, tuple(axes[0]), tuple(axes[1]))
            if empty_batched:
                # Native batched matmul can fail at reshape before producing a result.
                if a.dtype != b.dtype:
                    raise RuntimeError("tensordot operands must have the same dtype")
                left_axes, right_axes = axes
                if len(left_axes) != len(right_axes) or any(
                    a.shape[i] != b.shape[j] and 1 not in (a.shape[i], b.shape[j])
                    for i, j in zip(left_axes, right_axes)
                ):
                    raise ValueError("tensordot contracted dimensions must match")
                _, levels, batch = align_batched(a, b)
                left_free = tuple(
                    d for i, d in enumerate(a.shape) if i not in left_axes
                )
                right_free = tuple(
                    d for i, d in enumerate(b.shape) if i not in right_axes
                )
                return wrap_batched(
                    jt.zeros(batch + left_free + right_free, dtype=a.dtype), levels
                )
            if (
                is_actual_cuda()
                and isinstance(a, jt.Var)
                and isinstance(b, jt.Var)
                and a.dtype == b.dtype
                and str(a.dtype) in ("float32", "float64", "complex64", "complex128")
                # Respect explicit CPU placement even inside a CUDA profile.
                # This query reads placement metadata without materialization.
                and jt.core.dispatch_context([a, b])[0] == "cuda"
            ):
                plan = _tensordot_plan(
                    tuple(a.shape), tuple(b.shape), tuple(axes[0]), tuple(axes[1])
                )
                if plan is not None:
                    (
                        perm1,
                        perm2,
                        qshape1,
                        qperm1,
                        qshape2,
                        qperm2,
                        matrix1,
                        matrix2,
                        output,
                    ) = plan
                    left = _permute_operand(a, perm1, qshape1, qperm1) if perm1 else a
                    right = _permute_operand(b, perm2, qshape2, qperm2) if perm2 else b
                    return jt.matmul(
                        left.reshape(matrix1), right.reshape(matrix2)
                    ).reshape(output)
            elif (
                isinstance(a, JITTOR_TENSOR_TYPES)
                and isinstance(b, JITTOR_TENSOR_TYPES)
                and (is_batched_var(a) or is_batched_var(b))
                and a.dtype == b.dtype
                and str(a.dtype) in ("float32", "float64", "complex64", "complex128")
            ):
                result = _batched_tensordot(a, b, tuple(axes[0]), tuple(axes[1]))
                if result is not None:
                    return result
        # The top-level torch-compat alias omits contracted-axis broadcasting
        # and integer-dims validation; nn.tensordot implements both natively.
        result = jt.nn.tensordot(a, b, dims=axes)
        if 0 in a.shape or 0 in b.shape:
            # Preserve native shape/dtype validation without executing a GEMM
            # with zero leading dimensions. An empty product is identically zero.
            physical, levels = unwrap_batched(result)
            return wrap_batched(jt.zeros(physical.shape, dtype=physical.dtype), levels)
        return result

    def outer_product(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        if is_acl_tensors((tensor1, tensor2)):
            return acl_tensordot(tensor1, tensor2, (), ())
        return jt.tensordot(tensor1, tensor2, dims=0)

    def einsum(
        self, expression: str, *tensors: Tensor, optimize: bool = True
    ) -> Tensor:
        del optimize
        if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
            tensors = tuple(tensors[0])
        if is_acl_tensors(tensors):
            return acl_einsum(expression, tensors)
        result = jt.einsum(expression, *tensors)
        if any(0 in tensor.shape for tensor in tensors):
            # The lazy native graph supplies validation and output metadata;
            # do not materialize its unsupported zero-K cuBLAS contraction.
            return jt.zeros(result.shape, dtype=result.dtype)
        return result

    def matmul(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        shape1, shape2 = tensor1.shape, tensor2.shape
        if len(shape1) < 2 or len(shape2) < 2:
            raise ValueError("inputs to matmul must have rank >= 2")
        # Skip generic einsum parsing/reshape planning for ordinary dense
        # matrices and exactly matching batches. Layout checks inspect metadata
        # without materializing Vars; broadcasting keeps the general path.
        # BatchedVar is not a jt.Var: keep native vmap on its einsum rule,
        # including mixed logical ranks and nested transforms.
        if (
            isinstance(tensor1, jt.Var)
            and isinstance(tensor2, jt.Var)
            and shape1[:-2] == shape2[:-2]
            and shape1[-1] == shape2[-2]
            and 0 not in shape1
            and 0 not in shape2
            and tensor1.dtype == tensor2.dtype
            and str(tensor1.dtype) in ("float32", "float64", "complex64", "complex128")
            and tensor1._storage_is_contiguous()
            and tensor2._storage_is_contiguous()
            # Native GEMM can bypass a transpose's graph node, losing AD
            # with respect to that intermediate even when storage is dense.
            and not tensor1._is_last2_transpose_view()
            and not tensor2._is_last2_transpose_view()
        ):
            if is_acl_tensors((tensor1, tensor2)):
                return acl_matmul(tensor1, tensor2)
            return jt.matmul(tensor1, tensor2)
        # TensorNetwork's contract is matrix-matrix multiplication, and its
        # PyTorch implementation uses einsum (including singleton contraction
        # broadcasting), not torch.matmul's vector promotion rules. Keep all
        # empty/mixed-dtype/broadcast/strided/transpose cases on that path.
        return self.einsum("...ab,...bc->...ac", tensor1, tensor2)

    def kron(self, a: Tensor, b: Tensor) -> Tensor:
        return jt.nn.kron(a, b)
