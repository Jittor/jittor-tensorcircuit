"""TensorCircuit backend implemented with Jittor tensors."""

from functools import lru_cache, reduce
import io
from operator import index as integer_index, mul
from typing import Any, Callable, List, Optional, Sequence, Tuple, Type, Union
import warnings

import jittor as jt
import numpy as np

_JITTOR_TENSOR_TYPES: Tuple[Any, ...]
try:
    from jittor.vmap import BatchedVar
except ImportError:
    _JITTOR_TENSOR_TYPES = (jt.Var,)
else:
    _JITTOR_TENSOR_TYPES = (jt.Var, BatchedVar)
from jittor.autograd import jvp as jittor_jvp
from jittor.autograd import vjp as jittor_vjp
from jittor.sparse import SparseCSR, SparseVar, sparse_array, spmm
from scipy.sparse import coo_matrix
from tensorcircuit.backends.abstract_backend import ExtendedBackend
from tensornetwork.backends.abstract_backend import AbstractBackend

from ._native_random import (
    is_native_generator,
    make_native_generator,
    native_randc,
    native_randn,
    native_randu,
)
from ._native_vmap import clone_batched_gradient_target, loop_vmap

Tensor = Any
ArgNums = Union[int, Sequence[int]]


def _shape(shape: Union[int, Sequence[int]]) -> Tuple[int, ...]:
    if isinstance(shape, int):
        return (shape,)
    return tuple(int(i) for i in shape)


@lru_cache(maxsize=256)
def _tensordot_plan(
    shape1: Tuple[int, ...],
    shape2: Tuple[int, ...],
    axes1: Tuple[int, ...],
    axes2: Tuple[int, ...],
) -> Optional[Tuple[Tuple[int, ...], ...]]:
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
    return (
        () if perm1 == tuple(range(len(shape1))) else perm1,
        () if perm2 == tuple(range(len(shape2))) else perm2,
        (reduce(mul, left, 1), contracted),
        (contracted, reduce(mul, right, 1)),
        left + right,
    )


def _dtype_name(dtype: Any, default: str) -> str:
    if dtype is None:
        return default
    name = str(dtype)
    if name.startswith("<class 'numpy."):
        name = name.split("numpy.", 1)[1].split("'", 1)[0]
    if name.startswith("jittor.") or name.startswith("numpy."):
        name = name.split(".")[-1]
    if name in ("32", "64"):
        name = f"float{name}"
    return name


def _global_dtype(real: bool = False) -> str:
    from tensorcircuit import cons

    return cons.rdtypestr if real else cons.dtypestr


def _tensor_input_dtype(value: Any) -> Optional[str]:
    """Infer host input dtypes without narrowing integers or NumPy scalars."""
    if isinstance(value, (np.ndarray, np.generic)):
        return str(value.dtype)
    defaults = {bool: "bool", int: "int64", float: "float32", complex: "complex64"}
    if type(value) in defaults:
        return defaults[type(value)]
    if isinstance(value, (list, tuple, range)):
        if not value:
            return "float32"
        names = [_tensor_input_dtype(item) for item in value]
        if any(name is None for name in names):
            return None
        dtypes = [np.dtype(name) for name in names]
        # Unlike NumPy result_type, integer widths do not widen float/complex
        # values in PyTorch's sequence inference.
        if any(dtype.kind == "c" for dtype in dtypes):
            return (
                "complex128"
                if any(dtype.name in ("float64", "complex128") for dtype in dtypes)
                else "complex64"
            )
        floats = [dtype for dtype in dtypes if dtype.kind == "f"]
        return str(np.result_type(*(floats or dtypes)))
    return None


def _is_complex_operand(value: Any) -> bool:
    if isinstance(value, _JITTOR_TENSOR_TYPES):
        return "complex" in str(value.dtype)
    return bool(np.iscomplexobj(value))


def _complex_integer_power(base: Tensor, exponent: int) -> Tensor:
    """Keep the adapter's integer-power path and its higher-order AD contract."""
    if exponent < 0:
        return jt.ones_like(base) / _complex_integer_power(base, -exponent)
    result = None
    while exponent:
        if exponent & 1:
            result = base if result is None else result * base
        exponent >>= 1
        if exponent:
            base = base * base
    return jt.ones_like(base) if result is None else result


class _ZeroBasePowerGuard(jt.Function):  # type: ignore[misc]
    """Preserve zero-base forward values without silently returning zero AD."""

    def execute(self, value: Tensor) -> Tensor:
        return value.clone()

    def grad(self, cotangent: Tensor) -> Tensor:
        raise NotImplementedError(
            "complex power gradients at a zero base require an integer-valued "
            "real Python scalar exponent"
        )


def _reduction_axes(tensor: Tensor, axis: Any) -> Tuple[int, ...]:
    ndim = len(tensor.shape)
    if axis is None:
        return tuple(range(ndim))
    axes = tuple(axis) if isinstance(axis, (list, tuple)) else (axis,)
    if not axes:
        return tuple(range(ndim))
    normalized = []
    for item in axes:
        dim = integer_index(item)
        if not -max(ndim, 1) <= dim < max(ndim, 1):
            raise ValueError("reduction axis is out of range")
        dim %= max(ndim, 1)
        if dim in normalized:
            raise ValueError("reduction axes must not contain duplicates")
        normalized.append(dim)
    return tuple(normalized) if ndim else ()


def _unit_phase(values: Tensor) -> Tensor:
    """Return z / |z|, using one as the phase of an exact zero."""
    magnitude = jt.abs(values)
    nonzero = magnitude != 0
    safe_magnitude = jt.where(nonzero, magnitude, jt.ones_like(magnitude))
    phases = values / safe_magnitude
    return jt.where(nonzero, phases, jt.ones_like(values))


# TensorCircuit's PyTorch backend (pytorch_ops.torchqr_grad) clamps tiny R
# diagonals to this value in the QR backward pass.
_QR_EPSILON = 1e-8


def _adjoint(matrix: Tensor) -> Tensor:
    return jt.conj(matrix).transpose((1, 0))


def _right_triangular_solve(x: Tensor, r: Tensor) -> Tensor:
    """Return ``x @ inverse(r).H`` for a nonsingular square ``r``."""
    return _adjoint(jt.linalg.solve(r, _adjoint(x)))


def _qr_grad_square_and_deep(q: Tensor, r: Tensor, dq: Tensor, dr: Tensor) -> Tensor:
    size = r.shape[0]
    eye = jt.init.eye((size, size), str(r.dtype))
    diagonal = jt.diagonal(r)
    clamped = jt.where(
        jt.abs(diagonal) < _QR_EPSILON,
        jt.ones_like(diagonal) * _QR_EPSILON,
        diagonal,
    )
    r = r * (1 - eye) + eye * clamped.reshape((1, size))
    qdq = jt.matmul(_adjoint(q), dq)
    rdr = jt.matmul(r, _adjoint(dr))
    tril = jt.tril(qdq - _adjoint(qdq) + rdr - _adjoint(rdr))
    result = jt.matmul(q, dr + _right_triangular_solve(tril, r))
    result = result + _right_triangular_solve(dq - jt.matmul(q, qdq), r)
    if "complex" in str(q.dtype):
        diagonal_m = eye * (rdr - _adjoint(qdq))
        correction = diagonal_m - diagonal_m.real.cast(str(q.dtype))
        result = result + _right_triangular_solve(jt.matmul(q, _adjoint(correction)), r)
    return result


def _qr_grad(a: Tensor, q: Tensor, r: Tensor, dq: Tensor, dr: Tensor) -> Tensor:
    """Port of TensorCircuit's ``torchqr_grad`` for reduced QR."""
    rows, columns = q.shape[0], r.shape[1]
    if rows >= columns:
        return _qr_grad_square_and_deep(q, r, dq, dr)
    y, u = a[:, rows:], r[:, :rows]
    dv, du = dr[:, rows:], dr[:, :rows]
    dx = _qr_grad_square_and_deep(q, u, dq + jt.matmul(y, _adjoint(dv)), du)
    return jt.concat([dx, jt.matmul(q, dv)], dim=1)


class _RegularizedQR(jt.Function):  # type: ignore[misc]
    """Reduced QR with TensorCircuit's regularized first-order backward."""

    def execute(self, a: Tensor) -> Tuple[Tensor, Tensor]:
        q, r = jt.linalg.qr(a)
        self.saved = (a.detach(), q.detach(), r.detach())
        return q, r

    def grad(self, dq: Optional[Tensor], dr: Optional[Tensor]) -> Tensor:
        a, q, r = self.saved
        dq = jt.zeros_like(q) if dq is None else dq
        dr = jt.zeros_like(r) if dr is None else dr
        # Saved factors are detached: this regularized branch is first-order
        # only. Propagate the core's guard instead of silently returning a
        # disconnected zero on a second backward.
        return _qr_grad(a, q, r, dq, dr)._set_first_order_only()


def _qr_matrix(matrix: Tensor) -> Tuple[Tensor, Tensor]:
    q, r = jt.linalg.qr(matrix)
    if not isinstance(matrix, jt.Var) or jt.flags.no_grad or matrix.is_stop_grad():
        return q, r
    # The native backward solves with R and fails on rank-deficient input;
    # the PyTorch backend clamps tiny diagonals instead. Both agree otherwise,
    # so only rank-deficient inputs leave the native higher-order path.
    if not bool((jt.abs(jt.diagonal(r)) < _QR_EPSILON).any().item()):
        return q, r
    return _RegularizedQR.apply(matrix)


def _check_integer_divisor(divisor: Tensor, output_dtype: str) -> None:
    """Enforce PyTorch's exception contract before native integer division.

    Legacy cores can crash at zero; newer cores return NumPy-style zeros.
    """
    if output_dtype.startswith("float") or not isinstance(divisor, jt.Var):
        return
    if bool((divisor == 0).any().item()):
        raise RuntimeError("ZeroDivisionError")


def _require_real(tensor: Tensor, operation: str) -> None:
    """Fail clearly for operations absent from Jittor's complex unary kernel."""
    if "complex" in str(tensor.dtype):
        raise NotImplementedError(
            f"JittorBackend `{operation}` currently supports real tensors only."
        )


def _division_output_dtype(x: Tensor, y: Tensor) -> str:
    dtypes = (str(x.dtype), str(y.dtype))
    widths = [int("".join(filter(str.isdigit, dtype))) for dtype in dtypes]
    if any(dtype.startswith("float") for dtype in dtypes):
        return f"float{max(widths)}"
    prefix = "int" if any(dtype.startswith("int") for dtype in dtypes) else "uint"
    return f"{prefix}{max(widths)}"


def _gradient_value(result: Any, has_aux: bool) -> Tensor:
    if has_aux and (not isinstance(result, (tuple, list)) or len(result) < 2):
        raise ValueError("has_aux=True requires a (value, aux) result")
    value = result[0] if has_aux else result
    if not isinstance(value, _JITTOR_TENSOR_TYPES) or not str(value.dtype).startswith(
        "float"
    ):
        raise TypeError("grad requires a real scalar Jittor Var output")
    if tuple(value.shape) != ():
        raise ValueError("grad requires a real scalar output; reduce it explicitly")
    return value


class jittor_optimizer:
    """Adapt a factory to explicit gradients over stable parameter identities.

    The factory may restore a native optimizer state before returning it. Native
    optimizer hyperparameter semantics are retained; this is not a cross-backend
    checkpoint format or a differentiable optimizer transform.
    """

    def __init__(self, optimizer: Any) -> None:
        self.optimizer = optimizer
        self.is_init = False

    def update(self, grads: Any, params: Any) -> Any:
        try:
            ExtendedBackend.tree_map(None, lambda _p, _g: None, params, grads)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "optimizer gradients and parameters must share a pytree"
            ) from error
        flat_params, treedef = ExtendedBackend.tree_flatten(None, params)
        flat_grads, _ = ExtendedBackend.tree_flatten(None, grads)
        if not flat_params:
            raise ValueError("optimizer parameters must not be empty")
        for parameter, gradient in zip(flat_params, flat_grads):
            if not isinstance(parameter, jt.Var) or not isinstance(gradient, jt.Var):
                raise TypeError("optimizer leaves must be Jittor Vars")
            if tuple(parameter.shape) != tuple(gradient.shape):
                raise ValueError("optimizer gradient and parameter shapes differ")
            if parameter.dtype != gradient.dtype:
                raise ValueError("optimizer gradient and parameter dtypes differ")
            if parameter.is_stop_grad():
                raise ValueError("optimizer parameters must have gradients enabled")
        if len({id(parameter) for parameter in flat_params}) != len(flat_params):
            raise ValueError("optimizer parameters must not contain aliased leaves")

        optimizer = self.optimizer if self.is_init else self.optimizer(flat_params)
        if not hasattr(optimizer, "param_groups") or not hasattr(optimizer, "step"):
            raise TypeError("optimizer must be a Jittor optimizer factory")
        managed_params = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        if len(managed_params) != len(flat_params) or any(
            managed is not supplied
            for managed, supplied in zip(managed_params, flat_params)
        ):
            raise ValueError(
                "optimizer updates must use the same parameter Vars in the same order"
            )

        # Validate the entire update before initializing the adapter or replacing
        # any group gradients. Detach a new view, not the caller's gradient Var.
        self.optimizer = optimizer
        self.is_init = True
        offset = 0
        for group in self.optimizer.param_groups:
            count = len(group["params"])
            group["grads"] = [
                gradient.detach().stop_grad()
                for gradient in flat_grads[offset : offset + count]
            ]
            offset += count

        # Jittor normally advances n_step in Optimizer.backward(loss). The
        # TensorCircuit contract supplies external gradients and calls step(None),
        # so the adapter must advance it explicitly (Adam's bias correction uses it).
        if hasattr(self.optimizer, "n_step"):
            self.optimizer.n_step += 1
            # Newer Jittor installs torch-style step wrappers, which also advance
            # n_step. Use their native-backward marker to avoid a second advance.
            if getattr(self.optimizer, "_torch_backward_step_marker", False):
                self.optimizer._torch_backward_advanced_n_step = True
        self.optimizer.step()
        return ExtendedBackend.tree_unflatten(None, treedef, flat_params)


class JittorBackend(AbstractBackend, ExtendedBackend):
    """Jittor implementation of the TensorNetwork and TensorCircuit backend APIs."""

    def __init__(self) -> None:
        super().__init__()
        self.name = "jittor"

    # TensorNetwork primitives
    def tensordot(
        self,
        a: Tensor,
        b: Tensor,
        axes: Union[int, Sequence[Sequence[int]]],
    ) -> Tensor:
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
            if (
                jt.flags.use_cuda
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
                    perm1, perm2, matrix1, matrix2, output = plan
                    # Keep the native planner's exact operation order, including
                    # reshape nodes for strided/transpose operands and their AD.
                    left = a.permute(perm1) if perm1 else a
                    right = b.permute(perm2) if perm2 else b
                    return jt.matmul(
                        left.reshape(matrix1), right.reshape(matrix2)
                    ).reshape(output)
        # The top-level torch-compat alias omits contracted-axis broadcasting
        # and integer-dims validation; nn.tensordot implements both natively.
        result = jt.nn.tensordot(a, b, dims=axes)
        if 0 in a.shape or 0 in b.shape:
            # Preserve native shape/dtype validation without executing a GEMM
            # with zero leading dimensions. An empty product is identically zero.
            return jt.zeros(result.shape, dtype=result.dtype)
        return result

    def reshape(self, tensor: Tensor, shape: Sequence[Tensor]) -> Tensor:
        return tensor.reshape(_shape(shape))

    def transpose(self, tensor: Tensor, perm: Optional[Sequence[int]] = None) -> Tensor:
        if perm is None:
            perm = tuple(reversed(range(len(tensor.shape))))
        if not perm:
            return tensor
        return tensor.transpose(tuple(perm))

    def slice(
        self,
        tensor: Tensor,
        start_indices: Tuple[int, ...],
        slice_sizes: Tuple[int, ...],
    ) -> Tensor:
        slices = tuple(
            slice(start, start + size)
            for start, size in zip(start_indices, slice_sizes)
        )
        return tensor[slices]

    def svd(
        self,
        tensor: Tensor,
        pivot_axis: int = -1,
        max_singular_values: Optional[int] = None,
        max_truncation_error: Optional[float] = None,
        relative: Optional[bool] = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        left_dims = tuple(tensor.shape[:pivot_axis])
        right_dims = tuple(tensor.shape[pivot_axis:])
        matrix = tensor.reshape((reduce(mul, left_dims), reduce(mul, right_dims)))
        u, s, vh = jt.linalg.svd(matrix, full_matrices=False)
        singular_value_limit = (
            len(s) if max_singular_values is None else min(max_singular_values, len(s))
        )
        if max_truncation_error is None:
            error_limit = singular_value_limit
        else:
            magnitudes = jt.abs(s)
            truncation_errors = jt.sqrt(
                jt.cumsum((magnitudes * magnitudes)[::-1], dim=0)
            )
            threshold: Any = max_truncation_error
            if relative:
                threshold = threshold * magnitudes[0]
            error_limit = int(jt.sum(truncation_errors > threshold).item())
        keep = min(singular_value_limit, error_limit)
        s_rest = s[keep:]
        u = u[:, :keep].reshape(left_dims + (keep,))
        s = s[:keep]
        vh = vh[:keep, :].reshape((keep,) + right_dims)
        return u, s, vh, s_rest

    def qr(
        self,
        tensor: Tensor,
        pivot_axis: int = -1,
        non_negative_diagonal: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        left_dims = tuple(tensor.shape[:pivot_axis])
        right_dims = tuple(tensor.shape[pivot_axis:])
        matrix = tensor.reshape((reduce(mul, left_dims), reduce(mul, right_dims)))
        q, r = _qr_matrix(matrix)
        if non_negative_diagonal:
            phases = _unit_phase(jt.diagonal(r))
            q = q * phases
            r = jt.conj(phases).reshape((-1, 1)) * r
        center = q.shape[1]
        return q.reshape(left_dims + (center,)), r.reshape((center,) + right_dims)

    def rq(
        self,
        tensor: Tensor,
        pivot_axis: int = -1,
        non_negative_diagonal: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        left_dims = tuple(tensor.shape[:pivot_axis])
        right_dims = tuple(tensor.shape[pivot_axis:])
        matrix = tensor.reshape((reduce(mul, left_dims), reduce(mul, right_dims)))
        qh, rh = _qr_matrix(_adjoint(matrix))
        if non_negative_diagonal:
            phases = _unit_phase(jt.diagonal(rh))
            qh = qh * phases
            rh = jt.conj(phases).reshape((-1, 1)) * rh
        r = jt.conj(rh).transpose((1, 0))
        q = jt.conj(qh).transpose((1, 0))
        center = r.shape[1]
        return r.reshape(left_dims + (center,)), q.reshape((center,) + right_dims)

    def shape_concat(self, values: Sequence[Tensor], axis: int) -> Tensor:
        if not any(self.is_tensor(v) for v in values):
            # Host shape pieces stay on the host: TensorNetwork feeds the
            # result straight to reshape, which would read a device copy back.
            return np.concatenate(
                [np.asarray(v, dtype=np.int64).reshape(-1) for v in values], axis
            )
        tensors = [self.convert_to_tensor(v, dtype="int32") for v in values]
        return jt.concat(tensors, dim=axis)

    def shape_tensor(self, tensor: Tensor) -> Tensor:
        # Shapes are host metadata. A device vector made TensorNetwork's edge
        # flattening synchronize on every reshape and refuse step capture.
        return np.asarray(self.shape_tuple(tensor), dtype=np.int32)

    def shape_tuple(self, tensor: Tensor) -> Tuple[Optional[int], ...]:
        if isinstance(tensor, _JITTOR_TENSOR_TYPES):
            # Var and BatchedVar already expose Python integer dimensions.
            # TensorNetwork queries these metadata repeatedly while building
            # edges; avoid a Python generator/int conversion for every axis.
            return tuple(tensor.shape)
        return tuple(int(i) for i in tensor.shape)

    def sparse_shape(self, tensor: Tensor) -> Tuple[Optional[int], ...]:
        return self.shape_tuple(tensor)

    def shape_prod(self, values: Tensor) -> Tensor:
        if isinstance(values, jt.Var):
            return values.prod()
        if not any(self.is_tensor(v) for v in values):
            # Python integer: an int32 product of large flattened axes overflows.
            return int(np.prod(np.asarray(values, dtype=np.int64)))
        return reduce(mul, values, 1)

    def sqrt(self, tensor: Tensor) -> Tensor:
        return jt.sqrt(tensor)

    def convert_to_tensor(self, tensor: Tensor, dtype: Optional[str] = None) -> Tensor:
        if self.is_tensor(tensor):
            return tensor if dtype is None else self.cast(tensor, dtype)
        if dtype is None:
            dtype = _tensor_input_dtype(tensor)
        return jt.array(tensor, dtype=None if dtype is None else _dtype_name(dtype, ""))

    def outer_product(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return jt.tensordot(tensor1, tensor2, dims=0)

    def einsum(
        self, expression: str, *tensors: Tensor, optimize: bool = True
    ) -> Tensor:
        del optimize
        if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
            tensors = tuple(tensors[0])
        result = jt.einsum(expression, *tensors)
        if any(0 in tensor.shape for tensor in tensors):
            # The lazy native graph supplies validation and output metadata;
            # do not materialize its unsupported zero-K cuBLAS contraction.
            return jt.zeros(result.shape, dtype=result.dtype)
        return result

    def norm(self, tensor: Tensor) -> Tensor:
        # torch.norm flattens every axis; jt.norm reduces only dim=-1.
        return jt.norm(tensor.reshape((-1,)))

    def eye(
        self, N: int, dtype: Optional[Any] = None, M: Optional[int] = None
    ) -> Tensor:
        shape = (int(N), int(N if M is None else M))
        return jt.init.eye(shape, _dtype_name(dtype, _global_dtype()))

    def ones(self, shape: Sequence[int], dtype: Optional[Any] = None) -> Tensor:
        return jt.ones(_shape(shape), dtype=_dtype_name(dtype, _global_dtype()))

    def zeros(self, shape: Sequence[int], dtype: Optional[Any] = None) -> Tensor:
        return jt.zeros(_shape(shape), dtype=_dtype_name(dtype, _global_dtype()))

    def randn(
        self,
        shape: Tuple[int, ...],
        dtype: Optional[Any] = None,
        seed: Optional[int] = None,
    ) -> Tensor:
        jt.graph_replay_barrier(
            "TensorCircuit random draws must advance in eager order"
        )
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        if dtype_name not in (
            "float16",
            "float32",
            "float64",
            "complex64",
            "complex128",
        ):
            raise ValueError("randn requires a floating-point or complex dtype")
        shape = _shape(shape)
        if seed is not None or dtype_name in ("float64", "complex128"):
            generator = np.random.default_rng(seed)
            if dtype_name.startswith("complex"):
                scale = 1.0 / np.sqrt(2.0)
                data = scale * (
                    generator.standard_normal(shape)
                    + 1j * generator.standard_normal(shape)
                )
            else:
                data = generator.standard_normal(shape)
            return jt.array(np.asarray(data, dtype=dtype_name), dtype=dtype_name)
        if dtype_name.startswith("complex"):
            scale = 1.0 / np.sqrt(2.0)
            return jt.nn.view_as_complex(
                jt.stack(
                    [
                        jt.randn(shape, dtype="float32") * scale,
                        jt.randn(shape, dtype="float32") * scale,
                    ],
                    dim=-1,
                )
            )
        return jt.randn(shape, dtype=dtype_name)

    def random_uniform(
        self,
        shape: Tuple[int, ...],
        boundaries: Optional[Tuple[float, float]] = (0.0, 1.0),
        dtype: Optional[Any] = None,
        seed: Optional[int] = None,
    ) -> Tensor:
        jt.graph_replay_barrier(
            "TensorCircuit random draws must advance in eager order"
        )
        low, high = boundaries or (0.0, 1.0)
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        if dtype_name not in (
            "float16",
            "float32",
            "float64",
            "complex64",
            "complex128",
        ):
            raise ValueError(
                "random_uniform requires a floating-point or complex dtype"
            )
        if not np.isfinite(low) or not np.isfinite(high) or high < low:
            raise ValueError(
                "random_uniform requires finite boundaries with low <= high"
            )
        shape = _shape(shape)
        if seed is not None or dtype_name in ("float64", "complex128"):
            generator = np.random.default_rng(seed)
            data = generator.uniform(low, high, size=shape)
            if dtype_name.startswith("complex"):
                data = data + 1j * generator.uniform(low, high, size=shape)
            return jt.array(np.asarray(data, dtype=dtype_name), dtype=dtype_name)
        if dtype_name == "complex64":
            return jt.nn.view_as_complex(
                jt.stack(
                    [
                        jt.rand(shape, dtype="float32") * (high - low) + low,
                        jt.rand(shape, dtype="float32") * (high - low) + low,
                    ],
                    dim=-1,
                )
            )
        return jt.rand(shape, dtype=dtype_name) * (high - low) + low

    def conj(self, tensor: Tensor) -> Tensor:
        return jt.conj(tensor)

    def eigh(self, matrix: Tensor) -> Tuple[Tensor, Tensor]:
        # Jittor folds the backward into the lower triangle. Projecting onto
        # the promised Hermitian input space preserves the forward value and
        # maps that cotangent to PyTorch's full Hermitian gradient convention.
        matrix = (matrix + jt.conj(matrix).transpose(-1, -2)) * 0.5
        eigenvalues, eigenvectors = jt.linalg.eigh(matrix)
        if "complex" in self.dtype(matrix):
            eigenvalues = self.real(eigenvalues)
        return eigenvalues, eigenvectors

    def eigsh_lanczos(
        self,
        A: Callable[..., Tensor],
        args: Optional[List[Tensor]] = None,
        initial_state: Optional[Tensor] = None,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Optional[Type[np.number]] = None,
        num_krylov_vecs: int = 20,
        numeig: int = 1,
        tol: float = 1e-8,
        delta: float = 1e-8,
        ndiag: int = 20,
        reorthogonalize: bool = False,
    ) -> Tuple[Tensor, List[Tensor]]:
        operator_args = [] if args is None else args
        if num_krylov_vecs < numeig:
            raise ValueError("`num_krylov_vecs` must be at least `numeig`")
        if numeig > 1 and not reorthogonalize:
            raise ValueError(
                "`reorthogonalize=True` is required when `numeig` is greater than 1"
            )
        if initial_state is None:
            if shape is None or dtype is None:
                raise ValueError(
                    "`shape` and `dtype` are required when `initial_state` is absent"
                )
            initial_state = self.randn(shape, dtype)
        if not isinstance(initial_state, jt.Var):
            raise TypeError(
                f"Expected a Jittor Var initial state, got {type(initial_state)!r}"
            )

        vector = self.convert_to_tensor(initial_state)
        initial_norm = self.norm(vector)
        if float(np.asarray(self.numpy(initial_norm)).item()) < delta:
            raise ValueError("`initial_state` must have non-zero norm")
        vector = vector / initial_norm

        krylov_vectors: List[Tensor] = []
        diagonal: List[Tensor] = []
        off_diagonal: List[Tensor] = []
        old_eigenvalues: Optional[Tensor] = None

        def tridiagonal() -> Tensor:
            diagonal_tensor = self.stack(diagonal)
            result = self.diagflat(diagonal_tensor)
            if len(off_diagonal) > 1:
                off_tensor = self.stack(off_diagonal[1:])
                result = result + self.diagflat(off_tensor, 1)
                result = result + self.diagflat(self.conj(off_tensor), -1)
            return result

        for iteration in range(num_krylov_vecs):
            vector_norm = self.norm(vector)
            if float(np.asarray(self.numpy(vector_norm)).item()) < delta:
                break
            vector = vector / vector_norm

            if reorthogonalize:
                for previous in krylov_vectors:
                    overlap = self.sum(
                        self.conj(previous).reshape((-1,)) * vector.reshape((-1,))
                    )
                    vector = vector - overlap * previous
                corrected_norm = self.norm(vector)
                if float(np.asarray(self.numpy(corrected_norm)).item()) < delta:
                    break
                vector = vector / corrected_norm

            off_diagonal.append(vector_norm)
            krylov_vectors.append(vector)
            operated = A(vector, *operator_args)
            if tuple(operated.shape) != tuple(vector.shape):
                raise ValueError("Lanczos operator output shape must match its input")
            diagonal.append(
                self.sum(self.conj(vector).reshape((-1,)) * operated.reshape((-1,)))
            )

            if iteration > 0 and iteration % ndiag == 0 and len(diagonal) >= numeig:
                eigenvalues, _ = self.eigh(tridiagonal())
                if old_eigenvalues is not None:
                    change = self.norm(eigenvalues[:numeig] - old_eigenvalues[:numeig])
                    if float(np.asarray(self.numpy(change)).item()) < tol:
                        break
                old_eigenvalues = eigenvalues[:numeig]

            residual = operated - vector * diagonal[-1]
            if len(krylov_vectors) > 1:
                residual = residual - krylov_vectors[-2] * off_diagonal[-1]
            vector = residual

        if not diagonal:
            raise ValueError("Lanczos iteration did not produce a Krylov basis")
        eigenvalues, coefficients = self.eigh(tridiagonal())
        eigenvectors = []
        for eigenvector_index in range(min(numeig, len(diagonal))):
            state = self.zeros(initial_state.shape, dtype=self.dtype(initial_state))
            for basis_index, basis in enumerate(krylov_vectors):
                state = state + basis * coefficients[basis_index, eigenvector_index]
            eigenvectors.append(state / self.norm(state))
        return eigenvalues[:numeig], eigenvectors

    def addition(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return tensor1 + tensor2

    def subtraction(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return tensor1 - tensor2

    def multiply(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return tensor1 * tensor2

    def divide(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return tensor1 / tensor2

    def index_update(self, tensor: Tensor, mask: Tensor, assignee: Tensor) -> Tensor:
        return jt.where(mask, assignee, tensor)

    def inv(self, matrix: Tensor) -> Tensor:
        return jt.linalg.inv(matrix)

    def broadcast_right_multiplication(
        self, tensor1: Tensor, tensor2: Tensor
    ) -> Tensor:
        if len(tensor2.shape) != 1:
            raise ValueError(
                "only order-1 tensors are allowed for `tensor2`,"
                f" found `tensor2.shape = {tensor2.shape}`"
            )
        return tensor1 * tensor2

    def broadcast_left_multiplication(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        if len(tensor1.shape) != 1:
            raise ValueError(
                "only order-1 tensors are allowed for `tensor1`,"
                f" found `tensor1.shape = {tensor1.shape}`"
            )
        broadcast_shape = (tensor1.shape[0],) + (1,) * (len(tensor2.shape) - 1)
        return tensor2 * self.reshape(tensor1, broadcast_shape)

    def sin(self, tensor: Tensor) -> Tensor:
        return jt.sin(tensor)

    def cos(self, tensor: Tensor) -> Tensor:
        return jt.cos(tensor)

    def acos(self, a: Tensor) -> Tensor:
        _require_real(a, "acos")
        return jt.acos(a)

    def acosh(self, a: Tensor) -> Tensor:
        _require_real(a, "acosh")
        return jt.acosh(a)

    def asin(self, a: Tensor) -> Tensor:
        _require_real(a, "asin")
        return jt.asin(a)

    def asinh(self, a: Tensor) -> Tensor:
        _require_real(a, "asinh")
        return jt.asinh(a)

    def atan(self, a: Tensor) -> Tensor:
        _require_real(a, "atan")
        return jt.atan(a)

    def atan2(self, y: Tensor, x: Tensor) -> Tensor:
        _require_real(y, "atan2")
        _require_real(x, "atan2")
        return jt.atan2(y, x)

    def atanh(self, a: Tensor) -> Tensor:
        _require_real(a, "atanh")
        return jt.atanh(a)

    def cosh(self, a: Tensor) -> Tensor:
        if "complex" in self.dtype(a):
            return (jt.exp(a) + jt.exp(-a)) / 2
        return jt.cosh(a)

    def tan(self, a: Tensor) -> Tensor:
        if "complex" in self.dtype(a):
            return jt.sin(a) / jt.cos(a)
        return jt.tan(a)

    def tanh(self, a: Tensor) -> Tensor:
        if "complex" in self.dtype(a):
            positive = jt.exp(a)
            negative = jt.exp(-a)
            return (positive - negative) / (positive + negative)
        return jt.tanh(a)

    def sinh(self, a: Tensor) -> Tensor:
        if "complex" in self.dtype(a):
            return (jt.exp(a) - jt.exp(-a)) / 2
        return jt.sinh(a)

    def exp(self, tensor: Tensor) -> Tensor:
        return jt.exp(tensor)

    def log(self, tensor: Tensor) -> Tensor:
        return jt.log(tensor)

    def sum(
        self,
        tensor: Tensor,
        axis: Optional[Sequence[int]] = None,
        keepdims: bool = False,
    ) -> Tensor:
        axes = _reduction_axes(tensor, axis)
        if self.dtype(tensor).startswith(("int", "uint", "bool")):
            tensor = self.cast(tensor, "int64")
        if not tensor.shape:
            # A logical scalar has no reduction axes, including under vmap.
            # Native empty dims would reduce physical batch axes as well.
            return tensor
        # Native bindings distinguish int ``dim`` from sequence ``dims``;
        # the positional overload also works with BatchedVar reductions.
        return tensor.sum(axes, keepdims=keepdims)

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
            return jt.matmul(tensor1, tensor2)
        # TensorNetwork's contract is matrix-matrix multiplication, and its
        # PyTorch implementation uses einsum (including singleton contraction
        # broadcasting), not torch.matmul's vector promotion rules. Keep all
        # empty/mixed-dtype/broadcast/strided/transpose cases on that path.
        return self.einsum("...ab,...bc->...ac", tensor1, tensor2)

    def diagflat(self, tensor: Tensor, k: int = 0) -> Tensor:
        return jt.diag(tensor.reshape((-1,)), diagonal=k)

    def diagonal(
        self,
        tensor: Tensor,
        offset: int = 0,
        axis1: int = -2,
        axis2: int = -1,
    ) -> Tensor:
        return jt.diagonal(tensor, offset=offset, dim1=axis1, dim2=axis2)

    def trace(
        self,
        tensor: Tensor,
        offset: int = 0,
        axis1: int = -2,
        axis2: int = -1,
    ) -> Tensor:
        return self.diagonal(tensor, offset, axis1, axis2).sum(dim=-1)

    def abs(self, tensor: Tensor) -> Tensor:
        return jt.abs(tensor)

    def sign(self, tensor: Tensor) -> Tensor:
        dtype = self.dtype(tensor)
        if "complex" in dtype:
            raise NotImplementedError("sign does not support complex tensors")
        # Native nn.sign retains x at zero/NaN and uses float32 constants.
        # Comparisons preserve Torch's zero derivative and sign(NaN) == 0;
        # cast back explicitly so integer inputs keep their dtype.
        positive = (tensor > 0).cast(dtype)
        if dtype == "bool":
            return positive
        return positive - (tensor < 0).cast(dtype)

    def power(self, a: Tensor, b: Union[Tensor, float]) -> Tensor:
        if not (_is_complex_operand(a) or _is_complex_operand(b)):
            return a**b
        if (
            self.is_tensor(a)
            and isinstance(b, (int, np.integer))
            and not isinstance(b, (bool, np.bool_))
        ):
            # Repeated multiplication is exact and keeps higher-order AD.
            return _complex_integer_power(a, int(b))
        if (
            self.is_tensor(a)
            and isinstance(b, (float, np.floating))
            and np.isfinite(b)
            and b == int(b)
        ):
            # A scalar 1.0 has derivative one at zero, just like integer 1.
            # The log/where path below loses that derivative at a zero base.
            return _complex_integer_power(a, int(b))
        # Retain the adapter's principal-branch decomposition and zero-base
        # contract; newer Jittor versions also provide native complex pow.
        base = self.convert_to_tensor(a)
        exponent = self.convert_to_tensor(b)
        if not isinstance(base, jt.Var) or not isinstance(exponent, jt.Var):
            raise NotImplementedError(
                "general complex power is not supported inside native vmap; "
                "use an integer-valued real Python scalar exponent or loop vmap"
            )
        wide = {"float64", "complex128"}
        target = (
            "complex128"
            if wide & {self.dtype(base), self.dtype(exponent)}
            else "complex64"
        )
        shape = tuple(np.broadcast_shapes(tuple(base.shape), tuple(exponent.shape)))
        base = self.cast(base, target).broadcast(shape)
        exponent = self.cast(exponent, target).broadcast(shape)
        zero = base == 0
        # Preserve the native higher-order graph for nonzero inputs. Only a
        # zero-base result needs a backward guard; the constant where branch
        # otherwise silently supplies zero instead of Torch's singular AD.
        guard_zero = (
            not jt.flags.no_grad
            and not (base.is_stop_grad() and exponent.is_stop_grad())
            and bool(zero.any().item())
        )
        result = jt.exp(exponent * jt.log(jt.where(zero, jt.ones_like(base), base)))
        # Torch semantics at a zero base: 0**0 == 1, 0**b == 0 for Re(b) > 0,
        # and a non-finite value otherwise.
        nan = jt.array(np.full(shape, complex(np.nan, np.nan), target), dtype=target)
        at_zero = jt.where(
            exponent == 0,
            jt.ones_like(base),
            jt.where(exponent.real > 0, jt.zeros_like(base), nan),
        )
        result = jt.where(zero, at_zero, result)
        return _ZeroBasePowerGuard.apply(result) if guard_zero else result

    def item(self, tensor: Tensor) -> Union[float, int, complex]:
        return tensor.item()

    def serialize_tensor(self, tensor: Tensor) -> str:
        stream = io.BytesIO()
        np.save(stream, self.numpy(tensor), allow_pickle=False)
        return stream.getvalue().decode("latin-1")

    def deserialize_tensor(self, serialized: str) -> Tensor:
        stream = io.BytesIO(serialized.encode("latin-1"))
        return self.convert_to_tensor(np.load(stream, allow_pickle=False))

    def eps(self, dtype: Any) -> float:
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        return float(np.finfo(dtype_name).eps)

    def prod(
        self,
        values: Tensor,
        axis: Optional[Sequence[int]] = None,
        keepdims: bool = False,
    ) -> Tensor:
        return values.prod(dim=axis, keepdims=keepdims)

    # TensorCircuit extensions used by circuits and variational workflows
    def copy(self, a: Tensor) -> Tensor:
        return a.clone()

    def zeros_like(self, a: Tensor, dtype: Optional[str] = None) -> Tensor:
        result = jt.zeros_like(a)
        return result if dtype is None else self.cast(result, dtype)

    def ones_like(self, a: Tensor, dtype: Optional[str] = None) -> Tensor:
        result = jt.ones_like(a)
        return result if dtype is None else self.cast(result, dtype)

    def real(self, a: Tensor) -> Tensor:
        # Native properties preserve every active batching level without
        # depending on the optional Torch alias installation.
        return a.real if "complex" in self.dtype(a) else a

    def imag(self, a: Tensor) -> Tensor:
        return a.imag if "complex" in self.dtype(a) else jt.zeros_like(a)

    def dtype(self, a: Tensor) -> str:
        return str(a.dtype)

    def numpy(self, a: Tensor) -> Any:
        if isinstance(a, SparseCSR):
            a = a.to_coo()
        if isinstance(a, SparseVar):
            indices = a.indices.numpy()
            values = a.values.numpy()
            return coo_matrix((values, (indices[0], indices[1])), shape=tuple(a.shape))
        return a.numpy()

    def expm(self, a: Tensor) -> Tensor:
        if len(a.shape) < 2 or a.shape[-1] != a.shape[-2]:
            raise ValueError("`expm` requires square matrices in the last two axes")

        row_norms = self.sum(self.abs(a), axis=(-1,))
        norm_value = float(np.asarray(self.numpy(self.max(row_norms))).item())
        if not np.isfinite(norm_value):
            raise ValueError("`expm` requires finite matrix entries")
        scale = (
            max(0, int(np.ceil(np.log2(norm_value / 0.5)))) if norm_value > 0.5 else 0
        )
        scaled = a / float(2**scale)
        size = int(a.shape[-1])
        identity = self.eye(size, dtype=self.dtype(a))
        if len(a.shape) > 2:
            identity = identity.broadcast(tuple(a.shape))

        result = identity
        term = identity
        for order in range(1, 25):
            term = self.matmul(term, scaled) / float(order)
            result = result + term
        for _ in range(scale):
            result = self.matmul(result, result)
        return result

    def lobpcg_standard(
        self,
        a: Union[Tensor, Callable[[Tensor], Tensor]],
        x0: Tensor,
        m: int = 100,
        tol: Optional[Union[Tensor, float]] = None,
    ) -> Tuple[Tensor, Tensor, int]:
        del m, tol
        if callable(a):
            raise NotImplementedError(
                "JittorBackend dense LOBPCG fallback does not support callable "
                "linear operators."
            )
        matrix = self.to_dense(a) if self.is_sparse(a) else a
        if len(matrix.shape) != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("`lobpcg_standard` requires a square matrix")
        if len(x0.shape) != 2 or x0.shape[0] != matrix.shape[0]:
            raise ValueError("`x0` must have shape (matrix_size, eigenpair_count)")
        count = int(x0.shape[1])
        eigenvalues, eigenvectors = self.eigh(matrix)
        return (
            jt.flip(eigenvalues[-count:], dim=0),
            jt.flip(eigenvectors[:, -count:], dim=1),
            1,
        )

    def i(self, dtype: Any = None) -> Tensor:
        return jt.array(1j, dtype=_dtype_name(dtype, _global_dtype()))

    def det(self, a: Tensor) -> Tensor:
        return jt.linalg.det(a)

    def eigvalsh(self, a: Tensor) -> Tensor:
        eigenvalues, _ = self.eigh(a)
        return eigenvalues

    def kron(self, a: Tensor, b: Tensor) -> Tensor:
        return jt.nn.kron(a, b)

    def stack(self, a: Sequence[Tensor], axis: int = 0) -> Tensor:
        return jt.stack(a, dim=axis)

    def concat(self, a: Sequence[Tensor], axis: int = 0) -> Tensor:
        return jt.concat(a, dim=axis)

    def tile(self, a: Tensor, rep: Union[Tensor, Sequence[int]]) -> Tensor:
        a = self.convert_to_tensor(a)
        if self.is_tensor(rep):
            rep = self.numpy(rep).tolist()
        reps = tuple(integer_index(item) for item in rep)
        if any(count < 0 for count in reps):
            raise ValueError("tile repeats must be non-negative integers")
        shape = tuple(int(item) for item in a.shape)
        ndim = max(len(shape), len(reps))
        if ndim == 0:
            return a
        # Same alignment as torch.tile: pad the shorter of shape/reps with ones.
        shape = (1,) * (ndim - len(shape)) + shape
        reps = (1,) * (ndim - len(reps)) + reps
        interleaved = sum(((1, size) for size in shape), ())
        target = sum(((count, size) for count, size in zip(reps, shape)), ())
        tiled = jt.broadcast(a.reshape(interleaved), target)
        return tiled.reshape(tuple(c * s for c, s in zip(reps, shape)))

    def mean(
        self,
        a: Tensor,
        axis: Optional[Sequence[int]] = None,
        keepdims: bool = False,
    ) -> Tensor:
        if not self.dtype(a).startswith(("float", "complex")):
            raise TypeError("mean requires a floating-point or complex tensor")
        axes = _reduction_axes(a, axis)
        if not a.shape:
            return a
        count = reduce(mul, (a.shape[dim] for dim in axes), 1)
        if count == 0:
            output_shape = tuple(
                1 if dim in axes else size
                for dim, size in enumerate(a.shape)
                if keepdims or dim not in axes
            )
            nan = float("nan")
            empty_value = complex(nan, nan) if "complex" in self.dtype(a) else nan
            return jt.array(empty_value, dtype=self.dtype(a)).broadcast(output_shape)
        return a.mean(axes, keepdims=keepdims)

    def std(
        self,
        a: Tensor,
        axis: Optional[Sequence[int]] = None,
        keepdims: bool = False,
    ) -> Tensor:
        if not self.dtype(a).startswith(("float", "complex")):
            raise TypeError("std requires a floating-point or complex tensor")
        axes = _reduction_axes(a, axis)
        if any(size == 0 for size in a.shape):
            return self.mean(self.real(a), axes, keepdims)
        # Normalize before centering/squaring: a representable standard
        # deviation can have an unrepresentable squared magnitude. Scaling
        # real/imaginary components separately also avoids complex division's
        # squared denominator and abs(complex)'s squared numerator.
        components: Tuple[Tensor, ...] = (
            (self.real(a), self.imag(a)) if "complex" in self.dtype(a) else (a,)
        )
        output_dtype = self.dtype(components[0])
        # Widen before normalization, since float32 division can erase a small
        # spread around a large common offset. Output and gradients keep the
        # input precision; all intermediate work remains on the input device,
        # at the cost of float64 arithmetic rather than a float32-only reduction.
        if output_dtype != "float64":
            components = tuple(
                self.cast(component, "float64") for component in components
            )
        magnitude = jt.abs(components[0])
        for component in components[1:]:
            magnitude = jt.maximum(magnitude, jt.abs(component))
        scale = jt.max(magnitude, dims=axes, keepdims=True).detach()
        scale = jt.ternary(scale == 0, jt.ones_like(scale), scale)
        squared: Any = 0
        for component in components:
            normalized = component / scale
            # Shift by an exact sample before the mean so constant slices become
            # exact zeros even when the reduction's 1/count is not exact.
            origin = jt.max(normalized, dims=axes, keepdims=True).detach()
            shifted = normalized - origin
            centered = shifted - self.mean(shifted, axes, keepdims=True)
            squared = squared + centered * centered
        variance = self.mean(squared, axes, keepdims)
        # The population standard deviation has zero gradient on constant
        # inputs. Keep sqrt's singular derivative out of that branch.
        is_zero = variance == 0
        # All operands already have the same shape. Native ternary also keeps
        # rank-0 outputs, unlike the compatibility where wrapper's (1,) fallback.
        safe_variance = jt.ternary(is_zero, jt.ones_like(variance), variance)
        normalized_std = jt.ternary(
            is_zero, jt.zeros_like(variance), jt.sqrt(safe_variance)
        )
        return self.cast(normalized_std * scale.reshape(variance.shape), output_dtype)

    def min(self, a: Tensor, axis: Optional[int] = None) -> Tensor:
        if axis is None:
            return jt.min(a.reshape((1,)) if not a.shape else a)
        axis = integer_index(axis)
        if not -max(len(a.shape), 1) <= axis < max(len(a.shape), 1):
            raise IndexError("min axis is out of range")
        if not a.shape:
            a, axis = a.reshape((1,)), 0
        # An explicit axis follows Torch min(dim): only the first tied
        # extremum receives the gradient. The values-only reduce splits ties.
        _, values = jt.argmin(a, dim=axis)
        return values

    def max(self, a: Tensor, axis: Optional[int] = None) -> Tensor:
        if axis is None:
            return jt.max(a.reshape((1,)) if not a.shape else a)
        axis = integer_index(axis)
        if not -max(len(a.shape), 1) <= axis < max(len(a.shape), 1):
            raise IndexError("max axis is out of range")
        if not a.shape:
            a, axis = a.reshape((1,)), 0
        _, values = jt.argmax(a, dim=axis)
        return values

    def argmax(self, a: Tensor, axis: Optional[int] = 0) -> Tensor:
        if axis is not None:
            axis = integer_index(axis)
            if not -max(len(a.shape), 1) <= axis < max(len(a.shape), 1):
                raise IndexError("argmax axis is out of range")
        if not a.shape:
            axis = None
        if axis is None:
            a, axis = a.reshape((-1,)), 0
        indices, _ = jt.argmax(a, dim=axis)
        return self.cast(indices, "int64")

    def argmin(self, a: Tensor, axis: Optional[int] = 0) -> Tensor:
        if axis is not None:
            axis = integer_index(axis)
            if not -max(len(a.shape), 1) <= axis < max(len(a.shape), 1):
                raise IndexError("argmin axis is out of range")
        if not a.shape:
            axis = None
        if axis is None:
            a, axis = a.reshape((-1,)), 0
        indices, _ = jt.argmin(a, dim=axis)
        return self.cast(indices, "int64")

    def argsort(self, a: Tensor, axis: int = -1) -> Tensor:
        indices, _ = jt.argsort(a, dim=axis)
        return self.cast(indices, "int64")

    def sort(self, a: Tensor, axis: int = -1) -> Tensor:
        values, _ = jt.sort(a, dim=axis)
        return values

    def top_k(self, a: Tensor, k: int) -> Tuple[Tensor, Tensor]:
        values, indices = jt.topk(a, k, dim=-1)
        return values, indices.int64()

    def lexsort(self, keys: Any, axis: int = -1) -> Tensor:
        tensors = tuple(self.convert_to_tensor(key) for key in keys)
        if not tensors:
            raise ValueError("`lexsort` requires at least one key")
        shape = tuple(tensors[0].shape)
        if any(tuple(key.shape) != shape for key in tensors):
            raise ValueError("`lexsort` keys must have identical shapes")
        ndim = len(shape)
        axis = integer_index(axis)
        if not -max(ndim, 1) <= axis < max(ndim, 1):
            raise ValueError("`lexsort` axis is out of range")
        if not ndim:
            return jt.array(0, dtype="int64")
        axis %= ndim
        indices = jt.index(shape, axis).int64()
        if 0 in shape:
            return indices

        def gather(value: Tensor, order: Tensor) -> Tensor:
            # Express each gather using explicit reindex extras rather than
            # tensor-valued VarSlices; extras are registered as op inputs.
            coordinates = [f"i{dim}" for dim in range(ndim)]
            coordinates[axis] = "@e0(" + ",".join(coordinates) + ")"
            return value.reindex(shape, coordinates, extras=[order])

        components: Tuple[Tensor, ...]
        for key in tensors:
            if "complex" in self.dtype(key):
                real, imag = self.real(key), self.imag(key)
                real_nan, imag_nan = real != real, imag != imag
                # NumPy orders complex keys by real/imag within each category:
                # finite, finite+NaNj, NaN+finite*j, NaN+NaNj.
                components = (
                    jt.ternary(imag_nan, jt.zeros_like(imag), imag),
                    jt.ternary(real_nan, jt.zeros_like(real), real),
                    real_nan.int32() * 2 + imag_nan.int32(),
                )
            elif self.dtype(key).startswith("float"):
                is_nan = key != key
                # Raw CPU argsort compares with <, which is not a total order
                # for NaNs. Sort finite replacements, then stable-partition NaNs.
                components = (
                    jt.ternary(is_nan, jt.zeros_like(key), key),
                    is_nan.int32(),
                )
            else:
                components = (key.int32() if self.dtype(key) == "bool" else key,)
            for component in components:
                order = jt.argsort(gather(component, indices), dim=axis, stable=True)
                if isinstance(order, (tuple, list)):
                    order = order[0]
                indices = gather(indices, order)
        return indices

    def unique_with_counts(self, a: Tensor, **kws: Any) -> Tuple[Tensor, Tensor]:
        del kws
        values, _, counts = jt.unique(
            a,
            return_inverse=True,
            return_counts=True,
        )
        return values, counts.int64()

    def sigmoid(self, a: Tensor) -> Tensor:
        return jt.sigmoid(a)

    def relu(self, a: Tensor) -> Tensor:
        return jt.nn.relu(a)

    def softmax(self, a: Tensor, axis: Optional[int] = None) -> Tensor:
        if axis is None:
            shape = tuple(a.shape)
            return jt.nn.softmax(a.reshape((-1,)), dim=0).reshape(shape)
        return jt.nn.softmax(a, dim=axis)

    def onehot(self, a: Tensor, num: int) -> Tensor:
        indices = a.int64()
        if len(indices.shape) == 0:
            return (jt.arange(num, dtype="int64") == indices).int64()
        return jt.nn.one_hot(indices, num)

    def cumsum(self, a: Tensor, axis: Optional[int] = None) -> Tensor:
        if not self.is_tensor(a):
            raise TypeError("cumsum requires a Jittor tensor")
        if axis is None:
            a = a.reshape((-1,))
            dim = 0
        else:
            if isinstance(axis, (bool, np.bool_)) or not isinstance(
                axis, (int, np.integer)
            ):
                raise TypeError("cumsum axis must be an integer or None")
            dim = integer_index(axis)
            rank = max(len(a.shape), 1)
            if not -rank <= dim < rank:
                raise ValueError("cumsum axis is out of range")
            dim %= rank
        if self.dtype(a).startswith(("int", "uint", "bool")):
            a = self.cast(a, "int64")
        if not a.shape or a.shape[dim] <= 1 or any(size == 0 for size in a.shape):
            return a

        # The core owns storage-layout adaptation, complex component scans,
        # reverse-scan AD and native batching. Keep the public axis/promotion
        # contract here without rebuilding an O(log N) sequence of kernels.
        dtype = self.dtype(a)
        if dtype in ("float32", "complex64"):
            # The CPU core accumulates sequentially in the output dtype. Long
            # rows lose accuracy in both forward and reverse scans. Widen only
            # this path; half already has a float32 accumulator in the core.
            # Ask the same placement resolver as the native scan dispatch.
            # Host residency alone is not an execution device: .cpu() staging
            # keeps its source placement, unlike explicit CPU construction.
            # Native vmap wrappers expose their underlying physical Var.
            physical = a if isinstance(a, jt.Var) else a._physical()
            if jt.core.dispatch_context([physical])[0] == "cpu":
                wide_dtype = "float64" if dtype == "float32" else "complex128"
                return self.cast(jt.cumsum(self.cast(a, wide_dtype), dim), dtype)
        return jt.cumsum(a, dim)

    def size(self, a: Tensor) -> int:
        return reduce(mul, a.shape, 1)

    def is_tensor(self, a: Any) -> bool:
        return isinstance(a, _JITTOR_TENSOR_TYPES)

    def cast(self, a: Tensor, dtype: Union[str, Any]) -> Tensor:
        dtype_name = _dtype_name(dtype, _global_dtype())
        a = self.convert_to_tensor(a)
        if "complex" in self.dtype(a) and "complex" not in dtype_name:
            a = self.real(a)
        return a.astype(dtype_name)

    def arange(self, start: int, stop: Optional[int] = None, step: int = 1) -> Tensor:
        if stop is None:
            start, stop = 0, start
        return jt.arange(start, stop, step)

    def mod(self, x: Tensor, y: Tensor) -> Tensor:
        x = self.convert_to_tensor(x)
        y = self.convert_to_tensor(y)
        output_dtype = _division_output_dtype(x, y)
        x, y = x.cast(output_dtype), y.cast(output_dtype)
        _check_integer_divisor(y, output_dtype)
        # TensorCircuit's PyTorch backend uses fmod, not floor remainder.
        # Converting a floor remainder loses signed zero and can subtract
        # infinities; the native primitive preserves these IEEE boundaries.
        return jt.fmod(x, y)

    def floor_divide(self, x: Tensor, y: Tensor) -> Tensor:
        x = self.convert_to_tensor(x)
        y = self.convert_to_tensor(y)
        output_dtype = _division_output_dtype(x, y)
        _check_integer_divisor(y, output_dtype)

        # refactor-2.0 already floors native division, including integer inputs.
        return jt.floor_divide(x, y).cast(output_dtype)

    def floor(self, a: Tensor) -> Tensor:
        return jt.floor(a)

    def clip(self, a: Tensor, a_min: Tensor, a_max: Tensor) -> Tensor:
        return jt.clamp(a, a_min, a_max)

    def right_shift(self, x: Tensor, y: Tensor) -> Tensor:
        return jt.right_shift(x, y)

    def left_shift(self, x: Tensor, y: Tensor) -> Tensor:
        return jt.left_shift(x, y)

    def bitwise_and(self, x: Tensor, y: Tensor) -> Tensor:
        return jt.bitwise_and(x, y)

    def bitwise_xor(self, x: Tensor, y: Tensor) -> Tensor:
        return jt.bitwise_xor(x, y)

    def bitwise_or(self, x: Tensor, y: Tensor) -> Tensor:
        return jt.bitwise_or(x, y)

    def popc(self, a: Tensor) -> Tensor:
        if bool(self.item(self.any(a < 0))):
            raise NotImplementedError(
                "JittorBackend `popc` currently supports non-negative integers only."
            )
        dtype_name = self.dtype(a)
        width = (
            1 if dtype_name == "bool" else int("".join(filter(str.isdigit, dtype_name)))
        )
        value = self.cast(a, "int64")
        count = jt.zeros_like(value).int32()
        for shift in range(width):
            count = count + self.cast((value >> shift) & 1, "int32")
        return count

    def any(self, a: Tensor) -> Any:
        return jt.any(a)

    def all(self, a: Tensor, axis: Optional[Sequence[int]] = None) -> Any:
        if axis is None:
            return jt.all(a)
        return jt.all(a, tuple(axis))

    def solve(self, A: Tensor, b: Tensor, **kws: Any) -> Tensor:
        del kws
        return jt.linalg.solve(A, b)

    def searchsorted(self, a: Tensor, v: Tensor, side: str = "left") -> Tensor:
        return jt.searchsorted(
            self.convert_to_tensor(a), self.convert_to_tensor(v), side=side
        )

    def where(
        self,
        condition: Tensor,
        x: Optional[Tensor] = None,
        y: Optional[Tensor] = None,
    ) -> Tensor:
        if x is None and y is None:
            return jt.where(condition)
        if x is None or y is None:
            raise ValueError("`x` and `y` must either both be provided or both be None")
        result = jt.where(condition, x, y)
        values = (condition, x, y)
        if all(
            len(value.shape) == 0 if isinstance(value, jt.Var) else np.ndim(value) == 0
            for value in values
        ):
            return result.reshape(())
        return result

    def repeat(self, a: Any, repeats: Any, axis: Optional[int] = None) -> Any:
        return jt.repeat_interleave(a, repeats, dim=axis)

    def gather(self, operand: Tensor, indices: Tensor, axis: int = 0) -> Tensor:
        """Select a shared index tensor along one axis without a host fetch."""
        ndim = len(operand.shape)
        axis = integer_index(axis)
        if not -ndim <= axis < ndim:
            raise ValueError("gather axis is out of range for the operand")
        axis %= ndim
        if self.dtype(indices) not in ("int32", "int64"):
            raise TypeError("gather indices must have int32 or int64 dtype")
        index_shape = tuple(indices.shape)
        # A single flat advanced index keeps the selected axis in place;
        # reshape restores arbitrary-rank indices, including scalar/empty ones.
        flat = indices.reshape((reduce(mul, index_shape, 1),))
        selection = (slice(None),) * axis + (flat,)
        selected = operand[selection]
        output_shape = (
            tuple(operand.shape[:axis]) + index_shape + tuple(operand.shape[axis + 1 :])
        )
        return selected.reshape(output_shape)

    def scatter(
        self,
        operand: Tensor,
        indices: Tensor,
        updates: Tensor,
        mode: str = "update",
    ) -> Tensor:
        if mode not in ("update", "add", "sub"):
            raise ValueError(f"Unsupported scatter mode: {mode}")
        if len(indices.shape) < 1:
            raise ValueError("`indices` must have a final index-depth axis")
        index_depth = int(indices.shape[-1])
        if index_depth > len(operand.shape):
            raise ValueError("scatter index depth exceeds operand rank")

        flat_indices = indices.reshape((-1, index_depth))
        flat_updates = updates.reshape((-1,) + tuple(operand.shape[index_depth:]))
        index_tuple = tuple(flat_indices[:, i] for i in range(index_depth))
        if mode == "update":
            return operand.clone().setitem(index_tuple, flat_updates)
        if mode == "sub":
            flat_updates = -flat_updates
        return operand.clone().setitem(index_tuple, flat_updates, "add")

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

    def to_dlpack(self, a: Tensor) -> Any:
        if isinstance(a, jt.Var):
            # Keep the adapter's conservative contiguous-only beta contract,
            # even when newer Jittor versions support strided DLPack export.
            # Diagnose here without a host fetch or implicit copy.
            a.sync()
            if not a._storage_is_contiguous():
                raise NotImplementedError(
                    "This adapter's DLPack export requires contiguous storage; "
                    "call .contiguous() explicitly before to_dlpack()."
                )
        elif self.is_tensor(a):
            raise NotImplementedError("DLPack export inside native vmap is unsupported")
        return jt.to_dlpack(a)

    def from_dlpack(self, a: Any) -> Tensor:
        return jt.from_dlpack(a)

    def meshgrid(self, *args: Any, **kwargs: Any) -> Any:
        return jt.meshgrid(*args, **kwargs)

    def set_random_state(
        self, seed: Any = None, get_only: bool = False, *, native: bool = False
    ) -> Any:
        """Select a stream; NumPy remains the default, native RNG is opt-in.

        Native streams are tied to the current CPU/CUDA device and expose the
        core Generator's string get_state/set_state API. Stateful native draws
        eagerly advance device RNG state without fetching samples to CPU.
        Existing native handles preserve identity, including get_random_state.
        CUDA uses the core's tagged Philox state. Nonzero CUDA checkpoints
        from the old stream cannot be replayed; reseed rather than silently
        treating them as states of the new stream. Cross-device restore and
        compiled/vmapped random transforms are outside this contract.
        States are a same-device string protocol, not interchangeable with
        NumPy ``bit_generator.state``.
        """
        jt.graph_replay_barrier(
            "TensorCircuit random state changes require eager execution"
        )
        generator = (
            make_native_generator(seed)
            if native or is_native_generator(seed)
            else np.random.default_rng(seed)
        )
        if not get_only:
            self.g = generator
        return generator

    def stateful_randn(
        self,
        g: Any,
        shape: Union[int, Sequence[int]] = 1,
        mean: float = 0,
        stddev: float = 1,
        dtype: Optional[str] = None,
    ) -> Tensor:
        from ._native_vmap import is_native_vmap_active

        jt.graph_replay_barrier(
            "TensorCircuit random draws must advance in eager order"
        )
        if is_native_vmap_active():
            raise NotImplementedError(
                "stateful random inside native vmap is not supported"
            )
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        if dtype_name not in ("float32", "float64"):
            raise ValueError("stateful_randn requires float32 or float64 dtype")
        if is_native_generator(g):
            return native_randn(g, _shape(shape), mean, stddev, dtype_name)
        data = g.normal(mean, stddev, size=_shape(shape)).astype(dtype_name)
        return jt.array(data, dtype=dtype_name)

    def stateful_randu(
        self,
        g: Any,
        shape: Union[int, Sequence[int]] = 1,
        low: float = 0,
        high: float = 1,
        dtype: Optional[str] = None,
    ) -> Tensor:
        from ._native_vmap import is_native_vmap_active

        jt.graph_replay_barrier(
            "TensorCircuit random draws must advance in eager order"
        )
        if is_native_vmap_active():
            raise NotImplementedError(
                "stateful random inside native vmap is not supported"
            )
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        if dtype_name not in ("float32", "float64"):
            raise ValueError("stateful_randu requires float32 or float64 dtype")
        if is_native_generator(g):
            return native_randu(g, _shape(shape), low, high, dtype_name)
        data = g.uniform(low, high, size=_shape(shape)).astype(dtype_name)
        return jt.array(data, dtype=dtype_name)

    def stateful_randc(
        self,
        g: Any,
        a: Union[int, Sequence[int], Tensor],
        shape: Union[int, Sequence[int]],
        p: Optional[Union[Sequence[float], Tensor]] = None,
    ) -> Tensor:
        from ._native_vmap import is_native_vmap_active

        jt.graph_replay_barrier(
            "TensorCircuit random draws must advance in eager order"
        )
        if is_native_vmap_active():
            raise NotImplementedError(
                "stateful random inside native vmap is not supported"
            )
        if isinstance(a, int):
            if a <= 0:
                raise ValueError(
                    "stateful_randc requires nonempty candidates with an axis"
                )
            values = (
                jt.arange(a, dtype="int64")
                if is_native_generator(g)
                else jt.array(np.arange(a, dtype=np.int64), dtype="int64")
            )
        elif self.is_tensor(a):
            values = a
        else:
            array = np.asarray(a)
            if not isinstance(a, np.ndarray):
                if array.dtype.kind == "f":
                    array = array.astype("float32")
                elif array.dtype.kind == "c":
                    array = array.astype("complex64")
            values = jt.array(array, dtype=str(array.dtype))
        if len(values.shape) == 0 or values.shape[0] == 0:
            raise ValueError("stateful_randc requires nonempty candidates with an axis")
        if is_native_generator(g):
            return native_randc(g, values, _shape(shape), p, self.cumsum)
        if p is None:
            probabilities = None
        elif self.is_tensor(p):
            probabilities = np.asarray(self.numpy(p))
        else:
            probabilities = np.asarray(p)
        if probabilities is not None:
            if probabilities.ndim != 1 or probabilities.size != values.shape[0]:
                raise ValueError(
                    "probabilities must be a vector matching the candidates"
                )
            if np.iscomplexobj(probabilities):
                raise ValueError("probabilities must be real nonnegative weights")
            probabilities = probabilities.astype(np.float64)
            if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
                raise ValueError("probabilities must be finite nonnegative weights")
            maximum = probabilities.max()
            if maximum == 0:
                raise ValueError("probabilities must have a positive sum")
            # Normalize by the maximum first so finite large weights cannot
            # overflow their sum. PyTorch multinomial accepts unnormalized p.
            probabilities = probabilities / maximum
            probabilities = probabilities / probabilities.sum()
        indices = g.choice(values.shape[0], size=_shape(shape), p=probabilities)
        return values[jt.array(indices, dtype="int64")]

    def stop_gradient(self, a: Tensor) -> Tensor:
        # Clear a first-order-only guard on the new detached Var as well;
        # reusing a detached gradient in a new objective is not gradgrad.
        return a.detach().stop_grad()

    def _prepare_gradient_args(
        self, args: Sequence[Any], argnums: ArgNums
    ) -> Tuple[Tuple[Any, ...], Tuple[int, ...]]:
        indices: Tuple[int, ...]
        if isinstance(argnums, int):
            indices = (argnums,)
        elif isinstance(argnums, (tuple, list)):
            indices = tuple(argnums)
        else:
            raise TypeError("argnums must be an integer or sequence of integers")
        if not indices or any(not isinstance(index, int) for index in indices):
            raise ValueError("argnums must contain at least one integer")
        if any(index < -len(args) or index >= len(args) for index in indices):
            raise ValueError("argnums index is out of range for positional arguments")
        indices = tuple(index % len(args) for index in indices)
        if len(set(indices)) != len(indices):
            raise ValueError("argnums must not contain duplicate positions")

        prepared = list(args)
        for index in indices:
            leaves, spec = self.tree_flatten(args[index])
            if not leaves or not all(self.is_tensor(leaf) for leaf in leaves):
                raise TypeError("differentiated pytree leaves must be Jittor Vars")
            if any(
                not str(leaf.dtype).startswith(("float", "complex")) for leaf in leaves
            ):
                raise TypeError(
                    "differentiated leaves must have floating or complex dtype"
                )
            # Each position is an independent differentiation target, including
            # repeated leaves and aliases captured by the function's closure.
            prepared[index] = self.tree_unflatten(
                spec,
                [
                    (
                        (
                            leaf.clone().start_grad()
                            if leaf.is_stop_grad()
                            else leaf.clone()
                        )
                        if isinstance(leaf, jt.Var)
                        else clone_batched_gradient_target(leaf)
                    )
                    for leaf in leaves
                ],
            )
        return tuple(prepared), indices

    def _gradients_for_args(
        self, value: Tensor, args: Sequence[Any], argnums: ArgNums
    ) -> Any:
        indices = (argnums,) if isinstance(argnums, int) else tuple(argnums)
        flat_targets: List[Tensor] = []
        target_specs = []
        target_sizes = []
        for index in indices:
            leaves, spec = self.tree_flatten(args[index])
            if not leaves or not all(self.is_tensor(leaf) for leaf in leaves):
                raise TypeError("differentiated pytree leaves must be Jittor Vars")
            flat_targets.extend(leaves)
            target_specs.append(spec)
            target_sizes.append(len(leaves))

        # Unused and stopped leaves are part of the gradient contract and get
        # zeros, as in the other TensorCircuit backends. Jittor 2.0 warns for
        # each such target; keep that warning out of user code.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"jt\.grad: target .* does not depend on the loss",
                category=UserWarning,
            )
            flat_gradients = list(jt.grad(value, flat_targets))
        gradients = []
        offset = 0
        for spec, size in zip(target_specs, target_sizes):
            gradients.append(
                self.tree_unflatten(spec, flat_gradients[offset : offset + size])
            )
            offset += size
        return gradients[0] if isinstance(argnums, int) else tuple(gradients)

    def grad(
        self, f: Callable[..., Any], argnums: ArgNums = 0, has_aux: bool = False
    ) -> Callable[..., Any]:
        value_and_grad = self.value_and_grad(f, argnums, has_aux)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            value, gradients = value_and_grad(*args, **kwargs)
            if has_aux:
                return gradients, value[1:]
            return gradients

        return wrapper

    def value_and_grad(
        self, f: Callable[..., Any], argnums: ArgNums = 0, has_aux: bool = False
    ) -> Callable[..., Tuple[Any, Any]]:
        def wrapper(*args: Any, **kwargs: Any) -> Tuple[Any, Any]:
            prepared, indices = self._prepare_gradient_args(args, argnums)
            result = f(*prepared, **kwargs)
            value = _gradient_value(result, has_aux)
            gradients = self._gradients_for_args(value, prepared, indices)
            if isinstance(argnums, int):
                gradients = gradients[0]
            return result, gradients

        return wrapper

    def vjp(
        self,
        f: Callable[..., Any],
        inputs: Union[Tensor, Sequence[Tensor]],
        v: Union[Tensor, Sequence[Tensor]],
    ) -> Tuple[Union[Tensor, Sequence[Tensor]], Union[Tensor, Sequence[Tensor]]]:
        normalized_inputs = tuple(inputs) if isinstance(inputs, list) else inputs
        normalized_v = tuple(v) if isinstance(v, list) else v
        return jittor_vjp(f, normalized_inputs, normalized_v, create_graph=True)

    def jvp(
        self,
        f: Callable[..., Any],
        inputs: Union[Tensor, Sequence[Tensor]],
        v: Union[Tensor, Sequence[Tensor]],
    ) -> Tuple[Union[Tensor, Sequence[Tensor]], Union[Tensor, Sequence[Tensor]]]:
        normalized_inputs = tuple(inputs) if isinstance(inputs, list) else inputs
        normalized_v = tuple(v) if isinstance(v, list) else v
        return jittor_jvp(f, normalized_inputs, normalized_v)

    def jit(
        self,
        f: Callable[..., Any],
        static_argnums: Optional[ArgNums] = None,
        jit_compile: Optional[bool] = None,
        **kwargs: Any,
    ) -> Callable[..., Any]:
        del static_argnums, kwargs
        if jit_compile:
            raise NotImplementedError(
                "JittorBackend does not support function-level `jit_compile=True`."
            )
        return f

    def capture_step(
        self, f: Callable[..., Any], *, record: bool = True
    ) -> Callable[..., Any]:
        """Explicitly replay a deterministic step that completes AD internally.

        This is not ``jit`` or an externally differentiable transform. Python
        side effects are trace-time effects; pass changing numerical values as
        tensor arguments. Adapter RNG operations refuse capture and retain
        eager stream advancement. Only plain tuple/list/dict inputs of Vars
        and immutable Python scalars can replay; other containers run eagerly.
        The core exposes replay diagnostics through ``stats``/``refused`` and
        releases its retained graph with ``invalidate``.
        """

        def supported(value: Any) -> bool:
            if isinstance(value, jt.Var) or value is None:
                return True
            if type(value) in (bool, int, float, str):
                return True
            if type(value) in (tuple, list):
                return all(supported(child) for child in value)
            if type(value) is dict:
                return all(
                    type(key) in (bool, int, float, str) and supported(child)
                    for key, child in value.items()
                )
            return False

        def checked(*args: Any, **kwargs: Any) -> Any:
            # The core treats non-plain containers/objects as constants by id.
            # Refuse replay before tracing their tensor leaves into an opaque
            # holder, otherwise replacing a leaf could replay the old value.
            if not supported(args) or not supported(kwargs):
                jt.graph_replay_barrier(
                    "TensorCircuit capture inputs require plain containers"
                )
            return f(*args, **kwargs)

        return jt.capture_step(checked, record=record)

    def vmap(
        self,
        f: Callable[..., Any],
        vectorized_argnums: ArgNums = 0,
        *,
        native: bool = False,
    ) -> Callable[..., Any]:
        """Map leading axes, optionally using Jittor's limited native rules.

        The default remains the pytree-aware Python loop. ``native=True``
        builds one batched graph and calls ``f`` once; unsupported operations
        raise without retrying the function through the loop. Native mode is
        intended for the verified deterministic subset, not full vmap parity.
        """
        if native:
            from ._native_vmap import native_vmap

            return native_vmap(self, f, vectorized_argnums)

        return loop_vmap(self, f, vectorized_argnums)

    def vectorized_value_and_grad(
        self,
        f: Callable[..., Any],
        argnums: ArgNums = 0,
        vectorized_argnums: ArgNums = 0,
        has_aux: bool = False,
        *,
        native: bool = False,
    ) -> Callable[..., Tuple[Any, Any]]:
        """Differentiate mapped values; shared-argument gradients are summed.

        ``native`` selects the same opt-in batching rules as :meth:`vmap`.
        Targets are prepared outside the transform so positional aliases
        remain independent, including shared parameters.
        """
        differentiated = (argnums,) if isinstance(argnums, int) else tuple(argnums)
        vectorized = (
            (vectorized_argnums,)
            if isinstance(vectorized_argnums, int)
            else tuple(vectorized_argnums)
        )

        def checked_f(*args: Any, **kwargs: Any) -> Any:
            result = f(*args, **kwargs)
            _gradient_value(result, has_aux)
            return result

        mapped: Optional[Callable[..., Any]] = None

        def wrapper(*args: Any, **kwargs: Any) -> Tuple[Any, Any]:
            nonlocal mapped
            prepared, indices = self._prepare_gradient_args(args, differentiated)
            # Preserve call-time validation after gradient targets are checked.
            # The transform is reusable; its targets, pytrees and keyword values
            # remain local to each invocation, including after a failed call.
            if mapped is None:
                mapped = self.vmap(
                    checked_f, vectorized_argnums=vectorized, native=native
                )
            result = mapped(*prepared, **kwargs)
            values = result[0] if has_aux else result
            gradients = self._gradients_for_args(self.sum(values), prepared, indices)
            if isinstance(argnums, int):
                gradients = gradients[0]
            return result, gradients

        return wrapper

    vvag = vectorized_value_and_grad
    optimizer = jittor_optimizer

    def expand_dims(self, a: Tensor, axis: int) -> Tensor:
        shape = list(a.shape)
        if axis < 0:
            axis += len(shape) + 1
        shape.insert(axis, 1)
        return a.reshape(shape)

    def cond(
        self,
        pred: bool,
        true_fun: Callable[[], Tensor],
        false_fun: Callable[[], Tensor],
    ) -> Tensor:
        return true_fun() if pred else false_fun()

    def switch(self, index: Tensor, branches: Sequence[Callable[[], Tensor]]) -> Tensor:
        # Do not silently truncate a floating-point branch index.
        return branches[integer_index(index.item())]()

    def device(self, a: Tensor) -> str:
        location = a.location()
        if location == "device":
            return f"gpu:{int(a.device_id)}"
        if location == "cpu":
            # Explicit CPU copies and legacy/allocator-specific host reads can
            # reside here. A logical GPU label would skip a necessary copy.
            return "cpu"
        if location == "none":
            # A host staging copy keeps its execution placement, but its
            # pending allocation destination is CPU. Other explicitly placed
            # tensors must use that placement: native Var.device currently
            # falls back to the ambient flag before materialization.
            if getattr(a, "_pending_host_copy", False):
                return "cpu"
            if int(getattr(a, "placement_backend", -1)) >= 0:
                backend, index = jt.core.dispatch_context([a])
                return self._dev2str(
                    "cpu" if backend == "cpu" else f"{backend}:{index}"
                )
            # Preserve the native legacy tensor's own CUDA index.
            return self._dev2str(a.device)
        if location == "disk":
            raise NotImplementedError(
                "JittorBackend cannot determine the execution device of a "
                "tensor swapped to disk."
            )
        raise ValueError(f"Unsupported Jittor tensor location: {location!r}")

    def device_move(self, a: Tensor, dev: Any) -> Tensor:
        target = self._dev2str(dev)
        device_id = -1 if target == "cpu" else int(target.split(":", 1)[1])
        if target != "cpu":
            if device_id < 0:
                raise IndexError("GPU index must be non-negative")
            if not jt.compiler.has_cuda:
                raise RuntimeError(
                    "Cannot move a tensor to GPU in a CPU-only Jittor build"
                )
            if device_id >= int(jt.get_device_count()):
                raise IndexError(f"GPU index {device_id} is not visible to Jittor")
        if target == self.device(a) and a.location() != "none":
            return a
        # Both native paths create differentiable device_copy nodes without
        # moving the source Var. Public to_device accepts CUDA indices only;
        # cpu() owns the internal -1 target and its pending-host marker.
        # Even a same-device lazy Var needs the copy to pin its placement:
        # otherwise pending scalar-derived constants can follow another GPU.
        if target != "cpu":
            return a.to_device(device_id)
        return a.cpu()

    def _dev2str(self, dev: Any) -> str:
        if isinstance(dev, str):
            if dev in ("cpu", "cpu:0"):
                return "cpu"
            if dev == "cuda":
                return "gpu:0"
            if dev.startswith("cuda:") or dev.startswith("gpu:"):
                index = dev.split(":", 1)[1]
                return f"gpu:{int(index)}"
        raise ValueError(f"Unsupported Jittor device: {dev!r}")

    def _str2dev(self, str_: str) -> str:
        return self._dev2str(str_)


__all__ = ["JittorBackend"]
