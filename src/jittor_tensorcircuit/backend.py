"""TensorCircuit backend implemented with Jittor tensors."""

from functools import reduce
from operator import mul
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import jittor as jt
import numpy as np
from tensorcircuit.backends.abstract_backend import ExtendedBackend
from tensornetwork.backends.abstract_backend import AbstractBackend

Tensor = Any
ArgNums = Union[int, Sequence[int]]


def _shape(shape: Union[int, Sequence[int]]) -> Tuple[int, ...]:
    if isinstance(shape, int):
        return (shape,)
    return tuple(int(i) for i in shape)


def _dtype_name(dtype: Any, default: str) -> str:
    if dtype is None:
        return default
    name = str(dtype)
    if name.startswith("<class 'numpy."):
        name = name.split("numpy.", 1)[1].split("'", 1)[0]
    if name.startswith("jittor.") or name.startswith("numpy."):
        name = name.split(".")[-1]
    return name


def _global_dtype(real: bool = False) -> str:
    from tensorcircuit import cons

    return cons.rdtypestr if real else cons.dtypestr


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
        return jt.tensordot(a, b, dims=axes)

    def reshape(self, tensor: Tensor, shape: Sequence[Tensor]) -> Tensor:
        target = _shape(shape)
        # Jittor represents mathematical scalars as one-element vectors.
        return tensor.reshape(target or (1,))

    def transpose(
        self, tensor: Tensor, perm: Optional[Sequence[int]] = None
    ) -> Tensor:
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
        if max_truncation_error is not None:
            raise NotImplementedError(
                "JittorBackend does not yet support error-based SVD truncation."
            )
        left_dims = tuple(tensor.shape[:pivot_axis])
        right_dims = tuple(tensor.shape[pivot_axis:])
        matrix = tensor.reshape((reduce(mul, left_dims), reduce(mul, right_dims)))
        u, s, vh = jt.linalg.svd(matrix, full_matrices=False)
        keep = (
            len(s)
            if max_singular_values is None
            else min(max_singular_values, len(s))
        )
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
        q, r = jt.linalg.qr(matrix)
        if non_negative_diagonal:
            phases = jt.sign(jt.diagonal(r))
            q = q * phases
            r = phases.reshape((-1, 1)) * r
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
        qh, rh = jt.linalg.qr(jt.conj(matrix).transpose((1, 0)))
        r = jt.conj(rh).transpose((1, 0))
        q = jt.conj(qh).transpose((1, 0))
        if non_negative_diagonal:
            phases = jt.sign(jt.diagonal(r))
            r = r * phases
            q = jt.conj(phases).reshape((-1, 1)) * q
        center = r.shape[1]
        return r.reshape(left_dims + (center,)), q.reshape((center,) + right_dims)

    def shape_concat(self, values: Sequence[Tensor], axis: int) -> Tensor:
        tensors = [self.convert_to_tensor(v, dtype="int32") for v in values]
        return jt.concat(tensors, dim=axis)

    def shape_tensor(self, tensor: Tensor) -> Tensor:
        return jt.array(self.shape_tuple(tensor), dtype="int32")

    def shape_tuple(self, tensor: Tensor) -> Tuple[Optional[int], ...]:
        shape = tuple(int(i) for i in tensor.shape)
        if shape == (1,):
            return ()
        return shape

    def sparse_shape(self, tensor: Tensor) -> Any:
        return self.shape_tensor(tensor)

    def shape_prod(self, values: Tensor) -> Tensor:
        if isinstance(values, jt.Var):
            return values.prod()
        return reduce(mul, values, 1)

    def sqrt(self, tensor: Tensor) -> Tensor:
        return jt.sqrt(tensor)

    def convert_to_tensor(
        self, tensor: Tensor, dtype: Optional[str] = None
    ) -> Tensor:
        result = tensor if self.is_tensor(tensor) else jt.array(tensor)
        if dtype is not None:
            result = self.cast(result, dtype)
        return result

    def outer_product(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return jt.outer(tensor1, tensor2)

    def einsum(
        self, expression: str, *tensors: Tensor, optimize: bool = True
    ) -> Tensor:
        del optimize
        return jt.einsum(expression, *tensors)

    def norm(self, tensor: Tensor) -> Tensor:
        return jt.norm(tensor)

    def eye(
        self, N: int, dtype: Optional[Any] = None, M: Optional[int] = None
    ) -> Tensor:
        shape = (N, N if M is None else M)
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
        if seed is not None:
            jt.set_global_seed(seed)
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        if dtype_name.startswith("complex"):
            real_dtype = "float" + dtype_name[-2:]
            return jt.complex(
                jt.randn(*shape, dtype=real_dtype),
                jt.randn(*shape, dtype=real_dtype),
            )
        return jt.randn(*shape, dtype=dtype_name)

    def random_uniform(
        self,
        shape: Tuple[int, ...],
        boundaries: Optional[Tuple[float, float]] = (0.0, 1.0),
        dtype: Optional[Any] = None,
        seed: Optional[int] = None,
    ) -> Tensor:
        if seed is not None:
            jt.set_global_seed(seed)
        low, high = boundaries or (0.0, 1.0)
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        return jt.rand(*shape, dtype=dtype_name) * (high - low) + low

    def conj(self, tensor: Tensor) -> Tensor:
        return jt.conj(tensor)

    def eigh(self, matrix: Tensor) -> Tuple[Tensor, Tensor]:
        return jt.linalg.eigh(matrix)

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
        return tensor1 * tensor2

    def broadcast_left_multiplication(
        self, tensor1: Tensor, tensor2: Tensor
    ) -> Tensor:
        return tensor1 * tensor2

    def sin(self, tensor: Tensor) -> Tensor:
        return jt.sin(tensor)

    def cos(self, tensor: Tensor) -> Tensor:
        return jt.cos(tensor)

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
        return tensor.sum(dim=axis, keepdims=keepdims)

    def matmul(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return jt.matmul(tensor1, tensor2)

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
        return jt.sign(tensor)

    def power(self, a: Tensor, b: Union[Tensor, float]) -> Tensor:
        return a**b

    def item(self, tensor: Tensor) -> Union[float, int, complex]:
        return tensor.item()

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
        return jt.real(a) if "complex" in self.dtype(a) else a

    def imag(self, a: Tensor) -> Tensor:
        return jt.imag(a) if "complex" in self.dtype(a) else jt.zeros_like(a)

    def dtype(self, a: Tensor) -> str:
        return str(a.dtype)

    def numpy(self, a: Tensor) -> np.ndarray:
        return a.numpy()

    def i(self, dtype: Any = None) -> Tensor:
        return jt.array(1j, dtype=_dtype_name(dtype, _global_dtype()))

    def det(self, a: Tensor) -> Tensor:
        return jt.linalg.det(a)

    def stack(self, a: Sequence[Tensor], axis: int = 0) -> Tensor:
        return jt.stack(a, dim=axis)

    def concat(self, a: Sequence[Tensor], axis: int = 0) -> Tensor:
        return jt.concat(a, dim=axis)

    def tile(self, a: Tensor, rep: Sequence[int]) -> Tensor:
        return jt.tile(a, tuple(rep))

    def mean(
        self,
        a: Tensor,
        axis: Optional[Sequence[int]] = None,
        keepdims: bool = False,
    ) -> Tensor:
        return a.mean(dim=axis, keepdims=keepdims)

    def std(
        self,
        a: Tensor,
        axis: Optional[Sequence[int]] = None,
        keepdims: bool = False,
    ) -> Tensor:
        return a.std(dim=axis, keepdims=keepdims)

    def size(self, a: Tensor) -> int:
        return reduce(mul, a.shape, 1)

    def is_tensor(self, a: Any) -> bool:
        return isinstance(a, jt.Var)

    def cast(self, a: Tensor, dtype: Union[str, Any]) -> Tensor:
        dtype_name = _dtype_name(dtype, _global_dtype())
        a = self.convert_to_tensor(a)
        if "complex" in self.dtype(a) and "complex" not in dtype_name:
            a = jt.real(a)
        return a.astype(dtype_name)

    def arange(
        self, start: int, stop: Optional[int] = None, step: int = 1
    ) -> Tensor:
        if stop is None:
            start, stop = 0, start
        return jt.arange(start, stop, step)

    def set_random_state(
        self, seed: Optional[int] = None, get_only: bool = False
    ) -> np.random.Generator:
        generator = np.random.default_rng(seed)
        if not get_only:
            self.g = generator
        return generator

    def stateful_randn(
        self,
        g: np.random.Generator,
        shape: Union[int, Sequence[int]] = 1,
        mean: float = 0,
        stddev: float = 1,
        dtype: Optional[str] = None,
    ) -> Tensor:
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        data = g.normal(mean, stddev, size=_shape(shape)).astype(dtype_name)
        return jt.array(data)

    def stateful_randu(
        self,
        g: np.random.Generator,
        shape: Union[int, Sequence[int]] = 1,
        low: float = 0,
        high: float = 1,
        dtype: Optional[str] = None,
    ) -> Tensor:
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        data = g.uniform(low, high, size=_shape(shape)).astype(dtype_name)
        return jt.array(data)

    def stateful_randc(
        self,
        g: np.random.Generator,
        a: Union[int, Sequence[int], Tensor],
        shape: Union[int, Sequence[int]],
        p: Optional[Union[Sequence[float], Tensor]] = None,
    ) -> Tensor:
        values = np.arange(a) if isinstance(a, int) else np.asarray(self.numpy(a))
        probabilities = None if p is None else np.asarray(p)
        return jt.array(g.choice(values, size=_shape(shape), p=probabilities))

    def stop_gradient(self, a: Tensor) -> Tensor:
        return a.detach()

    def grad(
        self, f: Callable[..., Any], argnums: ArgNums = 0, has_aux: bool = False
    ) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            value, gradients = self.value_and_grad(f, argnums, has_aux)(
                *args, **kwargs
            )
            if has_aux:
                return gradients, value[1]
            return gradients

        return wrapper

    def value_and_grad(
        self, f: Callable[..., Any], argnums: ArgNums = 0, has_aux: bool = False
    ) -> Callable[..., Tuple[Any, Any]]:
        def wrapper(*args: Any, **kwargs: Any) -> Tuple[Any, Any]:
            result = f(*args, **kwargs)
            value = result[0] if has_aux else result
            indices = (argnums,) if isinstance(argnums, int) else tuple(argnums)
            targets = [args[i] for i in indices]
            gradients = jt.grad(value, targets)
            if isinstance(argnums, int):
                gradients = gradients[0]
            return result, gradients

        return wrapper

    def jit(
        self,
        f: Callable[..., Any],
        static_argnums: Optional[ArgNums] = None,
        jit_compile: Optional[bool] = None,
        **kwargs: Any,
    ) -> Callable[..., Any]:
        del static_argnums, jit_compile, kwargs
        return f

    def vmap(
        self,
        f: Callable[..., Any],
        vectorized_argnums: ArgNums = 0,
    ) -> Callable[..., Any]:
        indices = (
            (vectorized_argnums,)
            if isinstance(vectorized_argnums, int)
            else tuple(vectorized_argnums)
        )

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            size = args[indices[0]].shape[0]
            outputs = []
            for i in range(size):
                sliced = tuple(
                    arg[i] if j in indices else arg for j, arg in enumerate(args)
                )
                outputs.append(f(*sliced, **kwargs))
            return self.tree_map(lambda *xs: self.stack(xs), *outputs)

        return wrapper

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
        return branches[int(index.item())]()

    def device(self, a: Tensor) -> str:
        del a
        return "gpu:0" if jt.flags.use_cuda else "cpu"

    def device_move(self, a: Tensor, dev: Any) -> Tensor:
        del dev
        return a


__all__ = ["JittorBackend"]
