"""TensorCircuit backend implemented with Jittor tensors."""

from functools import reduce
import io
from operator import index as integer_index, mul
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import jittor as jt
import numpy as np
from jittor.sparse import SparseCSR, SparseVar
from scipy.sparse import coo_matrix
from tensorcircuit.backends.abstract_backend import ExtendedBackend
from tensornetwork.backends.abstract_backend import AbstractBackend

from . import _acl, _acl_scans
from ._autodiff import _Autodiff
from ._contraction import _Contraction, _tensordot_plan as _tensordot_plan
from ._device import _Device
from ._linalg import _LinearAlgebra, _RegularizedQR as _RegularizedQR
from ._native_random import (
    is_native_generator,
    make_native_generator,
    native_randc,
    native_randn,
    native_randu,
    physical_draw,
    random_shape,
)
from ._native_vmap import (
    align_batched,
    is_batched_var,
    is_native_vmap_active,
    unwrap_batched,
    wrap_batched,
)
from ._optimizer import jittor_optimizer
from ._sparse import _BatchedSparse, _Sparse
from ._types import JITTOR_TENSOR_TYPES, ArgNums as ArgNums, Tensor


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
    if name in ("32", "64"):
        name = f"float{name}"
    return name


def _global_dtype(real: bool = False) -> str:
    from tensorcircuit import cons

    return cons.rdtypestr if real else cons.dtypestr


def _tensor_input_dtype(value: Any) -> Optional[str]:
    """Infer input dtypes without narrowing tensors, integers or NumPy scalars."""
    if isinstance(value, (np.ndarray, np.generic, *JITTOR_TENSOR_TYPES)):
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
    if isinstance(value, JITTOR_TENSOR_TYPES):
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


def _physical_axis(axis: int, rank: int, depth: int) -> int:
    """Normalize before shifting so invalid axes cannot select a batch."""
    axis = integer_index(axis)
    if not -rank <= axis < rank:
        raise ValueError("axis is out of range for the logical tensor")
    return depth + axis % rank


def _broadcast_operands(
    *values: Tensor,
) -> Tuple[Tuple[Tensor, ...], Tuple[int, ...]]:
    """Right-align logical dimensions independently of the batch prefix."""
    tensors, levels, batch = align_batched(*values)
    shapes = [tuple(t.shape)[len(levels) :] for t in tensors]
    target = tuple(np.broadcast_shapes(*shapes))
    result = []
    for tensor, shape in zip(tensors, shapes):
        if shape != target:
            padded = (1,) * (len(target) - len(shape)) + shape
            tensor = _acl.acl_complex_expand(
                tensor.reshape(batch + padded), batch + target
            )
        result.append(tensor)
    return tuple(result), levels


def _check_integer_divisor(divisor: Tensor, output_dtype: str) -> None:
    """Enforce PyTorch's exception contract before native integer division.

    Legacy cores can crash at zero; newer cores return NumPy-style zeros.
    """
    divisor, _ = unwrap_batched(divisor)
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


class JittorBackend(
    _Contraction,
    _LinearAlgebra,
    _Sparse,
    _Autodiff,
    _Device,
    AbstractBackend,
    ExtendedBackend,
):
    """Jittor implementation of the TensorNetwork and TensorCircuit backend APIs."""

    def __init__(self) -> None:
        super().__init__()
        self.name = "jittor"

    # TensorNetwork primitives
    def reshape(self, tensor: Tensor, shape: Sequence[Tensor]) -> Tensor:
        return tensor.reshape(_shape(shape))

    def transpose(self, tensor: Tensor, perm: Optional[Sequence[int]] = None) -> Tensor:
        if perm is None:
            perm = tuple(reversed(range(len(tensor.shape))))
        if not perm:
            return tensor
        return _acl.acl_transpose(tensor, tuple(perm))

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
        return _acl.acl_getitem(tensor, slices)

    def shape_concat(self, values: Sequence[Tensor], axis: int) -> Tensor:
        if not any(self.is_tensor(v) for v in values):
            # Host shape pieces stay on the host: TensorNetwork feeds the
            # result straight to reshape, which would read a device copy back.
            return np.concatenate(
                [np.asarray(v, dtype=np.int64).reshape(-1) for v in values], axis
            )
        tensors = [self.convert_to_tensor(v, dtype="int32") for v in values]
        return self.concat(tensors, axis)

    def shape_tensor(self, tensor: Tensor) -> Tensor:
        # Shapes are host metadata. A device vector made TensorNetwork's edge
        # flattening synchronize on every reshape and refuse step capture.
        return np.asarray(self.shape_tuple(tensor), dtype=np.int32)

    def shape_tuple(self, tensor: Tensor) -> Tuple[Optional[int], ...]:
        if isinstance(tensor, JITTOR_TENSOR_TYPES):
            # Var and BatchedVar already expose Python integer dimensions.
            # TensorNetwork queries these metadata repeatedly while building
            # edges; avoid a Python generator/int conversion for every axis.
            return tuple(tensor.shape)
        return tuple(int(i) for i in tensor.shape)

    def shape_prod(self, values: Tensor) -> Tensor:
        if self.is_tensor(values):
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
        # jt.array reads Var values as host constants, severing the AD graph.
        # Promote the entire tree before stacking so mixed rows agree on dtype.
        if isinstance(tensor, (list, tuple)) and any(
            self.is_tensor(item) for item in self.tree_flatten(tensor)[0]
        ):
            return self.stack([self.convert_to_tensor(item, dtype) for item in tensor])
        return jt.array(tensor, dtype=None if dtype is None else _dtype_name(dtype, ""))

    def eye(
        self, N: int, dtype: Optional[Any] = None, M: Optional[int] = None
    ) -> Tensor:
        shape = (int(N), int(N if M is None else M))
        return jt.init.eye(shape, _dtype_name(dtype, _global_dtype()))

    def ones(self, shape: Sequence[int], dtype: Optional[Any] = None) -> Tensor:
        name = _dtype_name(dtype, _global_dtype())
        if _acl.is_acl_active() and name.startswith("complex"):
            return _acl.acl_complex_expand(jt.array(1 + 0j, dtype=name), _shape(shape))
        return jt.ones(_shape(shape), dtype=name)

    def zeros(self, shape: Sequence[int], dtype: Optional[Any] = None) -> Tensor:
        name = _dtype_name(dtype, _global_dtype())
        if _acl.is_acl_active() and name.startswith("complex"):
            return _acl.acl_complex_expand(jt.array(0 + 0j, dtype=name), _shape(shape))
        return jt.zeros(_shape(shape), dtype=name)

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
        levels, shape = random_shape(_shape(shape))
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
            result = jt.array(np.asarray(data, dtype=dtype_name), dtype=dtype_name)
        elif dtype_name.startswith("complex"):
            scale = 1.0 / np.sqrt(2.0)
            result = jt.nn.view_as_complex(
                jt.stack(
                    [
                        physical_draw(jt.randn, shape, dtype="float32") * scale,
                        physical_draw(jt.randn, shape, dtype="float32") * scale,
                    ],
                    dim=-1,
                )
            )
        else:
            result = physical_draw(jt.randn, shape, dtype=dtype_name)
        return wrap_batched(result, levels)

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
        levels, shape = random_shape(_shape(shape))
        if seed is not None or dtype_name in ("float64", "complex128"):
            generator = np.random.default_rng(seed)
            data = generator.uniform(low, high, size=shape)
            if dtype_name.startswith("complex"):
                data = data + 1j * generator.uniform(low, high, size=shape)
            result = jt.array(np.asarray(data, dtype=dtype_name), dtype=dtype_name)
        elif dtype_name == "complex64":
            real = physical_draw(jt.rand, shape, dtype="float32") * (high - low) + low
            imag = physical_draw(jt.rand, shape, dtype="float32") * (high - low) + low
            result = jt.nn.view_as_complex(jt.stack([real, imag], dim=-1))
        else:
            unit = physical_draw(jt.rand, shape, dtype=dtype_name)
            result = unit * (high - low) + low
        return wrap_batched(result, levels)

    def conj(self, tensor: Tensor) -> Tensor:
        if _acl.is_acl_tensors((tensor,)):
            if self.dtype(tensor) in _acl.WIDE:
                return _acl.acl_cpu(jt.conj, tensor)
            if self.dtype(tensor) == "complex64":
                physical, levels = unwrap_batched(tensor)
                return wrap_batched(physical.conj(), levels)
            return tensor
        return jt.conj(tensor)

    def addition(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return tensor1 + tensor2

    def subtraction(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return tensor1 - tensor2

    def multiply(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return tensor1 * tensor2

    def divide(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        return _acl.acl_complex_div(tensor1, tensor2)

    truediv = divide

    def broadcast_to(self, tensor: Tensor, shape: Sequence[int]) -> Tensor:
        return _acl.acl_complex_expand(tensor, shape)

    def index_update(self, tensor: Tensor, mask: Tensor, assignee: Tensor) -> Tensor:
        return self.where(mask, assignee, tensor)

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
        return _acl.acl_cpu(jt.asin, a) if _acl.is_acl_tensors((a,)) else jt.asin(a)

    def asinh(self, a: Tensor) -> Tensor:
        _require_real(a, "asinh")
        return jt.asinh(a)

    def atan(self, a: Tensor) -> Tensor:
        _require_real(a, "atan")
        return jt.atan(a)

    def atan2(self, y: Tensor, x: Tensor) -> Tensor:
        y, x = self.convert_to_tensor(y), self.convert_to_tensor(x)
        _require_real(y, "atan2")
        _require_real(x, "atan2")
        (y, x), levels = _broadcast_operands(y, x)
        return wrap_batched(jt.atan2(y, x), levels)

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
        if _acl.is_acl_tensors((tensor,)):
            t, levels = unwrap_batched(tensor)
            dims = tuple(i + len(levels) for i in axes)
            if str(t.dtype) in _acl.WIDE + ("complex64",):
                return wrap_batched(_acl.acl_sum(t, dims, keepdims), levels)
        return tensor.sum(axes, keepdims=keepdims)

    def abs(self, tensor: Tensor) -> Tensor:
        return _acl.acl_complex_abs(tensor)

    def sign(self, tensor: Tensor) -> Tensor:
        dtype = self.dtype(tensor)
        if "complex" in dtype:
            raise NotImplementedError("sign does not support complex tensors")
        if dtype == "float64" and _acl.is_acl_tensors((tensor,)):
            return _acl.acl_cpu(self.sign, tensor)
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
        wide = {"float64", "complex128"}
        target = (
            "complex128"
            if wide & {self.dtype(base), self.dtype(exponent)}
            else "complex64"
        )
        (base, exponent), levels = _broadcast_operands(
            self.cast(base, target), self.cast(exponent, target)
        )
        shape = tuple(base.shape)
        zero = base == 0
        # Preserve the native higher-order graph for nonzero inputs. Only a
        # zero-base result needs a backward guard; the constant where branch
        # otherwise silently supplies zero instead of Torch's singular AD.
        guard_zero = (
            not jt.flags.no_grad
            and not (base.is_stop_grad() and exponent.is_stop_grad())
            and bool(zero.any().item())
        )
        result = jt.exp(
            exponent * jt.log(_acl.acl_where(zero, jt.ones_like(base), base))
        )
        # Torch semantics at a zero base: 0**0 == 1, 0**b == 0 for Re(b) > 0,
        # and a non-finite value otherwise.
        nan = jt.array(np.full(shape, complex(np.nan, np.nan), target), dtype=target)
        at_zero = _acl.acl_where(
            exponent == 0,
            jt.ones_like(base),
            _acl.acl_where(exponent.real > 0, jt.zeros_like(base), nan),
        )
        result = _acl.acl_where(zero, at_zero, result)
        if guard_zero:
            result = _ZeroBasePowerGuard.apply(result)
        return wrap_batched(result.reshape(shape), levels)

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
        physical, levels = unwrap_batched(a)
        return wrap_batched(physical.clone(), levels)

    def zeros_like(self, a: Tensor, dtype: Optional[str] = None) -> Tensor:
        result = jt.zeros_like(a)
        return result if dtype is None else self.cast(result, dtype)

    def ones_like(self, a: Tensor, dtype: Optional[str] = None) -> Tensor:
        result = jt.ones_like(a)
        return result if dtype is None else self.cast(result, dtype)

    def real(self, a: Tensor) -> Tensor:
        # Native properties preserve every active batching level without
        # depending on the optional Torch alias installation.
        if "complex" not in self.dtype(a):
            return a
        if self.dtype(a) == "complex128" and _acl.is_acl_tensors((a,)):
            # The generic real-view fallback migrates the live source.
            return _acl.acl_cpu(lambda t: t.real, a)
        # Preserve the measurement subclass used for Pauli accumulation.
        value = a.real
        return value if hasattr(type(value), "_live_terms") else _acl.acl_device(value)

    def imag(self, a: Tensor) -> Tensor:
        return a.imag if "complex" in self.dtype(a) else jt.zeros_like(a)

    def dtype(self, a: Tensor) -> str:
        return str(a.dtype)

    def numpy(self, a: Tensor) -> Any:
        if isinstance(a, np.ndarray):
            return a
        if isinstance(a, _BatchedSparse):
            raise NotImplementedError(
                "Return to_dense(a) from native vmap before converting to NumPy"
            )
        if isinstance(a, SparseCSR):
            a = a.to_coo()
        if isinstance(a, SparseVar):
            indices = a.indices.numpy()
            values = a.values.numpy()
            return coo_matrix((values, (indices[0], indices[1])), shape=tuple(a.shape))
        return a.numpy()

    def i(self, dtype: Any = None) -> Tensor:
        return jt.array(1j, dtype=_dtype_name(dtype, _global_dtype()))

    def stack(self, a: Sequence[Tensor], axis: int = 0) -> Tensor:
        if axis in (0, -1) and isinstance(a, (list, tuple)) and len(a) > 1:
            from ._auto_pauli import stack_measurements

            result = stack_measurements(a)
            if result is not None:
                return result
        if any(is_batched_var(item) for item in a):
            tensors, levels, _ = align_batched(*a)
            dim = _physical_axis(axis, len(a[0].shape) + 1, len(levels))
            return wrap_batched(_acl.acl_sequence(jt.stack, list(tensors), dim), levels)
        return _acl.acl_sequence(jt.stack, a, axis)

    def concat(self, a: Sequence[Tensor], axis: int = 0) -> Tensor:
        if any(is_batched_var(item) for item in a):
            tensors, levels, _ = align_batched(*a)
            dim = _physical_axis(axis, len(a[0].shape), len(levels))
            return wrap_batched(
                _acl.acl_sequence(jt.concat, list(tensors), dim), levels
            )
        return _acl.acl_sequence(jt.concat, a, axis)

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
        tiled = _acl.acl_complex_expand(a.reshape(interleaved), target)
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
            return _acl.acl_complex_expand(
                jt.array(empty_value, dtype=self.dtype(a)), output_shape
            )
        if _acl.is_acl_tensors((a,)) and self.dtype(a) in _acl.WIDE + ("complex64",):
            return self.divide(self.sum(a, axes, keepdims), count)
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
        if is_batched_var(a):
            physical, levels = unwrap_batched(a)
            if not axes:
                # Give logical scalars one singleton reduction axis. Passing
                # empty dims to the core would also reduce the batch prefix.
                physical = physical.unsqueeze(-1)
                axes = (0,)
                keepdims = False
            shifted = tuple(len(levels) + dim for dim in axes)
            return wrap_batched(self.std(physical, shifted, keepdims), levels)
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
        physical, levels = unwrap_batched(a)
        dim = _physical_axis(axis, len(a.shape), len(levels))
        if _acl.is_acl_tensors((physical,)):
            return wrap_batched(_acl_scans.stable_indices((physical,), dim), levels)
        indices, _ = jt.argsort(physical, dim=dim)
        return wrap_batched(indices.int64(), levels)

    def sort(self, a: Tensor, axis: int = -1) -> Tensor:
        physical, levels = unwrap_batched(a)
        dim = _physical_axis(axis, len(a.shape), len(levels))
        values, _ = jt.sort(physical, dim=dim)
        return wrap_batched(values, levels)

    def top_k(self, a: Tensor, k: int) -> Tuple[Tensor, Tensor]:
        physical, levels = unwrap_batched(a)
        dim = _physical_axis(-1, len(a.shape), len(levels))
        values, indices = jt.topk(physical, k, dim=dim)
        return wrap_batched(values, levels), wrap_batched(indices.int64(), levels)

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
        tensors, levels, batch = align_batched(*tensors)
        if not ndim:
            zero = jt.array(0, dtype="int64")
            return wrap_batched(zero.broadcast(batch) if levels else zero, levels)
        axis = len(levels) + axis % ndim
        shape = batch + shape
        ndim = len(shape)
        if _acl.is_acl_tensors(tensors) and 0 not in shape:
            return wrap_batched(_acl_scans.stable_indices(tensors, axis), levels)
        indices = jt.index(shape, axis).int64()
        if 0 in shape:
            return wrap_batched(indices, levels)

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
        return wrap_batched(indices, levels)

    def unique_with_counts(self, a: Tensor, **kws: Any) -> Tuple[Tensor, Tensor]:
        del kws
        if is_batched_var(a):
            raise NotImplementedError(
                "unique_with_counts has data-dependent output shapes in native vmap"
            )
        values, _, counts = jt.unique(
            a,
            return_inverse=True,
            return_counts=True,
        )
        return values, counts.int64()

    def sigmoid(self, a: Tensor) -> Tensor:
        return jt.sigmoid(a)

    def relu(self, a: Tensor) -> Tensor:
        physical, levels = unwrap_batched(a)
        return wrap_batched(jt.nn.relu(physical), levels)

    def softmax(self, a: Tensor, axis: Optional[int] = None) -> Tensor:
        physical, levels = unwrap_batched(a)
        shape = tuple(physical.shape)
        if axis is None:
            physical = physical.reshape(shape[: len(levels)] + (-1,))
            dim = len(levels)
        else:
            dim = _physical_axis(axis, len(a.shape), len(levels))
        result = jt.nn.softmax(physical, dim=dim).reshape(shape)
        return wrap_batched(result, levels)

    def onehot(self, a: Tensor, num: int) -> Tensor:
        physical, levels = unwrap_batched(a)
        indices = physical.int64()
        if len(indices.shape) == 0:
            return (jt.arange(num, dtype="int64") == indices).int64()
        return wrap_batched(jt.nn.one_hot(indices, num), levels)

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
        if _acl.is_acl_tensors((a,)):
            physical, levels = unwrap_batched(a)
            device = jt.core.dispatch_context([physical])[1]
            scan = _acl_scans.ACLScan(dim + len(levels), device)
            return wrap_batched(scan(_acl._dense(physical)), levels)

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
        return isinstance(a, JITTOR_TENSOR_TYPES)

    def cast(self, a: Tensor, dtype: Union[str, Any]) -> Tensor:
        dtype_name = _dtype_name(dtype, _global_dtype())
        if not self.is_tensor(a):
            # Preserve convert_to_tensor's Python scalar precision and int64
            # bounds, but upload only the final dtype (including gate constants).
            host = np.asarray(a, dtype=_tensor_input_dtype(a))
            if host.dtype.kind not in "buifc":
                raise TypeError(f"Unsupported host tensor dtype: {host.dtype}")
            if host.dtype.kind == "c" and "complex" not in dtype_name:
                host = host.real
            return jt.array(
                host.astype(dtype_name, copy=False, order="C"), dtype=dtype_name
            )
        if self.dtype(a) == dtype_name:
            return a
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
        if _acl.is_acl_tensors((x, y)):
            return _acl.acl_cpu(jt.fmod, x, y).cast(output_dtype)
        return jt.fmod(x, y)

    def floor_divide(self, x: Tensor, y: Tensor) -> Tensor:
        x = self.convert_to_tensor(x)
        y = self.convert_to_tensor(y)
        output_dtype = _division_output_dtype(x, y)
        _check_integer_divisor(y, output_dtype)

        # refactor-2.0 already floors native division, including integer inputs.
        if _acl.is_acl_tensors((x, y)):
            return _acl.acl_cpu(jt.floor_divide, x, y).cast(output_dtype)
        return jt.floor_divide(x, y).cast(output_dtype)

    def floor(self, a: Tensor) -> Tensor:
        return jt.floor(a)

    def clip(self, a: Tensor, a_min: Tensor, a_max: Tensor) -> Tensor:
        bounds = (a, a_min, a_max)
        if any(is_batched_var(x) for x in bounds):
            operands, levels = _broadcast_operands(
                *(self.convert_to_tensor(x) for x in bounds if x is not None)
            )
            lower = operands[1] if a_min is not None else None
            upper = operands[-1] if a_max is not None else None
            return wrap_batched(jt.clamp(operands[0], lower, upper), levels)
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
        a, levels = unwrap_batched(a)
        if bool((a < 0).any().item()):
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
        return wrap_batched(count, levels)

    def any(self, a: Tensor) -> Any:
        if is_batched_var(a):
            physical, levels = unwrap_batched(a)
            axes = tuple(range(len(levels), len(physical.shape)))
            result = jt.any(physical, axes) if axes else physical.cast("bool")
            return wrap_batched(result, levels)
        return jt.any(a)

    def all(self, a: Tensor, axis: Optional[Sequence[int]] = None) -> Any:
        if is_batched_var(a):
            physical, levels = unwrap_batched(a)
            axes = tuple(len(levels) + dim for dim in _reduction_axes(a, axis))
            result = jt.all(physical, axes) if axes else physical.cast("bool")
            return wrap_batched(result, levels)
        if axis is None:
            return jt.all(a)
        return jt.all(a, tuple(axis))

    def probability_sample(
        self, shots: int, p: Tensor, status: Optional[Tensor] = None, g: Any = None
    ) -> Tensor:
        """Keep normalization, cumulative masses and search thresholds in float64."""
        p = self.convert_to_tensor(p)
        dtype = self.dtype(p)
        if status is None and (
            dtype == "float32" or (is_native_vmap_active() and dtype == "float64")
        ):
            # Draw before widening: TensorCircuit uses two columns for large
            # single-precision distributions to resolve small probabilities.
            two_columns = dtype == "float32" and p.shape[0] > 4096
            shape = (shots, 2) if two_columns else (shots,)
            if g is None:
                status = self.implicit_randu(shape=shape, dtype=dtype)
            else:
                status = self.stateful_randu(g, shape=shape, dtype=dtype)
        if dtype == "float32":
            p = self.cast(p, "float64")
        if status is not None and (is_batched_var(p) or is_batched_var(status)):
            status = self.convert_to_tensor(status, dtype="float64")
            (weights, uniforms), levels, _ = align_batched(p, status)
            if len(status.shape) == 1:
                cumulative = self.cumsum(weights, axis=-1)
                thresholds = cumulative[..., -1:] * (1.0 - uniforms)
                return self.searchsorted(
                    wrap_batched(cumulative, levels), wrap_batched(thresholds, levels)
                )
            # TensorCircuit owns the two-column block selection policy.
            p = wrap_batched(weights, levels)
            status = wrap_batched(uniforms, levels)
        elif dtype == "float32" and status is not None:
            status = self.cast(status, "float64")
            if len(status.shape) == 1:
                # Match ExtendedBackend's normalization and endpoint rounding.
                cumulative = self.cumsum(p / self.sum(p))
                indices = self.searchsorted(cumulative, cumulative[-1] * (1.0 - status))
                # Gathering from arange would only convert the indices to int32.
                return self.cast(indices, "int32")
        return super().probability_sample(shots, p, status, g)

    def searchsorted(self, a: Tensor, v: Tensor, side: str = "left") -> Tensor:
        a, v = self.convert_to_tensor(a), self.convert_to_tensor(v)
        if not (is_batched_var(a) or is_batched_var(v)):
            return jt.searchsorted(a, v, side=side)
        if not a.shape:
            raise ValueError("searchsorted requires a sorted axis")
        # Multi-row searches (e.g. the second stage of block sampling)
        # have one query group for each logical row of sorted values.
        prefix = tuple(a.shape)[:-1]
        if tuple(v.shape)[: len(prefix)] != prefix:
            raise ValueError("searchsorted row dimensions must match")
        (edges, queries), levels, batch = align_batched(a, v)
        rows = reduce(mul, batch + prefix, 1)
        count = reduce(mul, tuple(v.shape)[len(prefix) :], 1)
        result = jt.searchsorted(
            edges.reshape((rows, a.shape[-1])),
            queries.reshape((rows, count)),
            side=side,
        )
        return wrap_batched(result.reshape(queries.shape), levels)

    def where(
        self,
        condition: Tensor,
        x: Optional[Tensor] = None,
        y: Optional[Tensor] = None,
    ) -> Tensor:
        if x is None and y is None:
            if is_batched_var(condition):
                raise NotImplementedError(
                    "where(condition) has a data-dependent output shape in native vmap"
                )
            result = jt.where(condition)
            return tuple(result) if _acl.is_acl_tensors((condition,)) else result
        if x is None or y is None:
            raise ValueError("`x` and `y` must either both be provided or both be None")
        values = (condition, x, y)
        if any(is_batched_var(value) for value in values):
            operands, levels = _broadcast_operands(
                *(self.convert_to_tensor(value) for value in values)
            )
            return wrap_batched(
                (
                    _acl.acl_where(*operands)
                    if _acl.is_acl_tensors(operands)
                    else jt.ternary(*operands)
                ),
                levels,
            )
        result = _acl.acl_where(condition, x, y)
        if all(
            len(value.shape) == 0 if isinstance(value, jt.Var) else np.ndim(value) == 0
            for value in values
        ):
            return result.reshape(())
        return result

    def repeat(self, a: Any, repeats: Any, axis: Optional[int] = None) -> Any:
        if is_batched_var(a):
            physical, levels = unwrap_batched(a)
            if axis is None:
                batch = tuple(physical.shape)[: len(levels)]
                physical = physical.reshape(batch + (self.size(a),))
                dim = len(levels)
            else:
                dim = _physical_axis(axis, len(a.shape), len(levels))
            result = jt.repeat_interleave(physical, repeats, dim=dim)
            return wrap_batched(result, levels)
        return jt.repeat_interleave(a, repeats, dim=axis)

    def gather1d(self, operand: Tensor, indices: Tensor) -> Tensor:
        if is_batched_var(operand) or is_batched_var(indices):
            return self.gather(operand, indices, axis=0)
        if _acl.is_acl_tensors((operand, indices)):
            return self.gather(operand, indices)
        return operand[indices]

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
        if _acl.is_acl_tensors((operand, indices)):
            (source, index), levels, batch = align_batched(operand, indices)
            before, after = tuple(operand.shape[:axis]), tuple(
                operand.shape[axis + 1 :]
            )
            rows, width = reduce(mul, before, 1), reduce(mul, after, 1)
            n, count = operand.shape[axis], reduce(mul, index_shape, 1)
            size = reduce(mul, batch, 1)
            index = index.reshape((size, 1, count, 1))
            index = jt.ternary(index < 0, index + n, index).broadcast(
                (size, rows, count, width)
            )
            result = _acl.acl_complex_gather(
                source.reshape((size, rows, n, width)), 2, index
            )
            return wrap_batched(
                result.reshape(batch + before + index_shape + after), levels
            )
        if is_batched_var(operand) or is_batched_var(indices):
            (source, index), levels, batch = align_batched(operand, indices)
            dim = len(levels) + axis
            # Keep one flat index axis until after reindex. Only the batch
            # and selection coordinates address the index tensor.
            count = self.size(indices)
            index = index.reshape(batch + (count,))
            index = jt.ternary(index < 0, index + operand.shape[axis], index)
            coords = [f"i{i}" for i in range(len(source.shape))]
            lookup = coords[: len(levels)] + [coords[dim]]
            coords[dim] = "@e0(" + ",".join(lookup) + ")"
            before = tuple(source.shape)[:dim]
            after = tuple(source.shape)[dim + 1 :]
            result = source.reindex(before + (count,) + after, coords, extras=[index])
            return wrap_batched(result.reshape(before + index_shape + after), levels)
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

        tail = tuple(operand.shape[index_depth:])
        (operand, indices, updates), levels, batch = align_batched(
            operand, indices, updates
        )
        grid = tuple(indices.shape)[:-1]
        count = reduce(mul, grid, 1)
        flat_indices = indices.reshape((count, index_depth))
        if _acl.is_acl_tensors((operand, indices, updates)) and index_depth:
            # Fold the addressed prefix into one row number, including batch.
            stride = reduce(mul, grid[len(batch) :], 1)
            row = (
                jt.arange(reduce(mul, batch, 1))
                .cast(indices.dtype)
                .reshape((-1, 1))
                .broadcast((reduce(mul, batch, 1), stride))
                .reshape((count,))
            )
            for i, n in enumerate(operand.shape[len(batch) : len(batch) + index_depth]):
                coord = flat_indices[:, i]
                row = row * n + jt.ternary(coord < 0, coord + n, coord)
            width = reduce(mul, tail, 1)
            index = row.reshape((count, 1)).broadcast((count, width))
            source = operand.reshape(
                (reduce(mul, operand.shape[: len(batch) + index_depth], 1), width)
            )
            data = updates.reshape((count, width))
            result = _acl.acl_complex_scatter(
                source,
                0,
                index,
                -data if mode == "sub" else data,
                "void" if mode == "update" else "add",
            )
            return wrap_batched(result.reshape(operand.shape), levels)
        flat_updates = updates.reshape((count,) + tail)
        batch_indices = tuple(
            jt.index(grid, i).cast(indices.dtype).reshape((count,))
            for i in range(len(batch))
        )
        index_tuple = batch_indices + tuple(
            flat_indices[:, i] for i in range(index_depth)
        )
        if mode == "update":
            result = operand.clone().setitem(index_tuple, flat_updates)
        else:
            if mode == "sub":
                flat_updates = -flat_updates
            result = operand.clone().setitem(index_tuple, flat_updates, "add")
        return wrap_batched(result, levels)

    def meshgrid(self, *args: Any, **kwargs: Any) -> Any:
        vectors = (
            args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
        )
        if not any(is_batched_var(v) for v in vectors):
            return jt.meshgrid(*args, **kwargs)
        indexing = kwargs.pop("indexing", "ij")
        if kwargs or indexing not in ("ij", "xy"):
            raise ValueError("meshgrid supports indexing='ij' or 'xy'")
        if any(len(v.shape) > 1 for v in vectors):
            raise ValueError("meshgrid requires scalar or vector inputs")
        tensors, levels, batch = align_batched(*vectors)
        axes = list(range(len(vectors)))
        if indexing == "xy" and len(axes) > 1:
            axes[0], axes[1] = axes[1], axes[0]
        shape = tuple(self.size(vectors[i]) for i in axes)
        grids = []
        for tensor, dim in zip(tensors, axes):
            view = [1] * len(axes)
            view[dim] = shape[dim]
            grid = tensor.reshape(batch + tuple(view)).broadcast(batch + shape)
            grids.append(wrap_batched(grid, levels))
        return tuple(grids)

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
        compiled random transforms are outside this contract. Native vmap
        draws a single physical tensor per primitive, including its batch axes.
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
        jt.graph_replay_barrier(
            "TensorCircuit random draws must advance in eager order"
        )
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        if dtype_name not in ("float32", "float64"):
            raise ValueError("stateful_randn requires float32 or float64 dtype")
        levels, size = random_shape(_shape(shape))
        if is_native_generator(g):
            result = native_randn(g, size, mean, stddev, dtype_name)
        else:
            data = g.normal(mean, stddev, size=size).astype(dtype_name)
            result = jt.array(data, dtype=dtype_name)
        return wrap_batched(result, levels)

    def stateful_randu(
        self,
        g: Any,
        shape: Union[int, Sequence[int]] = 1,
        low: float = 0,
        high: float = 1,
        dtype: Optional[str] = None,
    ) -> Tensor:
        jt.graph_replay_barrier(
            "TensorCircuit random draws must advance in eager order"
        )
        dtype_name = _dtype_name(dtype, _global_dtype(real=True))
        if dtype_name not in ("float32", "float64"):
            raise ValueError("stateful_randu requires float32 or float64 dtype")
        levels, size = random_shape(_shape(shape))
        if is_native_generator(g):
            result = native_randu(g, size, low, high, dtype_name)
        else:
            data = g.uniform(low, high, size=size).astype(dtype_name)
            result = jt.array(data, dtype=dtype_name)
        return wrap_batched(result, levels)

    def stateful_randc(
        self,
        g: Any,
        a: Union[int, Sequence[int], Tensor],
        shape: Union[int, Sequence[int]],
        p: Optional[Union[Sequence[float], Tensor]] = None,
    ) -> Tensor:
        jt.graph_replay_barrier(
            "TensorCircuit random draws must advance in eager order"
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
        if is_native_generator(g) or is_native_vmap_active():
            return native_randc(g, values, _shape(shape), p, self)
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
        index = jt.array(indices, dtype="int64")
        if _acl.is_acl_tensors((values, index)):
            return self.gather(values, index)
        return values[index]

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


__all__ = ["JittorBackend"]
