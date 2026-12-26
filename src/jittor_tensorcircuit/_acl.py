"""Jittor Ascend lowerings. Resolve placement before adapting any tensor."""

import operator
from functools import wraps
from math import prod
from typing import Any, Callable, Sequence, Tuple

import jittor as jt
import numpy as np

from ._acl_layout import (
    acl_transpose as acl_transpose,
    acl_slice as acl_slice,
    acl_getitem as acl_getitem,
)
from ._native_vmap import align_batched, unwrap_batched, wrap_batched
from ._types import JITTOR_TENSOR_TYPES, Tensor

WIDE = ("float64", "complex128")


def has_acl_backend() -> bool:
    return bool(getattr(jt.compiler, "has_acl", False))


def is_acl_active() -> bool:
    return bool(jt.flags.use_cuda) and has_acl_backend()


def is_actual_cuda() -> bool:
    return bool(jt.flags.use_cuda) and bool(getattr(jt.compiler, "is_cuda", False))


def is_acl_tensors(tensors: Sequence[Tensor]) -> bool:
    if not is_acl_active():
        return False
    physical = [unwrap_batched(t)[0] for t in tensors]
    physical = [t for t in physical if isinstance(t, jt.Var)]
    return bool(physical) and jt.core.dispatch_context(physical)[0] == "acl"


class _HostOp(jt.Function):
    """Force lazy forward and VJP execution inside the CPU dispatch scope."""

    def __init__(self, fn: Callable[..., Any], device: int):
        self.fn = fn
        self.device = device

    def execute(self, *xs: Tensor) -> Any:
        self.inputs = xs
        # Drain any pending ACL-only nodes before switching providers.
        for x in xs:
            x.sync()
        with jt.flag_scope(use_acl=0):
            result = self.fn(*(x.cpu() for x in xs))
            outputs = result if isinstance(result, (list, tuple)) else (result,)
            for y in outputs:
                y.sync()
        copies = tuple(y.to_device(self.device) for y in outputs)
        return copies if isinstance(result, (list, tuple)) else copies[0]

    def grad(self, *dys: Tensor) -> Tuple[Tensor, ...]:
        # A replay QR cotangent is intentionally first-order-only. Treat it
        # as a constant for the local VJP, preserving the outer guard.
        from ._linalg import _replay_qr

        replay = _replay_qr.get()
        active = tuple(i for i, dy in enumerate(dys) if dy is not None)
        targets = tuple(
            i
            for i, x in enumerate(self.inputs)
            if str(x.dtype).startswith(("float", "complex"))
        )
        count = len(self.inputs)
        if not active or not targets:
            return (None,) * count
        fn = self.fn
        first_order = replay

        def vjp(*values: Tensor) -> Tuple[Tensor, ...]:
            nonlocal first_order
            # Clone the primals independently. In particular, a cotangent
            # may depend on a primal, but is fixed in this *local* derivative.
            xs = [x.clone() for x in values[:count]]
            for i in targets:
                if xs[i].is_stop_grad() or not xs[i].requires_grad:
                    xs[i].start_grad()
            result = fn(*xs)
            outputs = result if isinstance(result, (list, tuple)) else (result,)

            def differentiate(seeds: Sequence[Tensor]) -> Tuple[Tensor, ...]:
                terms = []
                for index, v in zip(active, seeds):
                    y = outputs[index]
                    terms.append(
                        (y * v.conj()).real.sum()
                        if "complex" in str(y.dtype)
                        else (y * v).sum()
                    )
                loss = sum(terms[1:], terms[0])
                return tuple(jt.grad(loss, [xs[i] for i in targets]))

            seeds = values[count:]
            try:
                return differentiate(seeds)
            except RuntimeError as exc:
                if "first-order-only gradient result" not in str(exc):
                    raise
                # A rank-deficient QR can also supply a guarded cotangent
                # outside replay. Only the local VJP treats it as a constant.
                # Keep the original guard on the gradient leaving this VJP.
                first_order = True
                return differentiate([v.detach().stop_grad() for v in seeds])

        # Wrap the derivative too, so higher orders never run CPU-only
        # primitives (including LAPACK adjoints) under the ACL dispatcher.
        cotangents = [dys[i] for i in active]
        if replay:
            cotangents = [v.detach().stop_grad() for v in cotangents]
        inputs = (*self.inputs, *cotangents)
        grads = _HostOp(vjp, self.device)(*(_dense(x) for x in inputs))
        if first_order:
            for g in grads:
                g._set_first_order_only()
        by_position = dict(zip(targets, grads))
        return tuple(by_position.get(i) for i in range(count))


def _dense(x: Tensor) -> Tensor:
    # TapeOp shares storage without copying the input stride descriptor.
    if x._storage_is_contiguous():
        return x
    if str(x.dtype) in WIDE + ("complex64",) and is_acl_tensors((x,)):
        # DeviceCopy reads the strided span without migrating the source.
        # The ACL contiguous fallback would move the original view to CPU.
        return x.cpu().to_device(jt.core.dispatch_context([x])[1])
    return x.contiguous()


def acl_cpu(fn: Callable[..., Any], *args: Tensor, **kwargs: Any) -> Any:
    if not is_acl_tensors(args):
        return fn(*args, **kwargs)
    xs, levels, _ = align_batched(*args)
    device = jt.core.dispatch_context(list(xs))[1]
    result = _HostOp(lambda *vs: fn(*vs, **kwargs), device)(*(_dense(x) for x in xs))
    if isinstance(result, (list, tuple)):
        return tuple(wrap_batched(y, levels) for y in result)
    return wrap_batched(result, levels)


class _Parts(jt.Function):
    """A missing component cotangent is zero, not a SliceV2 input."""

    def execute(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        shape = tuple(x.shape)
        view = jt.nn.view_as_real(x.reshape((prod(shape),)))
        return view[:, 0].reshape(shape), view[:, 1].reshape(shape)

    def grad(self, r: Tensor, i: Tensor) -> Tensor:
        if r is None and i is None:
            return None
        return _join(
            jt.zeros_like(i) if r is None else r, jt.zeros_like(r) if i is None else i
        )


def _parts(x: Tensor) -> Tuple[Tensor, Tensor]:
    return _Parts()(_dense(x))


class _Join(jt.Function):
    """Avoid differentiating the provider's first-order stack kernel."""

    def execute(self, r: Tensor, i: Tensor) -> Tensor:
        return jt.nn.view_as_complex(
            jt.stack([r.reshape((-1,)), i.reshape((-1,))], dim=-1)
        ).reshape(r.shape)

    def grad(self, dy: Tensor) -> Tuple[Tensor, Tensor]:
        return (None, None) if dy is None else _parts(dy)


def _join(r: Tensor, i: Tensor) -> Tensor:
    return _Join()(_dense(r), _dense(i))


def acl_complex_expand(x: Tensor, shape: Sequence[int]) -> Tensor:
    target = tuple(shape)
    if not is_acl_tensors((x,)):
        return x.broadcast(target)
    a, levels = unwrap_batched(x)
    target = tuple(a.shape)[: len(levels)] + target
    if tuple(a.shape) == target:
        return x
    if str(a.dtype) in WIDE:
        return wrap_batched(acl_cpu(lambda t: t.broadcast(target), a), levels)
    complex_value = str(a.dtype) == "complex64"
    dims = [1] * (len(target) - len(a.shape)) + list(a.shape)
    if len(dims) != len(target):
        raise ValueError("cannot expand to a lower rank")
    if complex_value:
        a = jt.nn.view_as_real(a.reshape((prod(dims),)))
    channels = 2 if complex_value else 1
    for i, n in enumerate(target):
        if n == dims[i] or n == -1:
            continue
        if dims[i] != 1:
            raise ValueError("cannot expand a non-singleton dimension")
        left, right = prod(dims[:i]), prod(dims[i + 1 :]) * channels
        a = a.reshape((left, 1, right)).broadcast((left, n, right))
        dims[i] = n
    if complex_value:
        a = jt.nn.view_as_complex(a.reshape((prod(dims), 2)))
    return wrap_batched(a.reshape(tuple(dims)), levels)


class _Sum(jt.Function):
    """Keep the adjoint as an expand view, including for complex inputs."""

    def __init__(self, dims: Tuple[int, ...], keepdims: bool):
        self.dims = dims
        self.keepdims = keepdims

    def execute(self, x: Tensor) -> Tensor:
        self.shape = tuple(x.shape)
        if str(x.dtype) in WIDE:
            return acl_cpu(lambda t: t.sum(self.dims, keepdims=self.keepdims), x)
        r, i = _parts(x)
        return _join(
            r.sum(self.dims, keepdims=self.keepdims),
            i.sum(self.dims, keepdims=self.keepdims),
        )

    def grad(self, dy: Tensor) -> Tensor:
        if dy is None:
            return None
        shape = tuple(1 if i in self.dims else n for i, n in enumerate(self.shape))
        if prod(shape) == 1:
            return acl_complex_expand(dy.reshape(shape), self.shape)
        # Native broadcast shares non-scalar storage with stride zero. The
        # ACL Expand kernel would allocate a copy or reject complex values.
        return jt.ops.broadcast(dy.reshape(shape), self.shape)


def acl_sum(x: Tensor, dims: Tuple[int, ...], keepdims: bool) -> Tensor:
    return _Sum(dims, keepdims)(_dense(x))


class _ComplexMatmul(jt.Function):
    """Give real-view GEMM a differentiable adjoint.

    The ACL slice backward cannot accept absent component cotangents during
    higher-order AD. Apply the matrix adjoints directly instead.
    """

    def execute(self, x: Tensor, y: Tensor) -> Tensor:
        self.x, self.y = x, y
        r, i = _parts(x)
        s, j = _parts(y)
        return _join(
            jt.matmul(r, s) - jt.matmul(i, j), jt.matmul(r, j) + jt.matmul(i, s)
        )

    def grad(self, g: Tensor) -> Tuple[Tensor, Tensor]:
        if g is None:
            return None, None

        def adjoint(t: Tensor) -> Tensor:
            r, i = _parts(t)
            perm = tuple(range(len(t.shape) - 2)) + (len(t.shape) - 1, len(t.shape) - 2)
            return _join(r.transpose(perm), -i.transpose(perm))

        g = _dense(g)
        return _ComplexMatmul()(g, adjoint(self.y)), _ComplexMatmul()(
            adjoint(self.x), g
        )


def acl_matmul(a: Tensor, b: Tensor) -> Tensor:
    if not is_acl_tensors((a, b)):
        return jt.matmul(a, b)
    (x, y), levels, batch = align_batched(a, b)
    if (
        str(x.dtype) != str(y.dtype)
        or str(x.dtype) not in ("float32", "complex64")
        or 0 in x.shape
        or 0 in y.shape
    ):
        return wrap_batched(acl_cpu(jt.matmul, x, y), levels)
    left_vec, right_vec = len(a.shape) == 1, len(b.shape) == 1
    if left_vec:
        x = x.reshape(batch + (1, a.shape[0]))
    if right_vec:
        y = y.reshape(batch + (b.shape[0], 1))
    xbatch, ybatch = tuple(x.shape)[:-2], tuple(y.shape)[:-2]
    depth = len(levels)
    prefix = batch + tuple(np.broadcast_shapes(xbatch[depth:], ybatch[depth:]))

    def matrix(t: Tensor, leading: Tuple[int, ...]) -> Tensor:
        tail = tuple(t.shape)[-2:]
        padded = batch + (1,) * (len(prefix) - len(leading)) + leading[depth:] + tail
        t = acl_complex_expand(t.reshape(padded), prefix + tail)
        return t.reshape(((prod(prefix),) if prefix else ()) + tail)

    x, y = matrix(x, xbatch), matrix(y, ybatch)
    if str(x.dtype) == "complex64":
        out = _ComplexMatmul()(_dense(x), _dense(y))
    else:
        out = jt.matmul(x, y)
    shape = (
        prefix
        + (() if left_vec else (x.shape[-2],))
        + (() if right_vec else (y.shape[-1],))
    )
    return wrap_batched(out.reshape(shape), levels)


def acl_complex_div(a: Tensor, b: Tensor) -> Tensor:
    if not is_acl_tensors((a, b)):
        return a / b
    if isinstance(a, (np.generic, np.ndarray)) or not hasattr(a, "shape"):
        a = jt.array(a)
    if isinstance(b, (np.generic, np.ndarray)) or not hasattr(b, "shape"):
        b = jt.array(b)
    (x, y), levels, batch = align_batched(a, b)
    if str(x.dtype) in WIDE or str(y.dtype) in WIDE:
        return wrap_batched(acl_cpu(lambda u, v: u / v, x, y), levels)
    if "complex64" not in (str(x.dtype), str(y.dtype)):
        return a / b
    target = batch + tuple(np.broadcast_shapes(tuple(a.shape), tuple(b.shape)))

    def components(t: Tensor) -> Tuple[Tensor, Tensor]:
        padded = (
            batch + (1,) * (len(target) - len(t.shape)) + tuple(t.shape)[len(batch) :]
        )
        t = acl_complex_expand(t.cast("complex64").reshape(padded), target)
        return _parts(t.reshape((prod(target),)))

    r, i = components(x)
    s, j = components(y)
    # Scaling is homogeneous. Detach to avoid differentiating max at ties.
    scale = jt.maximum(jt.abs(s), jt.abs(j)).detach()
    zero = scale == 0
    scale = jt.where(zero, jt.ones_like(scale), scale)
    u, v = s / scale, j / scale
    # One infinite component dominates a finite denominator component.
    # Both infinite components give an indeterminate ratio, as in NumPy.
    inf = float("inf")
    u = jt.where((jt.abs(s) == inf) & (jt.abs(j) < inf), jt.where(s > 0, 1.0, -1.0), u)
    v = jt.where((jt.abs(j) == inf) & (jt.abs(s) < inf), jt.where(j > 0, 1.0, -1.0), v)
    norm = jt.where(zero, jt.ones_like(scale), u * u + v * v)
    real = (r / scale * u + i / scale * v) / norm
    imag = (i / scale * u - r / scale * v) / norm
    divisor = jt.where(zero, jt.zeros_like(scale), jt.ones_like(scale))
    result = _join(jt.where(zero, r, real) / divisor, jt.where(zero, i, imag) / divisor)
    return wrap_batched(result.reshape(target), levels)


def acl_complex_abs(x: Tensor) -> Tensor:
    if not is_acl_tensors((x,)):
        return jt.abs(x)
    a, levels = unwrap_batched(x)
    if str(a.dtype) in WIDE:
        return wrap_batched(acl_cpu(jt.abs, a), levels)
    if str(a.dtype) != "complex64":
        return jt.abs(x)
    r, i = _parts(a.reshape((prod(a.shape),)))
    scale = jt.maximum(jt.abs(r), jt.abs(i)).detach()
    infinite = scale == float("inf")
    safe = jt.where(scale == 0, jt.ones_like(scale), scale)
    norm = (r / safe) ** 2 + (i / safe) ** 2
    out = safe * jt.sqrt(jt.where(scale == 0, jt.ones_like(norm), norm))
    return wrap_batched(
        jt.where((scale == 0) | infinite, scale, out).reshape(a.shape), levels
    )


def acl_complex_gather(x: Tensor, dim: int, index: Tensor) -> Tensor:
    if not is_acl_tensors((x, index)):
        return jt.gather(x, dim, index)
    if str(x.dtype) in WIDE:
        return acl_cpu(lambda a, i: jt.gather(a, dim, i), x, index)
    if str(x.dtype) == "complex64":
        return _join(*(jt.gather(part, dim, index) for part in _parts(x)))
    return jt.gather(x, dim, index)


def acl_complex_scatter(
    x: Tensor, dim: int, index: Tensor, src: Tensor, reduce: str = "void"
) -> Tensor:
    def scatter(a: Tensor, i: Tensor, b: Tensor) -> Tensor:
        return (
            jt.scatter(a, dim, i, b)
            if reduce == "void"
            else jt.scatter(a, dim, i, b, reduce)
        )

    if not is_acl_tensors((x, index, src)):
        return scatter(x, index, src)
    if str(x.dtype) in WIDE:
        return acl_cpu(scatter, x, index, src)
    if str(x.dtype) == "complex64":
        return _join(
            *(
                scatter(a, index, b)
                for a, b in zip(_parts(x), _parts(src.cast(x.dtype)))
            )
        )
    return scatter(x, index, src)


class _Stack(jt.Function):
    """Express the stack adjoint as views so mixed derivatives stay on tape."""

    def __init__(self, axis: int):
        self.axis = axis

    def execute(self, *xs: Tensor) -> Tensor:
        self.count = len(xs)
        return jt.stack(list(xs), dim=self.axis)

    def grad(self, dy: Tensor) -> Tuple[Tensor, ...]:
        if dy is None:
            return (None,) * self.count
        prefix = (slice(None),) * (self.axis % len(dy.shape))
        return tuple(jt.ops.getitem(dy, prefix + (i,)) for i in range(self.count))


def acl_sequence(fn: Callable[..., Tensor], xs: Sequence[Tensor], dim: int) -> Tensor:
    if is_acl_tensors(xs):
        if any(str(t.dtype) in WIDE for t in xs):
            return acl_cpu(lambda *ts: fn(list(ts), dim=dim), *xs)
        if all(str(t.dtype) == "complex64" for t in xs):
            return _join(
                *(acl_sequence(fn, parts, dim) for parts in zip(*map(_parts, xs)))
            )
        if fn is jt.stack:
            return _Stack(dim)(*map(_dense, xs))
    return fn(xs, dim=dim)


def acl_where(c: Tensor, x: Tensor, y: Tensor) -> Tensor:
    if not is_acl_tensors((c, x, y)):
        return jt.where(c, x, y)
    if not isinstance(x, jt.Var):
        x = jt.array(x)
    if not isinstance(y, jt.Var):
        y = jt.array(y)
    if str(x.dtype) in WIDE or str(y.dtype) in WIDE:
        return acl_cpu(jt.where, c, x, y)
    if "complex64" in (str(x.dtype), str(y.dtype)):
        return _join(
            *(
                # The ACL Where VJP dereferences unused cotangents in
                # double backward. Keep the selection and VJP together.
                acl_cpu(jt.where, c, a, b)
                for a, b in zip(
                    _parts(x.cast("complex64")), _parts(y.cast("complex64"))
                )
            )
        )
    return jt.where(c, x, y)


def acl_device(x: Tensor) -> Tensor:
    """Return a device result after a core operation with implicit CPU fallback."""
    if not is_acl_tensors((x,)):
        return x
    t, levels = unwrap_batched(x)
    if str(t.dtype) in WIDE:
        t.sync()
    return wrap_batched(t.to_device(jt.core.dispatch_context([t])[1]), levels)


def install_acl_operators() -> None:
    """TC gates use theta / 2 and native vmap indexes the physical Var directly."""
    if not has_acl_backend() or getattr(jt.Var.__truediv__, "_jtc_acl", False):
        return
    from ._linalg import install_acl_linalg
    from ._native_random import _staged_acl_device, install_acl_random

    install_acl_linalg()
    install_acl_random()
    zeros_like, ones_like = jt.zeros_like, jt.ones_like
    getitem = jt.Var.__getitem__
    matmul = jt.Var.__matmul__
    broadcast = jt.Var.broadcast
    grad = jt.grad
    conjugate = jt.Var.conj
    named_conjugate = jt.conj
    cumsum = jt.cumsum

    def safe_cumsum(x: Tensor, dim: int) -> Tensor:
        from ._acl_scans import ACLScan

        if (
            isinstance(x, jt.Var)
            and is_acl_tensors((x,))
            and x.shape
            and -len(x.shape) <= dim < len(x.shape)
        ):
            device = jt.core.dispatch_context([x])[1]
            return ACLScan(dim % len(x.shape), device)(_dense(x))
        return cumsum(x, dim)

    def safe_conj(x: Tensor) -> Tensor:
        if isinstance(x, jt.Var) and is_acl_tensors((x,)):
            # Generic fallback migrates the operand, including a live scan
            # result that must remain on device after the loss is evaluated.
            if "complex" not in str(x.dtype):
                return x
            if str(x.dtype) == "complex64":
                r, i = _parts(x)
                return _join(r, -i)
            return acl_cpu(conjugate, x)
        return conjugate(x)

    def device_grad(loss: Tensor, targets: Any, retain_graph: bool = True) -> Any:
        result = grad(loss, targets, retain_graph)
        if not is_acl_active():
            return result

        def placed(g: Tensor, target: Tensor) -> Tensor:
            # A native transpose or accumulation of aliased inputs can end
            # on the host even if each individual VJP returned device data.
            if not isinstance(g, jt.Var) or not is_acl_tensors((target,)):
                return g
            if not g._storage_is_contiguous():
                return g
            g.sync()
            if g.location() == "cpu":
                return g.to_device(
                    jt.core.dispatch_context([unwrap_batched(target)[0]])[1]
                )
            return g

        if isinstance(result, (list, tuple)):
            return type(result)(placed(g, t) for g, t in zip(result, targets))
        return placed(result, targets)

    def safe_matmul(a: Tensor, b: Tensor) -> Tensor:
        # TensorCircuit sparse_expectation finishes with adjoint(state) @ tmp.
        if isinstance(b, jt.Var) and is_acl_tensors((a, b)):
            return acl_matmul(a, b)
        return matmul(a, b)

    special = WIDE + ("complex64",)

    def wide_scalar(
        op: Callable[..., Any], tensor: Tensor, scalar: Any, left: bool
    ) -> Tensor:
        # Create constants at full precision inside the host scope. Only
        # the live tensor participates in device copies and the VJP.
        dtype = "complex128" if isinstance(scalar, complex) else str(tensor.dtype)

        def compute(t: Tensor) -> Tensor:
            c = jt.array(scalar, dtype=dtype)
            return op(c, t) if left else op(t, c)

        return acl_cpu(compute, tensor)

    def binary(
        original: Callable[..., Any],
        op: Callable[..., Any],
        reverse: bool = False,
        inplace: bool = False,
    ) -> Callable[..., Any]:
        @wraps(original)
        def apply(a: Tensor, b: Tensor) -> Tensor:
            x, y = (b, a) if reverse else (a, b)
            dx = str(x.dtype) if isinstance(x, JITTOR_TENSOR_TYPES) else None
            dy = str(y.dtype) if isinstance(y, JITTOR_TENSOR_TYPES) else None
            if dx not in special and dy not in special:
                return original(a, b)
            if (
                op is operator.truediv
                and dx in ("complex64", "complex128")
                and isinstance(y, (int, float))
                and y != 0
                and _staged_acl_device.get() is not None
            ):
                # Lazy gate expressions may be flushed after replay's host scope.
                result = x * (1.0 / y)
            elif (
                (dx is None and not isinstance(x, (int, float, complex)))
                or (dy is None and not isinstance(y, (int, float, complex)))
                or not is_acl_tensors((x, y))
            ):
                return original(a, b)
            elif dx in WIDE or dy in WIDE:
                if dx is None:
                    result = wide_scalar(op, y, x, left=True)
                elif dy is None:
                    result = wide_scalar(op, x, y, left=False)
                else:
                    result = acl_cpu(op, x, y)
            else:
                if dx is None or dy is None:
                    scalar = x if dx is None else y
                    real_scale = op is operator.mul and not isinstance(scalar, complex)
                    value = jt.array(
                        scalar, dtype="float32" if real_scale else "complex64"
                    )
                    x, y = (value, y) if dx is None else (x, value)
                result = complex_binary(x, y, op)
            return a.assign(result) if inplace else result

        return apply

    def complex_binary(a: Tensor, b: Tensor, op: Callable[..., Any]) -> Tensor:
        if op is operator.truediv:
            return acl_complex_div(a, b)
        (x, y), levels, batch = align_batched(a, b)
        shape = batch + tuple(np.broadcast_shapes(tuple(a.shape), tuple(b.shape)))

        def components(t: Tensor) -> Tuple[Tensor, Tensor]:
            padded = (
                batch
                + (1,) * (len(shape) - len(t.shape))
                + tuple(t.shape)[len(batch) :]
            )
            flat = acl_complex_expand(t.reshape(padded), shape).reshape((-1,))
            if str(t.dtype) == "complex64":
                return _parts(flat)
            real = flat.cast("float32")
            return real, jt.zeros_like(real)

        xr, xi = components(x)
        yr, yi = (xr, xi) if x is y else components(y)
        if op is operator.mul:
            if str(x.dtype) != "complex64":
                result = _join(xr * yr, xr * yi)
            elif str(y.dtype) != "complex64":
                result = _join(xr * yr, xi * yr)
            else:
                result = _join(xr * yr - xi * yi, xr * yi + xi * yr)
        else:
            result = _join(op(xr, yr), op(xi, yi))
        return wrap_batched(result.reshape(shape), levels)

    def safe_broadcast(a: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        # Jittor creates complex constants by broadcasting a scalar.
        if (
            not a.shape
            and str(a.dtype).startswith("complex")
            and len(args) == 1
            and isinstance(args[0], (tuple, list))
            and not kwargs
            and is_acl_tensors((a,))
        ):
            return acl_complex_expand(a, args[0])
        return broadcast(a, *args, **kwargs)

    def constant_like(
        original: Callable[..., Tensor], value: int
    ) -> Callable[..., Tensor]:
        def make(x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            if (
                not args
                and not kwargs
                and isinstance(x, jt.Var)
                and str(x.dtype).startswith("complex")
                and is_acl_tensors((x,))
            ):
                return acl_complex_expand(
                    jt.array(complex(value), dtype=str(x.dtype)), tuple(x.shape)
                )
            return original(x, *args, **kwargs)

        return make

    def safe_index(a: Tensor, key: Any) -> Tensor:
        if isinstance(a, jt.Var) and is_acl_tensors((a,)):
            keys = key if isinstance(key, tuple) else (key,)
            # The provider SliceV2 materializes basic slices and rejects
            # complex input. Native positive-step slices are storage views.
            # Indexing all axes must produce a rank-zero scalar. The ACL
            # slice path keeps a singleton for e.g. a sparse expectation.
            if len(keys) == len(a.shape) and all(type(k) is int for k in keys):
                return jt.ops.getitem(a, keys)
            # ACL Index treats a scalar tensor as a length-one vector.
            # Restore the logical rank without fetching a device index.
            if (
                len(a.shape) == 1
                and isinstance(key, jt.Var)
                and not key.shape
                and str(key.dtype) in ("int32", "int64")
            ):
                return acl_getitem(a, key)
            if all(isinstance(k, slice) for k in keys):
                if any(k.step is not None and k.step < 0 for k in keys):
                    return acl_cpu(lambda t: t[keys], a)
                if str(a.dtype) == "complex64" or any(
                    k.step not in (None, 1) for k in keys
                ):
                    return jt.ops.getitem(a, keys)
            if str(a.dtype) in WIDE + ("complex64",):
                return acl_getitem(a, key)
        return getitem(a, key)

    for name, method, op in (
        ("add", "add", operator.add),
        ("subtract", "sub", operator.sub),
        ("multiply", "mul", operator.mul),
        ("divide", "truediv", operator.truediv),
    ):
        setattr(jt, name, binary(getattr(jt, name), op))
        for prefix in ("", "r", "i"):
            attr = f"__{prefix}{method}__"
            original = getattr(jt.Var, attr)
            setattr(jt.Var, attr, binary(original, op, prefix == "r", prefix == "i"))
    setattr(jt.Var.__truediv__, "_jtc_acl", True)
    jt.zeros_like = constant_like(zeros_like, 0)
    jt.ones_like = constant_like(ones_like, 1)
    jt.cumsum = safe_cumsum
    jt.Var.conj = safe_conj
    jt.conj = lambda x: (
        safe_conj(x)
        if isinstance(x, jt.Var) and is_acl_tensors((x,))
        else named_conjugate(x)
    )
    jt.grad = device_grad
    jt.Var.__matmul__ = safe_matmul
    jt.Var.broadcast = safe_broadcast
    jt.Var.__getitem__ = safe_index
