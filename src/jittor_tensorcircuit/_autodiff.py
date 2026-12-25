"""Automatic differentiation, batching and graph replay."""

from operator import add, index as integer_index
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union
import warnings

import jittor as jt
from jittor.autograd import jvp as jittor_jvp
from jittor.autograd import vjp as jittor_vjp
from tensorcircuit.backends.abstract_backend import ExtendedBackend
from tensornetwork.backends.abstract_backend import AbstractBackend

from ._linalg import _replay_qr
from ._native_vmap import (
    _mapped_batch,
    _selected_argnums,
    clone_gradient_target,
    is_native_vmap_active,
    loop_vmap,
)
from ._types import JITTOR_TENSOR_TYPES, ArgNums, Tensor


def _gradient_value(result: Any, has_aux: bool) -> Tensor:
    if has_aux and (not isinstance(result, (tuple, list)) or len(result) < 2):
        raise ValueError("has_aux=True requires a (value, aux) result")
    value = result[0] if has_aux else result
    if not isinstance(value, JITTOR_TENSOR_TYPES) or not str(value.dtype).startswith(
        "float"
    ):
        raise TypeError("grad requires a real scalar Jittor Var output")
    if tuple(value.shape) != ():
        raise ValueError("grad requires a real scalar output; reduce it explicitly")
    return value


class _Autodiff(AbstractBackend, ExtendedBackend):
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
                spec, [clone_gradient_target(leaf) for leaf in leaves]
            )
        return tuple(prepared), indices

    def _gradients_for_args(
        self,
        value: Tensor,
        args: Sequence[Any],
        argnums: ArgNums,
        *,
        retain_graph: bool = True,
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
            flat_gradients = list(
                jt.grad(value, flat_targets, retain_graph=retain_graph)
            )
        gradients = []
        offset = 0
        for spec, size in zip(target_specs, target_sizes):
            gradients.append(
                self.tree_unflatten(spec, flat_gradients[offset : offset + size])
            )
            offset += size
        return gradients[0] if isinstance(argnums, int) else tuple(gradients)

    def grad(
        self,
        f: Callable[..., Any],
        argnums: ArgNums = 0,
        has_aux: bool = False,
        *,
        memory_efficient: bool = False,
    ) -> Callable[..., Any]:
        if not isinstance(memory_efficient, bool):
            raise TypeError("memory_efficient must be a bool")
        if memory_efficient:
            value_and_grad = self.value_and_grad(
                f, argnums, has_aux, memory_efficient=True
            )
        else:
            value_and_grad = self.value_and_grad(f, argnums, has_aux)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            value, gradients = value_and_grad(*args, **kwargs)
            if has_aux:
                return gradients, value[1:]
            return gradients

        return wrapper

    def value_and_grad(
        self,
        f: Callable[..., Any],
        argnums: ArgNums = 0,
        has_aux: bool = False,
        *,
        memory_efficient: bool = False,
    ) -> Callable[..., Tuple[Any, Any]]:
        """Optionally release the backward graph for first-order training.

        With memory_efficient=True all tensor results, including auxiliary
        values, reject external AD. Detach gradients before manual updates.
        """
        if not isinstance(memory_efficient, bool):
            raise TypeError("memory_efficient must be a bool")

        def wrapper(*args: Any, **kwargs: Any) -> Tuple[Any, Any]:
            prepared, indices = self._prepare_gradient_args(args, argnums)
            result = f(*prepared, **kwargs)
            value = _gradient_value(result, has_aux)
            gradients = self._gradients_for_args(
                value, prepared, indices, retain_graph=not memory_efficient
            )
            if isinstance(argnums, int):
                gradients = gradients[0]
            return result, gradients

        if not memory_efficient:
            return wrapper

        def first_order(leaf: Any) -> Any:
            # Never mark an input returned by identity or through aux in place.
            if isinstance(leaf, jt.Var):
                return self.stop_gradient(leaf)._set_first_order_only()
            return leaf

        def low_memory(*args: Any, **kwargs: Any) -> Tuple[Any, Any]:
            if is_native_vmap_active():
                raise NotImplementedError(
                    "memory_efficient gradients inside native vmap are unsupported"
                )
            # Keep the forward lazy until backward has determined the last
            # use of each intermediate. Early CUDA flushes retain activations
            # across otherwise independent expectation terms.
            with jt.flag_scope(auto_flush_ops=0):
                return self.tree_map(first_order, wrapper(*args, **kwargs))

        return low_memory

    def linearize_grad(
        self, f: Callable[[Any], Tensor], params: Any
    ) -> Tuple[Tensor, Any, Callable[[Any], Any]]:
        """Return value, gradient and a reusable Hessian-vector product at params.

        Each direction is constant in the real inner product, including for
        complex leaves. Drop the returned closure to release its graph.
        """
        if jt.flags.no_grad or is_native_vmap_active():
            raise RuntimeError("linearize_grad requires grad mode outside native vmap")
        prepared, _ = self._prepare_gradient_args((params,), 0)
        value = _gradient_value(f(prepared[0]), False)
        gradient = self._gradients_for_args(value, prepared, 0)

        def project(g: Tensor, v: Tensor) -> Tensor:
            if not isinstance(v, jt.Var) or str(v.dtype) != str(g.dtype):
                raise TypeError("direction dtype must match each parameter")
            if tuple(v.shape) != tuple(g.shape):
                raise ValueError("direction shape must match each parameter")
            v = self.stop_gradient(v)
            if "complex" in str(g.dtype):
                return (jt.conj(v) * g).real.sum()
            return (v * g).sum()

        def apply(direction: Any) -> Any:
            if jt.flags.no_grad or is_native_vmap_active():
                raise RuntimeError(
                    "Hessian products require grad mode outside native vmap"
                )
            projections, _ = self.tree_flatten(
                self.tree_map(project, gradient, direction)
            )
            dot = sum(projections[1:], projections[0])
            return self._gradients_for_args(dot, prepared, 0)

        return value, gradient, apply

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
        self, f: Callable[..., Any], *, record: bool = True, regularize_qr: bool = True
    ) -> Callable[..., Any]:
        """Explicitly replay a deterministic step that completes AD internally.

        This is not ``jit`` or an externally differentiable transform. Python
        side effects are trace-time effects; pass changing numerical values as
        tensor arguments. Adapter RNG operations refuse capture and retain
        eager stream advancement. Only plain tuple/list/dict inputs of Vars
        and immutable Python scalars can replay; other containers run eagerly.
        The core exposes replay diagnostics through ``stats``/``refused`` and
        releases its retained graph with ``invalidate``.

        By default, ``regularize_qr=True`` keeps QR/RQ rank decisions on device
        and reuses detached reduced SVD factors for first-order MPS steps.
        Pass ``regularize_qr=False`` for higher-order derivatives through
        full-rank QR/RQ or SVD inside the step. Eager differentiation outside
        the step is unaffected. Use ``record=False`` for CuPy SVD truncation.
        """
        if not isinstance(regularize_qr, bool):
            raise TypeError("regularize_qr must be a bool")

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
            if not regularize_qr:
                return f(*args, **kwargs)
            token = _replay_qr.set(True)
            try:
                return f(*args, **kwargs)
            finally:
                _replay_qr.reset(token)

        return jt.capture_step(checked, record=record)

    def vmap(
        self,
        f: Callable[..., Any],
        vectorized_argnums: ArgNums = 0,
        *,
        native: bool = True,
    ) -> Callable[..., Any]:
        """Map leading axes using native batching by default.

        ``native=True`` builds one batched graph and calls ``f`` once, even
        for a batch of one. Random draws are independent along the mapped
        axis. Unsupported operations raise without retrying through the loop.

        Pass ``native=False`` for the pytree-aware Python loop when using
        data-dependent Python branches, non-tensor outputs, per-sample
        side effects or callbacks without batching rules.
        """
        if not isinstance(native, bool):
            raise TypeError("native must be a bool")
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
        native: bool = True,
        chunk_size: Optional[int] = None,
    ) -> Callable[..., Tuple[Any, Any]]:
        """Differentiate mapped values and sum shared-argument gradients.

        By default, ``native=True`` traces one batched graph as in :meth:`vmap`.
        Use ``native=False`` for the pytree-aware Python loop, e.g. for
        data-dependent branches, non-tensor auxiliary outputs, per-sample
        side effects or callbacks without batching rules.
        Targets are prepared outside the transform so positional aliases
        remain independent, including shared parameters.

        A positive ``chunk_size`` opts into first-order eager execution. Each
        chunk is differentiated and materialized before starting the next.
        Native mode traces once per chunk. All outputs reject external AD,
        and capture falls back to eager execution. Use ``stop_gradient`` on
        gradients before manual updates, or use the optimizer adapter.
        """
        if not isinstance(native, bool):
            raise TypeError("native must be a bool")
        if chunk_size is not None:
            if isinstance(chunk_size, bool):
                raise TypeError("chunk_size must be a positive integer")
            try:
                chunk_size = integer_index(chunk_size)
            except TypeError:
                raise TypeError("chunk_size must be a positive integer") from None
            if chunk_size <= 0:
                raise ValueError("chunk_size must be a positive integer")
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
            if chunk_size is None:
                result = mapped(*prepared, **kwargs)
                values = result[0] if has_aux else result
                gradients = self._gradients_for_args(
                    self.sum(values), prepared, indices
                )
            else:
                result, gradients = self._chunked_vvag(
                    mapped, prepared, kwargs, indices, vectorized, has_aux, chunk_size
                )
            if isinstance(argnums, int):
                gradients = gradients[0]
            return result, gradients

        return wrapper

    vvag = vectorized_value_and_grad

    def _chunked_vvag(
        self,
        mapped: Callable[..., Any],
        prepared: Tuple[Any, ...],
        kwargs: Any,
        indices: Tuple[int, ...],
        vectorized: Tuple[int, ...],
        has_aux: bool,
        chunk_size: int,
    ) -> Tuple[Any, Any]:
        if is_native_vmap_active():
            raise NotImplementedError("chunked vvag inside native vmap is unsupported")
        selected, size = _mapped_batch(
            self, prepared, _selected_argnums(vectorized), "chunked vvag"
        )
        jt.graph_replay_barrier("chunked vvag materializes each chunk eagerly")
        outputs = []
        parts: List[List[Any]] = [[] for _ in indices]
        for start in range(0, size, chunk_size):
            window = slice(start, min(size, start + chunk_size))
            args = list(prepared)
            for i in selected:
                arg = prepared[i]
                args[i] = (
                    arg[window]
                    if isinstance(arg, jt.Var)
                    else self.tree_map(lambda leaf: leaf[window], arg)
                )
            result = mapped(*args, **kwargs)
            values = result[0] if has_aux else result
            gradients = self._gradients_for_args(self.sum(values), args, indices)
            # Fold shared gradients as we go, so one large shared parameter
            # only needs a single accumulator across all chunks.
            gradients = tuple(
                (
                    self.tree_map(add, part.pop(), grad)
                    if i not in selected and part
                    else grad
                )
                for i, part, grad in zip(indices, parts, gradients)
            )
            leaves, spec = self.tree_flatten((result, gradients))
            jt.sync(leaves, weak_sync=False)
            output, saved = self.tree_unflatten(
                spec, [self.stop_gradient(leaf) for leaf in leaves]
            )
            outputs.append(output)
            for part, gradient in zip(parts, saved):
                part.append(gradient)
            # Release graph references before building the next chunk.
            del result, values, gradients, leaves

        def combine(*leaves: Tensor) -> Tensor:
            value = leaves[0] if len(leaves) == 1 else self.concat(leaves)
            return value._set_first_order_only()

        return self.tree_map(combine, *outputs), tuple(
            self.tree_map(combine, *part) for part in parts
        )
