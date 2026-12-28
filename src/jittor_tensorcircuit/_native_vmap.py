"""Jittor's native batching transform and pytree-aware loop fallback."""

from contextvars import ContextVar
from operator import index as integer_index
from typing import Any, Callable, Sequence, Tuple, Union

import jittor as jt

from ._types import JITTOR_TENSOR_TYPES

_BatchAxes = Tuple[Tuple[int, ...], Tuple[int, ...]]

_active_native_vmap: ContextVar[bool] = ContextVar("native_vmap_active", default=False)


def is_batched_var(value: Any) -> bool:
    """Recognize native wrappers without requiring vmap on older cores."""
    return isinstance(value, JITTOR_TENSOR_TYPES[1:])


def unwrap_batched(value: Any) -> Tuple[jt.Var, Tuple[int, ...]]:
    """Return the physical tensor and its levels in leading-axis order."""
    levels = []
    while is_batched_var(value):
        levels.append(value.level)
        value = value.value
    return value, tuple(reversed(levels))


def wrap_batched(physical: jt.Var, levels: Sequence[int]) -> Any:
    """Restore the innermost map as the outermost Python wrapper."""
    if levels:
        from jittor.vmap import BatchedVar

        for level in levels:
            physical = BatchedVar(physical, level)
    return physical


def active_random_levels() -> _BatchAxes:
    """Only independent draws need an explicit axis for the active map."""
    from jittor.vmap import _active_batch_context

    axes = [
        (level, size)
        for level, mode, size in _active_batch_context
        if mode == "different"
    ]
    return tuple(level for level, _ in axes), tuple(size for _, size in axes)


def align_batched(
    *values: Any, extra_levels: _BatchAxes = ((), ())
) -> Tuple[Tuple[jt.Var, ...], Tuple[int, ...], Tuple[int, ...]]:
    """Align batch prefixes, leaving each operand's logical shape untouched.

    Random draws can supply additional independent axes even when all inputs
    are shared. No sample is sliced out of the differentiable physical graph.
    """
    operands = tuple(unwrap_batched(value) for value in values)
    sizes = dict(zip(extra_levels[0], extra_levels[1]))
    for physical, present in operands:
        for level, size in zip(present, physical.shape):
            if sizes.setdefault(level, size) != size:
                raise ValueError("inconsistent sizes for the same vmap level")
    if not sizes:
        return tuple(values), (), ()

    from jittor.vmap import _active_batch_context

    active = tuple(level for level, _, _ in _active_batch_context if level in sizes)
    levels = active + tuple(sorted(sizes.keys() - set(active)))
    batch = tuple(sizes[level] for level in levels)
    from ._acl import acl_complex_expand, acl_transpose

    aligned = []
    for physical, present in operands:
        if present != levels:
            logical = tuple(physical.shape)[len(present) :]
            order = tuple(present.index(level) for level in levels if level in present)
            if order != tuple(range(len(present))):
                tail = tuple(range(len(present), len(physical.shape)))
                physical = acl_transpose(physical, order + tail)
            prefix = tuple(sizes[level] if level in present else 1 for level in levels)
            physical = acl_complex_expand(
                physical.reshape(prefix + logical), batch + logical
            )
        aligned.append(physical)
    return tuple(aligned), levels, batch


def is_native_vmap_active() -> bool:
    """Whether an adapter-native mapped function is currently being traced."""
    return _active_native_vmap.get()


def clone_gradient_target(value: Any) -> Any:
    """Isolate an AD target without discarding its native batch levels.

    ``BatchedVar`` has no generic ``clone`` rule on the supported core. Adapter AD
    preparation only needs a shape-preserving clone of its underlying Var;
    rebuilding the same wrappers preserves nested logical axes and keeps
    repeated argument positions independent. Starting gradients on this clone
    never mutates the caller's stopped tensor.
    """
    value, levels = unwrap_batched(value)
    cloned = value.clone()
    # A private copy of a detached step input can have both is_stop_grad()
    # and requires_grad false. Start only disabled targets: start_grad()
    # detaches live inputs and would break higher-order derivatives.
    if value.is_stop_grad() or not value.requires_grad:
        cloned.start_grad()
    return wrap_batched(cloned, levels)


clone_batched_gradient_target = clone_gradient_target


def _selected_argnums(vectorized_argnums: Union[int, Sequence[int]]) -> Tuple[int, ...]:
    selected: Tuple[int, ...]
    if isinstance(vectorized_argnums, int):
        selected = (vectorized_argnums,)
    elif isinstance(vectorized_argnums, (str, bytes, bytearray)):
        raise TypeError("vectorized_argnums must be an integer or sequence of integers")
    else:
        try:
            selected = tuple(vectorized_argnums)
        except TypeError:
            raise TypeError(
                "vectorized_argnums must be an integer or sequence of integers"
            ) from None
    if not selected:
        raise ValueError("vectorized_argnums must contain at least one integer")
    try:
        return tuple(integer_index(index) for index in selected)
    except TypeError:
        raise ValueError(
            "vectorized_argnums must contain at least one integer"
        ) from None


def _mapped_batch(
    backend: Any, args: Sequence[Any], selected: Tuple[int, ...], mode: str
) -> Tuple[Tuple[int, ...], int]:
    """Validate every mapped leaf before tracing or executing any sample."""
    if any(index < -len(args) or index >= len(args) for index in selected):
        raise ValueError("vectorized_argnums index is out of range")
    indices = tuple(index % len(args) for index in selected)
    if len(set(indices)) != len(indices):
        raise ValueError("vectorized_argnums must not contain duplicate positions")
    size = None
    for index in indices:
        leaves, _ = backend.tree_flatten(args[index])
        if not leaves or any(not backend.is_tensor(leaf) for leaf in leaves):
            raise TypeError(f"{mode} mapped pytrees require tensor leaves")
        for leaf in leaves:
            shape = tuple(leaf.shape)
            if not shape:
                raise ValueError(f"{mode} mapped tensors need a leading axis")
            batch_size = int(shape[0])
            if batch_size == 0:
                raise ValueError(f"{mode} requires a nonempty leading axis")
            if size is not None and size != batch_size:
                raise ValueError(f"{mode} mapped batch sizes must match")
            size = batch_size
    assert size is not None  # Each validated mapped pytree has tensor leaves.
    return indices, size


def loop_vmap(
    backend: Any,
    function: Callable[..., Any],
    vectorized_argnums: Union[int, Sequence[int]],
) -> Callable[..., Any]:
    """Keep eager pytree mapping, with validation before user side effects."""
    selected = _selected_argnums(vectorized_argnums)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        indices, size = _mapped_batch(backend, args, selected, "vmap")
        outputs = []
        for batch_index in range(size):
            sliced = tuple(
                (
                    backend.tree_map(lambda leaf: leaf[batch_index], arg)
                    if index in indices
                    else arg
                )
                for index, arg in enumerate(args)
            )
            outputs.append(function(*sliced, **kwargs))
        return backend.tree_map(lambda *leaves: backend.stack(leaves), *outputs)

    return wrapper


def native_vmap(
    backend: Any,
    function: Callable[..., Any],
    vectorized_argnums: Union[int, Sequence[int]],
) -> Callable[..., Any]:
    # Use the real batching transform, never the torch-compat loop shim.
    from jittor.vmap import vmap

    selected = _selected_argnums(vectorized_argnums)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        indices, _ = _mapped_batch(backend, args, selected, "native vmap")
        flat_args, input_spec = backend.tree_flatten(args)
        dimensions = []
        for index, arg in enumerate(args):
            leaves, _ = backend.tree_flatten(arg)
            dimensions.extend([0 if index in indices else None] * len(leaves))

        # Native pytrees only preserve plain lists/tuples/dicts. Give it flat
        # tuples and rebuild using the backend's richer pytree definitions.
        output_specs = []

        def flattened_function(*leaves: Any) -> Any:
            restored = backend.tree_unflatten(input_spec, leaves)
            token = _active_native_vmap.set(True)
            try:
                result = function(*restored, **kwargs)
            finally:
                _active_native_vmap.reset(token)
            flat_result, output_spec = backend.tree_flatten(result)
            if any(not backend.is_tensor(leaf) for leaf in flat_result):
                raise TypeError("native vmap output pytrees require tensor leaves")
            output_specs.append(output_spec)
            return tuple(flat_result)

        # In particular, never catch execution errors and re-run function:
        # tracing may already have advanced user state before an unsupported op.
        mapped = vmap(
            flattened_function, in_dims=tuple(dimensions), randomness="different"
        )
        flat_result = mapped(*flat_args)
        return backend.tree_unflatten(output_specs[0], flat_result)

    return wrapper
