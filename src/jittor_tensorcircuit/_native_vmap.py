"""Validated pytree mapping and Jittor's opt-in native batching transform."""

from contextvars import ContextVar
from operator import index as integer_index
from typing import Any, Callable, Sequence, Tuple, Union

_active_native_vmap: ContextVar[bool] = ContextVar("native_vmap_active", default=False)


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
    import jittor as jt

    if not isinstance(value, jt.Var):
        from jittor.vmap import BatchedVar

        return BatchedVar(clone_gradient_target(value.value), value.level)
    cloned = value.clone()
    # A private copy of a detached step input can have both is_stop_grad()
    # and requires_grad false. Start only disabled targets: start_grad()
    # detaches live inputs and would break higher-order derivatives.
    if value.is_stop_grad() or not value.requires_grad:
        cloned.start_grad()
    return cloned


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
        flat_result = vmap(flattened_function, in_dims=tuple(dimensions))(*flat_args)
        return backend.tree_unflatten(output_specs[0], flat_result)

    return wrapper
