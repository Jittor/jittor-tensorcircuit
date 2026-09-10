"""Preserve TensorCircuit pytrees around Jittor's opt-in batching transform."""

from contextvars import ContextVar
from typing import Any, Callable, Sequence, Union

_active_native_vmap: ContextVar[bool] = ContextVar("native_vmap_active", default=False)


def is_native_vmap_active() -> bool:
    """Whether an adapter-native mapped function is currently being traced."""
    return _active_native_vmap.get()


def native_vmap(
    backend: Any,
    function: Callable[..., Any],
    vectorized_argnums: Union[int, Sequence[int]],
) -> Callable[..., Any]:
    # Use the real batching transform, never the torch-compat loop shim.
    from jittor.batch_transform import BatchedVar, vmap

    if isinstance(vectorized_argnums, int):
        selected = (vectorized_argnums,)
    elif isinstance(vectorized_argnums, (tuple, list)):
        selected = tuple(vectorized_argnums)
    else:
        raise TypeError("vectorized_argnums must be an integer or sequence of integers")
    if not selected or any(not isinstance(index, int) for index in selected):
        raise ValueError("vectorized_argnums must contain at least one integer")

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if any(index < -len(args) or index >= len(args) for index in selected):
            raise ValueError("vectorized_argnums index is out of range")
        indices = tuple(index % len(args) for index in selected)
        if len(set(indices)) != len(indices):
            raise ValueError("vectorized_argnums must not contain duplicate positions")

        flat_args, input_spec = backend.tree_flatten(args)
        dimensions = []
        size = None
        for index, arg in enumerate(args):
            leaves, _ = backend.tree_flatten(arg)
            mapped = index in indices
            if mapped:
                if not leaves or any(not backend.is_tensor(leaf) for leaf in leaves):
                    raise TypeError("native vmap mapped pytrees require tensor leaves")
                for leaf in leaves:
                    if not leaf.shape:
                        raise ValueError(
                            "native vmap mapped tensors need a leading axis"
                        )
                    batch_size = int(leaf.shape[0])
                    if batch_size == 0:
                        raise ValueError("native vmap requires a nonempty leading axis")
                    if size is not None and size != batch_size:
                        raise ValueError("native vmap mapped batch sizes must match")
                    size = batch_size
            dimensions.extend([0 if mapped else None] * len(leaves))

        # Native pytrees only preserve plain lists/tuples/dicts. Give it flat
        # tuples and rebuild using the backend's richer pytree definitions.
        output_specs = []

        def flattened_function(*leaves: Any) -> Any:
            current_level = next(
                leaf.level
                for leaf, dimension in zip(leaves, dimensions)
                if dimension is not None
            )
            restored = backend.tree_unflatten(input_spec, leaves)
            token = _active_native_vmap.set(True)
            try:
                result = function(*restored, **kwargs)
            finally:
                _active_native_vmap.reset(token)
            flat_result, output_spec = backend.tree_flatten(result)
            if any(not backend.is_tensor(leaf) for leaf in flat_result):
                raise TypeError("native vmap output pytrees require tensor leaves")
            if any(
                isinstance(leaf, BatchedVar) and leaf.level != current_level
                for leaf in flat_result
            ):
                # Core vmap strips the outer wrapper before broadcasting such
                # outputs. This duplicates the outer axis and its gradients.
                raise NotImplementedError(
                    "native vmap cannot return an outer-level batched tensor "
                    "without the current batch level; use the default loop"
                )
            output_specs.append(output_spec)
            return tuple(flat_result)

        # In particular, never catch execution errors and re-run function:
        # tracing may already have advanced user state before an unsupported op.
        flat_result = vmap(flattened_function, in_dims=tuple(dimensions))(*flat_args)
        return backend.tree_unflatten(output_specs[0], flat_result)

    return wrapper
