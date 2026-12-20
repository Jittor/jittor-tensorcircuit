"""Device-native RNG and batching rules shared with NumPy streams.

CPU Generators advance at execution; CUDA Philox streams reserve positions
when random ops are constructed. Materialize each primitive before returning
to retain one eager contract for draws, snapshots and reseeding on both devices.
Native vmap draws all independent samples in one physical allocation.
"""

from operator import index
from typing import TYPE_CHECKING, Any, Callable, Sequence, Tuple

import jittor as jt
import numpy as np

from ._native_vmap import (
    active_random_levels,
    align_batched,
    is_native_vmap_active,
    wrap_batched,
)
from ._types import JITTOR_TENSOR_TYPES

if TYPE_CHECKING:
    from .backend import JittorBackend


def random_shape(shape: Tuple[int, ...]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Return the independent map levels and the physical sample shape."""
    if not is_native_vmap_active():
        return (), shape
    levels, sizes = active_random_levels()
    return levels, sizes + shape


def physical_draw(draw: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Avoid applying the core random batching rule twice to an explicit prefix."""
    if not is_native_vmap_active():
        return draw(*args, **kwargs)
    from jittor.vmap import _active_batch_context

    # jt.rand and jt.randn can themselves dispatch through patched jt.random.
    # Suspend only for construction of this one fully shaped physical leaf.
    saved = _active_batch_context[:]
    _active_batch_context.clear()
    try:
        return draw(*args, **kwargs)
    finally:
        _active_batch_context[:] = saved


def is_native_generator(generator: Any) -> bool:
    generator_type = getattr(jt.core, "Generator", None)
    return generator_type is not None and isinstance(generator, generator_type)


def make_native_generator(seed: Any = None) -> Any:
    if is_native_generator(seed):
        return seed
    generator_type = getattr(jt.core, "Generator", None)
    if generator_type is None:
        raise NotImplementedError("this Jittor build has no native Generator")
    if seed is not None:
        seed = index(seed)
        if not -(2**63) <= seed < 2**63:
            raise ValueError("native Generator seeds must fit in signed int64")
    # torch_compat.Generator currently discards the ordinal in cuda:N. Use
    # the core binding so the state and allocation device agree exactly.
    device = f"cuda:{max(int(jt.flags.device_id), 0)}" if jt.flags.use_cuda else "cpu"
    generator = generator_type(device)
    if seed is not None:
        generator.manual_seed(seed)
    return generator


def _check_device(generator: Any) -> None:
    expected = f"cuda:{max(int(jt.flags.device_id), 0)}" if jt.flags.use_cuda else "cpu"
    actual = str(generator.device)
    if actual == "cuda":
        actual = "cuda:0"
    if actual != expected:
        raise ValueError(
            f"native Generator device {actual!r} does not match {expected!r}"
        )


def _draw(generator: Any, shape: Sequence[int], dtype: str, distribution: str) -> Any:
    _check_device(generator)
    if any(size < 0 for size in shape):
        raise ValueError("random sample dimensions must be nonnegative")
    if any(size == 0 for size in shape):
        return jt.zeros(shape, dtype=dtype)
    with jt.flag_scope(amp_reg=0, keep_graph=0):
        result = physical_draw(
            jt.random, shape, dtype, distribution, generator=generator
        )
        # This executes the device RNG, but never fetches the samples to CPU.
        # Finish this eager primitive even inside a refused capture: retaining
        # RandomOp would execute it again when the enclosing graph is finished,
        # advancing a CPU Generator twice for one call. Do not flush unrelated
        # pending graphs while materializing this independent random leaf.
        result.sync(weak_sync=False)
        if distribution == "uniform" and jt.flags.use_cuda:
            # cuRAND yields (0, 1], while this API promises [0, 1).
            result = 1 - result
            # A tiny positive cuRAND f32 value can round 1-u back to one.
            scalar_type = np.dtype(dtype).type
            upper = np.nextafter(scalar_type(1), scalar_type(0))
            result = jt.minimum(result, jt.array(upper, dtype=dtype))
    return result


def native_randn(
    generator: Any, shape: Tuple[int, ...], mean: float, stddev: float, dtype: str
) -> Any:
    if not np.isfinite(mean) or not np.isfinite(stddev) or stddev < 0:
        raise ValueError("normal parameters must be finite with stddev >= 0")
    return _draw(generator, shape, dtype, "normal") * stddev + mean


def native_randu(
    generator: Any, shape: Tuple[int, ...], low: float, high: float, dtype: str
) -> Any:
    if (
        not np.isfinite(low)
        or not np.isfinite(high)
        or high < low
        or not np.isfinite(high - low)
    ):
        raise ValueError("uniform boundaries must be finite with low <= high")
    scalar_type = np.dtype(dtype).type
    with np.errstate(over="ignore"):
        typed_low = scalar_type(low)
        typed_high = scalar_type(high)
        typed_span = scalar_type(high - low)
    if not all(np.isfinite(value) for value in (typed_low, typed_high, typed_span)):
        raise ValueError("uniform boundaries and width must be representable in dtype")
    if low == high:
        return _draw(generator, shape, dtype, "uniform") * 0 + low
    # Affine rounding can turn a unit sample strictly below one into high.
    # Clamp to the representable interval, not blindly nextafter(cast(high)):
    # cast(high) may already lie strictly below the requested Python bound.
    lower = typed_low
    if float(lower) < low:
        lower = np.nextafter(lower, scalar_type(np.inf))
    upper = typed_high
    if float(upper) >= high:
        upper = np.nextafter(upper, scalar_type(-np.inf))
    if lower > upper:
        raise ValueError("uniform interval contains no value representable in dtype")
    result = _draw(generator, shape, dtype, "uniform") * (high - low) + low
    return jt.minimum(
        jt.maximum(result, jt.array(lower, dtype=dtype)), jt.array(upper, dtype=dtype)
    )


def native_randc(
    generator: Any,
    values: Any,
    shape: Tuple[int, ...],
    weights: Any,
    backend: "JittorBackend",
) -> Any:
    """Invert a CDF on device, retaining gradients to candidate values.

    Weight validation synchronizes two scalars, never the weight vector or
    samples. The supplied backend scan keeps the CDF on device; searchsorted
    avoids allocating a samples-by-candidates comparison matrix.
    The discrete draw is not differentiable with respect to probabilities.
    """
    native = is_native_generator(generator)
    if native:
        _check_device(generator)
    if any(size < 0 for size in shape):
        raise ValueError("random sample dimensions must be nonnegative")
    count = values.shape[0]
    if weights is None:
        probabilities = jt.ones((count,), dtype="float64")
    else:
        if not isinstance(weights, JITTOR_TENSOR_TYPES):
            array = np.asarray(weights)
            if np.iscomplexobj(array):
                raise ValueError("probabilities must be real nonnegative weights")
            probabilities = jt.array(array, dtype="float64")
        else:
            if str(weights.dtype).startswith("complex"):
                raise ValueError("probabilities must be real nonnegative weights")
            probabilities = weights.detach().cast("float64")
        if tuple(probabilities.shape) != (count,):
            raise ValueError("probabilities must be a vector matching the candidates")
    random_levels = active_random_levels() if is_native_vmap_active() else ((), ())
    (candidates, probabilities), levels, sizes = align_batched(
        values, probabilities, extra_levels=random_levels
    )
    if weights is not None:
        # Reject NaN and both infinities without narrowing large float64
        # weights or relying on a self-comparison as the NaN check.
        valid = (
            jt.logical_not(jt.isnan(probabilities))
            & (probabilities.abs() != float("inf"))
            & (probabilities >= 0)
        )
        if not bool(valid.all().item()):
            raise ValueError("probabilities must be finite nonnegative weights")
    maximum = jt.max(probabilities, dims=(len(sizes),), keepdims=True)
    if bool((maximum == 0).any().item()):
        raise ValueError("probabilities must have a positive sum")
    size = int(np.prod(shape, dtype=np.int64))
    if not size:
        indices = wrap_batched(jt.zeros(sizes + shape, dtype="int64"), levels)
        return backend.gather(wrap_batched(candidates, levels), indices)

    cumulative = backend.cumsum(probabilities / maximum, axis=-1)
    cumulative = cumulative / cumulative[..., -1:]
    draw_shape = sizes + (size,)
    if native:
        uniform = _draw(generator, draw_shape, "float64", "uniform")
    else:
        uniform = jt.array(generator.uniform(size=draw_shape), dtype="float64")
    # right=True skips leading/interior zero-weight plateaus, including u=0.
    indices = backend.searchsorted(
        wrap_batched(cumulative, levels), wrap_batched(uniform, levels), side="right"
    )
    return backend.gather(wrap_batched(candidates, levels), indices.reshape(shape))
