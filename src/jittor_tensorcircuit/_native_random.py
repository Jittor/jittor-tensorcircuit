"""Opt-in device-native RNG with eager state advancement, not host sampling.

Jittor advances a Generator when a lazy random op executes, not when it is
constructed. Materialize each random primitive before returning so subsequent
draws, state snapshots and reseeding observe Python call order. This is an eager
adapter contract; it does not provide compiled or vmapped random transforms.
"""

from operator import index
from typing import Any, Callable, Sequence, Tuple
import warnings

import jittor as jt
import numpy as np


def is_native_generator(generator: Any) -> bool:
    generator_type = getattr(jt.core, "Generator", None)
    return generator_type is not None and isinstance(generator, generator_type)


def make_native_generator(seed: Any = None) -> Any:
    if is_native_generator(seed):
        _warn_native_cuda(seed)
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
    _warn_native_cuda(generator)
    return generator


def _warn_native_cuda(generator: Any) -> None:
    if str(generator.device).startswith("cuda"):
        warnings.warn(
            "Native CUDA RNG is experimental: float64 streams (including "
            "categorical draws) have a known core error restoring nonzero state. "
            "Use the default NumPy mode for reliable checkpoint replay.",
            RuntimeWarning,
            stacklevel=3,
        )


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
    with jt.flag_scope(amp_reg=0):
        result = jt.random(shape, dtype, distribution, generator=generator)
        # This executes the device RNG, but never fetches the samples to CPU.
        result.sync()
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
    cumsum: Callable[..., Any],
) -> Any:
    """Sample indices on device, retaining gradients to candidate values.

    Weight validation synchronizes two scalars, never the weight vector or
    samples. A device scan avoids native multinomial's CUDA float64 CUB path;
    searchsorted avoids allocating a samples-by-candidates comparison matrix.
    The discrete draw is not differentiable with respect to probabilities.
    """
    _check_device(generator)
    if any(size < 0 for size in shape):
        raise ValueError("random sample dimensions must be nonnegative")
    count = values.shape[0]
    if weights is None:
        probabilities = jt.ones((count,), dtype="float64")
    else:
        if not isinstance(weights, jt.Var):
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
        # Self-comparison is not a NaN check under Jittor's CPU -Ofast
        # fusion. isnan uses a separate -O2 code op, preserving the mask.
        # Do not use isfinite: its float(x) cast rejects large finite f64
        # weights on CPU. That cast is harmless for detecting NaNs alone.
        valid = (
            ~jt.isnan(probabilities)
            & (probabilities.abs() != float("inf"))
            & (probabilities >= 0)
        )
        if not bool(valid.all().item()):
            raise ValueError("probabilities must be finite nonnegative weights")
    maximum = probabilities.max()
    if float(maximum.item()) == 0:
        raise ValueError("probabilities must have a positive sum")
    if any(size == 0 for size in shape):
        return values[jt.zeros(shape, dtype="int64")]
    cumulative = cumsum(probabilities / maximum)
    cumulative = cumulative / cumulative[-1]
    size = int(np.prod(shape, dtype=np.int64))
    uniform = _draw(generator, (size,), "float64", "uniform")
    # right=True skips leading/interior zero-weight plateaus, including u=0.
    indices = jt.searchsorted(cumulative, uniform, right=True).reshape(shape)
    return values[indices]
