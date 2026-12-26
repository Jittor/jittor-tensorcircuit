"""Layout operations with at most eight physical axes per Ascend kernel."""

from functools import lru_cache
from itertools import combinations
from math import prod
from numbers import Integral
from typing import Any, Iterator, List, Optional, Sequence, Tuple

import jittor as jt
import numpy as np

from . import _acl
from ._native_vmap import unwrap_batched, wrap_batched
from ._types import Tensor

_Dims = Tuple[int, ...]
_Stage = Tuple[_Dims, _Dims]


def _partition(order: _Dims) -> _Stage:
    """Choose up to seven cuts that join the most target neighbors."""
    n = len(order)
    if n <= 8:
        return tuple(range(n)), order
    successor = dict(zip(order, order[1:]))
    best: _Stage = ((), ())
    score = -1

    # An exhaustive two-stage search is small up to the 15-block limit.
    # For larger permutations grow cuts around each desired join. Each
    # additional cut can expose both a new start and a new end.
    def candidates() -> Iterator[_Dims]:
        if n <= 15:
            yield from combinations(range(1, n), 7)
            return
        joins = [{a + 1, b} for a, b in successor.items()]
        for a, join in zip(successor, joins):
            # Isolating the predecessor guarantees at least one legal join.
            cuts = {0, n, a} | join
            while len(cuts) < 9:
                missing = [edge - cuts for edge in joins if edge - cuts]
                if not missing:
                    break
                cuts.add(min(missing, key=len).pop())
            yield tuple(sorted(cuts - {0, n}))

    for cuts in candidates():
        starts = (0,) + cuts
        # Form chains of intervals whose boundary elements are neighbors
        # in the output. A cycle requires dropping exactly one link.
        links = {}
        for start, end in zip(starts, cuts + (n,)):
            neighbor = successor.get(end - 1)
            if neighbor in starts and neighbor != start:
                links[start] = neighbor
        roots = set(starts) - set(links.values())
        sequence: List[int] = []
        count = 0
        for first in (*sorted(roots), *starts):
            if first in sequence:
                continue
            current = first
            sequence.append(current)
            while current in links and links[current] not in sequence:
                current = links[current]
                sequence.append(current)
                count += 1
        if count > score:
            score = count
            best = starts, tuple(starts.index(s) for s in sequence)
            if n - count <= 8 or count == 7:
                break
    return best


@lru_cache(maxsize=256)
def _stages(shape: _Dims, axes: _Dims) -> Tuple[_Stage, ...]:
    """Re-collapse surviving runs after every block permutation."""
    live = [i for i, size in enumerate(shape) if size != 1]
    target = [i for i in axes if shape[i] != 1]
    stages = []
    while live != target:
        order = tuple(live.index(i) for i in target)
        starts = sorted(
            [order[0]] + [b for a, b in zip(order, order[1:]) if b != a + 1]
        )
        reduced = tuple(starts.index(i) for i in order if i in starts)
        cuts, perm = _partition(reduced)
        offsets = [starts[i] for i in cuts] + [len(live)]
        groups = [live[a:b] for a, b in zip(offsets, offsets[1:])]
        sizes = tuple(prod(shape[i] for i in group) for group in groups)
        stages.append((sizes, perm))
        live = [i for block in perm for i in groups[block]]
    return tuple(stages)


def acl_transpose(x: Tensor, perm: Optional[Sequence[int]] = None) -> Tensor:
    rank = len(x.shape)
    axes = tuple(reversed(range(rank))) if perm is None else tuple(perm)
    if not axes:
        return x
    if not _acl.is_acl_tensors((x,)):
        return x.transpose(axes)
    axes = tuple(i + rank if i < 0 else i for i in axes)
    if sorted(axes) != list(range(rank)):
        raise ValueError("transpose axes must be a permutation")
    value, levels = unwrap_batched(x)
    depth = len(levels)
    axes = tuple(range(depth)) + tuple(i + depth for i in axes)
    shape = tuple(value.shape)
    target = tuple(shape[i] for i in axes)
    if 0 in shape:
        value = value.reshape(target)
    elif 2 <= len(shape) <= 8 and axes == (
        *range(len(shape) - 2),
        len(shape) - 1,
        len(shape) - 2,
    ):
        # Preserve Jittor's matrix transpose metadata, including storage views.
        value = value.transpose(axes)
    elif str(value.dtype) in _acl.WIDE:
        value = _acl.acl_cpu(lambda t: t.transpose(axes), value)
    else:
        for sizes, order in _stages(shape, axes):
            value = value.reshape(sizes).permute(order)
        value = value.reshape(target)
    return wrap_batched(value, levels)


def _slice_axes(value: Tensor, keys: Tuple[Any, ...], complex64: bool) -> Tensor:
    """Slice one logical axis at a time, collapsing its prefix and suffix."""
    shape = tuple(value.shape[:-1] if complex64 else value.shape)
    consumed = sum(k is not None and k is not Ellipsis for k in keys)
    if consumed > len(shape) or sum(k is Ellipsis for k in keys) > 1:
        raise IndexError("invalid tensor index")
    remaining = (slice(None),) * (len(shape) - consumed)
    if any(k is Ellipsis for k in keys):
        pos = next(i for i, k in enumerate(keys) if k is Ellipsis)
        keys = keys[:pos] + remaining + keys[pos + 1 :]
    else:
        keys += remaining
    result: List[int] = []
    axis = 0
    pair = (2,) if complex64 else ()
    for key in keys:
        if key is None:
            result.append(1)
            continue
        size = shape[axis]
        axis += 1
        if isinstance(key, slice):
            selected = range(*key.indices(size))
            if selected == range(size):
                result.append(size)
                continue
        elif isinstance(key, Integral):
            if not -size <= key < size:
                raise IndexError("tensor index is out of bounds")
        else:
            # Flatten the array index too: its logical axes replace a single
            # physical axis and are restored after indexing.
            index = key if isinstance(key, jt.Var) else jt.array(np.asarray(key))
            index_shape = tuple(index.shape)
            key = index.reshape((prod(index_shape),))
        physical = (prod(result), size, prod(shape[axis:])) + pair
        value = value.reshape(physical)[:, key, ...]
        if isinstance(key, slice):
            result.append(len(selected))
        elif not isinstance(key, Integral):
            result.extend(index_shape)
    return value.reshape(tuple(result) + pair)


def acl_getitem(x: Tensor, index: Any) -> Tensor:
    if not _acl.is_acl_tensors((x,)):
        return x[index]
    value, levels = unwrap_batched(x)
    keys = index if isinstance(index, tuple) else (index,)
    keys = (slice(None),) * len(levels) + keys
    advanced = [
        k
        for k in keys
        if k is not None and k is not Ellipsis and not isinstance(k, (slice, Integral))
    ]
    single_index = len(advanced) == 1 and str(
        advanced[0].dtype
        if isinstance(advanced[0], jt.Var)
        else np.asarray(advanced[0]).dtype
    ).startswith(("int", "uint"))
    complex64 = str(value.dtype) == "complex64"
    if str(value.dtype) in _acl.WIDE or (
        advanced and not single_index and len(value.shape) + complex64 > 8
    ):
        # Boolean masks and jointly broadcast array indices must remain one
        # indexing expression. Move tensor indices with the source.
        def host_index(t: Tensor, *indices: Tensor) -> Tensor:
            it = iter(indices)
            return t[tuple(next(it) if isinstance(k, jt.Var) else k for k in keys)]

        result = _acl.acl_cpu(
            host_index, value, *(k for k in keys if isinstance(k, jt.Var))
        )
    else:
        if complex64:
            shape = tuple(value.shape)
            value = jt.nn.view_as_real(value.reshape((prod(shape),))).reshape(
                shape + (2,)
            )
        if not advanced or single_index:
            result = _slice_axes(value, keys, complex64)
        else:
            result = value[
                (
                    keys + (slice(None),)
                    if complex64 and any(k is Ellipsis for k in keys)
                    else keys
                )
            ]
        if complex64:
            target = tuple(result.shape[:-1])
            result = jt.nn.view_as_complex(result.reshape((prod(target), 2))).reshape(
                target
            )
    return wrap_batched(result, levels)


def acl_slice(x: Tensor, starts: Sequence[int], sizes: Sequence[int]) -> Tensor:
    return acl_getitem(x, tuple(slice(i, i + n) for i, n in zip(starts, sizes)))
