"""Lower ACL contractions to rank-safe permutations and matrix products."""

from math import prod
from typing import Sequence, Tuple

import jittor as jt
import numpy as np

from ._acl import acl_complex_expand, acl_cpu, acl_getitem, acl_matmul, acl_transpose
from ._native_vmap import align_batched, wrap_batched
from ._types import Tensor

_Dims = Tuple[int, ...]


def _reorder(x: Tensor, before: str, after: str) -> Tensor:
    if before == after:
        return x
    return acl_transpose(x, tuple(before.index(c) for c in after))


def _contract(a: Tensor, b: Tensor, sa: str, sb: str, output: str) -> Tensor:
    """Shared output labels are batch axes. Other shared labels form K."""
    batch = "".join(c for c in output if c in sa and c in sb)
    left = "".join(c for c in sa if c not in sb)
    right = "".join(c for c in sb if c not in sa)
    inner = "".join(c for c in sa if c in sb and c not in output)
    sizes = dict(zip(sa, a.shape))
    for c, size in zip(sb, b.shape):
        previous = sizes.setdefault(c, size)
        if previous == 1:
            sizes[c] = size
        elif size != 1 and size != previous:
            raise ValueError("contracted dimensions must match or broadcast")

    def shape(labels: str) -> _Dims:
        return tuple(sizes[c] for c in labels)

    if 0 in sizes.values():
        return jt.array(np.zeros(shape(output), dtype=str(a.dtype)), dtype=str(a.dtype))

    def matrix(x: Tensor, labels: str, rows: str, cols: str) -> Tensor:
        order = batch + rows + cols
        x = _reorder(x, labels, order)
        prefix = tuple(x.shape[: len(batch)])
        target = prefix + shape(rows + cols)
        if tuple(x.shape) != target:
            x = acl_complex_expand(x, target)
        return x.reshape(prefix + (prod(shape(rows)), prod(shape(cols))))

    result = acl_matmul(matrix(a, sa, left, inner), matrix(b, sb, inner, right))
    order = batch + left + right
    return _reorder(result.reshape(shape(order)), order, output)


def acl_tensordot(a: Tensor, b: Tensor, axes1: _Dims, axes2: _Dims) -> Tensor:
    if a.dtype != b.dtype:
        raise RuntimeError("tensordot operands must have the same dtype")
    if len(axes1) != len(axes2):
        raise ValueError("tensordot contracted dimensions must match")
    (a, b), levels, batch = align_batched(a, b)
    # Internal labels are unrestricted by einsum's 52 ASCII letters.
    depth = len(batch)
    sa = "".join(map(chr, range(len(a.shape))))
    right = list(sa[:depth]) + [chr(len(sa) + i) for i in range(len(b.shape) - depth)]
    for i, j in zip(axes1, axes2):
        right[j + depth] = sa[i + depth]
    output = "".join(c for i, c in enumerate(sa) if i - depth not in axes1)
    output += "".join(c for i, c in enumerate(right[depth:]) if i not in axes2)
    return wrap_batched(_contract(a, b, sa, "".join(right), output), levels)


def _normalize(x: Tensor, labels: str, keep: str) -> Tuple[Tensor, str]:
    """Take diagonals, then reduce labels appearing only on this operand."""
    for c in dict.fromkeys(labels):
        while labels.count(c) > 1:
            i, j = labels.index(c), labels.rindex(c)
            size = x.shape[i]
            if size != x.shape[j]:
                raise ValueError("einsum repeated dimensions must match")
            rest = tuple(k for k in range(len(labels)) if k not in (i, j))
            x = acl_transpose(x, rest + (i, j))
            prefix = tuple(x.shape[:-2])
            x = x.reshape((prod(prefix), size * size))
            x = acl_getitem(x, (slice(None), slice(None, None, size + 1)))
            x = x.reshape(prefix + (size,))
            labels = "".join(labels[k] for k in rest) + c
    retained = "".join(c for c in labels if c in keep)
    if retained != labels:
        order = retained + "".join(c for c in labels if c not in keep)
        x = _reorder(x, labels, order)
        shape = tuple(x.shape[: len(retained)])
        x = x.reshape((prod(shape), prod(x.shape[len(retained) :])))
        if str(x.dtype) == "complex64":
            x = jt.nn.view_as_complex(jt.nn.view_as_real(x).sum(1))
        elif str(x.dtype) == "float32":
            x = x.sum(1)
        else:
            x = acl_cpu(jt.sum, x, dim=1)
        x = x.reshape(shape)
    return x, retained


def acl_einsum(expression: str, tensors: Sequence[Tensor]) -> Tensor:
    # As in Jittor's einsum, parse ellipses and implicit output using only
    # shape stand-ins. Never materialize or detach the physical operands.
    dummy = [np.empty((1,) * len(t.shape)) for t in tensors]
    parse = getattr(np.core.einsumfunc, "_parse_einsum_input")
    inputs, output, _ = parse([expression, *dummy])
    values, levels, batch = align_batched(*tensors)
    prefix = "".join(map(chr, range(len(batch))))
    output = prefix + output
    labels = [prefix + s for s in inputs.split(",")]
    if len(labels) != len(values) or any(
        len(s) != len(x.shape) for s, x in zip(labels, values)
    ):
        raise ValueError("einsum operand ranks do not match the expression")
    operands = []
    for i, x in enumerate(values):
        keep = output + "".join(labels[:i] + labels[i + 1 :])
        operands.append(_normalize(x, labels[i], keep))
    while len(operands) > 1:
        # Contract connected operands first to avoid unnecessary outer products.
        i, j = max(
            ((i, j) for i in range(len(operands)) for j in range(i + 1, len(operands))),
            key=lambda ij: len(set(operands[ij[0]][1]) & set(operands[ij[1]][1])),
        )
        b, sb = operands.pop(j)
        a, sa = operands.pop(i)
        keep = output + "".join(s for _, s in operands)
        result = "".join(c for c in dict.fromkeys(sa + sb) if c in keep)
        operands.append((_contract(a, b, sa, sb, result), result))
    value, order = operands[0]
    return wrap_batched(_reorder(value, order, output), levels)
