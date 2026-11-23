"""Shared backend types, including Jittor batched variables when available."""

from typing import Any, Sequence, Tuple, Union

import jittor as jt

Tensor = Any
ArgNums = Union[int, Sequence[int]]

JITTOR_TENSOR_TYPES: Tuple[Any, ...]
try:
    from jittor.vmap import BatchedVar
except ImportError:
    JITTOR_TENSOR_TYPES = (jt.Var,)
else:
    JITTOR_TENSOR_TYPES = (jt.Var, BatchedVar)
