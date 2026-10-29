"""CUDA metadata caching must preserve device policy and native fallbacks."""

from unittest.mock import patch

import jittor as jt
import pytest

from jittor_tensorcircuit.backend import _tensordot_plan
from test_tensordot_contracts import _check, _data


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_plan_routes_by_profile_and_reuses_metadata_not_values(
    jittorb, jittor_device, dtype
):
    _tensordot_plan.cache_clear()
    native = jt.nn.tensordot
    a, b = _data((2, 3), dtype), _data((3, 4), dtype, 0.1)
    x, y = jittorb.convert_to_tensor(a), jittorb.convert_to_tensor(b)
    with patch.object(jt.nn, "tensordot", wraps=native) as planner:
        first = jittorb.tensordot(x, y, [[-1], [0]])
        second = jittorb.tensordot(x + 1, y, [[1], [-2]])
    if jittor_device == "cuda":
        assert planner.call_count == 0
        assert _tensordot_plan.cache_info().misses == 1
        assert _tensordot_plan.cache_info().hits == 1
    else:
        assert planner.call_count == 2
        assert _tensordot_plan.cache_info().currsize == 0
    _check(jittorb, first, a @ b, jittor_device)
    _check(jittorb, second, (a + 1) @ b, jittor_device)


@pytest.mark.parametrize(
    "left,right,axes,dtypes",
    [
        ((2, 3), (3, 4), 1, ("float32",) * 2),
        ((2, 1), (3, 4), [[1], [0]], ("complex64",) * 2),
        ((2, 1), (1, 4), [[1], [0]], ("complex64",) * 2),
        ((2, 0), (0, 4), [[1], [0]], ("float32",) * 2),
        ((0, 3), (3, 4), [[1], [0]], ("complex64",) * 2),
        ((2, 3), (3, 4), [[1], [0]], ("float32", "complex64")),
        ((2, 3), (3, 4), [[1], [0]], ("int32",) * 2),
        ((2, 3), (3, 4), [[1], [0]], ("float16",) * 2),
        ((2, 3), (4, 5), [[1], [0]], ("complex64",) * 2),
        ((2, 3), (3, 4), [[1], [0, 1]], ("complex64",) * 2),
    ],
)
def test_plan_special_cases_retain_native_dispatch(jittorb, left, right, axes, dtypes):
    operands = [
        jittorb.convert_to_tensor(_data(shape, dtype))
        for shape, dtype in zip((left, right), dtypes)
    ]
    marker = jittorb.zeros((1,), dtype="float32")
    with patch.object(jt.nn, "tensordot", return_value=marker) as planner:
        jittorb.tensordot(*operands, axes)
    assert planner.call_count == 1
    assert all(
        actual is expected for actual, expected in zip(planner.call_args.args, operands)
    )


@pytest.mark.parametrize("materialized", [False, True])
def test_plan_explicit_host_placement_retains_cpu_values_and_ad(jittorb, materialized):
    _tensordot_plan.cache_clear()
    a, b = _data((2, 3), "complex64"), _data((3, 4), "complex64", 0.1)
    # Native .cpu() only stages storage on the host (FollowRuntime). Use the
    # core construction scope to test an explicit CPU graph placement.
    placement = jt.core._set_construction_placement(0, 0)
    try:
        x, y = [jittorb.convert_to_tensor(v) for v in (a, b)]
    finally:
        jt.core._restore_construction_placement(placement)
    assert x.placement_backend == y.placement_backend == 0
    assert x.device_id == y.device_id == -1
    assert jt.core.dispatch_context([x, y])[0] == "cpu"
    if materialized:
        x.sync()
        y.sync()
    with patch.object(jt.nn, "tensordot", wraps=jt.nn.tensordot) as planner:
        value = jittorb.tensordot(x, y, [[1], [0]])
    assert planner.call_count == 1
    assert _tensordot_plan.cache_info().currsize == 0
    gradients = jt.grad(jittorb.sum(jittorb.real(value * jittorb.conj(value))), [x, y])
    expected = a @ b
    for actual, reference in zip(
        (value, *gradients),
        (expected, 2 * expected @ b.conj().T, 2 * a.conj().T @ expected),
    ):
        _check(jittorb, actual, reference, "cpu")


@pytest.mark.parametrize("materialized", [False, True])
def test_plan_host_staging_retains_native_runtime_dispatch(
    jittorb, jittor_device, materialized
):
    _tensordot_plan.cache_clear()
    a, b = _data((2, 3), "complex64"), _data((3, 4), "complex64", 0.1)
    x, y = [jittorb.device_move(jittorb.convert_to_tensor(v), "cpu") for v in (a, b)]
    assert x.placement_backend == y.placement_backend == -1
    assert jt.core.dispatch_context([x, y])[0] == jittor_device
    if materialized:
        x.sync()
        y.sync()
        assert x.location() == y.location() == "cpu"
    with patch.object(jt.nn, "tensordot", wraps=jt.nn.tensordot) as planner:
        value = jittorb.tensordot(x, y, [[1], [0]])
    assert planner.call_count == (0 if jittor_device == "cuda" else 1)
    native = jt.nn.tensordot(x, y, dims=[[1], [0]])
    expected = a @ b
    for result in (value, native):
        gradients = jt.grad(
            jittorb.sum(jittorb.real(result * jittorb.conj(result))), [x, y]
        )
        for actual, reference in zip(
            (result, *gradients),
            (expected, 2 * expected @ b.conj().T, 2 * a.conj().T @ expected),
        ):
            _check(jittorb, actual, reference, jittor_device)


def test_plan_mixed_explicit_axis_dtypes_still_raise(jittorb):
    a, b = jittorb.ones((2, 3), dtype="float32"), jittorb.ones(
        (3, 4), dtype="complex64"
    )
    with pytest.raises(RuntimeError, match="same dtype"):
        jittorb.tensordot(a, b, [[1], [0]])


def test_plan_is_bounded_and_contains_only_integer_metadata(jittorb):
    _tensordot_plan.cache_clear()
    first = _tensordot_plan((2, 3), (3, 4), (1,), (0,))
    for size in range(5, 270):
        plan = _tensordot_plan((2, 3), (3, size), (1,), (0,))
        assert all(type(value) is int for part in plan for value in part)
    assert _tensordot_plan.cache_info().currsize == 256
    previous_misses = _tensordot_plan.cache_info().misses
    assert _tensordot_plan((2, 3), (3, 4), (1,), (0,)) == first
    assert _tensordot_plan.cache_info().misses == previous_misses + 1
    _tensordot_plan.cache_clear()
