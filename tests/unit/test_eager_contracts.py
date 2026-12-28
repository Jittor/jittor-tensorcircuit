"""Eager conversion, tree and control-flow boundaries used by public callers."""

from collections import OrderedDict, defaultdict, namedtuple

import jittor as jt
import numpy as np
import pytest


def _check(backend, value, expected, device):
    value.sync()
    if np.asarray(expected).size:
        assert backend.device(value) == (
            "gpu:0" if device in ("cuda", "acl") else "cpu"
        )
    np.testing.assert_allclose(backend.numpy(value), expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize(
    "dtype", ["bool", "int64", "float32", "float64", "complex64", "complex128"]
)
@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_item_preserves_scalar_type_and_value(jittorb, jittor_device, dtype, shape):
    data = np.asarray(2 + 0.5j if "complex" in dtype else 2, dtype=dtype).reshape(shape)
    tensor = jittorb.convert_to_tensor(data)
    _check(jittorb, tensor, data, jittor_device)
    result = jittorb.item(tensor)
    assert type(result) is type(data.item())
    assert result == data.item()


@pytest.mark.parametrize("shape", [(0,), (2,), (2, 2)])
def test_item_rejects_non_scalar_cardinality(jittorb, shape):
    with pytest.raises((ValueError, RuntimeError)):
        jittorb.item(jittorb.zeros(shape, dtype="float32"))


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_conversion_identity_and_real_cast_keep_source_and_gradient(
    jittorb, jittor_device, dtype
):
    data = np.asarray([0.25 + 0.5j, -0.75 - 0.2j], dtype=dtype)
    x = jittorb.convert_to_tensor(data)
    assert jittorb.convert_to_tensor(x) is x
    real_dtype = "float64" if dtype == "complex128" else "float32"
    y = jittorb.cast(x, real_dtype)
    grad = jt.grad(jittorb.sum(y * y), x)
    _check(jittorb, grad, 2 * data.real + 0j, jittor_device)
    _check(jittorb, x, data, jittor_device)
    assert jittorb.dtype(x) == dtype
    assert jittorb.dtype(y) == real_dtype


def test_rich_tree_round_trip_keeps_structure_and_repeated_leaf_identity(jittorb):
    pair = namedtuple("Pair", "first second")
    x = jittorb.ones((2,), dtype="float32")
    tree = OrderedDict([("z", pair(x, None)), ("a", defaultdict(list, {"w": [x]}))])
    leaves, spec = jittorb.tree_flatten(tree)
    assert len(leaves) == 2 and all(leaf is x for leaf in leaves)
    restored = jittorb.tree_unflatten(spec, leaves)
    assert isinstance(restored, OrderedDict) and list(restored) == ["z", "a"]
    assert isinstance(restored["z"], pair) and restored["z"].second is None
    assert isinstance(restored["a"], defaultdict)
    assert restored["a"].default_factory is list
    assert restored["z"].first is restored["a"]["w"][0] is x
    mapped = jittorb.tree_map(lambda a, b: a + b, tree, restored)
    np.testing.assert_array_equal(jittorb.numpy(mapped["z"].first), [2, 2])
    with pytest.raises((TypeError, ValueError)):
        jittorb.tree_map(lambda a, b: a + b, {"x": x}, {"y": x})


@pytest.mark.parametrize("selected", [False, True])
def test_cond_only_runs_selected_branch_and_preserves_ad(
    jittorb, jittor_device, selected
):
    calls = []
    x = jittorb.convert_to_tensor(np.asarray([0.3, -0.7], np.float32))

    def loss(value):
        def branch(flag, coefficient):
            calls.append(flag)
            return jittorb.sum(value * value) * coefficient

        return jittorb.cond(selected, lambda: branch(True, 2), lambda: branch(False, 3))

    gradient = jittorb.grad(loss)(x)
    assert calls == [selected]
    _check(
        jittorb,
        gradient,
        np.asarray([0.3, -0.7]) * (4 if selected else 6),
        jittor_device,
    )


@pytest.mark.parametrize("index", [0, 1, -1])
def test_switch_preserves_eager_index_and_selected_branch(
    jittorb, jittor_device, index
):
    calls = []

    def branch(number):
        calls.append(number)
        return jittorb.convert_to_tensor(np.asarray(number, np.float32))

    actual = jittorb.switch(
        jittorb.convert_to_tensor(np.asarray(index, np.int64)),
        [lambda: branch(0), lambda: branch(1)],
    )
    assert calls == [index % 2]
    _check(jittorb, actual, index % 2, jittor_device)


@pytest.mark.parametrize("index", [0.0, 1.2])
def test_switch_rejects_float_index_without_executing_branch(jittorb, index):
    calls = []
    with pytest.raises(TypeError):
        jittorb.switch(
            jittorb.convert_to_tensor(np.asarray(index, np.float32)),
            [lambda: calls.append(0), lambda: calls.append(1)],
        )
    assert calls == []


@pytest.mark.parametrize("index", [-3, 2])
def test_switch_out_of_range_does_not_execute_branch(jittorb, index):
    calls = []
    with pytest.raises(IndexError):
        jittorb.switch(
            jittorb.convert_to_tensor(np.asarray(index, np.int64)),
            [lambda: calls.append(0), lambda: calls.append(1)],
        )
    assert calls == []
