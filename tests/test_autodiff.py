"""Argument-position differentiation and nested pytree contracts."""

from collections import OrderedDict, defaultdict, namedtuple

import numpy as np
import pytest


@pytest.mark.reference
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_gradient_aliases_match_pytorch(jittorb, pytorch_reference, dtype):
    data = np.array([0.4, -0.7], dtype=dtype)
    if "complex" in dtype:
        data += np.array([0.2j, -0.3j], dtype=dtype)
    expected, _ = pytorch_reference("gradient_aliases", {"x": data})
    x = jittorb.convert_to_tensor(data)

    def norm(a):
        return jittorb.sum(jittorb.real(a * jittorb.conj(a)))

    def loss(a, b):
        return norm(a) + 3 * norm(b)

    actual = {}
    actual["value"], gradients = jittorb.value_and_grad(loss, (0, 1))(x, x)
    actual["first"], actual["second"] = gradients
    actual["selected"] = jittorb.grad(loss)(x, x)
    actual["closure"] = jittorb.grad(lambda a: loss(a, x))(x)
    actual["related"] = jittorb.grad(loss)(x, 2 * x)
    tree_gradient = jittorb.grad(lambda t: loss(t["a"], t["b"][0]))({"a": x, "b": [x]})
    actual["tree_first"] = tree_gradient["a"]
    actual["tree_second"] = tree_gradient["b"][0]
    for name, value in actual.items():
        assert jittorb.dtype(value) == str(expected[name].dtype), (dtype, name)
        np.testing.assert_allclose(
            jittorb.numpy(value), expected[name], atol=2e-6, err_msg=f"{dtype}: {name}"
        )


def test_nested_pytree_aux_and_stopped_inputs(jittorb, jittor_device):
    Pair = namedtuple("Pair", "used unused")
    x = jittorb.convert_to_tensor(np.array([0.4, -0.7], np.float32)).stop_grad()
    unused = jittorb.convert_to_tensor(np.asarray(0.8, np.float32))
    params = OrderedDict(
        [
            ("z", Pair(x, unused)),
            ("a", defaultdict(list, {"empty": [], "none": None})),
        ]
    )
    scale = jittorb.convert_to_tensor(np.asarray(2.0, np.float32))

    def objective(tree, factor, *, offset):
        value = factor * jittorb.sum(tree["z"].used ** 2) + offset
        return value, {"pair": tree["z"], "value": value}

    transformed = jittorb.value_and_grad(objective, argnums=(-1, 0), has_aux=True)
    for _ in range(2):
        (value, aux), (scale_grad, tree_grad) = transformed(params, scale, offset=1)
        assert isinstance(tree_grad, OrderedDict)
        assert list(tree_grad) == ["z", "a"]
        assert isinstance(tree_grad["z"], Pair)
        assert isinstance(tree_grad["a"], defaultdict)
        assert tree_grad["a"].default_factory is list
        assert tree_grad["a"]["empty"] == []
        assert tree_grad["a"]["none"] is None
        assert x.is_stop_grad()
        for leaf in (value, scale_grad, *tree_grad["z"]):
            leaf.sync()
            assert jittorb.device(leaf) == (
                "gpu:0" if jittor_device == "cuda" else "cpu"
            )
        np.testing.assert_allclose(jittorb.numpy(value), 2.3, atol=1e-6)
        np.testing.assert_allclose(jittorb.numpy(scale_grad), 0.65, atol=1e-6)
        np.testing.assert_allclose(jittorb.numpy(tree_grad["z"].used), [1.6, -2.8])
        np.testing.assert_allclose(jittorb.numpy(tree_grad["z"].unused), 0)
        np.testing.assert_allclose(jittorb.numpy(aux["pair"].used), [0.4, -0.7])


def test_grad_preserves_nested_differentiation(jittorb):
    x = jittorb.convert_to_tensor(np.array([0.4, -0.7], np.float32))
    second = jittorb.grad(
        lambda a: jittorb.sum(jittorb.grad(lambda b: jittorb.sum(b**3))(a))
    )(x)
    np.testing.assert_allclose(jittorb.numpy(second), 6 * jittorb.numpy(x), atol=1e-6)
    through_value = jittorb.grad(
        lambda a: jittorb.value_and_grad(lambda b: jittorb.sum(b**3))(a)[0]
    )(x)
    np.testing.assert_allclose(
        jittorb.numpy(through_value), 3 * jittorb.numpy(x) ** 2, atol=1e-6
    )


def test_vectorized_gradient_aliases_and_composition(jittorb):
    data = np.array([[0.4, -0.7], [0.2, 0.3]], np.float32)
    x = jittorb.convert_to_tensor(data)

    def loss(a, b):
        return jittorb.sum(a**2) + 3 * jittorb.sum(b**2)

    values, (first, second) = jittorb.vvag(loss, (0, 1), (0, 1))(x, x)
    np.testing.assert_allclose(jittorb.numpy(values), 4 * np.sum(data**2, axis=1))
    np.testing.assert_allclose(jittorb.numpy(first), 2 * data)
    np.testing.assert_allclose(jittorb.numpy(second), 6 * data)
    _, (first, shared) = jittorb.vvag(loss, (0, 1), 0)(x, x)
    np.testing.assert_allclose(jittorb.numpy(first), 2 * data)
    np.testing.assert_allclose(jittorb.numpy(shared), 12 * data)
    second_order = jittorb.grad(
        lambda a: jittorb.sum(jittorb.vvag(lambda b: jittorb.sum(b**3))(a)[1])
    )(x)
    np.testing.assert_allclose(jittorb.numpy(second_order), 6 * data, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float64", "complex128", "int64"])
def test_convert_to_tensor_preserves_numpy_precision(jittorb, dtype):
    data = np.array([2**40 + 1, 1], dtype=dtype)
    if dtype != "int64":
        data[1] += 2**-40
    for original in (data, data[1]):
        result = jittorb.convert_to_tensor(original)
        assert jittorb.dtype(result) == dtype
        np.testing.assert_array_equal(jittorb.numpy(result), original)
    explicit = jittorb.convert_to_tensor(data.tolist(), dtype=dtype)
    np.testing.assert_array_equal(jittorb.numpy(explicit), data)


@pytest.mark.parametrize("argnums", [(), (0, 0), (0, -1), 1, -2, "0"])
def test_invalid_argnums_fail_before_function(jittorb, argnums):
    x = jittorb.convert_to_tensor(np.asarray(0.4, np.float32))

    def unexpected(a):
        pytest.fail("invalid argnums must be rejected before evaluating the function")

    with pytest.raises((TypeError, ValueError), match="argnums"):
        jittorb.grad(unexpected, argnums)(x)


def test_grad_rejects_invalid_inputs_and_outputs(jittorb):
    x = jittorb.convert_to_tensor(np.asarray(0.4, np.float32))
    for bad in (1, jittorb.convert_to_tensor(np.array([1], np.int32)), {}):
        with pytest.raises(TypeError, match="differentiated"):
            jittorb.grad(lambda a: x)(bad)
    for result in (x.reshape((1,)), x.astype("complex64"), 1.0):
        with pytest.raises((TypeError, ValueError), match="real scalar"):
            jittorb.grad(lambda a: result)(x)
    with pytest.raises(ValueError, match="has_aux"):
        jittorb.grad(lambda a: a, has_aux=True)(x)
    with pytest.raises(ValueError, match="real scalar"):
        jittorb.vvag(lambda a: a)(x.reshape((1, 1)))
