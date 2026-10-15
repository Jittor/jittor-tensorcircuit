"""Explicit-gradient optimizer trajectories and adapter state boundaries."""

import importlib
from collections import OrderedDict, namedtuple
from functools import partial

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc


def _factory(kind):
    if kind == "sgd":
        return partial(
            jt.optim.SGD, lr=0.06, momentum=0.8, nesterov=True, weight_decay=0.03
        )
    return partial(jt.optim.Adam, lr=0.045, betas=(0.7, 0.91), weight_decay=0.03)


def _loss(backend, tree, objective="quadratic"):
    left, right = tree["weights"]
    bias = tree["bias"][0]
    if objective == "circuit":
        circuit = tc.Circuit(2)
        circuit.rx(0, theta=left[0])
        circuit.ry(1, theta=left[1])
        circuit.cnot(0, 1)
        circuit.rz(1, theta=bias)
        circuit.rx(1, theta=right[0, 0])
        return backend.real(
            0.7 * circuit.expectation_ps(z=[0, 1])
            + 0.2 * circuit.expectation_ps(x=[1])
            + 0.1 * circuit.expectation_ps(y=[0])
        )
    return (
        backend.sum((left - 0.2) ** 2)
        + 0.5 * backend.sum((right + 0.3) ** 2)
        + 0.7 * (bias - 0.1) ** 2
        + 0.1 * backend.sum(left) * backend.sum(right)
    )


@pytest.mark.reference
@pytest.mark.parametrize("kind", ["sgd", "adam"])
@pytest.mark.parametrize(
    "objective,dtype",
    [("quadratic", "float32"), ("quadratic", "float64"), ("circuit", "float32")],
)
def test_optimizer_steps_match_pytorch(
    jittorb, jittor_device, pytorch_reference, kind, objective, dtype
):
    inputs = {
        "left": np.array([0.8, -0.6], dtype=dtype),
        "right": np.array([[0.5, -0.9]], dtype=dtype),
        "bias": np.asarray(-0.4, dtype=dtype),
        "optimizer": np.asarray(kind),
        "objective": np.asarray(objective),
    }
    expected, _ = pytorch_reference("optimizer_steps", inputs)
    params = {
        "weights": (
            jittorb.convert_to_tensor(inputs["left"]),
            jittorb.convert_to_tensor(inputs["right"]),
        ),
        "bias": [jittorb.convert_to_tensor(inputs["bias"])],
    }
    optimizer = jittorb.optimizer(_factory(kind))
    value_and_grad = jittorb.value_and_grad(
        lambda tree: _loss(jittorb, tree, objective)
    )
    for step in range(6):
        value, grads = value_and_grad(params)
        np.testing.assert_allclose(
            jittorb.numpy(value), expected[f"{step}_value"], atol=3e-6, rtol=3e-6
        )
        for name, leaf in zip(
            ("left", "right", "bias"), (*grads["weights"], grads["bias"][0])
        ):
            np.testing.assert_allclose(
                jittorb.numpy(leaf),
                expected[f"{step}_gradient_{name}"],
                atol=3e-6,
                rtol=3e-6,
            )
        previous_leaves, _ = jittorb.tree_flatten(params)
        params = optimizer.update(grads, params)
        assert optimizer.optimizer.n_step == step + 1
        leaves, _ = jittorb.tree_flatten(params)
        assert all(old is new for old, new in zip(previous_leaves, leaves))
        for name, leaf in zip(
            ("left", "right", "bias"), (*params["weights"], params["bias"][0])
        ):
            leaf.sync()
            assert jittorb.device(leaf) == (
                "gpu:0" if jittor_device == "cuda" else "cpu"
            )
            assert jittorb.dtype(leaf) == dtype
            np.testing.assert_allclose(
                jittorb.numpy(leaf),
                expected[f"{step}_parameter_{name}"],
                atol=3e-6,
                rtol=3e-6,
            )


@pytest.mark.parametrize("kind", ["sgd", "adam"])
def test_optimizer_factory_restores_native_state(
    jittorb, jittor_device, kind, monkeypatch
):
    """The native factory can restore a copied state; no wrapper checkpoint API."""
    target = "gpu:0" if jittor_device == "cuda" else "cpu"
    location = "device" if jittor_device == "cuda" else "cpu"

    def parameter(data):
        value = jittorb.device_move(jittorb.convert_to_tensor(data), target)
        value.sync(device_sync=True, weak_sync=False)
        return value

    def host_snapshot(value):
        value.sync(device_sync=True, weak_sync=False)
        assert value.location() == location
        result = jittorb.device_move(value, "cpu")
        result.sync(device_sync=True, weak_sync=False)
        array = jittorb.numpy(result).copy()
        assert value.location() == location
        return array

    def state_snapshot(value):
        if not isinstance(value, jt.Var):
            return value
        # Native clone is a storage view, unlike Torch clone. Materialize a
        # genuine copy before either optimizer can mutate the source buffer.
        result = value.copy().stop_grad()
        result.sync(device_sync=True, weak_sync=False)
        assert result.location() == location
        return result

    dispatched = []
    if kind == "sgd":
        module = importlib.import_module("jittor.optim.algorithms.sgd")
        original_select = module.select_kernel

        def select(*args, **kwargs):
            kernel = original_select(*args, **kwargs)
            if kernel is None:
                return None

            def execute(entries, *args, **kwargs):
                dispatched.append(len(entries))
                return kernel(entries, *args, **kwargs)

            return execute

        monkeypatch.setattr(module, "select_kernel", select)
    Pair = namedtuple("Pair", "vector scalar")
    params = OrderedDict(
        [
            (
                "trainable",
                Pair(
                    parameter(np.array([0.8, -0.6], np.float32)),
                    parameter(np.asarray(0.4, np.float32)),
                ),
            ),
            ("empty", [None, {}]),
        ]
    )
    value_and_grad = jittorb.value_and_grad(
        lambda tree: sum(jittorb.sum(x**2) for x in tree["trainable"])
    )
    optimizer = jittorb.optimizer(_factory(kind))
    for _ in range(3):
        _, grads = value_and_grad(params)
        params = optimizer.update(grads, params)
    saved_params = jittorb.tree_map(host_snapshot, params)
    saved_state = jittorb.tree_map(
        state_snapshot,
        optimizer.optimizer.state_dict(),
    )
    saved_step = optimizer.optimizer.n_step

    def restore_factory(leaves):
        native = _factory(kind)(leaves)
        native.load_state_dict(saved_state)
        # The installed Torch-style SGD checkpoint stores momentum but no global
        # step. Keep that supplemental counter explicitly when it is needed.
        native.n_step = saved_step
        return native

    restored = jittorb.optimizer(restore_factory)
    restored_params = jittorb.tree_map(parameter, saved_params)
    for step in range(3, 7):
        _, grads = value_and_grad(params)
        params = optimizer.update(grads, params)
        _, restored_grads = value_and_grad(restored_params)
        restored_params = restored.update(restored_grads, restored_params)
        assert restored.optimizer.n_step == optimizer.optimizer.n_step == step + 1
        assert isinstance(restored_params, OrderedDict)
        assert isinstance(restored_params["trainable"], Pair)
        assert restored_params["empty"] == [None, {}]
        for original, resumed in zip(params["trainable"], restored_params["trainable"]):
            np.testing.assert_allclose(
                host_snapshot(original), host_snapshot(resumed), atol=2e-6
            )
    if kind == "sgd" and jittor_device == "cuda":
        # Three initial updates, then four updates for each optimizer, with
        # two parameters per update: prove the default fused path really ran.
        assert sum(dispatched) == (3 + 4 * 2) * 2


def test_optimizer_invalid_first_call_does_not_initialize(jittorb):
    calls = []

    def factory(leaves):
        calls.append(leaves)
        return jt.optim.SGD(leaves, lr=0.1)

    optimizer = jittorb.optimizer(factory)
    parameter = jittorb.convert_to_tensor(np.array([1.0, 2.0], np.float32))
    wrong_shape = jittorb.convert_to_tensor(np.array([1.0], np.float32))
    with pytest.raises(ValueError, match="shapes"):
        optimizer.update({"x": wrong_shape}, {"x": parameter})
    assert not optimizer.is_init
    assert calls == []
    gradient = jittorb.convert_to_tensor(np.array([0.2, -0.4], np.float32))
    result = optimizer.update({"x": gradient}, {"x": parameter})
    assert len(calls) == 1
    np.testing.assert_allclose(jittorb.numpy(result["x"]), [0.98, 2.04])


def test_optimizer_rejects_replacement_without_changing_state(jittorb):
    optimizer = jittorb.optimizer(_factory("adam"))
    parameter = jittorb.convert_to_tensor(np.array([1.0, 2.0], np.float32))
    gradient = jittorb.convert_to_tensor(np.array([0.2, -0.4], np.float32))
    optimizer.update(gradient, parameter)
    before = jittorb.numpy(parameter).copy()
    moment = jittorb.numpy(optimizer.optimizer.param_groups[0]["m"][0]).copy()
    replacement = parameter.clone()
    with pytest.raises(ValueError, match="same parameter"):
        optimizer.update(gradient, replacement)
    assert optimizer.optimizer.n_step == 1
    np.testing.assert_array_equal(jittorb.numpy(parameter), before)
    np.testing.assert_array_equal(
        jittorb.numpy(optimizer.optimizer.param_groups[0]["m"][0]), moment
    )


def test_optimizer_validation_does_not_detach_supplied_gradients(jittorb):
    optimizer = jittorb.optimizer(partial(jt.optim.SGD, lr=0.1))
    params = [
        jittorb.convert_to_tensor(np.array([1.0, 2.0], np.float32)),
        jittorb.convert_to_tensor(np.asarray(0.4, np.float32)),
    ]
    grads = [2 * x for x in params]
    assert all(not x.is_stop_grad() for x in grads)
    optimizer.update(grads, params)
    assert all(not x.is_stop_grad() for x in grads)
    old_grads = optimizer.optimizer.param_groups[0]["grads"]
    old_params = [jittorb.numpy(x).copy() for x in params]
    with pytest.raises(ValueError, match="shapes"):
        optimizer.update([grads[0], grads[0]], params)
    assert optimizer.optimizer.n_step == 1
    assert optimizer.optimizer.param_groups[0]["grads"] is old_grads
    for original, parameter in zip(old_params, params):
        np.testing.assert_array_equal(jittorb.numpy(parameter), original)


@pytest.mark.parametrize(
    "failure", ["pytree", "empty", "leaf", "dtype", "alias", "stopped"]
)
def test_optimizer_rejects_invalid_leaves_and_structures(jittorb, failure):
    optimizer = jittorb.optimizer(partial(jt.optim.SGD, lr=0.1))
    parameter = jittorb.convert_to_tensor(np.array([1.0, 2.0], np.float32))
    gradient = 2 * parameter
    params, grads = [parameter], [gradient]
    if failure == "pytree":
        grads = {"x": gradient}
    elif failure == "empty":
        params, grads = [], []
    elif failure == "leaf":
        grads = [np.array([1.0, 2.0], np.float32)]
    elif failure == "dtype":
        grads = [gradient.astype("float64")]
    elif failure == "stopped":
        parameter.stop_grad()
    else:
        params, grads = [parameter, parameter], [gradient, gradient]
    with pytest.raises((TypeError, ValueError)):
        optimizer.update(grads, params)
    assert not optimizer.is_init


def test_optimizer_parameter_groups_validate_before_any_state_change(jittorb):
    def factory(leaves):
        return jt.optim.SGD(
            [
                {"params": leaves[:1], "lr": 0.1},
                {"params": leaves[1:], "lr": 0.2},
            ],
            lr=0.5,
            momentum=0.8,
        )

    optimizer = jittorb.optimizer(factory)
    params = [
        jittorb.convert_to_tensor(np.array([1.0, 2.0], np.float32)),
        jittorb.convert_to_tensor(np.asarray(0.4, np.float32)),
    ]
    grads = [2 * x for x in params]
    optimizer.update(grads, params)
    groups = optimizer.optimizer.param_groups
    previous_grads = [group["grads"] for group in groups]
    before = [jittorb.numpy(x).copy() for x in params]
    with pytest.raises(ValueError, match="shapes"):
        optimizer.update([grads[0], grads[0]], params)
    assert optimizer.optimizer.n_step == 1
    assert all(group["grads"] is old for group, old in zip(groups, previous_grads))
    for expected, leaf in zip(before, params):
        np.testing.assert_array_equal(jittorb.numpy(leaf), expected)
    next_grads = [2 * x for x in params]
    optimizer.update(next_grads, params)
    np.testing.assert_allclose(jittorb.numpy(params[0]), [0.48, 0.96], atol=1e-6)
    np.testing.assert_allclose(jittorb.numpy(params[1]), 0.016, atol=1e-6)


def test_optimizer_rejects_factory_reordering(jittorb):
    optimizer = jittorb.optimizer(
        lambda leaves: jt.optim.SGD(list(reversed(leaves)), lr=0.1)
    )
    params = [
        jittorb.convert_to_tensor(np.array([1.0, 2.0], np.float32)),
        jittorb.convert_to_tensor(np.array([-1.0, -2.0], np.float32)),
    ]
    with pytest.raises(ValueError, match="same parameter"):
        optimizer.update([2 * x for x in params], params)
    assert not optimizer.is_init


@pytest.mark.reference
@pytest.mark.parametrize("momentum", [0.0, 0.8])
def test_sgd_dampening_matches_pytorch(
    jittorb, jittor_device, pytorch_reference, momentum
):
    """Compare the first momentum update and later steps with real PyTorch."""
    expected, _ = pytorch_reference("sgd_dampening", {"momentum": np.asarray(momentum)})
    parameter = jittorb.convert_to_tensor(np.asarray(1.0, np.float32))
    gradient = jittorb.convert_to_tensor(np.asarray(2.0, np.float32))
    optimizer = jittorb.optimizer(
        partial(jt.optim.SGD, lr=0.1, momentum=momentum, dampening=0.2)
    )
    actual = []
    for _ in range(3):
        parameter = optimizer.update(gradient, parameter)
        parameter.sync()
        assert jittorb.device(parameter) == (
            "gpu:0" if jittor_device == "cuda" else "cpu"
        )
        actual.append(jittorb.numpy(parameter).copy())
    np.testing.assert_allclose(actual, expected["parameters"], atol=2e-6, rtol=2e-6)
