"""SGD first-touch trajectories against an isolated, real PyTorch process.

The adapter paths cover momentum toggles, zero gradients, new groups and
Nesterov. Late-unfreeze and missing-gradient cases exercise the native
dependency explicitly: the adapter requires trainable Vars and a Var for
every gradient, so these cases do not expand its supported input contract.
"""

import importlib

import jittor as jt
import numpy as np
import pytest


def _schedule(case, dtype):
    gradients = np.asarray(
        [
            [[2.0 + index, -1.0 + 0.25 * step] for index in range(2)]
            for step in range(5)
        ],
        dtype=dtype,
    )
    momentum = np.full(5, 0.8)
    active = np.ones((5, 2), dtype=bool)
    has_gradient = np.ones((5, 2), dtype=bool)
    if case == "toggle":
        momentum = np.asarray([0.0, 0.8, 0.8, 0.0, 0.8])
    elif case == "late_parameter":
        active[:2, 1] = False
    elif case == "missing_gradient":
        has_gradient[:2, 1] = False
    elif case == "zero_first_gradient":
        gradients[0] = 0
    elif case == "nesterov":
        momentum = np.asarray([0.8, 0.0, 0.8, 0.8, 0.8])
    return {
        "initial": np.asarray([[1.0, -0.5], [0.25, 2.0]], dtype=dtype),
        "gradients": gradients,
        "momentum": momentum,
        "nesterov": (momentum != 0) & (case == "nesterov"),
        "dampening": np.asarray(0.0 if case == "nesterov" else 0.2),
        "active": active,
        "has_gradient": has_gradient,
        "add_group_at": np.asarray(2 if case == "add_group" else -1),
    }


def _check_tensor(backend, value, expected, device, dtype):
    location = "device" if device == "cuda" else "cpu"
    value.sync(device_sync=True, weak_sync=False)
    assert value.location() == location
    assert backend.device(value) == ("gpu:0" if device == "cuda" else "cpu")
    assert tuple(value.shape) == expected.shape
    assert backend.dtype(value) == dtype
    # numpy() migrates its input to CPU. Observe a separate device-copy output
    # without moving live optimizer state or weak-syncing unrelated updates.
    snapshot = backend.device_move(value, "cpu")
    snapshot.sync(device_sync=True, weak_sync=False)
    np.testing.assert_allclose(backend.numpy(snapshot), expected, rtol=2e-6, atol=2e-7)
    assert value.location() == location


@pytest.mark.reference
@pytest.mark.parametrize(
    "case",
    [
        "toggle",
        "late_parameter",
        "missing_gradient",
        "zero_first_gradient",
        "add_group",
        "nesterov",
    ],
)
@pytest.mark.parametrize(
    "dtype,fused",
    [("float32", False), ("float32", True), ("float64", True)],
    ids=["float32-portable", "float32-fused", "float64-fallback"],
)
def test_sgd_momentum_lifecycle(
    jittorb, jittor_device, pytorch_reference, monkeypatch, case, dtype, fused
):
    inputs = _schedule(case, dtype)
    expected, _ = pytorch_reference("sgd_momentum_lifecycle", inputs)
    target = "gpu:0" if jittor_device == "cuda" else "cpu"
    params = [
        jittorb.device_move(jittorb.convert_to_tensor(row), target)
        for row in inputs["initial"]
    ]
    for parameter in params:
        parameter.sync(device_sync=True, weak_sync=False)
    indices = {id(parameter): index for index, parameter in enumerate(params)}
    add_group_at = int(inputs["add_group_at"])
    native_only = case in ("late_parameter", "missing_gradient")

    def factory(leaves):
        return jt.optim.SGD(
            leaves,
            lr=0.1,
            momentum=float(inputs["momentum"][0]),
            dampening=float(inputs["dampening"]),
            nesterov=bool(inputs["nesterov"][0]),
            fused=fused,
        )

    adapter = None if native_only else jittorb.optimizer(factory)
    native = factory(params) if native_only else None
    module = importlib.import_module("jittor.optim.algorithms.sgd")
    original_select = module.select_kernel
    dispatched_sizes = []

    def select(*args, **kwargs):
        kernel = original_select(*args, **kwargs)
        if kernel is None:
            return None

        def execute(entries, *args, **kwargs):
            dispatched_sizes.append(len(entries))
            return kernel(entries, *args, **kwargs)

        return execute

    monkeypatch.setattr(module, "select_kernel", select)
    expect_fused = jittor_device == "cuda" and fused and dtype == "float32"
    for step in range(5):
        if step == add_group_at:
            native.add_param_group({"params": params[1:], "lr": 0.07})
        current = params[:1] if 0 <= step < add_group_at else params
        if native is not None:
            for group in native.param_groups:
                group["momentum"] = float(inputs["momentum"][step])
                group["nesterov"] = bool(inputs["nesterov"][step])
        for index, parameter in enumerate(params):
            if inputs["active"][step, index]:
                parameter.start_grad()
            else:
                parameter.stop_grad()
        gradients = [
            (
                jittorb.convert_to_tensor(inputs["gradients"][step, index])
                if inputs["has_gradient"][step, index]
                else None
            )
            for index in range(len(current))
        ]
        dispatch_start = len(dispatched_sizes)
        if adapter is not None:
            updated = adapter.update(gradients, current)
            assert all(old is new for old, new in zip(current, updated))
            native = adapter.optimizer
        else:
            # Native-only regression: do not turn missing gradients into zeros
            # or pass stopped parameters through the adapter's validation.
            native.param_groups[0]["grads"] = gradients
            native.step()
        active_count = sum(
            bool(inputs["active"][step, index]) and gradient is not None
            for index, gradient in enumerate(gradients)
        )
        assert sum(dispatched_sizes[dispatch_start:]) == (
            active_count if expect_fused else 0
        )

        present = np.zeros(len(params), dtype=bool)
        # Read buffers BEFORE parameters: CUDA fused state must depend on its
        # update even if no parameter fetch has forced that update to execute.
        for group in native.param_groups:
            for parameter, buffer, initialized in zip(
                group["params"], group["values"], group[module.MOMENTUM_INITIALIZED]
            ):
                index = indices[id(parameter)]
                present[index] = initialized
                if initialized:
                    _check_tensor(
                        jittorb,
                        buffer,
                        expected["buffers"][step, index],
                        jittor_device,
                        dtype,
                    )
        np.testing.assert_array_equal(present, expected["buffer_present"][step])
        for index, parameter in enumerate(params):
            _check_tensor(
                jittorb,
                parameter,
                expected["parameters"][step, index],
                jittor_device,
                dtype,
            )
