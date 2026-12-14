"""Untruncated MPS QR-chain regression against the same dense TFIM circuit."""

import hashlib

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc


@pytest.mark.parametrize("truncate", [False, True])
def test_mps_step_replays_changed_parameters(jittorb, jittor_device, truncate):
    split = {"max_singular_values": 2} if truncate else {}

    def energy(x):
        c = tc.MPSCircuit(4, split=split)
        for i in range(4):
            c.h(i)
        for layer in range(2):
            for i in range(3):
                c.rzz(i, i + 1, theta=x[layer, i])
            for i in range(4):
                c.rx(i, theta=x[layer, i])
        return jittorb.real(c.expectation_ps(z=[0, 1]) - c.expectation_ps(x=[2]))

    eager = jittorb.value_and_grad(energy)
    record = not truncate and jittor_device == "cuda"
    step = jittorb.capture_step(eager, record=record, regularize_qr=True)
    data = np.random.default_rng(42).uniform(-0.6, 0.6, (2, 4)).astype(np.float32)
    values = []
    try:
        for i in range(7):
            params = jittorb.convert_to_tensor(data + i * 0.013)
            ref = eager(params)
            jt.sync(list(ref), device_sync=True, weak_sync=False)
            before = step.stats["graph"]
            out = step(params)
            jt.sync(list(out), device_sync=True, weak_sync=False)
            if record and i >= 4:
                assert step.stats["graph"] > before, step.stats
            for actual, expected in zip(out, ref):
                np.testing.assert_allclose(
                    actual.numpy(),
                    expected.numpy(),
                    rtol=2e-4,
                    atol=2e-5,
                    equal_nan=False,
                )
            values.append(out[0].item())
        assert np.ptp(values) > 1e-3
        assert step.stats["replayed"] >= 5, step.refused
    finally:
        step.invalidate()


def test_untruncated_mps_eight_qubit_tfim_gradient_matches_dense(
    jittorb, jittor_device
):
    # Reproduce the original performance input, including its preceding draws.
    rng = np.random.default_rng(20261016)
    for _ in range(4):
        rng.normal(size=(64, 64))
    data = rng.uniform(0.05, 0.35, size=(2, 3, 2, 8)).astype(np.float32)[0]
    assert hashlib.sha256(data.tobytes()).hexdigest() == (
        "131a21257e88e845f14ddc262c7ac084d9512c124d4e5ea1bbb9d32515b01115"
    )
    # The jittorb fixture restores the caller's contractor after this test.
    tc.set_contractor("plain")
    device = "gpu:0" if jittor_device == "cuda" else "cpu"
    location = "device" if jittor_device == "cuda" else "cpu"
    params = jittorb.device_move(jittorb.convert_to_tensor(data), device)
    params.sync(device_sync=True, weak_sync=False)
    assert jittorb.device(params) == device and params.location() == location

    def build(values, *, mps):
        circuit = tc.MPSCircuit(8, split={}) if mps else tc.Circuit(8)
        for index in range(8):
            circuit.h(index)
        for layer in range(3):
            for index in range(7):
                circuit.rzz(index, index + 1, theta=values[layer, 0, index])
            for index in range(8):
                circuit.rx(index, theta=values[layer, 1, index])
        return circuit

    def energy(values, *, mps):
        circuit = build(values, mps=mps)
        result = -circuit.expectation_ps(x=[0])
        for index in range(1, 8):
            result = result - circuit.expectation_ps(x=[index])
        for index in range(7):
            result = result - circuit.expectation_ps(z=[index, index + 1])
        return jittorb.real(result)

    def snapshot(outputs, metadata):
        # Materialize and inspect every output before the first host fetch.
        for result in outputs.values():
            result.sync(device_sync=True, weak_sync=False)
        for name, result in outputs.items():
            dtype, shape = metadata[name]
            assert result.location() == location, name
            assert jittorb.device(result) == device, name
            assert jittorb.dtype(result) == dtype, name
            assert tuple(result.shape) == shape, name
        arrays = {
            name: np.array(jittorb.numpy(result), copy=True)
            for name, result in outputs.items()
        }
        assert all(np.isfinite(array).all() for array in arrays.values())
        return arrays

    metadata = {"value": ("float32", ()), "gradient": ("float32", (3, 2, 8))}
    mps_value_and_grad = jittorb.value_and_grad(lambda values: energy(values, mps=True))
    mps_results = []
    for _ in range(2):
        value, gradient = mps_value_and_grad(params)
        mps_results.append(snapshot({"value": value, "gradient": gradient}, metadata))
        assert params.location() == location and jittorb.device(params) == device
        del value, gradient

    mps, dense = build(params, mps=True), build(params, mps=False)
    assert mps.split == {} and max(mps.get_bond_dimensions()) > 1
    states = snapshot(
        {"mps": mps.state(), "dense": dense.state()},
        {"mps": ("complex64", (256,)), "dense": ("complex64", (256,))},
    )
    value, gradient = jittorb.value_and_grad(lambda values: energy(values, mps=False))(
        params
    )
    reference = snapshot({"value": value, "gradient": gradient}, metadata)
    assert np.any(np.abs(reference["gradient"]) > 1e-3)

    # Keep the original per-element gate, including coordinate [0, 1, 1].
    tolerance = {"rtol": 2e-4, "atol": 2e-5}
    np.testing.assert_allclose(states["mps"], states["dense"], **tolerance)
    np.testing.assert_allclose(np.sum(np.abs(states["mps"]) ** 2), 1, **tolerance)
    for outputs in mps_results:
        assert np.any(np.abs(outputs["gradient"]) > 1e-3)
        for name in ("value", "gradient"):
            np.testing.assert_allclose(
                outputs[name],
                reference[name],
                err_msg=f"MPS vs dense {name}",
                **tolerance,
            )
    for name in ("value", "gradient"):
        np.testing.assert_allclose(
            mps_results[1][name],
            mps_results[0][name],
            err_msg=f"Repeated MPS {name}",
            **tolerance,
        )
