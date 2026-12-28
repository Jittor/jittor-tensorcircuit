"""Explicit whole-step replay is not a replacement for backend.jit."""

from collections import OrderedDict, defaultdict, namedtuple

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc


def _energy(backend, parameters, measurement=None):
    circuit = tc.Circuit(2)
    circuit.h(0)
    circuit.h(1)
    for layer in range(parameters.shape[0]):
        circuit.rzz(0, 1, theta=parameters[layer, 0])
        circuit.rx(0, theta=parameters[layer, 1])
        circuit.rx(1, theta=parameters[layer, 2])
    if measurement is not None:
        return measurement(circuit.state())
    return backend.real(
        circuit.expectation_ps(z=[0, 1]) - 0.7 * circuit.expectation_ps(x=[0])
    )


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_internal_ad_capture_tracks_changed_values_and_keeps_output_snapshots(
    jittorb, jittor_device, record, fused
):
    if record and jittor_device == "cpu":
        pytest.skip("CUDA graph recording requires the CUDA profile")
    eager = jittorb.value_and_grad(lambda x: _energy(jittorb, x))
    if fused:
        measure = jittorb.pauli_expectation([[3, 3], [1, 0]], [1.0, -0.7])
        target = jittorb.value_and_grad(lambda x: _energy(jittorb, x, measure))
    else:
        target = eager
    step = jittorb.capture_step(target, record=record)
    saved = []
    try:
        for iteration in range(7):
            data = np.asarray([[0.4, -0.3, 0.2]], np.float32) + iteration * 0.037
            source = jittorb.convert_to_tensor(data)
            expected = eager(source)
            # Allow one trace and three warm-ups, as in the GPU benchmark.
            # Ordinary replay can keep working even if CUDA Graph falls back.
            check_graph = record and jittor_device == "cuda" and iteration >= 4
            if check_graph:
                before = step.stats["graph"]
            actual = step(source)
            for value, reference in zip(actual, expected):
                value.sync()
                assert jittorb.device(value) == (
                    "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
                )
                np.testing.assert_allclose(
                    jittorb.numpy(value), jittorb.numpy(reference), rtol=2e-4, atol=2e-5
                )
            if check_graph:
                assert step.stats["graph"] > before, (step.stats, step.refused)
            saved.append((actual, [jittorb.numpy(value).copy() for value in actual]))
        assert step.stats["captured"] >= 1 and step.stats["replayed"] >= 3, (
            step.stats,
            step.refused,
        )
        for actual, expected in saved:
            for value, reference in zip(actual, expected):
                np.testing.assert_array_equal(jittorb.numpy(value), reference)
        # A new shape must execute the function for that signature, not replay
        # the previous one-layer graph with mismatched parameter storage.
        changed = jittorb.convert_to_tensor(np.full((2, 3), 0.23, np.float32))
        for actual, expected in zip(step(changed), eager(changed)):
            np.testing.assert_allclose(
                jittorb.numpy(actual), jittorb.numpy(expected), rtol=2e-4, atol=2e-5
            )
    finally:
        step.invalidate()


@pytest.mark.parametrize("decomposition", ["qr", "rq"])
def test_full_rank_double_backward_requires_capture_opt_out(jittorb, decomposition):
    def double_backward(x):
        left, right = getattr(jittorb, decomposition)(x)
        r = right if decomposition == "qr" else left
        # The squared Frobenius norm of R equals that of x.
        first = jt.grad((r * r).sum(), x)
        return jt.grad(first.sum(), x)

    x = jittorb.convert_to_tensor(np.diag([2.0, 1.0]))
    with pytest.raises(RuntimeError, match="first-order-only"):
        jittorb.capture_step(double_backward)(x)
    np.testing.assert_allclose(double_backward(x).numpy(), np.full((2, 2), 2.0))
    step = jittorb.capture_step(double_backward, regularize_qr=False)
    try:
        np.testing.assert_allclose(step(x).numpy(), np.full((2, 2), 2.0))
    finally:
        step.invalidate()


def test_replayed_external_ad_is_rejected_including_mixed_paths(jittorb):
    step = jittorb.capture_step(lambda x: jittorb.sum(x * x), record=False)
    try:
        for index in range(4):
            x = jittorb.convert_to_tensor(np.asarray([0.3 + index], np.float32))
            result = step(x)
            if index:
                with pytest.raises(RuntimeError, match="captur|replay"):
                    jt.grad(result + jittorb.sum(x), x)
            else:
                np.testing.assert_allclose(
                    jittorb.numpy(jt.grad(result, x)), [0.6], atol=1e-6
                )
    finally:
        step.invalidate()


def test_capture_revalidates_shape_dtype_and_keyword_values(jittorb, jittor_device):
    eager = jittorb.value_and_grad(lambda x, scale: jittorb.sum(x * x) * scale)
    step = jittorb.capture_step(eager, record=False)
    try:
        for dtype, shape in (("float32", (3,)), ("float64", (2, 2))):
            for iteration in range(4):
                data = np.full(shape, 0.2 + iteration * 0.03, dtype=dtype)
                scale = np.asarray(0.7 + iteration * 0.1, dtype=dtype)
                actual = step(
                    jittorb.convert_to_tensor(data),
                    scale=jittorb.convert_to_tensor(scale),
                )
                expected = (np.sum(data * data) * scale, 2 * data * scale)
                for value, reference in zip(actual, expected):
                    value.sync()
                    assert jittorb.device(value) == (
                        "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
                    )
                    assert jittorb.dtype(value) == dtype
                    np.testing.assert_allclose(
                        jittorb.numpy(value), reference, rtol=2e-6, atol=2e-6
                    )
        assert step.stats["captured"] >= 2 and step.stats["replayed"] >= 4
    finally:
        step.invalidate()


def test_numpy_random_inside_capture_advances_once_per_call(jittorb):
    generator = jittorb.set_random_state(73, get_only=True)
    expected = np.random.default_rng(73)
    # Direct core capture must be safe too: the adapter draw itself owns the
    # barrier, rather than relying on users to choose an extra wrapper.
    step = jt.capture_step(
        lambda x: x + jittorb.stateful_randu(generator, (4,)), record=False
    )
    try:
        for index in range(5):
            x = jittorb.convert_to_tensor(np.full((4,), index, np.float32))
            np.testing.assert_allclose(
                jittorb.numpy(step(x)),
                index + expected.uniform(size=4).astype(np.float32),
                atol=1e-6,
            )
        assert step.stats["replayed"] == 0
        assert "random" in step.refused.lower()
    finally:
        step.invalidate()


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("distribution", ["randu", "randn", "randc"])
def test_stateful_capture_draws_match_independent_eager_stream(
    jittorb, native, distribution
):
    generator = jittorb.set_random_state(83, get_only=True, native=native)
    reference = jittorb.set_random_state(83, get_only=True, native=native)
    weights = jittorb.convert_to_tensor(np.asarray([0.2, 0.5, 0.3], np.float32))
    calls = []

    def draw(g):
        if distribution == "randc":
            return jittorb.stateful_randc(g, 3, (8,), weights)
        return getattr(jittorb, "stateful_" + distribution)(g, (8,))

    def function(x):
        calls.append(True)
        return x + draw(generator)

    step = jittorb.capture_step(function, record=False)
    try:
        for index in range(5):
            x = jittorb.convert_to_tensor(np.full((8,), index, np.float32))
            actual = jittorb.numpy(step(x))
            expected = jittorb.numpy(x + draw(reference))
            np.testing.assert_array_equal(actual, expected)
            if native:
                assert generator.get_state() == reference.get_state()
        assert len(calls) == 5
        assert step.stats["replayed"] == 0
        assert "random" in step.refused
    finally:
        step.invalidate()


@pytest.mark.parametrize("operation", ["randn", "random_uniform", "set_random_state"])
def test_seeded_random_capture_operations_execute_once(jittorb, operation):
    calls = []

    def function(x):
        calls.append(True)
        if operation == "set_random_state":
            jittorb.set_random_state(91)
            return x + 1
        return x + getattr(jittorb, operation)((3,), seed=91)

    step = jittorb.capture_step(function, record=False)
    try:
        previous = None
        for index in range(4):
            x = jittorb.convert_to_tensor(np.full((3,), index, np.float32))
            actual = jittorb.numpy(step(x))
            if previous is not None:
                np.testing.assert_allclose(actual, previous + 1, rtol=2e-6, atol=2e-6)
            previous = actual.copy()
        assert len(calls) == 4
        assert step.stats["replayed"] == 0
        assert "random" in step.refused
    finally:
        step.invalidate()


def test_jit_contract_remains_eager_and_explicit_compile_is_rejected(jittorb):
    function = lambda x: x * 2
    assert jittorb.jit(function) is function
    with pytest.raises(NotImplementedError, match="jit_compile"):
        jittorb.jit(function, jit_compile=True)


@pytest.mark.parametrize("kind", ["ordered", "default", "namedtuple", "numpy"])
def test_opaque_capture_inputs_remain_eager_and_observe_mutations(jittorb, kind):
    if kind == "ordered":
        holder = OrderedDict(x=None)
    elif kind == "default":
        holder = defaultdict(lambda: None, x=None)
    elif kind == "namedtuple":
        holder = namedtuple("Holder", "values")([None])
    else:
        holder = np.zeros((2,), dtype=np.float32)
    calls = []

    def function(*, payload):
        calls.append(True)
        if kind == "namedtuple":
            value = payload.values[0]
        elif kind == "numpy":
            value = jittorb.convert_to_tensor(payload.copy())
        else:
            value = payload["x"]
        return jittorb.sum(value * value)

    step = jittorb.capture_step(function, record=False)
    try:
        for index in range(5):
            data = np.full((2,), 0.4 + index, dtype=np.float32)
            if kind == "numpy":
                holder[:] = data
            elif kind == "namedtuple":
                holder.values[0] = jittorb.convert_to_tensor(data)
            else:
                holder["x"] = jittorb.convert_to_tensor(data)
            np.testing.assert_allclose(
                jittorb.numpy(step(payload=holder)), np.sum(data * data), rtol=2e-6
            )
        assert len(calls) == 5
        assert step.stats["replayed"] == 0
        assert "plain containers" in step.refused
    finally:
        step.invalidate()


def test_plain_pytree_capture_observes_replaced_leaves_and_aliases(jittorb):
    eager = jittorb.value_and_grad(
        lambda tree: jittorb.sum(tree["a"][0] ** 2 + tree["b"] * 3)
    )
    step = jittorb.capture_step(eager, record=False)
    holder = {"a": [None], "b": None}
    try:
        for index in range(6):
            data = np.full((3,), 0.2 + index * 0.1, np.float32)
            value = jittorb.convert_to_tensor(data)
            holder["a"][0] = holder["b"] = value
            actual, gradients = step(holder)
            np.testing.assert_allclose(
                jittorb.numpy(actual), np.sum(data**2 + 3 * data), rtol=2e-6
            )
            np.testing.assert_allclose(jittorb.numpy(gradients["a"][0]), 2 * data)
            np.testing.assert_allclose(jittorb.numpy(gradients["b"]), np.full((3,), 3))
        assert step.stats["captured"] >= 1 and step.stats["replayed"] >= 3
    finally:
        step.invalidate()


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("memory_efficient", [False, True])
def test_capture_gradient_descent_matches_eager(
    jittorb, jittor_device, record, memory_efficient
):
    """Each input is the lazy update built from the previous replay's gradient."""
    if record and jittor_device == "cpu":
        pytest.skip("CUDA graph recording requires the CUDA profile")
    value_and_grad = jittorb.value_and_grad(
        lambda x: _energy(jittorb, x), memory_efficient=memory_efficient
    )
    start = np.asarray([[0.4, -0.3, 0.2], [0.1, 0.5, -0.6]], np.float32)

    def descend(call):
        parameters = jittorb.convert_to_tensor(start)
        losses = []
        for _ in range(8):
            loss, gradient = call(parameters)
            if memory_efficient:
                gradient = jittorb.stop_gradient(gradient)
            parameters = parameters - 0.2 * gradient
            losses.append(float(jittorb.numpy(loss)))
        return np.asarray(losses), jittorb.numpy(parameters)

    step = jittorb.capture_step(value_and_grad, record=record)
    try:
        expected_losses, expected_parameters = descend(value_and_grad)
        actual_losses, actual_parameters = descend(step)
        assert step.refused is None and step.stats["replayed"] >= 5
        np.testing.assert_allclose(actual_losses, expected_losses, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(
            actual_parameters, expected_parameters, rtol=2e-5, atol=2e-6
        )
    finally:
        step.invalidate()
