"""Deterministic traces and accurate inverse-CDF sampling on Jittor."""

import numpy as np
import pytest
import tensorcircuit as tc
import tensornetwork as tn
from tensornetwork import network_components as nc

import jittor_tensorcircuit as jtc


def test_automatic_trace_order_is_stable(jittorb, monkeypatch):
    original = nc.flatten_edges_between
    jtc.enable()
    assert nc.flatten_edges_between is original
    # Reverse one edge's orientation and the iteration order of the shared set.
    data = np.arange(72, dtype=np.float32).reshape(2, 3, 2, 2, 3)
    for reverse in (False, True):
        node = tn.Node(jittorb.convert_to_tensor(data), backend=jittorb)
        edges = [tn.connect(node[3], node[0]), tn.connect(node[1], node[4])]
        if reverse:
            edges.reverse()
        monkeypatch.setattr(nc, "get_shared_edges", lambda a, b: edges)
        nc.flatten_edges_between(node, node)
        expected = data.transpose(2, 0, 1, 3, 4).reshape(2, 6, 6)
        np.testing.assert_array_equal(jittorb.numpy(node.tensor), expected)


def test_explicit_trace_edges_keep_caller_order(jittorb):
    data = np.arange(36, dtype=np.float32).reshape(2, 3, 2, 3)
    node = tn.Node(jittorb.convert_to_tensor(data), backend=jittorb)
    assert nc.flatten_edges_between(node, node) is None
    edges = [tn.connect(node[1], node[3]), tn.connect(node[0], node[2])]
    nc.flatten_edges(edges)
    expected = data.transpose(1, 0, 3, 2).reshape(6, 6)
    np.testing.assert_array_equal(jittorb.numpy(node.tensor), expected)


def test_dm_partial_trace_higher_derivatives(jittorb):
    def z(x):
        c = tc.DMCircuit(4)
        c.rx(0, theta=x)
        c.depolarizing(0, px=0.03, py=0.03, pz=0.03)
        return jittorb.real(c.expectation_ps(z=[0]))

    x = jittorb.convert_to_tensor(np.array(0.42, np.float32))
    dz = jittorb.grad(z)
    for f, expected in (
        (z, np.cos(0.42)),
        (dz, -np.sin(0.42)),
        (jittorb.grad(dz), -np.cos(0.42)),
    ):
        np.testing.assert_allclose(jittorb.numpy(f(x)), 0.88 * expected, atol=2e-5)


@pytest.mark.parametrize("two_columns", [False, True])
def test_inverse_cdf_resolves_small_tail(jittorb, two_columns):
    # Many individual masses are smaller than one float32 ULP near 1.
    n = 8192
    p = np.full(n, 2.0**-30, np.float32)
    p[0] = 1
    status = np.array([2.0**-31, 3.1e-8, 1.4e-6, 5.6e-6], np.float32)
    cdf = p.astype(np.float64).cumsum()
    if two_columns:
        status = np.stack((status, np.array([0.8, 0.3, 0.7, 0.4], np.float32)), axis=1)
        block = np.searchsorted(
            cdf[1::2], cdf[-1] * (1 - status[:, 0].astype(np.float64))
        )
        expected = 2 * block + (status[:, 1] < 0.5)
    else:
        expected = np.searchsorted(cdf, cdf[-1] * (1 - status.astype(np.float64)))
    result = jittorb.probability_sample(
        len(status),
        jittorb.convert_to_tensor(p),
        status=jittorb.convert_to_tensor(status),
    )
    np.testing.assert_array_equal(jittorb.numpy(result), expected)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("n", [4096, 5001])
@pytest.mark.parametrize("explicit", [False, True])
def test_sampling_preserves_generator_sequence(jittorb, n, explicit, native):
    g = jittorb.set_random_state(42, native=native)
    p = jittorb.ones((n,), dtype="float32")
    actual = jittorb.probability_sample(32, p, g=g if explicit else None)
    following = jittorb.stateful_randu(g, (7,))
    ref = jittorb.set_random_state(42, get_only=True, native=native)
    status = jittorb.stateful_randu(ref, (32, 2) if n > 4096 else (32,))
    expected = jittorb.probability_sample(32, p, status=status)
    np.testing.assert_array_equal(jittorb.numpy(actual), jittorb.numpy(expected))
    np.testing.assert_array_equal(
        jittorb.numpy(following), jittorb.numpy(jittorb.stateful_randu(ref, (7,)))
    )


def test_sampling_replay_reads_new_status(jittorb, jittor_device):
    record = jittor_device == "cuda"
    step = jittorb.capture_step(
        lambda p, s: jittorb.probability_sample(4, p, status=s), record=record
    )
    uniforms = np.array([0.125, 0.375, 0.625, 0.875], np.float32)
    try:
        for i in range(7):
            status = np.roll(uniforms, i)
            result = step(
                jittorb.ones((8192,), dtype="float32"),
                jittorb.convert_to_tensor(status),
            )
            expected = ((1 - status) * 8192).astype(np.int32) - 1
            np.testing.assert_array_equal(jittorb.numpy(result), expected)
        assert step.stats["replayed"] >= 4
        if record:
            assert step.stats["graph"] > 0, step.refused
    finally:
        step.invalidate()
