"""Eager chunking of vectorized value-and-gradient computations."""

from collections import OrderedDict

import jittor as jt
import numpy as np
import pytest
from jittor.vmap import BatchedVar


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 2, 8])
def test_chunked_vvag_aliases_shared_gradients_and_aux(
    jittorb, jittor_device, native, chunk_size
):
    data = np.arange(10, dtype=np.float32).reshape(5, 2) / 8
    x = jittorb.convert_to_tensor(data).stop_grad()
    tree = OrderedDict([("a", x), ("b", [x]), ("empty", None)])
    calls = []

    def loss(row, shared, other, *, scale):
        calls.append(tuple(row["a"].shape))
        value = jittorb.sum(row["a"] ** 2) + scale * jittorb.sum(row["b"][0] ** 2)
        value += jittorb.sum(shared**2) + jittorb.sum(other)
        return value, {"row": row, "value": value}

    transformed = jittorb.vvag(
        loss,
        argnums=(-2, 0),
        vectorized_argnums=(0, -1),
        has_aux=True,
        native=native,
        chunk_size=chunk_size,
    )
    (values, aux), (shared, gradient) = transformed(tree, x, x, scale=3)
    assert calls == [(2,)] * ((5 + chunk_size - 1) // chunk_size if native else 5)
    assert x.is_stop_grad()
    assert isinstance(gradient, OrderedDict)
    assert isinstance(aux["row"], OrderedDict)
    assert gradient["empty"] is None
    expected = 4 * (data**2).sum(axis=1) + (data**2).sum() + data.sum(axis=1)
    results = (
        (values, expected),
        (aux["value"], expected),
        (aux["row"]["a"], data),
        (gradient["a"], 2 * data),
        (gradient["b"][0], 6 * data),
        (shared, 10 * data),
    )
    # Read all placements before any NumPy fetch can move an alias to CPU.
    for tensor, _ in results:
        tensor.sync()
        assert jittorb.device(tensor) == (
            "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
        )
    for tensor, reference in results:
        np.testing.assert_allclose(jittorb.numpy(tensor), reference, atol=1e-6)


@pytest.mark.parametrize("native", [False, True])
def test_chunked_vvag_complex_gradient_matches_unchunked(jittorb, native):
    data = np.arange(10, dtype=np.float32).reshape(5, 2) * (0.125 + 0.25j)
    x = jittorb.convert_to_tensor(data)
    scale = jittorb.convert_to_tensor(np.float32(0.75))

    def loss(row, factor):
        return factor * jittorb.sum(jittorb.real(row * jittorb.conj(row)))

    reference = jittorb.vvag(loss, argnums=(0, 1))(x, scale)
    actual = jittorb.vvag(loss, argnums=(0, 1), native=native, chunk_size=2)(x, scale)
    for output, expected in zip(
        jittorb.tree_flatten(actual)[0], jittorb.tree_flatten(reference)[0]
    ):
        assert tuple(output.shape) == tuple(expected.shape)
        assert output.dtype == expected.dtype
        np.testing.assert_allclose(
            jittorb.numpy(output), jittorb.numpy(expected), atol=1e-6
        )


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, True, "2"])
def test_chunk_size_must_be_a_positive_integer(jittorb, chunk_size):
    with pytest.raises((TypeError, ValueError), match="chunk_size"):
        jittorb.vvag(lambda x: x, chunk_size=chunk_size)


def test_chunked_vvag_validates_full_batch_and_never_retries(jittorb):
    calls = []
    x = jittorb.convert_to_tensor(np.ones((5, 2), np.float32))

    def loss(row, other, *, fail=False):
        calls.append(None)
        if fail and len(calls) == 3:
            raise RuntimeError("third sample")
        return jittorb.sum(row * other)

    batch = jittorb.vvag(
        loss, argnums=1, vectorized_argnums=(0, 1), native=False, chunk_size=2
    )
    with pytest.raises(ValueError, match="batch sizes"):
        batch(x, x[:4])
    assert not calls
    with pytest.raises(RuntimeError, match="third sample"):
        batch(x, x, fail=True)
    assert len(calls) == 3
    _, gradient = batch(x, x)
    assert len(calls) == 8
    np.testing.assert_array_equal(jittorb.numpy(gradient), np.ones((5, 2)))


def test_chunked_vvag_releases_each_chunk_and_guards_external_ad(jittorb, monkeypatch):
    x = jittorb.convert_to_tensor(np.arange(5, dtype=np.float32))
    events = []
    original = jt.sync

    def sync(tensors, *args, **kwargs):
        events.append("sync")
        return original(tensors, *args, **kwargs)

    def loss(row):
        assert isinstance(row, BatchedVar)
        events.append("trace")
        return row**3

    with monkeypatch.context() as patch:
        patch.setattr(jt, "sync", sync)
        values, gradient = jittorb.vvag(loss, chunk_size=2)(x)
    assert events == ["trace", "sync"] * 3
    for output in (values, gradient):
        with pytest.raises(RuntimeError, match="first-order-only"):
            jt.grad(jittorb.sum(output) + jittorb.sum(x), x)
    updated = x - 0.1 * jittorb.stop_gradient(gradient)
    _, next_gradient = jittorb.vvag(loss, chunk_size=2)(updated)
    np.testing.assert_allclose(
        jittorb.numpy(next_gradient), 3 * jittorb.numpy(updated) ** 2, atol=1e-6
    )


def test_chunked_vvag_refuses_replay(jittorb):
    x = jittorb.convert_to_tensor(np.arange(5, dtype=np.float32))
    step = jittorb.capture_step(
        jittorb.vvag(lambda row: row**2, chunk_size=2), record=False
    )
    try:
        for shift in range(3):
            _, gradient = step(x + shift)
            np.testing.assert_array_equal(
                jittorb.numpy(gradient), 2 * (np.arange(5) + shift)
            )
        assert step.stats["replayed"] == 0
        assert "chunk" in step.refused.lower()
    finally:
        step.invalidate()
