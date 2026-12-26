"""AD transforms reuse wrappers, never call-specific targets or pytrees."""

from collections import OrderedDict, namedtuple

import numpy as np
import pytest
from jittor.vmap import BatchedVar

from jittor_tensorcircuit._native_vmap import is_native_vmap_active

Pair = namedtuple("Pair", "first second")


def _parameters(index, value):
    if index == 0:
        return value
    if index == 1:
        return OrderedDict([("b", [value]), ("a", value), ("empty", None)])
    return Pair(value, value)


def _norm(backend, value):
    return backend.sum(backend.real(value * backend.conj(value)))


def _input(backend, data, device):
    return backend.device_move(
        backend.convert_to_tensor(data), "gpu:0" if device in ("cuda", "acl") else "cpu"
    )


def _assert_results(backend, pairs, device):
    # Outputs can alias auxiliary leaves. Materialize and check every result
    # before any NumPy fetch can move shared storage back to the host.
    for tensor, _ in pairs:
        tensor.sync(device_sync=True, weak_sync=False)
    for tensor, expected in pairs:
        assert tuple(tensor.shape) == expected.shape
        assert str(tensor.dtype) == str(expected.dtype)
        assert tensor.location() == ("device" if device in ("cuda", "acl") else "cpu")
        if device in ("cuda", "acl"):
            assert int(tensor.device_id) == 0
        assert backend.device(tensor) == (
            "gpu:0" if device in ("cuda", "acl") else "cpu"
        )
    arrays = [backend.numpy(tensor) for tensor, _ in pairs]
    for actual, (_, expected) in zip(arrays, pairs):
        np.testing.assert_allclose(actual, expected)
    return arrays


@pytest.mark.parametrize("has_aux", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_grad_builds_one_transform_with_fresh_call_state(
    jittorb, jittor_device, monkeypatch, has_aux, dtype
):
    original = jittorb.value_and_grad
    builds = []
    calls = []
    captured = []

    def counted(*args, **kwargs):
        builds.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(jittorb, "value_and_grad", counted)

    def objective(params, shared, *, scale):
        leaves, _ = jittorb.tree_flatten(params)
        calls.append((type(params), tuple(leaves[0].shape), scale))
        value = scale * sum(
            (index + 1) * _norm(jittorb, leaf) for index, leaf in enumerate(leaves)
        )
        value += 3 * _norm(jittorb, shared) + 5 * _norm(jittorb, captured[0])
        return (value, {"sample": params}) if has_aux else value

    transformed = jittorb.grad(objective, (0, 1), has_aux=has_aux)
    assert len(builds) == 1
    for index, shape in enumerate(((2,), (3,), (2, 2))):
        data = (np.arange(np.prod(shape)).reshape(shape) + 1).astype(dtype) / 4
        if dtype == "complex64":
            data += 0.2j * data
        value = _input(jittorb, data, jittor_device).stop_grad()
        params = _parameters(index, value)
        captured[:] = [value]
        scale = index + 2
        result = transformed(params, value, scale=scale)
        if has_aux:
            gradients, (aux,) = result
            assert type(aux["sample"]) is type(params)
        else:
            gradients = result
        tree_gradient, shared_gradient = gradients
        assert type(tree_gradient) is type(params)
        leaves, _ = jittorb.tree_flatten(tree_gradient)
        pairs = [
            (gradient, 2 * scale * (leaf_index + 1) * data)
            for leaf_index, gradient in enumerate(leaves)
        ]
        pairs.append((shared_gradient, 6 * data))
        if has_aux:
            aux_leaves, _ = jittorb.tree_flatten(aux["sample"])
            pairs.extend((leaf, data) for leaf in aux_leaves)
        _assert_results(jittorb, pairs, jittor_device)
        assert value.is_stop_grad()
        assert len(builds) == 1
        assert len(calls) == index + 1
        assert calls[-1] == (type(params), shape, scale)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("has_aux", [False, True])
def test_vvag_builds_one_transform_with_fresh_call_state(
    jittorb, jittor_device, monkeypatch, native, has_aux
):
    original = jittorb.vmap
    builds = []
    calls = []

    def counted(*args, **kwargs):
        builds.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(jittorb, "vmap", counted)

    def objective(params, shared, *, scale):
        leaves, _ = jittorb.tree_flatten(params)
        assert isinstance(leaves[0], BatchedVar) is native
        calls.append((type(params), tuple(leaves[0].shape), scale))
        value = scale * (
            sum((i + 1) * _norm(jittorb, leaf) for i, leaf in enumerate(leaves))
            + 3 * _norm(jittorb, shared)
        )
        return (value, {"sample": params}) if has_aux else value

    options = {} if native else {"native": False}
    transformed = jittorb.vvag(objective, (0, 1), 0, has_aux, **options)
    assert not builds
    for index, shape in enumerate(((2, 2), (3, 3), (1, 4))):
        data = (np.arange(np.prod(shape)).reshape(shape) + 1).astype(np.float32) / 4
        value = _input(jittorb, data, jittor_device).stop_grad()
        params = _parameters(index, value)
        scale = index + 2
        calls.clear()
        result, (tree_gradient, shared_gradient) = transformed(
            params, value, scale=scale
        )
        if has_aux:
            values, aux = result
            assert type(aux["sample"]) is type(params)
        else:
            values = result
        assert type(tree_gradient) is type(params)
        leaves, _ = jittorb.tree_flatten(tree_gradient)
        weight_sum = sum(range(1, len(leaves) + 1))
        pairs = [
            (
                values,
                scale * (weight_sum * np.sum(data**2, axis=1) + 3 * np.sum(data**2)),
            )
        ]
        pairs.extend(
            (gradient, 2 * scale * (leaf_index + 1) * data)
            for leaf_index, gradient in enumerate(leaves)
        )
        pairs.append((shared_gradient, 6 * scale * shape[0] * data))
        if has_aux:
            aux_leaves, _ = jittorb.tree_flatten(aux["sample"])
            pairs.extend((leaf, data) for leaf in aux_leaves)
        _assert_results(jittorb, pairs, jittor_device)
        assert value.is_stop_grad()
        assert len(builds) == 1
        # Native mapping wraps tensor leaves; it preserves container types but
        # intentionally replaces a bare Var argument with a BatchedVar.
        mapped_type = BatchedVar if native and index == 0 else type(params)
        assert calls == [(mapped_type, shape[1:], scale)] * (1 if native else shape[0])


@pytest.mark.parametrize("native", [False, True])
def test_vvag_reuse_recovers_after_invalid_targets_and_function_failure(
    jittorb, jittor_device, monkeypatch, native
):
    original = jittorb.vmap
    builds = []
    calls = []

    def counted(*args, **kwargs):
        builds.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(jittorb, "vmap", counted)

    def objective(row, *, fail=False):
        calls.append(None)
        if fail:
            raise RuntimeError("requested objective failure")
        return jittorb.sum(row**3)

    transformed = jittorb.vvag(objective, native=native)
    with pytest.raises(TypeError, match="differentiated"):
        transformed({})
    assert not builds and not calls
    x = _input(jittorb, np.asarray([[0.2, 0.5]], np.float32), jittor_device)
    with pytest.raises(RuntimeError, match="requested objective failure"):
        transformed(x, fail=True)
    assert len(builds) == 1 and len(calls) == 1
    assert not is_native_vmap_active()

    second = jittorb.grad(lambda a: jittorb.sum(transformed(a)[1]))
    for data in (np.asarray([[0.3, 0.4]], np.float32), np.ones((2, 3), np.float32)):
        _assert_results(
            jittorb,
            [(second(_input(jittorb, data, jittor_device)), 6 * data)],
            jittor_device,
        )
    assert len(builds) == 1
    assert not is_native_vmap_active()


def test_native_vvag_preserves_lazy_validation_order(jittorb, jittor_device):
    calls = []

    def objective(row):
        calls.append(None)
        return jittorb.sum(row)

    transformed = jittorb.vvag(objective, vectorized_argnums=(), native=True)
    with pytest.raises(TypeError, match="differentiated"):
        transformed({})
    x = _input(jittorb, np.ones((2, 3), np.float32), jittor_device)
    for _ in range(2):
        with pytest.raises(ValueError, match="vectorized_argnums"):
            transformed(x)
    assert not calls
