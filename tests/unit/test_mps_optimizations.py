"""Jittor MPS sweep, overlap, and eager graph lifetime contracts."""

import gc
import weakref
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc
from tensornetwork.matrixproductstates.base_mps import BaseMPS

from jittor_tensorcircuit._mps import install_mps


def test_install_mps_leaves_constructor_unwrapped(jittorb):
    position = BaseMPS.position
    install_mps()
    assert BaseMPS.position is position
    assert getattr(position, "_jittor_mps", False)
    assert not getattr(BaseMPS.__init__, "_jittor_mps", False)
    assert not hasattr(BaseMPS.__init__, "__wrapped__")


def _chain(rng, bonds):
    tensors = []
    for left, right in zip(bonds, bonds[1:]):
        shape = (left, 2, right)
        z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        tensors.append((z / 2).astype(np.complex64))
    return tensors


def _dense(tensors):
    state = tensors[0]
    for tensor in tensors[1:]:
        state = np.tensordot(state, tensor, axes=1)
    return state


@pytest.mark.parametrize(
    "shape,dtype", [((1, 3, 1), "complex64"), ((1, 2, 1), "complex128")]
)
def test_one_site_projection_delegates_mismatches(jittorb, shape, dtype):
    ket, bra = tc.MPSCircuit(1), tc.MPSCircuit(1)
    bra._mps.tensors[0] = jt.ones(shape, dtype=dtype)
    # The upstream unconjugated projection starts by copying the bra.
    with patch.object(bra, "copy", side_effect=RuntimeError("original projection")):
        with pytest.raises(RuntimeError, match="original projection"):
            ket.proj_with_mps(bra, conj=False)


@pytest.mark.parametrize("normalize", [False, True])
def test_position_norm_and_canonical_form(jittorb, normalize):
    tensors = _chain(np.random.default_rng(102), [1, 2, 3, 2, 1])
    mps = BaseMPS(tensors, center_position=0, backend=jittorb)
    reference = BaseMPS(tensors, center_position=0, backend=jittorb)
    for site in (3, 0, 0):
        distance = abs(site - mps.center_position)
        # D above every bond forces upstream dispatch without truncation.
        expected = reference.position(site, normalize=normalize, D=100)
        with patch.object(mps, "norm", wraps=mps.norm) as norm:
            actual = mps.position(site, normalize=normalize)
            assert norm.call_count == (max(distance, 1) if normalize else 1)
        assert mps.center_position == site
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=2e-5)
        arrays = [t.numpy() for t in mps.tensors]
        np.testing.assert_allclose(
            _dense(arrays),
            _dense([t.numpy() for t in reference.tensors]),
            atol=2e-5,
        )
        if normalize:
            np.testing.assert_allclose(np.linalg.norm(arrays[site]), 1, atol=2e-6)
        for i, tensor in enumerate(arrays):
            if i == site:
                continue
            if i < site:
                q = tensor.reshape(-1, tensor.shape[-1])
            else:
                q = tensor.reshape(tensor.shape[0], -1).T
            np.testing.assert_allclose(q.conj().T @ q, np.eye(q.shape[1]), atol=2e-6)


def test_circuit_position_skips_all_norms(jittorb):
    c = tc.MPSCircuit(4)
    with patch.object(c._mps, "norm", side_effect=AssertionError):
        for site in (3, 3, 0):
            assert c.position(site) is None
            assert c._mps.center_position == site
    for invalid in (-1, 4):
        with pytest.raises(ValueError):
            c.position(invalid)
    c._mps.center_position = None
    with pytest.raises(ValueError):
        c.position(0)


@pytest.mark.parametrize("center", [0, 1])
def test_two_site_gate_absorbs_singular_values_at_center(jittorb, center):
    # Map |00> to 0.8 |00> + 0.6 i |11>, then keep only the leading term.
    gate = np.eye(4, dtype=np.complex64)
    gate[0, 0] = gate[3, 3] = 0.8
    gate[3, 0] = gate[0, 3] = 0.6j
    mps = BaseMPS(tc.MPSCircuit(2).get_tensors(), center_position=0, backend=jittorb)
    with patch.object(jittorb, "diagflat", side_effect=AssertionError):
        discarded = mps.apply_two_site_gate(
            jt.array(gate.reshape(2, 2, 2, 2)),
            0,
            1,
            max_singular_values=1,
            center_position=center,
        )
    assert mps.center_position == center
    arrays = [t.numpy() for t in mps.tensors]
    assert all(t.dtype == np.complex64 for t in arrays)
    np.testing.assert_allclose(discarded.numpy(), [0.6], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(arrays[center]), 0.8, atol=1e-6)
    np.testing.assert_allclose(_dense(arrays).ravel(), [0.8, 0, 0, 0], atol=1e-6)


@pytest.mark.parametrize("conj", [True, False])
@pytest.mark.parametrize(
    "bra_bonds,ket_bonds",
    [([2, 3], [2, 3]), ([2, 4, 3], [2, 2, 3]), ([1, 2, 3, 1], [1, 3, 2, 1])],
)
def test_projection_matches_dense_with_slice_boundaries(
    jittorb, conj, bra_bonds, ket_bonds
):
    rng = np.random.default_rng(392)
    b, k = _chain(rng, bra_bonds), _chain(rng, ket_bonds)
    dense_bra = _dense(b)
    target = np.sum((dense_bra.conj() if conj else dense_bra) * _dense(k))
    bra = tc.MPSCircuit(len(b), tensors=b, center_position=0)
    ket = tc.MPSCircuit(len(k), tensors=k, center_position=0)
    with (
        patch.object(tc.MPSCircuit, "copy", side_effect=AssertionError),
        patch.object(tc.MPSCircuit, "conj", side_effect=AssertionError),
    ):
        actual = ket.proj_with_mps(bra, conj=conj)
    np.testing.assert_allclose(actual.numpy(), target, atol=2e-5)

    # Compare derivatives on both chains to the installed einsum implementation.
    def gradients(project):
        tensors = [jt.array(t).start_grad() for t in b + k]
        lhs = tc.MPSCircuit(len(b), tensors=tensors[: len(b)], center_position=0)
        rhs = tc.MPSCircuit(len(k), tensors=tensors[len(b) :], center_position=0)
        loss = jittorb.real((0.4 + 0.7j) * project(rhs, lhs, conj=conj))
        return [v.numpy().copy() for v in jt.grad(loss, tensors)]

    fast = tc.MPSCircuit.proj_with_mps
    for got, ref in zip(gradients(fast), gradients(fast.__wrapped__)):
        np.testing.assert_allclose(got, ref, atol=2e-5, rtol=2e-5)
    with pytest.raises(AssertionError):
        ket.proj_with_mps(tc.MPSCircuit(len(k) + 1), conj=conj)


def test_named_mps_gates_release_without_cyclic_gc(jittorb, monkeypatch):
    pauli_refs = []
    original = tc.MPSCircuit.expectation

    def observe(self, *ops, **kwargs):
        pauli_refs.extend(weakref.ref(gate) for gate, _ in ops)
        return original(self, *ops, **kwargs)

    monkeypatch.setattr(tc.MPSCircuit, "expectation", observe)
    enabled = gc.isenabled()
    gc.disable()
    try:
        c = tc.MPSCircuit(3)
        c.h(1)
        c.rx(0, theta=0.7)
        c.rzz(0, 1, theta=0.7)
        refs = [weakref.ref(entry["gate"]) for entry in c._qir]
        assert len(refs) == 3
        c.expectation_ps(z=[0, 1])
        assert len(pauli_refs) == 2
        assert all(ref() is None for ref in pauli_refs)
        del c
        assert all(ref() is None for ref in refs)
    finally:
        if enabled:
            gc.enable()


def test_eager_mps_releases_slices_and_graph_without_cyclic_gc(jittorb, monkeypatch):
    enabled = gc.isenabled()
    gc.disable()
    try:
        probe = BaseMPS([jt.ones((1, 2, 1), dtype="complex64")], backend=jittorb)
        probe_ref = weakref.ref(probe)
        del probe
        if probe_ref() is not None:
            gc.collect()
            pytest.skip(
                "installed tensornetwork-ng predates PR #24 BaseMPS.__init__ closure-cycle fix"
            )
    finally:
        if enabled:
            gc.enable()

    refs = []
    original = BaseMPS.__init__

    def observe(self, *args, **kwargs):
        original(self, *args, **kwargs)
        refs.append(weakref.ref(self))

    monkeypatch.setattr(BaseMPS, "__init__", observe)

    def energy(x):
        c = tc.MPSCircuit(3)
        c.h(1)
        c.rx(0, theta=x[0])
        c.rzz(0, 1, theta=x[0])
        return jittorb.real(c.expectation_ps(z=[0, 1]) + c.expectation_ps(z=[0]))

    evaluate = jittorb.value_and_grad(energy)
    x = jt.array([0.7])

    def run():
        value, grad = evaluate(x)
        jt.sync([value, grad], device_sync=True, weak_sync=False)
        np.testing.assert_allclose(grad.numpy(), [-np.sin(0.7)], atol=1e-5)

    run()
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        baseline = jt.number_of_lived_ops()
        for _ in range(4):
            refs.clear()
            run()
            assert refs and all(ref() is None for ref in refs)
            assert jt.number_of_lived_ops() == baseline
    finally:
        if enabled:
            gc.enable()


def test_named_gate_edges_and_explicit_gate_identity(jittorb):
    c = tc.MPSCircuit(2)
    c.rx(0, theta=0.4)
    named = c._qir[-1]["gate"]
    assert isinstance(named, tc.gates.Gate)
    assert len(named.edges) == 2
    assert all(e.node1 is named and e.axis1 == i for i, e in enumerate(named.edges))
    assert named.edges[0] is named[0]
    explicit = tc.gates.x()
    edge = explicit[0]
    c.apply_general_gate(explicit, 1)
    assert c._qir[-1]["gate"] is explicit
    assert explicit[0] is edge


@pytest.mark.parametrize("n", [6, 8])
@pytest.mark.parametrize("chi", [None, 8])
@pytest.mark.parametrize("conj", [True, False])
def test_capture_matches_eager_mps_projection(jittorb, n, chi, conj):
    split = {} if chi is None else {"max_singular_values": chi}

    def energy(x):
        c = tc.MPSCircuit(n, split=split)
        for i in range(n):
            c.h(i)
        for i in range(n - 1):
            c.rzz(i, i + 1, theta=x[i])
        c.rx(n - 1, theta=x[-1])
        bra = tc.MPSCircuit(n)
        for i in range(n):
            bra.h(i)
            bra.s(i)
        return jittorb.real(c.proj_with_mps(bra, conj=conj) + c.expectation_ps(x=[0]))

    eager = jittorb.value_and_grad(energy)
    step = jittorb.capture_step(eager, record=False)
    try:
        for offset in (0.0, 0.05, 0.1):
            x = jt.array(np.linspace(0.2, 0.7, n, dtype=np.float32) + offset)
            expected = eager(x)
            actual = step(x)
            jt.sync([*expected, *actual], device_sync=True, weak_sync=False)
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(
                    a.numpy(), b.numpy(), rtol=2e-4, atol=2e-5, equal_nan=False
                )
        assert step.stats["replayed"] >= 1, step.refused
    finally:
        step.invalidate()
