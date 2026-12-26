"""Registration compatibility across TensorCircuit backend and Pauli table changes."""

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc
from tensorcircuit.backends import backend_factory as tc_factory
from tensornetwork.backends import backend_factory as tn_factory

import jittor_tensorcircuit as jtc
from jittor_tensorcircuit._quantum import pauli_string_to_coo


def test_enable_without_legacy_pauli_table_does_not_recreate_it(jittorb, monkeypatch):
    monkeypatch.delattr(tc.quantum, "PauliString2COO_jit", raising=False)
    assert jtc.enable() is type(jittorb)
    assert jtc.enable() is type(jittorb)
    assert not hasattr(tc.quantum, "PauliString2COO_jit")
    assert tc.backend is jittorb


def test_enable_preserves_existing_legacy_pauli_table(jittorb, monkeypatch):
    other_builder = object()
    builders = {"numpy": other_builder, "jittor": object()}
    monkeypatch.setattr(tc.quantum, "PauliString2COO_jit", builders, raising=False)
    assert jtc.enable() is type(jittorb)
    assert jtc.enable() is type(jittorb)
    assert tc.quantum.PauliString2COO_jit is builders
    assert builders == {"numpy": other_builder, "jittor": pauli_string_to_coo}
    assert tc.backend is jittorb


def test_enable_prefers_public_register_backend(jittorb, monkeypatch):
    calls = []

    def fake_register(name, backend_cls, *, tensor_modules=None):
        calls.append((name, backend_cls, tuple(tensor_modules or ())))
        return backend_cls

    def fail_legacy(*_args, **_kwargs):
        raise AssertionError("legacy fallback should not be called")

    monkeypatch.setattr(tc.backends, "register_backend", fake_register, raising=False)
    monkeypatch.setattr(jtc, "_register_legacy_backends", fail_legacy)
    monkeypatch.setattr(jtc, "_register_interfaces", fail_legacy)

    assert jtc.enable() is type(jittorb)
    assert calls == [
        ("jittor", type(jittorb), ("jittor", "jittor_core", "jittor_tensorcircuit"))
    ]
    assert tc.backend is jittorb


@pytest.mark.parametrize("public_api", [True, False], ids=["public", "legacy"])
def test_enable_registers_from_clean_state(monkeypatch, jittor_device, public_api):
    if public_api and not hasattr(tc.backends, "register_backend"):
        pytest.skip("TensorCircuit-NG does not provide the public registration API")

    tensor_modules = tc.interfaces.tensortrans.module2backend
    entries = [(tensor_modules, name) for name in jtc._TENSOR_MODULES]
    for factory in (tc_factory, tn_factory):
        entries.extend(
            [(factory._BACKENDS, "jittor"), (factory._INSTANTIATED_BACKENDS, "jittor")]
        )

    old_backend = tc.backend.name
    old_use_cuda = jt.flags.use_cuda
    try:
        with monkeypatch.context() as registration:
            if not public_api:
                registration.delattr(tc.backends, "register_backend", raising=False)
            for registry, name in entries:
                # Record the original value even when enable() is the first writer.
                registration.setitem(registry, name, None)
                del registry[name]
            builders = getattr(tc.quantum, "PauliString2COO_jit", None)
            if builders is not None:
                registration.setattr(tc.quantum, "PauliString2COO_jit", builders.copy())

            if jittor_device == "acl":
                jt.flags.use_acl = 1
            else:
                jt.flags.use_cuda = int(jittor_device == "cuda")
            backend_type = jtc.enable()
            assert tc_factory._BACKENDS["jittor"] is backend_type
            assert tn_factory._BACKENDS["jittor"] is backend_type
            assert tensor_modules["jittor"] == tensor_modules["jittor_core"] == "jittor"

            backend = tc.set_backend("jittor")
            tn_backend = tn_factory.get_backend("jittor")
            assert type(backend) is type(tn_backend) is backend_type
            assert tc.interfaces.which_backend(backend.ones([1])) is backend

            circuit = tc.Circuit(1)
            circuit.h(0)
            np.testing.assert_allclose(
                backend.numpy(circuit.state()), np.full(2, 1 / np.sqrt(2))
            )

            assert jtc.enable() is backend_type
            assert tc.get_backend("jittor") is backend
            assert tn_factory.get_backend("jittor") is tn_backend
    finally:
        tc.set_backend(old_backend)
        jt.flags.use_cuda = old_use_cuda
