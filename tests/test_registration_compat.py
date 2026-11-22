"""Idempotent Pauli registration across TensorCircuit's dispatch-table change."""

import tensorcircuit as tc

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
