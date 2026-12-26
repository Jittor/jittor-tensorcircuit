"""Functional Ascend checks for the real-view and wide-precision bridges."""

import jittor as jt
import numpy as np
import pytest

from jittor_tensorcircuit import _acl


def test_cuda_without_acl(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        _acl,
        "jt",
        SimpleNamespace(
            flags=SimpleNamespace(use_cuda=1),
            compiler=SimpleNamespace(has_cuda=True, is_cuda=True, has_acl=False),
        ),
    )
    assert _acl.is_acl_active() is False
    assert _acl.is_actual_cuda() is True


@pytest.fixture
def acl(jittorb, jittor_device):
    if jittor_device != "acl":
        pytest.skip("requires the ACL test profile")
    return jittorb


def check(tensor, reference):
    tensor.sync()
    assert tensor.location() == "device"
    assert jt.core.dispatch_context([tensor])[0] == "acl"
    assert str(tensor.dtype) == str(reference.dtype)
    tol = 2e-5 if reference.dtype in (np.float32, np.complex64) else 2e-12
    np.testing.assert_allclose(tensor.numpy(), reference, atol=tol, rtol=tol)


@pytest.mark.parametrize("rank", [10, 12, 14])
def test_layout(acl, rank):
    a = (
        ((np.arange(2**rank) % 71) * (1 + 0.125j))
        .astype(np.complex64)
        .reshape((2,) * rank)
    )
    x = acl.convert_to_tensor(a).start_grad()
    key = (slice(None),) * (rank // 2) + (1,)
    y = acl.transpose(x)
    z = _acl.acl_getitem(y, key)
    g = jt.grad((jt.nn.view_as_real(z.reshape((-1,))) ** 2).sum(), x)
    expected = np.zeros_like(a)
    expected.T[key] = 2 * a.T[key]
    check(z, a.T[key])
    check(g, expected)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_primitive_gradients(acl, dtype):
    a = np.asarray([[2 + 0.5j, 1 - 1j], [0.5j, 2]], dtype)
    b = np.asarray([[1 - 1j, 2j], [1 + 0.5j, 0.75]], dtype)
    x, y = map(acl.convert_to_tensor, (a, b))
    x.start_grad()
    before = jt.core.backend_fallback_count()
    z = _acl.acl_matmul(x, y)
    g = jt.grad(
        (
            (jt.nn.view_as_real(z) ** 2).sum()
            if dtype == "complex64"
            else (z * z.conj()).real.sum()
        ),
        x,
    )
    check(z, a @ b)
    check(g, 2 * (a @ b) @ b.conj().T)
    if dtype == "complex64":
        assert jt.core.backend_fallback_count() == before
    x, y = map(acl.convert_to_tensor, (a, b))
    x.start_grad()
    before = jt.core.backend_fallback_count()
    z = acl.divide(x, y)
    g = jt.grad(
        (
            (jt.nn.view_as_real(z) ** 2).sum()
            if dtype == "complex64"
            else (z * z.conj()).real.sum()
        ),
        x,
    )
    check(z, a / b)
    check(g, 2 * a / abs(b) ** 2)
    if dtype == "complex64":
        assert jt.core.backend_fallback_count() == before


def test_special_divisors(acl):
    a = np.array([1 + 2j, 0j, 1e30 + 1e30j, 1e-30 + 1e-30j, 1j], np.complex64)
    b = np.array(
        [0j, 0j, 1e30 - 1e30j, 1e-30 - 1e-30j, complex(float("inf"), 1)], np.complex64
    )
    with np.errstate(all="ignore"):
        check(acl.divide(acl.convert_to_tensor(a), acl.convert_to_tensor(b)), a / b)


@pytest.mark.parametrize("dtype", ["complex64", "complex128", "float64"])
def test_index_ops(acl, dtype):
    a = np.arange(6).reshape(3, 2).astype(dtype)
    a += np.array(0.123456789012, dtype)
    if dtype.startswith("complex"):
        a += 1j * a
    x = acl.convert_to_tensor(a)
    idx = jt.array([2, 0], dtype="int32")
    selected = acl.gather(x, idx)
    updated = acl.scatter(x, idx.reshape((2, 1)), selected, "add")
    expected = a.copy()
    expected[[2, 0]] *= 2
    check(selected, a[[2, 0]])
    check(updated, expected)
