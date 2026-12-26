"""Functional Ascend checks for the real-view and wide-precision bridges."""

import operator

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


@pytest.fixture(params=["complex64", "complex128", "float64"])
def arithmetic_dtype(acl, request, monkeypatch):
    if request.param == "complex64":
        # Explicit host bridges do not increment the provider fallback counter.
        def reject_host(*args, **kwargs):
            pytest.fail("complex64 arithmetic entered the CPU bridge")

        monkeypatch.setattr(_acl, "acl_cpu", reject_host)
        before = jt.core.backend_fallback_count()
    yield request.param
    if request.param == "complex64":
        assert jt.core.backend_fallback_count() == before


def squared_norm(backend, z):
    if str(z.dtype) == "complex64":
        return (jt.nn.view_as_real(z.reshape((-1,))) ** 2).sum()
    return backend.sum(backend.real(z * z.conj()))


@pytest.mark.parametrize("api", ["operator", "backend", "jittor"])
@pytest.mark.parametrize("subtract", [False, True])
def test_add_subtract(acl, arithmetic_dtype, api, subtract):
    a = np.array([1.25, -2.0], arithmetic_dtype)
    b = np.array(0.75, arithmetic_dtype)
    if np.iscomplexobj(a):
        a += [0.5j, -1j]
        b -= 0.25j
    x, y = (acl.convert_to_tensor(t).start_grad() for t in (a, b))
    operations = {
        "operator": (operator.add, operator.sub),
        "backend": (acl.addition, acl.subtraction),
        "jittor": (jt.add, jt.subtract),
    }
    z = operations[api][subtract](x, y)
    gx, gy = jt.grad(squared_norm(acl, z), [x, y])
    expected = a - b if subtract else a + b
    check(z, expected)
    check(x, a)
    check(y, b)
    check(gx, 2 * expected)
    check(gy, np.asarray((-2 if subtract else 2) * expected.sum(), dtype=b.dtype))


def test_addition_same_input(acl, arithmetic_dtype):
    a = np.array([1, 2], arithmetic_dtype)
    x = acl.convert_to_tensor(a).start_grad()
    z = acl.addition(x, x)
    g = jt.grad(squared_norm(acl, z), x)
    check(z, 2 * a)
    check(x, a)
    check(g, 8 * a)


@pytest.mark.parametrize("scalar", [-3, 2.5, 1 + 0.5j])
@pytest.mark.parametrize(
    "op",
    ["add", "radd", "sub", "rsub", "mul", "rmul", "truediv", "rtruediv", "multiply"],
)
def test_scalar_arithmetic(acl, arithmetic_dtype, scalar, op):
    a = np.array(
        1.25 if arithmetic_dtype == "float64" else 1.25 - 0.75j, arithmetic_dtype
    )
    x = acl.convert_to_tensor(a).start_grad()
    if op == "multiply":
        z = jt.multiply(x, scalar)
        expected = a * scalar
    else:
        fn = getattr(operator, op.lstrip("r"))
        reverse = op.startswith("r")
        z = fn(scalar, x) if reverse else fn(x, scalar)
        expected = fn(scalar, a) if reverse else fn(a, scalar)
    dtype = np.result_type(a.dtype, scalar)
    expected = np.asarray(expected, dtype=dtype)
    derivative = {
        "rsub": -1,
        "mul": scalar,
        "rmul": scalar,
        "multiply": scalar,
        "truediv": 1 / scalar,
        "rtruediv": -scalar / (a * a),
    }.get(op, 1)
    grad = 2 * expected * np.conj(derivative)
    g = jt.grad(squared_norm(acl, z), x)
    assert not z.shape
    check(z, expected)
    check(x, a)
    check(g, np.asarray(grad if np.iscomplexobj(a) else grad.real, dtype=a.dtype))


def test_named_and_inplace_arithmetic(acl, arithmetic_dtype):
    a = np.array([1.5, -2], arithmetic_dtype)
    x = acl.convert_to_tensor(a)
    z = jt.subtract(3, jt.add(x, 1))
    check(z, 2 - a)
    check(x, a)
    z += 1
    z -= x
    z *= 2
    z /= 4
    check(z, (3 - 2 * a) / 2)
    check(x, a)


def test_wide_scalar_gradient_keeps_input_on_device(acl):
    x = jt.array(0.23, dtype="float64")
    assert x.sync().location() == "device"
    g = jt.grad(-3 * x, x)
    check(x, np.array(0.23))
    check(g, np.array(-3.0))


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
