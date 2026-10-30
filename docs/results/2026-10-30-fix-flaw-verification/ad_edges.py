"""Independent native AD edges; run once per preconfigured CPU/CUDA process.

The known callback retry defect is NOT a passing pytest case. Probe separately:
    python test_ad_edges.py --probe-callback-retry
It prints both exceptions and exits nonzero if the desired retry contract fails.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import jittor as jt
import numpy as np
import pytest


def _configure():
    assert os.environ.get("JT_USE_CUDA") in ("0", "1"), "Activate profile first"
    cuda = int(os.environ["JT_USE_CUDA"])
    roots = [Path(p).resolve() for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    sources = [p / "jittor/__init__.py" for p in roots if (p / "jittor/__init__.py").is_file()]
    assert sources and Path(jt.__file__).resolve() == sources[0].resolve(), jt.__file__
    assert "torch" not in sys.modules and "jittor_tensorcircuit" not in sys.modules
    jt.flags.use_cuda = cuda
    if cuda:
        jt.flags.device_id = 0
    core = sources[0].parents[2]
    revision = subprocess.check_output(["git", "-C", str(core), "rev-parse", "HEAD"], text=True).strip()
    print("AD_EDGES_SOURCE " + json.dumps({"file": jt.__file__, "commit": revision,
          "device": "cuda" if cuda else "cpu", "python": sys.executable}), flush=True)


@pytest.fixture(scope="session", autouse=True)
def _native_profile():
    _configure()


def _materialize(*values):
    jt.sync(list(values), device_sync=True, weak_sync=False)
    expected = "device" if int(os.environ["JT_USE_CUDA"]) else "cpu"
    assert [str(v.location()) for v in values] == [expected] * len(values)
    if expected == "device":
        assert all(int(v.device_id) == 0 for v in values)


def _arrays(*values):
    _materialize(*values)
    return [np.asarray(v.numpy()).copy() for v in values]


def _loss(x):
    return (x * x.conj()).real.sum()


def _inner(x, direction):
    return (x * jt.array(np.ascontiguousarray(np.conj(direction)), dtype=str(direction.dtype))).real.sum()


def _grad(loss, targets):
    with jt.flag_scope(missing_grad_error=1):
        return jt.grad(loss, targets)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("saved_kind", ["nested", "shared_cycle"])
@pytest.mark.parametrize("sync_execute", [False, True], ids=["lazy", "sync-execute"])
def test_saved_inputs_forward_first_second(dtype, saved_kind, sync_execute):
    class Cube(jt.Function):
        def execute(self, x):
            self.saved = {"outer": [(x,)]}
            if saved_kind == "shared_cycle":
                self.saved["aliases"] = [x, x]
                self.saved["self"] = self.saved
            result = x * x * x
            if sync_execute:
                _materialize(x, result)
            return result

        def grad(self, g):
            x = self.saved["outer"][0][0]
            if saved_kind == "shared_cycle":
                assert self.saved["self"] is self.saved
                assert self.saved["aliases"][0] is x is self.saved["aliases"][1]
            # Complex custom VJP must conjugate; checking second.real alone
            # cannot detect an incorrectly unconjugated first derivative.
            return (3 * x * x).conj() * g

    raw = np.array([2 + 1j, -1.5 + 0.5j] if dtype.startswith("complex") else [2, -1.5], dtype=dtype)
    x = jt.array(raw, dtype=dtype)
    y = Cube.apply(x)
    first = _grad(y.real.sum(), x)
    second = _grad(first.real.sum(), x)
    actual = _arrays(y, first, second)
    for got, expected in zip(actual, [raw**3, np.conj(3 * raw**2), 6 * np.conj(raw)]):
        np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-6)


def _adjoint(x):
    return np.conj(np.swapaxes(x, -1, -2))


def _sum_to_shape(x, shape):
    while x.ndim > len(shape):
        x = x.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and x.shape[axis] != 1:
            x = x.sum(axis=axis, keepdims=True)
    return x


def _product_grads(a, b):
    c = a @ b
    return _sum_to_shape(2 * c @ _adjoint(b), a.shape), _sum_to_shape(2 * _adjoint(a) @ c, b.shape)


def _random(rng, shape, dtype):
    value = rng.normal(size=shape) * 0.2
    if dtype.startswith("complex"):
        value = value + 0.2j * rng.normal(size=shape)
    return value.astype(dtype)


def _operand(value, transposed):
    if not transposed:
        x = jt.array(np.ascontiguousarray(value), dtype=str(value.dtype))
        return x, None
    base = jt.array(np.ascontiguousarray(np.swapaxes(value, -1, -2)), dtype=str(value.dtype))
    axes = list(range(value.ndim))
    axes[-1], axes[-2] = axes[-2], axes[-1]
    return base.transpose(axes), base


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("case", ["broadcast_both", "batched_right_matrix"])
@pytest.mark.parametrize("materialized", [False, True], ids=["lazy", "materialized"])
def test_transpose_broadcast_joint_grads_and_cross_hvp(dtype, case, materialized):
    rng = np.random.default_rng(51)
    if case == "broadcast_both":
        shape_a, shape_b, transpose_a = (2, 1, 2, 3), (1, 4, 3, 2), True
    else:
        shape_a, shape_b, transpose_a = (2, 2, 3), (3, 4), False
    aa, bb = _random(rng, shape_a, dtype), _random(rng, shape_b, dtype)
    va, vb = _random(rng, shape_a, dtype), _random(rng, shape_b, dtype)
    with jt.flag_scope(transpose_storage_view=0):
        a, abase = _operand(aa, transpose_a)
        b, bbase = _operand(bb, True)
        bases = [x for x in (abase, bbase) if x is not None]
        if materialized:
            _materialize(a, b)
        c = jt.matmul(a, b)
        gradients = _grad(_loss(c), [a, b] + bases)
        ga, gb = gradients[:2]
        # Both directions nonzero: this exercises cross-Hessian blocks, not
        # only a second derivative with the other operand held constant.
        hessian = _grad(_inner(ga, va) + _inner(gb, vb), [a, b] + bases)
    ca, *got = _arrays(c, *gradients, *hessian)
    np.testing.assert_allclose(ca, aa @ bb, rtol=1e-9, atol=1e-10)
    expected = list(_product_grads(aa, bb))
    expected += [np.swapaxes(g, -1, -2) for g, base in zip(expected[:2], [abase, bbase]) if base is not None]
    eps = 1e-5
    positive = _product_grads(aa + eps * va, bb + eps * vb)
    negative = _product_grads(aa - eps * va, bb - eps * vb)
    hv = [(p - m) / (2 * eps) for p, m in zip(positive, negative)]
    hv += [np.swapaxes(g, -1, -2) for g, base in zip(hv[:2], [abase, bbase]) if base is not None]
    for value, reference in zip(got, expected + hv):
        np.testing.assert_allclose(value, reference, rtol=2e-6, atol=2e-8)


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("materialized", [False, True], ids=["lazy", "materialized"])
def test_transpose_self_alias_and_hvp(dtype, materialized):
    rng = np.random.default_rng(72)
    raw, direction = _random(rng, (2, 3), dtype), _random(rng, (2, 3), dtype)
    a = jt.array(raw, dtype=dtype)
    at = a.transpose((1, 0))
    if materialized:
        _materialize(a, at)
    c = jt.matmul(a, at)  # Plain transpose, deliberately not conjugate transpose.
    ga, gat = _grad(_loss(c), [a, at])
    h = _grad(_inner(ga, direction), a)
    actual = _arrays(c, ga, gat, h)
    cc = raw @ raw.T
    eps = 1e-5

    def total_gradient(x):
        return 4 * (x @ x.T) @ np.conj(x)

    expected_h = (total_gradient(raw + eps * direction) - total_gradient(raw - eps * direction)) / (2 * eps)
    expected = [cc, total_gradient(raw), 2 * _adjoint(raw) @ cc, expected_h]
    for got, reference in zip(actual, expected):
        np.testing.assert_allclose(got, reference, rtol=2e-6, atol=2e-8)


def _cuda_source(body):
    return "__global__ void edge_kernel(@ARGS_DEF) { @PRECALC; int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<in0_shape0) { " + body + " } } edge_kernel<<<1,32>>>(@ARGS);"


@pytest.mark.parametrize("kind", ["numpy_code", "code", "code_multi_grad"])
def test_callback_second_derivative_explicitly_rejected(kind):
    raw = np.array([2.0, -1.5], dtype="float32")
    x = jt.array(raw, dtype="float32")
    if kind == "numpy_code":
        def forward(np, data):
            np.copyto(data["outputs"][0], data["inputs"][0] ** 3)

        def backward(np, data):
            np.copyto(data["outputs"][0], data["dout"] * 3 * data["inputs"][0] ** 2)

        y = jt.numpy_code(x.shape, x.dtype, [x], forward, [backward])
    else:
        body = "@out(i)=@in0(i)*@in0(i)*@in0(i);"
        backward = "@out0(i)=@dout(i)*3*@in0(i)*@in0(i);"
        data = {"multi_grad": 1, "multi_grad_output": 0, "multi_grad_input_count": 1} if kind == "code_multi_grad" else {}
        y = jt.code(x.shape, x.dtype, [x],
                    cpu_src="for(int i=0;i<in0_shape0;++i) { " + body + " }",
                    cuda_src=_cuda_source(body),
                    cpu_grad_src=["for(int i=0;i<in0_shape0;++i) { " + backward + " }"],
                    cuda_grad_src=[_cuda_source(backward)], data=data)
    first = _grad(y.sum(), x)
    for got, expected in zip(_arrays(y, first), [raw**3, 3 * raw**2]):
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
    label = "numpy_code" if kind == "numpy_code" else "jt.code"
    for attempt in range(2):
        with pytest.raises(RuntimeError, match="cannot differentiate a " + label.replace(".", r"\.") + " gradient again"):
            _grad(first.sum(), x)


def probe_callback_retry():
    _configure()

    class Reject(jt.Function):
        def execute(self, x):
            return x * x

        def grad(self, g):
            raise RuntimeError("deliberately rejected derivative")

    x = jt.array([2.0], dtype="float32")
    _materialize(x)
    loss = Reject.apply(x).sum()
    observed = []
    for attempt in range(2):
        try:
            jt.grad(loss, x)
        except Exception as error:
            observed.append({"attempt": attempt, "type": type(error).__name__, "message": str(error)})
        else:
            observed.append({"attempt": attempt, "type": None, "message": "no exception"})
    print("CALLBACK_RETRY " + json.dumps(observed), flush=True)
    assert all("deliberately rejected derivative" in row["message"] for row in observed), observed


if __name__ == "__main__":
    assert sys.argv[1:] == ["--probe-callback-retry"]
    probe_callback_retry()
