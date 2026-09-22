"""Isolated, read-only probes of the pinned Jittor core enhancement boundaries.

Activate a repository CPU/CUDA profile before running one case per process.
The last stdout line is JSON; unsupported behavior is reported, not hidden by
fallbacks. No PyTorch import and no CUDA MPSCircuit measurement are performed.
"""

import argparse
import gc
import json

import jittor as jt
import numpy as np


def attempt(name, function):
    try:
        return {"name": name, "result": function()}
    except Exception as error:
        return {
            "name": name,
            "error_type": type(error).__name__,
            "error": str(error),
        }


def array(data, dtype="float64"):
    return jt.array(np.asarray(data, dtype=dtype), dtype=dtype)


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def native_vmap(_args):
    source = np.arange(12, dtype=np.float64).reshape(3, 4) / 10 + 0.2
    x = array(source)
    coefficient = array(1 + 0.2j, _args.dtype)
    calls = []

    def transform(value):
        calls.append(1)
        return (value.cast(_args.dtype) * coefficient).real.sum()

    result = jt.vmap(transform)(x)
    np.testing.assert_allclose(result.numpy(), source.sum(-1))
    gradient = jt.grad(result.sum(), x)
    np.testing.assert_allclose(gradient.numpy(), np.ones_like(source))
    checks = [{"name": "cast_reduce_grad", "python_calls": len(calls), "pass": True}]
    matrices = array(np.broadcast_to(np.eye(2) * 2, (3, 2, 2)).copy())
    for name, function in (
        ("qr", lambda value: jt.linalg.qr(value)[0]),
        ("inv", jt.linalg.inv),
        ("cumsum", lambda value: jt.cumsum(value, dim=-1)),
    ):
        checks.append(
            attempt(
                name,
                lambda function=function: jt.vmap(function)(matrices).numpy().tolist(),
            )
        )
    return checks


def higher_ad(_args):
    def differentiate(name):
        data = np.asarray([[2.0, 0.2], [0.2, 1.5]])
        x = array(data)
        if name == "inv":
            y = jt.linalg.inv(x)

            def reference_gradient(value):
                inverse = np.linalg.inv(value)
                return -2 * inverse.T @ inverse @ inverse.T

        elif name == "solve":
            y = jt.linalg.solve(x, array([[0.4], [0.7]]))

            def reference_gradient(value):
                solution = np.linalg.solve(value, np.asarray([[0.4], [0.7]]))
                return -2 * np.linalg.solve(value.T, solution) @ solution.T

        else:
            y = jt.cumsum(x, dim=-1)

            def reference_gradient(value):
                output = np.cumsum(value, axis=-1)
                return 2 * np.flip(
                    np.cumsum(np.flip(output, axis=-1), axis=-1), axis=-1
                )

        gradient = jt.grad((y * y).sum(), x)
        first = gradient.numpy().copy()
        expected = reference_gradient(data)
        step = 1e-5
        expected_second = (
            reference_gradient(data + step) - reference_gradient(data - step)
        ) / (2 * step)

        def second():
            actual = jt.grad(gradient.sum(), x).numpy().copy()
            return {
                "actual": actual.tolist(),
                "expected": expected_second.tolist(),
                "pass": bool(
                    np.allclose(actual, expected_second, rtol=2e-5, atol=2e-5)
                ),
            }

        return {
            "first": first.tolist(),
            "expected_first": expected.tolist(),
            "first_pass": bool(np.allclose(first, expected, rtol=1e-6, atol=1e-6)),
            "second": attempt("gradient_of_gradient_sum", second),
        }

    return [
        attempt(name, lambda name=name: differentiate(name))
        for name in ("inv", "solve", "cumsum")
    ]


def cumsum(_args):
    runtime = None
    if _args.device == "cuda" and _args.cuda_errors:
        import ctypes
        import os

        runtime = ctypes.CDLL(os.path.join(jt.compiler.cuda_lib, "libcudart.so"))
        runtime.cudaPeekAtLastError.restype = ctypes.c_int
        runtime.cudaGetErrorString.argtypes = [ctypes.c_int]
        runtime.cudaGetErrorString.restype = ctypes.c_char_p

    def cuda_error():
        if runtime is None:
            return None
        code = runtime.cudaPeekAtLastError()
        return {"code": code, "message": runtime.cudaGetErrorString(code).decode()}

    shape = tuple(_args.cumsum_shape)
    dtype = _args.real_dtype
    data = np.arange(np.prod(shape), dtype=dtype).reshape(shape) / 10 + 0.2
    if shape == (2, 2):
        data = np.asarray([[2.0, 0.2], [0.2, 1.5]], dtype=dtype)
    expected = np.cumsum(data, axis=-1)
    reverse_sum = lambda value: np.flip(
        np.cumsum(np.flip(value, axis=-1), axis=-1), axis=-1
    )
    expected_first = 2 * reverse_sum(expected)
    expected_second = 2 * reverse_sum(np.cumsum(np.ones_like(data), axis=-1))

    def compare(value, reference):
        value.sync()
        launch_error = cuda_error()
        location = value.location()
        actual = value.numpy().copy()
        return {
            "actual": (
                actual.tolist()
                if actual.size < 32
                else actual.reshape(-1)[:12].tolist()
            ),
            "expected": (
                reference.tolist()
                if reference.size < 32
                else reference.reshape(-1)[:12].tolist()
            ),
            "max_absolute_error": float(np.max(np.abs(actual - reference))),
            "pass": bool(
                np.allclose(
                    actual,
                    reference,
                    rtol=2e-5 if dtype == "float32" else 1e-10,
                    atol=1e-6 if dtype == "float32" else 1e-10,
                )
            ),
            "location": location,
            "dtype": str(value.dtype),
            "cuda_error": launch_error,
        }

    with jt.flag_scope(no_fuse=int(_args.no_fuse)):
        x = array(data, dtype)
        implementation = (
            jt.cumsum
            if _args.cumsum_implementation == "native"
            else jt.misc.numpy_cumsum
        )
        y = implementation(x, dim=-1)
        if _args.pre_sync:
            y.sync()
        forward_launch_error = cuda_error()
        gradient = jt.grad((y * y).sum(), x)
        first = compare(gradient, expected_first)
        forward = compare(y, expected)
        second = attempt(
            "gradient_of_gradient_sum",
            lambda: compare(jt.grad(gradient.sum(), x), expected_second),
        )
    return {
        "shape": list(shape),
        "dtype": dtype,
        "no_fuse": _args.no_fuse,
        "pre_sync": _args.pre_sync,
        "implementation": _args.cumsum_implementation,
        "forward_launch_error": forward_launch_error,
        "forward": forward,
        "first": first,
        "second": second,
    }


def vmap_composition(_args):
    from jittor.autograd import jvp, vjp

    source = np.arange(12, dtype=np.float64).reshape(3, 4) / 10 + 0.2
    velocity = source * 0.3 - 0.1
    x, v = array(source), array(velocity)

    def function(value):
        return (value**3).sum()

    value, tangent = jt.vmap(lambda a, b: jvp(function, a, v=b))(x, v)
    np.testing.assert_allclose(value.numpy(), (source**3).sum(-1))
    np.testing.assert_allclose(tangent.numpy(), (3 * source**2 * velocity).sum(-1))
    _, cotangent = jt.vmap(lambda a: vjp(function, a))(x)
    np.testing.assert_allclose(cotangent.numpy(), 3 * source**2)

    def second_derivative(value):
        _, gradient = vjp(function, value, create_graph=True)
        return jt.grad(gradient.sum(), value)

    nested = jt.vmap(jt.vmap(second_derivative))(x.reshape((3, 2, 2)))
    np.testing.assert_allclose(nested.numpy(), 6 * source.reshape(3, 2, 2))
    draws = {}
    for policy in ("same", "different"):
        random = jt.vmap(lambda unused: jt.random((4,)), randomness=policy)(x)
        host = random.numpy()
        draws[policy] = bool(np.array_equal(host[0], host[1]))
    assert draws == {"same": True, "different": False}
    return {
        "jvp": True,
        "vjp": True,
        "nested_vjp_second_order": True,
        "random_rows_identical": draws,
    }


def dlpack(_args):
    source = np.arange(12, dtype=np.float64).reshape(3, 4)
    imported = jt.from_dlpack(source)
    source[0, 0] = 42
    np.testing.assert_array_equal(imported.numpy(), source)
    exported = np.from_dlpack(imported)
    np.testing.assert_array_equal(exported, source)
    capsule = imported.__dlpack__()
    del imported
    gc.collect()
    consumer = jt.from_dlpack(capsule)
    np.testing.assert_array_equal(consumer.numpy(), source)
    return [
        {"name": "contiguous_zero_copy_lifetime", "pass": True},
        attempt(
            "noncontiguous", lambda: jt.from_dlpack(source[:, ::2]).numpy().tolist()
        ),
        attempt("capsule_reuse", lambda: jt.from_dlpack(capsule).numpy().tolist()),
    ]


def rng(_args):
    checks = []
    for dtype in ("float32", "float64"):
        for distribution in ("uniform", "normal"):
            value = jt.random((16,), dtype=dtype, type=distribution)
            value.sync()
            checks.append(
                {
                    "name": f"{distribution}_{dtype}",
                    "dtype": str(value.dtype),
                    "location": value.location(),
                }
            )

    def generator_contract():
        device = "cuda:0" if _args.device == "cuda" else "cpu"
        generator = jt.core.Generator(device).manual_seed(123)
        before = generator.get_state()
        first = (
            jt.random((8,), "float32", "uniform", generator=generator).numpy().copy()
        )
        second = (
            jt.random((8,), "float32", "uniform", generator=generator).numpy().copy()
        )
        generator.manual_seed(456)
        saved = generator.get_state()
        generator.manual_seed(789)
        generator.set_state(saved)
        return {
            "consecutive_draws_identical": bool(np.array_equal(first, second)),
            "initial_state": before,
            "seed_after_restore_456": generator.initial_seed(),
        }

    checks.append(attempt("generator_state", generator_contract))

    def nonzero_checkpoint(dtype, distribution):
        device = "cuda:0" if _args.device == "cuda" else "cpu"
        generator = jt.core.Generator(device).manual_seed(59)
        initial = generator.get_state()

        def draw():
            value = jt.random((65536,), dtype, distribution, generator=generator)
            value.sync()
            location = value.location()
            expected = "device" if _args.device == "cuda" else "cpu"
            if location != expected or str(value.dtype) != dtype:
                raise RuntimeError((location, str(value.dtype), expected, dtype))
            return value, location

        warm, _ = draw()
        saved = generator.get_state()
        if saved == initial:
            raise RuntimeError("warm-up did not advance the generator state")
        first, location = draw()
        final_state = generator.get_state()
        expected = first.numpy().copy()
        generator.set_state(saved)
        replay, replay_location = draw()
        replay_state = generator.get_state()
        actual = replay.numpy()
        mismatches = int(np.count_nonzero(actual != expected))
        return {
            "dtype": dtype,
            "distribution": distribution,
            "size": 65536,
            "location": location,
            "replay_location": replay_location,
            "same_final_state": final_state == replay_state,
            "mismatches": mismatches,
            "max_absolute_error": float(np.max(np.abs(actual - expected))),
            "pass": mismatches == 0,
        }

    for dtype in ("float32", "float64"):
        for distribution in ("uniform", "normal"):
            checks.append(
                attempt(
                    f"nonzero_checkpoint_{distribution}_{dtype}",
                    lambda dtype=dtype, distribution=distribution: nonzero_checkpoint(
                        dtype, distribution
                    ),
                )
            )
    return checks


def compile_contract(_args):
    calls = []

    def function(value):
        calls.append(1)
        return value * value

    if not hasattr(jt, "compile"):
        return {"compile_present": False}
    compiled = jt.compile(function)
    compiled(array([2])).sync()
    compiled(array([3])).sync()
    return {
        "compile_present": True,
        "same_function": compiled is function,
        "python_calls": len(calls),
    }


def vcompiler(_args):
    from jittor.vcompiler import build

    calls = []

    def function(value):
        calls.append(1)
        return value * value + value

    compiled = build(function)
    first = compiled(array([2.0, 3.0])).numpy()
    second = compiled(array([4.0, 5.0])).numpy()
    np.testing.assert_array_equal(first, [6, 12])
    np.testing.assert_array_equal(second, [20, 30])
    return {
        "python_calls": len(calls),
        "first": first.tolist(),
        "second": second.tolist(),
    }


def sparse(_args):
    from jittor import sparse as jt_sparse

    indices = array([[0, 0, 1], [1, 1, 0], [2, 2, 1]], "int64")
    values = array([1.0, 2.0, 4.0])
    tensor = jt_sparse.SparseVar(indices, values, jt.NanoVector([2, 2, 3]))

    def to_dense():
        dense = tensor.to_dense()
        expected = np.zeros((2, 2, 3), np.float64)
        expected[0, 1, 2] = 3
        expected[1, 0, 1] = 4
        np.testing.assert_array_equal(dense.numpy(), expected)
        gradient = jt.grad((dense * dense).sum(), values)
        np.testing.assert_array_equal(gradient.numpy(), [6, 6, 8])
        return {
            "shape": list(dense.shape),
            "duplicate_value_gradient": gradient.numpy().tolist(),
        }

    return [
        attempt("rank3_coo_to_dense", to_dense),
        attempt("rank3_coalesce", lambda: tensor.coalesce()),
        attempt("rank3_to_csr", lambda: tensor.to_csr()),
        attempt(
            "rank3_spmm",
            lambda: jt_sparse.spmm(tensor, array(np.ones((3, 2)))).numpy().tolist(),
        ),
    ]


def sgd_dampening(_args):
    from jittor.optim import SGD

    checks = []
    for momentum in (0.0, 0.8):
        parameter = array(1.0, "float32")
        optimizer = SGD([parameter], lr=0.1, momentum=momentum, dampening=0.2)
        history = []
        for _ in range(3):
            optimizer.step(2 * parameter)
            history.append(float(parameter.item()))
        checks.append({"momentum": momentum, "parameters": history})
    return checks


def qr(_args):
    random = np.random.default_rng(917)
    checks = []
    for shape in ((3, 2), (2, 3), (2, 3, 2), (2, 2, 3)):
        data = random.normal(size=shape) + 1j * random.normal(size=shape)
        data[..., : min(shape[-2:]), : min(shape[-2:])] += np.eye(min(shape[-2:])) * 3
        direction = random.normal(size=shape) + 1j * random.normal(size=shape)
        for name in ("qr", "rq"):

            def probe(name=name, data=data, direction=direction):
                def numpy_decompose(value):
                    if name == "qr":
                        return np.linalg.qr(value)
                    reversed_value = np.flip(value, axis=(-2, -1))
                    q0, r0 = np.linalg.qr(np.swapaxes(reversed_value.conj(), -2, -1))
                    return (
                        np.flip(np.swapaxes(r0.conj(), -2, -1), axis=(-2, -1)),
                        np.flip(np.swapaxes(q0.conj(), -2, -1), axis=(-2, -1)),
                    )

                reference = numpy_decompose(data)
                weights = [
                    np.arange(value.size).reshape(value.shape) / value.size + 0.2
                    for value in reference
                ]
                x = array(data, _args.dtype)
                factors = getattr(jt.linalg, name)(x)
                loss = sum(
                    ((value * jt.conj(value)).real * array(weight)).sum()
                    for value, weight in zip(factors, weights)
                )
                gradient = jt.grad(loss, x)
                gradient.sync()
                location = gradient.location()
                gradient_array = gradient.numpy()
                derivative = float(np.real(np.vdot(gradient_array, direction)))

                def scalar(value):
                    return sum(
                        np.sum(np.abs(factor) ** 2 * weight)
                        for factor, weight in zip(numpy_decompose(value), weights)
                    )

                step = 1e-5
                finite_difference = float(
                    (scalar(data + step * direction) - scalar(data - step * direction))
                    / (2 * step)
                )
                finite_gradient = np.empty_like(data)
                for index in np.ndindex(data.shape):
                    derivative_parts = []
                    for unit in (1.0, 1.0j):
                        perturbation = np.zeros_like(data)
                        perturbation[index] = step * unit
                        derivative_parts.append(
                            (scalar(data + perturbation) - scalar(data - perturbation))
                            / (2 * step)
                        )
                    finite_gradient[index] = (
                        derivative_parts[0] + 1j * derivative_parts[1]
                    )
                factor_arrays = [factor.numpy() for factor in factors]
                q = factor_arrays[0 if name == "qr" else 1]
                qh = np.swapaxes(q.conj(), -2, -1)
                gram = qh @ q if name == "qr" else q @ qh
                tolerance = 2e-5 if _args.dtype == "complex64" else 1e-7
                return {
                    "directional_ad": derivative,
                    "directional_finite_difference": finite_difference,
                    "absolute_error": abs(derivative - finite_difference),
                    "max_gradient_error": float(
                        np.max(np.abs(gradient_array - finite_gradient))
                    ),
                    "pass": bool(
                        np.isclose(
                            derivative,
                            finite_difference,
                            rtol=tolerance,
                            atol=tolerance,
                        )
                        and np.allclose(
                            gradient_array,
                            finite_gradient,
                            rtol=tolerance,
                            atol=tolerance,
                        )
                        and np.allclose(
                            factor_arrays[0] @ factor_arrays[1],
                            data,
                            rtol=tolerance,
                            atol=tolerance,
                        )
                        and np.allclose(
                            gram, np.eye(gram.shape[-1]), rtol=tolerance, atol=tolerance
                        )
                    ),
                    "gradient_location": location,
                }

            checks.append(attempt(f"{name}_{shape}", probe))
    return checks


def finite_classification(_args):
    p = array([1, np.nan])
    mask = ((p == p) & (p.abs() != np.inf) & (p >= 0)).numpy()
    np.testing.assert_array_equal(mask, [True, False])
    finite = jt.isfinite(array([2e307, 1.4e308, np.inf, np.nan])).numpy()
    np.testing.assert_array_equal(finite, [True, True, False, False])
    return {"fused_mask": mask.tolist(), "float64_isfinite": finite.tolist()}


def vmap_edges(_args):
    from jittor.autograd import jvp, vjp

    x = array(np.ones((2, 3)), "float32")

    def cast():
        out = jt.vmap(lambda row: row.cast(op="float64"))(x)
        np.testing.assert_array_equal(out.numpy(), np.ones((2, 3)))
        assert str(out.dtype) == "float64"
        return {"shape": list(out.shape), "dtype": str(out.dtype)}

    def scalar_left(operation):
        out = jt.vmap(lambda row: operation(row.sum()))(x)
        return {
            "value": out.numpy().tolist(),
            "grad": jt.grad(out.sum(), x).numpy().tolist(),
        }

    def ad(transform):
        value, derivative = jt.vmap(
            lambda row: transform(lambda v: v**3, row, jt.ones_like(row))
        )(x)
        np.testing.assert_array_equal(value.numpy(), np.ones((2, 3)))
        np.testing.assert_array_equal(derivative.numpy(), np.full((2, 3), 3))
        return True

    def outer_shared():
        rows, weights = jt.ones((2, 3, 4)), jt.ones((2, 4))
        out = jt.vmap(lambda row, weight: jt.vmap(lambda unused: weight)(row))(
            rows, weights
        )
        gradient = jt.grad(out.sum(), weights)
        assert tuple(out.shape) == (2, 3, 4)
        np.testing.assert_array_equal(gradient.numpy(), np.full((2, 4), 3))
        return {
            "shape": list(out.shape),
            "grad": gradient.numpy().tolist(),
            "pass": True,
        }

    def scalar_reduction(operation):
        expected = np.asarray([1.0, 2.0, 3.0], dtype="float32")
        result = jt.vmap(lambda value: getattr(value, operation)())(
            array(expected, "float32")
        )
        result.sync()
        location = result.location()
        actual = result.numpy()
        return {
            "shape": list(actual.shape),
            "location": location,
            "actual": actual.tolist(),
            "expected": expected.tolist(),
            "pass": bool(np.array_equal(actual, expected)),
        }

    def invalid_arg_axis():
        values = array([[1.0, 3.0, 2.0], [4.0, 1.0, 2.0]], "float32")
        # Each logical row has only one axis; -2 must not become batch axis 0.
        try:
            result = jt.vmap(lambda row: jt.argmax(row, dim=-2)[0])(values)
        except ValueError as error:
            if "out of range" not in str(error):
                raise
            return {"pass": True, "error": str(error)}
        return {"pass": False, "unexpected_values": result.numpy().tolist()}

    return [
        attempt("cast", cast),
        *[
            attempt(name, lambda operation=operation: scalar_left(operation))
            for name, operation in (
                ("scalar_add", lambda value: 3 + value),
                ("scalar_subtract", lambda value: 3 - value),
                ("scalar_multiply", lambda value: 3 * value),
                ("scalar_divide", lambda value: 3 / value),
            )
        ],
        attempt("jvp", lambda: ad(jvp)),
        attempt("vjp", lambda: ad(vjp)),
        attempt("outer_shared", outer_shared),
        attempt("scalar_sum", lambda: scalar_reduction("sum")),
        attempt("scalar_mean", lambda: scalar_reduction("mean")),
        attempt("invalid_arg_axis", invalid_arg_axis),
    ]


def sparse_contract(_args):
    """Inspect constructors only; never execute malformed sparse operations."""
    from jittor.sparse import SparseVar

    def make(indices, values, dtype="int32"):
        return SparseVar(
            array(indices, dtype), array(values, "float32"), jt.NanoVector((2, 2))
        )

    value = make([[0, 1], [1, 0]], [1, 2])
    results = [
        attempt("dtype", lambda: str(value.dtype)),
        attempt("nnz", lambda: int(value.nnz)),
        attempt("is_sparse", lambda: bool(value.is_sparse())),
    ]
    for name, indices, values, dtype in (
        ("indices_rank", [0, 1], [1, 2], "int32"),
        ("coordinate_rank", [[0, 1]], [1, 2], "int32"),
        ("nnz_mismatch", [[0, 1], [1, 0]], [1], "int32"),
        ("floating_indices", [[0, 1], [1, 0]], [1, 2], "float32"),
    ):
        try:
            make(indices, values, dtype)
        except (ValueError, TypeError, AssertionError) as error:
            results.append({"name": name, "rejected": True, "error": str(error)})
        else:
            results.append({"name": name, "rejected": False})
    return results


def vmap_broadcast(_args):
    def run(dims):
        x = array(np.arange(8).reshape(2, 4), "float32")
        result = jt.vmap(lambda row: jt.broadcast(row, (3, 4), dims))(x)
        expected = np.broadcast_to(np.arange(8).reshape(2, 1, 4), (2, 3, 4))
        assert tuple(result.shape) == expected.shape
        np.testing.assert_array_equal(result.numpy(), expected)
        return {"shape": list(result.shape), "pass": True}

    return [
        attempt("implicit_axes", lambda: run(None)),
        attempt("insert_axis", lambda: run([0])),
    ]


def complex_regressions(_args):
    def scalar_bridge():
        z = array(1 + 2j, "complex64")
        result = jt.nn.view_as_complex(jt.nn.view_as_real(z))
        assert tuple(result.shape) == (), tuple(result.shape)
        return str(result.item())

    def dtype128():
        value = array([1 + 2j], "complex128")
        assert str(value.dtype) == "complex128"
        np.testing.assert_array_equal(value.numpy(), [1 + 2j])
        return True

    def spectral_gradient(operation):
        data = np.array([[2, 0.2 + 0.1j], [0.2 - 0.1j, 1]], np.complex64)
        matrix = array(data, "complex64")
        factors = getattr(jt.linalg, operation)(matrix)
        spectrum = factors[1 if operation == "svd" else 0].real
        gradient = jt.grad((spectrum * spectrum).sum(), matrix)
        gradient.sync()
        location = gradient.location()
        actual = gradient.numpy()
        # Native eigh reads only the lower triangle, unlike the plugin's
        # Hermitian projection. Its gradient folds the off-diagonal pairs.
        expected = 2 * data
        if operation == "eigh":
            expected = np.tril(expected) + np.tril(expected, -1)
        np.testing.assert_allclose(actual, expected, atol=2e-5)
        return {"pass": True, "location": location}

    return [
        attempt("scalar_bridge", scalar_bridge),
        attempt("complex128", dtype128),
        attempt("svd_backward", lambda: spectral_gradient("svd")),
        attempt("eigh_backward", lambda: spectral_gradient("eigh")),
    ]


CASES = {
    "vmap": native_vmap,
    "vmap_composition": vmap_composition,
    "higher_ad": higher_ad,
    "cumsum": cumsum,
    "dlpack": dlpack,
    "rng": rng,
    "compile": compile_contract,
    "vcompiler": vcompiler,
    "sparse": sparse,
    "sgd_dampening": sgd_dampening,
    "qr": qr,
    "finite": finite_classification,
    "vmap_edges": vmap_edges,
    "vmap_broadcast": vmap_broadcast,
    "sparse_contract": sparse_contract,
    "complex_regressions": complex_regressions,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--real-dtype", choices=("float32", "float64"), default="float64"
    )
    parser.add_argument("--cumsum-shape", nargs="+", type=int, default=[2, 2])
    parser.add_argument(
        "--cumsum-implementation", choices=("native", "numpy_code"), default="native"
    )
    parser.add_argument("--no-fuse", action="store_true")
    parser.add_argument("--pre-sync", action="store_true")
    parser.add_argument("--cuda-errors", action="store_true")
    parser.add_argument(
        "--dtype", choices=("complex64", "complex128"), default="complex128"
    )
    args = parser.parse_args()
    if args.device == "cuda" and not jt.compiler.has_cuda:
        parser.error("CUDA requires the full GPU profile")
    if args.device == "cuda" and args.case in ("dlpack", "sparse"):
        parser.error("DLPack NumPy and rank-3 COO probes are CPU-only")
    jt.flags.use_cuda = int(args.device == "cuda")
    result = attempt(args.case, lambda: CASES[args.case](args))
    print(
        json.dumps(
            json_value({"device": args.device, "dtype": args.dtype, **result}),
            ensure_ascii=False,
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
