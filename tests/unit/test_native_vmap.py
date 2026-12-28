"""Native batching by default: verified subset, pytree bridge and no retries."""

from collections import OrderedDict, defaultdict, namedtuple
import copy

import numpy as np
import pytest
import tensorcircuit as tc
from jittor.vmap import BatchedVar

from jittor_tensorcircuit._native_vmap import is_native_vmap_active


def test_native_vmap_parameterized_circuit_and_vvag(jittorb, jittor_device):
    angles = np.asarray([[0.2, -0.4], [0.7, 0.3], [-0.5, 0.8]], np.float32)
    inputs = jittorb.convert_to_tensor(angles)
    calls = []

    def energy(theta):
        calls.append(tuple(theta.shape))
        circuit = tc.Circuit(2)
        circuit.rx(0, theta=theta[0])
        circuit.ry(1, theta=theta[1])
        circuit.cnot(0, 1)
        return jittorb.real(circuit.expectation_ps(z=[1]))

    expected = np.cos(angles[:, 0]) * np.cos(angles[:, 1])
    values = jittorb.vmap(energy)(inputs)
    assert calls == [(2,)]
    assert jittorb.dtype(values) == "float32"
    values.sync()
    assert jittorb.device(values) == (
        "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
    )
    np.testing.assert_allclose(jittorb.numpy(values), expected, atol=2e-6)
    calls.clear()
    values, gradients = jittorb.vvag(energy)(inputs)
    assert calls == [(2,)]
    expected_gradients = np.stack(
        [
            -np.sin(angles[:, 0]) * np.cos(angles[:, 1]),
            -np.cos(angles[:, 0]) * np.sin(angles[:, 1]),
        ],
        axis=1,
    )
    np.testing.assert_allclose(jittorb.numpy(values), expected, atol=2e-6)
    np.testing.assert_allclose(jittorb.numpy(gradients), expected_gradients, atol=2e-6)


@pytest.mark.parametrize("batch", [1, 3])
def test_vmap_defaults_to_native_and_allows_explicit_loop(jittorb, batch):
    data = np.arange(batch * 2, dtype=np.float32).reshape(batch, 2)
    calls = []

    def function(x):
        calls.append((isinstance(x, BatchedVar), tuple(x.shape)))
        return x**2

    inputs = jittorb.convert_to_tensor(data)
    default = jittorb.vmap(function)(inputs)
    assert calls == [(True, (2,))]
    calls.clear()
    loop = jittorb.vmap(function, native=False)(inputs)
    assert calls == [(False, (2,))] * batch
    np.testing.assert_allclose(jittorb.numpy(loop), jittorb.numpy(default))


@pytest.mark.parametrize("transform", ["vmap", "vectorized_value_and_grad", "vvag"])
@pytest.mark.parametrize("native", [0, 1, None, "False"])
def test_native_flag_requires_bool(jittorb, transform, native):
    with pytest.raises(TypeError, match="native must be a bool"):
        getattr(jittorb, transform)(lambda x: x, native=native)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_native_vvag_broadcast_values_and_gradients(jittorb, jittor_device, dtype):
    data = np.arange(8, dtype=np.float32).reshape(2, 4).astype(dtype) / 4
    if dtype == "complex64":
        data = data + 0.25j * data
    inputs = jittorb.convert_to_tensor(data)
    calls = []

    def loss(row):
        calls.append(tuple(row.shape))
        expanded = row.broadcast((3, 4))
        return jittorb.sum(jittorb.real(expanded * jittorb.conj(expanded)))

    values, gradients = jittorb.vvag(loss, native=True)(inputs)
    assert calls == [(4,)]
    for tensor in (values, gradients):
        tensor.sync()
        assert jittorb.device(tensor) == (
            "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
        )
    np.testing.assert_allclose(
        jittorb.numpy(values), 3 * np.sum(np.abs(data) ** 2, axis=1), atol=1e-6
    )
    np.testing.assert_allclose(jittorb.numpy(gradients), 6 * data, atol=1e-6)


def test_native_vmap_preserves_pytrees_multiargs_and_shared_keywords(jittorb):
    Pair = namedtuple("Pair", "left right")
    data = np.arange(6, dtype=np.float32).reshape(3, 2) / 4
    x = jittorb.convert_to_tensor(data)
    tree = OrderedDict([("pair", Pair(x, 2 * x)), ("empty", []), ("none", None)])
    offset = jittorb.convert_to_tensor(np.asarray([0.3, 0.2, -0.1], np.float32))
    weights = jittorb.convert_to_tensor(np.asarray([0.4, 0.7], np.float32))
    calls = []

    def function(params, bias, shared, *, shift):
        calls.append(tuple(params["pair"].left.shape))
        assert isinstance(params, OrderedDict)
        assert list(params) == ["pair", "empty", "none"]
        assert isinstance(params["pair"], Pair)
        assert params["empty"] == [] and params["none"] is None
        value = shared * (params["pair"].left + params["pair"].right) + bias + shift
        return OrderedDict(
            [
                ("value", Pair(value, jittorb.sum(value))),
                ("meta", defaultdict(list, {"empty": [], "none": None})),
            ]
        )

    result = jittorb.vmap(function, (-3, -2), native=True)(
        tree, offset, weights, shift=0.5
    )
    assert calls == [(2,)]
    assert isinstance(result, OrderedDict)
    assert list(result) == ["value", "meta"]
    assert isinstance(result["value"], Pair)
    assert isinstance(result["meta"], defaultdict)
    assert result["meta"].default_factory is list
    assert result["meta"]["empty"] == [] and result["meta"]["none"] is None
    expected = 3 * data * np.array([0.4, 0.7]) + np.array([0.3, 0.2, -0.1])[:, None]
    expected += 0.5
    np.testing.assert_allclose(jittorb.numpy(result["value"].left), expected, atol=1e-6)
    np.testing.assert_allclose(
        jittorb.numpy(result["value"].right), expected.sum(axis=1), atol=1e-6
    )


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_native_vvag_aliases_pytree_shared_parameters_and_aux(jittorb, dtype):
    data = np.array([[0.4, -0.7], [0.2, 0.3]], dtype=dtype)
    if dtype == "complex64":
        data += np.asarray([[0.1j, -0.2j], [0.3j, 0.1j]], dtype=dtype)
    x = jittorb.convert_to_tensor(data).stop_grad()
    params = OrderedDict([("a", x), ("b", [x])])
    calls = []

    def norm(value):
        return jittorb.sum(jittorb.real(value * jittorb.conj(value)))

    def loss(tree, shared):
        calls.append(tuple(tree["a"].shape))
        value = norm(tree["a"]) + norm(tree["b"][0]) * 3 + norm(shared) * 2
        return value, {"sample": tree["a"], "empty": None}

    (values, aux), (tree_gradient, shared_gradient) = jittorb.vvag(
        loss, argnums=(0, 1), vectorized_argnums=0, has_aux=True, native=True
    )(params, x)
    assert calls == [(2,)]
    assert x.is_stop_grad()
    assert isinstance(tree_gradient, OrderedDict)
    expected_values = 4 * np.sum(np.abs(data) ** 2, axis=1) + 2 * np.sum(
        np.abs(data) ** 2
    )
    np.testing.assert_allclose(jittorb.numpy(values), expected_values, atol=2e-6)
    np.testing.assert_allclose(jittorb.numpy(tree_gradient["a"]), 2 * data, atol=2e-6)
    np.testing.assert_allclose(
        jittorb.numpy(tree_gradient["b"][0]), 6 * data, atol=2e-6
    )
    np.testing.assert_allclose(jittorb.numpy(shared_gradient), 8 * data, atol=2e-6)
    np.testing.assert_array_equal(jittorb.numpy(aux["sample"]), data)
    assert aux["empty"] is None


def test_native_vmap_nesting_and_cast(jittorb):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 8
    calls = []

    def function(x):
        assert is_native_vmap_active()
        calls.append(tuple(x.shape))
        return {"tensor": jittorb.cast(x, "complex64"), "sum": jittorb.sum(x)}

    transformed = jittorb.vmap(jittorb.vmap(function, native=True), native=True)
    result = transformed(jittorb.convert_to_tensor(data))
    assert not is_native_vmap_active()
    assert calls == [(4,)]
    assert jittorb.dtype(result["tensor"]) == "complex64"
    np.testing.assert_array_equal(jittorb.numpy(result["tensor"]), data)
    np.testing.assert_allclose(jittorb.numpy(result["sum"]), data.sum(axis=-1))


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("operation", ["real", "imag", "cast"])
def test_native_complex_projection_dtype_values_and_gradients(
    jittorb, dtype, operation
):
    data = np.asarray(
        [[0.4 + 0.3j, -0.7 + 0.2j], [0.2 - 0.4j, 0.3 + 0.6j]], dtype=dtype
    )
    inputs = jittorb.convert_to_tensor(data)
    real_dtype = "float32" if dtype == "complex64" else "float64"
    project = (
        (lambda value: jittorb.cast(value, real_dtype))
        if operation == "cast"
        else getattr(jittorb, operation)
    )
    expected = data.imag if operation == "imag" else data.real
    values = jittorb.vmap(project, native=True)(inputs)
    assert jittorb.dtype(values) == real_dtype
    np.testing.assert_array_equal(jittorb.numpy(values), expected)
    values, gradients = jittorb.vvag(
        lambda value: jittorb.sum(project(value)), native=True
    )(inputs)
    assert jittorb.dtype(values) == real_dtype
    assert jittorb.dtype(gradients) == dtype
    np.testing.assert_allclose(jittorb.numpy(values), expected.sum(axis=1), atol=1e-6)
    np.testing.assert_array_equal(
        jittorb.numpy(gradients), np.full_like(data, 1j if operation == "imag" else 1)
    )


@pytest.mark.parametrize("shared_argument", [False, True], ids=["closure", "argument"])
def test_native_nested_outer_only_output_and_gradient(
    jittorb, jittor_device, shared_argument
):
    inputs = jittorb.convert_to_tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    shared = jittorb.convert_to_tensor(np.arange(8, dtype=np.float32).reshape(2, 4))
    calls = []

    def outer(rows, weight):
        def inner(row, unbatched=weight):
            calls.append(tuple(row.shape))
            return {"mapped": row + 1, "shared": unbatched}

        arguments = (rows, weight) if shared_argument else (rows,)
        return jittorb.vmap(inner, native=True)(*arguments)

    mapped = jittorb.vmap(outer, (0, 1), native=True)
    result = mapped(inputs, shared)
    assert calls == [(4,)]
    assert not is_native_vmap_active()
    gradient = jittorb.grad(
        lambda weight: jittorb.sum(mapped(inputs, weight)["shared"] ** 2)
    )(shared)
    for tensor in (result["mapped"], result["shared"], gradient):
        tensor.sync()
        assert jittorb.device(tensor) == (
            "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
        )
    expected = np.repeat(np.arange(8, dtype=np.float32).reshape(2, 1, 4), 3, axis=1)
    np.testing.assert_array_equal(jittorb.numpy(result["shared"]), expected)
    np.testing.assert_array_equal(
        jittorb.numpy(result["mapped"]), np.arange(24).reshape(2, 3, 4) + 1
    )
    np.testing.assert_allclose(
        jittorb.numpy(gradient), 6 * np.arange(8).reshape(2, 4), atol=1e-6
    )


def test_native_nested_shared_output_retaining_current_level(jittorb):
    inputs = jittorb.convert_to_tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    weights = np.arange(8, dtype=np.float32).reshape(2, 4)
    shared = jittorb.convert_to_tensor(weights)

    def outer(rows, weight):
        return jittorb.vmap(lambda row: row * 0 + weight, native=True)(rows)

    mapped = jittorb.vmap(outer, (0, 1), native=True)
    values = mapped(inputs, shared)
    np.testing.assert_array_equal(
        jittorb.numpy(values), np.broadcast_to(weights[:, None, :], (2, 3, 4))
    )
    gradient = jittorb.grad(lambda weight: jittorb.sum(mapped(inputs, weight)))(shared)
    np.testing.assert_array_equal(jittorb.numpy(gradient), np.full_like(weights, 3))


def test_native_vmap_plain_shared_output_and_gradient(jittorb):
    inputs = jittorb.convert_to_tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
    weights = np.arange(4, dtype=np.float32)
    shared = jittorb.convert_to_tensor(weights)
    mapped = jittorb.vmap(lambda row, weight: weight, native=True)
    values = mapped(inputs, shared)
    np.testing.assert_array_equal(
        jittorb.numpy(values), np.broadcast_to(weights, (3, 4))
    )
    gradient = jittorb.grad(lambda weight: jittorb.sum(mapped(inputs, weight)))(shared)
    np.testing.assert_array_equal(jittorb.numpy(gradient), np.full_like(weights, 3))


def test_native_vmap_and_vvag_compose_with_outer_grad(jittorb):
    data = np.asarray([[0.4, -0.7], [0.2, 0.3]], np.float32)
    x = jittorb.convert_to_tensor(data)
    mapped = jittorb.vmap(lambda row: jittorb.sum(row**3), native=True)
    gradient = jittorb.grad(lambda value: jittorb.sum(mapped(value)))(x)
    np.testing.assert_allclose(jittorb.numpy(gradient), 3 * data**2, atol=1e-6)
    vvag = jittorb.vvag(lambda row: jittorb.sum(row**3), native=True)
    second = jittorb.grad(lambda value: jittorb.sum(vvag(value)[1]))(x)
    np.testing.assert_allclose(jittorb.numpy(second), 6 * data, atol=1e-6)


@pytest.mark.parametrize("operation", ["jvp", "vjp"])
def test_native_vmap_of_jvp_and_vjp(jittorb, operation):
    data = np.asarray([[0.4, -0.7], [0.2, 0.3]], np.float32)
    direction = np.asarray([[0.5, 0.2], [-0.4, 0.6]], np.float32)
    calls = []

    def function(x, tangent):
        calls.append(tuple(x.shape))
        return getattr(jittorb, operation)(lambda value: value**3, x, tangent)

    values, derivatives = jittorb.vmap(function, (0, 1), native=True)(
        jittorb.convert_to_tensor(data), jittorb.convert_to_tensor(direction)
    )
    assert calls == [(2,)]
    np.testing.assert_allclose(jittorb.numpy(values), data**3, atol=1e-6)
    np.testing.assert_allclose(
        jittorb.numpy(derivatives), 3 * data**2 * direction, atol=1e-6
    )


def test_native_vmap_real_inv_and_qr(jittorb):
    data = np.asarray([[[2.0, 0.3], [0.4, 1.5]], [[1.8, -0.2], [0.1, 2.4]]], np.float32)
    inputs = jittorb.convert_to_tensor(data)

    def factorize(matrix):
        q, r = jittorb.qr(matrix)
        return jittorb.inv(matrix), q, r

    inverses, q, r = jittorb.vmap(factorize, native=True)(inputs)
    np.testing.assert_allclose(jittorb.numpy(inverses), np.linalg.inv(data), atol=2e-6)
    q_numpy, r_numpy = jittorb.numpy(q), jittorb.numpy(r)
    np.testing.assert_allclose(q_numpy @ r_numpy, data, atol=2e-6)
    np.testing.assert_allclose(
        q_numpy.transpose(0, 2, 1) @ q_numpy,
        np.broadcast_to(np.eye(2), data.shape),
        atol=2e-6,
    )


@pytest.mark.parametrize("native", [False, True], ids=["loop", "native"])
@pytest.mark.parametrize("indices", [(), (0, 0), (0, -1), 1, -2, "0", (0, "1")])
def test_vmap_invalid_argnums_fail_before_function(jittorb, indices, native):
    x = jittorb.convert_to_tensor(np.asarray([[0.2]], np.float32))

    def unexpected(*args):
        pytest.fail("invalid vectorized_argnums must fail before function execution")

    with pytest.raises((TypeError, ValueError), match="vectorized_argnums"):
        jittorb.vmap(unexpected, indices, native=native)(x)


@pytest.mark.parametrize("native", [False, True], ids=["loop", "native"])
@pytest.mark.parametrize(
    "make_indices",
    [
        pytest.param(lambda: range(1), id="range-positive"),
        pytest.param(lambda: range(-2, -1), id="range-negative"),
        pytest.param(lambda: (np.int64(0),), id="numpy-tuple"),
        pytest.param(lambda: np.asarray([0], np.int32), id="numpy-array-int32"),
        pytest.param(lambda: np.asarray([-2], np.int64), id="numpy-array-int64"),
        pytest.param(lambda: (index for index in (0,)), id="generator"),
        pytest.param(lambda: iter((-2,)), id="iterator"),
    ],
)
def test_vmap_preserves_integer_iterable_argnums(
    jittorb, jittor_device, make_indices, native
):
    data = np.asarray([[0.2, -0.3], [0.4, 0.1], [-0.6, 0.8]], np.float32)
    shared = np.asarray([0.7, -0.2], np.float32)
    calls = []

    def function(x, offset):
        calls.append((tuple(x.shape), tuple(offset.shape)))
        return x * x + offset

    mapped = jittorb.vmap(function, make_indices(), native=native)
    # One-shot iterables are consumed once when constructing the wrapper.
    for shift in (0.0, 0.1):
        calls.clear()
        current = data + shift
        result = mapped(
            jittorb.convert_to_tensor(current), jittorb.convert_to_tensor(shared)
        )
        assert calls == [((2,), (2,))] * (1 if native else len(data))
        assert tuple(result.shape) == data.shape and jittorb.dtype(result) == "float32"
        result.sync()
        assert jittorb.device(result) == (
            "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
        )
        np.testing.assert_allclose(
            jittorb.numpy(result), current * current + shared, atol=1e-6
        )


@pytest.mark.parametrize("native", [False, True], ids=["loop", "native"])
@pytest.mark.parametrize(
    "indices,error",
    [
        pytest.param("0", TypeError, id="str"),
        pytest.param(bytes([0]), TypeError, id="bytes"),
        pytest.param(bytearray([0]), TypeError, id="bytearray"),
        pytest.param([0.0], ValueError, id="float"),
        pytest.param([np.float64(0)], ValueError, id="numpy-float"),
    ],
)
def test_vmap_text_and_noninteger_argnums_fail_before_function(
    jittorb, indices, error, native
):
    def unexpected(*args):
        pytest.fail("invalid vectorized_argnums must fail before function execution")

    with pytest.raises(error, match="vectorized_argnums"):
        jittorb.vmap(unexpected, indices, native=native)


@pytest.mark.parametrize(
    "case", ["scalar", "empty", "nontensor", "mismatch", "emptytree"]
)
@pytest.mark.parametrize("native", [False, True], ids=["loop", "native"])
def test_vmap_invalid_mapped_inputs_fail_before_function(jittorb, case, native):
    mapped = {
        "scalar": np.asarray(0.3, np.float32),
        "empty": np.empty((0, 2), np.float32),
        "nontensor": np.asarray([0.3], np.float32),
        "mismatch": np.asarray([0.3], np.float32),
        "emptytree": np.asarray([0.3], np.float32),
    }
    x = jittorb.convert_to_tensor(mapped[case])
    if case == "nontensor":
        x = {"tensor": x, "static": 3}
    elif case == "mismatch":
        x = (x, jittorb.convert_to_tensor(np.asarray([0.3, 0.4], np.float32)))
    elif case == "emptytree":
        x = {"empty": [], "none": None}

    def unexpected(*args):
        pytest.fail("invalid mapped inputs must fail before function execution")

    with pytest.raises((TypeError, ValueError), match="vmap"):
        jittorb.vmap(unexpected, native=native)(x)


@pytest.mark.parametrize("native", [False, True], ids=["loop", "native"])
def test_vmap_mismatched_arguments_fail_before_any_sample(jittorb, native):
    inputs = jittorb.convert_to_tensor(np.zeros((2, 3), dtype=np.float32))
    other = jittorb.convert_to_tensor(np.zeros((1, 3), dtype=np.float32))
    calls = []

    def function(x, y):
        calls.append(tuple(x.shape))
        return x + y

    with pytest.raises(ValueError, match="batch sizes must match"):
        jittorb.vmap(function, (0, 1), native=native)(inputs, other)
    assert calls == []


@pytest.mark.parametrize("native", [False, True], ids=["loop", "native"])
def test_vmap_negative_argnums_map_pytrees_and_vvag(jittorb, native):
    data = np.asarray([[0.4, -0.7], [0.2, 0.3]], dtype=np.float32)
    x = jittorb.convert_to_tensor(data)
    params = OrderedDict([("first", x), ("second", [x]), ("none", None)])
    calls = []

    def loss(tree, shared, *, scale):
        calls.append(tuple(tree["first"].shape))
        value = jittorb.sum(tree["first"] ** 2)
        value += 3 * jittorb.sum(tree["second"][0] ** 2)
        return scale * value + 2 * jittorb.sum(shared**2)

    values, (gradient, shared_gradient) = jittorb.vvag(
        loss, argnums=(-2, -1), vectorized_argnums=-2, native=native
    )(params, x, scale=0.5)
    assert calls == [(2,)] * (1 if native else 2)
    assert isinstance(gradient, OrderedDict)
    assert gradient["none"] is None
    np.testing.assert_allclose(
        jittorb.numpy(values),
        2 * np.sum(data**2, axis=1) + 2 * np.sum(data**2),
        atol=1e-6,
    )
    np.testing.assert_allclose(jittorb.numpy(gradient["first"]), data, atol=1e-6)
    np.testing.assert_allclose(
        jittorb.numpy(gradient["second"][0]), 3 * data, atol=1e-6
    )
    np.testing.assert_allclose(jittorb.numpy(shared_gradient), 8 * data, atol=1e-6)


def test_loop_vmap_failure_does_not_retry_completed_samples(jittorb):
    data = np.asarray([[0.2], [0.3], [0.4]], np.float32)
    inputs = jittorb.convert_to_tensor(data)
    calls = []

    def function(x):
        calls.append(tuple(x.shape))
        if len(calls) == 2:
            raise RuntimeError("requested second-sample failure")
        return x**2

    with pytest.raises(RuntimeError, match="second-sample failure"):
        jittorb.vmap(function, native=False)(inputs)
    assert calls == [(1,), (1,)]


def test_native_vmap_unsupported_operator_never_retries(jittorb):
    calls = []

    def unsupported(x):
        calls.append(tuple(x.shape))
        # clone has no BatchedVar rule. A loop retry would repeat side effects.
        return x.clone()

    x = jittorb.convert_to_tensor(np.asarray([[0.2], [0.3]], np.float32))
    with pytest.raises(NotImplementedError, match="clone"):
        jittorb.vmap(unsupported, native=True)(x)
    assert calls == [(1,)]
    assert not is_native_vmap_active()


@pytest.mark.parametrize("operation", ["add", "subtract", "multiply", "divide"])
def test_native_vmap_scalar_left_values_gradients_and_single_trace(jittorb, operation):
    calls = []
    apply = {
        "add": lambda value: 3 + value,
        "subtract": lambda value: 3 - value,
        "multiply": lambda value: 3 * value,
        "divide": lambda value: 3 / value,
    }[operation]

    def function(x):
        calls.append(tuple(x.shape))
        return apply(jittorb.sum(x))

    data = np.asarray([[0.2], [0.3]], np.float32)
    x = jittorb.convert_to_tensor(data)
    values, gradients = jittorb.vvag(function, native=True)(x)
    assert calls == [(1,)]
    assert not is_native_vmap_active()
    expected_gradient = {
        "add": np.ones_like(data),
        "subtract": -np.ones_like(data),
        "multiply": np.full_like(data, 3),
        "divide": -3 / data**2,
    }[operation]
    np.testing.assert_allclose(jittorb.numpy(values), apply(data[:, 0]), rtol=2e-6)
    np.testing.assert_allclose(jittorb.numpy(gradients), expected_gradient, rtol=2e-6)


def test_native_vmap_invalid_output_never_retries(jittorb):
    calls = []

    def unsupported(x):
        calls.append(tuple(x.shape))
        return {"tensor": x, "label": "unsupported"}

    x = jittorb.convert_to_tensor(np.asarray([[0.2], [0.3]], np.float32))
    with pytest.raises(TypeError, match="output pytrees require tensor leaves"):
        jittorb.vmap(unsupported, native=True)(x)
    assert calls == [(1,)]


def test_native_vvag_keeps_real_scalar_loss_validation(jittorb):
    x = jittorb.convert_to_tensor(np.asarray([[0.2], [0.3]], np.float32))
    with pytest.raises(ValueError, match="real scalar"):
        jittorb.vvag(lambda value: value, native=True)(x)
    with pytest.raises(TypeError, match="real scalar"):
        jittorb.vvag(lambda value: jittorb.cast(value[0], "complex64"), native=True)(x)


@pytest.mark.parametrize("native_generator", [False, True], ids=["numpy", "native"])
@pytest.mark.parametrize("operation", ["randu", "randn", "randc"])
def test_native_vmap_stateful_random_replays(jittorb, native_generator, operation):
    generator = jittorb.set_random_state(17, get_only=True, native=native_generator)

    def state():
        return (
            generator.get_state()
            if native_generator
            else copy.deepcopy(generator.bit_generator.state)
        )

    calls = []

    def draw(x):
        calls.append(tuple(x.shape))
        if operation == "randc":
            return jittorb.stateful_randc(generator, 17, (8,))
        return getattr(jittorb, "stateful_" + operation)(generator, (8,))

    before = state()
    inputs = jittorb.zeros((3, 1), dtype="float32")
    mapped = jittorb.vmap(draw, native=True)
    first = mapped(inputs)
    assert calls == [(1,)]
    after = state()
    assert after != before
    assert not is_native_vmap_active()
    if native_generator:
        generator.set_state(before)
    else:
        generator.bit_generator.state = before
    replay = mapped(inputs)
    assert state() == after
    data = jittorb.numpy(first)
    assert data.shape == (3, 8)
    assert not np.array_equal(data[0], data[1])
    np.testing.assert_array_equal(jittorb.numpy(replay), data)


@pytest.mark.parametrize("native", [False, True])
def test_native_vmap_choice_nested_values_and_probabilities(jittorb, native):
    generator = jittorb.set_random_state(7, get_only=True, native=native)
    values = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    weights = jittorb.convert_to_tensor(np.eye(3, dtype=np.float64))

    def outer(candidates):
        def inner(p):
            return jittorb.stateful_randc(generator, candidates, (2, 1), p=p)

        return jittorb.vmap(inner, native=True)(weights)

    mapped = jittorb.vmap(outer, native=True)
    inputs = jittorb.convert_to_tensor(values)
    expected = np.broadcast_to(values[:, :, None, None, :], (2, 3, 2, 1, 2))
    np.testing.assert_array_equal(jittorb.numpy(mapped(inputs)), expected)
    gradient = jittorb.grad(lambda x: jittorb.sum(mapped(x)))(inputs)
    np.testing.assert_array_equal(jittorb.numpy(gradient), np.full_like(values, 2))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("bad", [[0, 0], [1, -1], [np.nan, 1], [1, np.inf]])
def test_native_vmap_choice_validates_every_row_before_draw(jittorb, native, bad):
    generator = jittorb.set_random_state(4, get_only=True, native=native)
    reference = jittorb.set_random_state(4, get_only=True, native=native)
    weights = jittorb.convert_to_tensor(np.array([[0, 1], bad], dtype=np.float64))
    with pytest.raises(ValueError, match="probabilities"):
        jittorb.vmap(
            lambda p: jittorb.stateful_randc(generator, 2, (5,), p=p), native=True
        )(weights)
    np.testing.assert_array_equal(
        jittorb.numpy(jittorb.stateful_randu(generator, (8,))),
        jittorb.numpy(jittorb.stateful_randu(reference, (8,))),
    )


@pytest.mark.parametrize("method", ["randn", "random_uniform"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("seed", [None, 0])
def test_native_vmap_nested_random_shape(jittorb, method, dtype, seed):
    sampler = getattr(jittorb, method)
    inputs = jittorb.zeros((2, 3, 1), dtype="float32")
    inner = jittorb.vmap(lambda _: sampler((5,), dtype=dtype, seed=seed), native=True)
    result = jittorb.vmap(inner, native=True)(inputs)
    assert jittorb.dtype(result) == dtype
    data = jittorb.numpy(result)
    assert data.shape == (2, 3, 5)
    assert not np.array_equal(data[0], data[1])
    assert not np.array_equal(data[:, 0], data[:, 1])
    if seed is not None:
        expected = sampler(data.shape, dtype=dtype, seed=seed)
        np.testing.assert_array_equal(data, jittorb.numpy(expected))


@pytest.mark.parametrize("mapped", [0, 1, (0, 1)])
def test_native_vmap_probability_sample_status(jittorb, mapped):
    p = np.array([[0.25, 0.75], [0.5, 0.5]], np.float32)
    status = np.array([[0.1, 0.4, 0.7, 0.9], [0.8, 0.3, 0.6, 0.2]], np.float32)
    if mapped == 0:
        status = status[0]
    elif mapped == 1:
        p = p[0]
    result = jittorb.vmap(
        lambda weights, u: jittorb.probability_sample(4, weights, status=u),
        mapped,
        native=True,
    )(jittorb.convert_to_tensor(p), jittorb.convert_to_tensor(status))
    np.testing.assert_array_equal(jittorb.numpy(result), status < p[..., 1:])


def test_native_vmap_probability_sample_two_column_status(jittorb):
    weights = jittorb.ones((8192,), dtype="float32")
    status = jittorb.convert_to_tensor(
        np.array(
            [
                [[0.125, 0.25], [0.875, 0.75]],
                [[0.625, 0.75], [0.375, 0.25]],
            ],
            np.float32,
        )
    )

    def sample(u):
        return jittorb.probability_sample(2, weights, status=u)

    expected = jittorb.vmap(sample, native=False)(status)
    actual = jittorb.vmap(sample, native=True)(status)
    np.testing.assert_array_equal(jittorb.numpy(actual), jittorb.numpy(expected))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_vmap_probability_sample_generated_status(jittorb, native, dtype):
    generator = jittorb.set_random_state(8, native=native)
    reference = jittorb.set_random_state(8, get_only=True, native=native)
    weights = jittorb.convert_to_tensor([[1, 3], [3, 1]], dtype=dtype)
    actual = jittorb.vmap(lambda p: jittorb.probability_sample(16, p), native=True)(
        weights
    )
    status = jittorb.stateful_randu(reference, (2, 16), dtype=dtype)
    expected = jittorb.numpy(status) < np.array([[0.75], [0.25]])
    np.testing.assert_array_equal(jittorb.numpy(actual), expected)
    np.testing.assert_array_equal(
        jittorb.numpy(jittorb.stateful_randu(generator, (4,))),
        jittorb.numpy(jittorb.stateful_randu(reference, (4,))),
    )


def _assert_native_results(backend, results, device):
    # Check residency before any NumPy fetch, including aliased aux outputs.
    for tensor, expected in results:
        tensor.sync(device_sync=True, weak_sync=False)
        assert tuple(tensor.shape) == expected.shape
        assert backend.dtype(tensor) == str(expected.dtype)
    for tensor, _ in results:
        assert tensor.location() == ("device" if device in ("cuda", "acl") else "cpu")
        assert backend.device(tensor) == (
            "gpu:0" if device in ("cuda", "acl") else "cpu"
        )
    for tensor, expected in results:
        actual = backend.numpy(tensor)
        assert np.all(np.isfinite(actual))
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("transform", ["grad", "value_and_grad"])
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_native_vmap_of_ad_preserves_aliases_kwargs_and_aux(
    jittorb, jittor_device, transform, dtype
):
    data = np.asarray([[0.4, -0.7], [0.2, 0.3]], dtype=dtype)
    if dtype == "complex64":
        data += np.asarray([[0.1j, -0.2j], [0.3j, 0.1j]], dtype=dtype)
    x = jittorb.convert_to_tensor(data).stop_grad()
    params = OrderedDict([("a", x), ("b", [x]), ("empty", None)])
    calls = []

    def norm(value):
        return jittorb.sum(jittorb.real(value * jittorb.conj(value)))

    def loss(tree, shared, *, captured):
        calls.append(tuple(tree["a"].shape))
        value = norm(tree["a"]) + 3 * norm(tree["b"][0])
        value += 2 * norm(shared) + 5 * norm(captured)
        return value, {"sample": tree["a"], "empty": None}

    inner = getattr(jittorb, transform)(loss, argnums=(-1, 0), has_aux=True)
    result = jittorb.vmap(inner, native=True)(params, x, captured=x)
    if transform == "grad":
        (shared_gradient, tree_gradient), (aux,) = result
        values = None
    else:
        (values, aux), (shared_gradient, tree_gradient) = result
    assert calls == [(2,)]
    assert x.is_stop_grad()
    assert not is_native_vmap_active()
    assert isinstance(tree_gradient, OrderedDict)
    assert tree_gradient["empty"] is None and aux["empty"] is None
    # Inner grad returns each sample's shared gradient; unlike vvag this must
    # not sum over samples. Positional/leaf clones exclude the keyword alias.
    results = [
        (tree_gradient["a"], 2 * data),
        (tree_gradient["b"][0], 6 * data),
        (shared_gradient, np.broadcast_to(4 * data, (2, 2, 2))),
        (aux["sample"], data),
    ]
    if values is not None:
        expected_values = 4 * np.sum(np.abs(data) ** 2, axis=1)
        expected_values += 7 * np.sum(np.abs(data) ** 2)
        results.append((values, expected_values))
    _assert_native_results(jittorb, results, jittor_device)


def test_native_nested_ad_keeps_levels_and_second_derivative(jittorb, jittor_device):
    data = (np.arange(24, dtype=np.float32).reshape(2, 3, 4) + 1) / 16
    x = jittorb.convert_to_tensor(data)
    calls = []

    def loss(row):
        calls.append(tuple(row.shape))
        return jittorb.sum(row**3)

    mapped = jittorb.vmap(jittorb.vmap(jittorb.grad(loss), native=True), native=True)
    gradients = mapped(x)
    assert calls == [(4,)]
    calls.clear()
    second = jittorb.grad(lambda values: jittorb.sum(mapped(values)))(x)
    assert calls == [(4,)]
    assert not is_native_vmap_active()
    _assert_native_results(
        jittorb, [(gradients, 3 * data**2), (second, 6 * data)], jittor_device
    )


def test_native_vmap_of_vvag_and_shared_constant_derivatives(jittorb, jittor_device):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 8
    weights = np.asarray([0.2, -0.3, 0.5, 0.7], np.float32)
    x = jittorb.convert_to_tensor(data)
    shared = jittorb.convert_to_tensor(weights)
    calls = []

    def loss(row, weight):
        calls.append(tuple(row.shape))
        return jittorb.sum(row + weight)

    vvag = jittorb.vvag(loss, argnums=(0, 1), native=True)
    values, (mapped_gradient, shared_gradient) = jittorb.vmap(vvag, native=True)(
        x, shared
    )
    assert calls == [(4,)]
    _assert_native_results(
        jittorb,
        [
            (values, (data + weights).sum(axis=-1)),
            (mapped_gradient, np.ones_like(data)),
            (shared_gradient, np.full((2, 4), 3, dtype=np.float32)),
        ],
        jittor_device,
    )


def test_native_nested_grad_with_outer_mapped_inner_shared_target(
    jittorb, jittor_device
):
    data = (np.arange(24, dtype=np.float32).reshape(2, 3, 4) + 1) / 8
    weights = (np.arange(8, dtype=np.float32).reshape(2, 4) - 3) / 4
    x = jittorb.convert_to_tensor(data)
    shared = jittorb.convert_to_tensor(weights).stop_grad()

    def outer(rows, weight):
        inner_ad = jittorb.value_and_grad(
            lambda row, inner_weight: jittorb.sum(row * inner_weight), argnums=(0, 1)
        )
        return jittorb.vmap(inner_ad, native=True)(rows, weight)

    values, (mapped_gradient, shared_gradient) = jittorb.vmap(
        outer, (0, 1), native=True
    )(x, shared)
    assert shared.is_stop_grad()
    _assert_native_results(
        jittorb,
        [
            (values, (data * weights[:, None, :]).sum(axis=-1)),
            (mapped_gradient, np.broadcast_to(weights[:, None, :], data.shape)),
            (shared_gradient, data),
        ],
        jittor_device,
    )


def test_native_vmap_of_grad_shared_only_and_unused_targets(jittorb, jittor_device):
    data = np.arange(12, dtype=np.float32).reshape(3, 4) / 8
    weights = np.asarray([0.2, -0.3, 0.5, 0.7], np.float32)
    x = jittorb.convert_to_tensor(data)
    shared = jittorb.convert_to_tensor(weights).stop_grad()

    def loss(row, weight):
        return jittorb.sum(weight**2)

    values, (unused_gradient, shared_gradient) = jittorb.vmap(
        jittorb.value_and_grad(loss, argnums=(0, 1)), native=True
    )(x, shared)
    assert shared.is_stop_grad()
    _assert_native_results(
        jittorb,
        [
            (values, np.full(3, np.sum(weights**2), dtype=np.float32)),
            (unused_gradient, np.zeros_like(data)),
            (shared_gradient, np.broadcast_to(2 * weights, (3, 4))),
        ],
        jittor_device,
    )


def test_native_ad_exception_does_not_retry_or_poison_next_call(jittorb):
    calls = []

    def loss(tree, *, fail):
        leaves, _ = jittorb.tree_flatten(tree)
        calls.append((type(tree), fail))
        if fail:
            raise RuntimeError("requested user failure")
        value = sum(jittorb.sum(leaf**2) for leaf in leaves)
        return value, tree

    mapped = jittorb.vmap(jittorb.value_and_grad(loss, has_aux=True), native=True)
    x = jittorb.convert_to_tensor(np.asarray([[0.2], [0.3]], np.float32)).stop_grad()
    with pytest.raises(RuntimeError, match="requested user failure"):
        mapped({"x": x}, fail=True)
    assert calls == [(dict, True)]
    assert x.is_stop_grad()
    assert not is_native_vmap_active()
    (values, aux), gradient = mapped([x], fail=False)
    assert calls == [(dict, True), (list, False)]
    assert isinstance(aux, list) and isinstance(gradient, list)
    np.testing.assert_allclose(jittorb.numpy(values), [0.04, 0.09], atol=1e-7)
    np.testing.assert_allclose(jittorb.numpy(gradient[0]), [[0.4], [0.6]])
    assert x.is_stop_grad()
    assert not is_native_vmap_active()


@pytest.mark.parametrize("nqubits,depth,batch", [(3, 2, 3), (4, 1, 2)])
def test_native_entangled_circuit_matches_loop(
    jittorb, jittor_device, nqubits, depth, batch
):
    rng = np.random.default_rng(1426 + nqubits)
    data = rng.uniform(-0.8, 0.8, (batch, depth, nqubits, 3)).astype(np.float32)
    weights = rng.uniform(-0.6, 0.6, nqubits).astype(np.float32)
    initial = (
        rng.normal(size=(batch, 2**nqubits)) + 1j * rng.normal(size=(batch, 2**nqubits))
    ).astype(np.complex64)
    initial /= np.linalg.norm(initial, axis=1, keepdims=True)
    scale = np.asarray(0.7, dtype=np.float32)
    params = jittorb.convert_to_tensor(data)
    shared = jittorb.convert_to_tensor(weights)
    state = jittorb.convert_to_tensor(initial)
    factor = jittorb.convert_to_tensor(scale)
    calls = []

    def objective(theta, weight, initial_state, *, factor):
        calls.append(tuple(theta.shape))
        circuit = tc.Circuit(nqubits, inputs=initial_state)
        for layer in range(depth):
            for qubit in range(nqubits):
                circuit.rx(qubit, theta=theta[layer, qubit, 0])
                circuit.ry(qubit, theta=theta[layer, qubit, 1] + weight[qubit])
                circuit.rz(qubit, theta=theta[layer, qubit, 2])
            for qubit in range(nqubits - 1):
                circuit.cnot(qubit, qubit + 1)
            circuit.cnot(nqubits - 1, 0)
        energy = 0.6 * circuit.expectation_ps(z=[0, nqubits - 1], reuse=True)
        energy += 0.4 * circuit.expectation_ps(x=[1], reuse=True)
        energy -= 0.2 * circuit.expectation_ps(y=[0], reuse=True)
        return factor * jittorb.real(energy), {"state": circuit.state()}

    (loop_values, loop_aux), (loop_grad, loop_shared) = jittorb.vvag(
        objective,
        argnums=(0, 1),
        vectorized_argnums=(0, 2),
        has_aux=True,
        native=False,
    )(params, shared, state, factor=factor)
    assert calls == [(depth, nqubits, 3)] * batch

    calls.clear()
    (values, aux), (gradient, shared_gradient) = jittorb.vvag(
        objective,
        argnums=(0, 1),
        vectorized_argnums=(0, 2),
        has_aux=True,
        native=True,
    )(params, shared, state, factor=factor)
    assert calls == [(depth, nqubits, 3)]
    _assert_native_results(
        jittorb,
        [
            (values, jittorb.numpy(loop_values)),
            (aux["state"], jittorb.numpy(loop_aux["state"])),
            (gradient, jittorb.numpy(loop_grad)),
            (shared_gradient, jittorb.numpy(loop_shared)),
        ],
        jittor_device,
    )
