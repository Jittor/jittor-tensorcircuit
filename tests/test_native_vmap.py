"""Native batching: the default with a loop fallback, and strict native=True."""

from collections import OrderedDict, defaultdict, namedtuple
import copy

import numpy as np
import pytest
import tensorcircuit as tc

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
    values = jittorb.vmap(energy, native=True)(inputs)
    assert calls == [(2,)]
    assert jittorb.dtype(values) == "float32"
    values.sync()
    assert jittorb.device(values) == ("gpu:0" if jittor_device == "cuda" else "cpu")
    np.testing.assert_allclose(jittorb.numpy(values), expected, atol=2e-6)
    calls.clear()
    values, gradients = jittorb.vvag(energy, native=True)(inputs)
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


def test_default_batches_natively_and_false_keeps_loop(jittorb):
    data = np.arange(6, dtype=np.float32).reshape(3, 2)
    calls = []

    def function(x):
        calls.append(tuple(x.shape))
        return x**2

    inputs = jittorb.convert_to_tensor(data)
    loop = jittorb.vmap(function, native=False)(inputs)
    assert calls == [(2,)] * 3
    calls.clear()
    default = jittorb.vmap(function)(inputs)
    assert calls == [(2,)]
    np.testing.assert_allclose(jittorb.numpy(default), jittorb.numpy(loop))


def test_default_falls_back_to_loop_once_and_remembers(jittorb):
    data = np.asarray([[0.5], [-1.0], [2.0]], np.float32)
    calls = []

    def function(x):
        calls.append(tuple(x.shape))
        # .item() has no batching rule, so the default must use the loop.
        return x * float(jittorb.numpy(jittorb.sum(x)))

    inputs = jittorb.convert_to_tensor(data)
    mapped = jittorb.vmap(function)
    np.testing.assert_allclose(jittorb.numpy(mapped(inputs)), data * data)
    # One native attempt, then one call per sample.
    assert calls == [(1,)] * 4
    assert not is_native_vmap_active()
    calls.clear()
    np.testing.assert_allclose(jittorb.numpy(mapped(inputs)), data * data)
    assert calls == [(1,)] * 3

    calls.clear()
    values, gradients = jittorb.vvag(lambda x: jittorb.sum(function(x)))(inputs)
    np.testing.assert_allclose(jittorb.numpy(values), data[:, 0] ** 2)
    # d/dx of x * float(x) treats the host value as a constant.
    np.testing.assert_allclose(jittorb.numpy(gradients), data)


def test_default_falls_back_for_stateful_random_without_extra_draw(jittorb):
    generator = jittorb.set_random_state(23, get_only=True)
    reference = jittorb.set_random_state(23, get_only=True)
    inputs = jittorb.convert_to_tensor(np.zeros((3, 2), np.float32))
    result = jittorb.vmap(lambda x: x + jittorb.stateful_randn(generator, (2,)))(
        inputs
    )
    # The rejected native attempt draws nothing; the loop draws per sample.
    expected = np.stack(
        [jittorb.numpy(jittorb.stateful_randn(reference, (2,))) for _ in range(3)]
    )
    np.testing.assert_allclose(jittorb.numpy(result), expected)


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
        assert jittorb.device(tensor) == ("gpu:0" if jittor_device == "cuda" else "cpu")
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
        assert jittorb.device(tensor) == ("gpu:0" if jittor_device == "cuda" else "cpu")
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


@pytest.mark.parametrize("indices", [(), (0, 0), (0, -1), 1, -2, "0"])
def test_native_vmap_invalid_argnums_fail_before_function(jittorb, indices):
    x = jittorb.convert_to_tensor(np.asarray([[0.2]], np.float32))

    def unexpected(*args):
        pytest.fail("invalid vectorized_argnums must fail before function execution")

    with pytest.raises((TypeError, ValueError), match="vectorized_argnums"):
        jittorb.vmap(unexpected, indices, native=True)(x)


@pytest.mark.parametrize(
    "case", ["scalar", "empty", "nontensor", "mismatch", "emptytree"]
)
def test_native_vmap_invalid_mapped_inputs_fail_before_function(jittorb, case):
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

    with pytest.raises((TypeError, ValueError), match="native vmap"):
        jittorb.vmap(unexpected, native=True)(x)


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
def test_native_vmap_rejects_stateful_random_without_advancing_state(
    jittorb, native_generator, operation
):
    generator = jittorb.set_random_state(17, get_only=True, native=native_generator)

    def state():
        return (
            generator.get_state()
            if native_generator
            else copy.deepcopy(generator.bit_generator.state)
        )

    def draw():
        if operation == "randc":
            return jittorb.stateful_randc(generator, 3, (2,))
        return getattr(jittorb, "stateful_" + operation)(generator, (2,))

    calls = []

    def unsupported(x):
        calls.append(tuple(x.shape))
        return x + draw()

    before = state()
    inputs = jittorb.convert_to_tensor(np.asarray([[0.2], [0.3]], np.float32))
    with pytest.raises(NotImplementedError, match="native vmap"):
        jittorb.vmap(unsupported, native=True)(inputs)
    assert calls == [(1,)]
    assert state() == before
    assert not is_native_vmap_active()
    # The failure must also restore context, so normal eager RNG remains usable.
    draw().sync()
    assert state() != before
