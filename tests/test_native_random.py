"""Explicit native Generator contracts, with no host-sampled fallback."""

import warnings

import jittor as jt
import numpy as np
import pytest
import tensorcircuit as tc


def _generator(backend, seed=17):
    return backend.set_random_state(seed, get_only=True, native=True)


def test_native_generator_opt_in_identity_and_device(jittorb, jittor_device):
    default = jittorb.set_random_state(11)
    assert isinstance(default, np.random.Generator)
    generator = _generator(jittorb)
    assert jittorb.g is default
    assert isinstance(generator, jt.core.Generator)
    assert jittorb.get_random_state(generator) is generator
    assert jittorb.random_split(generator) == (generator, generator)
    assert jittorb.set_random_state(generator) is generator
    expected = (
        "cpu" if jittor_device == "cpu" else f"cuda:{max(int(jt.flags.device_id), 0)}"
    )
    assert generator.device == expected
    assert generator.initial_seed() == 17


def test_native_generator_warning_contract(jittorb, jittor_device):
    if jittor_device == "cuda":
        with pytest.warns(RuntimeWarning, match="float64.*nonzero state.*NumPy"):
            _generator(jittorb)
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _generator(jittorb)
        assert not any(issubclass(item.category, RuntimeWarning) for item in caught)


def test_native_state_advances_before_fetch_and_replays_mixed_draws(jittorb):
    generator = _generator(jittorb)

    def draw():
        return [
            sampler(generator, (size,), dtype=dtype)
            for dtype in ("float32", "float64")
            for sampler, size in (
                (jittorb.stateful_randu, 17),
                (jittorb.stateful_randn, 33),
                (jittorb.stateful_randu, 32),
                (jittorb.stateful_randn, 1),
            )
        ]

    initial = generator.get_state()
    first = draw()
    saved = generator.get_state()
    assert saved != initial
    second = draw()
    final = generator.get_state()
    assert final != saved
    # No output has been fetched. Restore while result expressions are lazy:
    # the adapter has already executed their RNG primitives in call order.
    generator.set_state(saved)
    replay = draw()
    assert generator.get_state() == final
    for original, repeated in zip(second, replay):
        np.testing.assert_array_equal(jittorb.numpy(repeated), jittorb.numpy(original))
    generator.set_state(initial)
    initial_replay = draw()
    for original, repeated in zip(first, initial_replay):
        np.testing.assert_array_equal(jittorb.numpy(repeated), jittorb.numpy(original))


def test_native_interleaving_and_implicit_stream_isolation(jittorb):
    attached = jittorb.set_random_state(19, native=True)
    unrelated = _generator(jittorb, 23)
    reference = _generator(jittorb, 19)
    first = jittorb.implicit_randn((31,), dtype="float64")
    expected_first = jittorb.stateful_randn(reference, (31,), dtype="float64")
    saved = attached.get_state()
    jittorb.stateful_randn(unrelated, (29,), dtype="float64")
    jt.rand((19,)).sync()
    assert attached.get_state() == saved
    second = jittorb.implicit_randu((27,), dtype="float32")
    expected_second = jittorb.stateful_randu(reference, (27,), dtype="float32")
    np.testing.assert_array_equal(jittorb.numpy(first), jittorb.numpy(expected_first))
    np.testing.assert_array_equal(jittorb.numpy(second), jittorb.numpy(expected_second))


def test_native_draws_do_not_advance_global_stream(jittorb):
    generator = _generator(jittorb)
    jt.set_global_seed(173)
    first = jt.rand((31,))
    first.sync()
    jittorb.stateful_randn(generator, (29,), dtype="float64")
    jittorb.stateful_randu(generator, (27,), dtype="float32")
    second = jt.rand((33,))
    second.sync()
    jt.set_global_seed(173)
    expected_first = jt.rand((31,))
    expected_first.sync()
    expected_second = jt.rand((33,))
    expected_second.sync()
    np.testing.assert_array_equal(jittorb.numpy(first), jittorb.numpy(expected_first))
    np.testing.assert_array_equal(jittorb.numpy(second), jittorb.numpy(expected_second))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_uniform_endpoints(jittorb, jittor_device, monkeypatch, dtype):
    generator = _generator(jittorb)
    scalar_type = np.dtype(dtype).type
    endpoints = (
        [1, np.nextafter(scalar_type(0), scalar_type(1))]
        if jittor_device == "cuda"
        else [0, np.nextafter(scalar_type(1), scalar_type(0))]
    )
    raw = jt.array(np.asarray(endpoints, dtype=dtype), dtype=dtype)
    with monkeypatch.context() as patch:
        patch.setattr(jt, "random", lambda *args, **kwargs: raw)
        result = jittorb.stateful_randu(generator, (2,), dtype=dtype)
        shifted = jittorb.stateful_randu(generator, (2,), low=1, high=2, dtype=dtype)
    data = jittorb.numpy(result)
    assert np.all((data >= 0) & (data < 1))
    shifted_data = jittorb.numpy(shifted)
    assert np.all((shifted_data >= 1) & (shifted_data < 2))


def test_native_uniform_nonrepresentable_bounds_and_empty_interval(
    jittorb, jittor_device, monkeypatch
):
    generator = _generator(jittorb)
    epsilon = float(np.finfo(np.float32).eps)
    high = 1 + epsilon / 4
    raw_value = (
        np.nextafter(np.float32(0), np.float32(1))
        if jittor_device == "cuda"
        else np.nextafter(np.float32(1), np.float32(0))
    )
    raw = jt.array([raw_value], dtype="float32")
    with monkeypatch.context() as patch:
        patch.setattr(jt, "random", lambda *args, **kwargs: raw)
        result = jittorb.stateful_randu(generator, (1,), low=0.5, high=high)
    # One is the largest float32 strictly below high; a second nextafter
    # would unnecessarily remove that valid value from the support.
    np.testing.assert_array_equal(jittorb.numpy(result), [1])
    saved = generator.get_state()
    for low, high in ((1 + epsilon / 4, 1 + epsilon / 2), (1e40, 2e40)):
        with pytest.raises(ValueError, match="representable"):
            jittorb.stateful_randu(generator, (8,), low=low, high=high)
        assert generator.get_state() == saved


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_uniform_equal_bounds(jittorb, dtype):
    generator = _generator(jittorb)
    saved = generator.get_state()
    result = jittorb.stateful_randu(generator, (8,), low=1.25, high=1.25, dtype=dtype)
    np.testing.assert_array_equal(jittorb.numpy(result), np.full(8, 1.25))
    assert generator.get_state() != saved
    saved = generator.get_state()
    empty = jittorb.stateful_randu(generator, (0,), low=1.25, high=1.25, dtype=dtype)
    assert jittorb.numpy(empty).shape == (0,)
    assert generator.get_state() == saved


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_real_distribution_shape_and_dtype(jittorb, jittor_device, dtype):
    generator = _generator(jittorb, 41)
    normal = jittorb.stateful_randn(
        generator, (65536,), mean=1.5, stddev=0.75, dtype=dtype
    )
    uniform = jittorb.stateful_randu(generator, (65536,), low=-2, high=4, dtype=dtype)
    for result in (normal, uniform):
        result.sync()
        assert jittorb.dtype(result) == dtype
        assert jittorb.device(result).startswith(
            "gpu:" if jittor_device == "cuda" else "cpu"
        )
    normal_data, uniform_data = jittorb.numpy(normal), jittorb.numpy(uniform)
    assert abs(normal_data.mean() - 1.5) < 0.02
    assert abs(normal_data.var() - 0.75**2) < 0.02
    assert abs(uniform_data.mean() - 1) < 0.04
    assert abs(uniform_data.var() - 3) < 0.06
    assert np.all((uniform_data >= -2) & (uniform_data < 4))
    for shape in ((), (0,), (2, 0, 3), (2, 3)):
        for sampler in (jittorb.stateful_randn, jittorb.stateful_randu):
            saved = generator.get_state()
            result = sampler(generator, shape, dtype=dtype)
            assert jittorb.shape_tuple(result) == shape
            assert jittorb.dtype(result) == dtype
            assert jittorb.numpy(result).shape == shape
            if 0 in shape:
                assert generator.get_state() == saved


@pytest.mark.parametrize("dtype", ["int64", "float64", "complex64", "complex128"])
def test_native_choice_shape_dtype_and_zero_weight_support(jittorb, dtype):
    generator = _generator(jittorb, 5)
    candidates = np.array([[2**40, 2**40 + 1], [7, 9], [11, 13]], dtype=dtype)
    values = jittorb.convert_to_tensor(candidates, dtype=dtype)
    for shape in ((), (0,), (2, 0, 3), (2, 3)):
        saved = generator.get_state()
        result = jittorb.stateful_randc(generator, values, shape, p=[0, 4, 0])
        assert jittorb.dtype(result) == dtype
        assert jittorb.shape_tuple(result) == shape + (2,)
        np.testing.assert_array_equal(
            jittorb.numpy(result), np.broadcast_to(candidates[1], shape + (2,))
        )
        if 0 in shape:
            assert generator.get_state() == saved
    # An int64 candidate outside float64's exact integer range stays exact.
    integers = np.array([2**60, 2**60 + 1], dtype=np.int64)
    sampled = jittorb.stateful_randc(generator, integers, (4,), p=[0, 1])
    np.testing.assert_array_equal(jittorb.numpy(sampled), integers[[1, 1, 1, 1]])


def test_native_choice_candidate_gradient(jittorb):
    generator = _generator(jittorb)
    values = jittorb.convert_to_tensor(np.array([0.25, 0.75], dtype=np.float32))
    gradient = jittorb.grad(
        lambda candidates: jittorb.sum(
            jittorb.stateful_randc(generator, candidates, (4,), p=[0, 2])
        )
    )(values)
    np.testing.assert_array_equal(jittorb.numpy(gradient), [0, 4])


def test_native_choice_distribution_large_weights_and_replay(jittorb):
    generator = _generator(jittorb, 59)
    for weights in (None, [1, 2, 7], [2e307, 4e307, 1.4e308]):
        generator.manual_seed(59)
        result = jittorb.stateful_randc(generator, 3, 65536, p=weights)
        # Seed replay remains supported on CUDA; restoring a nonzero f64
        # offset has its own exact, strict-xfail regression below.
        generator.manual_seed(59)
        replay = jittorb.stateful_randc(generator, 3, 65536, p=weights)
        data = jittorb.numpy(result)
        np.testing.assert_array_equal(data, jittorb.numpy(replay))
        frequencies = np.bincount(data, minlength=3) / data.size
        expected = [1 / 3] * 3 if weights is None else [0.1, 0.2, 0.7]
        np.testing.assert_allclose(frequencies, expected, atol=0.01, rtol=0)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("distribution", ["uniform", "normal"])
def test_native_large_nonzero_state_restore(
    jittorb, jittor_device, request, dtype, distribution
):
    if jittor_device == "cuda" and (dtype == "float64" or distribution == "normal"):
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="Jittor CUDA float64/normal large-stream nonzero RNG state restore",
            )
        )
    generator = _generator(jittorb, 59)
    # Pure core reproduction: adapter scans/indexing/lazy output expressions
    # are not involved. Preserve the CPU counterpart as a normal regression.
    warm = jt.random((65536,), dtype, distribution, generator=generator)
    warm.sync()
    saved = generator.get_state()
    first = jt.random((65536,), dtype, distribution, generator=generator)
    first.sync()
    location = "device" if jittor_device == "cuda" else "cpu"
    if first.location() != location or str(first.dtype) != dtype:
        raise RuntimeError("RNG checkpoint probe executed on the wrong device/dtype")
    expected = first.numpy().copy()
    generator.set_state(saved)
    replay = jt.random((65536,), dtype, distribution, generator=generator)
    replay.sync()
    if replay.location() != location or str(replay.dtype) != dtype:
        raise RuntimeError("RNG replay executed on the wrong device/dtype")
    np.testing.assert_array_equal(replay.numpy(), expected)


def test_native_path_never_fetches_or_host_samples(jittorb, monkeypatch, jittor_device):
    generator = _generator(jittorb)
    weights = jt.array([0, 2, 0], dtype="float64")
    values = jt.array([1, 3, 5], dtype="float64")

    def forbidden(*args, **kwargs):
        raise AssertionError("native RNG must not fetch arrays or sample on host")

    with monkeypatch.context() as patch:
        patch.setattr(np.random, "default_rng", forbidden)
        patch.setattr(jt.Var, "numpy", forbidden)
        patch.setattr(jittorb, "numpy", forbidden)
        outputs = (
            jittorb.stateful_randn(generator, (17,), dtype="float64"),
            jittorb.stateful_randu(generator, (), dtype="float64"),
            jittorb.stateful_randc(generator, values, (19,), p=weights),
        )
        for result in outputs:
            result.sync()
            assert jittorb.device(result).startswith(
                "gpu:" if jittor_device == "cuda" else "cpu"
            )
    np.testing.assert_array_equal(jittorb.numpy(outputs[2]), np.full(19, 3))


def test_native_invalid_arguments_do_not_advance_generator(jittorb):
    generator = _generator(jittorb)
    saved = generator.get_state()
    for weights in (
        [-1, 2],
        [0, 0],
        [1, np.inf],
        [1, np.nan],
        [1],
        [[1, 2]],
        [1j, 1],
    ):
        with pytest.raises(ValueError):
            jittorb.stateful_randc(generator, 2, (8,), p=weights)
        assert generator.get_state() == saved
    for candidates in (0, -1, [], np.array(3)):
        with pytest.raises(ValueError):
            jittorb.stateful_randc(generator, candidates, (8,))
        assert generator.get_state() == saved
    for sampler in (jittorb.stateful_randn, jittorb.stateful_randu):
        for dtype in ("int32", "bool", "complex64", "complex128"):
            with pytest.raises(ValueError, match="dtype"):
                sampler(generator, (8,), dtype=dtype)
            assert generator.get_state() == saved
        with pytest.raises(ValueError, match="nonnegative"):
            sampler(generator, (-1,))
        assert generator.get_state() == saved
    with pytest.raises(ValueError, match="stddev"):
        jittorb.stateful_randn(generator, (8,), stddev=-1)
    with pytest.raises(ValueError, match="boundaries"):
        jittorb.stateful_randu(generator, (8,), low=2, high=1)
    assert generator.get_state() == saved


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_nonfinite_device_weights_do_not_advance_generator(
    jittorb, monkeypatch, dtype
):
    generator = _generator(jittorb)
    saved = generator.get_state()

    def forbidden(*args, **kwargs):
        raise AssertionError("weight validation must not fetch arrays to host")

    for bad in (np.nan, np.inf, -np.inf):
        weights = jt.array([1, bad], dtype=dtype)
        with monkeypatch.context() as patch:
            patch.setattr(jt.Var, "numpy", forbidden)
            patch.setattr(jittorb, "numpy", forbidden)
            with pytest.raises(ValueError, match="finite nonnegative"):
                jittorb.stateful_randc(generator, 2, (8,), p=weights)
        assert generator.get_state() == saved


def test_native_generator_device_mismatch_fails_before_sampling(jittorb, jittor_device):
    other_device = "cuda:0" if jittor_device == "cpu" else "cpu"
    generator = jt.core.Generator(other_device).manual_seed(17)
    saved = generator.get_state()
    for sampler in (jittorb.stateful_randn, jittorb.stateful_randu):
        with pytest.raises(ValueError, match="device"):
            sampler(generator, (8,))
        assert generator.get_state() == saved
    with pytest.raises(ValueError, match="device"):
        jittorb.stateful_randc(generator, 2, (8,))
    assert generator.get_state() == saved


@pytest.mark.parametrize("allow_state", [False, True])
def test_native_generator_bell_circuit_sampling(jittorb, jittor_device, allow_state):
    circuit = tc.Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    generator = _generator(jittorb, 17)
    saved = generator.get_state()
    first = circuit.sample(
        batch=8,
        allow_state=allow_state,
        format="sample_bin",
        random_generator=generator,
    )
    advanced = generator.get_state()
    assert advanced != saved
    generator.set_state(saved)
    replay = circuit.sample(
        batch=8,
        allow_state=allow_state,
        format="sample_bin",
        random_generator=generator,
    )
    assert generator.get_state() == advanced
    arrays = []
    for samples in (first, replay):
        samples.sync()
        assert jittorb.device(samples).startswith(
            "gpu:" if jittor_device == "cuda" else "cpu"
        )
        data = jittorb.numpy(samples)
        assert data.shape == (8, 2)
        assert np.all((data == 0) | (data == 1))
        np.testing.assert_array_equal(data[:, 0], data[:, 1])
        arrays.append(data)
    np.testing.assert_array_equal(*arrays)
