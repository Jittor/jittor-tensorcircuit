"""Random API contracts, including generator isolation and distribution moments."""

import copy

import numpy as np
import pytest


@pytest.mark.reference
def test_random_contract_matches_pytorch(jittorb, pytorch_reference):
    inputs = {
        "candidates": np.array(
            [[1.0000000001, 2], [3, 4.0000000001]], dtype=np.float64
        ),
        "integers": np.array([2**40, 2**40 + 1], dtype=np.int64),
    }
    expected, _ = pytorch_reference("random_contract", inputs)
    generator = jittorb.get_random_state(41)
    for dtype in ("float32", "float64"):
        normal = jittorb.numpy(
            jittorb.stateful_randn(
                generator, (65536,), mean=1.5, stddev=0.75, dtype=dtype
            )
        )
        uniform = jittorb.numpy(
            jittorb.stateful_randu(generator, (65536,), low=-2, high=4, dtype=dtype)
        )
        np.testing.assert_allclose(
            [normal.mean(), normal.var(), uniform.mean(), uniform.var()],
            expected[dtype + "_moments"],
            atol=0.06,
            rtol=0,
        )
    normal = jittorb.numpy(jittorb.randn((65536,), dtype="complex64", seed=37))
    uniform = jittorb.numpy(
        jittorb.random_uniform((65536,), (-2, 4), dtype="complex64", seed=37)
    )
    np.testing.assert_allclose(
        [
            normal.real.mean(),
            normal.imag.mean(),
            normal.real.var(),
            normal.imag.var(),
            uniform.real.mean(),
            uniform.imag.mean(),
            uniform.real.var(),
            uniform.imag.var(),
        ],
        expected["complex_moments"],
        atol=0.06,
        rtol=0,
    )
    weights = jittorb.convert_to_tensor(np.array([0, 4], dtype=np.float32))
    for name, values in (
        ("choices", inputs["candidates"]),
        ("integers", inputs["integers"]),
    ):
        actual = jittorb.stateful_randc(generator, values, (2, 3), p=weights)
        assert jittorb.dtype(actual) == str(expected[name].dtype)
        np.testing.assert_array_equal(jittorb.numpy(actual), expected[name])
    parameters = jittorb.convert_to_tensor(np.array([0.25, 0.75], dtype=np.float32))
    gradient = jittorb.grad(
        lambda values: jittorb.sum(
            jittorb.stateful_randc(generator, values, (4,), p=weights)
        )
    )(parameters)
    np.testing.assert_array_equal(jittorb.numpy(gradient), expected["gradient"])


def test_generator_state_identity_replay_and_isolation(jittorb):
    attached = jittorb.set_random_state(11)
    independent = jittorb.get_random_state(23)
    assert jittorb.g is attached
    assert jittorb.set_random_state(independent, get_only=True) is independent
    first, second = jittorb.random_split(independent)
    assert first is second is independent
    saved = copy.deepcopy(independent.bit_generator.state)
    values = jittorb.stateful_randn(first, (64,), dtype="32")
    following = jittorb.stateful_randn(second, (64,), dtype="32")
    assert not np.array_equal(jittorb.numpy(values), jittorb.numpy(following))
    independent.bit_generator.state = saved
    np.testing.assert_array_equal(
        jittorb.numpy(values),
        jittorb.numpy(jittorb.stateful_randn(independent, (64,), dtype="32")),
    )
    np.testing.assert_array_equal(
        jittorb.numpy(jittorb.implicit_randn((64,))),
        jittorb.numpy(jittorb.stateful_randn(jittorb.get_random_state(11), (64,))),
    )


def test_implicit_random_stream_reseeds_and_advances(jittorb):
    def draw():
        return [
            jittorb.numpy(jittorb.implicit_randn((12,), mean=2, stddev=0.4)),
            jittorb.numpy(jittorb.implicit_randu((12,), low=-3, high=2)),
            jittorb.numpy(jittorb.implicit_randc(7, (12,))),
        ]

    jittorb.set_random_state(0)
    first = draw()
    second = draw()
    jittorb.set_random_state(0)
    replay = draw()
    for original, advanced, repeated in zip(first, second, replay):
        np.testing.assert_array_equal(original, repeated)
        assert not np.array_equal(original, advanced)


@pytest.mark.parametrize("method", ["randn", "random_uniform"])
def test_explicit_seed_zero_replays_without_advancing_attached_state(jittorb, method):
    generator = jittorb.set_random_state(17)
    saved = copy.deepcopy(generator.bit_generator.state)
    sampler = getattr(jittorb, method)
    first = sampler((32,), dtype="complex64", seed=0)
    second = sampler((32,), dtype="complex64", seed=0)
    different = sampler((32,), dtype="complex64", seed=1)
    np.testing.assert_array_equal(jittorb.numpy(first), jittorb.numpy(second))
    assert not np.array_equal(jittorb.numpy(first), jittorb.numpy(different))
    assert saved == generator.bit_generator.state


@pytest.mark.parametrize("seed", [None, 0])
def test_random_scalar_empty_shapes_and_dtype(jittorb, seed):
    for method in (jittorb.randn, jittorb.random_uniform):
        for dtype in ("float32", "float64", "complex64", "complex128"):
            for shape in ((), (0,), (2, 0, 3), (2, 3)):
                result = method(shape, dtype=dtype, seed=seed)
                assert jittorb.shape_tuple(result) == shape
                assert jittorb.dtype(result) == dtype
                assert jittorb.numpy(result).shape == shape


@pytest.mark.parametrize("seed", [None, 37])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_complex_random_distribution(jittorb, seed, dtype):
    # PyTorchBackend.randn delegates to torch.randn: E[|z|^2] = 1,
    # with independent N(0, 1/2) real and imaginary components.
    normal = jittorb.numpy(jittorb.randn((65536,), dtype=dtype, seed=seed))
    for component in (normal.real, normal.imag):
        assert abs(component.mean()) < 0.02
        assert abs(component.var() - 0.5) < 0.02
    assert abs(np.mean(normal.real * normal.imag)) < 0.02
    uniform = jittorb.numpy(
        jittorb.random_uniform((65536,), (-2, 4), dtype=dtype, seed=seed)
    )
    for component in (uniform.real, uniform.imag):
        assert np.all(component >= -2)
        assert np.all(component <= 4)
        assert abs(component.mean() - 1) < 0.04
        assert abs(component.var() - 3) < 0.06


def test_stateful_real_random_distribution_shapes_and_dtype(jittorb):
    generator = jittorb.get_random_state(41)
    for dtype in ("32", "64"):
        normal = jittorb.stateful_randn(
            generator, (65536,), mean=1.5, stddev=0.75, dtype=dtype
        )
        uniform = jittorb.stateful_randu(
            generator, (65536,), low=-2, high=4, dtype=dtype
        )
        assert jittorb.dtype(normal) == f"float{dtype}"
        assert jittorb.dtype(uniform) == f"float{dtype}"
        normal_data, uniform_data = jittorb.numpy(normal), jittorb.numpy(uniform)
        assert abs(normal_data.mean() - 1.5) < 0.02
        assert abs(normal_data.var() - 0.75**2) < 0.02
        assert abs(uniform_data.mean() - 1) < 0.04
        assert abs(uniform_data.var() - 3) < 0.06
        assert np.all((uniform_data >= -2) & (uniform_data < 4))
        for shape in ((), (0,), (2, 0, 3), (2, 3)):
            for sampler in (jittorb.stateful_randn, jittorb.stateful_randu):
                result = sampler(generator, shape, dtype=dtype)
                assert jittorb.shape_tuple(result) == shape
                assert jittorb.dtype(result) == f"float{dtype}"


def test_random_choice_weights_shape_dtype_and_candidate_gradient(jittorb):
    generator = jittorb.get_random_state(5)
    # int64 candidates must not be rounded or narrowed when sampled.
    choices = np.array([2**40, 2**40 + 1], dtype=np.int64)
    for shape in ((), (0,), (2, 0, 3), (2, 3)):
        result = jittorb.stateful_randc(generator, choices, shape, p=[0, 4])
        assert jittorb.shape_tuple(result) == shape
        assert jittorb.dtype(result) == "int64"
        np.testing.assert_array_equal(jittorb.numpy(result), np.full(shape, 2**40 + 1))
    integer_choices = jittorb.stateful_randc(generator, 4, (32,))
    assert jittorb.dtype(integer_choices) == "int64"
    assert np.all(
        (jittorb.numpy(integer_choices) >= 0) & (jittorb.numpy(integer_choices) < 4)
    )

    for dtype in ("float64", "complex64", "complex128"):
        candidates = jittorb.convert_to_tensor(
            np.array([[1.0000000001, 2], [3, 4.0000000001]], dtype=dtype), dtype=dtype
        )
        result = jittorb.stateful_randc(generator, candidates, (2, 3), p=[0, 2])
        assert jittorb.dtype(result) == dtype
        assert jittorb.shape_tuple(result) == (2, 3, 2)
        np.testing.assert_array_equal(
            jittorb.numpy(result),
            np.broadcast_to(jittorb.numpy(candidates)[1], (2, 3, 2)),
        )

    candidates = jittorb.convert_to_tensor(np.array([0.25, 0.75], dtype=np.float32))
    gradient = jittorb.grad(
        lambda values: jittorb.sum(
            jittorb.stateful_randc(generator, values, (4,), p=[0, 2])
        )
    )(candidates)
    np.testing.assert_array_equal(jittorb.numpy(gradient), [0, 4])


def test_random_choice_distribution_and_large_weights(jittorb):
    generator = jittorb.get_random_state(59)
    for weights in ([1, 2, 7], [2e307, 4e307, 1.4e308]):
        result = jittorb.numpy(jittorb.stateful_randc(generator, 3, 65536, p=weights))
        frequencies = np.bincount(result, minlength=3) / result.size
        np.testing.assert_allclose(frequencies, [0.1, 0.2, 0.7], atol=0.01, rtol=0)


def test_invalid_random_arguments_do_not_advance_generator(jittorb):
    generator = jittorb.get_random_state(13)
    saved = copy.deepcopy(generator.bit_generator.state)
    for probabilities in (
        [-1, 2],
        [0, 0],
        [1, np.inf],
        [1, np.nan],
        [1],
        [[1, 2]],
        [1j, 1],
    ):
        with pytest.raises(ValueError):
            jittorb.stateful_randc(generator, 2, (8,), p=probabilities)
        assert saved == generator.bit_generator.state
    for candidates in (0, [], np.array(3)):
        with pytest.raises(ValueError):
            jittorb.stateful_randc(generator, candidates, (8,))
        assert saved == generator.bit_generator.state
    for dtype in ("int32", "bool", "complex64", "complex128"):
        for sampler in (jittorb.stateful_randn, jittorb.stateful_randu):
            with pytest.raises(ValueError, match="dtype"):
                sampler(generator, (8,), dtype=dtype)
            assert saved == generator.bit_generator.state
    for seed in (None, 0):
        for sampler in (jittorb.randn, jittorb.random_uniform):
            with pytest.raises(ValueError, match="dtype"):
                sampler((8,), dtype="int32", seed=seed)
        for bounds in ((1, -1), (0, np.inf), (np.nan, 1)):
            with pytest.raises(ValueError, match="boundaries"):
                jittorb.random_uniform((8,), boundaries=bounds, seed=seed)
