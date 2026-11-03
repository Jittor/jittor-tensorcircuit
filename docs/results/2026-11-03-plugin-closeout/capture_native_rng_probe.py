"""Diagnose explicit CPU Generator advancement during refused step capture."""

import hashlib
import json
from pathlib import Path

import jittor as jt
import numpy as np
import tensorcircuit as tc

import jittor_tensorcircuit as jtc
from jittor_tensorcircuit import _native_random


jt.flags.use_cuda = 0
jtc.enable()
backend = tc.set_backend("jittor")
tc.set_dtype("complex64")
original_draw = _native_random._draw


def state_hash(generator):
    return hashlib.sha256(generator.get_state().encode()).hexdigest()


bank_generator = backend.set_random_state(83, get_only=True, native=True)
states = [bank_generator.get_state()]
samples = []
for _ in range(10):
    result = backend.stateful_randu(bank_generator, (8,))
    samples.append(backend.numpy(result).copy())
    states.append(bank_generator.get_state())


def candidate_draw(generator, shape, dtype, distribution):
    _native_random._check_device(generator)
    if any(size < 0 for size in shape):
        raise ValueError("random sample dimensions must be nonnegative")
    if any(size == 0 for size in shape):
        return jt.zeros(shape, dtype=dtype)
    # CPU-only experiment: make the explicit random primitive a finished leaf
    # before restoring the enclosing kept graph. Do not modify plugin sources.
    with jt.flag_scope(amp_reg=0, keep_graph=0):
        result = jt.random(shape, dtype, distribution, generator=generator)
        result.sync(weak_sync=False)
    return result


arms = []
for label, draw in (("baseline", original_draw), ("finished_random_leaf", candidate_draw)):
    _native_random._draw = draw
    generator = backend.set_random_state(83, get_only=True, native=True)
    calls = []
    trace_states = []

    def function(x):
        calls.append(True)
        sample = backend.stateful_randu(generator, (8,))
        trace_states.append(state_hash(generator))
        return x + sample

    step = jt.capture_step(function, record=False)
    records = []
    try:
        for index in range(5):
            actual = backend.numpy(step(jt.zeros((8,), dtype="float32"))).copy()
            state = generator.get_state()
            records.append(
                {
                    "call": index + 1,
                    "sample": actual.tolist(),
                    "sample_matches_eager_draws": [
                        i + 1 for i, expected in enumerate(samples)
                        if np.array_equal(actual, expected)
                    ],
                    "state_matches_after_eager_draws": [
                        i for i, expected in enumerate(states) if state == expected
                    ],
                    "state_sha256": state_hash(generator),
                    "trace_state_sha256": trace_states[-1],
                    "function_calls": len(calls),
                    "stats": dict(step.stats),
                    "refused": step.refused,
                }
            )
        arms.append({"label": label, "records": records})
    finally:
        step.invalidate()
        _native_random._draw = original_draw

source = Path(_native_random.__file__)
print(
    json.dumps(
        {
            "core": jt.__file__,
            "plugin_rng_source": str(source),
            "plugin_rng_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "eager_samples": [sample.tolist() for sample in samples],
            "eager_state_sha256": [hashlib.sha256(state.encode()).hexdigest() for state in states],
            "arms": arms,
        },
        indent=2,
    ),
    flush=True,
)
