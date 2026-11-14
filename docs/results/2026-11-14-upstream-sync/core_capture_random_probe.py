"""Pure-Jittor CPU reproduction of synchronized RNG during refused capture.

No TensorCircuit/plugin imports and no monkeypatches. The control arm only
materializes the random primitive under keep_graph=0 with a strong sync.
"""

import hashlib
import json
from pathlib import Path
import sys

import jittor as jt
import numpy as np

jt.flags.use_cuda = 0
CORE = (
    Path(__file__).resolve().parent.parents[2]
    / "jittor-lab/worktrees/quantum-core-compat-20261114"
)
assert Path(jt.__file__).resolve().is_relative_to(CORE)
assert not any(
    name == "tensorcircuit" or name.startswith("jittor_tensorcircuit")
    for name in sys.modules
)


def state_hash(state):
    return hashlib.sha256(state.encode()).hexdigest()


def new_generator():
    return jt.core.Generator("cpu").manual_seed(83)


def materialize(value):
    value.sync()
    assert value.location() == "cpu"
    assert str(value.dtype) == "float32"
    return np.array(value.numpy(), copy=True)


eager_generator = new_generator()
eager_states = [eager_generator.get_state()]
eager_samples = []
# Five reference calls plus the sixth draw to identify a shifted fifth call.
for _ in range(6):
    sample = jt.random((8,), "float32", "uniform", generator=eager_generator)
    sample.sync()
    eager_samples.append(materialize(sample))
    eager_states.append(eager_generator.get_state())

arms = []
for finished_leaf in (False, True):
    generator = new_generator()
    trace_states = []
    calls = []

    def function(x):
        calls.append(True)
        jt.graph_replay_barrier("opaque operation")
        if finished_leaf:
            with jt.flag_scope(keep_graph=0):
                sample = jt.random((8,), "float32", "uniform", generator=generator)
                sample.sync(weak_sync=False)
        else:
            sample = jt.random((8,), "float32", "uniform", generator=generator)
            sample.sync()
        trace_states.append(generator.get_state())
        return x + sample

    step = jt.capture_step(function, record=False)
    records = []
    try:
        for index in range(5):
            actual = materialize(step(jt.zeros((8,), "float32")))
            after = generator.get_state()
            records.append(
                {
                    "call": index + 1,
                    "sample": actual.tolist(),
                    "matches_expected_sample": bool(
                        np.array_equal(actual, eager_samples[index])
                    ),
                    "matches_expected_state": after == eager_states[index + 1],
                    "sample_matches_eager_draws": [
                        i + 1
                        for i, expected in enumerate(eager_samples)
                        if np.array_equal(actual, expected)
                    ],
                    "trace_state_matches_after_eager_draws": [
                        i
                        for i, expected in enumerate(eager_states)
                        if trace_states[-1] == expected
                    ],
                    "state_matches_after_eager_draws": [
                        i
                        for i, expected in enumerate(eager_states)
                        if after == expected
                    ],
                    "trace_state_sha256": state_hash(trace_states[-1]),
                    "state_sha256": state_hash(after),
                    "function_calls": len(calls),
                    "stats": dict(step.stats),
                    "refused": step.refused,
                }
            )
        arms.append(
            {
                "label": "finished_random_leaf" if finished_leaf else "baseline",
                "records": records,
            }
        )
    finally:
        step.invalidate()

baseline = arms[0]["records"]
control = arms[1]["records"]
core_reexecutes_synced_random = (
    baseline[1]["trace_state_matches_after_eager_draws"] == [2]
    and baseline[1]["sample_matches_eager_draws"] == [3]
    and baseline[1]["state_matches_after_eager_draws"] == [3]
    and baseline[1]["function_calls"] == 2
    and baseline[1]["stats"]["replayed"] == 0
    and "opaque operation" in baseline[1]["refused"]
)
control_preserves_eager_stream = all(
    record["matches_expected_sample"] and record["matches_expected_state"]
    for record in control
)
core_python = Path(jt.__file__).resolve().parent
sources = [
    core_python / "_runtime/step_capture.py",
    core_python / "_runtime/graph_replay.py",
    core_python / "_core/var.py",
]
print(
    json.dumps(
        {
            "device": "cpu",
            "core_module": jt.__file__,
            "core_source_hashes": {
                str(path.relative_to(CORE)): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in sources
            },
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "eager_samples": [sample.tolist() for sample in eager_samples],
            "eager_state_sha256": [state_hash(state) for state in eager_states],
            "core_reexecutes_synced_random": core_reexecutes_synced_random,
            "finished_leaf_preserves_eager_stream": control_preserves_eager_stream,
            "arms": arms,
        },
        indent=2,
    ),
    flush=True,
)
# Diagnostic: report whether the old counterexample persists; exit zero alone
# is not an exactly-once acceptance result.
assert control_preserves_eager_stream
assert all(
    record["function_calls"] == i + 1
    for arm in arms
    for i, record in enumerate(arm["records"])
)
