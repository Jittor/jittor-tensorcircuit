"""Compare documented plain inputs against identity-keyed rich containers."""

from collections import OrderedDict
import json

import jittor as jt
import numpy as np


jt.flags.use_cuda = 0
report = []
for container in (dict, OrderedDict):
    calls = []

    def objective(tree):
        calls.append(len(calls))
        value = (tree["x"] ** 2).sum()
        return value, jt.grad(value, tree["x"])

    step = jt.capture_step(objective, record=False)
    tree = container()
    records = []
    try:
        for scalar in (2.0, 3.0, 4.0, 5.0, 6.0):
            tree["x"] = jt.array(np.asarray([scalar], np.float32))
            value, gradient = step(tree)
            records.append(
                {
                    "input": scalar,
                    "expected_value": scalar**2,
                    "expected_gradient": [2 * scalar],
                    "actual_value": float(value.numpy()),
                    "actual_gradient": gradient.numpy().tolist(),
                    "stats": dict(step.stats),
                    "refused": step.refused,
                    "last_invalidated": step.last_invalidated,
                    "function_calls": len(calls),
                }
            )
        report.append({"container": container.__name__, "records": records})
    finally:
        step.invalidate()
print(json.dumps({"core": jt.__file__, "results": report}, indent=2), flush=True)
