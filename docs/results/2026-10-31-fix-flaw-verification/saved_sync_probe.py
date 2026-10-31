"""Observe saved-input materialization under default missing-gradient policy.

Run in a fresh, preconfigured Jittor-only process; stdout contains JSON rows.
This complements the strict missing_grad_error=1 tests in ad_edges.py.
"""

import json
import os
import sys
from pathlib import Path

import jittor as jt
import numpy as np


def materialize(*values):
    jt.sync(list(values), device_sync=True, weak_sync=False)
    expected = "device" if int(os.environ["JT_USE_CUDA"]) else "cpu"
    assert all(str(x.location()) == expected for x in values)
    if expected == "device":
        assert all(int(x.device_id) == 0 for x in values)


def encode(value):
    return {"real": value.real.tolist(), "imag": value.imag.tolist(), "dtype": str(value.dtype)}


def probe(dtype, saved_kind, sync_mode):
    facts = {}

    class Cube(jt.Function):
        def execute(self, x):
            if saved_kind == "direct":
                self.saved = x
            else:
                self.saved = {"outer": [(x,)]}
            result = x * x * x
            facts["input_finished_before_sync"] = bool(x.is_finished)
            if sync_mode == "input":
                materialize(x)
            elif sync_mode == "output":
                materialize(result)
            elif sync_mode == "both":
                materialize(x, result)
            facts["input_finished_after_sync"] = bool(x.is_finished)
            return result

        def grad(self, g):
            x = self.saved if saved_kind == "direct" else self.saved["outer"][0][0]
            facts["saved_input_stop_grad_in_backward"] = bool(x.is_stop_grad())
            return (3 * x * x).conj() * g

    raw = np.array([2 + 1j, -1.5 + 0.5j] if dtype.startswith("complex") else [2, -1.5], dtype=dtype)
    x = jt.array(raw, dtype=dtype).start_grad()
    with jt.flag_scope(missing_grad_error=0):
        y = Cube.apply(x)
        first = jt.grad(y.real.sum(), x)
        second = jt.grad(first.real.sum(), x)
    materialize(y, first, second)
    actual = [np.asarray(v.numpy()).copy() for v in (y, first, second)]
    expected = [raw**3, np.conj(3 * raw**2), 6 * np.conj(raw)]
    observations = {name: {"actual": encode(a), "expected": encode(e),
                          "passed": bool(np.allclose(a, e, rtol=2e-6, atol=2e-6))}
                    for name, a, e in zip(("forward", "first", "second"), actual, expected)}
    return {"dtype": dtype, "saved_kind": saved_kind, "sync_mode": sync_mode,
            "facts": facts, "observations": observations,
            "passed": all(v["passed"] for v in observations.values())}


if __name__ == "__main__":
    assert os.environ.get("JT_USE_CUDA") in ("0", "1")
    jt.flags.use_cuda = int(os.environ["JT_USE_CUDA"])
    if jt.flags.use_cuda:
        jt.flags.device_id = 0
    roots = [Path(p).resolve() for p in os.environ["PYTHONPATH"].split(os.pathsep) if p]
    sources = [p / "jittor/__init__.py" for p in roots if (p / "jittor/__init__.py").is_file()]
    assert sources and Path(jt.__file__).resolve() == sources[0].resolve()
    assert "torch" not in sys.modules and "jittor_tensorcircuit" not in sys.modules
    print("SAVED_SYNC_SOURCE " + json.dumps({"file": jt.__file__, "device": "cuda" if jt.flags.use_cuda else "cpu"}), flush=True)
    rows = []
    for dtype in ("float32", "complex64"):
        for saved_kind in ("direct", "nested"):
            for sync_mode in ("none", "input", "output", "both"):
                row = probe(dtype, saved_kind, sync_mode)
                rows.append(row)
                print("SAVED_SYNC " + json.dumps(row), flush=True)
    print("SAVED_SYNC_SUMMARY " + json.dumps({"cases": len(rows), "passed": sum(r["passed"] for r in rows), "failed": sum(not r["passed"] for r in rows)}), flush=True)
