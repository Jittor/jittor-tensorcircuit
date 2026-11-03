"""Execute checkout documentation examples with numerical/residency assertions.

Run through this directory's run.py with the same --device cpu/cuda argument.
Only presentation calls are instrumented: K.numpy checks physical residency
before fetching, and print retains the example's displayed values for checks.
No plugin/core source or backend methods are patched.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parents[2]
PLUGIN = ROOT / "jittor-tensorcircuit"
CORE = ROOT / "jittor-lab/worktrees/fix-flaw-20261101"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CheckedPresentation(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "K"
            and node.func.attr == "numpy"
        ):
            node.func = ast.copy_location(
                ast.Name("_checked_numpy", ast.Load()), node.func
            )
        elif isinstance(node.func, ast.Name) and node.func.id == "print":
            node.func = ast.copy_location(ast.Name("_doc_print", ast.Load()), node.func)
        return node


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()

    # The caller must select the compilation profile before starting Python.
    import jittor as jt
    import numpy as np
    import tensorcircuit as tc
    import jittor_tensorcircuit as jtc

    assert Path(jt.__file__).resolve().is_relative_to(CORE)
    jt.flags.use_cuda = int(args.device == "cuda")
    jtc.enable()
    backend = tc.set_backend("jittor")
    tc.set_dtype("complex64")
    expected_location = "device" if args.device == "cuda" else "cpu"
    expected_device = (
        f"gpu:{max(int(jt.flags.device_id), 0)}" if args.device == "cuda" else "cpu"
    )
    paths = [PLUGIN / "README.md", PLUGIN / "example.py", PLUGIN / "docs/usage.md"]
    source_hashes = {str(path.relative_to(PLUGIN)): digest(path) for path in paths}
    snippets = {
        path.name: re.findall(r"```python\s*\n(.*?)```", path.read_text(), re.S)
        for path in (paths[0], paths[2])
    }
    assert len(snippets["README.md"]) == 1
    assert len(snippets["usage.md"]) == 3
    assert "native=True" in snippets["usage.md"][0]
    assert "capture_step" in snippets["usage.md"][1]
    assert "get_state" in snippets["usage.md"][2]
    namespace = {"K": backend, "tc": tc, "np": np, "jtc": jtc}
    displayed = []
    results = {}
    residency_checks = 0

    def checked_numpy(value):
        nonlocal residency_checks
        assert isinstance(value, jt.Var), type(value)
        value.sync(weak_sync=False)
        # Inspect storage before any host fetch; global flags alone are not proof.
        assert value.location() == expected_location, value.location()
        assert namespace["K"].device(value) == expected_device
        assert namespace["K"].dtype(value) == "float32"
        assert int(jt.flags.use_cuda) == int(args.device == "cuda")
        residency_checks += 1
        result = np.array(namespace["K"].numpy(value), copy=True)
        assert result.dtype == np.dtype("float32")
        assert np.isfinite(result).all()
        return result

    def doc_print(*values, **kwargs):
        del kwargs
        displayed.append(
            tuple(
                (
                    np.array(value, copy=True)
                    if isinstance(value, np.ndarray)
                    else dict(value) if isinstance(value, dict) else value
                )
                for value in values
            )
        )

    def execute(source, name):
        tree = ast.parse(source, filename=name) if isinstance(source, str) else source
        tree = ast.fix_missing_locations(CheckedPresentation().visit(tree))
        exec(compile(tree, name, "exec"), namespace)

    def check(value, expected, *, scalar=False):
        actual = checked_numpy(value)
        reference = np.asarray(expected)
        if scalar:
            assert actual.size == 1, actual.shape
            actual = actual.reshape(())
        else:
            assert actual.shape == reference.shape, (actual.shape, reference.shape)
        np.testing.assert_allclose(actual, reference, rtol=3e-5, atol=3e-6)
        return float(np.max(np.abs(actual - reference)))

    namespace.update(_checked_numpy=checked_numpy, _doc_print=doc_print)

    execute(snippets["README.md"][0], "README.md:python")
    results["readme_rx"] = {
        "value_max_abs_error": check(namespace["value"], np.cos(0.2), scalar=True),
        "gradient_max_abs_error": check(
            namespace["gradient"], -np.sin(0.2), scalar=True
        ),
    }

    execute(paths[1].read_text(), "example.py")
    parameters = namespace["PARAMETERS"]
    expected_gradient = np.stack((-np.sin(parameters[0]), np.zeros_like(parameters[1])))
    results["example_two_qubits"] = {
        "value_max_abs_error": check(
            namespace["value"], np.cos(parameters[0]).sum(), scalar=True
        ),
        "gradient_max_abs_error": check(namespace["gradient"], expected_gradient),
    }

    # Execute the actual native-vmap block statement by statement so its vmap
    # result is checked before the subsequent vvag assignment overwrites it.
    native_checks = []
    for statement in ast.parse(snippets["usage.md"][0]).body:
        execute(ast.Module(body=[statement], type_ignores=[]), "usage.md:native")
        if not isinstance(statement, ast.Assign):
            continue
        target = statement.targets[0]
        if isinstance(target, ast.Name) and target.id == "values":
            native_checks.append(check(namespace["values"], np.full((4,), 3)))
        elif isinstance(target, ast.Tuple):
            native_checks.append(check(namespace["values"], np.full((4,), 3)))
            native_checks.append(check(namespace["gradients"], np.full((4, 3), 2)))
    assert len(native_checks) == 3
    results["usage_native_vmap_vvag"] = {"max_abs_error": max(native_checks)}

    execute(snippets["usage.md"][2], "usage.md:rng")
    generator = namespace["g"]
    assert isinstance(generator, jt.core.Generator)
    assert generator.device == (
        expected_device.replace("gpu:", "cuda:") if args.device == "cuda" else "cpu"
    )
    first = checked_numpy(namespace["samples"])
    repeated = checked_numpy(namespace["replayed"])
    assert first.shape == (4, 3)
    assert ((first >= 0) & (first < 1)).all()
    np.testing.assert_array_equal(first, repeated)
    # Also certify restoring a nonzero checkpoint, not only reseeding offset 0.
    checkpoint = generator.get_state()
    assert checkpoint != namespace["state"]
    second = namespace["K"].stateful_randu(generator, (4, 3), dtype="float32")
    final_state = generator.get_state()
    assert final_state != checkpoint
    generator.set_state(checkpoint)
    replay = namespace["K"].stateful_randu(generator, (4, 3), dtype="float32")
    assert generator.get_state() == final_state
    second_array = checked_numpy(second)
    replay_array = checked_numpy(replay)
    np.testing.assert_array_equal(second_array, replay_array)
    assert not np.array_equal(first, second_array)
    assert ((second_array >= 0) & (second_array < 1)).all()
    results["usage_native_rng_checkpoint"] = {"zero_and_nonzero_replay_exact": True}

    # The example's try/finally must execute unchanged, including invalidate().
    displayed.clear()
    execute(snippets["usage.md"][1], "usage.md:capture")
    assert len(displayed) == 6, displayed
    capture_errors = []
    for angle, pair in zip((0.2, 0.3, 0.4, 0.5, 0.6), displayed[:5]):
        assert len(pair) == 2
        actual = np.asarray([np.asarray(item).reshape(()).item() for item in pair])
        expected = np.asarray([np.cos(angle), -np.sin(angle)])
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)
        capture_errors.append(float(np.max(np.abs(actual - expected))))
    stats, refused = displayed[5]
    assert refused is None, refused
    assert stats["captured"] >= 1 and stats["replayed"] >= 3, stats
    assert stats["graph"] == 0, stats  # The documentation selects record=False.
    results["usage_internal_ad_capture"] = {
        "max_abs_error": max(capture_errors),
        "stats": stats,
        "refused": refused,
    }
    assert source_hashes == {
        str(path.relative_to(PLUGIN)): digest(path) for path in paths
    }, "documentation changed while the smoke was running"
    print(
        json.dumps(
            {
                "device": args.device,
                "expected_physical_location": expected_location,
                "expected_backend_device": expected_device,
                "residency_checks_before_host_fetch": residency_checks,
                "source_hashes": source_hashes,
                "script_sha256": digest(Path(__file__)),
                "core_module": jt.__file__,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
