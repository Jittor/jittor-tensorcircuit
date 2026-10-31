"""Compare completed placement controls using saved JSON only."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_equal(left, right):
    if any(left[key] != right[key] for key in ("dtype", "shape")):
        return False
    for component in ("real", "imag"):
        for flags in ("nan", "positive_inf", "negative_inf"):
            if any(left[component][flags]) or any(right[component][flags]):
                return False
        if left[component]["values"] != right[component]["values"]:
            return False
    return True


def ambient_is(value, ordinal):
    return (
        value["framework"] == ordinal
        and value["driver"]["query_code"] == 0
        and value["driver"]["ordinal"] == ordinal
    )


def load_backend(directory, backend):
    batch_path = directory / f"gradient-placement-{backend}.json"
    receipt_path = directory / f"gradient-placement-{backend}.done.json"
    batch, receipt = read(batch_path), read(receipt_path)
    assert batch["complete"] and batch["backend"] == backend
    assert receipt["exit_code"] == 0 and not receipt["timeout"]
    assert receipt["source_unchanged"]
    children_name = Path(batch["child_directory"]).name
    assert children_name.startswith(f"gradient-placement-{backend}-children-")
    rows = {}
    for case in batch["cases"]:
        assert case["returncode"] == 0 and not case["timed_out"]
        original_path = Path(case["result"])
        assert original_path.parent.name == children_name
        assert original_path.name == f"{case['case']}.json"
        # Resolve archived children within --state; retain original provenance.
        path = directory / children_name / original_path.name
        result = read(path)
        assert result["status"] == "completed" and result["backend"] == backend
        assert result["case"] == case["case"]
        target, ambient = result["source_device"], result["ambient_device"]
        observations = {}
        for name, observation in result["observations"].items():
            numeric_equal = finite_equal(observation["actual"], observation["expected"])
            device = observation["device"]
            device_correct = (
                device["device_id"] == target
                and device["driver_allocation_device"] == target
                and device["location"] in ("cuda", "device")
            )
            assert numeric_equal == observation["numeric_equal"]
            assert device_correct == observation["device_correct"]
            observations[name] = {
                "actual": observation["actual"],
                "expected": observation["expected"],
                "numeric_shape_dtype_equal": numeric_equal,
                "device": device,
                "device_correct": device_correct,
                "ambient_preserved": all(
                    ambient_is(observation[key], ambient)
                    for key in ("ambient_after_sync", "ambient_after_fetch")
                ),
            }
        rows[case["case"]] = {
            "path": str(path),
            "original_path": str(original_path),
            "sha256": digest(path),
            "framework": result["framework"],
            "source_device": target,
            "ambient_device": ambient,
            "ambient_preserved": all(
                ambient_is(result[key], ambient)
                for key in ("ambient_before", "ambient_after")
            ),
            "observations": observations,
        }
    assert set(rows) == {
        "scalar-loss",
        "float-sum",
        "complex-real-sum",
        "clone-real-sum",
        "ones-like",
    }
    return (
        batch,
        rows,
        {
            "batch": {"path": str(batch_path), "sha256": digest(batch_path)},
            "receipt": {"path": str(receipt_path), "sha256": digest(receipt_path)},
            "exit_code": receipt["exit_code"],
            "source_unchanged": receipt["source_unchanged"],
            "source": receipt["before"],
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    loaded = {b: load_backend(args.state, b) for b in ("jittor", "torch")}
    assert loaded["jittor"][0]["script_sha256"] == loaded["torch"][0]["script_sha256"]
    cases = []
    for name in loaded["jittor"][1]:
        pair = {b: loaded[b][1][name] for b in loaded}
        left, right = (pair[b]["observations"] for b in ("jittor", "torch"))
        assert set(left) == set(right)
        cross = {
            key: finite_equal(left[key]["actual"], right[key]["actual"]) for key in left
        }
        cases.append({"name": name, "backends": pair, "numeric_cross_equal": cross})
    summary = {}
    for backend in loaded:
        summary[backend] = {
            "completed": len(cases),
            "numeric_mismatches": [],
            "placement_mismatches": [],
            "ambient_mismatches": [],
        }
        for case in cases:
            result = case["backends"][backend]
            for name, observation in result["observations"].items():
                for flag, target in (
                    ("numeric_shape_dtype_equal", "numeric_mismatches"),
                    ("device_correct", "placement_mismatches"),
                    ("ambient_preserved", "ambient_mismatches"),
                ):
                    if not observation[flag]:
                        summary[backend][target].append(f"{case['name']}/{name}")
            assert result["ambient_preserved"]
    output = {
        "scope": "Saved JSON only; GPU0 source and GPU1 ambient; completed != passed",
        "same_script_hashes": True,
        "inputs": {b: loaded[b][2] for b in loaded},
        "summary_script_sha256": digest(Path(__file__)),
        "summary": summary,
        "cases": cases,
    }
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
