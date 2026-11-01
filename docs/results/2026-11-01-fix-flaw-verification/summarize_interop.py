"""Offline audit of saved capture/placement probes; imports no framework.

Use --state on either the original STATE or an archive containing the batches,
receipts and child directories. Original absolute child paths are provenance,
never paths read by this auditor. A completed process is not a correctness pass.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

EXPECTED_CORE = "d373fc34b4a1ad692d43ef104a4ebd9a501279f7"
CASES = (
    "scalar-loss",
    "float-sum",
    "complex-real-sum",
    "clone-real-sum",
    "ones-like",
)
CAPTURE_CASES = ("capture-direct", "capture-mixed")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    with path.open() as stream:
        return json.load(stream)


def require(issues, condition, message):
    if not condition:
        issues.append(message)


def decode_array(payload):
    dtype = np.dtype(payload["dtype"])
    shape = tuple(payload["shape"])
    if dtype.kind not in "fc" or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("unexpected dtype or invalid shape")
    size = int(np.prod(shape, dtype=np.int64))
    channels = []
    for channel in ("real", "imag"):
        data = payload[channel]
        if any(
            len(data[key]) != size
            for key in ("values", "nan", "positive_inf", "negative_inf", "signbit")
        ):
            raise ValueError("encoded channel size differs from shape")
        if any(
            any(data[key]) for key in ("nan", "positive_inf", "negative_inf")
        ) or any(value is None for value in data["values"]):
            raise ValueError("nonfinite observation in a finite-valued probe")
        values = np.asarray(data["values"], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite numeric payload")
        channels.append(values)
    if dtype.kind != "c" and np.any(channels[1] != 0):
        raise ValueError("nonzero imaginary payload for a real dtype")
    result = channels[0] + 1j * channels[1] if dtype.kind == "c" else channels[0]
    return result.astype(dtype).reshape(shape)


def equal_array(actual, expected):
    return (
        actual.dtype == expected.dtype
        and actual.shape == expected.shape
        and bool(np.array_equal(actual, expected))
    )


def array_record(value):
    return {
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "real": value.real.tolist(),
        "imag": value.imag.tolist(),
    }


def expected_observations(case):
    if case == "scalar-loss":
        raw = np.asarray(2.0, dtype=np.float64)
    elif case == "float-sum":
        raw = np.asarray([0.0, 1.0, -0.75], dtype=np.float64)
    else:
        raw = np.asarray([0j, 1 + 1j, -0.75 + 0.25j], dtype=np.complex128)
    result = {"source": raw, "import": raw}
    if case == "ones-like":
        result["ones_like"] = np.ones_like(raw)
    else:
        result.update(
            value=raw,
            loss=np.asarray(raw.real.sum(), dtype=np.float64),
            gradient=np.ones_like(raw),
        )
    return result


def device_ok(metadata, backend, source):
    return (
        metadata.get("device_id") == source
        and metadata.get("driver_allocation_device") == source
        and metadata.get("location") == ("device" if backend == "jittor" else "cuda")
    )


def ambient_ok(metadata, ambient):
    driver = metadata.get("driver", {})
    return (
        metadata.get("framework") == ambient
        and driver.get("ordinal") == ambient
        and driver.get("query_code") == 0
    )


def receipt_audit(directory, label, expected_core):
    path = directory / f"{label}.done.json"
    data = read_json(path)
    issues = []
    require(issues, data.get("label") == label, "receipt label mismatch")
    require(issues, data.get("exit_code") == 0, "launcher nonzero exit")
    require(
        issues, data.get("timeout") is False, "launcher timed out or missing timeout"
    )
    require(
        issues, data.get("source_unchanged") is True, "source_unchanged is not true"
    )
    require(issues, data.get("before") == data.get("after"), "source snapshots differ")
    for phase in ("before", "after"):
        snapshot = data.get(phase, {})
        require(
            issues, snapshot.get("core_head") == expected_core, f"{phase}: core SHA"
        )
        require(issues, snapshot.get("core_status") == "", f"{phase}: dirty core")
        require(
            issues,
            data.get(f"hardware_{phase}", {}).get("boundary_valid") is True,
            f"{phase}: hardware boundary",
        )
    return {
        "file": path.name,
        "sha256": sha256(path),
        "pass": not issues,
        "issues": issues,
        "exit_code": data.get("exit_code"),
        "source_unchanged": data.get("source_unchanged"),
        "core_head": data.get("before", {}).get("core_head"),
        "core_tree": data.get("before", {}).get("core_tree"),
        "runtime_hashes": data.get("before", {}).get("runtime_hashes"),
        "environment": data.get("environment"),
        "command": data.get("command"),
        "hardware_before": data.get("hardware_before"),
        "hardware_after": data.get("hardware_after"),
    }


def capture_audit(data):
    cases = []
    top_issues = []
    require(
        top_issues, set(data.get("cases", {})) == set(CAPTURE_CASES), "capture cases"
    )
    require(top_issues, data.get("device") == "cuda:0", "capture device declaration")
    for name in CAPTURE_CASES:
        raw = data.get("cases", {}).get(name, {})
        issues = []
        steps = raw.get("steps", [])
        require(issues, len(steps) == 3, "expected eager, capture and replay steps")
        audited = []
        for index, row in enumerate(steps):
            item_issues = []
            input_value = 2.0 + index
            mixed = name == "capture-mixed"
            expected_value = input_value**2 + int(mixed) * input_value
            expected_gradient = 2 * input_value + int(mixed)
            require(item_issues, index < 3, "extra step")
            require(item_issues, row.get("input") == input_value, "input sequence")
            value = np.asarray(row.get("value", np.nan))
            value_ok = value.shape == () and bool(
                np.allclose(value, expected_value, rtol=1e-6, atol=1e-7)
            )
            require(
                item_issues, value_ok, "loss value/shape differs from analytic oracle"
            )
            require(
                item_issues,
                row.get("expected_value") == expected_value,
                "stored value oracle",
            )
            require(
                item_issues,
                row.get("expected_gradient") == expected_gradient,
                "stored gradient oracle",
            )
            error = row.get("error")
            gradient = row.get("gradient")
            if error is not None:
                message = error.get("message", "")
                rejected = (
                    index > 0 and "capture_step" in message and "autograd" in message
                )
                require(
                    item_issues, rejected, "unexpected exception or eager rejection"
                )
                require(
                    item_issues, gradient is None, "both gradient and error recorded"
                )
                outcome = (
                    "explicit_external_ad_rejection"
                    if rejected
                    else "unexpected_exception"
                )
            else:
                actual_gradient = np.asarray(
                    gradient if gradient is not None else np.nan
                )
                good_gradient = actual_gradient.shape == (1,) and bool(
                    np.allclose(
                        actual_gradient, [expected_gradient], rtol=1e-6, atol=1e-7
                    )
                )
                require(
                    item_issues, good_gradient, "gradient differs from analytic oracle"
                )
                outcome = "eager_numeric" if index == 0 else "external_gradient_numeric"
            expected_stats = {
                "eager": 1,
                "captured": int(index >= 1),
                "replayed": int(index >= 2),
                "graph": 0,
            }
            require(
                item_issues,
                row.get("stats") == expected_stats,
                "not the expected record=False phase",
            )
            require(
                item_issues, row.get("refused") is None, "capture fell back/refused"
            )
            independent_pass = not item_issues
            require(
                item_issues,
                row.get("ok") is independent_pass,
                "probe row verdict inconsistent",
            )
            audited.append(
                {
                    "phase": ("eager", "captured", "replayed")[min(index, 2)],
                    "input": row.get("input"),
                    "value": row.get("value"),
                    "value_shape": list(value.shape),
                    "expected_value": expected_value,
                    "gradient": gradient,
                    "gradient_shape": (
                        None if gradient is None else list(np.asarray(gradient).shape)
                    ),
                    "expected_gradient": expected_gradient,
                    "dtype": None,
                    "ambient": None,
                    "physical_device": {
                        "probe_asserted_location": "device",
                        "probe_asserted_device_id": 0,
                        "driver_allocation_device": None,
                    },
                    "error": error,
                    "stats": row.get("stats"),
                    "outcome": outcome,
                    "pass": not item_issues,
                    "issues": item_issues,
                }
            )
        require(issues, all(row["pass"] for row in audited), "one or more steps failed")
        independent_pass = not issues
        require(
            issues, raw.get("ok") is independent_pass, "probe case verdict inconsistent"
        )
        cases.append(
            {
                "case": name,
                "completed": len(steps) == 3,
                "pass": not issues,
                "issues": issues,
                "steps": audited,
            }
        )
    failed = [case["case"] for case in cases if not case["pass"]]
    require(
        top_issues,
        data.get("failed_cases") == failed,
        "capture failed_cases inconsistent",
    )
    return {
        "framework_file": data.get("source"),
        "pass": not top_issues and not failed,
        "issues": top_issues,
        "cases": cases,
        "metadata_limit": "Capture probe asserts source/loss/successful-gradient Var location=device and device_id=0 before host fetch. It does not persist their dtypes, CUDA driver allocation or ambient device; null is not a successful metadata check.",
        "scope": "Two scalar functions, direct and mixed outside-AD paths, three calls each, record=False. A rejected captured/replayed gradient is a safety pass, not support for external AD, CUDA graph replay or all closure/pytree cases.",
    }


def placement_child(data, backend, source, case):
    issues = []
    ambient = 1 - source
    for key, expected in (
        ("backend", backend),
        ("case", case),
        ("source_device", source),
        ("ambient_device", ambient),
        ("status", "completed"),
    ):
        require(issues, data.get(key) == expected, f"child {key}")
    for key in ("source_before_import", "import_before_switch"):
        require(
            issues,
            device_ok(data.get(key, {}), backend, source),
            f"{key}: physical device",
        )
    for key in ("ambient_before", "ambient_after"):
        require(
            issues, ambient_ok(data.get(key, {}), ambient), f"{key}: ambient device"
        )
    expected = expected_observations(case)
    observations = data.get("observations", {})
    require(issues, set(observations) == set(expected), "observation names")
    records = {}
    decoded = {}
    for name, oracle in expected.items():
        raw = observations.get(name, {})
        item_issues = []
        actual_record = None
        try:
            actual = decode_array(raw["actual"])
            recorded_oracle = decode_array(raw["expected"])
            decoded[name] = actual
            actual_record = array_record(actual)
            numeric_ok = equal_array(actual, oracle)
            require(
                item_issues,
                numeric_ok,
                "actual dtype/shape/value differs from analytic oracle",
            )
            require(
                item_issues,
                equal_array(recorded_oracle, oracle),
                "stored expected differs from independent oracle",
            )
            for key, value in (
                ("numeric_equal", numeric_ok),
                ("shape_equal", actual.shape == oracle.shape),
                ("dtype_equal", actual.dtype == oracle.dtype),
            ):
                require(item_issues, raw.get(key) is value, f"probe {key} inconsistent")
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            item_issues.append(f"invalid array: {type(error).__name__}: {error}")
        physical_ok = device_ok(raw.get("device", {}), backend, source)
        require(item_issues, physical_ok, "physical device differs from source")
        require(
            item_issues,
            raw.get("device_correct") is physical_ok,
            "probe device_correct inconsistent",
        )
        for key in ("ambient_after_sync", "ambient_after_fetch"):
            require(
                item_issues,
                ambient_ok(raw.get(key, {}), ambient),
                f"{key}: ambient changed",
            )
        records[name] = {
            "actual": actual_record,
            "expected": array_record(oracle),
            "physical_device": raw.get("device"),
            "ambient_after_sync": raw.get("ambient_after_sync"),
            "ambient_after_fetch": raw.get("ambient_after_fetch"),
            "pass": not item_issues,
            "issues": item_issues,
        }
    require(issues, all(row["pass"] for row in records.values()), "observation failure")
    return {
        "status": data.get("status"),
        "completed": data.get("status") == "completed",
        "framework": data.get("framework"),
        "source_device": source,
        "ambient_device": ambient,
        "source_before_import": data.get("source_before_import"),
        "import_before_switch": data.get("import_before_switch"),
        "ambient_before": data.get("ambient_before"),
        "ambient_after": data.get("ambient_after"),
        "observations": records,
        "gradient_applicable": case != "ones-like",
        "error": data.get("error"),
        "pass": not issues,
        "issues": issues,
    }, decoded


def placement_batch(directory, backend, source):
    label = f"placement-{backend}-source{source}"
    path = directory / f"{label}.json"
    data = read_json(path)
    issues = []
    for key, expected in (
        ("backend", backend),
        ("source_device", source),
        ("ambient_device", 1 - source),
        ("complete", True),
    ):
        require(issues, data.get(key) == expected, f"batch {key}")
    rows = data.get("cases", [])
    require(
        issues,
        sorted(row.get("case", "") for row in rows) == sorted(CASES),
        "batch cases",
    )
    child_dir = Path(data["child_directory"]).name
    if not child_dir.startswith(f"{label}-children-"):
        raise ValueError(f"{label}: unexpected child directory")
    children = {}
    arrays = {}
    for row in rows:
        case = row["case"]
        if case not in CASES or case in children:
            continue
        original = Path(row["result"])
        if original.parent.name != child_dir or original.name != f"{case}.json":
            raise ValueError(f"{label}: unexpected child result path")
        relocated = directory / child_dir / original.name
        result, decoded = placement_child(read_json(relocated), backend, source, case)
        result["provenance"] = {
            "file": str(relocated.relative_to(directory)),
            "original_file": str(original),
            "sha256": sha256(relocated),
            "returncode": row.get("returncode"),
            "timed_out": row.get("timed_out"),
        }
        require(
            result["issues"], row.get("returncode") == 0, "child process nonzero exit"
        )
        require(result["issues"], row.get("timed_out") is False, "child timeout")
        result["pass"] = not result["issues"]
        children[case] = result
        arrays[case] = decoded
    require(
        issues,
        all(child["pass"] for child in children.values()),
        "child correctness failure",
    )
    return {
        "label": label,
        "file": path.name,
        "sha256": sha256(path),
        "probe_hashes": data.get("script_sha256"),
        "completed": data.get("complete") is True,
        "pass": not issues,
        "issues": issues,
        "children": children,
    }, arrays


def summarize(directory, expected_core):
    labels = ["capture-counterexamples"] + [
        f"placement-{backend}-source{source}"
        for source in (0, 1)
        for backend in ("jittor", "torch")
    ]
    missing = [
        f"{label}{suffix}"
        for label in labels
        for suffix in (".json", ".done.json")
        if not (directory / f"{label}{suffix}").is_file()
    ]
    if missing:
        raise FileNotFoundError("waiting for: " + ", ".join(missing))
    receipts = {
        label: receipt_audit(directory, label, expected_core) for label in labels
    }
    capture_path = directory / "capture-counterexamples.json"
    capture = capture_audit(read_json(capture_path))
    capture["file"] = capture_path.name
    capture["sha256"] = sha256(capture_path)
    batches = {}
    arrays = {}
    for source in (0, 1):
        for backend in ("jittor", "torch"):
            batch, decoded = placement_batch(directory, backend, source)
            batches[batch["label"]] = batch
            arrays[(backend, source)] = decoded
    pairs = []
    for source in (0, 1):
        for case in CASES:
            issues = []
            cross = {}
            for name in expected_observations(case):
                left = arrays[("jittor", source)].get(case, {}).get(name)
                right = arrays[("torch", source)].get(case, {}).get(name)
                good = (
                    left is not None and right is not None and equal_array(left, right)
                )
                cross[name] = good
                require(
                    issues, good, f"{name}: Jittor/Torch dtype/shape/value mismatch"
                )
            for backend in ("jittor", "torch"):
                child = batches[f"placement-{backend}-source{source}"]["children"].get(
                    case, {}
                )
                require(
                    issues,
                    child.get("pass") is True,
                    f"{backend}: independent correctness failure",
                )
            pairs.append(
                {
                    "case": case,
                    "source_device": source,
                    "ambient_device": 1 - source,
                    "numeric_matches_torch": cross,
                    "pass": not issues,
                    "issues": issues,
                }
            )
    issues = []
    require(
        issues,
        all(row["pass"] for row in receipts.values()),
        "receipt/source audit failed",
    )
    require(issues, capture["pass"], "capture correctness failed")
    require(
        issues,
        all(row["pass"] for row in batches.values()),
        "placement batch audit failed",
    )
    require(
        issues, all(row["pass"] for row in pairs), "paired placement correctness failed"
    )
    hash_sets = [row["probe_hashes"] for row in batches.values()]
    require(
        issues,
        bool(hash_sets[0]) and all(row == hash_sets[0] for row in hash_sets),
        "placement probe hashes differ/missing",
    )
    for label, receipt in receipts.items():
        if label.startswith("placement-torch-"):
            continue
        pythonpath = (receipt.get("environment") or {}).get("PYTHONPATH", "")
        expected_files = {
            str(Path(entry) / "jittor" / "__init__.py")
            for entry in pythonpath.split(":")
            if entry
        }
        require(
            issues,
            capture["framework_file"] in expected_files,
            f"{label}: imported Jittor is not from receipt PYTHONPATH",
        )
    for source in (0, 1):
        for case, child in batches[f"placement-jittor-source{source}"][
            "children"
        ].items():
            require(
                issues,
                (child.get("framework") or {}).get("file") == capture["framework_file"],
                f"source{source}/{case}: Jittor source paths differ",
            )
    stats = {
        "capture_cases_completed": sum(row["completed"] for row in capture["cases"]),
        "capture_cases_passed": sum(row["pass"] for row in capture["cases"]),
        "capture_explicit_ad_rejections": sum(
            step["outcome"] == "explicit_external_ad_rejection"
            for row in capture["cases"]
            for step in row["steps"]
        ),
        "placement_children_completed": sum(
            child["completed"]
            for batch in batches.values()
            for child in batch["children"].values()
        ),
        "placement_children_passed": sum(
            child["pass"]
            for batch in batches.values()
            for child in batch["children"].values()
        ),
        "placement_pairs_passed": sum(row["pass"] for row in pairs),
        "placement_pairs_expected": 10,
        "all_pass": not issues,
    }
    return {
        "schema_version": 1,
        "generator": {
            "file": Path(__file__).name,
            "sha256": sha256(Path(__file__)),
            "numpy_version": np.__version__,
        },
        "expected_core": expected_core,
        "receipts": receipts,
        "capture": capture,
        "placement_batches": batches,
        "placement_pairs": pairs,
        "summary": stats,
        "issues": issues,
        "scope": "Independent finite analytic values plus two-way CUDA placement/ambient controls against separately executed genuine Torch. Saved driver-allocation checks precede host fetch. No claim about every autograd path, disconnected targets, arbitrary alias/pytree cases or NPU/ACL.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-core", default=EXPECTED_CORE)
    args = parser.parse_args()
    try:
        result = summarize(args.state.resolve(), args.expected_core)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        print(f"Not summarized: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["summary"], sort_keys=True))
    return 0 if result["summary"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
