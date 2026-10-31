"""Compare saved focused device observations; never import either framework."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw), {
        "file": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def array_equal(left, right):
    return all(left[key] == right[key] for key in ("dtype", "shape")) and all(
        left[part][key] == right[part][key]
        for part in ("real", "imag")
        for key in ("values", "nan", "positive_inf", "negative_inf")
    )


def device_summary(result, expected):
    observations = result["observations"]
    devices = {
        name: {
            "device_id": value["device"]["device_id"],
            "driver_allocation_device": value["device"]["driver_allocation_device"],
            "expected": expected,
            "matches": value["device"]["location"] in ("cuda", "device")
            and value["device"]["device_id"] == expected
            and value["device"]["driver_allocation_device"] == expected,
        }
        for name, value in observations.items()
    }
    ambient = result["case"]["current_device"]
    current = [result["current_before_operation"], result["current_after_operation"]]
    current += [
        value[key]
        for value in observations.values()
        for key in ("current_after_device_sync", "current_after_host_fetch")
    ]
    return {
        "observations": devices,
        "all_match": all(item["matches"] for item in devices.values()),
        "ambient_preserved": all(
            value["framework"] == ambient
            and value["driver"]["ordinal"] == ambient
            and value["driver"]["query_code"] == 0
            for value in current
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    documents, references, receipts = {}, {}, {}
    for backend in ("jittor", "torch"):
        documents[backend], references[backend] = read_json(
            args.state / f"focused-device-{backend}.json"
        )
        receipt, receipt_ref = read_json(
            args.state / f"focused-device-{backend}.done.json"
        )
        receipts[backend] = {
            **receipt_ref,
            **{
                key: receipt.get(key)
                for key in ("exit_code", "timeout", "source_unchanged")
            },
        }
    indexed = {
        backend: {entry["case"]["name"]: entry for entry in document["cases"]}
        for backend, document in documents.items()
    }
    assert set(indexed["jittor"]) == set(indexed["torch"])
    rows = []
    for name in indexed["jittor"]:
        entries = {backend: table[name] for backend, table in indexed.items()}
        results = {backend: entry["result"] for backend, entry in entries.items()}
        case = entries["jittor"]["case"]
        assert case == entries["torch"]["case"]
        assert all(
            entry["returncode"] == 0
            and not entry["timed_out"]
            and entry["result"]["status"] == "completed"
            for entry in entries.values()
        )
        observations = {
            backend: result["observations"] for backend, result in results.items()
        }
        devices = {
            backend: device_summary(result, case["source_device"])
            for backend, result in results.items()
        }
        row = {
            "name": name,
            "both_completed_without_exception": True,
            "devices": devices,
        }
        if case["suite"] == "pow":
            row["numeric_exact_matches"] = {
                label: array_equal(observations["jittor"][label], value)
                for label, value in observations["torch"].items()
            }
            row["value_and_gradient"] = {
                backend: {
                    label: {part: value[part]["values"] for part in ("real", "imag")}
                    for label, value in observed.items()
                    if label in ("value", "base_gradient")
                }
                for backend, observed in observations.items()
            }
            row["classification"] = (
                "numeric and placement control passed"
                if all(row["numeric_exact_matches"].values())
                and all(value["all_match"] for value in devices.values())
                else "placement mismatch despite matching numeric values"
            )
        else:
            assert array_equal(
                observations["jittor"]["input"], observations["torch"]["input"]
            )
            assert array_equal(
                observations["jittor"]["divisor"], observations["torch"]["divisor"]
            )
            x = observations["jittor"]["input"]["real"]["values"]
            y = observations["jittor"]["divisor"]["real"]["values"]
            defined = [index for index, divisor in enumerate(y) if divisor != 0]
            zero = [index for index, divisor in enumerate(y) if divisor == 0]
            expected = []
            for index in defined:
                dividend, divisor = x[index], y[index]
                if case["operation"] == "floor_divide":
                    expected.append(dividend // divisor)
                elif case["operation"] == "mod":
                    expected.append(dividend % divisor)
                else:
                    quotient = abs(dividend) // abs(divisor)
                    if (dividend < 0) != (divisor < 0):
                        quotient = -quotient
                    expected.append(dividend - quotient * divisor)
            row.update(
                nonzero_divisor_indices=defined,
                nonzero_divisor_expected=expected,
                zero_divisor_indices=zero,
                outputs={
                    backend: observed["value"]["real"]["values"]
                    for backend, observed in observations.items()
                },
                defined_values_match_oracle={
                    backend: [observed["value"]["real"]["values"][i] for i in defined]
                    == expected
                    for backend, observed in observations.items()
                },
                output_dtype_shape_match=array_equal(
                    {**observations["jittor"]["input"]},
                    {**observations["torch"]["input"]},
                )
                and all(
                    observed["value"]["dtype"] == "int64"
                    and observed["value"]["shape"] == [6]
                    for observed in observations.values()
                ),
                zero_divisor_numeric_parity_graded=False,
                classification="CUDA zero-divisor observations only; no exception in either framework",
            )
        rows.append(row)
    summary = {
        "schema": 1,
        "scope": "saved JSON only; native CUDA; CPU exception contract not inferred",
        "inputs": references,
        "receipts": receipts,
        "frameworks": {
            backend: next(iter(indexed[backend].values()))["result"]["framework"]
            for backend in indexed
        },
        "cases": rows,
        "summary": {
            "pow_cases": 2,
            "pow_numeric_exact_matches": sum(
                all(row["numeric_exact_matches"].values())
                for row in rows
                if "numeric_exact_matches" in row
            ),
            "jittor_pow_placement_failures": [
                row["name"]
                for row in rows
                if "numeric_exact_matches" in row
                and not row["devices"]["jittor"]["all_match"]
            ],
            "cuda_integer_zero_cases": 3,
            "zero_divisor_values_are_not_correctness_claims": True,
            "cpu_contract": "pending independent CPU results",
            "all_five_pass_claim": False,
        },
    }
    assert not {"jittor", "torch", "cupy"}.intersection(sys.modules)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary["summary"]))


if __name__ == "__main__":
    main()
