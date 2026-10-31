"""Summarize saved spectral probes without importing either framework.

Reads JSON only; NumPy is used for CPU-side comparison. Exact-repeat policy
controls are never graded as differentiable selected-projector cases. For the
nonzero diagonal cases, a separate closed-form oracle is recomputed from the
saved, dtype-rounded inputs rather than trusting status=ok or a probe's metrics.

Usage:
  python spectral_summary.py --jittor spectral-jittor.json \
      --torch spectral-torch.json --output spectral-summary.json
  python spectral_summary.py --self-test
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def array_from_json(record):
    real = np.asarray(record["real"], dtype=np.longdouble)
    if "imag" in record:
        result = real.astype(np.clongdouble)
        result += np.asarray(record["imag"], dtype=np.longdouble) * np.clongdouble(1j)
    else:
        result = real
    expected_shape = tuple(record["shape"])
    if result.shape != expected_shape:
        raise ValueError(f"Invalid array shape: {result.shape} != {expected_shape}")
    return result


def encoded_array(value):
    value = np.asarray(value)

    def part(values):
        numbers = [finite_number(number) for number in values.reshape(-1)]
        return np.asarray(numbers, dtype=object).reshape(values.shape).tolist()

    result = {"shape": list(value.shape), "real": part(value.real)}
    if np.iscomplexobj(value):
        result["imag"] = part(value.imag)
    return result


def finite_number(value):
    number = float(value)
    return number if np.isfinite(number) else str(value)


def magnitude(value):
    value = np.asarray(value)
    return np.sqrt(np.sum(np.abs(value) ** 2))


def compare(actual, reference):
    actual, reference = np.asarray(actual), np.asarray(reference)
    result = {"shape_match": actual.shape == reference.shape}
    if not result["shape_match"]:
        result.update(
            actual_shape=list(actual.shape), reference_shape=list(reference.shape)
        )
        return result
    result.update(
        actual_finite=bool(np.isfinite(actual).all()),
        reference_finite=bool(np.isfinite(reference).all()),
        actual_is_exact_zero=bool(np.all(actual == 0)),
        reference_is_exact_zero=bool(np.all(reference == 0)),
    )
    if not (result["actual_finite"] and result["reference_finite"]):
        return result
    difference = actual - reference
    actual_norm, reference_norm = magnitude(actual), magnitude(reference)
    result.update(
        max_abs=finite_number(np.max(np.abs(difference))),
        actual_l2=finite_number(actual_norm),
        reference_l2=finite_number(reference_norm),
        relative_l2=(
            finite_number(magnitude(difference) / reference_norm)
            if reference_norm != 0
            else None
        ),
        actual_over_reference_l2=(
            finite_number(actual_norm / reference_norm) if reference_norm != 0 else None
        ),
    )
    return result


def diagonal_oracle(case):
    """Largest-projector derivative at H=diag(a,b), 0<a<b.

    With d=b-a, w=C12, e=E12, c=C22-C11, delta=E22-E11:
      G12=w/d, G11=G22=0;
      HVP11=2*Re(conj(w)*e)/d**2, HVP22=-HVP11;
      HVP12=-(w*delta+c*e)/d**2.
    This is the Hermitian-projected input convention used by both probes.
    """
    h, c, e = (
        array_from_json(case["inputs"][key])
        for key in ("matrix", "weights", "direction")
    )
    if h.shape != (2, 2) or c.shape != (2, 2) or e.shape != (2, 2):
        raise ValueError("The independent diagonal oracle requires 2x2 inputs")
    for name, value in (("matrix", h), ("weights", c), ("direction", e)):
        if not np.array_equal(value, value.conj().T):
            raise ValueError(f"{name} is not exactly Hermitian")
    if h[0, 1] != 0 or h[1, 0] != 0:
        raise ValueError("The independent diagonal oracle requires diagonal H")
    a, b = h[0, 0].real, h[1, 1].real
    if not (0 < a < b):
        raise ValueError(
            "Expected distinct positive diagonal entries in ascending order"
        )
    gap = b - a
    dtype = (
        np.clongdouble if any(np.iscomplexobj(v) for v in (h, c, e)) else np.longdouble
    )
    projector = np.diag(np.array([0, 1], dtype=dtype))
    gradient = np.zeros((2, 2), dtype=dtype)
    gradient[0, 1] = c[0, 1] / gap
    gradient[1, 0] = gradient[0, 1].conjugate()
    hvp = np.zeros((2, 2), dtype=dtype)
    hvp[0, 0] = 2 * (c[0, 1].conjugate() * e[0, 1]).real / gap**2
    hvp[0, 1] = (
        -(c[0, 1] * (e[1, 1] - e[0, 0]) + (c[1, 1] - c[0, 0]) * e[0, 1]) / gap**2
    )
    hvp[1, 0] = hvp[0, 1].conjugate()
    hvp[1, 1] = -hvp[0, 0]
    eps = np.finfo(
        np.float64 if case["dtype"] in ("float64", "complex128") else np.float32
    ).eps
    threshold = 64 * np.longdouble(eps) * max(abs(a), abs(b))
    metadata = {
        "actual_gap": finite_number(gap),
        "input_based_core_threshold": finite_number(threshold),
        "gap_over_input_based_core_threshold": finite_number(gap / threshold),
        "input_gap_below_threshold": bool(gap <= threshold),
    }
    return metadata, {
        "loss": c[1, 1].real,
        "projector": projector,
        "gradient": gradient,
        "hvp": hvp,
    }


def source_gate(document, expected_backend):
    source = document.get("metadata", {}).get("source")
    after = document.get("source_after")
    comparable_git_source = (
        isinstance(source, dict)
        and isinstance(after, dict)
        and "revision" in source
        and "revision" in after
    )
    return {
        "backend_matches": document.get("backend") == expected_backend,
        "complete": document.get("complete") is True,
        "source_before": source,
        "source_after": after,
        "source_unchanged": source == after if comparable_git_source else None,
        "framework_file": document.get("metadata", {}).get("framework_file"),
        "requested_device": document.get("metadata", {}).get("requested_device"),
        "script_sha256": document.get("script_sha256"),
    }


def inspect_case(case, independent_reference=None):
    result = {
        "status": case.get("status"),
        "physical_device_checked_before_host_fetch": case.get(
            "physical_device_checked_before_host_fetch"
        )
        is True,
        "policy_control": case.get("policy_control") is True,
        "factor_reported_gap": case.get("factor_reported_gap"),
        "factor_reported_core_tolerance": case.get("factor_reported_core_tolerance"),
    }
    if case.get("status") != "ok":
        result.update(error_type=case.get("error_type"), error=case.get("error"))
        return result
    outputs = {name: array_from_json(value) for name, value in case["outputs"].items()}
    result["output_finite"] = {
        name: bool(np.isfinite(value).all()) for name, value in outputs.items()
    }
    if result["policy_control"]:
        result["classification"] = (
            "exact-repeat policy only; no unique selected-projector derivative"
        )
        return result
    reference = independent_reference
    if reference is None and case.get("reference") is not None:
        reference = {
            name: array_from_json(value) for name, value in case["reference"].items()
        }
    if reference is None:
        result["classification"] = "missing analytic reference"
        return result
    result["reference_kind"] = (
        "independent diagonal formula"
        if independent_reference is not None
        else "probe long-double analytic oracle"
    )
    result["oracle_errors"] = {
        name: compare(outputs[name], value) for name, value in reference.items()
    }
    if independent_reference is not None:
        result["actual_gradient"] = encoded_array(outputs["gradient"])
        result["actual_hvp"] = encoded_array(outputs["hvp"])
        if case.get("reference") is not None:
            result["probe_reference_vs_independent"] = {
                name: compare(array_from_json(case["reference"][name]), value)
                for name, value in reference.items()
            }
    return result


def index_cases(document):
    result = {}
    for case in document.get("cases", []):
        if case["name"] in result:
            raise ValueError(f"Duplicate case: {case['name']}")
        result[case["name"]] = case
    return result


def summarize(jittor, torch):
    documents = {"jittor": jittor, "torch": torch}
    indexes = {
        backend: index_cases(document) for backend, document in documents.items()
    }
    names = sorted(
        set(indexes["jittor"]) | set(indexes["torch"]),
        key=lambda name: ("/diagonal_" not in name, name),
    )
    result = {
        "schema_version": 1,
        "scope": "JSON-only CPU analysis; no aggregate numeric pass claim",
        "priority": "nonzero diagonal gaps; rotated near-degeneracy may also amplify factorization error",
        "source_gates": {
            backend: source_gate(document, backend)
            for backend, document in documents.items()
        },
        "same_probe_script": bool(jittor.get("script_sha256"))
        and jittor.get("script_sha256") == torch.get("script_sha256"),
        "same_case_names": set(indexes["jittor"]) == set(indexes["torch"]),
        "longdouble_mantissa_bits": int(np.finfo(np.longdouble).nmant),
        "cases": [],
    }
    for name in names:
        cases = {backend: index.get(name) for backend, index in indexes.items()}
        row = {
            "name": name,
            "both_present": all(case is not None for case in cases.values()),
        }
        present = [case for case in cases.values() if case is not None]
        first = present[0]
        row["input_hashes_match"] = (
            row["both_present"]
            and bool(first.get("input_sha256"))
            and len({case.get("input_sha256") for case in present}) == 1
        )
        row["input_arrays_match"] = row["both_present"] and all(
            np.array_equal(
                array_from_json(cases["jittor"]["inputs"][key]),
                array_from_json(cases["torch"]["inputs"][key]),
            )
            for key in ("matrix", "weights", "direction")
        )
        row["case_contract_matches"] = row["both_present"] and all(
            all(case.get(key) == first.get(key) for case in present)
            for key in ("operation", "dtype", "policy_control", "target_gap_ratios")
        )
        reference = None
        if "/diagonal_" in name and not first.get("policy_control"):
            metadata, reference = diagonal_oracle(first)
            row["independent_diagonal_oracle"] = {
                **metadata,
                "expected_gradient": encoded_array(reference["gradient"]),
                "expected_hvp": encoded_array(reference["hvp"]),
            }
        row["backends"] = {
            backend: (
                inspect_case(
                    case,
                    (
                        diagonal_oracle(case)[1]
                        if "/diagonal_" in name and not case.get("policy_control")
                        else None
                    ),
                )
                if case is not None
                else {"status": "missing"}
            )
            for backend, case in cases.items()
        }
        if (
            row["both_present"]
            and row["input_hashes_match"]
            and row["input_arrays_match"]
            and row["case_contract_matches"]
            and all(case.get("status") == "ok" for case in present)
        ):
            if first.get("policy_control"):
                row["cross_framework_comparison"] = (
                    "not graded: exact-repeat basis policy"
                )
            else:
                row["jittor_vs_torch"] = {
                    key: compare(
                        array_from_json(cases["jittor"]["outputs"][key]),
                        array_from_json(cases["torch"]["outputs"][key]),
                    )
                    for key in ("loss", "projector", "gradient", "hvp")
                }
        result["cases"].append(row)
    return result


def self_test():
    matrix = np.diag([1.0, 3.0]).astype(np.complex128)
    weights = np.array([[0.4, 0.31 + 0.23j], [0.31 - 0.23j, -0.15]])
    direction = np.array([[0.11, 0.27 + 0.17j], [0.27 - 0.17j, -0.11]])
    case = {
        "dtype": "complex128",
        "inputs": {
            name: encoded_array(value)
            for name, value in (
                ("matrix", matrix),
                ("weights", weights),
                ("direction", direction),
            )
        },
    }
    metadata, oracle = diagonal_oracle(case)
    np.testing.assert_allclose(
        oracle["gradient"],
        [[0, 0.155 + 0.115j], [0.155 - 0.115j, 0]],
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        oracle["hvp"],
        [[0.0614, 0.054175 + 0.036025j], [0.054175 - 0.036025j, -0.0614]],
        rtol=1e-14,
        atol=1e-14,
    )
    assert metadata["actual_gap"] == 2 and not metadata["input_gap_below_threshold"]
    assert compare(np.zeros((2, 2)), oracle["gradient"])["relative_l2"] == 1
    assert not compare(np.zeros((2, 2)), oracle["gradient"])["reference_is_exact_zero"]
    policy = inspect_case(
        {
            "status": "ok",
            "policy_control": True,
            "outputs": {"gradient": encoded_array(np.zeros((2, 2)))},
        }
    )
    assert "oracle_errors" not in policy
    assert inspect_case({"status": "exception", "error": "test"})["error"] == "test"
    nonfinite = encoded_array(np.array([np.nan, np.inf, -np.inf]))
    json.dumps(nonfinite, allow_nan=False)
    assert np.isnan(array_from_json(nonfinite)[0])
    assert not compare(array_from_json(nonfinite), np.ones(3))["actual_finite"]
    assert not {"jittor", "torch"}.intersection(sys.modules)
    print(json.dumps({"self_test": "passed", "frameworks_imported": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jittor", type=Path)
    parser.add_argument("--torch", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not all((args.jittor, args.torch, args.output)):
        parser.error("--jittor, --torch and --output are required")
    raw = {
        backend: path.read_bytes()
        for backend, path in (("jittor", args.jittor), ("torch", args.torch))
    }
    result = summarize(*(json.loads(raw[backend]) for backend in ("jittor", "torch")))
    assert not {"jittor", "torch"}.intersection(sys.modules)
    result["inputs"] = {
        backend: {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(raw[backend]).hexdigest(),
        }
        for backend, path in (("jittor", args.jittor), ("torch", args.torch))
    }
    result["summary_script_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "cases": len(result["cases"]),
                "all_probes_complete": all(
                    gate["complete"] for gate in result["source_gates"].values()
                ),
                "numeric_pass_claim": False,
            }
        )
    )


if __name__ == "__main__":
    main()
