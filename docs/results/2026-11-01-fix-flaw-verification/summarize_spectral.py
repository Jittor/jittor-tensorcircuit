"""Audit complete saved spectral probes using only NumPy and the standard library.

Usage:
  python summarize_spectral.py --state /path/to/archived/state
  python summarize_spectral.py --self-test

Requires spectral-{jittor,torch}.json, their .done.json launcher receipts, and
spectral_probe.py in --state. No framework, GPU, subprocess, or live Git access.
No numerical aggregate pass claim: all oracle errors are retained. Exact-repeat
selected-projector controls are not differentiable-point correctness tests.
legacy_threshold is the old 64*eps construction, not the current core cutoff.
The physical-device gate audits the probe's saved pre-host-fetch assertions;
the probe does not export per-tensor driver allocation records.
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
        result.imag = np.asarray(record["imag"], dtype=np.longdouble)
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

    result = {"shape": list(value.shape), "dtype": str(value.dtype), "real": part(value.real)}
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
        "input_based_legacy_threshold": finite_number(threshold),
        "gap_over_input_based_legacy_threshold": finite_number(gap / threshold),
        "input_gap_below_legacy_threshold": bool(gap <= threshold),
    }
    return metadata, {
        "loss": c[1, 1].real,
        "projector": projector,
        "gradient": gradient,
        "hvp": hvp,
    }


INPUT_NAMES = ("matrix", "weights", "direction")
VALUE_NAMES = ("loss", "projector", "gradient", "hvp")
OUTPUT_NAMES = (*VALUE_NAMES, "spectrum")
CONTRACT_NAMES = ("operation", "dtype", "policy_control", "target_gap_ratios")
ORACLE_CONTRACT = (
    "2x2 largest projector analytic gradient/HVP, Hermitian-projected SPD domain"
)


def expected_cases():
    result = {}
    for operation in ("eigh", "svd"):
        for dtype in ("float32", "complex64", "complex128"):
            for label, ratio in (("below", 0.25), ("above", 4.0)):
                result[f"{operation}/{dtype}/{label}"] = dict(
                    operation=operation, dtype=dtype, policy_control=False,
                    target_gap_ratios=[ratio], shape=[2, 2])
        for label, ratios, shape, policy in (
            ("batch_below_above", [0.25, 4.0], [2, 2, 2], False),
            ("diagonal_below", [0.25], [2, 2], False),
            ("diagonal_above", [4.0], [2, 2], False),
            ("exact_repeat_policy", [0.0], [2, 2], True),
        ):
            result[f"{operation}/complex64/{label}"] = dict(
                operation=operation, dtype="complex64", policy_control=policy,
                target_gap_ratios=ratios, shape=shape)
    return result


def require(condition, errors, message):
    if not condition:
        errors.append(message)


def nonfinite_masks(value):
    array = np.asarray(value)
    result = {}
    for key, part in (("real", array.real), ("imag", array.imag)):
        result[key] = {
            "nan": np.isnan(part).tolist(),
            "posinf": np.isposinf(part).tolist(),
            "neginf": np.isneginf(part).tolist(),
        }
    return result


def full_compare(actual, reference):
    result = compare(actual, reference)
    result["actual_nonfinite_masks"] = nonfinite_masks(actual)
    result["reference_nonfinite_masks"] = nonfinite_masks(reference)
    result["nonfinite_masks_match"] = (
        result["shape_match"]
        and result["actual_nonfinite_masks"] == result["reference_nonfinite_masks"])
    if np.asarray(actual).ndim == 3 and result["shape_match"]:
        result["batch_members"] = [
            compare(a, b) for a, b in zip(actual, reference)]
    return result


def validate_array(record, shape, dtype, label, errors):
    require(isinstance(record, dict), errors, label + ": missing array")
    if not isinstance(record, dict):
        return None
    try:
        actual_dtype = np.dtype(record["dtype"])
        value = array_from_json(record)
        require(record["shape"] == list(shape), errors, label + ": wrong shape")
        if dtype is not None:
            require(actual_dtype == np.dtype(dtype), errors, label + ": wrong dtype")
        require(("imag" in record) == (actual_dtype.kind == "c"), errors,
                label + ": complex encoding does not match dtype")
        return value
    except (ValueError, KeyError, TypeError) as error:
        errors.append(f"{label}: invalid array: {error}")
        return None


def input_hash_audit(case, errors):
    decoded = []
    for key in INPUT_NAMES:
        record = case.get("inputs", {}).get(key)
        if not isinstance(record, dict):
            errors.append("input hash: missing " + key)
            return {"matches": False}
        try:
            decoded.append((array_from_json(record), np.dtype(record["dtype"])))
        except (ValueError, KeyError, TypeError) as error:
            errors.append("input hash: " + str(error))
            return {"matches": False}
    # The probe saved dtype names without byte-order metadata. Checking both
    # orders keeps archived JSON portable while still checking the actual bytes.
    hashes = {}
    for order in ("<", ">"):
        hashes[order] = hashlib.sha256(b"".join(
            np.asarray(value, dtype=dtype.newbyteorder(order)).tobytes(order="C")
            for value, dtype in decoded)).hexdigest()
    matched = [order for order, digest in hashes.items()
               if digest == case.get("input_sha256")]
    require(bool(matched), errors, "input_sha256 differs from serialized inputs")
    return {"recorded": case.get("input_sha256"), "recomputed": hashes,
            "matching_byte_orders": matched, "matches": bool(matched)}


def source_gate(document, receipt, expected_backend, probe_sha):
    errors = []
    metadata = document.get("metadata", {})
    source, after = metadata.get("source"), document.get("source_after")
    before = receipt.get("before", {})
    command = receipt.get("command", [])
    require(document.get("kind") == "cuda_spectral_boundary_diagnostic", errors,
            "unexpected probe kind")
    require(document.get("backend") == expected_backend, errors, "wrong backend")
    require(document.get("complete") is True, errors, "probe incomplete")
    require(document.get("script_sha256") == probe_sha, errors, "probe hash mismatch")
    require(document.get("oracle") == ORACLE_CONTRACT, errors, "oracle contract mismatch")
    require(receipt.get("exit_code") == 0 and receipt.get("timeout") is False,
            errors, "launcher did not finish successfully")
    require(receipt.get("source_unchanged") is True
            and before == receipt.get("after"), errors, "launcher source changed")
    for key in ("hardware_before", "hardware_after"):
        require(receipt.get(key, {}).get("boundary_valid") is True, errors,
                key + ": recorded hardware boundary invalid")
    require(isinstance(source, dict) and source == after, errors,
            "framework source metadata changed or missing")
    require(metadata.get("requested_device") == "cuda:0", errors,
            "unexpected requested device")
    require(metadata.get("cuda_visible_devices")
            == receipt.get("environment", {}).get("CUDA_VISIBLE_DEVICES"), errors,
            "CUDA visibility differs from launcher")
    require(bool(command) and document.get("executable") == command[0], errors,
            "interpreter differs from launcher command")
    require("--filter" not in command, errors, "filtered run is not a full 20-case run")
    try:
        require(command[command.index("--backend") + 1] == expected_backend,
                errors, "launcher backend mismatch")
        require(Path(command[command.index("--output") + 1]).name
                == f"spectral-{expected_backend}.json",
                errors, "launcher output mismatch")
        require(any(Path(part).name == "spectral_probe.py" for part in command),
                errors, "launcher did not invoke spectral_probe.py")
    except (ValueError, IndexError, TypeError):
        errors.append("launcher probe arguments missing")
    framework_file = metadata.get("framework_file")
    require(isinstance(framework_file, str), errors, "framework path missing")
    if isinstance(framework_file, str):
        require(Path(framework_file).parent.name == expected_backend, errors,
                "framework module directory does not match backend")
    if expected_backend == "jittor":
        for key, snapshot_key in (("revision", "core_head"), ("tree", "core_tree"),
                                  ("status", "core_status")):
            require(isinstance(source, dict)
                    and source.get(key) == before.get(snapshot_key)
                    and snapshot_key in before, errors,
                    "framework source differs from launcher " + snapshot_key)
        require(isinstance(source, dict) and source.get("status") == "",
                errors, "Jittor tracked source is dirty")
        root = source.get("root") if isinstance(source, dict) else None
        require(isinstance(root, str) and isinstance(framework_file, str)
                and Path(root) in Path(framework_file).parents, errors,
                "Jittor module not under recorded source root")
        require(metadata.get("flags", {}).get("use_cuda") == 1
                and metadata.get("flags", {}).get("auto_convert_64_to_32") == 0,
                errors, "Jittor CUDA/precision flags differ from probe contract")
    else:
        require(bool(metadata.get("cuda_runtime")), errors, "Torch CUDA runtime missing")
    return {
        "passed": not errors, "errors": errors, "source_before": source,
        "source_after": after, "source_unchanged": source == after,
        "framework_file": framework_file,
        "framework_version": metadata.get("framework_version"),
        "executable": document.get("executable"),
        "requested_device": metadata.get("requested_device"),
        "cuda_visible_devices": metadata.get("cuda_visible_devices"),
        "script_sha256": document.get("script_sha256"),
        "launcher_pinned_core": {key: before.get(key)
                                 for key in ("core_head", "core_tree", "core_status")},
        "launcher_runtime_hashes": before.get("runtime_hashes"),
        "launcher_hardware_before": receipt.get("hardware_before"),
        "launcher_hardware_after": receipt.get("hardware_after"),
        "longdouble_mantissa_bits": document.get("oracle_longdouble_mantissa_bits"),
    }


def inspect_case(case, backend, expected):
    issues = []
    result = {
        "status": case.get("status"),
        "policy_control": case.get("policy_control") is True,
        "physical_device_checked_before_host_fetch":
            case.get("physical_device_checked_before_host_fetch") is True,
        "factor_reported_gap": case.get("factor_reported_gap"),
        "factor_reported_legacy_threshold":
            case.get("factor_reported_legacy_threshold"),
        "spectra": case.get("spectra"),
        "probe_oracle_errors": case.get("oracle_errors"),
    }
    require(expected is not None, issues, "unexpected case name")
    if expected is None:
        result.update(structural_gate_passed=False, structural_errors=issues)
        return result
    for key in CONTRACT_NAMES:
        require(case.get(key) == expected[key], issues, "wrong contract: " + key)
    shape, dtype = expected["shape"], expected["dtype"]
    for key in INPUT_NAMES:
        value = validate_array(case.get("inputs", {}).get(key), shape, dtype,
                               "inputs/" + key, issues)
        if value is not None:
            require(bool(np.isfinite(value).all()), issues, "nonfinite input: " + key)
    result["input_hash"] = input_hash_audit(case, issues)
    require(case.get("status") == "ok", issues, "case execution failed")
    require(result["physical_device_checked_before_host_fetch"], issues,
            "physical-device assertion was not recorded as passed")
    if case.get("status") != "ok":
        result.update(error_type=case.get("error_type"), error=case.get("error"),
                      structural_gate_passed=False, structural_errors=issues)
        return result
    outputs = {}
    real_dtype = "float64" if dtype == "complex128" else "float32"
    output_schema = {
        "loss": ([], real_dtype),
        "projector": (shape, dtype), "gradient": (shape, dtype), "hvp": (shape, dtype),
        # Jittor currently keeps complex spectrum storage; Torch returns real.
        "spectrum": (shape[:-1], dtype if backend == "jittor" else real_dtype),
    }
    result["output_schema"] = {}
    for key in OUTPUT_NAMES:
        record = case.get("outputs", {}).get(key)
        out_shape, out_dtype = output_schema[key]
        result["output_schema"][key] = {
            "recorded_shape": record.get("shape") if isinstance(record, dict) else None,
            "recorded_dtype": record.get("dtype") if isinstance(record, dict) else None,
            "expected_shape": out_shape, "expected_dtype": out_dtype}
        value = validate_array(record, out_shape, out_dtype, "outputs/" + key, issues)
        if value is not None:
            outputs[key] = value
    result["output_finite"] = {
        key: bool(np.isfinite(value).all()) for key, value in outputs.items()}
    result["output_nonfinite_masks"] = {
        key: nonfinite_masks(value) for key, value in outputs.items()}
    result["actual_gradient"] = case.get("outputs", {}).get("gradient")
    result["actual_hvp"] = case.get("outputs", {}).get("hvp")
    if result["policy_control"]:
        require(case.get("reference") is None, issues, "policy control has unique oracle")
        require(case.get("oracle_errors") is None, issues, "policy control was numerically graded")
        result["classification"] = (
            "policy-only observation: exact-repeat selected-projector derivative "
            "is not unique; finite/zero outputs do not prove derivative correctness")
    else:
        references = {}
        reference_records = case.get("reference")
        require(isinstance(reference_records, dict), issues, "analytic reference missing")
        if isinstance(reference_records, dict):
            for key in VALUE_NAMES:
                record = reference_records.get(key)
                ref_shape = [] if key == "loss" else shape
                value = validate_array(record, ref_shape, None, "reference/" + key, issues)
                if value is not None:
                    references[key] = value
                    kind = np.dtype(record["dtype"]).kind
                    expected_kind = "f" if key == "loss" or dtype == "float32" else "c"
                    require(kind == expected_kind, issues, "reference dtype kind: " + key)
                    require(bool(np.isfinite(value).all()), issues, "nonfinite reference: " + key)
        result["reference_kind"] = "saved widened analytic oracle (JSON floats)"
        result["oracle_errors"] = {
            key: full_compare(outputs[key], reference)
            for key, reference in references.items() if key in outputs}
        result["nonzero_gap_zero_derivative_observations"] = []
        for member, spectrum in enumerate(case.get("spectra", [])):
            observation = {"member": member, "actual_gap": spectrum.get("actual_gap")}
            for key in ("gradient", "hvp"):
                if key in outputs and key in references:
                    actual = outputs[key][member] if len(shape) == 3 else outputs[key]
                    reference = references[key][member] if len(shape) == 3 else references[key]
                    observation[key + "_exact_zero"] = bool(np.all(actual == 0))
                    observation[key + "_reference_nonzero"] = bool(np.any(reference != 0))
            result["nonzero_gap_zero_derivative_observations"].append(observation)
        result["zero_observation_causality_limit"] = (
            "The probe did not export the current residual tolerance or keep mask; "
            "an exact-zero derivative is an observation, not direct mask instrumentation")
        require(isinstance(case.get("oracle_errors"), dict)
                and set(case["oracle_errors"]) == set(VALUE_NAMES),
                issues, "probe oracle_errors does not contain all four outputs")
        if "/diagonal_" in case["name"]:
            try:
                diagonal_metadata, independent = diagonal_oracle(case)
                result["independent_diagonal_oracle"] = {
                    **diagonal_metadata,
                    "expected_gradient": encoded_array(independent["gradient"]),
                    "expected_hvp": encoded_array(independent["hvp"])}
                result["independent_diagonal_errors"] = {
                    key: full_compare(outputs[key], reference)
                    for key, reference in independent.items() if key in outputs}
                result["saved_reference_vs_independent"] = {
                    key: full_compare(references[key], reference)
                    for key, reference in independent.items() if key in references}
            except (ValueError, KeyError, TypeError) as error:
                issues.append("independent diagonal oracle: " + str(error))
        result["classification"] = (
            "nonzero-gap numeric diagnostic; read full oracle_errors, "
            "not status=ok; no aggregate or tolerance-based pass claim")
    result.update(structural_gate_passed=not issues, structural_errors=issues)
    return result


def index_cases(document):
    result = {}
    for case in document.get("cases", []):
        if case["name"] in result:
            raise ValueError("Duplicate case: " + case["name"])
        result[case["name"]] = case
    return result


def summarize(documents, receipts, probe_sha):
    expected = expected_cases()
    indexes = {backend: index_cases(document) for backend, document in documents.items()}
    gates = {backend: source_gate(document, receipts[backend], backend, probe_sha)
             for backend, document in documents.items()}
    corpus_errors = []
    for backend, index in indexes.items():
        require(set(index) == set(expected), corpus_errors,
                backend + ": not the expected complete 20-case matrix")
        document = documents[backend]
        require(document.get("completed_cases")
                == sum(row.get("status") == "ok" for row in index.values()),
                corpus_errors, backend + ": completed_cases count mismatch")
        require(document.get("exception_cases")
                == sum(row.get("status") == "exception" for row in index.values()),
                corpus_errors, backend + ": exception_cases count mismatch")
    j_receipt, t_receipt = receipts["jittor"], receipts["torch"]
    require(j_receipt.get("before") == t_receipt.get("before"), corpus_errors,
            "framework subprocesses did not use the same frozen workspace snapshot")
    require(documents["jittor"].get("oracle") == documents["torch"].get("oracle"),
            corpus_errors, "oracle contract differs between frameworks")
    rows = []
    for name in sorted(set(expected) | set(indexes["jittor"]) | set(indexes["torch"]),
                       key=lambda item: ("/diagonal_" not in item, item)):
        cases = {backend: index.get(name) for backend, index in indexes.items()}
        present = all(case is not None for case in cases.values())
        row = {"name": name, "both_present": present, "backends": {}}
        for backend, case in cases.items():
            row["backends"][backend] = (
                inspect_case(case, backend, expected.get(name)) if case is not None
                else {"status": "missing", "structural_gate_passed": False,
                      "structural_errors": ["missing case"]})
        row["case_contract_matches"] = present and all(
            cases["jittor"].get(key) == cases["torch"].get(key) for key in CONTRACT_NAMES)
        row["input_hashes_match"] = (
            present and bool(cases["jittor"].get("input_sha256"))
            and cases["jittor"].get("input_sha256") == cases["torch"].get("input_sha256"))
        try:
            row["input_arrays_match"] = present and all(
                np.array_equal(array_from_json(cases["jittor"]["inputs"][key]),
                               array_from_json(cases["torch"]["inputs"][key]))
                and cases["jittor"]["inputs"][key]["dtype"]
                == cases["torch"]["inputs"][key]["dtype"] for key in INPUT_NAMES)
        except (ValueError, KeyError, TypeError):
            row["input_arrays_match"] = False
        row["comparison_eligible"] = (
            all(gate["passed"] for gate in gates.values()) and not corpus_errors
            and row["case_contract_matches"] and row["input_hashes_match"]
            and row["input_arrays_match"]
            and all(info["structural_gate_passed"] for info in row["backends"].values()))
        if row["comparison_eligible"]:
            if cases["jittor"].get("policy_control"):
                row["cross_framework_comparison"] = "not graded: exact-repeat basis policy"
            else:
                row["jittor_vs_torch"] = {
                    key: full_compare(array_from_json(cases["jittor"]["outputs"][key]),
                                      array_from_json(cases["torch"]["outputs"][key]))
                    for key in VALUE_NAMES}
        rows.append(row)
    structural = (not corpus_errors and all(gate["passed"] for gate in gates.values())
                  and all(row["comparison_eligible"] for row in rows))
    return {
        "schema_version": 2,
        "scope": "Complete saved CUDA spectral probes; NumPy/stdlib JSON-only audit",
        "numeric_pass_claim": False,
        "legacy_threshold_note": "Historical 64*eps input construction, NOT current core cutoff",
        "physical_device_evidence": (
            "Audits recorded pre-host-fetch materialized tensor location/device_id assertions; "
            "no per-tensor driver allocation records were exported or rechecked"),
        "derivative_scope": (
            "Hermitian-projected positive-definite 2x2 inputs, selected largest "
            "projector; not unrestricted SVD perturbations or full beta acceptance"),
        "source_gates": gates, "corpus_errors": corpus_errors,
        "structural_audit_passed": structural,
        "case_count": len(rows),
        "expected_numeric_cases": 18, "expected_policy_controls": 2,
        "longdouble_mantissa_bits": int(np.finfo(np.longdouble).nmant),
        "cases": rows,
    }


def self_test():
    import copy

    matrix = np.diag([1.0, 3.0]).astype(np.complex128)
    weights = np.array([[0.4, 0.31 + 0.23j], [0.31 - 0.23j, -0.15]])
    direction = np.array([[0.11, 0.27 + 0.17j], [0.27 - 0.17j, -0.11]])
    inputs = {name: encoded_array(value) for name, value in
              zip(INPUT_NAMES, (matrix, weights, direction))}
    case = {"dtype": "complex128", "inputs": inputs,
            "input_sha256": hashlib.sha256(b"".join(
                value.tobytes() for value in (matrix, weights, direction))).hexdigest()}
    metadata, oracle = diagonal_oracle(case)
    np.testing.assert_allclose(oracle["gradient"],
        [[0, 0.155 + 0.115j], [0.155 - 0.115j, 0]], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(oracle["hvp"],
        [[0.0614, 0.054175 + 0.036025j], [0.054175 - 0.036025j, -0.0614]],
        rtol=1e-14, atol=1e-14)
    assert metadata["actual_gap"] == 2 and not metadata["input_gap_below_legacy_threshold"]
    assert compare(np.zeros((2, 2)), oracle["gradient"])["relative_l2"] == 1
    assert len(expected_cases()) == 20
    errors = []
    assert input_hash_audit(case, errors)["matches"] and not errors
    tampered = copy.deepcopy(case)
    tampered["inputs"]["matrix"]["real"][0][0] = 9
    errors = []
    assert not input_hash_audit(tampered, errors)["matches"] and errors
    errors = []
    validate_array(inputs["matrix"], [3, 3], "complex64", "test", errors)
    assert len(errors) == 2
    nonfinite = encoded_array(np.array([np.nan, np.inf, -np.inf]))
    json.dumps(nonfinite, allow_nan=False)
    result = full_compare(array_from_json(nonfinite), np.ones(3))
    assert not result["actual_finite"] and not result["nonfinite_masks_match"]
    complex_nonfinite = np.array([1 + 0j])
    complex_nonfinite.imag = np.inf
    recovered = array_from_json(encoded_array(complex_nonfinite))
    assert recovered.real[0] == 1 and np.isposinf(recovered.imag[0])
    name = "eigh/complex64/exact_repeat_policy"
    spec = expected_cases()[name]
    policy = dict(name=name, **{key: spec[key] for key in CONTRACT_NAMES},
                  status="ok", physical_device_checked_before_host_fetch=True,
                  reference=None, oracle_errors=None)
    policy["inputs"] = {key: encoded_array(np.eye(2, dtype="complex64")) for key in INPUT_NAMES}
    policy["input_sha256"] = hashlib.sha256(
        np.eye(2, dtype="complex64").tobytes() * 3).hexdigest()
    policy["outputs"] = {
        "loss": encoded_array(np.asarray(1, dtype="float32")),
        **{key: encoded_array(np.zeros((2, 2), dtype="complex64"))
           for key in ("projector", "gradient", "hvp")},
        "spectrum": encoded_array(np.ones(2, dtype="complex64"))}
    observed = inspect_case(policy, "jittor", spec)
    assert observed["structural_gate_passed"] and "oracle_errors" not in observed
    policy["status"] = "exception"
    assert not inspect_case(policy, "jittor", spec)["structural_gate_passed"]
    source = {"revision": "fixed-head", "tree": "fixed-tree",
              "root": "/fixture/core", "status": ""}
    document = {
        "kind": "cuda_spectral_boundary_diagnostic", "backend": "jittor",
        "complete": True, "script_sha256": "probe-hash", "oracle": ORACLE_CONTRACT,
        "executable": "/fixture/python", "source_after": source,
        "metadata": {"source": source, "framework_file": "/fixture/core/python/jittor/__init__.py",
                     "requested_device": "cuda:0", "cuda_visible_devices": "0,1",
                     "flags": {"use_cuda": 1, "auto_convert_64_to_32": 0}}}
    snapshot = {"core_head": "fixed-head", "core_tree": "fixed-tree", "core_status": ""}
    receipt = {
        "exit_code": 0, "timeout": False, "source_unchanged": True,
        "before": snapshot, "after": snapshot,
        "hardware_before": {"boundary_valid": True},
        "hardware_after": {"boundary_valid": True},
        "environment": {"CUDA_VISIBLE_DEVICES": "0,1"},
        "command": ["/fixture/python", "-B", "/fixture/spectral_probe.py",
                    "--backend", "jittor", "--output", "/fixture/spectral-jittor.json"]}
    assert source_gate(document, receipt, "jittor", "probe-hash")["passed"]
    changed = copy.deepcopy(receipt)
    changed["after"] = dict(changed["before"], core_tree="other-tree")
    assert not source_gate(document, changed, "jittor", "probe-hash")["passed"]
    assert not source_gate(document, receipt, "jittor", "other-hash")["passed"]
    try:
        index_cases({"cases": [{"name": "x"}, {"name": "x"}]})
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate cases accepted")
    assert not {"jittor", "torch"}.intersection(sys.modules)
    print(json.dumps({"self_test": "passed", "frameworks_imported": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.state is None:
        parser.error("--state is required")
    state = args.state.resolve()
    output = args.output or state / "spectral-summary.json"
    artifacts, documents, receipts = {}, {}, {}
    for backend in ("jittor", "torch"):
        for suffix, target in ((".json", documents), (".done.json", receipts)):
            path = state / ("spectral-" + backend + suffix)
            raw = path.read_bytes()
            target[backend] = json.loads(raw)
            artifacts[path.name] = {"sha256": hashlib.sha256(raw).hexdigest(),
                                    "bytes": len(raw)}
        if documents[backend].get("complete") is not True:
            raise RuntimeError(backend + " probe incomplete; wait for both complete receipts")
    probe = (state / "spectral_probe.py").read_bytes()
    probe_sha = hashlib.sha256(probe).hexdigest()
    artifacts["spectral_probe.py"] = {"sha256": probe_sha, "bytes": len(probe)}
    result = summarize(documents, receipts, probe_sha)
    assert not {"jittor", "torch"}.intersection(sys.modules)
    result["artifacts"] = artifacts
    result["summary_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["frameworks_imported"] = False
    with output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "cases": result["case_count"],
                      "structural_audit_passed": result["structural_audit_passed"],
                      "numeric_pass_claim": False, "frameworks_imported": False}))
    return 0 if result["structural_audit_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

