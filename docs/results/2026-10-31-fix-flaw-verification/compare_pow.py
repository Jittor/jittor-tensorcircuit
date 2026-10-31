"""Compare pow_edges JSON evidence without importing either framework.

Torch references require exact observation-key parity (including gradients).
NumPy references compare forward value/loss only; extra candidate gradients are
explicitly excluded and are never counted as verified by NumPy.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def finite_number(value):
    return float(value) if np.isfinite(value) else None


def compare_observation(actual, expected, dtype, *, magnitude=False):
    issues = []
    detail = {}
    if actual.get("absent_gradient") or expected.get("absent_gradient"):
        return {"passed": False, "issues": ["Missing gradient is not numerical evidence"]}
    for key in ("shape", "dtype"):
        if actual.get(key) != expected.get(key):
            issues.append("%s mismatch: %r != %r" % (key, actual.get(key), expected.get(key)))
    rtol, atol = (3e-5, 3e-6) if dtype == "complex64" else (1e-10, 1e-10)
    if magnitude:
        # Tiny nonzero expected values must not be hidden by an absolute
        # tolerance when auditing underflow of otherwise representable powers.
        atol = 0.0
    detail.update(rtol=rtol, atol=atol)
    for component in ("real", "imag"):
        a = actual.get(component, {})
        e = expected.get(component, {})
        component_detail = {}
        mask_mismatch = False
        for mask in ("nan", "positive_inf", "negative_inf"):
            if a.get(mask) != e.get(mask):
                issues.append("%s %s mask mismatch" % (component, mask))
                mask_mismatch = True
        av, ev = a.get("values", []), e.get("values", [])
        if len(av) != len(ev):
            issues.append("%s value count mismatch" % component)
            detail[component] = component_detail
            continue
        expected_size = int(np.prod(expected.get("shape", []), dtype=np.int64))
        if len(ev) != expected_size:
            issues.append("%s reference shape/value count mismatch" % component)
        # None is the producer's lossless non-finite marker, not a zero.
        a_finite = np.asarray([value is not None for value in av], dtype=bool)
        e_finite = np.asarray([value is not None for value in ev], dtype=bool)
        if not np.array_equal(a_finite, e_finite):
            issues.append("%s finite mask mismatch" % component)
        finite = a_finite & e_finite
        aa = np.asarray([value for value, keep in zip(av, finite) if keep], dtype=np.float64)
        ee = np.asarray([value for value, keep in zip(ev, finite) if keep], dtype=np.float64)
        if aa.size:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                close = np.isclose(aa, ee, rtol=rtol, atol=atol)
                errors = np.abs(aa - ee)
                relatives = errors / np.maximum(np.abs(ee), np.finfo(np.float64).tiny)
            component_detail.update(
                finite_count=int(aa.size),
                finite_mismatches=int(np.count_nonzero(~close)),
                max_absolute_error=finite_number(errors.max()),
                max_relative_error=finite_number(relatives.max()),
            )
            if not bool(np.all(close)):
                issues.append("%s finite values exceed tolerance" % component)
        else:
            component_detail.update(finite_count=0, finite_mismatches=0,
                                    max_absolute_error=None, max_relative_error=None)
        a_sign = a.get("signbit", [])
        e_sign = e.get("signbit", [])
        # A signed-zero change is diagnostic only. Nonzero sign changes are
        # already checked by the numeric comparison and cannot escape here.
        component_detail["signbit_difference_indices"] = [
            i for i, (left, right) in enumerate(zip(a_sign, e_sign)) if left != right]
        component_detail["mask_mismatch"] = mask_mismatch
        detail[component] = component_detail
    return dict(detail, passed=not issues, issues=issues)


def keyed_cases(document):
    result = {}
    for row in document.get("cases", []):
        name = row["case"]["name"]
        if name in result:
            raise ValueError("Duplicate case name: " + name)
        result[name] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    candidates, references = keyed_cases(candidate), keyed_cases(reference)
    forward_only = reference.get("backend") == "numpy"
    if reference.get("backend") not in ("numpy", "torch"):
        parser.error("Reference must be independent Torch or forward-only NumPy evidence")
    global_issues = []
    if not candidate.get("complete") or not reference.get("complete"):
        global_issues.append("At least one input run is incomplete")
    if not candidates:
        global_issues.append("No candidate cases")
    if not forward_only and candidate.get("requested_device") != reference.get("requested_device"):
        global_issues.append("Candidate/reference requested devices differ")
    if reference.get("backend") == "torch" and reference.get("imports", {}).get("jittor"):
        global_issues.append("Torch oracle imported Jittor")
    if candidate.get("backend") == "jittor" and candidate.get("imports", {}).get("torch"):
        global_issues.append("Jittor candidate imported Torch")
    rows = []
    for name, actual in candidates.items():
        expected = references.get(name)
        row = {"name": name, "issues": [], "observations": {}}
        if expected is None:
            row["issues"].append("No identically named reference case")
        else:
            if actual.get("case") != expected.get("case"):
                row["issues"].append("Case inputs/options differ; scalar/tensor variants cannot substitute")
            if actual.get("status") != "completed" or expected.get("status") != "completed":
                row["issues"].append("A framework exception or incomplete case is not a pass")
            else:
                a_obs, e_obs = actual.get("observations", {}), expected.get("observations", {})
                if not forward_only and set(a_obs) != set(e_obs):
                    row["issues"].append("Observation keys differ")
                row["excluded_candidate_observations"] = sorted(set(a_obs) - set(e_obs))
                if forward_only and set(e_obs) != {"value", "loss"}:
                    row["issues"].append("NumPy reference must contain only value and loss")
                if not e_obs:
                    row["issues"].append("No reference observations")
                for key, expected_observation in e_obs.items():
                    if key not in a_obs:
                        row["issues"].append("Missing candidate observation " + key)
                        continue
                    comparison = compare_observation(a_obs[key], expected_observation,
                                                     actual["case"]["dtype"],
                                                     magnitude=name.startswith("magnitude/"))
                    row["observations"][key] = comparison
                    if not comparison["passed"]:
                        row["issues"].append("Observation failed: " + key)
        row["passed"] = not row["issues"]
        if not row["passed"]:
            row["candidate"] = actual
            row["reference"] = expected
        rows.append(row)
    failed = [row for row in rows if not row["passed"]]
    summary = {
        "candidate_backend": candidate.get("backend"),
        "reference_backend": reference.get("backend"),
        "candidate_device": candidate.get("requested_device"),
        "reference_device": reference.get("requested_device"),
        "scope": "forward_only_no_gradient_claim" if forward_only else "forward_and_recorded_derivatives",
        "candidate_cases": len(rows), "passing_cases": len(rows) - len(failed),
        "failing_cases": len(failed), "global_issues": global_issues,
        "reference_cases_not_selected": sorted(set(references) - set(candidates)),
        "passed": not failed and not global_issues,
    }
    output = {"schema": 1, "candidate_file": str(args.candidate.resolve()),
              "reference_file": str(args.reference.resolve()), "summary": summary,
              "cases": rows, "failed_case_names": [row["name"] for row in failed]}
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    for row in failed:
        print("FAIL " + row["name"] + ": " + "; ".join(row["issues"]))
    return int(not summary["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
