"""Small CUDA spectral-gap probes, one framework per interpreter.

The matrix argument is projected onto the Hermitian subspace in BOTH paths.
On positive-definite 2x2 inputs the largest left-singular projector equals the
largest eigenprojector. This supplies the same independent, long-double analytic
loss/gradient/HVP oracle for eigh and SVD; it is not a test of unrestricted SVD
perturbations. Nonzero gaps on either side of the b930 fixed legacy_threshold
are differentiable. Legacy-threshold fields and below/above labels refer only to
that historical 64*eps construction, NOT the current measured-residual cutoff.
Exact repeated spectra have no unique selected projector derivative and are
policy controls, never reported as correctness bugs.

Examples (activate the appropriate isolated environment before first import):
  python spectral_probe.py --backend jittor --output /new/path/jittor.json
  python spectral_probe.py --backend torch --output /new/path/torch.json

All cases continue after a case exception. ``status=ok`` means completed, NOT
gradient agreement; inspect oracle_errors and actual_gap_over_legacy_threshold.
There is no timing or aggregate performance/pass claim in this diagnostic.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

import numpy as np


def json_array(value):
    array = np.asarray(value)

    def real_data(part):
        flat = []
        for number in np.asarray(part).reshape(-1):
            number = float(number)
            flat.append(number if np.isfinite(number) else str(number))
        return np.asarray(flat, dtype=object).reshape(array.shape).tolist()

    result = {"shape": list(array.shape), "dtype": str(array.dtype),
              "real": real_data(array.real)}
    if np.iscomplexobj(array):
        result["imag"] = real_data(array.imag)
    return result


def git_metadata(module):
    directory = Path(module.__file__).resolve().parent

    def git(*arguments):
        return subprocess.check_output(
            ["git", "-C", str(directory), *arguments], text=True,
            stderr=subprocess.PIPE).strip()

    try:
        return {"revision": git("rev-parse", "HEAD"),
                "tree": git("rev-parse", "HEAD^{tree}"),
                "root": git("rev-parse", "--show-toplevel"),
                "status": git("status", "--porcelain", "--untracked-files=no")}
    except subprocess.CalledProcessError as error:
        # An installed genuine torch wheel normally has no Git repository.
        return {"git_available": False, "reason": error.stderr.strip()}


def hermitian(array):
    return (array + array.conj().swapaxes(-1, -2)) / 2


def make_member(dtype, gap_ratio, phase_offset=0.0):
    complex_input = dtype.startswith("complex")
    wide_dtype = np.clongdouble if complex_input else np.longdouble
    real_dtype = np.float64 if dtype == "complex128" else np.float32
    eps = np.finfo(real_dtype).eps
    # Legacy b930 fixed threshold (size=2), at spectral scale approximately 1.
    target_tolerance = np.longdouble(64) * np.longdouble(eps)
    gap = np.longdouble(gap_ratio) * target_tolerance
    theta = np.longdouble("0.47")
    phase = np.longdouble("0.63") + np.longdouble(phase_offset)
    offdiag = np.sin(theta)
    if complex_input:
        offdiag = offdiag * (np.cos(phase) + 1j * np.sin(phase))
    axis = np.array([[-np.cos(theta), offdiag],
                     [np.conj(offdiag), np.cos(theta)]], dtype=wide_dtype)
    matrix = (np.eye(2, dtype=wide_dtype) + gap * axis / 2).astype(dtype)
    imaginary = 0.23j if complex_input else 0.0
    weights = np.array([[0.4, 0.31 + imaginary],
                        [0.31 - imaginary, -0.15]], dtype=dtype)
    imaginary_direction = 0.17j if complex_input else 0.0
    direction = np.array([[0.11, 0.27 + imaginary_direction],
                          [0.27 - imaginary_direction, -0.11]], dtype=dtype)
    return matrix, weights, direction


def make_cases():
    cases = []
    for operation in ("eigh", "svd"):
        for dtype in ("float32", "complex64", "complex128"):
            for label, ratio in (("below", 0.25), ("above", 4.0)):
                matrix, weights, direction = make_member(dtype, ratio)
                cases.append({"name": f"{operation}/{dtype}/{label}",
                              "operation": operation, "dtype": dtype,
                              "policy_control": False, "target_gap_ratios": [ratio],
                              "matrix": matrix, "weights": weights,
                              "direction": direction})
        members = [make_member("complex64", ratio, phase_offset=offset)
                   for ratio, offset in ((0.25, 0.0), (4.0, 0.21))]
        cases.append({"name": f"{operation}/complex64/batch_below_above",
                      "operation": operation, "dtype": "complex64",
                      "policy_control": False, "target_gap_ratios": [0.25, 4.0],
                      "matrix": np.stack([item[0] for item in members]),
                      "weights": np.stack([item[1] for item in members]),
                      "direction": np.stack([item[2] for item in members])})
        # Exact binary diagonal gaps isolate the backward threshold from
        # eigenvector/eigenvalue rounding of a rotated, ill-conditioned input.
        for label, ratio in (("below", 0.25), ("above", 4.0)):
            _, weights, direction = make_member("complex64", ratio)
            gap = ratio * 64 * np.finfo(np.float32).eps
            matrix = np.diag([1.0, 1.0 + gap]).astype("complex64")
            cases.append({"name": f"{operation}/complex64/diagonal_{label}",
                          "operation": operation, "dtype": "complex64",
                          "policy_control": False, "target_gap_ratios": [ratio],
                          "matrix": matrix, "weights": weights,
                          "direction": direction})
        matrix, weights, direction = make_member("complex64", 0.0)
        cases.append({"name": f"{operation}/complex64/exact_repeat_policy",
                      "operation": operation, "dtype": "complex64",
                      "policy_control": True, "target_gap_ratios": [0.0],
                      "matrix": matrix, "weights": weights,
                      "direction": direction})
    return cases


def analytic_member(matrix, weights, direction, dtype):
    """Closed-form derivative of tr(C P_+(H)), in the Hermitian tangent space.

    D=H-tr(H)I/2, r=sqrt(tr(D^2)/2), P_+=(I+D/r)/2.
    G=C0/(2r)-tr(CD)D/(4r^3); differentiate G along E for the HVP.
    All arithmetic here uses the actual dtype-rounded matrix, widened first.
    """
    wide_dtype = np.clongdouble if np.iscomplexobj(matrix) else np.longdouble
    h = hermitian(matrix.astype(wide_dtype))
    c = hermitian(weights.astype(wide_dtype))
    e = hermitian(direction.astype(wide_dtype))
    identity = np.eye(2, dtype=wide_dtype)
    center = np.trace(h).real / 2
    d = h - center * identity
    c0 = c - np.trace(c).real * identity / 2
    e0 = e - np.trace(e).real * identity / 2
    r = np.sqrt(np.sum(np.abs(d) ** 2) / 2)
    eps = np.finfo(np.float64 if dtype == "complex128" else np.float32).eps
    tolerance = np.longdouble(64) * eps * max(abs(center - r), abs(center + r))
    metadata = {"actual_gap": float(2 * r), "legacy_threshold": float(tolerance),
                "actual_gap_over_legacy_threshold": float(2 * r / tolerance),
                "positive_definite": bool(center > r),
                "spectrum_analytic": [float(center - r), float(center + r)]}
    if r == 0:
        return metadata, None
    alpha = np.sum(c.conj() * d).real
    d_alpha = np.sum(c.conj() * e0).real
    dr = np.sum(d.conj() * e0).real / (2 * r)
    projector = (identity + d / r) / 2
    gradient = c0 / (2 * r) - alpha * d / (4 * r ** 3)
    hvp = (-c0 * dr / (2 * r ** 2)
           - (d_alpha * d + alpha * e0) / (4 * r ** 3)
           + 3 * alpha * d * dr / (4 * r ** 4))
    loss = np.sum(c.conj() * projector).real
    return metadata, {"loss": loss, "projector": projector,
                      "gradient": gradient, "hvp": hvp}


def oracle(case):
    matrix, weights, direction = (case[key] for key in ("matrix", "weights", "direction"))
    batched = matrix.ndim == 3
    members = zip(matrix, weights, direction) if batched else [(matrix, weights, direction)]
    metadata, references = [], []
    for a, c, e in members:
        info, reference = analytic_member(a, c, e, case["dtype"])
        metadata.append(info)
        references.append(reference)
    if any(reference is None for reference in references):
        return metadata, None
    result = {"loss": sum(reference["loss"] for reference in references)}
    for key in ("projector", "gradient", "hvp"):
        result[key] = (np.stack([reference[key] for reference in references])
                       if batched else references[0][key])
    return metadata, result


def errors(actual, reference):
    actual = np.asarray(actual)
    reference = np.asarray(reference)
    if actual.shape != reference.shape:
        return {"shape_match": False, "actual": list(actual.shape),
                "reference": list(reference.shape)}
    finite = bool(np.isfinite(actual).all() and np.isfinite(reference).all())
    result = {"shape_match": True, "all_finite": finite}
    if not finite:
        result.update(max_abs=None, relative_l2=None)
        return result
    difference = actual - reference
    norm = np.sqrt(np.sum(np.abs(reference) ** 2))
    result.update(max_abs=float(np.max(np.abs(difference))),
                  reference_l2=float(norm),
                  relative_l2=float(np.sqrt(np.sum(np.abs(difference) ** 2)) / norm)
                  if norm != 0 else None)
    return result


def initialize(backend):
    if {"jittor", "torch"}.intersection(sys.modules):
        raise RuntimeError("A fresh, single-framework interpreter is required")
    if backend == "jittor":
        import jittor as framework
        framework.flags.use_cuda = 1
        framework.flags.auto_convert_64_to_32 = 0
        framework.set_device(0)
        metadata = {"flags": {key: getattr(framework.flags, key) for key in
                    ("use_cuda", "auto_convert_64_to_32", "missing_grad_error",
                     "auto_flush_ops", "lazy_execution")},
                    "cache_path": framework.compiler.cache_path}
    else:
        import torch as framework
        if not framework.cuda.is_available():
            raise RuntimeError("Genuine PyTorch CUDA is required")
        framework.cuda.set_device(0)
        framework.backends.cuda.matmul.allow_tf32 = False
        framework.backends.cudnn.allow_tf32 = False
        framework.set_num_threads(1)
        metadata = {"cuda_runtime": framework.version.cuda,
                    "device_name": framework.cuda.get_device_name(0),
                    "device_properties": str(framework.cuda.get_device_properties(0))}
    if "jittor" in sys.modules and "torch" in sys.modules:
        raise RuntimeError("Framework imports must not share an interpreter")
    metadata.update(framework_file=framework.__file__,
                    framework_version=str(framework.__version__),
                    source=git_metadata(framework), requested_device="cuda:0",
                    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    return framework, metadata


def execute_case(framework, backend, case):
    def tensor(data, trainable=False):
        if backend == "jittor":
            value = framework.array(data, dtype=case["dtype"])
            return value.start_grad() if trainable else value.stop_grad()
        return framework.tensor(data, dtype=getattr(framework, case["dtype"]),
                                device="cuda:0", requires_grad=trainable)

    def adjoint(value):
        return value.transpose(-1, -2).conj()

    x = tensor(case["matrix"], True)
    c = tensor(case["weights"])
    direction = tensor(case["direction"])
    h = (x + adjoint(x)) * 0.5
    if case["operation"] == "eigh":
        spectrum, vectors = framework.linalg.eigh(h)
        vector = vectors[..., :, -1:]
    else:
        vectors, spectrum, _ = framework.linalg.svd(h, full_matrices=False)
        vector = vectors[..., :, :1]
    projector = vector @ adjoint(vector)
    loss = (vector.conj() * (c @ vector)).real.sum()
    if backend == "jittor":
        gradient = framework.grad(loss, x)
        hvp = framework.grad((gradient * direction.conj()).real.sum(), x)
    else:
        gradient = framework.autograd.grad(loss, x, create_graph=True)[0]
        hvp = framework.autograd.grad((gradient * direction.conj()).real.sum(), x)[0]
    outputs = {"loss": loss, "projector": projector,
               "gradient": gradient, "hvp": hvp, "spectrum": spectrum}
    all_tensors = [x, c, direction, *outputs.values()]
    if backend == "jittor":
        framework.sync(all_tensors, device_sync=True, weak_sync=False)
        locations = [str(value.location()) for value in all_tensors]
        if any(location != "device" for location in locations):
            raise AssertionError(f"Host fallback: {locations}")
        if any(int(value.device_id) != 0 for value in all_tensors):
            raise AssertionError("Tensor was not on logical CUDA device 0")
        if any(str(value.dtype) != case["dtype"] for value in (x, gradient, hvp)):
            raise AssertionError("Input/gradient/HVP dtype changed")
        arrays = {key: np.array(value.numpy(), copy=True) for key, value in outputs.items()}
    else:
        framework.cuda.synchronize(0)
        if any(value.device.type != "cuda" or value.device.index != 0 for value in all_tensors):
            raise AssertionError("Tensor was not on logical CUDA device 0")
        if any(value.dtype != getattr(framework, case["dtype"]) for value in (x, gradient, hvp)):
            raise AssertionError("Input/gradient/HVP dtype changed")
        arrays = {key: value.detach().cpu().numpy().copy() for key, value in outputs.items()}
    # Jittor's scalar storage may be (1,) although the mathematical loss is scalar.
    if arrays["loss"].size != 1:
        raise AssertionError("Expected one scalar loss")
    arrays["loss"] = arrays["loss"].reshape(())
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("jittor", "torch"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--filter", default="", help="Optional case-name substring")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cases = [case for case in make_cases() if args.filter in case["name"]]
    if not cases:
        parser.error("No selected cases")
    framework, metadata = initialize(args.backend)
    result = {"kind": "cuda_spectral_boundary_diagnostic",
              "backend": args.backend, "metadata": metadata,
              "python": sys.version, "executable": sys.executable,
              "platform": platform.platform(), "numpy": np.__version__,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "oracle": "2x2 largest projector analytic gradient/HVP, Hermitian-projected SPD domain",
              "oracle_longdouble_mantissa_bits": int(np.finfo(np.longdouble).nmant),
              "notes": ["No aggregate pass claim: inspect numeric errors, not status=ok.",
                        "Exact-repeat selected-projector derivatives are non-unique.",
                        "c128 near machine precision is ill-conditioned; factorization rounding must be distinguished from the regularization policy.",
                        "SVD input is Hermitian projected, not an unrestricted perturbation test."],
              "cases": [], "complete": False}
    with args.output.open("x", encoding="utf8") as stream:
        def publish():
            stream.seek(0)
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.truncate()
            stream.flush()

        publish()
        for case in cases:
            spectra, reference = oracle(case)
            row = {key: case[key] for key in
                   ("name", "operation", "dtype", "policy_control", "target_gap_ratios")}
            row.update(inputs={key: json_array(case[key]) for key in
                       ("matrix", "weights", "direction")},
                       input_sha256=hashlib.sha256(b"".join(case[key].tobytes() for key in
                       ("matrix", "weights", "direction"))).hexdigest(),
                       spectra=spectra,
                       reference=None if reference is None else
                       {key: json_array(value) for key, value in reference.items()})
            try:
                arrays = execute_case(framework, args.backend, case)
                row.update(status="ok", physical_device_checked_before_host_fetch=True,
                           outputs={key: json_array(value) for key, value in arrays.items()},
                           oracle_errors=None if reference is None else
                           {key: errors(arrays[key], expected) for key, expected in reference.items()})
                reported = np.asarray(arrays["spectrum"].real, dtype=np.longdouble)
                gap = np.abs(reported[..., 1] - reported[..., 0])
                eps = np.finfo(np.float64 if case["dtype"] == "complex128" else np.float32).eps
                tolerance = 64 * eps * np.max(np.abs(reported), axis=-1)
                row["factor_reported_gap"] = json_array(gap)
                row["factor_reported_legacy_threshold"] = json_array(tolerance)
            except Exception as error:
                row.update(status="exception", error_type=type(error).__name__,
                           error=str(error), traceback=traceback.format_exc())
            result["cases"].append(row)
            print(json.dumps({"case": row["name"], "status": row["status"],
                              "policy_control": row["policy_control"],
                              "oracle_errors": row.get("oracle_errors")}, allow_nan=False), flush=True)
            publish()
            # Cleanup is outside a performance measurement (none is made here).
            gc.collect()
        result["source_after"] = git_metadata(framework)
        result["complete"] = True
        result["completed_cases"] = sum(row["status"] == "ok" for row in result["cases"])
        result["exception_cases"] = sum(row["status"] == "exception" for row in result["cases"])
        publish()


if __name__ == "__main__":
    main()
