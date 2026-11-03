"""Compare low-precision native scans, widened scans and prior doubling scans."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def data_set():
    complex_data = np.linspace(0.01, 0.02, 8198).reshape(2, 4099).astype("complex64")
    complex_data += 0.03j
    return {
        "float16": np.full((2, 4099), 0.03, np.float16),
        "float32": np.full((2, 4099), 0.03, np.float32),
        "complex64": complex_data,
    }


def metrics(actual, expected, dtype):
    difference = np.abs(actual - expected)
    tolerance = (2e-3, 2e-3) if dtype == "float16" else (2e-6, 2e-5)
    return {
        "shape_equal": actual.shape == expected.shape,
        "dtype_equal": actual.dtype == expected.dtype,
        "finite": bool(np.isfinite(actual).all()),
        "max_absolute_error": float(np.max(difference)),
        "max_relative_error": float(
            np.max(difference / np.maximum(np.abs(expected), 1e-30))
        ),
        "allclose": bool(
            np.allclose(actual, expected, atol=tolerance[0], rtol=tolerance[1])
        ),
        "array_equal": bool(np.array_equal(actual, expected)),
        "tolerance": {"atol": tolerance[0], "rtol": tolerance[1]},
    }


def torch_reference(path):
    import torch

    results = {}
    for dtype, data in data_set().items():
        x = torch.tensor(data, requires_grad=dtype != "float16")
        value = torch.cumsum(x, dim=1)
        results[dtype + "_value"] = value.detach().numpy()
        if dtype != "float16":
            gradient = torch.autograd.grad(
                (value.conj() * value).real.sum(), x, create_graph=True
            )[0]
            direction = torch.full_like(x, 0.0001)
            hvp = torch.autograd.grad((gradient.conj() * direction).real.sum(), x)[0]
            results[dtype + "_gradient"] = gradient.detach().numpy()
            results[dtype + "_hvp"] = hvp.detach().numpy()
    np.savez(path, **results)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for name in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "JITTOR_HOME",
        "nvcc_path",
        "JT_BUILD_NVCC_PATH",
        "CUDA_PATH",
        "CUDA_HOME",
        "LD_LIBRARY_PATH",
    ):
        env.pop(name, None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(
        [
            os.environ["JTTC_TORCH_PYTHON"],
            __file__,
            "--reference",
            str(args.output / "torch.npz"),
        ],
        env=env,
        check=True,
        timeout=120,
    )
    with np.load(args.output / "torch.npz") as archive:
        torch_data = {key: archive[key] for key in archive.files}

    import jittor as jt
    import jittor_tensorcircuit as plugin
    import tensorcircuit as tc

    jt.flags.use_cuda = int(args.device == "cuda")
    plugin.enable()
    backend = tc.set_backend("jittor")
    reports = []
    arrays = {}
    for dtype, data in data_set().items():
        x = backend.device_move(
            backend.convert_to_tensor(data), "gpu:0" if args.device == "cuda" else "cpu"
        )
        x.sync()
        for method in ("native", "widened", "doubling"):

            def scan(value):
                if method == "native":
                    return jt.cumsum(value, 1)
                if method == "widened":
                    accumulator = "complex128" if dtype == "complex64" else "float64"
                    return jt.cumsum(value.cast(accumulator), 1).cast(dtype)
                result, offset = value, 1
                while offset < value.shape[1]:
                    result = (
                        result
                        + result.reindex(
                            value.shape, ["i0", f"i1-{offset}"], overflow_value=0
                        )
                    ).stop_fuse()
                    offset *= 2
                return result

            def loss(value):
                scanned = scan(value)
                return backend.sum(backend.real(scanned.conj() * scanned))

            output = {"value": scan(x)}
            if dtype != "float16":
                first = backend.grad(loss)
                output["gradient"] = first(x)
                direction = backend.convert_to_tensor(
                    np.full(data.shape, 0.0001, dtype=dtype)
                )
                output["hvp"] = backend.grad(
                    lambda value: backend.sum(
                        backend.real(first(value).conj() * direction)
                    )
                )(x)
            for name, value in output.items():
                value.sync()
                assert backend.device(value) == (
                    "gpu:0" if args.device == "cuda" else "cpu"
                )
                assert backend.dtype(value) == dtype
            captured = {
                name: backend.numpy(value).copy() for name, value in output.items()
            }
            wide_data = data.astype(
                np.complex128 if np.iscomplexobj(data) else np.float64
            )
            expected = np.cumsum(wide_data, axis=1).astype(dtype)
            report = {
                "dtype": dtype,
                "method": method,
                "device": args.device,
                "torch": {
                    name: metrics(value, torch_data[dtype + "_" + name], dtype)
                    for name, value in captured.items()
                },
                "numpy_wide": metrics(captured["value"], expected, dtype),
                "numpy_same_dtype": metrics(
                    captured["value"], np.cumsum(data, axis=1), dtype
                ),
            }
            reports.append(report)
            arrays.update(
                {
                    dtype + "_" + method + "_" + name: value
                    for name, value in captured.items()
                }
            )
            (args.output / "summary.json").write_text(
                json.dumps(reports, indent=2, allow_nan=False) + "\n"
            )
            np.savez(args.output / "actual.npz", **arrays)
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--reference", type=Path)
    arguments = parser.parse_args()
    if arguments.reference:
        torch_reference(arguments.reference)
    else:
        main(arguments)
