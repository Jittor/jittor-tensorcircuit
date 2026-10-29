"""Profile one Jittor workload using an existing performance request.

Diagnostic samples are separate from the worker's uninstrumented measurements;
neither is a new cross-framework performance comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pstats
import subprocess
import sys

import numpy as np


def load_tool(name):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"performance_profile_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_tool("run")
worker = load_tool("worker")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--workload", required=True, choices=runner.WORKLOADS)
    parser.add_argument(
        "--output", required=True, type=Path, help="New suffix-free output prefix"
    )
    parser.add_argument("--mode", choices=("python", "native"), default="python")
    parser.add_argument("--steps", type=runner.positive_int, default=10)
    parser.add_argument("--plugin-source", type=Path)
    args = parser.parse_args(argv)
    if args.output.suffix:
        parser.error("--output must be a suffix-free prefix, not a file name")
    return args


def output_paths(prefix):
    # Reserve both modes, failed runs, and the optional MPS dense evidence.
    return {
        suffix: Path(str(prefix) + suffix)
        for suffix in (
            ".request.json",
            ".json",
            ".npz",
            "-dense-validation.npz",
            ".profile.json",
            ".profile.txt",
            ".profile.npz",
            ".prof",
            ".trace.json",
        )
    }


def write_json(path, value):
    with path.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare_request(args):
    prefix = args.output.absolute()
    paths = output_paths(prefix)
    for path in (prefix, *paths.values()):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    source = args.request.resolve(strict=True)
    source_bytes = source.read_bytes()
    config = json.loads(source_bytes)
    config["warmup"] = max(3, config["warmup"])
    config["repeat"] = max(3, config["repeat"])
    config["workloads"] = [args.workload]
    if args.plugin_source is not None:
        config["plugin_source"] = str(args.plugin_source.resolve(strict=True))
    config["profile_diagnostic"] = {
        "original_request": str(source),
        "original_request_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "mode": args.mode,
        "steps": args.steps,
        "formal_comparison": False,
    }
    prefix.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents two invocations sharing a prefix.
    write_json(paths[".request.json"], config)
    if source.read_bytes() != source_bytes:
        raise RuntimeError("Original request changed while preparing profile")
    return prefix, paths, config


def python_profiler():
    import cProfile

    return cProfile.Profile()


def compare_arrays(actual, expected, *, rtol, atol):
    if actual.keys() != expected.keys():
        raise ValueError("Profile output keys changed")
    for key, value in actual.items():
        reference = expected[key]
        if value.shape != reference.shape or value.dtype != reference.dtype:
            raise ValueError(f"Profile output shape/dtype changed: {key}")
        if not np.isfinite(value).all() or not np.isfinite(reference).all():
            raise ValueError(f"Nonfinite profile output: {key}")
        np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol)


def python_report(profiler):
    output = io.StringIO()
    stats = pstats.Stats(profiler, stream=output)
    rows = [
        {
            "file": key[0],
            "line": key[1],
            "function": key[2],
            "primitive_calls": value[0],
            "total_calls": value[1],
            "self_s": value[2],
            "cumulative_s": value[3],
        }
        for key, value in stats.stats.items()
    ]
    stats.sort_stats("cumulative").print_stats(50)
    stats.sort_stats("tottime").print_stats(50)
    return {
        "summary": output.getvalue(),
        "total_calls": stats.total_calls,
        "primitive_calls": stats.prim_calls,
        "total_self_s": stats.total_tt,
        "top_cumulative": sorted(rows, key=lambda r: -r["cumulative_s"])[:100],
        "top_self": sorted(rows, key=lambda r: -r["self_s"])[:100],
        "device_timing_available": False,
        "limitation": "Python call attribution, not GPU kernel timing",
    }


def native_report(profiler):
    fields = (
        "name",
        "shapes",
        "kind",
        "calls",
        "host_ns",
        "alloc_ns",
        "wait_ns",
        "device_ns",
        "kernels",
        "sites",
        "out_bytes",
    )
    return {
        "summary": profiler.summary(),
        "host": profiler.host,
        "device": profiler.device,
        "device_note": profiler.device_note,
        "bound": profiler.bound,
        "op_stats": [
            {field: getattr(row, field) for field in fields}
            for row in profiler.op_stats(group_by_shapes=True)
        ],
        "kernel_stats": profiler.kernel_stats(),
        "truncated": profiler.truncated,
        "device_timing_available": profiler.device is not None,
        "limitation": (
            "No GPU kernel measurement: device timing is unavailable"
            if profiler.device is None
            else "Instrumented CUPTI activity; not uninstrumented latency"
        ),
    }


def profiled_measure(original, args, diagnostic):
    def measure(
        call,
        synchronize,
        check_device,
        capture,
        warmup,
        repeat,
        check_inputs,
        *,
        rtol=2e-4,
        atol=2e-5,
        execution_scope=worker.nullcontext,
    ):
        result = original(
            call,
            synchronize,
            check_device,
            capture,
            warmup,
            repeat,
            check_inputs,
            rtol=rtol,
            atol=atol,
            execution_scope=execution_scope,
        )
        diagnostic["baseline_timing"] = result[0]
        if args.mode == "python":
            profiler = python_profiler()
        else:
            profiler = sys.modules["jittor"].profile(
                device="auto", memory=False, python=False, shapes=True, sync=False
            )

        def once():
            check_inputs()
            output = call()
            synchronize(output)
            check_device(output)
            return output

        with execution_scope():
            with profiler:
                for index in range(args.steps):
                    if index == args.steps - 1:
                        final = once()
                    else:
                        # Drop this graph before constructing the next one.
                        once()
                    if args.mode == "native":
                        profiler.step()
            # No NumPy fetch or numerical comparison inside the profile region.
            arrays = capture(final)
        compare_arrays(arrays, result[1], rtol=rtol, atol=atol)
        diagnostic.update(
            validation="profile final complete outputs match uninstrumented outputs",
            report=(
                python_report(profiler)
                if args.mode == "python"
                else native_report(profiler)
            ),
        )
        if args.mode == "native" and diagnostic["report"]["truncated"]:
            raise ValueError("Native profile was truncated; attribution is incomplete")
        diagnostic["_profiler"] = profiler
        diagnostic["_arrays"] = arrays
        return result

    return measure


def main(argv=None):
    args = parse_args(argv)
    if {"jittor", "torch", "tensorcircuit"}.intersection(sys.modules):
        raise RuntimeError("Profiling requires a fresh Jittor-only interpreter")
    prefix, paths, config = prepare_request(args)
    source_paths = {
        "original_request": args.request.resolve(),
        "profile_tool": Path(__file__).resolve(),
        "worker_tool": Path(worker.__file__).resolve(),
        "runner_tool": Path(runner.__file__).resolve(),
    }
    sources = {
        name: {"path": str(path), "sha256": runner.sha256(path)}
        for name, path in source_paths.items()
    }
    if (
        sources["original_request"]["sha256"]
        != config["profile_diagnostic"]["original_request_sha256"]
    ):
        raise RuntimeError("Original request changed before profile execution")
    diagnostic = {
        "status": "running",
        "backend": "jittor",
        "workload": args.workload,
        "mode": args.mode,
        "steps": args.steps,
        "formal_comparison": False,
        "request": str(paths[".request.json"]),
        "worker_result": str(paths[".json"]),
        "sources": sources,
        "sources_unchanged": False,
    }
    previous_measure, previous_argv = worker.measure, sys.argv
    previous_environment = os.environ.copy()
    try:
        environment = runner.worker_environment("jittor", config)
        os.environ.clear()
        os.environ.update(environment)
        worker.measure = profiled_measure(previous_measure, args, diagnostic)
        sys.argv = [
            str(Path(worker.__file__)),
            str(paths[".request.json"]),
            "jittor",
            args.workload,
            str(prefix),
        ]
        worker.main()
        for name, path in source_paths.items():
            if runner.sha256(path) != sources[name]["sha256"]:
                raise RuntimeError(f"Profile source changed: {name}")
        diagnostic["sources_unchanged"] = True
        profiler = diagnostic.pop("_profiler")
        arrays = diagnostic.pop("_arrays")
        if args.mode == "python":
            profiler.dump_stats(str(paths[".prof"]))
        else:
            profiler.export_chrome_trace(str(paths[".trace.json"]))
        with paths[".profile.npz"].open("xb") as stream:
            np.savez(stream, **arrays)
        with paths[".profile.txt"].open("x", encoding="utf8") as stream:
            stream.write(diagnostic["report"]["summary"])
        diagnostic["status"] = "ok"
    except Exception as error:
        diagnostic.pop("_profiler", None)
        diagnostic.pop("_arrays", None)
        diagnostic.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        worker.measure, sys.argv = previous_measure, previous_argv
        os.environ.clear()
        os.environ.update(previous_environment)
        write_json(paths[".profile.json"], diagnostic)


def cli(argv=None):
    """Set numerical thread/device policy before NumPy's first child import."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(arguments)
    config = json.loads(args.request.read_text(encoding="utf8"))
    process = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--_worker", *arguments],
        env=runner.worker_environment("jittor", config),
    )
    return process.returncode


if __name__ == "__main__":
    if sys.argv[1:2] == ["--_worker"]:
        main(sys.argv[2:])
    else:
        raise SystemExit(cli())
