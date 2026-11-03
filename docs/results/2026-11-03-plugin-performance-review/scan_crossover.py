"""CUDA scan crossover diagnostic, not a new formal PyTorch speed comparison.

Two fresh round processes share the existing compilation cache. Each process
runs cases and algorithms serially; round 2 reverses both orders. Native and
doubling isolate raw algorithms, while public includes K.cumsum's wrapper.
Neither raw/public ratios nor these shape probes establish a complete plugin
before/after speedup. First-call timings are NOT isolated cold-cache timings.
Forward means stopped-gradient inference; AD differentiates a squared-norm loss.
No periodic GC, input-dependent dispatch, tolerance changes or CPU tests occur.

Launch through STATE/run.py with --device cuda --purpose performance --mode
command, using the validation Python. A suite contains both ordered rounds;
--mode round --round 1/2 permits explicit externally serialized scheduling.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np


HELPER = Path(__file__).resolve().parent.parent / "plugin-closeout-20261103.aon0T8/scan_ab.py"
spec = importlib.util.spec_from_file_location("scan_crossover_reference", HELPER)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
CORE_SHA = "d373fc34b4a1ad692d43ef104a4ebd9a501279f7"
SCOPE = "CUDA crossover diagnostic; raw algorithm/public wrapper arms, no Torch ratio"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("suite", "round"), default="suite")
    parser.add_argument("--round", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[2, 32, 1024])
    parser.add_argument("--lengths", type=int, nargs="+", default=[3, 8, 16, 32, 64, 128])
    parser.add_argument("--dtypes", choices=("float32", "complex64"), nargs="+", default=["float32", "complex64"])
    parser.add_argument("--workloads", choices=("forward", "ad"), nargs="+", default=["forward", "ad"])
    parser.add_argument("--algorithms", choices=("doubling", "native", "public"), nargs="+", default=["doubling", "native", "public"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--timeout", type=int, default=7200, help="seconds per round")
    args = parser.parse_args()
    if min(args.rows + args.lengths) < 1 or args.warmup < 3 or args.repeat < 30 or args.timeout < 1:
        parser.error("positive dimensions/timeout, warmup >= 3 and repeat >= 30 are required")
    for name in ("rows", "lengths", "dtypes", "workloads", "algorithms"):
        if len(getattr(args, name)) != len(set(getattr(args, name))):
            parser.error(f"duplicate {name} are not allowed")
    return args


def cases(args):
    return [(r, n, dtype, workload) for r in args.rows for n in args.lengths
            for dtype in args.dtypes for workload in args.workloads]


def case_name(case):
    rows, length, dtype, workload = case
    return f"{rows}x{length}-{dtype}-{workload}"


def identity(jt, plugin, tc):
    return {"core": reference.source_info(jt), "plugin": reference.source_info(plugin),
            "tensorcircuit": reference.source_info(tc),
            "script_sha256": reference.sha256(__file__),
            "helper_path": str(HELPER), "helper_sha256": reference.sha256(HELPER),
            "affinity": sorted(os.sched_getaffinity(0)),
            "environment": {key: os.environ.get(key) for key in (
                "CUDA_VISIBLE_DEVICES", "JITTOR_HOME", "cache_name", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "JT_BUILD_NVCC_PATH")}}


def measure(jt, backend, case, algorithm, args, output):
    output.mkdir()
    rows, length, dtype, workload = case
    data = reference.make_input((rows, length), dtype, args.seed)
    expected = reference.references(data, workload)
    np.savez(output / "input.npz", input=data)
    np.savez(output / "reference.npz", **expected)
    x = backend.device_move(backend.convert_to_tensor(data), "gpu:0")
    x.start_grad() if workload == "ad" else x.stop_grad()
    jt.sync([x], device_sync=True, weak_sync=False)
    if x.location() != "device" or int(x.device_id) != 0 or str(x.dtype) != dtype:
        raise AssertionError(("input contract", x.location(), x.device_id, x.dtype))
    if bool(x.is_stop_grad()) != (workload == "forward"):
        raise AssertionError("input trainability differs from the requested execution mode")

    def scan(value):
        if algorithm == "native":
            return jt.cumsum(value, dim=-1)
        if algorithm == "public":
            return backend.cumsum(value, axis=-1)
        result, offset, shape = value, 1, tuple(value.shape)
        while offset < shape[-1]:
            coordinates = [f"i{axis}" for axis in range(len(shape))]
            coordinates[-1] = f"i{len(shape) - 1}-{offset}"
            result = (result + result.reindex(shape, coordinates, overflow_value=0)).stop_fuse()
            offset *= 2
        return result

    def loss(value):
        scanned = scan(value)
        return backend.sum(backend.real(backend.conj(scanned) * scanned))

    invoke = backend.value_and_grad(loss) if workload == "ad" else scan
    device_checks = []

    def once():
        start = time.perf_counter()
        result = invoke(x)
        values = list(result) if isinstance(result, tuple) else [result]
        jt.sync(values, device_sync=True, weak_sync=False)
        elapsed = time.perf_counter() - start
        if len(values) != len(expected):
            raise AssertionError("wrong output arity")
        packed = dict(zip(expected, values))
        metadata = {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                           "location": value.location(), "device_id": int(value.device_id)}
                    for name, value in packed.items()}
        for name, item in metadata.items():
            if (item["location"] != "device" or item["device_id"] != 0
                    or tuple(item["shape"]) != expected[name].shape
                    or item["dtype"] != str(expected[name].dtype)):
                raise AssertionError(("output contract", name, item))
        if int(jt.flags.use_cuda) != 1:
            raise AssertionError("scan changed the CUDA flag")
        device_checks.append(metadata)
        return elapsed, packed

    def arrays(packed):
        return {name: np.array(backend.numpy(value), copy=True) for name, value in packed.items()}

    first_call, packed = once()
    first_arrays = arrays(packed)
    del packed
    np.savez(output / "first-arrays.npz", **first_arrays)
    first_gate = reference.errors(first_arrays, expected)
    if not first_gate["passed"]:
        reference.write_json(output / "rejected-first-call.json", first_gate)
        raise AssertionError(first_gate)
    # Host fetches are outside timing; restore/materialize input before warmup.
    x = backend.device_move(x, "gpu:0")
    jt.sync([x], device_sync=True, weak_sync=False)
    warmup = []
    for _ in range(args.warmup):
        elapsed, packed = once()
        warmup.append(elapsed)
        del packed
    samples = []
    for index in range(args.repeat):
        elapsed, packed = once()
        samples.append(elapsed)
        if index == args.repeat - 1:
            final_arrays = arrays(packed)
        del packed
    np.savez(output / "arrays.npz", **final_arrays)
    final_gate = reference.errors(final_arrays, expected)
    repeat_gate = reference.errors(final_arrays, first_arrays)
    report = {"case": case_name(case), "algorithm": algorithm, "shape": [rows, length],
              "dtype": dtype, "workload": workload, "seed": args.seed,
              "input_sha256": hashlib.sha256(data.tobytes()).hexdigest(),
              "trainability": "inference stop_grad" if workload == "forward" else "value_and_grad",
              "first_call_s": first_call, "warmup_samples_s": warmup, "samples_s": samples,
              "p50_s": float(np.percentile(samples, 50)), "p90_s": float(np.percentile(samples, 90)),
              "mean_s": float(np.mean(samples)), "max_s": float(np.max(samples)),
              "all_device_checks": device_checks, "first_gate": first_gate,
              "final_gate": final_gate, "repeat_gate": repeat_gate,
              "numeric_accepted": first_gate["passed"] and final_gate["passed"] and repeat_gate["passed"]}
    reference.write_json(output / "result.json", report)
    print(json.dumps({key: report[key] for key in (
        "case", "algorithm", "p50_s", "p90_s", "first_call_s", "numeric_accepted")}), flush=True)
    if not report["numeric_accepted"]:
        raise AssertionError("full-array numerical gate failed")
    return report


def run_round(args):
    import jittor as jt
    import jittor_tensorcircuit as plugin
    import tensorcircuit as tc

    args.output.mkdir(parents=True, exist_ok=False)
    jt.flags.use_cuda = 1
    plugin.enable()
    backend = tc.set_backend("jittor")
    before = identity(jt, plugin, tc)
    if before["core"]["revision"] != CORE_SHA or before["core"]["status"]:
        raise AssertionError("requires the fixed clean d373fc34b core")
    work = cases(args)
    order = list(args.algorithms)
    if args.round == 2:
        work.reverse()
        order.reverse()
    report = {"scope": SCOPE, "round": args.round, "source": before,
              "cache_policy": "fresh round process; shared preexisting compilation cache and serial within-round allocator/compiler state",
              "expected_cases": [case_name(case) for case in work], "algorithm_order": order,
              "warmup": args.warmup, "repeat": args.repeat, "cases": [], "accepted": False}
    for case in work:
        name = case_name(case)
        measured = {algorithm: measure(jt, backend, case, algorithm, args, args.output / f"{name}-{algorithm}")
                    for algorithm in order}
        comparisons = {}
        anchor = order[0]
        with np.load(args.output / f"{name}-{anchor}" / "arrays.npz") as archive:
            anchor_arrays = {key: archive[key] for key in archive.files}
        for algorithm in order[1:]:
            with np.load(args.output / f"{name}-{algorithm}" / "arrays.npz") as archive:
                actual = {key: archive[key] for key in archive.files}
            comparisons[f"{algorithm}_vs_{anchor}"] = reference.errors(actual, anchor_arrays)
        passed = (len({item["input_sha256"] for item in measured.values()}) == 1
                  and all(item["numeric_accepted"] for item in measured.values())
                  and all(item["passed"] for item in comparisons.values()))
        report["cases"].append({"case": name, "arms": measured, "array_comparisons": comparisons,
                                "numeric_accepted": passed})
        reference.write_json(args.output / "round.json", report)
        if not passed:
            raise AssertionError(("matched-arm gate failed", name))
    report["source_stable"] = before == identity(jt, plugin, tc)
    report["accepted"] = report["source_stable"] and len(report["cases"]) == len(work)
    reference.write_json(args.output / "round.json", report)
    return 0 if report["accepted"] else 1


def run_suite(args):
    args.output.mkdir(parents=True, exist_ok=False)
    receipts, reports = [], []

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupt)
    for round_index in (1, 2):
        output = args.output / f"round-{round_index}"
        command = [sys.executable, str(Path(__file__).resolve()), "--mode", "round",
                   "--round", str(round_index), "--output", str(output),
                   "--warmup", str(args.warmup), "--repeat", str(args.repeat), "--seed", str(args.seed)]
        for name in ("rows", "lengths", "dtypes", "workloads", "algorithms"):
            command.extend(["--" + name, *map(str, getattr(args, name))])
        started = time.monotonic()
        timed_out = False
        with (args.output / f"round-{round_index}.log").open("x") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
        receipt = {"round": round_index, "command": command, "exit_code": process.returncode,
                   "timeout": timed_out, "seconds": time.monotonic() - started}
        receipts.append(receipt)
        reference.write_json(args.output / "receipts.json", receipts)
        if process.returncode or timed_out or not (output / "round.json").is_file():
            return 1
        reports.append(json.loads((output / "round.json").read_text()))
        if not reports[-1]["accepted"]:
            return 1
    expected = [case_name(case) for case in cases(args)]
    complete = (reports[0]["expected_cases"] == expected
                and reports[1]["expected_cases"] == list(reversed(expected))
                and [item["case"] for item in reports[0]["cases"]] == expected
                and [item["case"] for item in reports[1]["cases"]] == list(reversed(expected))
                and reports[0]["algorithm_order"] == args.algorithms
                and reports[1]["algorithm_order"] == list(reversed(args.algorithms)))
    stable = reports[0]["source"] == reports[1]["source"]
    matched = []
    second = {item["case"]: item for item in reports[1]["cases"]}
    for first in reports[0]["cases"]:
        other = second[first["case"]]
        hashes = {arm["input_sha256"] for result in (first, other) for arm in result["arms"].values()}
        passed = first["numeric_accepted"] and other["numeric_accepted"] and len(hashes) == 1
        entry = {"case": first["case"], "accepted": bool(passed and stable and complete)}
        if entry["accepted"]:
            entry["rounds"] = []
            for result in (first, other):
                arms = result["arms"]
                ratios = {}
                for numerator, denominator in (("native", "doubling"), ("public", "native"), ("public", "doubling")):
                    if numerator in arms and denominator in arms:
                        ratios[f"{numerator}_over_{denominator}"] = {
                            metric: arms[numerator][metric] / arms[denominator][metric]
                            for metric in ("p50_s", "p90_s")}
                entry["rounds"].append({"ratios": ratios, "first_call_s": {
                    algorithm: arm["first_call_s"] for algorithm, arm in arms.items()}})
        matched.append(entry)
    accepted = complete and stable and all(item["accepted"] for item in matched)
    reference.write_json(args.output / "summary.json", {
        "scope": SCOPE, "receipts": receipts, "source_stable_across_rounds": stable,
        "sequence_complete": complete, "expected_case_count": len(expected),
        "cases": matched, "accepted": accepted,
        "interpretation": "ratios > 1 mean numerator slower; diagnostic only; no HVP/layout/nonfinite acceptance inferred"})
    return 0 if accepted else 1


if __name__ == "__main__":
    arguments = parse_args()
    raise SystemExit(run_suite(arguments) if arguments.mode == "suite" else run_round(arguments))
