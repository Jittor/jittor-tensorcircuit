"""Same-core internal-AD capture/eager A/B; serial, fresh processes per arm."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

STATE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validation = load("capture_validation", STATE / "run.py")
helpers = load("capture_perf_helpers", validation.PLUGIN / "tools/performance/worker.py")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def worker(request_path, mode):
    request = json.loads(request_path.read_text())
    directory = request_path.parent
    import jittor as jt
    import jittor_tensorcircuit as plugin
    assert "torch" not in sys.modules
    core = helpers.source_info(jt, revision=request["core_revision"], tree=request["core_tree"])
    source = helpers.plugin_provenance(plugin, validation.PLUGIN)
    jt.flags.use_cuda = int(request["device"] == "cuda")
    if request["device"] == "cuda":
        assert jt.compiler.has_cuda
        jt.set_device(0)
    plugin.enable()
    import tensorcircuit as tc
    tc_source = helpers.source_info(tc, revision=request["tensorcircuit_revision"])
    backend = tc.set_backend("jittor")
    tc.set_dtype("complex64")
    tc.set_contractor("plain")
    input_path = directory / "inputs.npz"
    assert hashlib.sha256(input_path.read_bytes()).hexdigest() == request["input_sha256"]
    with np.load(input_path) as arrays:
        input_data = arrays["parameters"].copy()
    shape = (request["depth"], 2, request["nqubits"])

    def sync(value):
        jt.sync(helpers.leaves(value), device_sync=True, weak_sync=False)

    def device(value):
        for leaf in helpers.leaves(value):
            assert leaf.location() == ("device" if request["device"] == "cuda" else "cpu")
            if request["device"] == "cuda":
                assert int(leaf.device_id) == 0

    inputs = []
    for data in input_data:
        tensor = backend.device_move(backend.convert_to_tensor(data), "gpu:0" if request["device"] == "cuda" else "cpu")
        sync(tensor)
        device(tensor)
        inputs.append(tensor)
    eager = backend.value_and_grad(lambda parameters: helpers.vqe(tc, backend, parameters, request["nqubits"], request["depth"]))
    step = eager if mode == "eager" else backend.capture_step(eager, record=mode == "record-true")
    values, gradients, elapsed = [], [], []
    stats_before_samples = None
    try:
        for index, tensor in enumerate(inputs):
            device(tensor)
            assert tuple(tensor.shape) == shape and backend.dtype(tensor) == "float32"
            if index == 1 + request["warmup"] and mode != "eager":
                stats_before_samples = dict(step.stats)
            started = time.perf_counter()
            result = step(tensor)
            sync(result)
            elapsed.append(time.perf_counter() - started)
            device(result)
            loss, gradient = result
            assert tuple(loss.shape) == () and tuple(gradient.shape) == shape
            assert backend.dtype(loss) == backend.dtype(gradient) == "float32"
            # Every complete result is fetched outside timing; this also checks
            # the changing feed rather than repeatedly replaying captured input.
            arrays = [np.array(backend.numpy(leaf), copy=True) for leaf in result]
            assert all(np.isfinite(array).all() for array in arrays)
            assert np.any(np.abs(arrays[1]) > 1e-8)
            values.append(arrays[0])
            gradients.append(arrays[1])
            device(tensor)
        values, gradients = np.stack(values), np.stack(gradients)
        np.testing.assert_allclose(values[-1], values[0], rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(gradients[-1], gradients[0], rtol=2e-4, atol=2e-5)
        assert float(np.ptp(values)) > 1e-4, "Changing inputs did not change the energy"
        stats = None if mode == "eager" else dict(step.stats)
        provenance_after = helpers.plugin_provenance(plugin, validation.PLUGIN)
        assert source == provenance_after, "Plugin changed while measuring"
        np.savez(directory / (mode + ".npz"), values=values, gradients=gradients)
        samples = elapsed[1 + request["warmup"]:]
        result = dict(status="ok", mode=mode, device=request["device"], input_sha256=request["input_sha256"],
                      core=core, plugin=source, tensorcircuit=tc_source,
                      affinity=sorted(os.sched_getaffinity(0)),
                      first_call_s=elapsed[0], warmup_samples_s=elapsed[1:1 + request["warmup"]],
                      samples_s=samples, p50_s=float(np.percentile(samples, 50)), p90_s=float(np.percentile(samples, 90)),
                      stats=stats, stats_before_samples=stats_before_samples,
                      refused=None if mode == "eager" else step.refused,
                      graph_refused=None if mode == "eager" else getattr(step, "_graph_refused", None),
                      input_count=len(inputs), all_values_and_gradients_saved=True,
                      changing_inputs_checked=True, repeated_first_final_input_checked=True,
                      protocol="same-core eager/capture internal AD; fresh tensor inputs; all output/device checks outside timer; no optimizer; shared performance cache with harness, serial arms; first call is not guaranteed cold cache")
        write(directory / (mode + ".json"), result)
    finally:
        if mode != "eager":
            step.invalidate()


def compare(directory, mode, receipts):
    if any(receipts[name]["exit_code"] or receipts[name]["timeout"] or not receipts[name]["source_unchanged"] for name in ("eager", mode)):
        return dict(status="not_compared", reason="worker failed, timed out, or source changed")
    eager, candidate = [json.loads((directory / (name + ".json")).read_text()) for name in ("eager", mode)]
    for key in ("core", "plugin", "tensorcircuit", "device", "input_sha256", "affinity"):
        if eager[key] != candidate[key]:
            return dict(status="incomparable", reason="mismatched " + key)
    errors = {}
    with np.load(directory / "eager.npz") as expected, np.load(directory / (mode + ".npz")) as actual:
        if set(expected.files) != {"values", "gradients"} or set(actual.files) != set(expected.files):
            return dict(status="incorrect", reason="incomplete output arrays")
        for key in expected.files:
            a, b = actual[key], expected[key]
            if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all() or not np.isfinite(b).all():
                return dict(status="incorrect", reason="shape/dtype/finite gate: " + key)
            errors[key] = float(np.max(np.abs(a - b)))
            if not np.allclose(a, b, rtol=2e-4, atol=2e-5):
                return dict(status="incorrect", reason="complete output mismatch: " + key, max_absolute_errors=errors)
    stats, before = candidate["stats"], candidate["stats_before_samples"]
    if stats.get("captured", 0) < 1 or stats.get("replayed", 0) - before.get("replayed", 0) != len(candidate["samples_s"]):
        return dict(status="not_compared", reason="capture refused or samples were not all replays", stats=stats, refused=candidate["refused"])
    graph_samples = stats.get("graph", 0) - before.get("graph", 0)
    return dict(status="passed", max_absolute_errors=errors,
                p50_capture_over_eager=candidate["p50_s"] / eager["p50_s"],
                p90_capture_over_eager=candidate["p90_s"] / eager["p90_s"],
                captured=stats["captured"], replayed=stats["replayed"], graph_samples=graph_samples,
                execution=("CUDA graph for every timed sample" if graph_samples == len(candidate["samples_s"]) and candidate["device"] == "cuda"
                           else "executor replay (not an all-CUDA-graph timing)"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--nqubits", type=int, default=4)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--reverse-order", action="store_true")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--worker-mode", choices=("eager", "record-false", "record-true"))
    args = parser.parse_args()
    if args.worker_mode:
        return worker(args.request, args.worker_mode)
    if args.output is None or args.nqubits < 2 or min(args.depth, args.warmup, args.repeat) < 1:
        parser.error("Provide a new --output, nqubits>=2 and positive depth/warmup/repeat")
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    data = rng.uniform(0.05, 0.35, size=(1 + args.warmup + args.repeat, args.depth, 2, args.nqubits)).astype(np.float32)
    data[-1] = data[0]
    np.savez(directory / "inputs.npz", parameters=data)
    request = {key: value for key, value in vars(args).items() if key not in ("output", "request", "worker_mode")}
    request.update(input_sha256=hashlib.sha256((directory / "inputs.npz").read_bytes()).hexdigest(),
                   cache_policy="shared performance-" + args.device + " cache with harness; fresh process per arm; no strict cold-cache claim",
                   core_revision=validation.git(validation.CORE, "rev-parse", "HEAD"),
                   core_tree=validation.git(validation.CORE, "rev-parse", "HEAD^{tree}"),
                   tensorcircuit_revision=validation.git(validation.ROOT / "tensorcircuit-ng", "rev-parse", "HEAD"))
    write(directory / "request.json", request)
    modes = ["eager", "record-false", "record-true"]
    if args.reverse_order:
        modes.reverse()
    receipts = {}
    for mode in modes:
        label = directory.name + "-" + mode
        validation.execute(label, [str(validation.PYTHON), str(Path(__file__).resolve()), "--request", str(directory / "request.json"), "--worker-mode", mode],
                           device=args.device, purpose="performance", timeout=3600)
        receipts[mode] = json.loads((STATE / (label + ".json")).read_text())
    report = {"config": request, "workers": receipts, "comparisons": {mode: compare(directory, mode, receipts) for mode in ("record-false", "record-true")}}
    write(directory / "report.json", report)
    print(json.dumps(report["comparisons"], indent=2))
    return int(any(row["status"] != "passed" for row in report["comparisons"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
