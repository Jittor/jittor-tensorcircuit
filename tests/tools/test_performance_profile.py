"""Framework-free profile protocol tests; use pytest --noconftest."""

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools/performance/profile_workload.py"


def load_profile():
    spec = importlib.util.spec_from_file_location("performance_profile_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


profile = load_profile()


@pytest.fixture
def clean_framework_modules(monkeypatch):
    # Full-suite conftest may have imported Jittor; tests must use only fakes.
    for name in ("jittor", "torch", "tensorcircuit"):
        monkeypatch.delitem(sys.modules, name, raising=False)


def request_arguments(tmp_path, **overrides):
    request = tmp_path / "original.json"
    config = dict(
        warmup=1,
        repeat=2,
        device="cpu",
        threads=1,
        cuda_visible_device="0",
        input_file="/unchanged/input.npz",
        input_sha256="unchanged",
        workloads=["matmul", "vqe_forward"],
        plugin_source="/original/plugin",
    )
    config.update(overrides)
    request.write_text(json.dumps(config), encoding="utf8")
    return [
        "--request",
        str(request),
        "--workload",
        "matmul",
        "--output",
        str(tmp_path / "diagnostic"),
    ]


def test_profile_imports_and_help_do_not_import_frameworks():
    before = set(sys.modules)
    load_profile()
    assert not {"jittor", "torch", "tensorcircuit"}.intersection(
        set(sys.modules) - before
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "--request" in result.stdout and "--mode" in result.stdout


def test_profile_python_loader_avoids_stdlib_name_shadowing():
    command = (
        "import importlib.util,pathlib; "
        f"p=pathlib.Path({str(SCRIPT)!r}); "
        "s=importlib.util.spec_from_file_location('profile_entry',p); "
        "m=importlib.util.module_from_spec(s);s.loader.exec_module(m); "
        "prof=m.python_profiler(); "
        "assert type(prof).__module__ == 'cProfile'"
    )
    result = subprocess.run(
        [sys.executable, "-c", command],
        cwd=SCRIPT.parent,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("working_directory", ["tool", "repository"])
def test_normal_worker_directory_does_not_shadow_stdlib_profile(working_directory):
    # A normal worker imports cProfile indirectly, without loading this tool or
    # invoking its python_profiler helper. Keep the script directory on sys.path
    # exactly as Python does for tools/performance/worker.py.
    command = (
        "import sys,pathlib,sysconfig; "
        f"sys.path.insert(0, {str(SCRIPT.parent)!r}); "
        "import cProfile,profile; "
        "expected=pathlib.Path(sysconfig.get_path('stdlib'))/'profile.py'; "
        "assert pathlib.Path(profile.__file__).resolve()==expected.resolve(); "
        "assert callable(profile.run) and callable(profile.runctx); "
        "prof=cProfile.Profile();prof.enable();sum(range(3));prof.disable(); "
        "assert prof.getstats(); "
        "assert not {'jittor','torch','tensorcircuit'}.intersection(sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", command],
        cwd=SCRIPT.parent if working_directory == "tool" else SCRIPT.parents[2],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "extra",
    [
        ["--steps", "0"],
        ["--steps", "-1"],
        ["--mode", "torch"],
        ["--workload", "missing"],
        ["--output", "not-a-prefix.json"],
    ],
)
def test_profile_rejects_invalid_cli(tmp_path, extra):
    with pytest.raises(SystemExit):
        profile.parse_args(request_arguments(tmp_path) + extra)


def test_profile_copies_request_without_mutation(tmp_path):
    arguments = request_arguments(tmp_path, repeat=8)
    source = tmp_path / "original.json"
    original = source.read_bytes()
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    args = profile.parse_args(arguments + ["--plugin-source", str(plugin)])
    _, paths, config = profile.prepare_request(args)
    assert source.read_bytes() == original
    assert (config["warmup"], config["repeat"]) == (3, 8)
    assert config["plugin_source"] == str(plugin)
    assert config["input_file"] == "/unchanged/input.npz"
    assert config["input_sha256"] == "unchanged"
    assert config["workloads"] == ["matmul"]
    assert config["profile_diagnostic"]["steps"] == 10
    assert config["profile_diagnostic"]["formal_comparison"] is False
    assert (
        config["profile_diagnostic"]["original_request_sha256"]
        == hashlib.sha256(original).hexdigest()
    )
    assert json.loads(paths[".request.json"].read_text()) == config


@pytest.mark.parametrize("suffix", list(profile.output_paths(Path("prefix"))))
def test_profile_refuses_every_existing_artifact(tmp_path, suffix):
    args = profile.parse_args(request_arguments(tmp_path))
    path = profile.output_paths(args.output)[suffix]
    path.write_text("keep", encoding="utf8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        profile.prepare_request(args)
    assert path.read_text() == "keep"
    if suffix != ".request.json":
        assert not profile.output_paths(args.output)[".request.json"].exists()


def test_profile_refuses_existing_prefix_and_broken_symlink(tmp_path):
    args = profile.parse_args(request_arguments(tmp_path))
    args.output.mkdir()
    with pytest.raises(FileExistsError):
        profile.prepare_request(args)
    args.output.rmdir()
    args.output.symlink_to(tmp_path / "absent")
    with pytest.raises(FileExistsError):
        profile.prepare_request(args)


def test_profile_json_writer_is_exclusive(tmp_path):
    path = tmp_path / "existing.json"
    path.write_text("keep")
    with pytest.raises(FileExistsError):
        profile.write_json(path, {})
    assert path.read_text() == "keep"


class Calls:
    def __init__(self):
        self.active = False
        self.events = []
        self.calls = 0
        self.previous = None

    @contextmanager
    def scope(self):
        assert not self.active
        self.active = True
        self.events.append("enter")
        try:
            yield
        finally:
            self.events.append("exit")
            self.active = False

    def check_inputs(self):
        assert self.active
        self.events.append("inputs")

    def call(self):
        assert self.active and self.events[-1] == "inputs"
        assert self.previous is None or self.previous() is None
        self.events.append("call")
        self.calls += 1
        value = np.array([1, 2], dtype=np.float32)
        self.previous = weakref.ref(value)
        return {"value": value}

    def synchronize(self, result):
        assert self.active and self.events[-1] == "call"
        self.events.append("sync")

    def check_device(self, result):
        assert self.active and self.events[-1] == "sync"
        self.events.append("device")

    def capture(self, result):
        assert self.active and self.events[-1] in ("device", "profile-exit")
        self.events.append("capture")
        return {key: value.copy() for key, value in result.items()}

    def arguments(self):
        return (
            self.call,
            self.synchronize,
            self.check_device,
            self.capture,
            3,
            3,
            self.check_inputs,
        )


class NativeProfile:
    def __init__(self, calls, device=None):
        self.calls = calls
        self.host = {"wall": 123, "operators": 2}
        self.device = device
        self.device_note = "CUPTI unavailable" if device is None else None
        self.bound = ("host-bound (estimated)", "no device timing")
        self.truncated = False
        self.steps = 0

    def __enter__(self):
        assert self.calls.active
        return self

    def __exit__(self, *exc):
        assert self.calls.active
        self.calls.events.append("profile-exit")

    def step(self):
        self.steps += 1

    def summary(self):
        return "native summary\n"

    def op_stats(self, *, group_by_shapes):
        assert group_by_shapes
        return [
            SimpleNamespace(
                name="matmul",
                shapes="(2,2)",
                kind=0,
                calls=2,
                host_ns=3,
                alloc_ns=4,
                wait_ns=5,
                device_ns=6,
                kernels=0,
                sites={"source.py:1": 2},
                out_bytes=8,
            )
        ]

    def kernel_stats(self):
        return []

    def export_chrome_trace(self, path):
        Path(path).write_text("{}")


@pytest.mark.parametrize("mode", ["python", "native"])
def test_profile_fresh_calls_scope_device_and_unmodified_samples(monkeypatch, mode):
    calls, diagnostic = Calls(), {}
    native = NativeProfile(calls)

    def factory(**kwargs):
        assert kwargs == dict(
            device="auto", memory=False, python=False, shapes=True, sync=False
        )
        return native

    monkeypatch.setitem(sys.modules, "jittor", SimpleNamespace(profile=factory))
    wrapped = profile.profiled_measure(
        profile.worker.measure, SimpleNamespace(mode=mode, steps=4), diagnostic
    )
    timing, arrays = wrapped(*calls.arguments(), execution_scope=calls.scope)
    assert calls.calls == 1 + 3 + 3 + 4
    assert calls.events.count("inputs") == calls.calls
    assert calls.events.count("sync") == calls.calls
    assert calls.events.count("device") == calls.calls
    assert calls.events.count("capture") == 3
    assert len(timing["samples_s"]) == 3
    assert timing is diagnostic["baseline_timing"]
    np.testing.assert_array_equal(arrays["value"], [1, 2])
    assert diagnostic["report"]["device_timing_available"] is False
    if mode == "native":
        assert native.steps == 4
        assert diagnostic["report"]["device"] is None
        assert "No GPU kernel measurement" in diagnostic["report"]["limitation"]
    else:
        assert diagnostic["report"]["top_self"]


@pytest.mark.parametrize("change", ["keys", "shape", "dtype", "nan", "value"])
def test_profile_rejects_changed_captured_outputs(change):
    expected = {"value": np.array([1, 2], dtype=np.float32)}
    actual = {"value": expected["value"].copy()}
    if change == "keys":
        actual = {"other": actual["value"]}
    elif change == "shape":
        actual["value"] = actual["value"].reshape(1, 2)
    elif change == "dtype":
        actual["value"] = actual["value"].astype(np.float64)
    else:
        actual["value"][0] = np.nan if change == "nan" else 99
    with pytest.raises((ValueError, AssertionError)):
        profile.compare_arrays(actual, expected, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("mode", ["python", "native"])
def test_profile_main_preserves_worker_outputs_and_restores_state(
    monkeypatch, tmp_path, clean_framework_modules, mode
):
    calls = Calls()
    original_measure, original_argv = profile.worker.measure, sys.argv
    monkeypatch.setenv("JITTOR_TORCH_SHIM", "original")
    source = tmp_path / "original.json"
    arguments = request_arguments(tmp_path)
    original_request = source.read_bytes()

    def fake_worker_main():
        request, backend, workload, prefix_string = sys.argv[1:]
        config = json.loads(Path(request).read_text())
        assert backend == "jittor" and workload == "matmul"
        assert config["repeat"] == config["warmup"] == 3
        assert profile.os.environ["JITTOR_TORCH_SHIM"] == "0"
        monkeypatch.setitem(
            sys.modules,
            "jittor",
            SimpleNamespace(profile=lambda **kwargs: NativeProfile(calls)),
        )
        timing, arrays = profile.worker.measure(
            *calls.arguments(), execution_scope=calls.scope
        )
        prefix = Path(prefix_string)
        np.savez(prefix.with_suffix(".npz"), **arrays)
        prefix.with_suffix(".json").write_text(
            json.dumps({"status": "ok", "provenance": "worker", **timing})
        )

    monkeypatch.setattr(profile.worker, "main", fake_worker_main)
    profile.main(arguments + ["--mode", mode, "--steps", "2"])
    assert profile.worker.measure is original_measure
    assert sys.argv is original_argv
    assert profile.os.environ["JITTOR_TORCH_SHIM"] == "original"
    assert source.read_bytes() == original_request
    paths = profile.output_paths(tmp_path / "diagnostic")
    result = json.loads(paths[".profile.json"].read_text())
    assert result["status"] == "ok" and result["formal_comparison"] is False
    assert result["sources_unchanged"] is True
    for source in result["sources"].values():
        assert (
            hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest()
            == source["sha256"]
        )
    assert json.loads(paths[".json"].read_text())["provenance"] == "worker"
    assert paths[".profile.txt"].is_file() and paths[".profile.npz"].is_file()
    assert paths[".prof" if mode == "python" else ".trace.json"].is_file()
    with np.load(paths[".npz"]) as a, np.load(paths[".profile.npz"]) as b:
        np.testing.assert_array_equal(a["value"], b["value"])


def test_profile_main_records_failure_and_restores_worker(
    monkeypatch, tmp_path, clean_framework_modules
):
    arguments = request_arguments(tmp_path)
    previous = profile.worker.measure

    def fail():
        raise RuntimeError("source changed")

    monkeypatch.setattr(profile.worker, "main", fail)
    with pytest.raises(RuntimeError, match="source changed"):
        profile.main(arguments)
    assert profile.worker.measure is previous
    metadata = json.loads((tmp_path / "diagnostic.profile.json").read_text())
    assert metadata["status"] == "failed"
    assert "source changed" in metadata["error"]
    assert not (tmp_path / "diagnostic.prof").exists()


def test_profile_main_rejects_preloaded_framework(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with pytest.raises(RuntimeError, match="fresh Jittor-only"):
        profile.main(request_arguments(tmp_path))
    assert not (tmp_path / "diagnostic.request.json").exists()


def test_profile_native_report_retains_available_device_timing():
    result = profile.native_report(NativeProfile(Calls(), {"busy": 456}))
    assert result["device_timing_available"] is True
    assert result["device"] == {"busy": 456}


def test_profile_wrapped_measurement_rejects_final_value_change():
    calls, diagnostic = Calls(), {}
    captures = 0

    def capture(result):
        nonlocal captures
        captures += 1
        arrays = calls.capture(result)
        if captures == 3:
            arrays["value"][0] = 99
        return arrays

    arguments = list(calls.arguments())
    arguments[3] = capture
    wrapped = profile.profiled_measure(
        profile.worker.measure, SimpleNamespace(mode="python", steps=2), diagnostic
    )
    with pytest.raises(AssertionError):
        wrapped(*arguments, execution_scope=calls.scope)
    assert not calls.active
    assert "validation" not in diagnostic


def test_profile_truncated_native_report_fails_and_is_retained(monkeypatch):
    calls, diagnostic = Calls(), {}
    native = NativeProfile(calls)
    native.truncated = True
    monkeypatch.setitem(
        sys.modules, "jittor", SimpleNamespace(profile=lambda **kwargs: native)
    )
    wrapped = profile.profiled_measure(
        profile.worker.measure, SimpleNamespace(mode="native", steps=2), diagnostic
    )
    with pytest.raises(ValueError, match="truncated"):
        wrapped(*calls.arguments(), execution_scope=calls.scope)
    assert diagnostic["report"]["truncated"] is True
    assert "_profiler" not in diagnostic


def test_profile_bootstrap_sets_environment_before_child_imports(monkeypatch, tmp_path):
    arguments = request_arguments(tmp_path, threads=3)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "99")
    launches = []

    def launch(command, *, env):
        launches.append((command, env))
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(profile.subprocess, "run", launch)
    assert profile.cli(arguments) == 7
    assert len(launches) == 1
    command, environment = launches[0]
    assert command == [sys.executable, str(SCRIPT), "--_worker", *arguments]
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert environment[key] == "3"
    assert environment["JITTOR_TORCH_SHIM"] == "0"
    assert profile.os.environ["OPENBLAS_NUM_THREADS"] == "99"
    assert not (tmp_path / "diagnostic.request.json").exists()


def test_profile_hidden_worker_help_does_not_bootstrap_again():
    process = subprocess.run(
        [sys.executable, str(SCRIPT), "--_worker", "--help"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert process.returncode == 0, process.stderr
    assert "--request" in process.stdout


def test_profile_original_request_drift_is_rejected(
    monkeypatch, tmp_path, clean_framework_modules
):
    arguments = request_arguments(tmp_path)
    source = tmp_path / "original.json"

    def mutate_request():
        source.write_text("{}")

    monkeypatch.setattr(profile.worker, "main", mutate_request)
    with pytest.raises(RuntimeError, match="Profile source changed: original_request"):
        profile.main(arguments)
    metadata = json.loads((tmp_path / "diagnostic.profile.json").read_text())
    assert metadata["status"] == "failed"
    assert metadata["sources_unchanged"] is False
