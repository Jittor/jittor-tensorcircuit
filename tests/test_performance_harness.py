"""Framework-free tests; also runnable with pytest --noconftest."""

import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest


def load_tool(name):
    path = Path(__file__).resolve().parents[1] / "tools/performance" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"performance_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_tool("run")
worker = load_tool("worker")


@pytest.fixture
def isolated_plugin_modules(monkeypatch):
    # Full backend suites may have already imported the real plugin. These
    # provenance tests use fake modules and must not inspect that unrelated copy.
    for name in tuple(sys.modules):
        if name == "jittor_tensorcircuit" or name.startswith("jittor_tensorcircuit."):
            monkeypatch.delitem(sys.modules, name)


def test_performance_imports_do_not_load_frameworks():
    before = set(sys.modules)
    load_tool("run")
    load_tool("worker")
    assert not {"jittor", "torch", "tensorcircuit"}.intersection(
        set(sys.modules) - before
    )


class _PerformancePolicyDevice:
    def __init__(self, name):
        self.name = name
        self.type = name.split(":", 1)[0]

    def __str__(self):
        return self.name


class _PerformancePolicyTorch:
    def __init__(self, device="cpu"):
        self.default = _PerformancePolicyDevice(device)
        self.set_calls = []

    def set_default_device(self, device):
        self.set_calls.append(device)
        self.default = _PerformancePolicyDevice(
            "cuda:0" if device == "cuda" else device
        )

    def get_default_device(self):
        return self.default


def test_performance_cpu_keeps_natural_default_without_device_context():
    framework = _PerformancePolicyTorch()
    metadata = worker.configure_pytorch_device(framework, "cpu")
    assert framework.set_calls == []
    assert metadata == {
        "policy": "natural-cpu-default",
        "requested_device": "cpu",
        "actual_default_device": "cpu",
    }


def test_performance_cuda_keeps_explicit_default_device_context():
    framework = _PerformancePolicyTorch()
    metadata = worker.configure_pytorch_device(framework, "cuda")
    assert framework.set_calls == ["cuda"]
    assert metadata == {
        "policy": "cuda-default-device-context",
        "requested_device": "cuda",
        "actual_default_device": "cuda:0",
    }


def test_performance_cpu_rejects_unexpected_default_device():
    framework = _PerformancePolicyTorch("cuda:0")
    with pytest.raises(RuntimeError, match="Unexpected PyTorch default device"):
        worker.configure_pytorch_device(framework, "cpu")
    assert framework.set_calls == []


def test_performance_inputs_are_reproducible(tmp_path):
    config = dict(seed=7, nqubits=4, depth=2, batch=3, matrix_size=5)
    paths = [tmp_path / "a.npz", tmp_path / "b.npz"]
    for path in paths:
        runner.make_inputs(path, config)
    with np.load(paths[0]) as left, np.load(paths[1]) as right:
        assert left["params"].shape == (3, 2, 2, 4)
        assert left["params"].dtype == np.float32
        assert left["left"].dtype == np.complex64
        for key in left.files:
            np.testing.assert_array_equal(left[key], right[key])


def test_performance_oracle_environment_is_isolated(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/not/used")
    monkeypatch.setenv("JITTOR_HOME", "/not/used")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/not/used")
    config = dict(device="cpu", threads=2, cuda_visible_device="0")
    env = runner.worker_environment("pytorch", config)
    for key in ("PYTHONPATH", "JITTOR_HOME", "LD_LIBRARY_PATH"):
        assert key not in env
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["OMP_NUM_THREADS"] == env["OMP_THREAD_LIMIT"] == "2"
    env = runner.worker_environment("jittor", config)
    assert env["JT_BUILD_NVCC_PATH"] == ""
    assert env["JITTOR_TORCH_SHIM"] == "0"


def test_performance_measurement_materializes_each_fresh_call():
    calls, synced, checked, captured, input_checks = [], [], [], [], []

    def call():
        value = object()
        calls.append(value)
        return value

    def capture(value):
        assert value in synced and value in checked
        captured.append(value)
        return {"value": np.asarray(3, np.float32)}

    timing, arrays = worker.measure(
        call,
        synced.append,
        checked.append,
        capture,
        2,
        3,
        lambda: input_checks.append(True),
    )
    assert len(calls) == len(synced) == len(checked) == len(input_checks) == 6
    assert len({id(value) for value in calls}) == 6
    assert captured == [calls[0], calls[-1]]
    assert len(timing["samples_s"]) == 3
    assert len(timing["warmup_samples_s"]) == 2
    assert arrays["value"] == 3


def test_performance_stage_log_is_flushed(monkeypatch):
    writes = []

    class Stream:
        def write(self, value):
            writes.append(("write", value))
            return len(value)

        def flush(self):
            writes.append(("flush", None))

    monkeypatch.setattr(worker.sys, "stderr", Stream())
    worker._log_stage("samples", "begin")
    assert "".join(value for kind, value in writes if kind == "write") == (
        "[performance] stage=samples event=begin\n"
    )
    assert writes[-1] == ("flush", None)


def test_performance_stage_markers_stay_outside_timing(monkeypatch):
    events = []
    ticks = 0
    timing_active = False
    calls = 0

    def clock():
        nonlocal ticks, timing_active
        ticks += 1
        timing_active = not timing_active
        return float(ticks)

    def progress(stage, event):
        assert not timing_active
        events.append((stage, event))

    def call():
        nonlocal calls
        assert timing_active
        calls += 1
        return calls

    monkeypatch.setattr(worker.time, "perf_counter", clock)
    monkeypatch.setattr(worker, "_log_stage", progress)
    timing, arrays = worker.measure(
        call,
        lambda value: None,
        lambda value: None,
        lambda value: {"value": np.asarray(3, np.float32)},
        2,
        3,
        lambda: None,
    )
    assert events == [
        (stage, event)
        for stage in ("first-call", "warmup", "samples", "repeatability")
        for event in ("begin", "end")
    ]
    assert calls == 6 and ticks == 12 and not timing_active
    assert timing["first_call_s"] == 1.0
    assert timing["warmup_samples_s"] == [1.0, 1.0]
    assert timing["samples_s"] == [1.0, 1.0, 1.0]
    assert set(timing) == {
        "first_call_s",
        "warmup_samples_s",
        "samples_s",
        "p50_s",
        "p90_s",
        "repeatability",
    }
    assert arrays["value"] == 3


@pytest.mark.parametrize(
    "failed_stage", ["first-call", "warmup", "samples", "repeatability"]
)
def test_performance_incomplete_stage_has_no_end_marker(monkeypatch, failed_stage):
    events = []
    calls = 0
    failure_call = {"first-call": 1, "warmup": 2, "samples": 4}.get(failed_stage)

    def call():
        nonlocal calls
        calls += 1
        if calls == failure_call:
            raise RuntimeError("stage deliberately interrupted")
        return calls

    def capture(value):
        changed = failed_stage == "repeatability" and value == 6
        return {"value": np.asarray(2 if changed else 1, np.float32)}

    monkeypatch.setattr(
        worker, "_log_stage", lambda stage, event: events.append((stage, event))
    )
    with pytest.raises((RuntimeError, AssertionError)):
        worker.measure(
            call, lambda value: None, lambda value: None, capture, 2, 3, lambda: None
        )
    assert events[-1] == (failed_stage, "begin")
    assert (failed_stage, "end") not in events


def result_metadata():
    return dict(
        status="ok",
        input_sha256="same",
        tensorcircuit={"revision": "same"},
        device="cpu",
        affinity=[0],
        threads=1,
        p50_s=2,
        p90_s=3,
        versions={
            "numpy": "1.26.4",
            "scipy": "1.17.1",
            "tensorcircuit-ng": "1.5.0",
            "tensornetwork-ng": "0.5.1",
        },
    )


def test_performance_ratio_requires_complete_correct_outputs(tmp_path):
    result = result_metadata()
    for backend in ("jittor", "pytorch"):
        np.savez(
            tmp_path / f"vqe_value_and_grad-{backend}.npz",
            value=np.asarray(1, np.float32),
            gradient=np.ones(3, np.float32),
        )
    comparison = runner.compare_results(result, result, tmp_path, "vqe_value_and_grad")
    assert comparison["status"] == "passed"
    assert comparison["p50_jittor_over_pytorch"] == 1
    np.savez(
        tmp_path / "vqe_value_and_grad-jittor.npz",
        value=np.asarray(1, np.float32),
        gradient=np.zeros(3, np.float32),
    )
    comparison = runner.compare_results(result, result, tmp_path, "vqe_value_and_grad")
    assert comparison["status"] == "incorrect"
    assert "p50_jittor_over_pytorch" not in comparison


@pytest.mark.parametrize("status", ["failed", "timeout", "unavailable"])
def test_performance_failure_has_no_ratio(tmp_path, status):
    comparison = runner.compare_results(
        {"status": status}, result_metadata(), tmp_path, "matmul"
    )
    assert comparison["status"] == "not_compared"
    assert "p50_jittor_over_pytorch" not in comparison


def test_performance_device_mismatch_has_no_ratio(tmp_path):
    comparison = runner.compare_results(
        {**result_metadata(), "device": "cuda"}, result_metadata(), tmp_path, "matmul"
    )
    assert comparison["status"] == "incomparable"
    assert "p50_jittor_over_pytorch" not in comparison


@pytest.mark.parametrize(
    "package", ["numpy", "scipy", "tensorcircuit-ng", "tensornetwork-ng"]
)
@pytest.mark.parametrize("side", [0, 1])
def test_performance_dependency_mismatch_has_no_ratio(tmp_path, package, side):
    results = [result_metadata(), result_metadata()]
    results[side]["versions"][package] = "different-version"
    comparison = runner.compare_results(*results, tmp_path, "matmul")
    assert comparison == {
        "status": "incomparable",
        "reason": f"Mismatched dependency version: {package}",
    }


@pytest.mark.parametrize(
    "package", ["numpy", "scipy", "tensorcircuit-ng", "tensornetwork-ng"]
)
@pytest.mark.parametrize("side", [0, 1, None], ids=["jittor", "pytorch", "both"])
def test_performance_missing_dependency_has_no_ratio(tmp_path, package, side):
    results = [result_metadata(), result_metadata()]
    for index in (0, 1) if side is None else (side,):
        del results[index]["versions"][package]
    comparison = runner.compare_results(*results, tmp_path, "matmul")
    name = "pytorch" if side == 1 else "jittor"
    assert comparison == {
        "status": "incomparable",
        "reason": f"Missing dependency version: {package} ({name})",
    }


@pytest.mark.parametrize("metadata", [None, {}, [], "1.26.4"])
def test_performance_invalid_version_metadata_has_no_ratio(tmp_path, metadata):
    result = {**result_metadata(), "versions": metadata}
    comparison = runner.compare_results(result, result, tmp_path, "matmul")
    assert comparison == {
        "status": "incomparable",
        "reason": "Missing dependency version: numpy (jittor)",
    }


def test_performance_absent_version_metadata_has_no_ratio(tmp_path):
    result = result_metadata()
    del result["versions"]
    comparison = runner.compare_results(result, result, tmp_path, "matmul")
    assert comparison == {
        "status": "incomparable",
        "reason": "Missing dependency version: numpy (jittor)",
    }


@pytest.mark.parametrize("version", [None, "", " ", 1264])
def test_performance_invalid_dependency_version_has_no_ratio(tmp_path, version):
    result = result_metadata()
    result["versions"]["numpy"] = version
    comparison = runner.compare_results(result, result, tmp_path, "matmul")
    assert comparison == {
        "status": "incomparable",
        "reason": "Missing dependency version: numpy (jittor)",
    }


@pytest.mark.parametrize(
    "dirty_path",
    [
        "python/jittor/runtime.py",
        "python/jittor_utils/compiler.py",
        "src/core/op.cc",
        "backends/cuda/kernels/matmul.cc",
    ],
)
@pytest.mark.parametrize("status", [" M", "??"])
def test_performance_core_source_rejects_dirty_runtime_paths(
    tmp_path, monkeypatch, dirty_path, status
):
    directory = tmp_path / "python/jittor"
    module = SimpleNamespace(__name__="jittor", __file__=str(directory / "__init__.py"))

    def git(command, **kwargs):
        assert command[:3] == ["git", "-C", str(directory)]
        args = command[3:]
        if args[0] == "status":
            assert args[:4] == ["status", "--porcelain", "--untracked-files=all", "--"]
            dirty_file = tmp_path / dirty_path
            if any(dirty_file.is_relative_to(Path(path)) for path in args[4:]):
                return f"{status} {dirty_path}\n"
            return ""
        return {
            ("rev-parse", "HEAD"): "fixed-commit",
            ("rev-parse", "HEAD^{tree}"): "fixed-tree",
            ("rev-parse", "--show-toplevel"): str(tmp_path),
        }[tuple(args)]

    monkeypatch.setattr(worker.subprocess, "check_output", git)
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        worker.source_info(module, revision="fixed-commit", tree="fixed-tree")


def test_performance_clean_core_source_records_fixed_identity(tmp_path, monkeypatch):
    directory = tmp_path / "python/jittor"
    module = SimpleNamespace(__name__="jittor", __file__=str(directory / "__init__.py"))

    def git(command, **kwargs):
        assert command[:3] == ["git", "-C", str(directory)]
        args = command[3:]
        if args[0] == "status":
            assert args[:4] == ["status", "--porcelain", "--untracked-files=all", "--"]
            assert set(args[4:]) == {
                str(directory),
                str(tmp_path / "python/jittor_utils"),
                str(tmp_path / "src"),
                str(tmp_path / "backends"),
            }
            return ""
        return {
            ("rev-parse", "HEAD"): "fixed-commit",
            ("rev-parse", "HEAD^{tree}"): "fixed-tree",
            ("rev-parse", "--show-toplevel"): str(tmp_path),
        }[tuple(args)]

    monkeypatch.setattr(worker.subprocess, "check_output", git)
    assert worker.source_info(module, revision="fixed-commit", tree="fixed-tree") == {
        "revision": "fixed-commit",
        "tree": "fixed-tree",
    }


@pytest.mark.parametrize("workload", ["vqe_vvag", "vqe_vvag_native"])
def test_performance_requires_gradient_even_if_both_workers_omit_it(tmp_path, workload):
    for backend in ("jittor", "pytorch"):
        np.savez(tmp_path / f"{workload}-{backend}.npz", value=np.ones(2, np.float32))
    comparison = runner.compare_results(
        result_metadata(), result_metadata(), tmp_path, workload
    )
    assert comparison["status"] == "incorrect"
    assert "p50_jittor_over_pytorch" not in comparison


def test_performance_native_vvag_is_explicit_opt_in():
    arguments = [
        "--jittor-python",
        "jpython",
        "--torch-python",
        "tpython",
        "--output",
        "results",
    ]
    assert tuple(runner.parse_args(arguments).workloads) == runner.DEFAULT_WORKLOADS
    assert "vqe_vvag_native" not in runner.DEFAULT_WORKLOADS
    assert runner.parse_args(
        arguments + ["--workloads", "vqe_vvag_native"]
    ).workloads == ["vqe_vvag_native"]


def test_performance_candidate_source_is_explicit_opt_in(tmp_path):
    arguments = [
        "--jittor-python",
        "jpython",
        "--torch-python",
        "tpython",
        "--output",
        "results",
    ]
    assert runner.parse_args(arguments).plugin_source is None
    config = runner.parse_args(arguments + ["--plugin-source", str(tmp_path)])
    assert config.plugin_source == tmp_path
    assert config.jittor_tree == runner.JITTOR_TREE
    assert config.jittor_version == runner.JITTOR_VERSION == "2.0.0"
    assert config.tensorcircuit_revision == runner.TC_REVISION


def test_performance_new_runtime_uses_explicit_version_and_source_pins():
    arguments = [
        "--jittor-python",
        "jpython",
        "--torch-python",
        "tpython",
        "--output",
        "results",
        "--jittor-version",
        "2.0.2",
        "--jittor-tree",
        "candidate-tree",
        "--tensorcircuit-revision",
        "candidate-revision",
    ]
    config = runner.parse_args(arguments)
    assert config.jittor_version == "2.0.2"
    assert config.jittor_tree == "candidate-tree"
    assert config.tensorcircuit_revision == "candidate-revision"


@pytest.mark.parametrize("version", ["", " ", " 2.0.2"])
def test_performance_cli_rejects_blank_or_padded_jittor_version(version):
    with pytest.raises(SystemExit):
        runner.parse_args(
            [
                "--jittor-python",
                "jpython",
                "--torch-python",
                "tpython",
                "--output",
                "results",
                "--jittor-version",
                version,
            ]
        )


@pytest.mark.parametrize("version", ["2.0.0", "2.0.2"])
def test_performance_jittor_exact_version_validation(version):
    worker.validate_jittor_version(SimpleNamespace(__version__=version), version)


@pytest.mark.parametrize("expected", [None, "", " ", " 2.0.2", 2.0])
def test_performance_jittor_rejects_invalid_expected_version(expected):
    with pytest.raises(RuntimeError, match="nonempty exact Jittor version"):
        worker.validate_jittor_version(SimpleNamespace(__version__="2.0.2"), expected)


@pytest.mark.parametrize(
    "actual,expected",
    [
        ("2.0.2", "2.0.0"),
        ("2.0.0", "2.0.2"),
        ("2.0.2+modified", "2.0.2"),
        (None, "2.0.2"),
    ],
)
def test_performance_jittor_rejects_mismatched_runtime_version(actual, expected):
    with pytest.raises(RuntimeError, match="Expected Jittor"):
        worker.validate_jittor_version(SimpleNamespace(__version__=actual), expected)


def test_performance_legacy_request_still_requires_jittor_2_0_0():
    worker.validate_jittor_version(SimpleNamespace(__version__="2.0.0"))
    with pytest.raises(RuntimeError, match="Expected Jittor 2.0.0"):
        worker.validate_jittor_version(SimpleNamespace(__version__="2.0.2"))


def test_performance_candidate_source_only_injected_into_jittor(tmp_path, monkeypatch):
    package = tmp_path / "src/jittor_tensorcircuit"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# candidate\n")
    monkeypatch.setattr(worker.sys, "path", ["original"])
    assert worker.configure_plugin_source("pytorch", tmp_path) is None
    assert worker.configure_plugin_source("jittor", None) is None
    assert worker.sys.path == ["original"]
    assert worker.configure_plugin_source("jittor", tmp_path) == tmp_path
    assert worker.sys.path == [str(tmp_path / "src"), "original"]


def test_performance_candidate_source_rejects_missing_package(tmp_path, monkeypatch):
    monkeypatch.setattr(worker.sys, "path", ["original"])
    with pytest.raises(RuntimeError, match="must contain"):
        worker.configure_plugin_source("jittor", tmp_path)
    assert worker.sys.path == ["original"]


@pytest.mark.parametrize("dirty", [False, True])
def test_performance_candidate_source_records_identity_and_contents(
    tmp_path, monkeypatch, dirty, isolated_plugin_modules
):
    package = tmp_path / "src/jittor_tensorcircuit"
    package.mkdir(parents=True)
    init = package / "__init__.py"
    init.write_text("# candidate\n")
    nested = package / "nested/helper.py"
    nested.parent.mkdir()
    nested.write_text("# nested\n")
    module = SimpleNamespace(__file__=str(init), __version__="candidate")
    status = " M src/jittor_tensorcircuit/__init__.py" if dirty else ""

    def git(command, **kwargs):
        assert command[:3] == ["git", "-C", str(tmp_path)]
        return {
            ("rev-parse", "--show-toplevel"): str(tmp_path),
            ("rev-parse", "HEAD"): "candidate-commit",
            ("rev-parse", "HEAD^{tree}"): "candidate-tree",
            ("status", "--porcelain", "--untracked-files=all"): status,
        }[tuple(command[3:])]

    monkeypatch.setattr(worker.subprocess, "check_output", git)
    monkeypatch.setattr(
        worker.importlib.metadata,
        "distribution",
        lambda name: pytest.fail(
            "Candidate mode must not claim installed-wheel identity"
        ),
    )
    result = worker.plugin_provenance(module, tmp_path)
    assert result["plugin_mode"] == "source-candidate"
    assert result["plugin_source"] == {
        "path": str(tmp_path),
        "revision": "candidate-commit",
        "tree": "candidate-tree",
        "dirty": dirty,
        "status": [status.strip()] if dirty else [],
    }
    assert result["plugin_source_sha256"] == {
        "__init__.py": hashlib.sha256(init.read_bytes()).hexdigest(),
        "nested/helper.py": hashlib.sha256(nested.read_bytes()).hexdigest(),
    }
    init.write_text("# changed candidate\n")
    assert (
        worker.plugin_provenance(module, tmp_path)["plugin_source_sha256"]
        != result["plugin_source_sha256"]
    )


def test_performance_candidate_source_requires_checkout_root(tmp_path, monkeypatch):
    monkeypatch.setattr(
        worker.subprocess, "check_output", lambda *args, **kwargs: str(tmp_path.parent)
    )
    module = SimpleNamespace(__file__=str(tmp_path / "__init__.py"))
    with pytest.raises(RuntimeError, match="Git checkout root"):
        worker.plugin_provenance(module, tmp_path)


def test_performance_candidate_source_rejects_wrong_module_path(tmp_path):
    module = SimpleNamespace(__file__=str(tmp_path / "installed/__init__.py"))
    with pytest.raises(RuntimeError, match="selected source"):
        worker.validate_plugin_modules(module, tmp_path / "candidate")


def test_performance_candidate_source_rejects_mixed_submodules(tmp_path, monkeypatch):
    package = tmp_path / "candidate"
    module = SimpleNamespace(__file__=str(package / "__init__.py"))
    monkeypatch.setitem(
        worker.sys.modules,
        "jittor_tensorcircuit.backend",
        SimpleNamespace(__file__=str(tmp_path / "installed/backend.py")),
    )
    with pytest.raises(RuntimeError, match="outside selected source"):
        worker.validate_plugin_modules(module, package)


@pytest.mark.parametrize(
    "invalid", [None, "version", "editable", "wheel", "runtime_path", "runtime_version"]
)
def test_performance_default_plugin_still_requires_installed_beta_wheel(
    tmp_path, monkeypatch, invalid, isolated_plugin_modules
):
    package = tmp_path / "jittor_tensorcircuit"
    package.mkdir()
    init = package / "__init__.py"
    init.write_text("# installed wheel\n")
    direct = (
        {"dir_info": {"editable": True}}
        if invalid == "editable"
        else {"archive_info": {"hash": "sha256=wheel"}}
    )
    distribution = SimpleNamespace(
        version="0.1.0" if invalid == "version" else "0.1.0b1",
        locate_file=lambda relative: tmp_path / relative,
        read_text=lambda name: {
            "direct_url.json": json.dumps(direct),
            "WHEEL": None if invalid == "wheel" else "Wheel-Version: 1.0",
        }[name],
    )
    monkeypatch.setattr(
        worker.importlib.metadata, "distribution", lambda name: distribution
    )
    module = SimpleNamespace(
        __file__=(
            str(tmp_path / "candidate/__init__.py")
            if invalid == "runtime_path"
            else str(init)
        ),
        __version__="0.1.0" if invalid == "runtime_version" else "0.1.0b1",
    )
    if invalid is None:
        assert worker.plugin_provenance(module)["plugin_mode"] == "installed-wheel"
    else:
        with pytest.raises(RuntimeError, match="installed.*wheel"):
            worker.plugin_provenance(module)


@pytest.mark.parametrize(
    "name,workload,options",
    [
        ("jittor", "vqe_vvag", {"vectorized_argnums": 0}),
        ("jittor", "vqe_vvag_native", {"vectorized_argnums": 0, "native": True}),
        ("pytorch", "vqe_vvag", {"vectorized_argnums": 0}),
        ("pytorch", "vqe_vvag_native", {"vectorized_argnums": 0}),
    ],
)
def test_performance_vvag_dispatch(name, workload, options):
    calls = []
    value = object()

    class Backend:
        def vvag(self, function, **kwargs):
            calls.append((function, kwargs))
            return "transformed"

    assert worker.vqe_transform(Backend(), name, workload, value) == "transformed"
    assert calls == [(value, options)]


def test_performance_timeout_is_reported_and_group_is_terminated(tmp_path, monkeypatch):
    killed = []

    class Process:
        pid = 12345
        waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("fake worker", timeout)
            return -15

    def start_process(*args, **kwargs):
        print(
            "[performance] stage=samples event=begin",
            file=kwargs["stdout"],
            flush=True,
        )
        return Process()

    monkeypatch.setattr(runner.subprocess, "Popen", start_process)
    monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    result = runner.run_worker(
        tmp_path / "python",
        "pytorch",
        "matmul",
        tmp_path / "request.json",
        tmp_path,
        dict(device="cpu", threads=1, cuda_visible_device="0", timeout=1),
    )
    assert result["status"] == "timeout"
    assert killed == [(12345, runner.signal.SIGTERM)]
    assert Path(result["log"]).read_text(encoding="utf8") == (
        "[performance] stage=samples event=begin\n"
    )


def test_performance_unavailable_interpreter_is_reported(tmp_path):
    result = runner.run_worker(
        tmp_path / "absent-python",
        "pytorch",
        "matmul",
        tmp_path / "request.json",
        tmp_path,
        dict(device="cpu", threads=1, cuda_visible_device="0", timeout=1),
    )
    assert result["status"] == "unavailable"


@pytest.mark.parametrize("invalid", [None, "path", "version", "config", "extension"])
def test_performance_native_torch_validation_uses_metadata_not_parent_name(
    tmp_path, monkeypatch, invalid
):
    root = tmp_path / "jittor-tensorcircuit" / "torch-reference" / "site-packages"
    distribution = SimpleNamespace(
        version="2.5.1+cpu", locate_file=lambda relative: root / relative
    )
    monkeypatch.setattr(
        worker.importlib.metadata, "distribution", lambda name: distribution
    )
    module = SimpleNamespace(
        __file__=str(root / "torch/__init__.py"),
        __version__="2.5.1+cpu",
        __config__=SimpleNamespace(show=lambda: "native PyTorch build"),
        _C=SimpleNamespace(
            __file__=str(root / "torch/_C.cpython-311-x86_64-linux-gnu.so")
        ),
    )
    if invalid == "path":
        module.__file__ = str(root / "shim/torch/__init__.py")
    elif invalid == "version":
        module.__version__ = "2.0.0"
    elif invalid == "config":
        module.__config__ = SimpleNamespace()
    elif invalid == "extension":
        module._C = SimpleNamespace(__file__=str(root / "shim/_C.py"))
    if invalid is None:
        worker.validate_pytorch(module)
    else:
        with pytest.raises(RuntimeError, match="installed native PyTorch"):
            worker.validate_pytorch(module)


def test_performance_rejects_empty_sampling_configuration():
    with pytest.raises(SystemExit):
        runner.parse_args(
            [
                "--jittor-python",
                "jpython",
                "--torch-python",
                "tpython",
                "--output",
                "results",
                "--repeat",
                "0",
            ]
        )


def performance_arguments(*extra):
    return [
        "--jittor-python",
        "jpython",
        "--torch-python",
        "tpython",
        "--output",
        "results",
        *extra,
    ]


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("matrix_batch", [1, 3])
def test_performance_rectangular_inputs_and_well_conditioned_solve(
    tmp_path, dtype, matrix_batch
):
    config = dict(
        seed=9,
        nqubits=4,
        depth=2,
        batch=2,
        matrix_size=7,
        matrix_shape=(6, 4, 3),
        matrix_batch=matrix_batch,
        dtype=dtype,
        workloads=("matmul", "solve", "qr"),
    )
    path = tmp_path / "inputs.npz"
    runner.make_inputs(path, config)
    leading = (matrix_batch,) if matrix_batch > 1 else ()
    with np.load(path) as inputs:
        assert inputs["left"].shape == leading + (6, 4)
        assert inputs["right"].shape == leading + (4, 3)
        assert inputs["solve_matrix"].shape == leading + (4, 4)
        assert inputs["qr_matrix"].shape == (6, 4)
        assert inputs["q_weights"].shape == (6, 4)
        assert inputs["r_weights"].shape == (4, 4)
        for key in ("left", "right", "solve_matrix", "qr_matrix"):
            assert inputs[key].dtype == np.dtype(dtype)
        expected_real = np.float64 if dtype == "complex128" else np.float32
        assert inputs["params"].dtype == expected_real
        assert inputs["q_weights"].dtype == expected_real
        np.testing.assert_allclose(
            inputs["solve_matrix"],
            inputs["solve_matrix"].swapaxes(-1, -2).conj(),
            rtol=1e-6,
            atol=1e-6,
        )
        assert np.min(np.linalg.eigvalsh(inputs["solve_matrix"])) >= 1.99


def test_performance_does_not_allocate_unused_linalg_inputs(tmp_path):
    path = tmp_path / "inputs.npz"
    runner.make_inputs(path, dict(seed=0, nqubits=2, depth=1, batch=1, matrix_size=2))
    with np.load(path) as inputs:
        assert set(inputs.files) == {"left", "right", "params"}


@pytest.mark.parametrize(
    "extra",
    [
        ("--workloads", "qr", "--matrix-batch", "2"),
        ("--workloads", "qr_value_and_grad", "--matrix-layout", "transpose-left"),
        ("--workloads", "mps_forward", "--nqubits", "17"),
        ("--workloads", "mps_value_and_grad", "--nqubits", "17"),
        ("--matrix-shape", "3", "0", "4"),
        ("--matrix-batch", "0"),
    ],
)
def test_performance_rejects_unverified_extended_configurations(extra):
    with pytest.raises(SystemExit):
        runner.parse_args(performance_arguments(*extra))


def test_performance_extended_arguments_are_explicit_and_recordable():
    args = runner.parse_args(
        performance_arguments(
            "--workloads",
            "matmul_value_and_grad",
            "solve_value_and_grad",
            "--matrix-shape",
            "8",
            "4",
            "2",
            "--matrix-batch",
            "3",
            "--matrix-layout",
            "transpose-both",
            "--dtype",
            "complex128",
            "--backend-order",
            "jittor-first",
        )
    )
    assert args.matrix_shape == [8, 4, 2]
    assert args.matrix_batch == 3
    assert args.matrix_layout == "transpose-both"
    assert args.dtype == "complex128"
    assert args.backend_order == "jittor-first"


@pytest.mark.parametrize(
    "workload,keys",
    [
        ("qr", {"q", "r"}),
        ("qr_value_and_grad", {"value", "gradient"}),
        ("matmul_value_and_grad", {"value", "gradient_left", "gradient_right"}),
        ("solve_value_and_grad", {"value", "gradient_left", "gradient_right"}),
        ("mps_value_and_grad", {"value", "gradient"}),
        ("mps_forward", {"value"}),
    ],
)
def test_performance_extended_required_outputs(workload, keys, tmp_path):
    assert runner.required_outputs(workload) == keys
    outputs = {key: np.ones(2, np.complex64) for key in keys}
    for backend in ("jittor", "pytorch"):
        np.savez(tmp_path / f"{workload}-{backend}.npz", **outputs)
    result = runner.compare_results(
        result_metadata(), result_metadata(), tmp_path, workload
    )
    assert result["status"] == "passed"
    omitted = sorted(keys)[0]
    for backend in ("jittor", "pytorch"):
        np.savez(
            tmp_path / f"{workload}-{backend}.npz",
            **{k: v for k, v in outputs.items() if k != omitted},
        )
    result = runner.compare_results(
        result_metadata(), result_metadata(), tmp_path, workload
    )
    assert result["status"] == "incorrect"
    assert "p50_jittor_over_pytorch" not in result


def test_performance_precision_mismatch_and_strict_wide_tolerance(tmp_path):
    wide = {**result_metadata(), "precision": "complex128"}
    narrow = {**result_metadata(), "precision": "complex64"}
    result = runner.compare_results(wide, narrow, tmp_path, "matmul")
    assert result == {"status": "incomparable", "reason": "Mismatched precision"}
    for backend, value in (("jittor", 1 + 1e-6), ("pytorch", 1)):
        np.savez(
            tmp_path / f"matmul-{backend}.npz", value=np.asarray([value], np.complex128)
        )
    result = runner.compare_results(wide, wide, tmp_path, "matmul")
    assert result["status"] == "incorrect"
    assert "p50_jittor_over_pytorch" not in result


@pytest.mark.parametrize("shape", [(5, 3), (3, 3), (3, 5)])
def test_performance_qr_removes_only_phase_freedom(shape):
    rng = np.random.default_rng(11)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    q, r = np.linalg.qr(matrix)
    phase = np.exp(1j * rng.uniform(-2, 2, size=q.shape[-1]))
    canonical = worker.canonical_qr({"q": q, "r": r})
    other = worker.canonical_qr({"q": q * phase, "r": r * phase.conj()[:, None]})
    for key in canonical:
        np.testing.assert_allclose(canonical[key], other[key], rtol=1e-12, atol=1e-12)
    validation = worker.validate_qr(canonical, matrix, rtol=1e-12, atol=1e-12)
    assert validation["qr_reconstruction_max_abs"] < 1e-12
    with pytest.raises(AssertionError):
        worker.validate_qr(
            {"q": canonical["q"] * 2, "r": canonical["r"]},
            matrix,
            rtol=1e-12,
            atol=1e-12,
        )


def test_performance_qr_rejects_zero_diagonal():
    with pytest.raises(ValueError, match="full-rank"):
        worker.canonical_qr({"q": np.eye(2), "r": np.zeros((2, 2))})


def test_performance_nested_output_sync_keeps_every_gradient():
    items = [object() for _ in range(4)]
    assert (
        worker.leaves({"value": items[0], "gradient": (items[1], [items[2], items[3]])})
        == items
    )


@pytest.mark.parametrize("workload", ["matmul_value_and_grad", "solve_value_and_grad"])
def test_performance_two_input_gradient_wrapper_reused(workload):
    transformed, invoked = [], []

    class Backend:
        def value_and_grad(self, function, argnums):
            transformed.append((function, argnums))

            def wrapped(left, right):
                invoked.append((left, right))
                return 3, (4, 5)

            return wrapped

    function, left, right = object(), object(), object()
    call = worker.two_input_value_and_grad(Backend(), function, left, right)
    expected = {"value": 3, "gradient_left": 4, "gradient_right": 5}
    assert call() == call() == expected
    assert transformed == [(function, (0, 1))]
    assert invoked == [(left, right), (left, right)]


@pytest.mark.parametrize(
    "workload", ["qr_value_and_grad", "mps_value_and_grad", "vqe_value_and_grad"]
)
def test_performance_zero_gradient_is_not_a_speed_win(workload):
    dtype = np.complex64 if workload.startswith("qr") else np.float32
    with pytest.raises(ValueError, match="Degenerate"):
        worker.validate_output_arrays(
            {"value": np.asarray(1, np.float32), "gradient": np.zeros(3, dtype)},
            workload,
            "complex64",
        )


def test_performance_complex_gradients_are_not_downcast():
    arrays = {
        "value": np.asarray(1, np.float64),
        "gradient_left": np.ones(3, np.complex128),
        "gradient_right": np.ones(3, np.complex128),
    }
    worker.validate_output_arrays(arrays, "solve_value_and_grad", "complex128")
    arrays["gradient_right"] = arrays["gradient_right"].astype(np.complex64)
    with pytest.raises(RuntimeError, match="dtype"):
        worker.validate_output_arrays(arrays, "solve_value_and_grad", "complex128")


def test_performance_linalg_loss_uses_sum_not_small_gradient_mean():
    backend = SimpleNamespace(real=np.real, conj=np.conj, sum=np.sum)
    values = np.full((64, 64), 1 + 2j, np.complex64)
    assert worker.squared_magnitude_sum(backend, values) == 64 * 64 * 5
    weights = np.full((64, 64), 2, np.float32)
    assert worker.squared_magnitude_sum(backend, values, weights) == 64 * 64 * 10


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_performance_linalg_nonfinite_gradient_is_rejected(bad):
    arrays = {
        "value": np.asarray(1, np.float32),
        "gradient_left": np.asarray([1, bad], np.complex64),
        "gradient_right": np.ones(2, np.complex64),
    }
    with pytest.raises(ValueError, match="Nonfinite"):
        worker.validate_output_arrays(arrays, "matmul_value_and_grad", "complex64")


def test_performance_tfim_is_non_degenerate_and_entangling():
    class Circuit:
        def __init__(self, n, split=None):
            assert n == 2
            self.split = split
            self.state = np.asarray([1, 0, 0, 0], np.complex128)

        def single(self, gate, index):
            self.state = (
                np.kron(gate, np.eye(2)) if index == 0 else np.kron(np.eye(2), gate)
            ) @ self.state

        def h(self, index):
            self.single(np.asarray([[1, 1], [1, -1]]) / np.sqrt(2), index)

        def rx(self, index, theta):
            self.single(
                np.cos(theta / 2) * np.eye(2)
                - 1j * np.sin(theta / 2) * np.asarray([[0, 1], [1, 0]]),
                index,
            )

        def rzz(self, left, right, theta):
            assert (left, right) == (0, 1)
            self.state = np.exp(-0.5j * theta * np.asarray([1, -1, -1, 1])) * self.state

        def expectation_ps(self, x=(), z=()):
            factors = []
            for index in range(2):
                factors.append(
                    np.asarray([[0, 1], [1, 0]])
                    if index in x
                    else np.diag([1, -1]) if index in z else np.eye(2)
                )
            return np.vdot(self.state, np.kron(*factors) @ self.state)

    tc = SimpleNamespace(Circuit=Circuit, MPSCircuit=Circuit)
    backend = SimpleNamespace(real=np.real)
    params = np.asarray([[[0.3, 0], [0.2, 0.4]]])
    circuit = worker.tfim_circuit(tc, params, 2, 1, mps=True)
    assert circuit.split == {}
    assert np.linalg.svd(circuit.state.reshape(2, 2), compute_uv=False)[1] > 0.05
    changed = params.copy()
    changed[0, 0, 0] += 0.01
    assert (
        abs(
            worker.vqe(tc, backend, changed, 2, 1)
            - worker.vqe(tc, backend, params, 2, 1)
        )
        > 1e-4
    )


class TrainabilityTensor:
    def __init__(self, enabled):
        self.requires_grad = enabled

    def requires_grad_(self, enabled):
        self.requires_grad = enabled

    def start_grad(self):
        self.requires_grad = True

    def stop_grad(self):
        self.requires_grad = False


class TrainabilityFramework:
    def __init__(self):
        self.flags = SimpleNamespace(no_grad=False)
        self.scopes = []

    def is_grad_enabled(self):
        return not self.flags.no_grad

    def scope(self, enabled):
        framework = self

        class Scope:
            def __enter__(self):
                self.previous = framework.flags.no_grad
                framework.flags.no_grad = not enabled
                framework.scopes.append(enabled)

            def __exit__(self, *_):
                framework.flags.no_grad = self.previous

        return Scope()

    def no_grad(self):
        return self.scope(False)

    def enable_grad(self):
        return self.scope(True)


@pytest.mark.parametrize("name", ["jittor", "pytorch"])
@pytest.mark.parametrize("mode", ["inference", "trainable", "backend-default"])
def test_performance_forward_modes_control_inputs_scope_and_outputs(name, mode):
    framework = TrainabilityFramework()
    tensor = TrainabilityTensor(name == "jittor")

    def operation():
        # Like a newly created constant inside Circuit, this flag must also be
        # disabled by inference's global scope, not just by detached inputs.
        return {
            "value": TrainabilityTensor(
                framework.is_grad_enabled() and tensor.requires_grad
            )
        }

    call, check_inputs, check_outputs, metadata, scope = worker.configure_execution(
        name, framework, operation, (tensor,), "vqe_forward", mode
    )
    expected = name == "jittor" if mode == "backend-default" else mode == "trainable"
    for _ in range(2):
        with scope():
            check_inputs()
            check_outputs(call())
    assert metadata["input_requires_grad"] == [expected]
    assert metadata["output_requires_grad"] == {"value": [expected]}
    assert metadata["effective_mode"] == mode
    assert framework.is_grad_enabled()
    assert framework.scopes == (
        [] if mode == "backend-default" else [expected, expected]
    )


@pytest.mark.parametrize("name", ["jittor", "pytorch"])
@pytest.mark.parametrize("mode", ["inference", "trainable", "backend-default"])
@pytest.mark.parametrize("workload", ["vqe_value_and_grad", "vqe_vvag_native"])
def test_performance_forward_mode_never_disables_autodiff(name, mode, workload):
    framework = TrainabilityFramework()
    tensor = TrainabilityTensor(name == "jittor")

    def operation():
        assert framework.is_grad_enabled()
        return {
            "value": TrainabilityTensor(False),
            "gradient": TrainabilityTensor(False),
        }

    call, check_inputs, check_outputs, metadata, scope = worker.configure_execution(
        name, framework, operation, (tensor,), workload, mode
    )
    with scope():
        check_inputs()
        check_outputs(call())
    assert metadata["effective_mode"] == "value-and-grad"
    assert tensor.requires_grad == (name == "jittor")
    assert framework.scopes == []


@pytest.mark.parametrize(
    "workload", [name for name in runner.WORKLOADS if "grad" in name]
)
def test_performance_all_gradient_workloads_have_explicit_execution_class(workload):
    assert worker.is_gradient_workload(workload)


def test_performance_forward_mode_defaults_preserve_old_invocations():
    assert runner.parse_args(performance_arguments()).forward_mode == "backend-default"
    for mode in ("inference", "trainable", "backend-default"):
        assert (
            runner.parse_args(
                performance_arguments("--forward-mode", mode)
            ).forward_mode
            == mode
        )


def execution_metadata(mode, *, gradient=False):
    enabled = mode == "trainable"
    return dict(
        requested_forward_mode=mode,
        effective_mode="value-and-grad" if gradient else mode,
        input_requires_grad=[enabled],
        output_requires_grad={
            "value": [enabled],
            **({"gradient": [enabled]} if gradient else {}),
        },
        grad_enabled_during_call=enabled,
    )


@pytest.mark.parametrize("mode", ["inference", "trainable", "backend-default"])
def test_performance_new_invocations_require_trainability_metadata(tmp_path, mode):
    result = runner.compare_results(
        result_metadata(), result_metadata(), tmp_path, "matmul", mode
    )
    assert result["status"] == "incomparable"
    assert "p50_jittor_over_pytorch" not in result


@pytest.mark.parametrize("mode", ["inference", "trainable"])
@pytest.mark.parametrize(
    "invalid", ["input", "output", "scope", "type", "effective", "missing"]
)
def test_performance_explicit_trainability_mismatch_is_not_a_win(
    tmp_path, mode, invalid
):
    execution = execution_metadata(mode)
    result = {**result_metadata(), "execution": execution}
    bad = json.loads(json.dumps(result))
    metadata = bad["execution"]
    if invalid == "input":
        metadata["input_requires_grad"][0] = mode != "trainable"
    elif invalid == "output":
        metadata["output_requires_grad"]["value"][0] = mode != "trainable"
    elif invalid == "scope":
        metadata["grad_enabled_during_call"] = mode != "trainable"
    elif invalid == "type":
        metadata["input_requires_grad"] = ["false"]
    elif invalid == "effective":
        metadata["effective_mode"] = "backend-default"
    else:
        del metadata["output_requires_grad"]
    comparison = runner.compare_results(bad, result, tmp_path, "matmul", mode)
    assert comparison["status"] == "incomparable"
    assert "p50_jittor_over_pytorch" not in comparison


@pytest.mark.parametrize("gradient", [False, True])
def test_performance_default_and_autodiff_record_native_trainability_differences(
    gradient,
):
    mode = "inference" if gradient else "backend-default"
    a = execution_metadata(mode, gradient=gradient)
    b = json.loads(json.dumps(a))
    a["input_requires_grad"] = [True]
    a["output_requires_grad"] = {key: [True] for key in a["output_requires_grad"]}
    a["grad_enabled_during_call"] = True
    if gradient:
        b["grad_enabled_during_call"] = True
    workload = "vqe_value_and_grad" if gradient else "vqe_forward"
    assert (
        runner.execution_mismatch({"execution": a}, {"execution": b}, workload, mode)
        is None
    )


def test_performance_trainability_changes_are_rejected_between_calls():
    framework = TrainabilityFramework()
    tensor = TrainabilityTensor(True)
    call, check_inputs, check_outputs, _, scope = worker.configure_execution(
        "jittor",
        framework,
        lambda: {"value": TrainabilityTensor(False)},
        (tensor,),
        "matmul",
        "inference",
    )
    with scope():
        check_outputs(call())
        tensor.requires_grad = True
        with pytest.raises(RuntimeError, match="Input trainability changed"):
            check_inputs()
        with pytest.raises(RuntimeError, match="Output trainability changed"):
            check_outputs({"value": TrainabilityTensor(True)})


@pytest.mark.parametrize("initially_trainable", [False, True])
def test_performance_policy_changes_are_materialized_before_timing(initially_trainable):
    events = []
    tensor = TrainabilityTensor(initially_trainable)

    def start():
        assert not initially_trainable, "Must not detach an already trainable Var"
        events.append("start_grad")
        tensor.requires_grad = True

    tensor.start_grad = start

    def synchronize(inputs):
        assert inputs == (tensor,)
        assert tensor.requires_grad
        events.append("synchronize")

    worker.configure_execution(
        "jittor",
        TrainabilityFramework(),
        lambda: None,
        (tensor,),
        "matmul",
        "trainable",
        synchronize_inputs=synchronize,
    )
    assert events == (
        ["synchronize"] if initially_trainable else ["start_grad", "synchronize"]
    )


def test_performance_execution_context_and_assertions_are_outside_timer(monkeypatch):
    events = []

    class Scope:
        def __enter__(self):
            events.append("enter")

        def __exit__(self, *_):
            events.append("exit")

    def clock():
        events.append("clock")
        return float(len(events))

    monkeypatch.setattr(worker.time, "perf_counter", clock)
    worker.measure(
        lambda: events.append("call"),
        lambda result: events.append("sync"),
        lambda result: events.append("outputs"),
        lambda result: {"value": np.asarray(1)},
        1,
        1,
        lambda: events.append("inputs"),
        execution_scope=Scope,
    )
    assert (
        events
        == ["enter", "inputs", "clock", "call", "sync", "clock", "outputs", "exit"] * 3
    )


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_performance_spectral_inputs_are_separated_and_reproducible(tmp_path, dtype):
    config = dict(
        seed=3,
        nqubits=2,
        depth=1,
        batch=1,
        matrix_size=5,
        dtype=dtype,
        matrix_shape=(7, 5, 2),
        workloads=("svd", "eigh"),
    )
    paths = [tmp_path / "a.npz", tmp_path / "b.npz"]
    for path in paths:
        runner.make_inputs(path, config)
    with np.load(paths[0]) as a, np.load(paths[1]) as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
        assert a["svd_matrix"].shape == (7, 5)
        assert a["eigh_matrix"].shape == (5, 5)
        assert a["svd_matrix"].dtype == a["eigh_matrix"].dtype == np.dtype(dtype)
        np.testing.assert_allclose(
            np.linalg.svd(a["svd_matrix"], compute_uv=False),
            np.linspace(3, 1, 5),
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            np.linalg.eigvalsh(a["eigh_matrix"]), np.linspace(1, 3, 5), rtol=1e-6
        )
        for key in (
            "svd_u_weights",
            "svd_s_weights",
            "svd_vh_weights",
            "eigh_values_weights",
            "eigh_vectors_weights",
        ):
            assert np.ptp(a[key]) > 0.05


def test_performance_eigh_supports_batch_without_flattening(tmp_path):
    path = tmp_path / "inputs.npz"
    runner.make_inputs(
        path,
        dict(
            seed=7,
            nqubits=2,
            depth=1,
            batch=1,
            matrix_size=3,
            matrix_batch=4,
            workloads=("eigh",),
        ),
    )
    with np.load(path) as arrays:
        matrix = arrays["eigh_matrix"]
        assert matrix.shape == (4, 3, 3)
        w, v = np.linalg.eigh(matrix)
        factors = worker.canonical_spectral({"eigenvalues": w, "eigenvectors": v})
        worker.validate_spectral(factors, matrix, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("shape", [(6, 4), (4, 4), (4, 6)])
def test_performance_svd_full_factors_only_remove_column_phases(shape):
    rng = np.random.default_rng(13)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    phase = np.exp(1j * rng.uniform(-2, 2, size=s.size))
    canonical = worker.canonical_spectral(dict(u=u, s=s, vh=vh))
    changed = worker.canonical_spectral(
        dict(u=u * phase, s=s, vh=vh * phase.conj()[:, None])
    )
    for key in canonical:
        np.testing.assert_allclose(canonical[key], changed[key], rtol=1e-12, atol=1e-12)
    worker.validate_spectral(canonical, matrix, rtol=1e-12, atol=1e-12)
    # A plain V transpose (the legacy TN PyTorch decomposition's return) is
    # not V^H. Magnitude-only losses would miss this oracle defect.
    with pytest.raises(AssertionError):
        worker.validate_spectral(
            dict(u=u, s=s, vh=vh.conj()), matrix, rtol=1e-12, atol=1e-12
        )


def test_performance_spectral_factors_use_public_backend_without_oracle_patch():
    matrix = np.asarray([[2 + 0.1j, 0.4 - 0.2j], [0.3 + 0.5j, 1.2 - 0.4j]])
    u, s, vh = np.linalg.svd(matrix)
    calls = []

    def legacy_svd(value):
        assert value is matrix
        calls.append(value)
        return u, s.astype(np.complex128), vh.conj(), np.zeros(0)

    backend = SimpleNamespace(svd=legacy_svd, real=np.real)
    factors = worker.spectral_factors(backend, "svd_value_and_grad", matrix)
    assert calls == [matrix]
    assert factors["s"].dtype == np.float64
    np.testing.assert_array_equal(factors["vh"], vh.conj())
    with pytest.raises(AssertionError):
        worker.validate_spectral(factors, matrix, rtol=1e-12, atol=1e-12)


def test_performance_eigh_phase_invariance_and_reconstruction_gate():
    rng = np.random.default_rng(17)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    w = np.arange(1, 5, dtype=np.float64)
    matrix = (q * w) @ q.conj().T
    phase = np.exp(1j * rng.uniform(-2, 2, size=4))
    a = worker.canonical_spectral(dict(eigenvalues=w, eigenvectors=q))
    b = worker.canonical_spectral(dict(eigenvalues=w, eigenvectors=q * phase))
    for key in a:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-12)
    worker.validate_spectral(a, matrix, rtol=1e-12, atol=1e-12)
    with pytest.raises(AssertionError):
        worker.validate_spectral(
            {**a, "eigenvalues": w + 0.1}, matrix, rtol=1e-12, atol=1e-12
        )
    with pytest.raises(ValueError, match="strictly ascending"):
        worker.validate_spectral(
            {**a, "eigenvalues": np.ones(4)}, matrix, rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_performance_scan_has_independent_forward_and_gradient_gate(axis):
    matrix = np.asarray([[1 + 2j, 3 - 1j, -2 + 1j], [2 - 3j, 1 + 2j, 4 + 1j]])
    expected = np.cumsum(matrix, axis=axis)
    gradient = 2 * np.flip(
        np.cumsum(np.flip(expected, axis=axis), axis=axis), axis=axis
    )
    forward = {"value": expected}
    autodiff = {"value": np.sum(np.abs(expected) ** 2), "gradient": gradient}
    for arrays in (forward, autodiff):
        worker.validate_scan(arrays, matrix, axis, rtol=1e-12, atol=1e-12)
    with pytest.raises(AssertionError):
        worker.validate_scan(
            {**autodiff, "gradient": gradient * 0.9},
            matrix,
            axis,
            rtol=1e-12,
            atol=1e-12,
        )


def test_performance_scan_rejects_numpy_scalar_broadcasting():
    with pytest.raises(ValueError, match="output shape"):
        worker.validate_scan(
            {"value": np.asarray(1)}, np.ones((1, 1)), 0, rtol=1e-12, atol=1e-12
        )
    with pytest.raises(ValueError, match="loss/gradient shapes"):
        worker.validate_scan(
            {"value": np.asarray(1), "gradient": np.asarray(2)},
            np.ones((1, 1)),
            0,
            rtol=1e-12,
            atol=1e-12,
        )


@pytest.mark.parametrize(
    "extra",
    [
        ("--workloads", "svd", "--matrix-batch", "2"),
        ("--workloads", "svd", "--matrix-layout", "transpose-left"),
        ("--workloads", "eigh", "--matrix-layout", "transpose-left"),
        ("--workloads", "cumsum", "--scan-axis", "2"),
        ("--workloads", "cumsum", "--matrix-layout", "transpose-right"),
        ("--workloads", "sample_state"),
        ("--workloads", "sample_state", "--forward-mode", "trainable"),
        ("--workloads", "pauli_expectations", "--nqubits", "17"),
    ],
)
def test_performance_new_families_reject_unsupported_modes(extra):
    with pytest.raises(SystemExit):
        runner.parse_args(performance_arguments(*extra))


@pytest.mark.parametrize(
    "workload,outputs",
    [
        (
            "svd",
            {
                "u": np.ones((2, 2), np.complex64),
                "s": np.ones(2, np.float32),
                "vh": np.ones((2, 2), np.complex64),
            },
        ),
        (
            "eigh",
            {
                "eigenvalues": np.ones(2, np.float32),
                "eigenvectors": np.ones((2, 2), np.complex64),
            },
        ),
        ("cumsum", {"value": np.ones((2, 3), np.complex64)}),
        (
            "cumsum_value_and_grad",
            {
                "value": np.asarray(1, np.float32),
                "gradient": np.ones((2, 3), np.complex64),
            },
        ),
        (
            "svd_value_and_grad",
            {
                "value": np.asarray(1, np.float32),
                "gradient": np.ones((2, 3), np.complex64),
            },
        ),
        (
            "eigh_value_and_grad",
            {
                "value": np.asarray(1, np.float32),
                "gradient": np.ones((2, 2), np.complex64),
            },
        ),
        ("pauli_expectations", {"value": np.ones(3, np.float32)}),
        ("sample_state", {"value": np.ones(3, np.int64)}),
    ],
)
def test_performance_new_output_contracts_are_complete(tmp_path, workload, outputs):
    assert runner.required_outputs(workload) == set(outputs)
    worker.validate_output_arrays(outputs, workload, "complex64")
    metadata = result_metadata()
    if workload in ("pauli_expectations", "sample_state"):
        metadata["validation"] = {"complete_state_reference_saved": True}
        for backend in ("jittor", "pytorch"):
            np.savez(
                tmp_path / f"{workload}-{backend}-state-validation.npz",
                state=np.asarray([1, 0, 0, 0], np.complex64),
                probability=np.asarray([1, 0, 0, 0], np.float32),
            )
    for backend in ("jittor", "pytorch"):
        np.savez(tmp_path / f"{workload}-{backend}.npz", **outputs)
    assert (
        runner.compare_results(metadata, metadata, tmp_path, workload)["status"]
        == "passed"
    )
    np.savez(
        tmp_path / f"{workload}-jittor.npz",
        **{k: v for k, v in outputs.items() if k != next(iter(outputs))},
    )
    assert (
        runner.compare_results(metadata, metadata, tmp_path, workload)["status"]
        == "incorrect"
    )


def test_performance_numpy_pauli_reference_keeps_every_term_and_norm():
    bell = np.asarray([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2)
    np.testing.assert_allclose(
        worker.numpy_pauli_expectations(bell, 2), [0, 0, 1], atol=1e-6
    )
    np.testing.assert_allclose(
        worker.numpy_pauli_expectations(bell * 0.5, 2), [0, 0, 0.25], atol=1e-6
    )


@pytest.mark.parametrize("workload", ["sample_state", "pauli_expectations"])
@pytest.mark.parametrize(
    "failure",
    [
        None,
        "missing",
        "metadata",
        "phase",
        "probability",
        "dtype",
        "shape",
        "nonfinite",
    ],
)
def test_performance_matching_samples_or_terms_do_not_hide_wrong_state(
    tmp_path, workload, failure
):
    metadata = result_metadata()
    metadata["validation"] = {"complete_state_reference_saved": failure != "metadata"}
    for backend in ("jittor", "pytorch"):
        values = np.ones(3, np.int64 if workload == "sample_state" else np.float32)
        np.savez(tmp_path / f"{workload}-{backend}.npz", value=values)
        state = np.asarray([1, 0, 0, 0], np.complex64)
        probability = np.asarray([1, 0, 0, 0], np.float32)
        if backend == "jittor":
            if failure == "missing":
                continue
            if failure == "phase":
                state *= 1j
            elif failure == "probability":
                probability = probability[::-1].copy()
            elif failure == "dtype":
                state = state.astype(np.complex128)
            elif failure == "shape":
                state = state.reshape((2, 2))
            elif failure == "nonfinite":
                state[0] = np.nan
        np.savez(
            tmp_path / f"{workload}-{backend}-state-validation.npz",
            state=state,
            probability=probability,
        )
    result = runner.compare_results(metadata, metadata, tmp_path, workload)
    assert result["status"] == ("passed" if failure is None else "incorrect")
    assert ("p50_jittor_over_pytorch" in result) == (failure is None)


@pytest.mark.parametrize(
    "family,arrays",
    [
        (
            "svd",
            {
                "u": np.eye(2, dtype=np.complex128),
                "s": np.asarray([2, 1], np.float32),
                "vh": np.eye(2, dtype=np.complex64),
            },
        ),
        (
            "eigh",
            {
                "eigenvalues": np.asarray([1, 2], np.float64),
                "eigenvectors": np.eye(2, dtype=np.complex64),
            },
        ),
    ],
)
def test_performance_spectral_ad_validation_factors_keep_dtype_contract(family, arrays):
    with pytest.raises(RuntimeError, match="dtype"):
        worker.validate_output_arrays(arrays, family, "complex64")


def test_performance_state_sampling_uses_shared_status_not_backend_seed(tmp_path):
    config = dict(
        seed=7,
        nqubits=2,
        depth=1,
        batch=1,
        matrix_size=2,
        workloads=("sample_state",),
        shots=12,
    )
    path = tmp_path / "inputs.npz"
    runner.make_inputs(path, config)
    with np.load(path) as arrays:
        status = arrays["sample_status"]
        assert status.shape == (12,) and status.dtype == np.float32
        assert np.all((status > 0) & (status < 1))
    bell = np.asarray([1, 0, 0, 1], np.complex64) / np.sqrt(2)
    np.testing.assert_array_equal(
        worker.numpy_state_samples(bell, np.asarray([0.1, 0.2, 0.8, 0.9])), [3, 3, 0, 0]
    )


def test_performance_integer_samples_are_compared_exactly(tmp_path):
    for backend, value in (("jittor", 10001), ("pytorch", 10000)):
        np.savez(
            tmp_path / f"sample_state-{backend}.npz",
            value=np.asarray([value], np.int64),
        )
    comparison = runner.compare_results(
        result_metadata(), result_metadata(), tmp_path, "sample_state"
    )
    assert comparison["status"] == "incorrect"
    assert "p50_jittor_over_pytorch" not in comparison


@pytest.mark.parametrize("native_dtype", ["int32", "int64"])
def test_performance_sample_normalization_is_inside_public_call(native_dtype):
    events = []
    status = np.asarray([0.1, 0.9], np.float32)
    samples = np.asarray([3, 0], native_dtype)

    class Circuit:
        def sample(self, **kwargs):
            events.append("sample")
            assert kwargs["batch"] == 2
            assert kwargs["allow_state"] is True
            assert kwargs["format"] == "sample_int"
            assert kwargs["status"] is status
            return samples

    class Backend:
        def dtype(self, value):
            events.append("native-dtype")
            assert value is samples
            return value.dtype.name

        def cast(self, value, dtype):
            events.append("cast")
            assert value is samples and dtype == "int64"
            return value.astype(dtype)

    result, original_dtype = worker.sample_state_int64(Backend(), Circuit(), 2, status)
    assert events == ["sample", "native-dtype", "cast"]
    assert original_dtype == native_dtype and result.dtype == np.int64
    np.testing.assert_array_equal(result, samples)
    worker.validate_output_arrays({"value": result}, "sample_state", "complex64")


@pytest.mark.parametrize("native_dtype", ["float32", "float64", "bool", "uint64"])
def test_performance_sample_normalization_does_not_hide_invalid_native_dtype(
    native_dtype,
):
    class Circuit:
        def sample(self, **kwargs):
            return np.ones(2, native_dtype)

    class Backend:
        def dtype(self, value):
            return value.dtype.name

        def cast(self, value, dtype):
            pytest.fail("Invalid public samples must not be silently cast")

    with pytest.raises(RuntimeError, match="native sample dtype"):
        worker.sample_state_int64(Backend(), Circuit(), 2, np.asarray([0.1, 0.9]))


def test_performance_sample_output_keeps_strict_int64_gate():
    with pytest.raises(RuntimeError, match="dtype"):
        worker.validate_output_arrays(
            {"value": np.asarray([0, 3], np.int32)}, "sample_state", "complex64"
        )


@pytest.mark.parametrize("bad", [0, 1, np.nan, np.inf])
def test_performance_sample_status_domain_is_checked(bad):
    with pytest.raises(ValueError, match="strictly inside"):
        worker.numpy_state_samples(np.ones(4, np.complex64), np.asarray([bad]))


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(4, np.complex64),
        np.ones(4, np.complex128),
        np.ones((2, 2), np.complex64),
        np.full(4, np.nan, np.complex64),
    ],
)
def test_performance_complete_state_domain_is_checked(bad):
    with pytest.raises(ValueError, match="Complete state"):
        worker.validate_state_array(bad, 2, "complex64")


@pytest.mark.parametrize("failure", [None, "missing", "state", "bond", "energy"])
def test_performance_truncated_mps_needs_complete_state_agreement(tmp_path, failure):
    workload = "mps_truncated_value_and_grad"
    a = result_metadata()
    a["validation"] = dict(
        truncated_state_energy_checked=True,
        mps_split_rules={"max_singular_values": 1},
        mps_bond_dimensions=[1],
    )
    b = json.loads(json.dumps(a))
    if failure == "bond":
        a["validation"]["mps_bond_dimensions"] = [2]
    if failure == "energy":
        a["validation"]["truncated_state_energy_checked"] = False
    for backend in ("jittor", "pytorch"):
        np.savez(
            tmp_path / f"{workload}-{backend}.npz",
            value=np.asarray(1, np.float32),
            gradient=np.ones(3, np.float32),
        )
        if failure == "missing" and backend == "jittor":
            continue
        state = np.asarray([1, 0, 0, 0], np.complex64)
        if failure == "state" and backend == "jittor":
            state[1] = 0.1
        np.savez(
            tmp_path / f"{workload}-{backend}-dense-validation.npz",
            mps_state=state,
            dense_state=state,
        )
    result = runner.compare_results(a, b, tmp_path, workload)
    assert result["status"] == ("passed" if failure is None else "incorrect")
    assert ("p50_jittor_over_pytorch" in result) == (failure is None)
