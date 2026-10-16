"""Framework-free tests; also runnable with pytest --noconftest."""

import importlib.util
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


def test_performance_imports_do_not_load_frameworks():
    before = set(sys.modules)
    load_tool("run")
    load_tool("worker")
    assert not {"jittor", "torch", "tensorcircuit"}.intersection(
        set(sys.modules) - before
    )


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

    monkeypatch.setattr(runner.subprocess, "Popen", lambda *args, **kwargs: Process())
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
