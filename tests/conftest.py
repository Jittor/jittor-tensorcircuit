"""Shared pytest fixtures for the Jittor backend."""

import copy
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, Dict, Iterator, Tuple

import numpy as np
import pytest

ReferenceResult = Tuple[Dict[str, np.ndarray], Dict[str, Any]]
_MISSING = object()


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the explicit device profile used by the test process."""
    parser.addoption(
        "--jittor-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Run the Jittor backend tests on CPU or CUDA.",
    )


@pytest.fixture(scope="session")
def jittor_device(pytestconfig: pytest.Config) -> str:
    """Resolve and validate the process-wide Jittor device profile."""
    device = str(pytestconfig.getoption("--jittor-device"))
    if device == "cuda":
        import jittor as jt

        if not jt.compiler.has_cuda:
            pytest.fail("CUDA was requested, but Jittor did not detect a CUDA compiler")
    return device


@pytest.fixture
def jittorb(jittor_device: str) -> Iterator[Any]:
    """Install an isolated complex64 Jittor TensorCircuit runtime."""
    import jittor as jt
    import tensorcircuit as tc
    from tensorcircuit import cons

    import jittor_tensorcircuit as jtc

    old_backend = tc.backend.name
    old_dtype = cons.dtypestr
    old_contractor = cons.contractor
    old_use_cuda = jt.flags.use_cuda
    backend = None
    old_generator: Any = _MISSING
    old_generator_state: Any = _MISSING

    jtc.enable()
    try:
        jt.flags.use_cuda = int(jittor_device == "cuda")
        backend = tc.set_backend("jittor")
        old_generator = getattr(backend, "g", _MISSING)
        if isinstance(old_generator, np.random.Generator):
            old_generator_state = copy.deepcopy(old_generator.bit_generator.state)
        elif isinstance(old_generator, jt.core.Generator):
            old_generator_state = old_generator.get_state()
        tc.set_dtype("complex64")
        tc.set_contractor("greedy")

        if jittor_device == "cuda":
            probe = jt.ones((1,), dtype="float32")
            probe.sync()
            if probe.location() != "device":
                pytest.fail(
                    "CUDA was requested, but a materialized Jittor tensor is on "
                    f"{probe.location()}"
                )

        yield backend
    finally:
        jt.flags.use_cuda = old_use_cuda
        if backend is not None:
            if old_generator is _MISSING:
                if hasattr(backend, "g"):
                    delattr(backend, "g")
            else:
                backend.g = old_generator
                if old_generator_state is not _MISSING:
                    if isinstance(old_generator, np.random.Generator):
                        old_generator.bit_generator.state = old_generator_state
                    else:
                        old_generator.set_state(old_generator_state)
        try:
            tc.set_backend(old_backend)
        finally:
            try:
                tc.set_dtype(old_dtype)
            finally:
                cons._set_global_contractor(old_contractor)


@pytest.fixture(scope="session")
def pytorch_reference(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[[str, Dict[str, np.ndarray]], ReferenceResult]:
    """Return a subprocess runner backed by the isolated PyTorch environment."""
    repository = Path(__file__).resolve().parents[1]
    cache_root = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "jittor-tensorcircuit"
    )
    python = Path(
        os.environ.get(
            "JTTC_TORCH_PYTHON",
            cache_root / "torch-reference/bin/python",
        )
    ).expanduser()
    if not python.is_absolute():
        python = repository / python
    runner = repository / "tools/torch-reference/runner.py"
    if not python.is_file():
        pytest.skip(
            "PyTorch reference environment is absent; run "
            "`scripts/setup_torch_reference.sh`"
        )

    clean_environment = os.environ.copy()
    for name in (
        "JITTOR_HOME",
        "JTCUDA_VERSION",
        "nvcc_path",
        "conv_opt",
        "CUDA_HOME",
        "CUDA_PATH",
        "CPATH",
        "LD_LIBRARY_PATH",
        "LIBRARY_PATH",
        "PYTHONHOME",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "VIRTUAL_ENV_PROMPT",
    ):
        clean_environment.pop(name, None)
    clean_environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )

    counter = 0

    def run(case_id: str, inputs: Dict[str, np.ndarray]) -> ReferenceResult:
        nonlocal counter
        counter += 1
        work = tmp_path_factory.mktemp(f"pytorch-reference-{counter}")
        input_file = work / "input.npz"
        request_file = work / "request.json"
        output = work / "output"
        np.savez(input_file, **inputs)
        request_file.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "case_id": case_id,
                    "dtype": "complex64",
                    "device": "cpu",
                    "input_file": str(input_file),
                }
            ),
            encoding="utf-8",
        )
        try:
            process = subprocess.run(
                [str(python), str(runner), str(request_file), str(output)],
                check=False,
                capture_output=True,
                text=True,
                env=clean_environment,
                timeout=120,
            )
        except subprocess.TimeoutExpired as error:
            pytest.fail(
                f"PyTorch reference process timed out for {case_id!r} after "
                f"{error.timeout} seconds"
            )
        if process.returncode != 0:
            pytest.fail(
                "PyTorch reference process failed:\n"
                f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
            )
        metadata = json.loads((output / "result.json").read_text(encoding="utf-8"))
        with np.load(output / "result.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        return arrays, metadata

    return run
