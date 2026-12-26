"""Shared pytest fixtures for the Jittor backend."""

import copy
from typing import Any, Iterator

import numpy as np
import pytest

_MISSING = object()


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the explicit device profile used by the test process."""
    parser.addoption(
        "--jittor-device",
        choices=("cpu", "cuda", "acl"),
        default="cpu",
        help="Run the Jittor backend tests on CPU, NVIDIA CUDA or Ascend ACL.",
    )


@pytest.fixture(scope="session")
def jittor_device(pytestconfig: pytest.Config) -> str:
    """Resolve and validate the process-wide Jittor device profile."""
    device = str(pytestconfig.getoption("--jittor-device"))
    if device != "cpu":
        import jittor as jt

        if device == "cuda" and not (
            jt.compiler.has_cuda and getattr(jt.compiler, "is_cuda", False)
        ):
            pytest.fail("CUDA was requested, but Jittor did not detect a CUDA compiler")
        if device == "acl" and not getattr(jt.compiler, "has_acl", False):
            pytest.fail("ACL was requested, but Jittor did not detect Ascend ACL")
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
        if jittor_device == "acl":
            jt.flags.use_acl = 1
        else:
            jt.flags.use_cuda = int(jittor_device == "cuda")
        backend = tc.set_backend("jittor")
        old_generator = getattr(backend, "g", _MISSING)
        if isinstance(old_generator, np.random.Generator):
            old_generator_state = copy.deepcopy(old_generator.bit_generator.state)
        elif isinstance(old_generator, jt.core.Generator):
            old_generator_state = old_generator.get_state()
        tc.set_dtype("complex64")
        tc.set_contractor("greedy")

        if jittor_device != "cpu":
            probe = jt.ones((1,), dtype="float32")
            probe.sync()
            if probe.location() != "device":
                pytest.fail(
                    f"{jittor_device} was requested, but a materialized Jittor tensor is on "
                    f"{probe.location()}"
                )
            if jittor_device == "acl" and jt.core.dispatch_context([probe])[0] != "acl":
                pytest.fail("ACL was requested, but the probe did not dispatch to ACL")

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
