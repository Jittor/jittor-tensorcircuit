"""Native refactor-2.0 device properties and differentiable copy contracts."""

from types import SimpleNamespace

import jittor as jt
import numpy as np
import pytest


def test_native_device_count_is_the_public_core_entry(jittorb, jittor_device):
    assert jt.get_device_count is jt.core.get_device_count
    count = int(jt.get_device_count())
    assert count >= 0
    if not (jt.compiler.has_cuda or getattr(jt.compiler, "has_acl", False)):
        assert count == 0
    if jittor_device != "cpu":
        assert count > 0


@pytest.mark.parametrize(
    "location,device_id,device,expected",
    [
        ("device", 3, "cuda:3", "gpu:3"),
        ("cpu", 3, "cpu", "cpu"),
        ("none", 3, "cuda:3", "gpu:3"),
        ("none", 3, "cpu", "cpu"),
    ],
)
def test_device_reads_tensor_properties_not_ambient_device(
    jittorb, location, device_id, device, expected
):
    # No GPU3 allocation: this unit check isolates the Python property
    # contract, including a host copy that retains its source GPU index.
    tensor = SimpleNamespace(
        location=lambda: location, device_id=device_id, device=device
    )
    assert jittorb.device(tensor) == expected


def test_host_read_reports_actual_device(jittorb, jittor_device):
    # New cores retain GPU storage on ordinary host reads; legacy cores and
    # some allocator modes migrate it. Report physical residency in either case.
    expected = "gpu:0" if jittor_device != "cpu" else "cpu"
    source = jittorb.convert_to_tensor(np.asarray([-1.7, 0.2], dtype=np.float32))
    result = jittorb.floor(source)
    result.sync()
    assert jittorb.device(result) == expected
    np.testing.assert_array_equal(jittorb.numpy(result), [-2.0, 0.0])
    location = result.location()
    assert location in (("cpu", "device") if jittor_device != "cpu" else ("cpu",))
    actual_device = "gpu:0" if location == "device" else "cpu"
    assert jittorb.device(result) == actual_device
    assert jittorb.device_move(result, actual_device) is result
    host = jittorb.device_move(result, "cpu")
    host.sync()
    assert host.location() == "cpu"
    assert jittorb.device(host) == "cpu"
    assert result.location() == location
    if location == "device":
        assert host is not result
    np.testing.assert_array_equal(jittorb.numpy(host), [-2.0, 0.0])
    imported = jittorb.from_dlpack(np.arange(3, dtype=np.float32))
    assert jittorb.device(imported) == "cpu"


def test_same_device_pins_lazy_and_preserves_materialized_identity(
    jittorb, jittor_device
):
    target = "gpu:0" if jittor_device != "cpu" else "cpu"
    source = jittorb.ones((3,), dtype="float32")
    assert jittorb.device(source) == target
    assert source.location() == "none"
    fixed = jittorb.device_move(source, target)
    assert fixed is not source
    assert jittorb.device(fixed) == target
    fixed.sync()
    assert isinstance(fixed.device_id, int)
    assert jittorb.device(fixed) == target
    assert jittorb.device_move(fixed, target) is fixed
    np.testing.assert_array_equal(jittorb.numpy(fixed), np.ones(3, np.float32))


@pytest.mark.parametrize("path", ["native", "backend"])
def test_lazy_explicit_device_cannot_follow_another_gpu(jittorb, jittor_device, path):
    if jittor_device != "cuda" or int(jt.get_device_count()) < 2:
        pytest.skip("Lazy placement pinning across GPUs requires two visible CUDA GPUs")
    source = jittorb.ones((3,), dtype="float32")
    assert source.location() == "none"
    assert jittorb.device(source) == "gpu:0"
    fixed = (
        source.to_device(0)
        if path == "native"
        else jittorb.device_move(source, "gpu:0")
    )
    other = jittorb.ones((3,), dtype="float32").to_device(1)
    assert fixed is not source
    assert fixed.location() == "none"
    assert jittorb.device(fixed) == "gpu:0"
    assert jittorb.device(other) == "gpu:1"
    with pytest.raises(RuntimeError, match="same (CUDA device|backend and device)"):
        (fixed + other).sync()
    assert jittorb.device(fixed) == "gpu:0"
    assert jittorb.device(other) == "gpu:1"


@pytest.mark.parametrize("target", ["gpu:-1", "cuda:-2"])
def test_negative_gpu_index_cannot_become_a_cpu_copy(jittorb, target):
    source = jittorb.ones((2,), dtype="float32")
    with pytest.raises(IndexError, match="non-negative"):
        jittorb.device_move(source, target)


def test_unavailable_gpu_is_rejected_before_copy(jittorb):
    source = jittorb.ones((2,), dtype="float32")
    target = f"gpu:{int(jt.get_device_count())}"
    if jt.compiler.has_cuda or getattr(jt.compiler, "has_acl", False):
        with pytest.raises(IndexError, match="not visible"):
            jittorb.device_move(source, target)
    else:
        with pytest.raises(RuntimeError, match="CPU-only"):
            jittorb.device_move(source, target)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_cuda_cpu_round_trip_keeps_source_and_gradients(jittorb, jittor_device, dtype):
    if jittor_device == "cpu":
        pytest.skip("Cross-device copies require an accelerator test profile")
    data = np.asarray([0.5, -1.25, 2.0], dtype=dtype)
    if dtype == "complex64":
        data += np.asarray([0.25j, -0.5j, 0.75j], dtype=dtype)
    source = jittorb.convert_to_tensor(data)
    source.start_grad()
    source.sync()
    assert jittorb.device(source) == "gpu:0"
    original_flags = (jt.flags.use_cuda, jt.flags.device_id)

    host = jittorb.device_move(source, "cpu")
    assert host is not source
    assert jittorb.device(host) == "cpu"  # Also correct before first sync.
    assert jittorb.device(source) == "gpu:0"
    host.sync()
    assert host.location() == "cpu"
    assert jittorb.device(source) == "gpu:0"
    assert jittorb.device_move(host, "cpu") is host

    restored = jittorb.device_move(host, f"{jittor_device}:0")
    assert restored is not host
    restored.sync()
    assert restored.location() == "device"
    assert jittorb.device(restored) == "gpu:0"
    assert jittorb.dtype(restored) == dtype
    loss = jittorb.sum(jittorb.real(restored * jittorb.conj(restored)))
    gradient = jt.grad(loss, source)
    gradient.sync()
    assert jittorb.device(gradient) == "gpu:0"
    assert (jt.flags.use_cuda, jt.flags.device_id) == original_flags

    # All device assertions precede numpy(), which can migrate a Var to host.
    np.testing.assert_array_equal(jittorb.numpy(restored), data)
    np.testing.assert_allclose(jittorb.numpy(gradient), 2 * data, atol=2e-6)


def test_pending_host_copy_can_return_to_cuda(jittorb, jittor_device):
    if jittor_device == "cpu":
        pytest.skip("Pending host-to-device copies require an accelerator test profile")
    source = jittorb.ones((3,), dtype="float32") * 2
    host = jittorb.device_move(source, "cpu")
    assert jittorb.device(host) == "cpu"
    restored = jittorb.device_move(host, "gpu:0")
    restored.sync()
    assert restored.location() == "device"
    assert jittorb.device(restored) == "gpu:0"
    np.testing.assert_array_equal(jittorb.numpy(restored), np.full(3, 2, np.float32))


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("materialized", [False, True])
def test_explicit_cpu_creation_copy_arithmetic_and_constant_ad(
    jittorb, jittor_device, dtype, materialized
):
    # Construction placement, unlike .cpu() host staging, fixes the graph's
    # logical execution device. Keep the fixture's ambient profile unchanged.
    flags = (jt.flags.use_cuda, jt.flags.device_id)
    data = np.asarray([0.3, -0.7, 1.2], dtype=dtype)
    if "complex" in dtype:
        data += np.asarray([0.2j, -0.1j, 0.3j], dtype=dtype)
    placement = jt.core._set_construction_placement(0, 0)
    try:
        source = jittorb.convert_to_tensor(data)
    finally:
        jt.core._restore_construction_placement(placement)
    assert source.placement_backend == 0
    assert jittorb.device(source) == "cpu"
    if materialized:
        source.sync()
    copied = jittorb.copy(source)
    arithmetic = source * 0.5 + jittorb.conj(source)
    derivative = jittorb.grad(lambda x: jittorb.sum(jittorb.real(x)))(source)
    results = (
        (source, data),
        (copied, data),
        (arithmetic, data * 0.5 + data.conj()),
        (derivative, np.ones_like(data)),
    )
    for value, expected in results:
        value.sync()
        assert value.location() == "cpu"
        assert jittorb.device(value) == "cpu"
        assert jittorb.dtype(value) == dtype
    assert copied is not source
    assert (jt.flags.use_cuda, jt.flags.device_id) == flags
    for value, expected in results:
        np.testing.assert_allclose(jittorb.numpy(value), expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("provider", ["acl", "npu"])
def test_ascend_device_aliases(jittorb, provider):
    assert jittorb._dev2str(provider) == "gpu:0"
    assert jittorb._dev2str(f"{provider}:3") == "gpu:3"


def test_acl_dlpack_is_internal_only(jittorb, jittor_device):
    if jittor_device != "acl":
        pytest.skip("Requires ACL storage")
    value = jittorb.ones((3,), dtype="float32")
    producer = jittorb.to_dlpack(value)
    assert producer.__dlpack_device__()[0] != 2
    with pytest.raises(BufferError, match="CUDA"):
        producer.__dlpack__()
    restored = jittorb.from_dlpack(producer)
    assert jittorb.device(restored) == "gpu:0"
    np.testing.assert_array_equal(jittorb.numpy(restored), np.ones(3, np.float32))
