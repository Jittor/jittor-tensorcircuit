"""DLPack value, copy and ownership contracts on the source device."""

import ctypes
import gc
from contextlib import nullcontext
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


def _signed_cupy_capsule(view):
    """Repair this test producer's metadata, never the backend import path.

    CuPy 13.6.0 divides negative byte strides by an unsigned itemsize in
    _toDlpack. A legacy capsule starts with DLTensor; its owned stride array
    can be corrected without changing its data pointer or CuPy deleter.
    This tests the consumer with a valid negative-stride CUDA producer.
    """
    capsule = view.__dlpack__()
    shape, strides = jt.core.dlpack_peek(capsule)[:2]
    expected = tuple(stride // view.itemsize for stride in view.strides)
    assert tuple(shape) == view.shape
    if tuple(strides) != expected:
        assert tuple(strides) == tuple(
            (stride % (1 << 64)) // view.itemsize for stride in view.strides
        )
        get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
        get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        get_pointer.restype = ctypes.c_void_p
        pointer = get_pointer(capsule, b"dltensor")
        tensor = ctypes.cast(pointer, ctypes.POINTER(_DLTensor)).contents
        assert tensor.ndim == view.ndim
        for axis, stride in enumerate(expected):
            tensor.strides[axis] = stride
    assert tuple(jt.core.dlpack_peek(capsule)[1]) == expected
    return capsule


def _provider(device):
    if device == "cuda":
        return pytest.importorskip("cupy")
    return np


def _producer_scope(device):
    # NumPy owns CPU storage. Native copy/gather and view creation must
    # stay on that device even when the adapter runs on Ascend.
    return jt.flag_scope(use_acl=0) if device == "acl" else nullcontext()


def _check_acl_producer(producer):
    assert producer.__dlpack_device__() == (12, 0)
    with pytest.raises(BufferError, match="CUDA"):
        producer.__dlpack__()


def _layout(value, layout):
    if layout == "transpose":
        return value.T
    if layout == "step":
        return value[:, ::2]
    if layout == "reverse":
        return value[::-1, ::-1]
    raise AssertionError(layout)


def _check_device(backend, value, device, *, internal=False):
    value.sync(device_sync=True, weak_sync=False)
    if device == "acl" and internal:
        # The native Var reports CUDA for all accelerator allocations.
        # The adapter's internal producer reports the real device kind.
        assert backend.device(value) == "gpu:0" and value.location() == "device"
        return
    assert backend.device(value) == ("gpu:0" if device == "cuda" else "cpu")
    assert value.__dlpack_device__() == ((2, 0) if device == "cuda" else (1, 0))


def _layout_capsule(view, device, layout):
    capsule = (
        _signed_cupy_capsule(view)
        if device == "cuda" and layout == "reverse"
        else view.__dlpack__()
    )
    metadata = jt.core.dlpack_peek(capsule)
    assert len(metadata) in (2, 3), metadata
    shape, strides = metadata[:2]
    assert tuple(shape) == tuple(view.shape)
    assert tuple(strides) == tuple(stride // view.itemsize for stride in view.strides)
    modern = len(metadata) == 3
    if modern:
        # These fixed, nonempty layouts fit native stride metadata. Check
        # the advertised capability itself, not the pointer we later get.
        assert type(metadata[2]) is bool
        assert metadata[2] is (layout != "reverse")
    return capsule, modern


def _producer_pointer(view, device):
    return (
        int(view.data.ptr)
        if device == "cuda"
        else int(view.__array_interface__["data"][0])
    )


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
@pytest.mark.parametrize("layout", ["transpose", "step", "reverse"])
def test_noncontiguous_dlpack_import_is_an_owned_device_copy(
    jittorb, jittor_device, dtype, layout
):
    xp = _provider(jittor_device)
    data = (np.arange(12).reshape(3, 4) / 8).astype(dtype)
    if "complex" in dtype:
        data += 0.25j
    expected = _layout(data, layout).copy()
    source = xp.asarray(data)
    view = _layout(source, layout)

    # Preserve this node's independent-storage contract: new cores expose
    # explicit copy=True, while old cores always gather these layouts.
    # The adapter's default semantics are tested separately below.
    with patch.object(jt.Var, "numpy", side_effect=AssertionError("host fetch")):
        producer, modern = _layout_capsule(view, jittor_device, layout)
        if modern:
            with _producer_scope(jittor_device):
                imported = jt.from_dlpack(producer, copy=True)
        else:
            imported = jittorb.from_dlpack(producer)
        _check_device(jittorb, imported, jittor_device)
        assert imported._storage_address != _producer_pointer(view, jittor_device)
    del producer
    # Finish the copy before mutating its producer: this checks storage
    # independence, not unsynchronized concurrent writes on CUDA streams.
    source[...] = 99
    if jittor_device == "cuda":
        xp.cuda.get_current_stream().synchronize()
    del source, view
    gc.collect()

    _check_device(jittorb, imported, jittor_device)
    assert str(imported.dtype) == dtype
    assert tuple(imported.shape) == expected.shape
    np.testing.assert_array_equal(jittorb.numpy(imported), expected)


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
@pytest.mark.parametrize("layout", ["transpose", "step", "reverse"])
def test_noncontiguous_dlpack_import_default_layout_contract(
    jittorb, jittor_device, dtype, layout
):
    xp = _provider(jittor_device)
    data = (np.arange(12).reshape(3, 4) / 8).astype(dtype)
    if "complex" in dtype:
        data += 0.25j
    expected = _layout(data, layout).copy()
    source = xp.asarray(data)
    view = _layout(source, layout)

    with patch.object(jt.Var, "numpy", side_effect=AssertionError("host fetch")):
        producer, modern = _layout_capsule(view, jittor_device, layout)
        # The known two-field core gathers all these noncontiguous layouts;
        # the three-field core advertises aliasing for positive strides.
        # Never choose the expectation from the actual returned pointer.
        expect_alias = modern and layout != "reverse"
        imported = jittorb.from_dlpack(producer)
        _check_device(jittorb, imported, jittor_device)
        assert (
            imported._storage_address == _producer_pointer(view, jittor_device)
        ) is expect_alias
    del producer
    source[...] = 99
    if jittor_device == "cuda":
        xp.cuda.get_current_stream().synchronize()
    if expect_alias:
        expected.fill(99)
    del source, view
    gc.collect()

    _check_device(jittorb, imported, jittor_device)
    assert tuple(imported.shape) == expected.shape
    assert str(imported.dtype) == dtype
    np.testing.assert_array_equal(jittorb.numpy(imported), expected)


def test_producer_dlpack_exports_signed_negative_strides(jittor_device, request):
    xp = _provider(jittor_device)
    view = xp.arange(12, dtype=xp.float64).reshape(3, 4)[::-1, ::-1]
    if jittor_device == "cuda":
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="CuPy 13.6.0 exports negative strides using unsigned division",
            )
        )
    capsule = view.__dlpack__()
    # Do not hand malformed oversized spans to the consumer. This isolates
    # the external producer regression from Jittor's valid-layout contract.
    assert tuple(jt.core.dlpack_peek(capsule)[1]) == (-4, -1)


@pytest.mark.parametrize("shape", [(), (0, 3), (1, 4)])
def test_dlpack_scalar_empty_and_singleton_shapes(jittorb, jittor_device, shape):
    xp = _provider(jittor_device)
    data = np.arange(np.prod(shape, dtype=int), dtype=np.float32).reshape(shape)
    source = xp.asarray(data)
    imported = jittorb.from_dlpack(source)
    _check_device(jittorb, imported, jittor_device)
    assert tuple(imported.shape) == shape
    np.testing.assert_array_equal(jittorb.numpy(imported), data)


def test_contiguous_dlpack_alias_and_capsule_ownership(jittorb, jittor_device):
    xp = _provider(jittor_device)
    source = xp.asarray(np.arange(6, dtype=np.float32).reshape(2, 3))
    imported = jittorb.from_dlpack(source)
    source[0, 0] = 42
    if jittor_device == "cuda":
        # This write happens after import; the producer explicitly completes
        # it before the consumer reads shared storage again.
        xp.cuda.get_current_stream().synchronize()
    _check_device(jittorb, imported, jittor_device)
    expected = np.asarray([[42, 1, 2], [3, 4, 5]], dtype=np.float32)

    # Legacy host reads can migrate the Var. Check the mutated value only after
    # exporting, releasing the producer and checking the restored device.
    capsule = jittorb.to_dlpack(imported)
    # A write after export also proves that export did not silently copy.
    source[0, 1] = 43
    expected[0, 1] = 43
    if jittor_device == "cuda":
        xp.cuda.get_current_stream().synchronize()
    del imported, source
    gc.collect()
    restored = jittorb.from_dlpack(capsule)
    _check_device(jittorb, restored, jittor_device)
    np.testing.assert_array_equal(jittorb.numpy(restored), expected)
    with pytest.raises(RuntimeError, match="consumed|only.*once|live"):
        jittorb.from_dlpack(capsule)


def test_versioned_dlpack_copy_survives_source_release(jittorb, jittor_device):
    value = jittorb.convert_to_tensor(np.asarray([1 + 2j, 3 - 4j], np.complex64))
    value = jittorb.device_move(value, "gpu:0" if jittor_device == "cuda" else "cpu")
    with _producer_scope(jittor_device):
        capsule = value.__dlpack__(max_version=(1, 0), copy=True)
    del value
    gc.collect()
    restored = jittorb.from_dlpack(capsule)
    _check_device(jittorb, restored, jittor_device)
    np.testing.assert_array_equal(jittorb.numpy(restored), [1 + 2j, 3 - 4j])


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("layout", ["step", "broadcast"])
def test_noncontiguous_dlpack_export_rejected_before_native(
    jittorb, jittor_device, dtype, layout
):
    base = jt.array(np.arange(12).reshape(3, 4), dtype=dtype)
    view = base[:, ::2] if layout == "step" else base[:, :1].broadcast((3, 4))
    # Leave the view lazy: the adapter must materialize its layout before
    # checking it, without a host fetch or creation of a dangerous capsule.
    with patch.object(jt, "to_dlpack") as native_export:
        with patch.object(jt.Var, "numpy", side_effect=AssertionError("host fetch")):
            with pytest.raises(NotImplementedError, match=r"\.contiguous\(\)"):
                jittorb.to_dlpack(view)
        native_export.assert_not_called()
    _check_device(jittorb, view, jittor_device, internal=True)
    assert not view._storage_is_contiguous()


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_explicit_contiguous_dlpack_export(jittorb, jittor_device, dtype):
    data = (np.arange(12).reshape(3, 4) / 8).astype(dtype)
    if "complex" in dtype:
        data += 0.25j
    view = jt.array(data, dtype=dtype)[:, ::2].contiguous()
    if jittor_device == "acl":
        view = jittorb.device_move(view, "gpu:0")
    with patch.object(jt.Var, "numpy", side_effect=AssertionError("host fetch")):
        capsule = jittorb.to_dlpack(view)
        if jittor_device == "acl":
            _check_acl_producer(capsule)
    restored = jittorb.from_dlpack(capsule)
    _check_device(jittorb, restored, jittor_device, internal=True)
    if jittor_device == "acl":
        assert restored._storage_address == view._storage_address
    assert str(restored.dtype) == dtype
    np.testing.assert_array_equal(jittorb.numpy(restored), data[:, ::2])


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
def test_contiguous_offset_dlpack_export_keeps_alias(jittorb, jittor_device, dtype):
    xp = _provider(jittor_device)
    data = np.arange(12).reshape(3, 4).astype(dtype)
    source = xp.asarray(data)
    base = jittorb.from_dlpack(source)
    with _producer_scope(jittor_device):
        view = base[1:]
        capsule = jittorb.to_dlpack(view)
    assert view._storage_is_contiguous()
    source[1, 0] = 37
    if jittor_device == "cuda":
        xp.cuda.get_current_stream().synchronize()
    expected = data[1:].copy()
    expected[0, 0] = 37
    del source, base, view
    gc.collect()
    restored = jittorb.from_dlpack(capsule)
    _check_device(jittorb, restored, jittor_device)
    assert str(restored.dtype) == dtype
    np.testing.assert_array_equal(jittorb.numpy(restored), expected)


def test_native_vmap_dlpack_round_trip(jittorb, jittor_device):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    value = jittorb.convert_to_tensor(data)
    target = "gpu:0" if jittor_device in ("cuda", "acl") else "cpu"
    value = jittorb.device_move(value, target)
    value.sync()

    def round_trip(x):
        assert jittorb.device(x) == target
        producer = jittorb.to_dlpack(jittorb.device_move(x, target))
        if jittor_device == "acl":
            _check_acl_producer(producer)
        else:
            assert producer.__dlpack_device__() == value.__dlpack_device__()
        restored = jittorb.from_dlpack(producer)
        assert tuple(restored.shape) == (4,)
        return restored

    mapped = jittorb.vmap(jittorb.vmap(round_trip, native=True), native=True)
    with patch.object(jt.Var, "numpy", side_effect=AssertionError("host fetch")):
        restored = mapped(value)
        _check_device(jittorb, restored, jittor_device, internal=True)
        assert restored._storage_address == value._storage_address
    np.testing.assert_array_equal(jittorb.numpy(restored), data)


def test_native_vmap_dlpack_rejects_noncontiguous_storage(jittorb):
    view = jt.ones((2, 6))[:, ::2]
    with pytest.raises(NotImplementedError, match="contiguous"):
        jittorb.vmap(jittorb.to_dlpack, native=True)(view)
