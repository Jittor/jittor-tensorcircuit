"""Device selection and sample ordering require no CUDA runtime."""

import pytest

from scripts.tfim_sweep import resolve_devices, shards


def test_visible_ordinals_and_shard_order():
    devices = resolve_devices("1,0", "3,GPU-id")
    assert devices == ["GPU-id", "3"]
    assert list(shards(devices, 5)) == [("GPU-id", range(2)), ("3", range(2, 5))]
    assert list(shards(devices, 1)) == [("GPU-id", range(1))]
    assert resolve_devices("cpu", "") == [None]
    assert resolve_devices("0,2", None) == ["0", "2"]


@pytest.mark.parametrize(
    "request_ids, visible",
    [("0,0", None), ("1", "2"), ("0", ""), ("0", "-1"), ("1,", None), ("-1", None)],
)
def test_invalid_device(request_ids, visible):
    with pytest.raises(ValueError):
        resolve_devices(request_ids, visible)
