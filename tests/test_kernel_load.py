import sys

import numpy as np
import pytest

from tededit.kernel import KernelNotFound, load_map, locate_kernel

try:
    kernel_tools = locate_kernel()
except KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)

sys.path.insert(0, str(kernel_tools / "tests"))
import ted_fixtures as fx


def test_load_terrain_planes_and_objects(tmp_path):
    samples = [0, 512, -512, 1024, 2048, -1024]
    slots = [0, 15, 16, 40, 62, 63]
    lights = [0, 40, 80, 120, 160, 255]
    cells = [(s & 0xFFFF) | (slot << 16) | (light << 24)
             for s, slot, light in zip(samples, slots, lights)]
    # Deliberately non-square, with distinct storage-order codes.
    data = fx.land_map(
        fx.object_record(1001, 0xAABBCCDD, (20, 40, 25), (0, 0, 90)),
        fx.object_record(1002, 0x11223344, (40, 0, -25), (0, 0, 45)),
        grid=fx.height_grid(3, 2, cells=cells, layers=fx.layer_list(fx.retail_like_names())),
        extra_terrain=fx.passability_chunk([0x1, 0x2, 0x20, 0x80, 0x100, 0x4]),
        team_entries=(fx.team_entry(1001),),
    )
    path = tmp_path / "synthetic.ted"
    path.write_bytes(data)
    model = load_map(path)
    assert path.read_bytes() == data
    assert (model.width, model.height, model.kind) == (3, 2, "land")
    assert model.errors == {}
    assert model.heights.dtype == np.float32
    assert model.layers.dtype == model.light.dtype == np.uint8
    assert model.passability.dtype == np.uint16
    np.testing.assert_array_equal(model.heights, [[0, 25, -25], [50, 100, -50]])
    np.testing.assert_array_equal(model.layers, [[0, 15, 16], [40, 62, 63]])
    np.testing.assert_array_equal(model.light, [[0, 40, 80], [120, 160, 255]])
    np.testing.assert_array_equal(model.passability, [[0x1, 0x20, 0x100], [0x2, 0x80, 0x4]])
    assert model.passability.flags.c_contiguous
    assert model.layer_names == tuple(f"L{i:02d}" for i in range(64))
    first, second = model.objects
    assert (first.objectid, first.type_crc, first.position, first.rotation, first.has_team_entry) == (
        1001, 0xAABBCCDD, (20, 40, 25), (0, 0, 90), True)
    assert second.objectid == 1002 and not second.has_team_entry


def test_no_terrain_shows_objects_and_records_refusal(tmp_path):
    path = tmp_path / "objects.ted"
    path.write_bytes(fx.object_map(fx.object_record(7, 0x55, (-20, 80, 0), (0, 0, 0))))
    model = load_map(path)
    assert model.kind == "space-or-flat"
    assert (model.width, model.height) == (0, 0)
    assert model.heights is model.layers is model.light is model.passability is None
    assert model.objects[0].objectid == 7
    assert "structure-ambiguous" in model.errors["height"]
    assert "passability" in model.errors
    assert "objects" not in model.errors


def test_reader_failures_leave_other_layers_available(tmp_path):
    path = tmp_path / "partial.ted"
    path.write_bytes(fx.land_map(grid=fx.height_grid(2, 2)))
    model = load_map(path)
    assert model.heights.shape == (2, 2)
    assert model.light is not None and model.layers is not None
    assert set(model.errors) == {"texture", "passability"}
    assert "structure-ambiguous" in model.errors["texture"]


def test_missing_kernel_has_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("TEDEDIT_FORMAT_DIR", str(tmp_path))
    with pytest.raises(KernelNotFound, match="TEDEDIT_FORMAT_DIR"):
        locate_kernel()
