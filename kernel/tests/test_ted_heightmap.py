"""Height Map panel tests: hand-built land fixtures, no game/capture data."""
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_canvas as tc, ted_heightmap as hm, ted_objects, ted_populate, ted_terrain
from eaw_formats.ted_passability import read_passability_grid
from eaw_formats.ted_format import mini_span, parse
from eaw_formats.ted_objects import objects_roster, OBJECT_LIST_PATH, TRANSFORM_PATH_TAIL
from ted_fixtures import canvas_land_template, chunk, height_grid, land_map, modern_object_record, space_map, team_entry

F = np.float32
SCALE = F(ted_terrain.HEIGHT_SCALE)
CELLS = (("c", 1), ("c", 0x101), ("c", 5))
ABOVE_EDITOR_CAP_VERTICES = 622
SMALL_EDITOR_AXIS_VERTICES = 32


def land(samples=(0, 0, 0, 0), width=2, height=2, records=(), **kwargs):
    return land_map(*records, grid=height_grid(width, height, samples), **kwargs)


def samples(raw):
    return ted_terrain.read_height_grid(parse(raw)).s16_values


def bits(value):
    return struct.pack("<f", value)


def test_load_flips_nonsquare_image_rows_and_maps_endpoints():
    raw = land([0] * 6, width=3, height=2)
    result = hm.import_heights(raw, [[0, 255, 0], [255, 0, 255]], -25, 50)
    assert samples(result) == (1024, -512, 1024, -512, 1024, -512)
    assert hm.height_range(result) == (F(-25), F(50))
    assert parse(result).to_bytes(use_cache=False) == result


def test_import_uses_truncation_toward_zero_not_floor_or_round():
    result = hm.import_heights(land(), [[0, 0], [255, 255]],
                               F(-1.9) * SCALE, F(-0.9) * SCALE)
    assert samples(result) == (0, 0, -1, -1)


@pytest.mark.parametrize("rows", [[], [[0, 1]], [[0], [1]], [[0, 1], [0, 1, 2]]])
def test_invalid_image_shape(rows):
    with pytest.raises(hm.HeightmapRefusal) as err:
        hm.import_heights(land(), rows, 0, 1)
    assert err.value.error_class == "invalid-image"


def bounds6(raw):
    return next(m.payload for m in parse(raw).find_all(tc.BOUNDS_PATH)[0].body.minis
                if m.mini_id == 6)


@pytest.mark.parametrize("old_dims,image_dims", [
    ((32, 32), (40, 70)),  # growth with both overlap and untouched fill
    ((94, 94), (40, 55)),  # shrink with untouched overlap
    ((218, 218), (210, 218)),  # equal-patch mismatch
])
def test_mismatch_resizes_partial_coverage_preserves_bounds_and_resets_passability(old_dims, image_dims):
    ow, oh = old_dims
    w, h = image_dims
    cells = [0xAB030000 | ((x + 2 * y) % 1000) for y in range(oh) for x in range(ow)]
    raw = canvas_land_template(ow, oh, cells=cells, rim=(2, 0x100),
                               bounds=(40, 60, 80, 100))
    rows = [[0 if j % 2 else 255] * w for j in range(h)]
    result = hm.import_heights(raw, rows, 0, 50)
    after = parse(result)
    grid = ted_terrain.read_height_grid(after)
    nw, nh = (31 * ((n - 2) // 31 + 1) + 1 for n in image_dims)
    assert (grid.width, grid.height) == (nw, nh)
    for y in range(nh):
        for x in range(nw):
            expected = cells[y * ow + x] if x < ow and y < oh else tc.RESIZE_FILL_HEIGHT
            if x < w and y < h:
                sample = 1024 if (h - 1 - y) % 2 == 0 else 0
                expected = (expected & 0xFFFF0000) | sample
            assert grid.cells_u32[y * nw + x] == expected
    assert read_passability_grid(after, grid).codes == (2,) * (nw * nh)
    assert bounds6(result) == bounds6(raw)
    resized = tc.resize_land(raw, ((nw - 1) // 31, (nh - 1) // 31))
    if old_dims != (nw, nh):
        assert bounds6(resized) != bounds6(raw)
        preserved = tc.resize_land(raw, ((nw - 1) // 31, (nh - 1) // 31), update_bounds=False)
        # Prove the flag changes only the original bounds payload.
        expected = bytearray(resized)
        bounds = parse(resized).find_all(tc.BOUNDS_PATH)[0]
        mini = next(m for m in bounds.body.minis if m.mini_id == 6)
        at = mini_span(bounds, mini).offset + 2
        expected[at:at + len(mini.payload)] = bounds6(raw)
        assert preserved == bytes(expected)


def test_shrink_object_offset_uses_original_grid_and_team_fractions_clamp():
    crc = sorted(ted_populate.TEAM_ASSIGNABLE_CRCS)[0]
    # x=1000,y=900 are beyond the new grid but inside the original grid.
    cells = [0xAB030000 | (x + 2 * y) for y in range(63) for x in range(63)]
    raw = canvas_land_template(63, 63, cells=cells, bounds=(40, 40, 40, 40),
        records=(modern_object_record(1, crc, (1000, 900, 20), (0.1, 0.2, 0.3)),),
        team_entries=(team_entry(1, key=crc, vec=(0.5, 0.5)),))
    result = hm.import_heights(raw, [[255] * 32 for _ in range(32)], 0, 50)
    obj = objects_roster(parse(result))[0]
    # Original ground = (50 + 2*45)*SCALE, new edge ground = 50.
    assert bits(obj.position[2]) == bits(F(F(50) + F(F(20) - F(F(140) * SCALE))))
    assert obj.position[:2] == (1000, 900)
    before = parse(raw).find_all(OBJECT_LIST_PATH)[0]
    after = parse(result).find_all(OBJECT_LIST_PATH)[0]
    original = raw[before.src_span.offset:before.src_span.offset + before.src_span.length]
    expected = bytearray(original)
    transform = ted_objects._transform_chunk(ted_objects._object_records(parse(raw))[0])
    pos = next(m for m in transform.body.minis if m.mini_id == 4)
    offset = mini_span(transform, pos).offset - before.src_span.offset + 2 + 8
    expected[offset:offset + 4] = bits(obj.position[2])
    assert result[after.src_span.offset:after.src_span.offset + after.src_span.length] == bytes(expected)
    for staged in (result, tc.resize_land(raw, (1, 1))):
        entry = parse(staged).find_all((("c", 2), ("c", 0x0B)))[0]
        assert [m.payload for m in entry.body.minis if m.mini_id in (0x0E, 0x0F)] == [bits(1), bits(1)]


@pytest.mark.parametrize("dims", [(ABOVE_EDITOR_CAP_VERTICES, 2), (2, ABOVE_EDITOR_CAP_VERTICES)])
def test_image_above_patch_cap_refused(dims: tuple[int, int]) -> None:
    w, h = dims
    with pytest.raises(hm.HeightmapRefusal) as err:
        hm.import_heights(land(), [[0] * w for _ in range(h)], 0, 1)
    assert err.value.error_class == "image-too-large"


@pytest.mark.parametrize("red", [-1, 256, 0.5, True, "0"])
def test_invalid_red_channel_refused(red):
    with pytest.raises(hm.HeightmapRefusal) as err:
        hm.import_heights(land(), [[red, 0], [0, 0]], 0, 1)
    assert err.value.error_class == "invalid-image"


def test_recompute_linear_rescale():
    raw = land([-512, 0, 512, 1024])
    result = hm.recompute_heights(raw, 100, 400)
    assert samples(result) == (2048, 4096, 6144, 8192)
    assert hm.height_range(result) == (F(100), F(400))


def test_recompute_max_less_than_min_collapses_to_min():
    assert samples(hm.recompute_heights(land([-512, 0, 512, 1024]), 100, -100)) == (2048,) * 4


def test_recompute_flat_range_uses_zero_t_and_truncates_negative_min():
    result = hm.recompute_heights(land([123] * 4), F(-1.9) * SCALE, 600)
    assert samples(result) == (-1,) * 4


def test_export_is_top_first_inverse_for_exactly_representable_steps():
    raw = land([0, 255, 85, 170])
    rows = [[85, 170], [0, 255]]
    assert hm.export_heights(raw) == rows
    assert samples(hm.import_heights(raw, rows, *hm.height_range(raw))) == samples(raw)
    assert hm.export_heights(land([123] * 4)) == [[0, 0], [0, 0]]


def test_export_truncates_pixels_and_does_not_round():
    assert hm.export_heights(land([-1, 0, 1, 3])) == [[127, 255], [0, 63]]


def test_object_resnap_uses_scaled_tx_first_and_clamps_outside_corners(monkeypatch):
    # With one raw sample of relief, these two orders differ by one ULP.
    x = F(0.1)
    correct = F(SCALE * F(x * F(0.05)))
    wrong = F(F(SCALE * x) * F(0.05))
    assert bits(correct) != bits(wrong)
    records = (
        modern_object_record(1, 53, (x, 0, 0), (0.1, 0.2, 0.3)),
        modern_object_record(2, 54, (-0.1, 10, 5), (0, 0, 1)),
        modern_object_record(3, 55, (100, -0.1, 7), (1, 0, 0)),
        modern_object_record(4, 56, (0, 0, -0.0), (0, 0, 0)),
    )
    raw = land(records=records)
    result = hm.import_heights(raw, [[170, 255], [0, 85]], 0, F(3) * SCALE)
    assert samples(result) == (0, 1, 2, 3)
    objects = objects_roster(parse(result))
    assert bits(objects[0].position[2]) == bits(correct)
    assert bits(objects[1].position[2]) == bits(F(F(5) + SCALE))
    assert bits(objects[2].position[2]) == bits(F(F(7) + SCALE))
    # -0 + +0 becomes +0: compare bit patterns, not numeric equality.
    assert bits(objects[3].position[2]) == bits(0.0)
    before_objects = objects_roster(parse(raw))
    for before, after in zip(before_objects, objects):
        assert before.position[:2] == after.position[:2]
        assert before.rotation == after.rotation


def test_recompute_restores_nonzero_height_above_sloped_ground():
    raw = land([0, 512, 1024, 1536], records=(
        modern_object_record(1, 1, (10, 10, 42.5), (0, 0, 0)),))
    # Old ground at the center is 37.5, so preserve the 5-unit offset.
    result = hm.recompute_heights(raw, 100, 250)
    assert objects_roster(parse(result))[0].position == (10.0, 10.0, 180.0)


def test_unchanged_object_z_leaves_map_bytes_identical():
    raw = land(records=(modern_object_record(1, 1, (0, 0, 7), (0, 0, 0)),))
    assert hm.import_heights(raw, [[0, 0], [0, 0]], 0, 0) == raw
    assert hm.recompute_heights(raw, 0, 100) == raw


@pytest.mark.parametrize("operation", ["import", "recompute"])
def test_only_low_height_words_and_object_z_change_team_table_is_identical(operation):
    cells = [0xAB030000 | (s & 0xFFFF) for s in (-512, 0, 512, 1024)]
    raw = land_map(modern_object_record(1, 53, (10, 10, 3), (0.1, 0.2, 0.3)),
                   grid=height_grid(2, 2, cells=cells),
                   team_entries=(team_entry(1, key=53, vec=(0.125, 0.875)),),
                   extra_terrain=chunk(0x10A, struct.pack("<4I", 1, 2, 0x20, 0x80))
                   + chunk(0x7654, b"opaque unrelated bytes"))
    if operation == "import":
        result = hm.import_heights(raw, [[0, 255], [85, 170]], 100, 400)
    else:
        result = hm.recompute_heights(raw, 100, 400)
    before, after = parse(raw), parse(result)
    assert len(raw) == len(result)
    expected = bytearray(raw)
    start = before.find_all(CELLS)[0].src_span.offset + 8
    for index, sample in enumerate(samples(result)):
        struct.pack_into("<h", expected, start + 4 * index, sample)
    transform = before.find_all(OBJECT_LIST_PATH + (("c", 0x44C),) + TRANSFORM_PATH_TAIL)[0]
    pos = next(m for m in transform.body.minis if m.mini_id == 4)
    z_start = mini_span(transform, pos).offset + 2 + 8
    expected[z_start:z_start + 4] = bits(objects_roster(after)[0].position[2])
    assert result == bytes(expected)
    team = next(r for r in before.roots if r.type_id == 2).src_span
    assert raw[team.offset:team.offset + team.length] == result[team.offset:team.offset + team.length]


@pytest.mark.parametrize("fn,args", [
    (hm.height_range, ()), (hm.export_heights, ()),
    (hm.import_heights, ([[0, 0], [0, 0]], 0, 1)),
    (hm.recompute_heights, (0, 1)),
])
def test_space_maps_refused(fn, args):
    with pytest.raises(hm.HeightmapRefusal) as err:
        fn(space_map(), *args)
    assert err.value.error_class == "unsupported-kind"


@pytest.mark.parametrize("fn,args", [
    (hm.import_heights, ([[255, 255], [255, 255]], 0, 1600)),
    (hm.recompute_heights, (-1601, 0)),
])
def test_height_overflow_refused_instead_of_wrapping(fn, args):
    with pytest.raises(hm.HeightmapRefusal) as err:
        fn(land(), *args)
    assert err.value.error_class == "height-out-of-range"


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_arguments_refused(value):
    with pytest.raises(hm.HeightmapRefusal) as err:
        hm.recompute_heights(land(), value, 0)
    assert err.value.error_class == "invalid-arguments"


def test_parse_failure_is_a_categorized_refusal():
    with pytest.raises(hm.HeightmapRefusal) as err:
        hm.height_range(b"not a map")
    assert err.value.error_class == "parse-error"


def test_height_writer_identity_gate_detects_unrelated_byte_change(monkeypatch):
    writer = ted_terrain.write_height_grid

    def corrupt(ted, grid, new_s16):
        out = writer(ted, grid, new_s16)
        out.find_all(CELLS)[0].body.payload = b"\x00" * 16
        return out

    monkeypatch.setattr(ted_terrain, "write_height_grid", corrupt)
    with pytest.raises(hm.HeightmapRefusal) as err:
        hm.recompute_heights(land(), 100, 200)
    assert err.value.error_class == "identity-failed"


def test_object_readback_detects_a_lost_record(monkeypatch):
    raw = land(records=(modern_object_record(1, 1, (0, 0, 0), (0, 0, 0)),))
    records = ted_objects._object_records
    calls = []

    def drop_on_readback(ted):
        calls.append(ted)
        found = records(ted)
        return found if len(calls) == 1 else found[:0]

    monkeypatch.setattr(ted_objects, "_object_records", drop_on_readback)
    with pytest.raises(hm.HeightmapRefusal) as err:
        hm.recompute_heights(raw, 100, 200)
    assert err.value.error_class == "readback-failed"


@pytest.mark.parametrize("vertices", [404, 621])
def test_heightmap_load_accepts_thirteen_through_twenty_patches(vertices: int) -> None:
    raw: bytes = canvas_land_template(SMALL_EDITOR_AXIS_VERTICES, SMALL_EDITOR_AXIS_VERTICES)
    red_rows: list[list[int]] = [[0] * vertices for _ in range(SMALL_EDITOR_AXIS_VERTICES)]
    after: bytes = hm.import_heights(raw, red_rows, 0, 1)
    grid: ted_terrain.HeightGrid = ted_terrain.read_height_grid(parse(after))
    assert (grid.width, grid.height) == (vertices, SMALL_EDITOR_AXIS_VERTICES)
