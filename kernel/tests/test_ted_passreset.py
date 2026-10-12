"""Synthetic passability Tools fixtures; no proprietary map bytes."""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_passreset as pr, ted_rotate
from eaw_formats.ted_format import parse
from eaw_formats.ted_passability import PASSABILITY_PATH, read_passability_grid
from eaw_formats.ted_terrain import read_height_grid
from ted_fixtures import chunk, file, height_grid, kind_header, land_bounds, mini, passability_chunk


def land(w=7, h=6, *, samples=None, codes=None, water=0.0,
         lo=(0, 0, 0), hi=(1000, 1000, 0), bounds=True):
    terrain_raw = height_grid(w, h, samples)
    if water is not None:
        props_size = struct.unpack_from("<I", terrain_raw, 12)[0] & 0x7FFFFFFF
        props = terrain_raw[16:16 + props_size] + mini(0x15, struct.pack("<f", water))
        terrain_raw = chunk(0x101, chunk(0, props) + terrain_raw[16 + props_size:])
    body = terrain_raw + passability_chunk(codes if codes is not None else [2] * (w * h))
    if bounds:
        body += land_bounds(lo, hi)
    body += chunk(0x10B, b"")
    return file(kind_header(), chunk(1, body, container_bit=True))


def codes(raw):
    ted = parse(raw)
    return read_passability_grid(ted, read_height_grid(ted)).codes


def assert_only_plane(before, after):
    ted = parse(before)
    node = ted.find_all(PASSABILITY_PATH)[0]
    start = node.src_span.offset + 8
    end = start + len(node.body.payload)
    assert len(before) == len(after)
    assert before[:start] == after[:start]
    assert before[end:] == after[end:]
    assert parse(after).to_bytes(use_cache=False) == after


@pytest.mark.parametrize("w,h", [(7, 7), (9, 6), (6, 9), (2, 3)])
def test_reset_border_ring_and_replaces_all_bits(w, h):
    old = [0x182, 0x80, 0x100, 0x20, 4, 1, 2]
    raw = land(w, h, codes=[old[i % len(old)] for i in range(w * h)])
    result = pr.reset_passability(raw)
    assert codes(result) == tuple(
        2 if x < 2 or x >= w - 2 or y < 2 or y >= h - 2 else 1
        for x in range(w) for y in range(h))
    assert_only_plane(raw, result)


def test_reset_steep_cell_and_nonsquare_storage():
    w, h = 9, 6
    samples = [10000 if x >= 5 and y == 3 else 0
               for y in range(h) for x in range(w)]
    result = codes(pr.reset_passability(land(w, h, samples=samples)))
    assert result[4 * h + 3] == 2
    assert result[2 * h + 2] == 1


def test_rectangular_normal_matches_independently_padded_square():
    # Pad by edge replication so the existing square kernel is an oracle
    # for independently clamped rectangular samples, including every edge.
    for w, h in ((4, 7), (7, 4), (6, 6)):
        values = [((x * 419 + y * 113) % 2000) - 1000
                  for y in range(h) for x in range(w)]
        grid = read_height_grid(parse(land(w, h, samples=values)))
        n = max(w, h)
        square = [[values[min(y, h - 1) * w + min(x, w - 1)]
                   for x in range(n)] for y in range(n)]
        for x in range(w):
            for y in range(h):
                assert pr._normal(grid, x, y) == ted_rotate._normal(square, x, y)


def test_water_exact_code_interior_half_open_bounds_and_identity():
    w, h = 7, 6
    before = [2] * (w * h)
    for y, code in enumerate((1, 4, 0x20, 0x80, 0x100, 0x182)):
        before[3 * h + y] = code
    raw = land(w, h, codes=before, lo=(20, 40, 0), hi=(80, 80, 0))
    after = pr.convert_water(raw)
    assert codes(after) == tuple(
        0x20 if 1 <= x < w - 1 and 1 <= y < h - 1
        and 20 <= x * 20 < 80 and 40 <= y * 20 < 80
        and before[x * h + y] == 2 else before[x * h + y]
        for x in range(w) for y in range(h))
    assert_only_plane(raw, after)


@pytest.mark.parametrize("dx,dy", [(-1, -1), (1, -1), (1, 1), (-1, 1)])
def test_water_requires_each_of_four_samples(dx, dy):
    w = h = 7
    before = [1] * (w * h)
    before[3 * h + 3] = 2
    samples = [0] * (w * h)
    samples[(3 + dy) * w + 3 + dx] = 4
    # The affected half-cell sample is 1 raw height unit (25/512).
    raw = land(w, h, samples=samples, codes=before, water=0)
    assert codes(pr.convert_water(raw))[3 * h + 3] == 2
    at_level = land(w, h, samples=samples, codes=before, water=25 / 512)
    assert codes(pr.convert_water(at_level))[3 * h + 3] == 0x20


def test_missing_water_and_bounds_refuse_with_categories():
    for raw, category in ((land(water=None), "water-table-unreadable"),
                          (land(bounds=False), "bounds-unreadable"),
                          (land(lo=(100, 0, 0), hi=(0, 100, 0)), "bounds-unreadable")):
        with pytest.raises(pr.PassResetRefusal) as exc:
            pr.convert_water(raw)
        assert exc.value.error_class == category


@pytest.mark.parametrize("operation", [pr.reset_passability, pr.convert_water])
def test_space_refused(operation):
    with pytest.raises(pr.PassResetRefusal) as exc:
        operation(file(kind_header(2), chunk(1, b"", container_bit=True)))
    assert exc.value.error_class == "unsupported-kind"


@pytest.mark.parametrize("operation", [pr.reset_passability, pr.convert_water])
def test_invalid_input_refused(operation):
    with pytest.raises(pr.PassResetRefusal) as exc:
        operation(b"truncated")
    assert exc.value.error_class == "parse-error"
