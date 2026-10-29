"""Placement geometry and document transactions."""
import math
import struct
import numpy as np
import pytest
from tededit import placement_tools
from tededit.placement_tools import (facing_angle, line_positions, alo_x_extent,
                                    snap_position, world_cell, footprint_cells, alo_obstacle_footprint)


@pytest.mark.parametrize('direction,expected', [(0,270), (90,0), (180,90), (270,180),
    (45,315), (135,45), (225,135), (315,225), (327.46,237.46)])
def test_facing(direction, expected):
    a = math.radians(direction)
    result = facing_angle((10, 15), (10 + math.cos(a), 15 + math.sin(a)))
    # The editor degree conversion constant puts +y just below 90 degrees.
    assert (result - expected + 180) % 360 - 180 == pytest.approx(0, abs=1e-4)


def test_stationary_facing():
    assert facing_angle((1,2), (1,2)) == 0


@pytest.mark.parametrize('distance,count', [(0,1), (19,1), (20,1), (21,2), (40,2), (41,3)])
def test_line_counts(distance, count):
    assert line_positions((5,7), (5+distance,7), 20) == [(5+20*k,7) for k in range(count)]


def test_line_diagonal_and_invalid_step():
    assert np.asarray(line_positions((1,2), (31,42), 20)) == pytest.approx(np.array([[1,2],[13,18],[25,34]]))
    for step in (0, -1, float('nan')):
        with pytest.raises(ValueError):
            line_positions((0,0), (1,1), step)


def chunk(tag, body, nested=False):
    return struct.pack('<II', tag, len(body) | (0x80000000 if nested else 0)) + body


def test_nested_alo_union_and_bad_bounds():
    a = chunk(0x402, struct.pack('<I6f', 2, -10, -4, -3, 20, 5, 6))
    b = chunk(0x402, struct.pack('<I6f', 1, -20, 0, 0, 40, 1, 1))
    raw = chunk(0x400, chunk(0x401, a, True) + chunk(0x401, b, True), True)
    assert alo_x_extent(raw) == 60
    assert alo_x_extent(raw[:-1]) is None
    assert alo_x_extent(chunk(0x402, b'bad')) is None
    assert alo_x_extent(chunk(0x123, b'unknown')) is None


def test_cell_conversion_and_direct_row():
    assert world_cell(0, 0) == (0, 0)
    assert world_cell(-31, 31) == (-1, 2)
    assert world_cell(-11, -11) == (0, 0)
    grid = np.full((80, 80), 256)
    grid[12, 75] = 1
    assert snap_position(1503.3, 243.3, grid) == (1500, 240)
    grid[12, 75] = 0
    assert snap_position(1503.3, 243.3, grid) == (1500, 240)


def test_ring_order_and_blocked_cells():
    grid = np.ones((7, 7), dtype=np.uint16)
    assert snap_position(63, 63, grid, {(3, 3)}) == (40, 40)
    grid[2, 2] = 256
    assert snap_position(63, 63, grid, {(3, 3)}) == (40, 80)
    grid[:] = 256
    grid[3, 2] = 1
    assert snap_position(63, 63, grid) == (63, 63)
    grid[2, 1] = 1
    assert snap_position(63, 63, grid) == (20, 40)


@pytest.mark.parametrize('bounds,expected', [
    (((640, 640), (3720, 3720)), (33, 185, 33, 185)),
    (((655, 655), (3705, 3705)), (33, 185, 33, 185)),
    (((1000, 1500), (3000, 2500)), (51, 149, 76, 124))])
def test_strict_playable_bounds(bounds, expected):
    grid = np.ones((200, 200), dtype=np.uint16)
    xlo, xhi, ylo, yhi = expected
    for cx, cy in ((xlo, ylo), (xhi, yhi)):
        assert snap_position(cx * 20, cy * 20, grid, bounds=bounds) == (cx * 20, cy * 20)
    for cx, cy in ((xlo - 1, ylo), (xhi + 1, yhi), (xlo, ylo - 1), (xhi, yhi + 1)):
        grid[:] = 256
        grid[cy, cx] = 1
        assert snap_position(cx * 20 + 1, cy * 20 + 1, grid, bounds=bounds) == (cx * 20 + 1, cy * 20 + 1)


def test_obstacle_rectangle_heading_and_fallback():
    assert footprint_cells(100, 100, 0, 40, 20, -20, -10) == {(4, 5), (5, 5), (6, 5)}
    assert footprint_cells(100, 100, 45, 40, 20, -20, -10) == {(5, 4), (4, 4), (6, 5), (5, 5)}
    a = chunk(0x402, struct.pack('<I6f', 1, -100, -90, -3, 20, 5, 6))
    b = chunk(0x402, struct.pack('<I6f', 1, -20, 0, 0, 40, 10, 1))
    raw = chunk(0x400, a + b, True)
    assert alo_obstacle_footprint(raw, 2) == (40, 160, -20, -80)
    # A malformed model is unreadable, not a known-empty footprint (a review
    # an earlier run); one without mesh bounds has no footprint.
    assert placement_tools.is_unresolved(alo_obstacle_footprint(raw[:-1]))
    assert alo_obstacle_footprint(chunk(0x400, b"", True)) is None


def test_out_of_bounds_and_no_free_cell():
    grid = np.ones((3,3), dtype=np.uint16)
    assert snap_position(-30,30,grid) == (0,0)
    assert snap_position(-1000,30,grid) == (-1000,30)
    grid[:] = 2
    assert snap_position(30,30,grid) == (30,30)
    assert snap_position(30,30,None) == (30,30)


# Fixtures assemble a map independently in the production kernel.
@pytest.fixture
def object_map(tmp_path):
    from test_objects import object_map as fixture
    return fixture.__wrapped__(tmp_path)


from tededit.templates import TemplateProvider, TemplateChoice


def provider_for(doc):
    from test_objects import NAMES, crc
    return TemplateProvider(doc, NAMES), TemplateChoice('PROP_A', 'map', crc('PROP_A'))


def test_document_line_one_undo_and_terrain(object_map):
    doc, _ = object_map
    initial = doc.objects
    provider, choice = provider_for(doc)
    ids = doc.place_objects(provider, choice, line_positions((40,40),(105,40),20), heading=270)
    assert len(ids) == 4
    assert doc.history.labels == ('Place objects',)
    for oid in ids:
        obj = doc.object(oid)
        assert obj.rotation == (0,0,270)
        assert obj.position[2] == pytest.approx(obj.position[0]/20*25 + 100)
    doc.undo()
    assert doc.objects == initial
    doc.redo()
    assert len(doc.objects) == 6


def test_document_snap_place_and_team_move(object_map):
    doc, _ = object_map
    provider, choice = provider_for(doc)
    oid = doc.place_object(provider, choice, 55,55, cell_snap=True)
    assert doc.object(oid).position == pytest.approx((60,60,225))
    doc.move_objects({11:(115,115),12:(95,95)}, cell_snap=True, keep_z=True)
    assert doc.object(11).position == pytest.approx((120,120,450))
    assert doc.object(12).position == pytest.approx((95,95,300))


def test_document_unit_does_not_block_and_obstacle_line(object_map):
    doc, _ = object_map
    provider, choice = provider_for(doc)
    # Existing objects and earlier placements do not block without obstacle XML.
    ids = doc.place_objects(provider, choice, [(20,20),(20,20)], cell_snap=True)
    assert [doc.object(oid).position[:2] for oid in ids] == [(20,20), (20,20)]
    doc.undo()
    doc.obstacle_footprint = lambda crc: (10, 10, 0, 0) if crc == doc.object(11).type_crc else None
    assert (1, 1) in doc.obstacle_cells()
    doc.move_objects({11: (20,20)}, cell_snap=True)
    assert doc.object(11).position[:2] == (20,20)  # excludes itself
    ids = doc.place_objects(provider, choice, [(60,60),(60,60)], cell_snap=True)
    assert [doc.object(oid).position[:2] for oid in ids] == [(60,60), (40,40)]


def test_document_reads_playable_bound_minis(tmp_path):
    from test_objects import crc, fx
    from tededit.document import MapDocument
    # The bounds record is part of the map (playable_bounds reads the
    # current settings preview, not a replaced tree).
    raw = fx.land_map(
        fx.modern_object_record(11, crc("PROP_A"), (20, 20, 75), (3, 4, 15)),
        grid=fx.height_grid(8, 8, cells=[0] * 64, layers=fx.layer_list(fx.retail_like_names())),
        extra_terrain=fx.passability_chunk([1] * 64) + fx.land_bounds((20, 40, -100), (100, 120, 100)))
    path = tmp_path / "bounds.ted"
    path.write_bytes(raw)
    doc = MapDocument(path)
    assert doc.playable_bounds() == ((20,40), (100,120))
    doc.passability[:] = 256
    doc.passability[3, 1] = 1  # x equals the lower bound: blocked
    doc.passability[5, 2] = 1
    assert snap_position(20, 60, doc.passability, bounds=doc.playable_bounds()) == (40,100)
