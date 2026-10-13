"""Placement geometry and document transactions."""
import math
import struct
import numpy as np
import pytest
from tededit.placement_tools import (facing_angle, line_positions, alo_x_extent,
                                    snap_position, world_cell, passability_row)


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


def test_cell_conversion_and_flipped_row():
    assert world_cell(0,0) == (0,0)
    assert world_cell(-11,31) == (-1,1)
    assert passability_row(1,4) == 2
    grid = np.full((4,4), 256)
    grid[2,1] = 1
    assert snap_position(35,35,grid) == (20,20)
    grid[2,1] = 0
    assert snap_position(35,35,grid) == (20,20)


def test_ring_order_and_occupied_cells():
    grid = np.ones((7,7), dtype=np.uint16)
    # Requested cell 3,3 is occupied. First ring visits 2,2 then 2,4.
    assert snap_position(75,75,grid, [(75,75)]) == (40,40)
    grid[passability_row(2,7),2] = 256
    assert snap_position(75,75,grid, [(75,75)]) == (40,80)
    # The editor's side loops intentionally omit the corners and last interior y.
    grid[:] = 256
    grid[passability_row(3,7),2] = 1
    assert snap_position(75,75,grid) == (75,75)
    grid[passability_row(2,7),1] = 1
    assert snap_position(75,75,grid) == (20,40)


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
    from test_objects import NAMES
    return TemplateProvider(doc, NAMES), TemplateChoice('PROP_A', 'map', 11)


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
    assert doc.object(oid).position == pytest.approx((40,40,150))
    doc.move_objects({11:(115,115),12:(95,95)}, cell_snap=True, keep_z=True)
    assert doc.object(11).position == pytest.approx((100,100,375))
    assert doc.object(12).position == pytest.approx((95,95,300))


def test_document_snap_line_occupancy_and_top_row(object_map):
    doc, _ = object_map
    provider, choice = provider_for(doc)
    doc.passability[:] = 256
    doc.passability[passability_row(2, 8), 2] = 1
    doc.passability[passability_row(1, 8), 1] = 1
    ids = doc.place_objects(provider, choice, [(55,55),(55,55)], cell_snap=True)
    assert doc.object(ids[0]).position[:2] == (40,40)
    # The placed position lies in cell 1,1. The containing-cell approximation
    # leaves 2,2 free, so a second snap can produce the same position.
    assert doc.object(ids[1]).position[:2] == (40,40)
    assert doc.history.labels == ('Place objects',)
