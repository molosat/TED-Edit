"""Hand-computed Auto Connect geometry and prototype connection-map order."""
import struct

import pytest

from eaw_formats import ted_hint_zones as hints, ted_zone_autoconnect as auto
from eaw_formats.ted_format import parse
from ted_fixtures import chunk, mini, land_bounds, passability_chunk


def autoconnect_image(width=8, *, roster=None, codes=None, size=(8, 8),
                      lo=(0, 0, 0), hi=(140, 140, 0), plane=True, box=True):
    """Small saved plane and zones, with opaque data at every edited level."""
    if roster is None:
        roster = [(7, ((2, 2), (2, 3), (2, 4)), ((8, 4), (10, 256))),
                  (8, ((3, 2), (3, 3), (3, 4)), ()),
                  (9, ((1, 4), (1, 5)), ()), (10, ((0, 1), (0, 2)), ())]
    if codes is None:
        codes = {(2, y): 128 for y in (2, 3, 4)}
        codes.update({(3, 2): 1, (3, 3): 2, (3, 4): 2, (1, 4): 32, (1, 5): 32})
    collection = hints.HintZones()
    for ident, cells, edges in roster:
        zone = collection.append_zone((1, 2, 3), f"Zone {ident}", (1, 0, 0, 1), ident, width)
        zone.minis.append(hints.Mini(0xf1, b"zone opaque"))
        zone.add_hint("Base", 2.0)
        zone.paint_cells(cells)
        for index, record in enumerate(zone._list_chunk(7).children):
            record.minis[1].payload = bytes((255 if index % 2 else 0,))
            record.minis.append(hints.Mini(0xf2, b"cell opaque"))
        for target, code in edges:
            zone.set_connection_bit(target, code, width)
        for record in zone._list_chunk(14).children:
            record.minis.append(hints.Mini(0xf3, b"edge opaque"))
        zone.children.insert(2, hints.Chunk(0xabc, payload=b"child opaque"))
    collection.chunks.insert(1, hints.Chunk(0xdef, payload=b"family opaque"))
    w, h = size
    terrain = chunk(0, mini(0, struct.pack("<I", w)) + mini(1, struct.pack("<I", h)))
    terrain += chunk(5, b"\0" * (w * h * 4))
    payload = chunk(0x101, terrain)
    if plane:
        payload += passability_chunk([codes.get((x, y), 1) for x in range(w) for y in range(h)])
    if box:
        payload += land_bounds(lo, hi)
    payload += chunk(0x10B, collection.to_bytes(), container_bit=True)
    return chunk(1, payload, container_bit=True) + chunk(0x13, b"preview\xff", container_bit=True) + b"tail"


def parsed(raw):
    ted = parse(raw)
    return ted, hints.parse(ted.find_all((("c", 1), ("c", 0x10B)))[0].body.payload).zones


def test_saved_plane_lookup_is_transposed_and_box_is_read_only():
    ted, _ = parsed(autoconnect_image(size=(8, 6)))
    before = ted.to_bytes()
    lookup, width, height = auto.pass_lookup(ted)
    assert (width, height) == (8, 6)
    assert [lookup(3, y) for y in (2, 3, 4)] == [1, 2, 2]
    assert lookup(2, 3) == 128 and lookup(1, 4) == 32
    assert lookup(-1, 2) is None and lookup(8, 0) is None and lookup(1, 6) is None
    assert auto.playable_box(ted) == ((0, 0, 0), (140, 140, 0))
    assert ted.to_bytes() == before


def test_majority_existing_or_reciprocal_asymmetry_and_window():
    ted, zones = parsed(autoconnect_image())
    before = [z.to_bytes() for z in zones]
    predicted, window = auto.predict(ted, zones)
    assert window == (1, 1, 7, 7)
    # B's touching-pair counts are Clear=2, Steep=5. A's code is 128;
    # C's is 32. The outside-window zone retains only its pre-existing edge.
    assert predicted == [[(8, 6), (10, 256), (9, 32)], [(7, 128)], [(7, 128)], []]
    assert [z.to_bytes() for z in zones] == before


def test_tie_uses_first_row_major_code_and_ignores_outside_cell():
    raw = autoconnect_image(roster=[(7, ((2, 1), (2, 2)), ()),
                                   (8, ((3, 0), (3, 1), (3, 2)), ())],
                            codes={(2, 1): 128, (2, 2): 128,
                                   (3, 0): 2, (3, 1): 32, (3, 2): 2})
    ted, zones = parsed(raw)
    assert auto.predict(ted, zones)[0] == [[(8, 32)], [(7, 128)]]


def test_touching_pairs_not_cell_count_choose_majority():
    raw = autoconnect_image(roster=[(7, ((2, 2), (2, 3), (2, 4)), ()),
                                   (8, ((3, 1), (3, 3), (3, 5)), ())],
                            codes={(3, 1): 1, (3, 3): 2, (3, 5): 1})
    ted, zones = parsed(raw)
    # Two Clear cells touch once each; one Steep cell touches three times.
    assert auto.predict(ted, zones)[0] == [[(8, 2)], [(7, 1)]]


def test_later_zone_owns_shared_cell():
    raw = autoconnect_image(roster=[(7, ((2, 2),), ((8, 4),)),
                                   (8, ((3, 2),), ()), (9, ((2, 2),), ())],
                            codes={(2, 2): 128, (3, 2): 2})
    ted, zones = parsed(raw)
    assert auto.predict(ted, zones)[0] == [[(8, 4)], [(9, 128)], [(8, 2)]]


def test_single_code_targets_precede_multi_code_targets():
    raw = autoconnect_image(roster=[(7, ((3, 3),), ()),
                                   (8, ((2, 2), (2, 3)), ()), (9, ((4, 4),), ())],
                            codes={(2, 2): 2, (2, 3): 1, (4, 4): 32})
    ted, zones = parsed(raw)
    code_at, _, _ = auto.pass_lookup(ted)
    assert auto.auto_connect(zones, code_at, (1, 1, 7, 7))[0] == [(2, 32), (1, 2)]


def test_non_square_box_y_end_uses_hi_x_in_computation():
    raw = autoconnect_image(roster=[(7, ((2, 5),), ()), (8, ((3, 5),), ())],
                            codes={(2, 5): 256, (3, 5): 4}, hi=(140, 60, 0))
    ted, zones = parsed(raw)
    assert auto.predict(ted, zones) == ([[(8, 4)], [(7, 256)]], (1, 1, 7, 7))


def test_strict_window_bounds_and_f32_coordinate_comparison():
    assert auto.cell_window((20, 40, 0), (100, 60, 0), 8, 8) == (2, 3, 5, 5)
    # 3 * 0.1 rounds upward as f32, so it is strictly above this lo bound.
    assert auto.cell_window((0.300000005, 0, 0), (.55, .2, 0), 8, 8, .1) == (3, 1, 6, 6)


@pytest.mark.parametrize("lo,hi", [((200, 0, 0), (300, 300, 0)),
                                   ((0, 200, 0), (140, 300, 0)),
                                   ((0, 0, 0), (40, 140, 0)),
                                   ((60, 60, 0), (40, 40, 0))])
def test_empty_or_unset_window_refused(lo, hi):
    with pytest.raises(ValueError, match="window"):
        auto.cell_window(lo, hi, 8, 8)


@pytest.mark.parametrize("plane,box", [(False, True), (True, False)])
def test_missing_plane_or_box_refused(plane, box):
    ted, zones = parsed(autoconnect_image(plane=plane, box=box))
    with pytest.raises(ValueError, match="plane|box"):
        auto.predict(ted, zones)


@pytest.mark.parametrize("fault", ["missing_mini", "duplicate_box"])
def test_missing_box_mini_and_duplicate_box_refused(fault):
    ted, _ = parsed(autoconnect_image())
    node = ted.find_all((("c", 1), ("c", 0x103)))[0]
    if fault == "missing_mini":
        node.body.minis.pop()
    else:
        ted.find_all((("c", 1),))[0].body.children.append(node)
    with pytest.raises(ValueError, match="box"):
        auto.playable_box(ted)


def test_chosen_zero_refused_but_unselected_zero_allowed():
    raw = autoconnect_image(roster=[(7, ((2, 2), (2, 3)), ()),
                                   (8, ((3, 2), (3, 3)), ())],
                            codes={(3, 2): 0, (3, 3): 2})
    ted, zones = parsed(raw)
    with pytest.raises(ValueError, match="code 0"):
        auto.predict(ted, zones)
    code_at, _, _ = auto.pass_lookup(ted)
    with pytest.raises(ValueError, match="window"):
        auto.auto_connect(zones, code_at, (1, 1, 1, 2))
    # Zero loses the tie when encountered second.
    ted, zones = parsed(autoconnect_image(
        roster=[(7, ((2, 2), (2, 3)), ()), (8, ((3, 2), (3, 3)), ())],
        codes={(3, 2): 2, (3, 3): 0}))
    assert auto.predict(ted, zones)[0] == [[(8, 2)], [(7, 1)]]


def test_prototype_hash_and_known_map_insertion_order():
    # Fixed outputs from the reference prototype, including collision sorting
    # and growth from 8 to 64 buckets before inserting the ninth key.
    assert auto._hash(7) == 1624285671
    assert auto._hash(0x100000007) == auto._hash(7)
    assert auto.umap_insert([17, 8], [9, 16, 1, 8]) == [1, 9, 17, 8, 16]
    assert auto.umap_insert([], [17, 9, 1, 8, 16, 2, 10, 3, 25]) == [1, 9, 17, 8, 16, 2, 10, 3, 25]
    assert auto.umap_insert([17, 8], []) == [17, 8]
    assert auto._regroup([17, 8, 9, 16, 1], 8) == [1, 9, 17, 8, 16]
