"""Phase 7 W6: passability path search and the balance report (verification criteria)."""
import math

import numpy as np
import pytest

from tededit import balance, kernel
from gameplay_helpers import gameplay_map, provider_for, record

CLEAR, STEEP, OBSTACLE, WATER, INFANTRY, IMPASSABLE = 0x1, 0x2, 0x4, 0x20, 0x80, 0x100


def evidence():
    return kernel.import_kernel_module("ted_movement_evidence")


def test_class_matrix_from_kernel():
    module = evidence()
    assert balance.CLASSES == ("ground-infantry", "ground-vehicle", "hover")
    assert balance.DEFAULT_CLASS == "ground-vehicle"
    for cls in balance.CLASSES:
        assert balance.passable_codes(cls) == module.PASSABLE_BY_LOCOMOTOR[cls]
    codes = np.array([[CLEAR, STEEP, WATER, INFANTRY, IMPASSABLE, OBSTACLE]], dtype=np.uint16)
    assert balance.crossable(codes, "ground-infantry").tolist() == [[True, False, False, True, False, False]]
    assert balance.crossable(codes, "ground-vehicle").tolist() == [[True, False, False, False, False, False]]
    assert balance.crossable(codes, "hover").tolist() == [[True, False, True, False, False, False]]
    assert balance.crossable(codes, "hover", {(0, 0), (99, 99)}).tolist()[0][:3] == [False, False, True]
    assert "by the measured passability matrix" in balance.class_label("hover")
    with pytest.raises(ValueError):
        balance.crossable(codes, "air")


@pytest.mark.parametrize("seed", range(10))
def test_distances_equal_kernel_shortest_path(seed):
    rng = np.random.default_rng(seed)
    size = 64
    codes = rng.choice(np.array([CLEAR] * 12 + [STEEP, WATER, INFANTRY, IMPASSABLE, OBSTACLE], dtype=np.uint16),
                       size=(size, size))
    cls = balance.CLASSES[seed % 3]
    mask = balance.crossable(codes, cls)
    open_vertices = np.argwhere(mask)
    source = tuple(int(v) for v in open_vertices[0][::-1])           # (ix, iy)
    field = balance.distances(mask, source)
    storage = codes.T.ravel().tolist()                                 # ix * height + iy
    blocked = frozenset(int(c) for c in np.unique(codes)) - balance.passable_codes(cls)
    picks = open_vertices[rng.choice(len(open_vertices), 30, replace=False)]
    for iy, ix in picks:
        path = evidence().shortest_path(storage, size, size, source, (int(ix), int(iy)), blocked=blocked)
        if path is None:
            assert math.isinf(field[iy, ix])
        else:
            assert field[iy, ix] == pytest.approx(path.length_units, abs=1e-6)
    assert np.isinf(field[~mask]).all()


def test_no_corner_cutting():
    mask = np.array([[True, False], [False, True]])
    assert math.isinf(balance.distances(mask, (0, 0))[1, 1])
    mask = np.array([[True, True], [False, True]])           # one orthogonal open: still no diagonal
    field = balance.distances(mask, (0, 0))
    assert field[1, 1] == pytest.approx(40.)
    mask = np.ones((2, 2), bool)
    assert balance.distances(mask, (0, 0))[1, 1] == pytest.approx(20 * math.sqrt(2))


def test_attach_ignores_own_footprint_and_reaches_within_three():
    mask = np.ones((9, 9), bool)
    mask[2:7, 2:7] = False                                    # an object's own footprint around (4, 4)
    own = {(ix, iy) for ix in range(2, 7) for iy in range(2, 7)}
    assert balance.attach(mask, 80, 80, own) == (4, 4)        # its own cells do not block it
    assert balance.attach(mask, 80, 80, ()) == (4, 1)         # 3 vertices away; a tie goes to the lower row
    mask = np.zeros((9, 9), bool)
    mask[4, 7] = True                                         # exactly 3 vertices east of (4, 4)
    assert balance.attach(mask, 80, 80) == (7, 4)
    mask = np.zeros((9, 9), bool)
    mask[4, 8] = True                                         # 4 vertices: too far
    assert balance.attach(mask, 80, 80) is None
    mask = np.zeros((9, 9), bool)
    mask[1, 1] = mask[7, 7] = True                            # both 4.24 vertices away: none within 3
    assert balance.attach(mask, 80, 80) is None
    mask[4, 6] = mask[6, 4] = True                            # tie at 2 vertices: the lower row wins
    assert balance.attach(mask, 80, 80) == (6, 4)
    assert balance.attach(mask, -500, 80) is None             # off the grid


def _blocked_corridor_map(objects=(), codes=None, **options):
    doc = gameplay_map(objects, codes=codes, **options)
    return doc, provider_for(doc)


def corridor_codes(size=33):
    """Clear everywhere but an Impassable wall at x = 16 with one gap at y = 16."""
    codes = np.full((size, size), CLEAR, np.uint32)
    codes[:, 16] = IMPASSABLE
    codes[16, 16] = CLEAR
    return codes


def test_unreachable_when_no_crossable_vertex():
    codes = np.full((33, 33), CLEAR, np.uint32)
    codes[20:33, 20:33] = WATER                                # the pad sits deep in water
    doc, provider = _blocked_corridor_map([
        record(1, "Team_00_Base_Position_Marker", (100, 100, 0)),
        record(2, "Skirmish_Build_Pad", (520, 520, 0), pad=True),
        record(3, "Skirmish_Build_Pad", (200, 100, 0), pad=True),
    ], codes=codes)
    report = balance.report(doc, provider, "ground-vehicle")
    assert report.unreachable == (2,)
    assert math.isinf(report.targets[(0, 2)]) and report.targets[(0, 3)] == pytest.approx(100.)
    hover = balance.report(doc, provider, "hover")
    assert hover.unreachable == () and math.isfinite(hover.targets[(0, 2)])


def test_table_spread_and_contested():
    doc, provider = _blocked_corridor_map([
        record(1, "Team_00_Base_Position_Marker", (100, 320, 0)),
        record(2, "Team_01_Base_Position_Marker", (540, 320, 0)),
        record(3, "Skirmish_Build_Pad", (160, 320, 0), pad=True),       # 60 from start 0
        record(4, "Skirmish_Build_Pad", (440, 320, 0), pad=True),       # 100 from start 1
        record(5, "Skirmish_Build_Pad", (320, 100, 0), pad=True),       # contested: equal
        record(6, "Garrison_Bunker_Capturable", (320, 540, 0)),          # contested: equal
    ])
    report = balance.report(doc, provider, "ground-vehicle")
    assert report.cls == "ground-vehicle" and not report.seconds
    assert report.start_pairs[(0, 1)] == pytest.approx(440.)
    rows = {row.team: row for row in report.table}
    assert rows[0].nearest_pad == pytest.approx(60.) and rows[0].nearest_pad_id == 3
    assert rows[1].nearest_pad == pytest.approx(100.) and rows[1].nearest_pad_id == 4
    assert rows[0].nearest_enemy == pytest.approx(440.) and rows[0].nearest_enemy_team == 1
    assert rows[0].three_pads == pytest.approx(60. + report.targets[(0, 5)] + report.targets[(0, 4)])
    assert report.spreads["nearest_pad"] == pytest.approx((100 - 60) / 80)
    assert report.spread == max(report.spreads.values())
    assert any("nearest pad" in w and "10 %" in w for w in report.warnings)
    assert report.contested == (5, 6)
    assert set(report.paths) >= {("start", 0, 1), ("target", 0, 3), ("target", 1, 4)}
    path = report.paths[("start", 0, 1)]
    assert path.shape[1] == 2 and tuple(path[0]) == (100., 320.) and tuple(path[-1]) == (540., 320.)
    assert all("by the measured passability matrix" in note for note in report.labels)


def test_speed_adds_seconds():
    doc, provider = _blocked_corridor_map([
        record(1, "Team_00_Base_Position_Marker", (100, 320, 0)),
        record(2, "Skirmish_Build_Pad", (300, 320, 0), pad=True),
    ])
    report = balance.report(doc, provider, "ground-vehicle", speed=50.)
    assert report.seconds and report.speed == 50.
    assert report.seconds_of(report.targets[(0, 2)]) == pytest.approx(4.)
    assert balance.report(doc, provider, "ground-vehicle").seconds_of(200.) is None


def test_cancel_stops_early():
    doc, provider = _blocked_corridor_map([
        record(1, "Team_00_Base_Position_Marker", (100, 100, 0)),
        record(2, "Team_01_Base_Position_Marker", (500, 500, 0)),
        record(3, "Skirmish_Build_Pad", (300, 300, 0), pad=True),
    ], size=65)
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 3
    with pytest.raises(balance.Cancelled):
        balance.report(doc, provider, "ground-vehicle", cancelled=cancelled)
    assert len(calls) == 4


def test_search_stops_when_targets_settled():
    mask = np.ones((101, 101), bool)
    full = balance.search(mask, balance.flat(mask, (50, 50)))
    near = balance.search(mask, balance.flat(mask, (50, 50)), targets={"pad": balance.flat(mask, (52, 50))})
    assert near.pops < 60 < full.pops == 101 * 101
    assert near.distance("pad") == pytest.approx(40.)


def test_own_cells_open_only_for_searches_from_or_to_it():
    """A pad's footprint fills the wall's only gap: the pad is reachable,
    a target behind it is not (the footprint blocks every other search)."""
    codes = corridor_codes()
    doc, provider = _blocked_corridor_map([
        record(1, "Team_00_Base_Position_Marker", (100, 320, 0)),
        record(2, "Skirmish_Build_Pad", (320, 320, 0), pad=True),
        record(3, "Garrison_Bunker_Capturable", (540, 320, 0)),
    ], codes=codes)
    pad = kernel.import_kernel_module("crc").eaw_crc32("Skirmish_Build_Pad")
    doc.occupancy = lambda crc: ((60., 60., -30., -30.), None) if crc == pad else None
    report = balance.report(doc, provider, "ground-vehicle")
    assert math.isfinite(report.targets[(0, 2)])
    assert report.unreachable == (3,)
    assert doc.object_cells(2) >= {(16, 16)} and doc.object_cells(1) == frozenset()
    doc.occupancy = lambda crc: None
    assert math.isfinite(balance.report(doc, provider, "ground-vehicle").targets[(0, 3)])


def test_start_footprint_never_blocks_its_own_path():
    codes = np.full((33, 33), CLEAR, np.uint32)
    doc, provider = _blocked_corridor_map([
        record(1, "Team_00_Base_Position_Marker", (100, 100, 0)),
        record(2, "Skirmish_Build_Pad", (300, 100, 0), pad=True),
    ], codes=codes)
    marker = kernel.import_kernel_module("crc").eaw_crc32("Team_00_Base_Position_Marker")
    doc.occupancy = lambda crc: ((140., 140., -70., -70.), None) if crc == marker else None
    report = balance.report(doc, provider, "ground-vehicle")
    assert report.targets[(0, 2)] == pytest.approx(200.)


def test_report_without_starts_says_so():
    doc, provider = _blocked_corridor_map([record(2, "Skirmish_Build_Pad", (300, 100, 0), pad=True)])
    report = balance.report(doc, provider, "ground-vehicle")
    assert report.table == () and report.start_pairs == {}
    assert any("no Team base marker" in w for w in report.warnings)


def _region_kernel_length(open_mask, region, source, target):
    """The kernel's shortest path over the open vertices plus ``region``
    (cells (ix, iy)), as a search to or from the region's owner sees them."""
    height, width = open_mask.shape
    codes = np.where(open_mask, CLEAR, IMPASSABLE).astype(np.uint32)
    for ix, iy in region:
        codes[iy, ix] = CLEAR
    path = evidence().shortest_path(codes.T.ravel().tolist(), width, height, source, target,
                                    blocked=frozenset({IMPASSABLE}))
    return math.inf if path is None else path.length_units


def test_released_footprint_can_be_left_and_entered_again():
    """Review fix (M5): the target's own cells form two walls with open
    ground between them; the path enters the first, crosses the open
    ground and enters the second (the kernel's path is 180 units)."""
    mask = np.ones((7, 12), bool)
    mask[:, 3] = mask[:, 7] = False
    region = {(x, y) for x in (3, 7) for y in range(7)}
    result = balance.search(mask, balance.flat(mask, (0, 3)),
                            targets={"pad": (balance.flat(mask, (9, 3)), "pad")},
                            regions={"pad": [balance.flat(mask, cell) for cell in region]})
    expected = _region_kernel_length(mask, region, (0, 3), (9, 3))
    assert expected == pytest.approx(180.)
    assert result.distance("pad") == pytest.approx(expected)
    assert len(result.path("pad")) == 10


@pytest.mark.parametrize("seed", range(16))
def test_region_distances_equal_kernel_shortest_path(seed):
    """Each target's own cells are open for the search to it, wherever the
    path enters and leaves them; other targets' cells stay closed."""
    rng = np.random.default_rng(100 + seed)
    size = 40
    mask = rng.random((size, size)) > 0.25
    closed = np.argwhere(~mask)
    picks = rng.choice(len(closed), 2 * 60, replace=False)
    regions = {"a": {(int(x), int(y)) for y, x in closed[picks[:60]]},
               "b": {(int(x), int(y)) for y, x in closed[picks[60:]]}}
    source = tuple(int(v) for v in np.argwhere(mask)[0][::-1])
    goals = {key: sorted(cells)[len(cells) // 2] for key, cells in regions.items()}   # inside its own cells
    result = balance.search(mask, balance.flat(mask, source),
                            targets={k: (balance.flat(mask, g), k) for k, g in goals.items()},
                            regions={k: [balance.flat(mask, c) for c in cells] for k, cells in regions.items()})
    for key, goal in goals.items():
        expected = _region_kernel_length(mask, regions[key], source, goal)
        assert result.distance(key) == pytest.approx(expected, abs=1e-6), key


def _footprint(rng, size):
    """A random rectangle of 1-5 by 1-5 cells anywhere on the grid."""
    w, h = (int(v) for v in rng.integers(1, 6, 2))
    x0, y0 = int(rng.integers(0, size - w)), int(rng.integers(0, size - h))
    return {(x, y) for x in range(x0, x0 + w) for y in range(y0, y0 + h)}


def _open_goal(rng, mask, cells, beside):
    """An open vertex: next to ``cells`` when ``beside`` (when there is one), else anywhere."""
    height, width = mask.shape
    near = sorted({(x + dx, y + dy) for x, y in cells for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)
                   if 0 <= x + dx < width and 0 <= y + dy < height and mask[y + dy, x + dx]} - set(cells))
    pool = near if beside and near else [tuple(int(v) for v in c[::-1]) for c in np.argwhere(mask)]
    return pool[int(rng.integers(len(pool)))]


@pytest.mark.parametrize("placement", ("inside", "open", "beside"))
@pytest.mark.parametrize("seed", range(16))
def test_footprint_targets_equal_kernel_shortest_path(seed, placement):
    """review (M5): random footprints anywhere (open and closed
    cells), the target inside its footprint, on an open vertex anywhere or
    on an open vertex beside its footprint. An open target settles by the
    ordinary graph or its own layer, whichever is shorter."""
    rng = np.random.default_rng(500 + seed)
    size = 30
    mask = rng.random((size, size)) > 0.25
    regions = {key: _footprint(rng, size) for key in "abc"}
    source = tuple(int(v) for v in np.argwhere(mask)[int(rng.integers(int(mask.sum())))][::-1])
    goals = {}
    for key, cells in regions.items():
        if placement == "inside":
            goals[key] = sorted(cells)[int(rng.integers(len(cells)))]
        else:
            goals[key] = _open_goal(rng, mask, cells, placement == "beside")
    result = balance.search(mask, balance.flat(mask, source),
                            targets={k: (balance.flat(mask, g), k) for k, g in goals.items()},
                            regions={k: [balance.flat(mask, c) for c in cells] for k, cells in regions.items()})
    for key, goal in goals.items():
        if goal == source:
            continue
        expected = _region_kernel_length(mask, regions[key], source, goal)
        assert result.distance(key) == pytest.approx(expected, abs=1e-6), (key, source, goal)
        path = result.path(key)
        assert (path is None) == math.isinf(expected)
        if path is not None:
            length = float(np.hypot(*np.diff(path, axis=0).T).sum())
            assert length == pytest.approx(expected, abs=1e-6)


def test_open_target_is_not_routed_through_its_footprint():
    """review (M5): the target's vertex is open, its footprint lies
    beyond it; the direct step is 20 units (the layer alone made it 100)."""
    codes = np.full((33, 33), CLEAR, np.uint32)
    doc, provider = _blocked_corridor_map([
        record(1, "Team_00_Base_Position_Marker", (0, 40, 0)),
        record(2, "Skirmish_Build_Pad", (20, 40, 0), pad=True),
    ], codes=codes)
    doc.object_cells = lambda oid: frozenset({(3, 2)}) if oid == 2 else frozenset()
    report = balance.report(doc, provider, "ground-vehicle")
    assert report.targets[(0, 2)] == pytest.approx(20.)


def test_report_reaches_a_target_through_its_own_cells_twice():
    codes = np.full((33, 33), CLEAR, np.uint32)
    doc, provider = _blocked_corridor_map([
        record(1, "Team_00_Base_Position_Marker", (100, 320, 0)),
        record(2, "Skirmish_Build_Pad", (500, 320, 0), pad=True),
    ], codes=codes)
    walls = frozenset((x, y) for x in (10, 20) for y in range(33))
    doc.object_cells = lambda oid: walls if oid == 2 else frozenset()
    report = balance.report(doc, provider, "ground-vehicle")
    expected = _region_kernel_length(np.ones((33, 33), bool), walls, (5, 16), (25, 16))
    assert report.targets[(0, 2)] == pytest.approx(expected) and report.unreachable == ()
