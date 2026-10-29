"""Playable-bounds geometry and the document write (Phase 8 X6, Decisions 6 and 8)."""

import hashlib
import math

import numpy as np
import pytest

from tededit import bounds_edit, fields, kernel
from tededit.bounds_edit import drag_rect, edge_distance, field_writes, outside, readable
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import mirror_map

LAND = (0.0, 640.0, 0.0, 640.0)
RECT = ((100.0, 100.0), (500.0, 500.0))


def test_drag_rect_snaps_and_clamps():
    snap = bounds_edit.LAND_SNAP
    assert drag_rect(RECT, "left", 133, 300, limits=LAND, snap=snap) == ((140.0, 100.0), (500.0, 500.0))
    assert drag_rect(RECT, "left", 495, 300, limits=LAND, snap=snap) == ((480.0, 100.0), (500.0, 500.0))
    assert drag_rect(RECT, "right", 900, 300, limits=LAND, snap=snap) == ((100.0, 100.0), (640.0, 500.0))
    assert drag_rect(RECT, "bottom", 300, -50, limits=LAND, snap=snap) == ((100.0, 0.0), (500.0, 500.0))
    assert drag_rect(RECT, "top", 300, 90, limits=LAND, snap=snap) == ((100.0, 100.0), (500.0, 120.0))
    space = (-5000.0, 5000.0, -5000.0, 5000.0)
    assert drag_rect(RECT, "left", 133.4, 0, limits=space, snap=bounds_edit.SPACE_SNAP)[0][0] == 133.0
    assert bounds_edit.limits("land", 33, 33, None) == LAND
    assert bounds_edit.limits("space", 0, 0, ((-5000, -4000), (5000, 4000))) == (-5000.0, 5000.0, -4000.0, 4000.0)


def test_field_writes_keep_z_and_touch_one_field():
    new = ((100.0, 100.0), (520.0, 500.0))
    assert field_writes("land", (100, 100, 0), (500, 500, 7), new) == (("map.playable_max", (520.0, 500.0, 7.0)),)
    assert field_writes("space", (100, 100, 0), (500, 500, 7), new) == (
        ("map.space_playable_max", (520.0, 500.0, 7.0)),)
    assert field_writes("land", (100, 100, 0), (500, 500, 7), RECT) == ()


def test_readable_refuses_unknown_forms():
    for value in ({"form": "scalar", "value": 3}, (1.0, 2.0), (1, math.nan, 0), None, "abc", 3.0):
        assert readable(value) is None
    assert readable((1, 2, 3)) == (1.0, 2.0, 3.0)
    assert readable([1.5, 2, 0]) == (1.5, 2.0, 0.0)


def test_outside_and_edge_distance():
    positions = np.array([(100, 300), (99.9, 300), (500, 500), (501, 200), (300, 300)], float)
    assert outside(positions, RECT).tolist() == [False, True, False, True, False]
    assert outside(np.zeros((0, 3)), RECT).tolist() == []
    points = np.array([(0, 0), (10, 0), (np.nan, np.nan), (20, 0), (20, 10)], float)
    assert edge_distance(points, (5, 3)) == pytest.approx(3.0)
    assert edge_distance(points, (15, 0)) == pytest.approx(5.0)      # the NaN breaks the line
    assert edge_distance(points, (21, 5)) == pytest.approx(1.0)
    assert edge_distance(np.full((3, 2), np.nan), (0, 0)) == math.inf


def test_set_playable_bounds_one_entry(tmp_path, monkeypatch):
    doc = mirror_map(tmp_path, bounds=RECT)
    new = ((100.0, 100.0), (520.0, 500.0))
    assert doc.set_playable_bounds(new) is True
    assert doc.history.entries()[0] == ("Playable bounds",)
    assert doc.playable_bounds() == new
    assert doc.undo() and doc.playable_bounds() == RECT
    assert doc.set_playable_bounds(RECT) is False and not doc.can_undo
    # Both corners in one entry.
    both = ((120.0, 80.0), (480.0, 520.0))
    assert doc.set_playable_bounds(both) is True and doc.playable_bounds() == both
    assert doc.history.entries()[0] == ("Playable bounds",)
    # Refusals stage nothing.
    locked = mirror_map(tmp_path, bounds=RECT, name="locked.ted")
    monkeypatch.setattr(type(locked), "settings_editable", property(lambda self: self is not locked))
    with pytest.raises(kernel.WriteRefusal) as refused:
        locked.set_playable_bounds(new)
    assert refused.value.error_class == "read-only-map" and not locked.can_undo
    monkeypatch.undo()
    staged = []
    monkeypatch.setattr(kernel, "stage_operations", lambda *a, **k: staged.append(a) or a[0])
    real = fields.read_value
    monkeypatch.setattr(fields, "read_value", lambda d, name, target=None:
                        {"form": "scalar", "value": 3} if name == "map.playable_min" else real(d, name, target))
    before = doc.preview_bytes
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.set_playable_bounds(new)
    assert refused.value.error_class == "bounds-form" and "cannot drag" in str(refused.value)
    assert staged == [] and doc.preview_bytes == before
    monkeypatch.setattr(fields, "read_value", real)
    doc.begin_stroke("Raise")
    try:
        with pytest.raises(kernel.WriteRefusal) as refused:
            doc.set_playable_bounds(new)
        assert refused.value.error_class == "active-stroke"
    finally:
        doc.history.cancel_stroke()


def test_drag_never_leaves_an_edge_outside_the_map():
    """Adversarial 5: with the opposite edge stored outside the map, the
    minimum span cannot push the dragged edge past the limits: the
    rectangle stays as stored."""
    limits = bounds_edit.limits("land", 33, 33, None)          # x up to 640
    rect = ((700.0, -100.0), (1000.0, 1000.0))
    assert drag_rect(rect, "right", 999.0, 0.0, limits=limits, snap=20.0) == rect
    inside = ((100.0, 100.0), (500.0, 500.0))
    assert drag_rect(inside, "right", 999.0, 0.0, limits=limits, snap=20.0) == ((100.0, 100.0), (640.0, 500.0))


def _loop_edge_distance(points, cursor):
    """The per-segment reference the vectorised edge_distance must match."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    cx, cy = cursor
    finite = np.isfinite(points).all(axis=1)
    if len(points) == 1 and finite[0]:
        return math.hypot(points[0, 0] - cx, points[0, 1] - cy)
    best = math.inf
    for i in range(len(points) - 1):
        if not (finite[i] and finite[i + 1]):
            if finite[i]:
                best = min(best, math.hypot(points[i, 0] - cx, points[i, 1] - cy))
            continue
        (ax, ay), (bx, by) = points[i], points[i + 1]
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        t = 0.0 if length == 0 else min(max(((cx - ax) * dx + (cy - ay) * dy) / length, 0.0), 1.0)
        best = min(best, math.hypot(ax + t * dx - cx, ay + t * dy - cy))
    if len(points) and finite[-1]:
        best = min(best, math.hypot(points[-1, 0] - cx, points[-1, 1] - cy))
    return best


def test_edge_distance_matches_the_segment_walk():
    """The hover runs edge_distance on every move: one array pass, the same
    answer as the walk (breaks at non-finite points, repeated points)."""
    rng = np.random.default_rng(7)
    for _ in range(300):
        points = rng.uniform(-50, 50, (int(rng.integers(0, 9)), 2))
        points[rng.random(len(points)) < .25] = np.nan
        if len(points) > 2 and rng.random() < .3:
            points[1] = points[0]
        cursor = tuple(rng.uniform(-60, 60, 2))
        assert edge_distance(points, cursor) == pytest.approx(_loop_edge_distance(points, cursor))


def test_camera_surface_heights_match_the_scalar_sample():
    from types import SimpleNamespace
    from tededit.ui.viewport_input import CameraSurface
    heights = np.random.default_rng(3).uniform(0, 90, (9, 7)).astype(np.float32)
    surface = CameraSurface()
    surface._model = SimpleNamespace(heights=heights)
    xs, ys = np.array([-10., 0., 33.3, 250., 9e9]), np.array([5., 77., 120., 400., -3.])
    expected = [surface.ground_height_at(x, y) for x, y in zip(xs, ys)]
    assert surface.ground_heights_at(xs, ys) == pytest.approx(expected)
    surface._model = None
    assert list(surface.ground_heights_at(xs, ys)) == [0.0] * 5


def _sha(doc):
    return hashlib.sha256(bytes(doc.preview_bytes)).hexdigest()


def _square(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def test_bounds_sweeping_a_protect_region_are_refused(tmp_path):
    """an edge that would sweep a protected vertex in or
    out of the playable area is refused at the document entry point (the
    handles and the Settings field alike), the bytes and history unchanged."""
    doc = mirror_map(tmp_path, bounds=RECT)
    doc.set_sidecar(Sidecar((ProtectRegion("R", _square(510, 200, 570, 300)),)), label="Protect region")
    entries, before = doc.history.entries(), _sha(doc)
    for write in (lambda: doc.set_playable_bounds(((100.0, 100.0), (580.0, 500.0))),
                  lambda: doc.set_field("map.playable_max", None, (580.0, 500.0, 0.0))):
        with pytest.raises(kernel.WriteRefusal) as refused:
            write()
        assert refused.value.error_class == "protected-bounds" and "protect" in str(refused.value)
        assert _sha(doc) == before and doc.history.entries() == entries
    # An edge that stops short of the region writes.
    assert doc.set_playable_bounds(((100.0, 100.0), (500.0, 480.0))) is True
    # So does one the region lies wholly inside already (nothing protected is swept).
    inside = mirror_map(tmp_path, bounds=RECT, name="inside.ted")
    inside.set_sidecar(Sidecar((ProtectRegion("R", _square(210, 210, 290, 290)),)), label="Protect region")
    assert inside.set_playable_bounds(((100.0, 100.0), (520.0, 500.0))) is True


def test_degenerate_or_inverted_bounds_are_refused(tmp_path):
    """set_playable_bounds validates the full final
    rectangle; a zero width or height, or an inverted one, stages nothing."""
    doc = mirror_map(tmp_path, bounds=RECT)
    before = _sha(doc)
    for rect in (((100.0, 100.0), (100.0, 500.0)), ((100.0, 500.0), (500.0, 500.0)),
                 ((600.0, 100.0), (500.0, 500.0)), ((100.0, 100.0), (500.0, 40.0))):
        with pytest.raises(kernel.WriteRefusal) as refused:
            doc.set_playable_bounds(rect)
        assert refused.value.error_class in ("degenerate-bounds", "inverted-bounds"), rect
        assert _sha(doc) == before and not doc.can_undo, rect
    # Map Properties keeps the editor's equal-corner acceptance (J1,
    # test_parity_dialogs); the handles' entry point is the one refusing.


def test_bounds_undo_and_redo_restore_the_bytes(tmp_path):
    doc = mirror_map(tmp_path, bounds=RECT)
    before = _sha(doc)
    assert doc.set_playable_bounds(((100.0, 100.0), (520.0, 500.0))) is True
    after = _sha(doc)
    assert after != before
    assert doc.undo() and _sha(doc) == before
    assert doc.redo() and _sha(doc) == after


def test_bounds_gate_judges_the_encoded_rectangle(tmp_path):
    """the corners are stored as binary32, so the gate
    judges the rectangle as encoded: 519.99999 stores as 520.0 (a protected
    vertex at x=520 comes inside), and 100.0000001 and 100.0000002 store as
    the same x (no width)."""
    assert float(np.float32(519.99999)) == 520.0
    assert np.float32(100.0000001) == np.float32(100.0000002)
    doc = mirror_map(tmp_path, bounds=RECT)
    doc.set_sidecar(Sidecar((ProtectRegion("R", _square(515, 200, 525, 300)),)), label="Protect region")
    entries, before = doc.history.entries(), _sha(doc)
    for write in (lambda: doc.set_playable_bounds(((100.0, 100.0), (519.99999, 500.0))),
                  lambda: doc.set_field("map.playable_max", None, (519.99999, 500.0, 0.0))):
        with pytest.raises(kernel.WriteRefusal) as refused:
            write()
        assert refused.value.error_class == "protected-bounds"
        assert _sha(doc) == before and doc.history.entries() == entries
    flat = mirror_map(tmp_path, bounds=RECT, name="flat.ted")
    before = _sha(flat)
    with pytest.raises(kernel.WriteRefusal) as refused:
        flat.set_playable_bounds(((100.0000001, 100.0), (100.0000002, 500.0)))
    assert refused.value.error_class == "degenerate-bounds"
    assert _sha(flat) == before and not flat.can_undo


def test_unreadable_partner_corner_is_refused_under_protection(tmp_path, monkeypatch):
    """with the opposite corner absent or unreadable the
    rectangle cannot be determined: under a protect region the write is
    refused before staging; with none, Map Properties' lone-corner write
    stays allowed (parity)."""
    real = fields.read_value

    def partner(value):
        return lambda d, name, target=None: value if name == "map.playable_max" else real(d, name, target)
    for value in (None, "garbled"):
        doc = mirror_map(tmp_path, bounds=RECT, name=f"p{value}.ted")
        doc.set_sidecar(Sidecar((ProtectRegion("R", _square(150, 200, 190, 300)),)), label="Protect region")
        entries, before = doc.history.entries(), _sha(doc)
        monkeypatch.setattr(fields, "read_value", partner(value))
        with pytest.raises(kernel.WriteRefusal) as refused:
            doc.set_field("map.playable_min", None, (200.0, 100.0, 0.0))
        monkeypatch.setattr(fields, "read_value", real)
        assert refused.value.error_class == "bounds-unknown", value
        assert _sha(doc) == before and doc.history.entries() == entries
    free = mirror_map(tmp_path, bounds=RECT, name="free.ted")
    monkeypatch.setattr(fields, "read_value", partner(None))
    assert free.set_field("map.playable_min", None, (200.0, 100.0, 0.0))


SCALAR = {"form": "scalar", "value": 600.0}


def _protected(doc):
    doc.set_sidecar(Sidecar((ProtectRegion("R", _square(150, 200, 190, 300)),)), label="Protect region")


def test_scalar_corners_are_unknown_under_protection(tmp_path):
    """the gate reads corners as playable_bounds does
    (twelve bytes, three finite floats); the four-byte scalar variant the
    field codec also accepts is no rectangle. Under a protect region a
    scalar final or old corner is refused before staging; without one,
    Map Properties' write stays allowed (parity)."""
    doc = mirror_map(tmp_path, bounds=RECT, name="final.ted")
    _protected(doc)
    entries, before = doc.history.entries(), _sha(doc)
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.set_field("map.playable_max", None, SCALAR)
    assert refused.value.error_class == "bounds-unknown"
    assert _sha(doc) == before and doc.history.entries() == entries
    # A scalar stored before the region existed: every later corner write is unknown.
    old = mirror_map(tmp_path, bounds=RECT, name="old.ted")
    assert old.set_field("map.playable_max", None, SCALAR)          # no protection: allowed (parity)
    with pytest.raises(Exception):
        old.playable_bounds()                                         # the geometry reader refuses it
    _protected(old)
    entries, before = old.history.entries(), _sha(old)
    for name, value in (("map.playable_min", (200.0, 100.0, 0.0)), ("map.playable_max", (500.0, 500.0, 0.0))):
        with pytest.raises(kernel.WriteRefusal) as refused:
            old.set_field(name, None, value)
        assert refused.value.error_class == "bounds-unknown", name
        assert _sha(old) == before and old.history.entries() == entries, name
    # Without protection the lone-corner writes stay allowed around a scalar.
    free = mirror_map(tmp_path, bounds=RECT, name="free_scalar.ted")
    assert free.set_field("map.playable_max", None, SCALAR)
    assert free.set_field("map.playable_min", None, (200.0, 100.0, 0.0))


def _space_maps(tmp_path):
    """Space maps whose frame the handles depend on: a good one, and three
    whose outer extent or world size the loader refuses."""
    import struct
    from test_document_save import fx
    from tededit.document import MapDocument

    def f3(v):
        return struct.pack("<3f", *v)
    four = fx.chunk(0x103, fx.mini(0x04, struct.pack("<f", -5000.0)) + fx.mini(0x05, f3((5000, 5000, 5000)))
                    + fx.mini(0x07, f3((-4600, -4600, 0))) + fx.mini(0x08, f3((4600, 4600, 0))))
    raws = {"good": fx.space_map(), "four_byte_outer_min": fx.space_map(bounds=four),
            "zero_width": fx.space_map(dims=(0.0, 10000.0)),
            "contradictory": fx.space_map(bounds=fx.space_bounds(outer=(3000.0, 5000.0)))}
    out = {}
    for name, raw in raws.items():
        path = tmp_path / f"{name}.ted"
        path.write_bytes(raw)
        out[name] = MapDocument(path)
    return out


def test_handles_write_needs_a_readable_frame_and_stays_inside_it(tmp_path):
    """the handles' write is accepted only when the
    whole geometry reads strictly (both corners and the outer extent or
    land grid) and the final rectangle lies inside it; an unreadable frame
    never means unlimited."""
    maps = _space_maps(tmp_path)
    good = maps.pop("good")
    assert good.bounds_frame() == ((-5000.0, -5000.0), (5000.0, 5000.0))
    assert good.set_playable_bounds(((-4600.0, -4600.0), (4800.0, 4600.0))) is True
    for doc in (good, mirror_map(tmp_path, bounds=RECT, name="land.ted")):
        before = _sha(doc)
        entries = doc.history.entries()
        with pytest.raises(kernel.WriteRefusal) as refused:
            doc.set_playable_bounds(((100.0, 100.0), (1_000_000.0, 500.0)))
        assert refused.value.error_class == "bounds-outside"
        assert _sha(doc) == before and doc.history.entries() == entries
    for name, doc in maps.items():
        before = _sha(doc)
        with pytest.raises(kernel.WriteRefusal) as refused:
            doc.bounds_frame()
        assert refused.value.error_class == "bounds-frame", name
        with pytest.raises(kernel.WriteRefusal) as refused:
            doc.set_playable_bounds(((-4600.0, -4600.0), (1_000_000.0, 4600.0)))
        assert refused.value.error_class == "bounds-frame", name
        assert _sha(doc) == before and not doc.can_undo, name
    with pytest.raises(ValueError):
        bounds_edit.limits("space", 0, 0, None)       # never unlimited


def test_edge_sampling_is_clipped_and_bounded():
    """the samples come from the edge clipped to the
    frame, at most MAX_EDGE_SAMPLES per edge, whatever the stored corners."""
    huge = float(np.float32(3.4028235e38))
    frame = ((0.0, 0.0), (640.0, 640.0))
    for rect in (((100.0, 100.0), (huge, 500.0)), ((-huge, -huge), (huge, huge)), ((100.0, 100.0), (1e12, 1e12))):
        for edge in bounds_edit.EDGES:
            points = bounds_edit.edge_points(rect, edge, 100.0, frame)
            assert len(points) <= bounds_edit.MAX_EDGE_SAMPLES and np.isfinite(points).all(), (rect, edge)
            if len(points):
                assert (points >= 0.0).all() and (points <= 640.0).all(), (rect, edge)
    assert len(bounds_edit.edge_points(RECT, "left", 100.0, frame)) == 5
    assert len(bounds_edit.edge_points(((0.0, 0.0), (1e9, 1.0)), "bottom", 1.0, ((0, 0), (1e9, 1e9)))) \
        == bounds_edit.MAX_EDGE_SAMPLES
