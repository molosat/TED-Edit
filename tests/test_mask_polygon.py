"""The polygon mask filter (QoL backlog row 1.7): drawn with the protect
regions' gesture, kept per family, combined with the other filters."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import kernel, masking, shaping
from tededit.controllers.terrain import MASK_POLYGON_TOOL, view_tool
from tededit.scatter import Filters
from editing_helpers import flat_map, make_editable_map  # noqa: F401
from test_mirror_strokes import hub_for, stroke
from test_map_transform import canvas_map  # noqa: F401

SQUARE = ((100.0, 100.0), (400.0, 100.0), (400.0, 400.0), (100.0, 400.0))
ALL = (slice(0, 33), slice(0, 33))


@pytest.fixture
def ramp_map(tmp_path):
    """Heights rising with x; layers and codes in stripes."""
    heights = np.tile(np.arange(33, dtype=np.int16) * 60, (33, 1))
    rng = np.random.default_rng(2)
    heights = (heights + rng.integers(-20, 20, (33, 33))).astype(np.int16)
    layers = np.tile((np.arange(33) // 4 % 3).astype(np.int16), (33, 1))
    doc = make_editable_map(tmp_path, heights, layers=layers)
    doc.passability[:] = np.where((np.arange(33)[:, None] // 3) % 2 == 0, 1, 32)
    return doc


def inside(doc, points=SQUARE):
    x = np.arange(doc.width, dtype=np.float64)[None, :] * 20.0
    y = np.arange(doc.height, dtype=np.float64)[:, None] * 20.0
    return shaping.inside_polygon(shaping._distinct(points), x, y)


def draw(hub, family, points=SQUARE):
    """The Draw mask polygon command, corners, then Enter."""
    assert hub.by_id(family).mask_polygon_draw()
    for point in points:
        assert hub.shape.add_point(*point)
    return hub.shape.apply()


def statuses(hub):
    entries = []
    for controller in hub.all():
        controller.status.connect(lambda level, text: entries.append((level, text)))
    return entries


# -- the filter ---------------------------------------------------------------

def test_polygon_filter_admits_inside_and_invert_outside(ramp_map):
    doc = ramp_map
    f = Filters(codes=None, skip_occupied=False, polygon=SQUARE)
    assert masking.active(f)
    np.testing.assert_array_equal(masking.window_mask(doc, *ALL, f), inside(doc))
    rows, cols = slice(3, 25), slice(2, 30)
    np.testing.assert_array_equal(masking.window_mask(doc, rows, cols, f), inside(doc)[rows, cols])
    inverted = Filters(codes=None, skip_occupied=False, polygon=SQUARE, invert=True)
    np.testing.assert_array_equal(masking.window_mask(doc, *ALL, inverted), ~inside(doc))


def test_polygon_combines_with_another_filter(ramp_map):
    doc = ramp_map
    world = doc.heights.astype(np.float64) * doc.height_scale
    limit = float(np.median(world))
    f = Filters(codes=None, skip_occupied=False, polygon=SQUARE, height_max=limit)
    expected = inside(doc) & (world <= limit)
    np.testing.assert_array_equal(masking.window_mask(doc, *ALL, f), expected)
    f = Filters(codes=None, skip_occupied=False, polygon=SQUARE, height_max=limit, invert=True)
    np.testing.assert_array_equal(masking.window_mask(doc, *ALL, f), ~expected)


def test_polygon_plane_is_cached_and_read_only(ramp_map):
    plane = masking.polygon_plane(SQUARE, ramp_map.heights.shape)
    assert masking.polygon_plane(SQUARE, ramp_map.heights.shape) is plane
    assert not plane.flags.writeable


def test_setting_validates_polygons(flat_map):
    hub = hub_for(flat_map)
    assert not hub.height.set("mask_polygon", ((0.0, 0.0), (10.0, 0.0)))
    assert not hub.height.set("mask_polygon", ((0.0, 0.0), (10.0, 0.0), (float("nan"), 5.0)))
    assert hub.height.set("mask_polygon", SQUARE)
    assert hub.height.filters().polygon == SQUARE
    assert hub.texture.filters().polygon is None          # per family
    assert hub.height.set("mask_polygon", ())
    assert hub.height.filters() == masking.MASK_OFF


# -- every writer -------------------------------------------------------------

@pytest.mark.parametrize("tool", ["Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise"])
def test_height_brushes_change_only_inside(ramp_map, tool):
    doc = ramp_map
    hub = hub_for(doc)
    hub.session_controller.set("tool", tool)
    assert draw(hub, "height")
    before = doc.heights.copy()
    settings = {"radius": 400.0, "strength": 80.0}
    if tool == "Set height":
        settings["target"] = 30.0
    stroke(hub, tool, [(4, 16), (16, 16), (28, 16)], **settings)
    mask = inside(doc)
    assert (doc.heights[~mask] == before[~mask]).all()
    assert (doc.heights[mask] != before[mask]).any()


def test_texture_and_passability_paint_change_only_inside(ramp_map):
    doc = ramp_map
    hub = hub_for(doc)
    hub.session_controller.set("tool", "Paint texture")
    assert draw(hub, "texture")
    before = doc.layers.copy()
    stroke(hub, "Paint texture", [(4, 16), (28, 16)], slot=3, radius=400.0)
    mask = inside(doc)
    assert (doc.layers[~mask] == before[~mask]).all() and (doc.layers[mask] == 3).any()
    hub.session_controller.set("tool", "Paint passability")
    assert draw(hub, "passability")
    codes = doc.passability.copy()
    stroke(hub, "Paint passability", [(4, 16), (28, 16)], code=256, radius=400.0)
    assert (doc.passability[~mask] == codes[~mask]).all() and (doc.passability[mask] == 256).any()


def test_texture_flood_fill_stays_inside(flat_map):
    doc = flat_map
    doc.layers[:] = 0
    hub = hub_for(doc)
    hub.session_controller.set("tool", "Paint texture")
    assert draw(hub, "texture")
    hub.texture.set("slot", 2)
    hub.texture.fill(10, 10)
    mask = inside(doc)
    assert (doc.layers[mask] == 2).all() and (doc.layers[~mask] == 0).all()


def test_polygon_fill_honours_the_mask_polygon(flat_map):
    doc = flat_map
    hub = hub_for(doc)
    hub.session_controller.set("tool", "Paint texture")
    assert draw(hub, "texture")
    assert hub.texture.set("mode", "Polygon")
    assert hub.texture.set("slot", 3)
    fill = ((0.0, 0.0), (640.0, 0.0), (640.0, 640.0), (0.0, 640.0))
    before = doc.layers.copy()
    for point in fill:
        hub.shape.add_point(*point)
    assert hub.shape.apply()
    mask = inside(doc)
    assert (doc.layers[mask] == 3).all() and (doc.layers[~mask] == before[~mask]).all()


@pytest.mark.parametrize("tool", ["Ramp", "Plateau"])
def test_ramp_and_plateau_change_only_inside(ramp_map, tool):
    doc = ramp_map
    hub = hub_for(doc)
    hub.session_controller.set("tool", tool)
    assert draw(hub, "height")
    shape = hub.shape
    if tool == "Ramp":
        shape.set("ramp_ends", "Typed"); shape.set("ramp_h0", 0.0); shape.set("ramp_h1", 0.0)
        shape.set("ramp_width", 400.0)
        shape.add_point(20.0, 320.0); shape.add_point(620.0, 320.0)
    else:
        shape.set("plateau_target_mode", "Typed"); shape.set("plateau_target", 0.0)
        for corner in ((20.0, 20.0), (620.0, 20.0), (620.0, 620.0), (20.0, 620.0)):
            shape.add_point(*corner)
    before = doc.heights.copy()
    assert shape.apply()
    mask = inside(doc)
    assert (doc.heights[~mask] == before[~mask]).all() and (doc.heights[mask] != before[mask]).any()


def test_invert_and_another_filter_on_a_stroke(ramp_map):
    doc = ramp_map
    hub = hub_for(doc)
    world = doc.heights.astype(np.float64) * doc.height_scale
    limit = float(np.median(world))
    hub.session_controller.set("tool", "Raise")
    assert draw(hub, "height")
    hub.height.set("mask_height_max", limit)
    hub.height.set("mask_invert", True)
    before = doc.heights.copy()
    stroke(hub, "Raise", [(4, 4), (16, 16), (28, 28), (4, 28), (28, 4)], radius=400.0, strength=50.0)
    admitted = ~(inside(doc) & (world <= limit))
    assert (doc.heights[~admitted] == before[~admitted]).all()
    assert (doc.heights[admitted] != before[admitted]).any()


# -- the gesture --------------------------------------------------------------

def test_draw_routes_the_gesture_and_enter_stores_it(flat_map):
    doc = flat_map
    hub = hub_for(doc)
    reports = statuses(hub)
    hub.session_controller.set("tool", "Raise")
    labels = tuple(doc.history.labels)
    assert hub.height.mask_polygon_draw()
    assert view_tool(hub) == MASK_POLYGON_TOOL and hub.shape.tool() == MASK_POLYGON_TOOL
    assert hub.tool() == "Raise" and hub.shape.pending()
    for point in SQUARE:
        hub.shape.add_point(*point)
    assert hub.shape.preview().outline[-1] == SQUARE[0]          # a closed outline, no surface
    assert hub.shape.preview().surface is None
    assert hub.shape.apply()
    assert hub.height.get("mask_polygon") == SQUARE
    assert view_tool(hub) == "Raise" and not hub.shape.pending()
    assert tuple(doc.history.labels) == labels and not doc.dirty   # a setting, not a map edit
    assert reports[-1] == ("info", f"Height mask polygon set ({int(inside(doc).sum())} vertices inside)")


def test_lasso_draws_the_polygon(flat_map):
    hub = hub_for(flat_map)
    hub.session_controller.set("tool", "Paint passability")
    assert hub.passability.mask_polygon_draw()
    shape = hub.shape
    assert shape.begin_lasso(*SQUARE[0])
    for point in (*SQUARE[1:], SQUARE[0]):
        shape.extend_lasso(*point)
    assert shape.end_lasso()
    assert shape.apply()
    polygon = hub.passability.get("mask_polygon")
    assert len(polygon) > 4
    np.testing.assert_array_equal(masking.polygon_plane(polygon, flat_map.heights.shape), inside(flat_map))


def test_escape_and_tool_change_cancel_and_keep_the_old_polygon(flat_map):
    hub = hub_for(flat_map)
    hub.session_controller.set("tool", "Raise")
    assert hub.height.set("mask_polygon", SQUARE)
    assert hub.height.mask_polygon_draw()
    hub.shape.add_point(0.0, 0.0)
    assert hub.shape.cancel()
    assert view_tool(hub) == "Raise" and hub.height.get("mask_polygon") == SQUARE
    assert hub.height.mask_polygon_draw()
    hub.shape.add_point(0.0, 0.0)
    hub.session_controller.set("tool", "Smooth")
    assert view_tool(hub) == "Smooth" and hub.shape.mask_family is None
    assert hub.height.get("mask_polygon") == SQUARE
    # Under three corners nothing is stored.
    assert hub.height.mask_polygon_draw()
    hub.shape.add_point(0.0, 0.0); hub.shape.add_point(100.0, 0.0)
    assert not hub.shape.apply()
    assert hub.height.get("mask_polygon") == SQUARE


def test_draw_needs_a_family_tool(flat_map):
    hub = hub_for(flat_map)
    hub.session_controller.set("tool", "Select")
    assert not hub.height.mask_polygon_draw()
    assert hub.shape.mask_family is None
    hub.session_controller.set("tool", "Plateau")         # the height mask serves Ramp and Plateau
    assert hub.height.mask_polygon_draw()
    assert view_tool(hub) == MASK_POLYGON_TOOL


def test_clear_removes_the_polygon(flat_map):
    hub = hub_for(flat_map)
    hub.session_controller.set("tool", "Paint texture")
    command = hub.registry.command("texture.mask_polygon_clear")[1]
    assert not command.availability(hub.texture).enabled
    assert draw(hub, "texture")
    assert command.availability(hub.texture).enabled
    assert hub.texture.mask_polygon_clear()
    assert hub.texture.get("mask_polygon") == () and hub.texture.filters().polygon is None


def test_undo_is_unaffected(ramp_map):
    doc = ramp_map
    hub = hub_for(doc)
    hub.session_controller.set("tool", "Raise")
    assert draw(hub, "height")
    before = doc.heights.copy()
    stroke(hub, "Raise", [(4, 16), (28, 16)], radius=400.0, strength=50.0)
    assert doc.history.labels[-1] == "Raise" and len(doc.history.labels) == 1
    after = doc.heights.copy()
    doc.undo()
    np.testing.assert_array_equal(doc.heights, before)
    assert hub.height.get("mask_polygon") == SQUARE
    doc.redo()
    np.testing.assert_array_equal(doc.heights, after)


# -- maps and transforms --------------------------------------------------------

def test_shift_and_rotate_clear_resize_keeps(canvas_map):
    doc, _raw = canvas_map()
    hub = hub_for(doc)
    hub.height.set("mask_polygon", SQUARE)
    hub.texture.set("mask_polygon", SQUARE)
    reports = statuses(hub)
    assert hub.session_controller.resize(3, 3)
    assert hub.height.get("mask_polygon") == SQUARE        # Resize keeps coordinates, as protect regions do
    assert hub.session_controller.shift(1, 0)
    assert hub.height.get("mask_polygon") == () and hub.texture.get("mask_polygon") == ()
    assert ("warning", "2 mask polygons cleared: the map moved under it") in reports
    hub.height.set("mask_polygon", SQUARE)
    hub.session_controller.rotate(90)
    assert hub.height.get("mask_polygon") == ()
    # A transform that changes nothing keeps it.
    hub.height.set("mask_polygon", SQUARE)
    hub.session_controller.shift(0, 0)
    assert hub.height.get("mask_polygon") == SQUARE


def test_another_map_clears_the_polygon(flat_map, tmp_path):
    hub = hub_for(flat_map)
    hub.session_controller.set("tool", "Raise")
    assert draw(hub, "height")
    hub.session.set_document("map", flat_map)              # the same map again keeps it
    assert hub.height.get("mask_polygon") == SQUARE
    (tmp_path / "other").mkdir()
    other = make_editable_map(tmp_path / "other", np.zeros((33, 33), dtype=np.int16))
    hub.session.set_document("map", other)
    assert hub.height.get("mask_polygon") == ()


# -- review -------------------------------------------------------------

def mask_corners_in_progress(hub):
    """Three height mask corners under the Plateau tool, not yet Entered."""
    hub.session_controller.set("tool", "Plateau")
    assert hub.height.mask_polygon_draw()
    for point in SQUARE[:3]:
        assert hub.shape.add_point(*point)
    assert hub.shape.tool() == MASK_POLYGON_TOOL


def test_mask_corners_are_never_a_plateau_polygon(flat_map):
    """Round heights and erosion ignore unfinished mask corners as their
    Plateau scope (the session tool stays Plateau while the mask is drawn)."""
    hub = hub_for(flat_map)
    mask_corners_in_progress(hub)
    assert hub.height.pending_plateau() is None
    assert not {c.value: c for c in hub.height.choices("round_scope")}["Plateau polygon"].enabled
    assert hub.generators._polygon("erosion") is None
    hub.shape.cancel(quiet=True)
    for point in SQUARE:                           # a real Plateau still counts
        hub.shape.add_point(*point)
    assert hub.height.pending_plateau() == SQUARE
    assert hub.generators._polygon("erosion") == SQUARE


@pytest.mark.parametrize("clear", ["command", "shift"])
def test_cleared_polygon_releases_its_map(tmp_path, request, clear):
    """Drawing a polygon must not keep its map alive: after Clear (or a
    transform that clears it) and another map, the old one is collectable."""
    import gc
    import weakref
    if clear == "shift":
        old, _raw = request.getfixturevalue("canvas_map")()
    else:
        old = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16))
    hub = hub_for(old)
    hub.session_controller.set("tool", "Raise")
    assert draw(hub, "height")
    if clear == "command":
        assert hub.height.mask_polygon_clear()
    else:
        assert hub.session_controller.shift(1, 0)
    assert hub.height.get("mask_polygon") == ()
    (tmp_path / "other").mkdir()
    other = make_editable_map(tmp_path / "other", np.zeros((17, 17), dtype=np.int16))
    hub.session.set_document("map", other)
    hub.configure_tools(other, kernel.known_passability_codes())     # as an open does
    ref = weakref.ref(old)
    del old
    gc.collect()
    assert ref() is None


# -- test gaps ---------------------------------------------------

def hand_plane(points, shape=(33, 33)):
    """A plane with True at hand-listed world vertices (x, y)."""
    plane = np.zeros(shape, dtype=bool)
    for x, y in points:
        plane[y // 20, x // 20] = True
    return plane


# An L: no grid vertex lies on an edge (10, 50 and 110 are off the 20-grid).
CONCAVE = ((10.0, 10.0), (110.0, 10.0), (110.0, 50.0), (50.0, 50.0), (50.0, 110.0), (10.0, 110.0))
CONCAVE_INSIDE = ({(x, y) for x in (20, 40, 60, 80, 100) for y in (20, 40)}
                  | {(x, y) for x in (20, 40) for y in (60, 80, 100)})
# A bow-tie lasso crossing itself at (60, 70): the diagonals are
# y = 10 + 1.2 (x - 10) and y = 130 - 1.2 (x - 10), worked by hand per column.
BOWTIE = ((10.0, 10.0), (110.0, 130.0), (110.0, 10.0), (10.0, 130.0))
BOWTIE_INSIDE = {(20, 40), (20, 60), (20, 80), (20, 100), (40, 60), (40, 80),
                 (80, 60), (80, 80), (100, 40), (100, 60), (100, 80), (100, 100)}


@pytest.mark.parametrize("polygon, cells", [(CONCAVE, CONCAVE_INSIDE), (BOWTIE, BOWTIE_INSIDE)],
                         ids=["concave", "self-intersecting"])
def test_polygon_against_hand_computed_cells(flat_map, polygon, cells):
    expected = hand_plane(cells)
    f = Filters(codes=None, skip_occupied=False, polygon=polygon)
    np.testing.assert_array_equal(masking.window_mask(flat_map, *ALL, f), expected)
    # Reversed winding gives the same cells.
    f = Filters(codes=None, skip_occupied=False, polygon=tuple(reversed(polygon)))
    np.testing.assert_array_equal(masking.window_mask(flat_map, *ALL, f), expected)


def test_polygon_smaller_than_a_cell_admits_nothing(flat_map):
    doc = flat_map
    doc.save()
    tiny = ((101.0, 101.0), (109.0, 101.0), (105.0, 109.0))
    f = Filters(codes=None, skip_occupied=False, polygon=tiny)
    assert not masking.window_mask(doc, *ALL, f).any()
    hub = hub_for(doc)
    hub.session_controller.set("tool", "Raise")
    assert draw(hub, "height", tiny)
    stroke(hub, "Raise", [(5, 5), (6, 5)], radius=100.0, strength=50.0)
    assert doc.history.labels == () and not doc.dirty


def test_map_of_another_size_clears_and_a_new_polygon_fits_it(flat_map, tmp_path):
    hub = hub_for(flat_map)
    hub.session_controller.set("tool", "Raise")
    assert draw(hub, "height")
    (tmp_path / "small").mkdir()
    small = make_editable_map(tmp_path / "small", np.zeros((17, 17), dtype=np.int16))
    hub.session.set_document("map", small)
    hub.configure_tools(small, kernel.known_passability_codes())
    assert hub.height.get("mask_polygon") == ()
    assert draw(hub, "height")
    plane = masking.polygon_plane(SQUARE, small.heights.shape)
    assert plane.shape == (17, 17)
    before = small.heights.copy()
    stroke(hub, "Raise", [(8, 8), (9, 8)], radius=400.0, strength=50.0)
    mask = inside(small)
    assert (small.heights[~mask] == before[~mask]).all() and (small.heights[mask] != before[mask]).any()


def test_polygon_masks_each_mirror_image_where_it_lands(ramp_map):
    """Under live mirror X the stamp at x = 200 and its image at x = 440
    each change only the part of them inside the polygon."""
    doc = ramp_map
    hub = hub_for(doc)
    hub.session_controller.set("mirror", "X")
    hub.session_controller.set("tool", "Raise")
    assert draw(hub, "height")
    before = doc.heights.copy()
    stroke(hub, "Raise", [(10, 12), (10, 13)], radius=120.0, strength=50.0)
    changed = doc.heights != before
    assert changed[:, :16][inside(doc)[:, :16]].any()
    assert changed[:, 17:][inside(doc)[:, 17:]].any()      # the image, where it overlaps the polygon
    assert not changed[~inside(doc)].any()


def test_grey_preview_marks_vertices_outside_the_polygon(flat_map):
    hub = hub_for(flat_map)
    hub.session_controller.set("tool", "Raise")
    hub.height.set("radius", 100.0)
    protect = hub.protect
    protect.hover(100.0, 100.0)
    assert protect.masked_points() == ()
    assert draw(hub, "height")
    protect.hover(100.0, 100.0)
    masked = set(protect.masked_points())
    rows, cols = np.nonzero(~inside(flat_map))
    outside = {(float(c * 20), float(r * 20)) for r, c in zip(rows, cols)}
    assert masked and masked <= outside
    assert (40.0, 40.0) in masked and (100.0, 100.0) not in masked and (120.0, 120.0) not in masked
