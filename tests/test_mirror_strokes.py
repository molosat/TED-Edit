"""Phase 7 verification criteria: live mirror (W4) for the brushes, Ramp and Plateau."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter, QPolygonF

from tededit import brushes, symmetry
from tededit.brushes import Brush
from tededit.d3d import overlays
from tededit.document import MapDocument
from tededit.overlay_style import HALF_RATIO, MODERN_STYLE
from tededit.terrain import CELL_SIZE
from tededit.ui.main_window import MainWindow
from tededit.ui.map_view import MapView
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, hub, make_editable_map,  # noqa: F401
                             selected_document)
from test_ui_shaping import shape_window, shell, click  # noqa: F401

HS = 25 / 512
BRUSH_TEST_RADII_WORLD = (80.0, 40.0)
BRUSH_MIRROR_OFFSET_CELLS = 22.0


class BrushBoundsPainter(QPainter):
    def __init__(self, image: QImage) -> None:
        super().__init__(image)
        self.stroke_rect: QRectF = QRectF()

    def drawPolyline(self, polygon: QPolygonF) -> None:
        radius_px: float = self.pen().widthF() * HALF_RATIO
        bounds: QRectF = polygon.boundingRect().adjusted(
            -radius_px, -radius_px, radius_px, radius_px
        )
        self.stroke_rect = self.stroke_rect.united(bounds)


@pytest.fixture
def slope_map(tmp_path):
    """Heights rising with x (33 x 33), so the two halves differ."""
    heights = np.tile(np.arange(33, dtype=np.int16) * 40, (33, 1))
    return make_editable_map(tmp_path, heights)


@pytest.fixture
def wide_map(tmp_path):
    return make_editable_map(tmp_path, np.zeros((17, 33), dtype=np.int16))


def hub_for(doc):
    from tededit import kernel
    from tededit.controllers import Controllers
    from tededit.controllers.base import Prompts
    from tededit.session import Session
    result = Controllers(Session(), prompts=Prompts())
    result.session.set_document("map", doc)
    result.configure_tools(doc, kernel.known_passability_codes())
    return result


def stroke(hub, tool, points, **settings):
    hub.session_controller.set("tool", tool)
    family = {"Paint texture": hub.texture, "Paint passability": hub.passability}.get(tool, hub.height)
    for name, value in settings.items():
        assert family.set(name, value), name
    hub.strokes.begin(*points[0])
    for point in points[1:]:
        hub.strokes.move(*point)
    hub.end_stroke()


def test_mirror_setting_offers_the_modes(hub):
    session = hub.session_controller
    assert session.get("mirror") == "Off"
    assert [c.value for c in session.choices("mirror")] == list(symmetry.MODES)
    assert session.set("mirror", "X") and session.mirror_mode() == "X"


def test_mirrored_window_combines_by_maximum():
    brush = Brush("circle", 50.0, 1.0, "smooth")
    rows, cols, w = brushes.mirrored_window(brush, (300.0, 100.0), 33, 17, "X")
    r0, c0, w0 = brushes.weights(brush, (300.0, 100.0), 33, 17)
    assert rows == r0 and cols.start == c0.start and cols.stop == 33 - c0.start
    full = np.zeros((17, 33), np.float32)
    full[r0, c0] = w0
    expected = np.maximum(full, full[:, ::-1])[rows, cols]
    assert np.array_equal(w, expected)
    assert brushes.mirrored_window(brush, (300.0, 100.0), 33, 17, "Off") == (r0, c0, pytest.approx(w0))


def test_raise_x_mirror_is_symmetric(hub, flat_map):
    hub.session_controller.set("mirror", "X")
    stroke(hub, "Raise", [(6, 9), (9, 13)], radius=60.0, strength=25.0)
    h = flat_map.heights
    assert h.any() and np.array_equal(h, h[:, ::-1])
    assert flat_map.history.labels == ("Raise",)


def test_axis_stamp_not_double_strength(hub, flat_map):
    stroke(hub, "Raise", [(16, 12)], radius=80.0, strength=25.0)
    plain = flat_map.heights.copy()
    hub.session_controller.undo()
    assert not flat_map.heights.any()
    hub.session_controller.set("mirror", "X")
    stroke(hub, "Raise", [(16, 12)], radius=80.0, strength=25.0)
    assert np.array_equal(flat_map.heights, plain)
    # Overlapping images near the axis combine by maximum, never adding.
    hub.session_controller.undo()
    stroke(hub, "Raise", [(15, 12)], radius=80.0, strength=25.0)
    single = np.zeros_like(plain, dtype=np.float64)
    r, c, w = brushes.weights(Brush("circle", 80.0, 25.0, "smooth"), (300.0, 240.0), 33, 33)
    single[r, c] = w
    combined = np.maximum(single, single[:, ::-1])
    assert np.array_equal(flat_map.heights, np.where(combined > 0, np.rint(combined * 25 / HS), 0).astype(np.int16))


def test_flatten_target_shared_by_images(app, slope_map):
    hub = hub_for(slope_map)
    before = slope_map.heights.copy()
    hub.session_controller.set("mirror", "X")
    stroke(hub, "Flatten", [(6, 10)], radius=60.0, strength=1.0, falloff="constant")
    after = slope_map.heights
    target = before[10, 6]
    # Both images take the press's height, read once.
    assert after[10, 6] == target and after[10, 26] == target
    assert after[10, 26] != before[10, 26]
    changed = after != before
    assert changed[:, :16].any() and changed[:, 17:].any()


def test_noise_pattern_mirrors(hub, flat_map):
    stroke(hub, "Noise", [(7, 10)], radius=60.0, strength=40.0, seed=7)
    plain = flat_map.heights.copy()
    hub.session_controller.undo()
    hub.session_controller.set("mirror", "X")
    stroke(hub, "Noise", [(7, 10)], radius=60.0, strength=40.0, seed=7)
    h = flat_map.heights
    assert np.array_equal(h, h[:, ::-1])
    # Under the brush the pattern is the unmirrored one.
    assert np.array_equal(h[:, :16], plain[:, :16]) and plain.any()
    # Overlapping images on the axis stay symmetric too.
    hub.session_controller.undo()
    stroke(hub, "Noise", [(15, 10)], radius=60.0, strength=40.0, seed=7)
    h = flat_map.heights
    assert h.any() and np.array_equal(h, h[:, ::-1])


def test_texture_and_passability_paint_mirror(hub, flat_map):
    hub.session_controller.set("mirror", "X")
    stroke(hub, "Paint texture", [(5, 8), (7, 9)], radius=40.0, slot=2)
    layers = flat_map.layers
    assert (layers == 2).any() and np.array_equal(layers, layers[:, ::-1])
    hub.session_controller.set("mirror", "Y")
    stroke(hub, "Paint passability", [(10, 4)], radius=40.0, code=256)
    codes = flat_map.passability
    assert (codes == 256).any() and np.array_equal(codes, codes[::-1, :])
    assert flat_map.history.labels == ("Paint texture", "Paint passability")


def test_ramp_and_plateau_mirror_in_one_entry(hub, flat_map):
    session, shape = hub.session_controller, hub.shape
    session.set("mirror", "X")
    session.set("tool", "Ramp")
    shape.set("ramp_ends", "Typed"); shape.set("ramp_h0", 0.0); shape.set("ramp_h1", 30.0)
    shape.add_point(60.0, 200.0); shape.add_point(220.0, 200.0)
    preview = shape.preview()
    assert len(preview.images) == 1
    assert preview.images[0][0] == pytest.approx((580.0, preview.outline[0][1]))
    assert shape.apply()
    h = flat_map.heights
    assert h.any() and np.array_equal(h, h[:, ::-1])
    session.set("mirror", "Y")
    session.set("tool", "Plateau")
    shape.set("plateau_target_mode", "Typed"); shape.set("plateau_target", 20.0)
    for corner in ((100.0, 60.0), (200.0, 60.0), (200.0, 140.0), (100.0, 140.0)):
        shape.add_point(*corner)
    assert len(shape.preview().images) == 1
    assert shape.apply()
    assert flat_map.history.labels == ("Ramp", "Plateau")
    plateau = flat_map.heights.copy()
    assert np.array_equal(plateau[3:8, 5:11], plateau[::-1][3:8, 5:11])
    assert plateau[5, 7] == plateau[27, 7] == round(20 / HS)
    hub.session_controller.undo()
    assert np.array_equal(flat_map.heights, h)
    hub.session_controller.undo()
    assert not flat_map.heights.any()


def test_mirrored_ramp_warn_judges_every_image_on_its_own_terrain(tmp_path):
    """Review fix: on asymmetric terrain (flat left, rough right) the Warn
    marks are the vertices Apply really leaves Steep under every image, not
    the original ramp's marks mirrored."""
    from tededit import shaping, slope_rule
    rng = np.random.default_rng(7)
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[:, 17:] = rng.integers(-3000, 3000, (33, 16)).astype(np.int16)
    doc = make_editable_map(tmp_path, heights)
    hub = hub_for(doc)
    session, shape = hub.session_controller, hub.shape
    session.set("mirror", "X")
    session.set("tool", "Ramp")
    shape.set("keep_walkable", "Warn")
    shape.set("ramp_ends", "Typed"); shape.set("ramp_h0", 0.0); shape.set("ramp_h1", 4.0)
    shape.add_point(60.0, 200.0); shape.add_point(220.0, 200.0)
    marked = {(round(x), round(y)) for x, y in shape.preview().steep}
    spec = shape._spec
    combined = shaping.combine(shaping.mirror_windows(shaping.ramp_window(spec, doc.heights.shape), "X",
                                                      doc.heights.shape))
    assert shape.apply()
    steep = slope_rule.steep_mask(doc.heights, combined.rows, combined.cols) & (combined.weight > 0)
    rows, cols = np.nonzero(steep)
    actual = {((combined.cols.start + c) * 20, (combined.rows.start + r) * 20) for r, c in zip(rows, cols)}
    assert any(x > 320 for x, _y in actual)
    assert marked == actual


def test_mirror_overlay_kept_through_a_colour_preview(hub, flat_map, monkeypatch):
    """A live colour preview (a new settings_revision tuple per access)
    changes no bounds: the overlay is kept without reading them again."""
    session = hub.session_controller
    flat_map.colour_overrides = {"sun.diffuse": (1.0, 0.5, 0.25)}
    session.set("mirror", "X")
    first = session.mirror_overlay()
    reads = []
    original = MapDocument.playable_bounds
    monkeypatch.setattr(MapDocument, "playable_bounds", lambda self: reads.append(1) or original(self))
    flat_map.colour_overrides = {"sun.diffuse": (1.0, 0.5, 0.2)}
    for _ in range(3):
        assert session.mirror_overlay() is first
    assert reads == []


@pytest.mark.parametrize("spanning", [False, True])
def test_texture_fill_floods_every_mirrored_image(tmp_path, spanning):
    """Review fix: Fill floods from each mirrored image of the click as one
    operation (one undo entry, one notification). Two symmetric islands
    both change; an image inside the clicked region changes nothing more."""
    layers = np.zeros((33, 33), dtype=np.int64)
    if spanning:
        layers[10:15, 12:21] = 1             # one island across the X axis
    else:
        layers[10:15, 4:9] = 1               # two islands, mirrored across x = 320
        layers[10:15, 24:29] = 1
    doc = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16), layers=layers)
    hub = hub_for(doc)
    hub.session_controller.set("mirror", "X")
    hub.session_controller.set("tool", "Paint texture")
    calls = []
    doc.callbacks.append(lambda d: calls.append(d))
    assert hub.texture.set("slot", 2)
    changed = hub.texture.fill(13 if spanning else 5, 12)
    expected = layers == 1
    assert changed == int(expected.sum())
    assert np.array_equal(doc.layers == 2, expected)
    assert doc.history.labels == ("Fill texture",) and len(calls) == 1
    doc.undo()
    assert np.array_equal(doc.layers, layers)


def test_mirrored_shape_updates_passability_per_image_only(hub, flat_map):
    """Update passability resets each image's own window, never the band
    between images."""
    flat_map._apply_plane("passability", slice(10, 12), slice(14, 19),
                          np.full((2, 5), 2, np.uint16), label="Paint passability")
    session, shape = hub.session_controller, hub.shape
    session.set("mirror", "X")
    session.set("tool", "Ramp")
    shape.set("update_passability", True)
    shape.set("ramp_ends", "Typed"); shape.set("ramp_h0", 0.0); shape.set("ramp_h1", 10.0)
    shape.add_point(40.0, 200.0); shape.add_point(120.0, 200.0)
    assert shape.apply()
    # The Steep codes painted between the two ramps are kept.
    assert (flat_map.passability[10:12, 14:19] == 2).all()


def test_4way_and_180(hub, flat_map):
    hub.session_controller.set("mirror", "4-way")
    stroke(hub, "Raise", [(5, 7), (8, 9)], radius=50.0, strength=20.0)
    h = flat_map.heights
    assert h.any() and np.array_equal(h, h[:, ::-1]) and np.array_equal(h, h[::-1, :])
    hub.session_controller.undo()
    hub.session_controller.set("mirror", "180°")
    stroke(hub, "Raise", [(5, 7), (8, 9)], radius=50.0, strength=20.0)
    h = flat_map.heights
    assert h.any() and np.array_equal(h, h[::-1, ::-1]) and not np.array_equal(h, h[:, ::-1])


def test_diagonal_mirror_on_a_square_map(hub, flat_map):
    assert hub.session_controller.set("mirror", "Diagonal")
    stroke(hub, "Raise", [(5, 20), (8, 24)], radius=50.0, strength=20.0)
    h = flat_map.heights
    assert h.any() and np.array_equal(h, h.T)


def test_diagonal_disabled_on_rectangular_map_with_reason(app, wide_map, flat_map):
    from tededit import kernel
    hub = hub_for(flat_map)
    session = hub.session_controller
    assert session.set("mirror", "Diagonal")
    hub.session.set_document("map", wide_map)
    hub.configure_tools(wide_map, kernel.known_passability_codes())
    diagonal = next(c for c in session.choices("mirror") if c.value == "Diagonal")
    assert not diagonal.enabled and diagonal.reason == "Diagonal mirror needs a square map"
    # The square map's Diagonal does not carry over.
    assert session.get("mirror") == "Off"
    assert not session.set("mirror", "Diagonal") and session.get("mirror") == "Off"
    assert all(c.enabled for c in session.choices("mirror") if c.value != "Diagonal")


def test_mirrored_stamp_budget(hub, flat_map, monkeypatch):
    """One plane write per stamp, whatever the images (the union window)."""
    calls = []
    original = MapDocument._apply_plane

    def counted(self, name, *args, **kwargs):
        calls.append(name)
        return original(self, name, *args, **kwargs)
    monkeypatch.setattr(MapDocument, "_apply_plane", counted)
    stroke(hub, "Raise", [(5, 7), (10, 7)], radius=40.0, strength=20.0)
    plain = len(calls)
    hub.session_controller.undo()
    calls.clear()
    hub.session_controller.set("mirror", "4-way")
    stroke(hub, "Raise", [(5, 7), (10, 7)], radius=40.0, strength=20.0)
    assert len(calls) == plain and set(calls) == {"heights"}


def test_axis_and_image_outlines_in_2d_and_3d(
    shape_window: MainWindow, flat_map: MapDocument
) -> None:
    window = shape_window
    hub = window.controllers
    hub.session_controller.set("tool", "Raise")
    assert window.view._feature_overlays.mirror is None
    hub.session_controller.set("mirror", "X")
    for view in (window.view, window.terrain_view):
        mirror = view._feature_overlays.mirror
        assert mirror is not None and mirror.mode == "X"
        assert mirror.axes == (((320.0, 0.0), (320.0, 640.0)),)
    rows = overlays.feature_overlay_lines(window.terrain_view._feature_overlays,
                                          window.terrain_view._heightfield_geometry())
    assert len(rows) and np.allclose(rows[:, 0], 320.0)
    # The brush outline is drawn at every image.
    paths = window.terrain_view._brush_paths((100.0, 200.0, 0.0))
    xs = np.concatenate([p[:, 0] for p in paths])
    assert xs.min() < 200 and xs.max() > 440
    # Review fix: resizing the brush with the pointer still keeps the images.
    view: MapView = window.view
    view._cursor_point = view.grid_to_scene(5, 10)
    view._bounds_shown = None
    for radius_world in BRUSH_TEST_RADII_WORLD:
        view.set_brush(Brush("circle", radius_world))
        diameter_px: float = radius_world / (CELL_SIZE * HALF_RATIO)
        if view._overlay_style == "modern":
            # Use an identity transform: a scene cell spans one logical pixel.
            image: QImage = QImage(1, 1, QImage.Format.Format_ARGB32)
            painter: BrushBoundsPainter = BrushBoundsPainter(image)
            try:
                view._paint_ground_guides(painter)
            finally:
                painter.end()
            rect: QRectF = painter.stroke_rect
            diameter_px += MODERN_STYLE.line_px + (
                MODERN_STYLE.outline_px + MODERN_STYLE.feather_px
            ) / HALF_RATIO
        else:
            rect = view._outline.path().boundingRect()
        assert (rect.width(), rect.height()) == pytest.approx(
            (BRUSH_MIRROR_OFFSET_CELLS + diameter_px, diameter_px)
        )
    hub.session_controller.set("mirror", "Off")
    assert window.view._feature_overlays.mirror is None
    assert window.terrain_view._feature_overlays.mirror is None


def test_map_switch_moves_the_mirror_axis(shape_window, flat_map, tmp_path, app):
    """Review fix: switching to a wider map with Mirror still valid moves the
    axis in both views to the new map's centre (the overlay was built from
    the previous map before the session was configured)."""
    window = shape_window
    window.controllers.session_controller.set("mirror", "X")
    assert window.view._feature_overlays.mirror.axes[0][0][0] == 320.0
    (tmp_path / "wide").mkdir()
    wide = make_editable_map(tmp_path / "wide", np.zeros((33, 65), dtype=np.int16))
    window.show_document(wide)
    app.processEvents()
    assert window.controllers.session_controller.get("mirror") == "X"
    for view in (window.view, window.terrain_view):
        mirror = view._feature_overlays.mirror
        assert mirror is not None and mirror.axes == (((640.0, 0.0), (640.0, 640.0)),), view


def test_asymmetric_bounds_draw_their_own_centre(shape_window, flat_map, monkeypatch):
    window = shape_window
    monkeypatch.setattr(MapDocument, "playable_bounds", lambda self: ((100.0, 20.0), (620.0, 620.0)))
    window.controllers.session_controller.set("mirror", "X")
    mirror = window.view._feature_overlays.mirror
    assert mirror.bounds_axes == (((360.0, 20.0), (360.0, 620.0)),)


def test_mirror_choice_reachable_in_both_shells(shape_window, flat_map):
    window = shape_window
    window.controllers.session_controller.set("tool", "Raise")
    assert "session.mirror" in window.shell.reachable()
    if window.shell.name == "legacy":
        combo = window.tools_dock.mirror
        assert [combo.itemData(i) for i in range(combo.count())] == list(symmetry.MODES)
        combo.setCurrentIndex(combo.findData("Y"))
    else:
        bar = window.shell.context_bar
        assert "session.mirror" in bar.controls
        control = bar.controls["session.mirror"]
        assert [c.value for c in control.choice_items()] == list(symmetry.MODES)
        control.combo.activated.emit(control.combo.findData("Y"))
    assert window.controllers.session_controller.get("mirror") == "Y"


def test_gl_capture_leaves_out_the_mirror_axes_and_images(app, hub, flat_map, monkeypatch):
    """The axes and the mirrored brush outline are editing overlays: drawn in
    the live GL frame, never in a cinematic capture. (The Direct3D capture
    drops every overlay draw: test_ui_d3d.py::test_native_view_places_the_overlays_and_follows_the_tool.)"""
    from test_terrain3d_editing import adapter, recorded_frame  # noqa: F401
    from tededit.d3d.camera import EditorCamera
    from tededit.ui.terrain3d import Terrain3DView
    view = Terrain3DView()
    view.resize(800, 600)
    view.set_model(flat_map.to_model()); view.set_document(flat_map)
    view.input.bind_controllers(hub); hub.camera.attach_surface(view)
    view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
    try:
        hub.session_controller.set("tool", "Raise")
        view.set_tool("Raise"); view.set_brush(hub.brush_for("Raise"))
        hub.session_controller.set("mirror", "X")
        assert view._feature_overlays.mirror is not None
        view.set_hover((5, 10))
        assert len(view._outline) >= 2
        live = recorded_frame(view, monkeypatch, capture=False)
        assert any(name == "glDrawArrays" for name, _ in live)
        captured = recorded_frame(view, monkeypatch, capture=True)
        assert not any(name == "glDrawArrays" for name, _ in captured)
    finally:
        hub.camera.attach_surface(None)
        view.cleanup(); view.deleteLater(); app.processEvents()
