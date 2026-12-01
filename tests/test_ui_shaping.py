"""Ramp and Plateau in both shells (W1): real events through the 2D and 3D routers."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest

from tededit import kernel
from tededit.controllers.session_controller import SHAPE_UNAVAILABLE
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, read_only_map, bumpy_map,  # noqa: F401
                             seated_map, make_editable_map, event_pixel, TerrainPickingD3DView,
                             selected_document)
from test_objects import object_map  # noqa: F401
from test_ui_interface_switch import switch
from test_viewport_input import mouse_move

from tededit import shaping
from tededit.ui.classic.pane import ClassicPage, ToolPane
from tededit.ui.main_window import MainWindow
from PySide6.QtWidgets import QApplication
from tededit.d3d import overlays

HS = 25 / 512


@pytest.fixture
def cliff_map(tmp_path):
    """Ground 0 for x < 320, a 60-unit plateau from x = 320 on (33 x 33)."""
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[:, 16:] = round(60 / HS)
    return make_editable_map(tmp_path, heights)


@pytest.fixture
def high_spot_map(tmp_path):
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[24:29, 24:29] = round(50 / HS)
    return make_editable_map(tmp_path, heights)


def document_for(request):
    for name in ("cliff_map", "high_spot_map", "high_west_map"):
        if name in request.fixturenames:
            return request.getfixturevalue(name)
    return selected_document(request)


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


@pytest.fixture
def shape_window(request, make_window, monkeypatch, app, shell):
    """Real CPU camera and picking in the 3D view (only GPU work replaced)."""
    from tededit.ui import d3d_view, main_window
    from test_d3d_view_lifecycle import FakeRenderer
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    window.show_document(document_for(request))
    window.view_host.show_workspace("3d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    assert window.terrain_view is not None, window.renderer_failure
    window.terrain_view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
    yield window
    window._retire_terrain_input()
    if window.terrain_view is not None:
        window.terrain_view.cleanup()


def ground(window, x, y):
    from tededit.terrain import sample_height
    doc = window.document
    return float(sample_height(doc.heights, x, y)) * doc.height_scale


def pixel(window, x, y):
    view = window.terrain_view
    return event_pixel(view, (x, y, ground(window, x, y)))


def click(window, x, y, mods=Qt.NoModifier):
    QTest.mouseClick(window.terrain_view, Qt.LeftButton, mods, pixel(window, x, y))


def key(window, code):
    QTest.keyClick(window.terrain_view, code)


def use(window, tool):
    assert window.controllers.session_controller.set("tool", tool)
    assert window.terrain_view.input.effective_tool == tool


def statuses(window):
    found = []
    window.controllers.shape.status.connect(lambda level, text: found.append((level, text)))
    return found


def unchanged(doc, before):
    return doc.heights.tobytes() == before and doc.history.labels == () and not doc.dirty


def test_ramp_two_clicks_preview_then_enter_commits(shape_window, flat_map):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    use(window, "Ramp")
    before = doc.heights.tobytes()
    click(window, 200, 320)
    assert len(shape.preview().handles) == 1 and not shape.preview().outline
    click(window, 500, 320)
    preview = shape.preview()
    assert preview is not None and len(preview.handles) == 2 and len(preview.outline) == 5
    assert window.terrain_view._feature_overlays.shape == preview
    assert unchanged(doc, before)
    shape.set("ramp_ends", "Typed")
    shape.set("ramp_h1", 40.0)
    (sx, _), (ex, _) = shape._spec.start, shape._spec.end
    key(window, Qt.Key_Return)
    assert doc.history.labels == ("Ramp",) and doc.dirty
    # The picked ends land within a pixel of x = 200 and 500 (the window's
    # size moves them), so the oracle is the linear profile between the
    # picked ends, at vertices inside them.
    row = doc.heights[16].astype(float) * HS
    for ix in (12, 18, 24):
        assert row[ix] == pytest.approx(40.0 * (ix * 20 - sx) / (ex - sx), abs=0.5), ix
    assert row[12] < row[18] < row[24]
    assert shape.preview() is None and window.terrain_view._feature_overlays.shape is None
    assert not shape.pending()


def test_plateau_corners_backspace_and_double_click(shape_window, flat_map):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    use(window, "Plateau")
    shape.set("plateau_target_mode", "Typed")
    shape.set("plateau_target", 30.0)
    for x, y in ((200, 200), (440, 200), (440, 440), (300, 300)):
        click(window, x, y)
    assert len(shape.points) == 4
    key(window, Qt.Key_Backspace)
    assert len(shape.points) == 3 and doc.history.labels == ()
    click(window, 200, 440)
    QTest.mouseDClick(window.terrain_view, Qt.LeftButton, Qt.NoModifier, pixel(window, 200, 440))
    assert doc.history.labels == ("Plateau",)
    assert doc.heights[16, 16] * HS == pytest.approx(30.0, abs=HS)
    assert doc.heights[0, 0] == 0 and not shape.pending()


def test_plateau_shift_drag_lasso(shape_window, flat_map):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    view = window.terrain_view
    use(window, "Plateau")
    shape.set("plateau_target_mode", "Typed")
    shape.set("plateau_target", 20.0)
    start = pixel(window, 200, 200)
    QTest.mousePress(view, Qt.LeftButton, Qt.ShiftModifier, start)
    for x, y in ((440, 200), (440, 440), (200, 440), (200, 210)):
        point = pixel(window, x, y)
        view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton, Qt.ShiftModifier))
    QTest.mouseRelease(view, Qt.LeftButton, Qt.ShiftModifier, pixel(window, 200, 210))
    assert len(shape.points) > 60 and not shape.lasso
    assert doc.history.labels == ()
    key(window, Qt.Key_Enter)
    assert doc.history.labels == ("Plateau",)
    assert doc.heights[16, 16] * HS == pytest.approx(20.0, abs=HS)


@pytest.mark.parametrize("shell", ["legacy"])
def test_plateau_ctrl_click_picks_target(shape_window, high_spot_map):
    window, doc, shape = shape_window, high_spot_map, shape_window.controllers.shape
    use(window, "Plateau")
    click(window, 520, 520, Qt.ControlModifier)
    assert shape.picked == pytest.approx(50.0, abs=0.01) and not shape.points
    for x, y in ((100, 100), (300, 100), (300, 300), (100, 300)):
        click(window, x, y)
    key(window, Qt.Key_Return)
    assert doc.heights[10, 10] * HS == pytest.approx(50.0, abs=HS)
    assert doc.history.labels == ("Plateau",)


def test_plateau_tiers_snap_the_target(shape_window, high_spot_map):
    window, doc, shape = shape_window, high_spot_map, shape_window.controllers.shape
    use(window, "Plateau")
    shape.set("plateau_tiers", 40.0)
    click(window, 520, 520, Qt.ControlModifier)
    assert shape.plateau_target() == 40.0


def test_esc_cancels_without_entry_or_dirty(shape_window, flat_map):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    before = doc.heights.tobytes()
    for tool, points in (("Ramp", ((200, 320), (500, 320))), ("Plateau", ((200, 200), (400, 200), (400, 400)))):
        use(window, tool)
        for x, y in points:
            click(window, x, y)
        assert shape.preview() is not None
        key(window, Qt.Key_Escape)
        assert shape.preview() is None and not shape.pending()
        assert window.terrain_view._feature_overlays.shape is None
        assert unchanged(doc, before)
    # Without a pending shape Esc falls through (nothing to consume).
    escape = QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    assert not window.terrain_view.input.gesture_key(escape)


def test_degenerate_apply_refused_with_status(shape_window, flat_map):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    found = statuses(window)
    before = doc.heights.tobytes()
    use(window, "Ramp")
    click(window, 300, 300)
    click(window, 300, 300)
    key(window, Qt.Key_Return)
    assert any(level == "warning" and "Ramp not applied" in text for level, text in found)
    assert unchanged(doc, before) and shape.pending()
    shape.set("ramp_ends", "Typed")
    use(window, "Plateau")
    found.clear()
    click(window, 200, 200)
    click(window, 400, 200)
    window.controllers.registry.run("shape.apply")
    assert any(level == "warning" and "three distinct corners" in text for level, text in found)
    assert unchanged(doc, before)


def test_tool_switch_mid_gesture_cancels(shape_window, flat_map, app):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    view = window.terrain_view
    before = doc.heights.tobytes()
    use(window, "Ramp")
    click(window, 200, 320)
    click(window, 500, 320)
    use(window, "Raise")
    assert shape.preview() is None and view._feature_overlays.shape is None and not shape.pending()
    # Mid handle drag, then mid lasso.
    use(window, "Ramp")
    click(window, 200, 320)
    click(window, 500, 320)
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 500, 320))
    assert shape.dragging == 1
    point = pixel(window, 560, 320)
    view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton))
    use(window, "Plateau")
    assert shape.dragging is None and not shape.pending() and view._feature_overlays.shape is None
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, point)
    QTest.mousePress(view, Qt.LeftButton, Qt.ShiftModifier, pixel(window, 200, 200))
    point = pixel(window, 400, 300)
    view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton, Qt.ShiftModifier))
    assert shape.lasso
    use(window, "Select")
    assert not shape.lasso and not shape.pending()
    QTest.mouseRelease(view, Qt.LeftButton, Qt.ShiftModifier, point)
    # A map replacement and a shell switch cancel too.
    use(window, "Plateau")
    click(window, 200, 200)
    window.show_document(doc)
    app.processEvents()
    assert not shape.pending() and shape.preview() is None
    use(window, "Plateau")
    click(window, 200, 200)
    other = "legacy" if window.shell.name == "modern" else "modern"
    assert switch(window, app, other) == (True, "")
    assert not shape.pending() and shape.preview() is None
    assert unchanged(doc, before)


def test_handle_drag_moves_a_ramp_end(shape_window, flat_map):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    view = window.terrain_view
    use(window, "Ramp")
    click(window, 200, 320)
    click(window, 500, 320)
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 500, 320))
    point = pixel(window, 560, 320)
    view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton))
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, point)
    assert len(shape.points) == 2 and shape.points[1][0] == pytest.approx(560, abs=3)
    assert shape.dragging is None and doc.history.labels == ()


@pytest.mark.parametrize("shell", ["legacy"])
def test_read_only_and_space_maps_disable_shape_tools_with_reason(make_window, read_only_map, app, shell):
    from test_ui_shells import FakeTerrainView  # noqa: F401  (make_window's 3D view)
    window = make_window()
    for doc in (read_only_map, MapDocument.from_bytes(object_map_space())):
        window.show_document(doc)
        app.processEvents()
        session = window.controllers.session_controller
        for tool in ("Ramp", "Plateau"):
            choice = next(c for c in session.choices("tool") if c.value == tool)
            assert not choice.enabled and choice.reason == SHAPE_UNAVAILABLE
            assert not session.set("tool", tool)
            button = window.tools_dock.buttons[tool]
            assert not button.isEnabled() and button.toolTip() == SHAPE_UNAVAILABLE
        assert window.controllers.registry.state("shape.apply").enabled is False


def object_map_space():
    from editing_helpers import object_map
    return object_map("space").preview_bytes


def test_keep_walkable_tooltip_carries_e1():
    """In-game sessions 1 to 3 (2026-11-02 and 2026-11-03): infantry, hover
    and tracked tanks and walkers climbed Clear ramps up to 60 degrees and
    not a Steep one; infantry speed stays THEORY."""
    from tededit.controllers.shaping import ShapeController
    setting = next(s for s in ShapeController.SETTINGS if s.name == "keep_walkable")
    assert setting.tooltip == ("Mark or avoid vertices Steep by the editor's Reset slope rule. In game infantry, "
                               "hover tanks (T2-B), tracked tanks (MPTL) and walkers (AT-ST) climbed Clear ramps up "
                               "to 60 degrees and none climbed a Steep one (OBSERVED, E1, FoC land), and the tanks "
                               "kept their flat speed on the slope; infantry speed is untested (THEORY)")


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_keep_walkable_warn_marks_steep_vertices(shape_window, cliff_map):
    window, doc, shape = shape_window, cliff_map, shape_window.controllers.shape
    found = statuses(window)
    use(window, "Ramp")
    shape.set("keep_walkable", "Warn")
    click(window, 240, 320)
    click(window, 400, 320)
    assert shape.preview().steep
    assert any("editor's Reset slope rule" in text for _level, text in found)
    assert doc.history.labels == ()
    found.clear()
    shape.set("keep_walkable", "Lengthen")
    spec = shape._spec
    assert spec.start[0] < shape.points[0][0] - 19 and spec.end == shape.points[1]
    assert any("lengthened" in text and "editor's Reset slope rule" in text for _level, text in found)


@pytest.mark.parametrize("shell", ["legacy"])
def test_lengthened_handle_is_picked_and_dragged_where_drawn(shape_window, cliff_map):
    window, doc, shape = shape_window, cliff_map, shape_window.controllers.shape
    view = window.terrain_view
    use(window, "Ramp")
    shape.set("keep_walkable", "Lengthen")
    click(window, 240, 320)
    click(window, 400, 320)
    shown = shape.preview().handles
    assert shown[0][0] < 240 - 19 and shape.handle_points() == shown
    # The drawn (unlengthened) start is not a handle any more.
    old = pixel(window, 240, 320)
    view.input.move(mouse_move(old.x(), old.y(), Qt.NoButton))
    assert shape.hover_handle is None
    start = pixel(window, *shown[0])
    view.input.move(mouse_move(start.x(), start.y(), Qt.NoButton))
    assert shape.hover_handle == 0
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, start)
    assert shape.dragging == 0
    point = pixel(window, shown[0][0], 360)
    view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton))
    # Dragging moves the displayed end, not the drawn one.
    assert shape.preview().handles[0] == pytest.approx((shown[0][0], 360), abs=3)
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, point)
    assert shape.dragging is None and doc.history.labels == ()
    assert shape.points[0] == pytest.approx((shown[0][0], 360), abs=3)


@pytest.mark.parametrize("shell", ["modern"])
def test_ramp_release_repicks_the_lengthened_handle(shape_window: MainWindow, cliff_map: MapDocument) -> None:
    window: MainWindow = shape_window
    shape = window.controllers.shape
    use(window, "Ramp")
    shape.set("keep_walkable", "Lengthen")
    click(window, 240, 320)
    click(window, 400, 320)
    window.view_host.show_workspace("2d")
    QApplication.processEvents()
    view = window.view
    start = shape.handle_points()[0]
    target = (240, 320)
    send_2d(view, QEvent.Type.MouseMove, *start, Qt.NoButton, Qt.NoButton)
    assert shape.hover_handle == 0
    send_2d(view, QEvent.Type.MouseButtonPress, *start, Qt.LeftButton, Qt.LeftButton)
    send_2d(view, QEvent.Type.MouseMove, *target, Qt.NoButton, Qt.LeftButton)
    assert shape.dragging == 0
    send_2d(view, QEvent.Type.MouseButtonRelease, *target, Qt.LeftButton, Qt.NoButton)
    assert shape.dragging is None
    assert shape.handle_points()[0][0] < target[0] - 19
    assert shape.hover_handle is None
    assert view._feature_overlays.shape_active_index is None
    assert cliff_map.history.labels == ()


@pytest.mark.parametrize("shell", ["legacy"])
@pytest.mark.parametrize("tool", ["Ramp", "Plateau"])
def test_3d_predicted_surface_until_apply_or_cancel(shape_window, bumpy_map, tool):
    window, doc, shape = shape_window, bumpy_map, shape_window.controllers.shape
    view = window.terrain_view
    use(window, tool)
    corners = ((200, 200), (440, 200), (440, 440)) if tool == "Plateau" else ((200, 320), (460, 330))
    for end in (False, True):
        for x, y in corners:
            click(window, x, y)
        surface = view._feature_overlays.shape.surface
        assert surface is not None and shape.preview().surface is surface
        # Oracle: the window and blend computed here from the pending spec.
        spec = shape._spec
        if tool == "Ramp":
            win = shaping.ramp_window(spec, doc.heights.shape)
            new, _ = shaping.blend(doc.heights[win.rows, win.cols], win, doc.height_scale)
        else:
            win = shaping.plateau_window(spec, doc.heights.shape)
            new, _ = shaping.blend(doc.heights[win.rows, win.cols], win, doc.height_scale, "both")
        vertices, _ = overlays.shape_surface_mesh(surface)
        assert len(vertices)
        for x, y, z in vertices[:, :3]:
            iy, ix = int(round(y / 20)), int(round(x / 20))
            assert z - overlays.ZONE_LIFT == pytest.approx(
                float(new[iy - win.rows.start, ix - win.cols.start]) * doc.height_scale, abs=1e-3)
        # An unrelated setting keeps the same surface (no rebuild).
        shape.set("update_passability", not shape.get("update_passability"))
        assert shape.preview().surface is surface
        if end:
            assert shape.apply()
        else:
            key(window, Qt.Key_Escape)
        assert shape.preview() is None and view._feature_overlays.shape is None


def test_update_passability_equals_kernel_reset_in_area(shape_window, flat_map, tmp_path):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    use(window, "Ramp")
    shape.set("update_passability", True)
    shape.set("ramp_ends", "Typed")
    shape.set("ramp_h1", 100.0)
    click(window, 200, 320)
    click(window, 400, 320)
    key(window, Qt.Key_Return)
    assert doc.history.labels == ("Ramp",)
    changed = doc.passability != 1
    assert changed.any()
    path = tmp_path / "saved.ted"
    assert doc.save(path).written
    reset = kernel.import_kernel_module("ted_passreset").reset_passability(path.read_bytes())
    expected = MapDocument.from_bytes(reset).passability
    rows, cols = slice(8, 25), slice(8, 23)   # the ramp's area, grown by a vertex
    np.testing.assert_array_equal(doc.passability[rows, cols], expected[rows, cols])
    # Outside the area the codes are untouched (still all Clear, borders too).
    assert (doc.passability[:, :6] == 1).all()


@pytest.mark.parametrize("shell", ["legacy"])
def test_legacy_buttons_and_modern_operations_list_ramp_and_plateau(
    shape_window: MainWindow, flat_map: MapDocument, app: QApplication,
) -> None:
    window = shape_window
    names = list(window.tools_dock.buttons)
    # Phase 8 adds Terrace after Noise, Protect after Plateau and Path after Protect (an order change, A9).
    assert names[names.index("Ramp"):names.index("Ramp") + 4] == ["Ramp", "Plateau", "Protect", "Path"]
    window.tools_dock.buttons["Ramp"].click()
    pane: ToolPane = window.shell.tool_pane
    page: ClassicPage = pane.pages["height"]
    assert window.controllers.tool() == "Ramp" and page.groups["Ramp"].isVisibleTo(window)
    assert pane.current_page_id == "height" and page.controls["shape.ramp_width"][0].isVisibleTo(window)
    # This assertion compares controls from both operation groups, including the unvisited one.
    page.ensure_group_built("Plateau")
    assert not page.controls["shape.plateau_mode"][0].isVisibleTo(window)
    assert {"shape.apply", "shape.cancel", "shape.ramp_width", "shape.update_passability"} <= window.shell.reachable()
    window.tools_dock.buttons["Raise"].click()
    assert not page.groups["Ramp"].isVisibleTo(window)
    assert not page.groups["Plateau"].isVisibleTo(window)
    assert switch(window, app, "modern") == (True, "")
    shell = window.shell
    hub = window.controllers
    operations = [c.value for c in hub.height.choices("operation")]
    assert operations[-4:] == ["Ramp", "Plateau", "Protect", "Path"]
    assert hub.height.set("operation", "Plateau") and hub.tool() == "Plateau"
    assert shell.entry == "Height" and shell.context_bar.controller_id == "shape"
    assert {"height.operation", "shape.plateau_mode"} <= set(shell.context_bar.controls)
    assert shell.right_panel.controller_id == "shape"
    assert {"shape.apply", "shape.cancel", "shape.plateau_border"} <= shell.reachable()
    assert hub.height.set("operation", "Raise") and shell.context_bar.controller_id == "height"


@pytest.mark.parametrize("shell", ["legacy"])
def send_2d(view, kind, x, y, button, buttons):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    pos = QPointF(view.mapFromScene(view.grid_to_scene(x / 20, y / 20)))
    QApplication.sendEvent(view.viewport(), QMouseEvent(kind, pos, view.viewport().mapToGlobal(pos),
                                                        button, buttons, Qt.NoModifier))


@pytest.mark.parametrize("shell", ["legacy"])
@pytest.mark.parametrize("surface", ["2d", "3d"])
def test_handle_drag_past_the_map_edge_keeps_going(shape_window, flat_map, app, surface):
    """The flat map ends at x = 640: a dragged end follows the cursor past it
    and the applied ramp is clipped to the grid."""
    from PySide6.QtCore import QEvent
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    use(window, "Ramp")
    shape.set("ramp_ends", "Typed")
    shape.set("ramp_h1", 30.0)
    if surface == "2d":
        window.view_host.show_workspace("2d")
        app.processEvents()
        view = window.view
        for x in (200, 500):
            send_2d(view, QEvent.MouseButtonPress, x, 320, Qt.LeftButton, Qt.LeftButton)
            send_2d(view, QEvent.MouseButtonRelease, x, 320, Qt.LeftButton, Qt.NoButton)
        send_2d(view, QEvent.MouseMove, 500, 320, Qt.NoButton, Qt.NoButton)
        assert shape.hover_handle == 1
        send_2d(view, QEvent.MouseButtonPress, 500, 320, Qt.LeftButton, Qt.LeftButton)
        for x in (600, 700, 760):
            send_2d(view, QEvent.MouseMove, x, 320, Qt.NoButton, Qt.LeftButton)
            assert shape.points[1][0] == pytest.approx(x, abs=1)
        send_2d(view, QEvent.MouseButtonRelease, 760, 320, Qt.LeftButton, Qt.NoButton)
    else:
        view = window.terrain_view
        click(window, 200, 320)
        click(window, 500, 320)
        end = pixel(window, 500, 320)
        view.input.move(mouse_move(end.x(), end.y(), Qt.NoButton))
        assert shape.hover_handle == 1
        QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, end)
        for x in (600, 700, 760):
            # Past the edge the ray misses the terrain; the flat map's edge
            # plane (z = 0) carries the drag on.
            point = event_pixel(view, (x, 320, 0.0))
            view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton))
            assert shape.points[1][0] == pytest.approx(x, abs=3)
        QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, point)
    assert shape.dragging is None and shape.points[1][0] > 700
    assert shape.apply()
    row = doc.heights[16].astype(float) * HS
    assert doc.history.labels == ("Ramp",) and row[10] < row[20] < row[32] < 30.0


@pytest.mark.parametrize("shell", ["legacy"])
@pytest.mark.parametrize("surface", ["2d", "3d"])
def test_measure_points_past_the_map_edge(shape_window, flat_map, app, surface):
    from PySide6.QtCore import QEvent
    window, measure = shape_window, shape_window.controllers.measure
    use(window, "Measure")
    for x in (400, 800):
        if surface == "2d":
            window.view_host.show_workspace("2d")
            app.processEvents()
            send_2d(window.view, QEvent.MouseButtonPress, x, 320, Qt.LeftButton, Qt.LeftButton)
            send_2d(window.view, QEvent.MouseButtonRelease, x, 320, Qt.LeftButton, Qt.NoButton)
        else:
            QTest.mouseClick(window.terrain_view, Qt.LeftButton, Qt.NoModifier,
                             event_pixel(window.terrain_view, (x, 320, 0.0)))
    assert len(measure.points) == 2 and measure.points[1][0] == pytest.approx(800, abs=3)
    assert measure.measurement().total.horizontal == pytest.approx(400, abs=4)


def test_2d_and_3d_routes_reach_the_controller(shape_window, flat_map, app):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    use(window, "Ramp")
    window.view_host.show_workspace("2d")
    app.processEvents()
    view = window.view
    assert view.object_tool == "Ramp"
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(view.grid_to_scene(10, 16)))
    assert len(shape.points) == 1 and shape.points[0] == pytest.approx((200.0, 320.0), abs=10)
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(view.grid_to_scene(25, 16)))
    assert view._feature_overlays.shape == shape.preview() and len(shape.preview().handles) == 2
    QTest.keyClick(view.viewport(), Qt.Key_Escape)
    assert not shape.pending() and view._feature_overlays.shape is None
    window.view_host.show_workspace("3d")
    app.processEvents()
    click(window, 200, 320)
    assert len(shape.points) == 1
    window.view_host.show_workspace("2d")
    app.processEvents()
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(view.grid_to_scene(25, 16)))
    shape.set("ramp_ends", "Typed")
    shape.set("ramp_h1", 30.0)
    view.setFocus()
    QTest.keyClick(view.viewport(), Qt.Key_Return)
    assert doc.history.labels == ("Ramp",)


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_commit_with_reseated_objects_refreshes_the_views_once(shape_window, seated_map, monkeypatch):
    """A ramp under seated objects writes heights, passability and object
    moves: one document notification, one window pass, one 3D model push."""
    window, doc, shape = shape_window, seated_map, shape_window.controllers.shape
    use(window, "Ramp")
    for key_, value in (("ramp_ends", "Typed"), ("ramp_h0", 0.0), ("ramp_h1", 60.0),
                        ("update_passability", True)):
        assert shape.set(key_, value)
    assert shape.add_point(200.0, 320.0) and shape.add_point(500.0, 320.0)
    notified, changed, models = [], [], []
    doc.callbacks.append(lambda d: notified.append(d))
    original_changed = window._document_changed
    doc.callbacks[doc.callbacks.index(original_changed)] = lambda d: (changed.append(d), original_changed(d))
    view = window.terrain_view
    original_set_model = view.set_model
    monkeypatch.setattr(view, "set_model", lambda model: (models.append(model), original_set_model(model)))
    # Only what a heights, passability and object-move commit changes is
    # redrawn: no layer legend rebuild, no template refresh, and the
    # composite stays windowed to the shape.
    skipped, composites = [], []
    monkeypatch.setattr(window, "_configure_layers", lambda model: skipped.append("layers"))
    monkeypatch.setattr(window, "_refresh_templates", lambda: skipped.append("templates"))
    original_update = window.update_layers
    monkeypatch.setattr(window, "update_layers", lambda w=None: (composites.append(w), original_update(w)))
    before = {o.objectid: o.position for o in doc.objects}
    assert shape.apply()
    after = {o.objectid: o.position for o in doc.objects}
    assert after[11] != before[11] and after[12] != before[12]        # the objects were reseated
    assert len(notified) == 1 and len(changed) == 1 and len(models) == 1
    assert skipped == [] and len(composites) == 1 and composites[0] is not None
    # The coalesced refresh still leaves the window's actions current.
    assert window.undo_action.isEnabled() and "Ramp" in window.undo_action.text()
    assert not window.controllers.registry.state("shape.apply").enabled


@pytest.mark.parametrize("shell", ["legacy"])
def test_commit_runs_no_separate_reseat_preflight(shape_window, seated_map, monkeypatch):
    """Staging the moves validates them and a refusal rolls the group back,
    so the commit skips preflight_object_moves (a kernel pass per commit)."""
    window, doc, shape = shape_window, seated_map, shape_window.controllers.shape
    use(window, "Ramp")
    assert shape.set("ramp_ends", "Typed") and shape.set("ramp_h1", 60.0)
    assert shape.add_point(200.0, 320.0) and shape.add_point(500.0, 320.0)
    monkeypatch.setattr(kernel, "preflight_object_moves",
                        lambda *a, **k: pytest.fail("preflight_object_moves during a shape commit"))
    assert shape.apply() and doc.history.labels == ("Ramp",)


@pytest.fixture
def high_west_map(tmp_path):
    """1500-unit terrain on the west, a 0 east edge: the mean (about 640) is
    above a camera hovering 150 units over the east edge."""
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[:, :14] = round(1500 / HS)
    return make_editable_map(tmp_path, heights)


@pytest.mark.parametrize("shell", ["legacy"])
def test_3d_drag_past_a_low_edge_with_the_camera_below_the_mean(shape_window, high_west_map):
    window, doc, shape = shape_window, high_west_map, shape_window.controllers.shape
    view = window.terrain_view
    use(window, "Ramp")
    assert shape.add_point(500.0, 320.0) and shape.add_point(620.0, 320.0)
    view.camera = EditorCamera((660, 320, 0), 30, 0, 300)
    assert window.document is doc
    assert 0 < view.effective_camera.eye[2] < float(np.mean(view._model.heights))
    def at(x, y):
        px, py = view.project(np.array([(x, y, 0.0)], dtype=float))[0]
        from PySide6.QtCore import QPointF
        return QPointF(float(px), float(py))
    hit = view.pick_ground_plane(at(700.0, 330.0))
    assert hit is not None and hit[0] == pytest.approx(700.0, abs=1) and hit[1] == pytest.approx(330.0, abs=1)
    end = at(620.0, 320.0)
    view.input.move(mouse_move(end.x(), end.y(), Qt.NoButton))
    assert shape.hover_handle == 1
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, end.toPoint())
    for x in (650.0, 680.0, 700.0):
        point = at(x, 330.0)
        view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton))
        assert shape.points[1] == pytest.approx((x, 330.0), abs=1.5)
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, point.toPoint())
    assert shape.dragging is None and shape.points[1][0] == pytest.approx(700.0, abs=1.5)


@pytest.mark.parametrize("shell", ["legacy"])
def test_pending_preview_follows_undo_and_redo(shape_window, flat_map):
    """A pending ramp over an earlier height edit: undo and redo of that edit
    rebuild its preview (surface and steep marks) on the terrain as it is."""
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    view = window.terrain_view
    use(window, "Plateau")
    for x, y in ((240, 240), (400, 240), (400, 400), (240, 400)):
        assert shape.add_point(x, y)
    shape.set("plateau_target_mode", "Typed")
    shape.set("plateau_target", 60.0)
    assert shape.apply() and doc.history.labels == ("Plateau",)
    use(window, "Ramp")
    for key_, value in (("ramp_ends", "Typed"), ("ramp_h0", 0.0), ("ramp_h1", 20.0),
                        ("ramp_side_falloff", 120.0), ("keep_walkable", "Warn")):
        assert shape.set(key_, value)
    assert shape.add_point(160.0, 320.0) and shape.add_point(480.0, 320.0)

    def check():
        spec = shape._spec
        win = shaping.ramp_window(spec, doc.heights.shape)
        new, _ = shaping.blend(doc.heights[win.rows, win.cols], win, doc.height_scale)
        surface = shape.preview().surface
        assert view._feature_overlays.shape is shape.preview()
        vertices, _ = overlays.shape_surface_mesh(surface)
        for x, y, z in vertices[:, :3]:
            iy, ix = int(round(y / 20)), int(round(x / 20))
            assert z - overlays.ZONE_LIFT == pytest.approx(
                float(new[iy - win.rows.start, ix - win.cols.start]) * doc.height_scale, abs=1e-3)
        return surface, shape.preview().steep

    first, steep_over = check()
    assert window.undo() is not False and doc.history.labels == ()
    assert shape.pending()
    undone, steep_flat = check()
    assert undone is not first and steep_flat != steep_over
    window.redo()
    assert doc.history.labels == ("Plateau",)
    redone, steep_again = check()
    assert redone is not undone and steep_again == steep_over


@pytest.mark.parametrize("shell", ["modern"])
@pytest.mark.parametrize("gesture", ["lasso", "stroke"])
def test_context_bar_does_not_rescan_during_gesture(shape_window, flat_map, app, monkeypatch, gesture):
    window = shape_window
    hub = window.controllers
    bar = window.shell.context_bar
    calls = []
    for name in ("_read_applicability", "_ranked_keys"):
        original = getattr(bar, name)

        def count(method=original, label=name):
            calls.append(label)
            return method()

        monkeypatch.setattr(bar, name, count)

    if gesture == "lasso":
        use(window, "Plateau")
        assert hub.shape.begin_lasso(200, 200)
        sample = hub.shape.extend_lasso
        points = [(200 + 20 * n, 200 + 12 * n) for n in range(1, 11)]
    else:
        use(window, "Raise")
        assert hub.strokes.begin(10, 10)
        sample = hub.strokes.move
        points = [(10 + n, 10 + n / 2) for n in range(1, 11)]
    app.processEvents()
    calls.clear()

    for point in points:
        sample(*point)
        app.processEvents()
    assert calls == []
