"""Exercise Modern hint presentation and tool exit routing in both shells."""

from collections.abc import Callable
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QLineEdit, QSlider, QStyle, QStyleOptionSlider, QWidget

from editing_helpers import app, fake_3d, flat_map, make_window  # noqa: F401
from test_features import feature_map, fx, settings_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_modern_tools import modern_features  # noqa: F401
from test_ui_shaping import click, key, pixel, shape_window, shell, use  # noqa: F401
from tededit.controllers import Controllers
from tededit.controllers.features import LAND_ONLY, TracksController
from tededit.controllers.objects import ObjectsController
from tededit.controllers.shaping import MASK_TIP
from tededit.controllers.terrain import POLYGON_TIP, PassabilityController, TextureController
from tededit.document import MapDocument
from tededit.history import Stroke
from tededit.templates import TemplateChoice
from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.context_bar import HEIGHT_OPERATION_KEY, HEIGHT_RADIUS_KEY, HINTS
from tededit.ui.shells.hint_pill import TRACK_DRAFT_HINT, HintPill, HintState, PillMode, describe_hint
from tededit.ui.shells.modern import ModernShell
from tededit.ui.shells.right_panel import RightPanel
from tededit.ui.theme.widgets import ValueSlider


CENTER_TOLERANCE_PX = 2
MAP_CENTER_WORLD_UNITS = 320
DRAFT_START_X_WORLD_UNITS = 300
DRAFT_END_X_WORLD_UNITS = 340
TRACK_CORNER_Y_WORLD_UNITS = 360
RAMP_END_HEIGHT_WORLD_UNITS = 10.0
NARROW_WINDOW_WIDTH_PX = 1024
NARROW_WINDOW_HEIGHT_PX = 720
WIDE_WINDOW_WIDTH_PX = 1440
WIDE_WINDOW_HEIGHT_PX = 900
SPEC_PILL_MAX_WIDTH_PX = 560


def test_describe_hint_copy_table() -> None:
    assert describe_hint("Select", "Select", "", False, "") == HintState("", PillMode.HIDDEN)
    assert describe_hint("Raise", "", "", False, "") == HintState(
        "Drag to raise the ground. Ctrl lowers.", PillMode.DONE
    )
    assert describe_hint("Lower", "", "", False, "").text == "Drag to lower the ground."
    assert describe_hint("Ramp", "", "", False, "").text == (
        "Click where the ramp starts, then where it ends."
    )
    assert describe_hint("Ramp", "", "", True, "") == HintState(
        "Enter applies, Backspace removes the last point.", PillMode.DRAFT
    )
    assert describe_hint("Stamp", "", "", False, "").text == "Click to stamp."
    assert describe_hint("Place", "Place", "PROP_CRATE02", False, "").text == "Click to place PROP_CRATE02."
    assert describe_hint("Decals", "", "", False, "") == HintState(HINTS["decals"], PillMode.DONE)
    assert describe_hint("Decals", "", "", False, "Land maps only") == HintState("Land maps only", PillMode.DONE)


@pytest.mark.parametrize(
    ("tool", "objects_mode", "expected"),
    [
        ("Select", "Eyedropper", "Click an object to sample its type"),
        ("Select", "Ruler", "Click two points to measure · Esc clears"),
        ("Place", "Spline", "Click to add points · Enter places · Esc cancels"),
        ("Place", "Place", "Click to place · Shift+wheel changes type"),
    ],
)
def test_describe_hint_uses_object_mode(tool: str, objects_mode: str, expected: str) -> None:
    assert describe_hint(tool, objects_mode, "", False, "") == HintState(expected, PillMode.DONE)


@pytest.mark.parametrize(
    ("scatter_shape", "expected"),
    [
        ("Brush", "Drag to scatter"),
        ("Ring", "Click centre and edge · Enter places · Esc cancels"),
        ("Polygon", "Click corners · Enter places · Esc cancels"),
        ("Rectangle", "Drag opposite corners · Enter places · Esc cancels"),
    ],
)
def test_describe_hint_uses_scatter_shape(scatter_shape: str, expected: str) -> None:
    assert describe_hint("Place", "Scatter", "PROP_CRATE02", False, "", scatter_shape=scatter_shape) == HintState(
        expected, PillMode.DONE,
    )


@pytest.mark.parametrize(
    ("zone_mode", "expected"),
    [("connect", "Click another zone to toggle the selected connection type"), ("", HINTS["zones"])],
)
def test_describe_hint_uses_zone_mode(zone_mode: str, expected: str) -> None:
    assert describe_hint("AI Zones", "Select", "", False, "", zone_mode=zone_mode) == HintState(
        expected, PillMode.DONE,
    )


def test_pill_follows_scatter_shape(modern_features: MainWindow) -> None:
    objects: ObjectsController = modern_features.controllers.objects
    assert objects.set("placement_type", TemplateChoice("PROP_CRATE02", "xml"))
    assert objects.set("mode", "Scatter")
    pill: HintPill = modern_features.shell.hint_pill

    assert objects.set("scatter_shape", "Ring")
    assert pill.text.text() == "Click centre and edge · Enter places · Esc cancels"
    assert objects.set("scatter_shape", "Polygon")
    assert pill.text.text() == "Click corners · Enter places · Esc cancels"


def test_pill_hides_empty_text_but_shows_done(app: QApplication) -> None:
    pill: HintPill = HintPill()
    pill.show_state(HintState("Drag", PillMode.DONE))
    assert pill.text.isVisibleTo(pill)

    pill.show_state(HintState("", PillMode.DONE))
    assert not pill.text.isVisibleTo(pill)
    assert pill.done.isVisibleTo(pill)

    pill.show_state(HintState("Drag", PillMode.DONE))
    assert pill.text.isVisibleTo(pill)


def test_pill_shows_buttons_for_mode(app: QApplication) -> None:
    pill: HintPill = HintPill()
    done_spy: QSignalSpy = QSignalSpy(pill.done_clicked)
    apply_spy: QSignalSpy = QSignalSpy(pill.apply_clicked)
    cancel_spy: QSignalSpy = QSignalSpy(pill.cancel_clicked)

    pill.show_state(HintState("Drag", PillMode.DONE))
    assert pill.text.text() == "Drag"
    assert pill.done.isVisibleTo(pill)
    assert not pill.apply.isVisibleTo(pill)
    assert not pill.cancel.isVisibleTo(pill)
    pill.done.click()

    pill.show_state(HintState("Enter applies", PillMode.DRAFT))
    assert pill.apply.isVisibleTo(pill)
    assert pill.cancel.isVisibleTo(pill)
    assert not pill.done.isVisibleTo(pill)
    pill.apply.click()
    pill.cancel.click()

    assert (done_spy.count(), apply_spy.count(), cancel_spy.count()) == (1, 1, 1)
    assert (pill.done.text(), pill.apply.text(), pill.cancel.text()) == ("Done  Esc", "Apply  Enter", "Cancel  Esc")
    assert all(
        button.focusPolicy() == Qt.FocusPolicy.NoFocus for button in (pill.done, pill.apply, pill.cancel)
    )
    pill.show_state(HintState("", PillMode.HIDDEN))
    assert pill.isHidden()


def test_bottom_center_anchor_centres_at_bottom(modern_features: MainWindow, app: QApplication) -> None:
    overlay: QLabel = QLabel("Overlay")
    modern_features.shell.overlays.add(overlay, "bottom-center")
    overlay.show()
    assert modern_features.shell.activate_entry("Height")
    app.processEvents()

    page: QWidget = modern_features.view_host.shortcut_owner()
    page_center: QPoint = page.rect().center()
    overlay_center: QPoint = page.mapFrom(overlay.parentWidget(), overlay.geometry().center())
    assert overlay.isVisible()
    assert page.rect().contains(overlay_center)
    assert abs(overlay_center.x() - page_center.x()) <= CENTER_TOLERANCE_PX
    assert overlay_center.y() > page_center.y()


def focus_terrain_view(window: MainWindow) -> None:
    view: D3DTerrainView | None = window.terrain_view
    assert view is not None
    view.setFocus()
    assert view.hasFocus()


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_modern_esc_cancels_ramp_draft_then_returns_to_select(shape_window: MainWindow) -> None:
    use(shape_window, "Ramp")
    click(shape_window, DRAFT_START_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    click(shape_window, DRAFT_END_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    assert shape_window.controllers.shape.pending()

    key(shape_window, Qt.Key_Escape)
    assert not shape_window.controllers.shape.pending()
    assert shape_window.controllers.tool() == "Ramp"

    key(shape_window, Qt.Key_Escape)
    assert shape_window.controllers.tool() == "Select"
    assert shape_window.shell.entry == "Select"
    assert shape_window.controllers.objects.get("mode") == "Select"


@pytest.mark.parametrize("shell", ["legacy"], indirect=True)
def test_legacy_esc_keeps_tool(shape_window: MainWindow) -> None:
    use(shape_window, "Ramp")
    focus_terrain_view(shape_window)
    key(shape_window, Qt.Key_Escape)
    assert shape_window.controllers.tool() == "Ramp"


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_modern_esc_from_brush_returns_to_select(shape_window: MainWindow) -> None:
    use(shape_window, "Raise")
    focus_terrain_view(shape_window)
    key(shape_window, Qt.Key_Escape)
    assert shape_window.controllers.tool() == "Select"


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_modern_esc_in_select_keeps_tool(shape_window: MainWindow) -> None:
    assert shape_window.shell.activate_entry("Select")
    focus_terrain_view(shape_window)
    key(shape_window, Qt.Key_Escape)
    assert shape_window.controllers.tool() == "Select"
    assert shape_window.shell.entry == "Select"


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_modern_esc_mid_drag_keeps_draft(shape_window: MainWindow) -> None:
    use(shape_window, "Raise")
    view: D3DTerrainView | None = shape_window.terrain_view
    document: MapDocument | None = shape_window.document
    assert view is not None and document is not None
    press_pos: QPoint = pixel(shape_window, MAP_CENTER_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)

    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, press_pos)
    try:
        stroke: Stroke | None = document.history.stroke
        assert stroke is not None and shape_window.controllers.strokes.active
        assert not document.history.labels

        key(shape_window, Qt.Key_Escape)
        assert document.history.stroke is stroke
        assert shape_window.controllers.strokes.active
        assert view.input.active()
        assert not document.history.labels
        assert shape_window.controllers.tool() == "Raise"
    finally:
        QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, press_pos)

    assert document.history.stroke is None
    assert len(document.history.labels) == 1


def test_select_is_first_rail_entry(modern_features: MainWindow) -> None:
    assert next(iter(modern_features.shell.rail_buttons)) == "Select"
    assert modern_features.shell.activate_entry("Select")
    assert modern_features.controllers.tool() == "Select"
    assert modern_features.shell.rail_buttons["Select"].isChecked()


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_modern_esc_cancels_track_then_leaves(shape_window: MainWindow, app: QApplication) -> None:
    use(shape_window, "Tracks")
    focus_terrain_view(shape_window)
    tracks: TracksController = shape_window.controllers.tracks
    assert tracks.start_at(DRAFT_START_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    assert tracks.extend_at(DRAFT_END_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    assert tracks.pending.active and tracks.pending.points
    app.processEvents()

    key(shape_window, Qt.Key_Escape)
    assert not tracks.pending.active and not tracks.pending.points
    assert shape_window.controllers.tool() == "Tracks"

    key(shape_window, Qt.Key_Escape)
    assert shape_window.controllers.tool() == "Select"


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_modern_esc_from_object_mode_returns_to_select(shape_window: MainWindow) -> None:
    assert shape_window.controllers.objects.set("mode", "Ruler")
    assert shape_window.shell.entry == "Objects"

    focus_terrain_view(shape_window)
    key(shape_window, Qt.Key_Escape)
    assert shape_window.controllers.tool() == "Select"
    assert shape_window.controllers.objects.get("mode") == "Select"
    assert shape_window.shell.entry == "Select"


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_esc_with_focus_on_context_bar_control_leaves_tool(shape_window: MainWindow, app: QApplication) -> None:
    use(shape_window, "Raise")
    control: QWidget = shape_window.shell.context_bar.controls[HEIGHT_OPERATION_KEY]
    focus: QWidget = control.focusProxy() or control
    focus.setFocus()
    app.processEvents()
    assert focus.hasFocus()

    QTest.keyClick(focus, Qt.Key_Escape)
    assert shape_window.controllers.tool() == "Select"


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_esc_during_tool_details_slider_drag_cancels_edit(shape_window: MainWindow, app: QApplication) -> None:
    use(shape_window, "Raise")
    panel: RightPanel = shape_window.shell.right_panel
    panel.focus_details("height", HEIGHT_RADIUS_KEY)
    app.processEvents()
    control: QWidget = panel.controls[HEIGHT_RADIUS_KEY]
    assert isinstance(control, ValueSlider)
    track: QSlider | None = control.slider
    assert track is not None and track.isVisible()
    cancelled: QSignalSpy = QSignalSpy(control.cancelled)
    option: QStyleOptionSlider = QStyleOptionSlider()
    track.initStyleOption(option)
    handle_center: QPoint = track.style().subControlRect(
        QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, track
    ).center()

    QTest.mousePress(track, Qt.LeftButton, pos=handle_center)
    try:
        assert track.isSliderDown() and track.hasFocus()
        QTest.keyClick(track, Qt.Key_Escape)
        assert shape_window.controllers.tool() == "Raise"
        assert cancelled.count() == 1
    finally:
        QTest.mouseRelease(track, Qt.LeftButton, pos=handle_center)


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_esc_in_number_field_stays_in_tool(shape_window: MainWindow, app: QApplication) -> None:
    use(shape_window, "Raise")
    radius: QWidget = shape_window.shell.context_bar.controls[HEIGHT_RADIUS_KEY]
    field: QLineEdit | None = radius.findChild(QLineEdit)
    assert field is not None
    field.setFocus()
    app.processEvents()
    assert field.hasFocus()

    QTest.keyClick(field, Qt.Key_Escape)
    assert shape_window.controllers.tool() == "Raise"


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_esc_closes_combo_popup_only(shape_window: MainWindow, app: QApplication) -> None:
    use(shape_window, "Raise")
    combo: QComboBox = next(
        widget for widget in shape_window.shell.context_bar.findChildren(QComboBox) if widget.isVisible()
    )
    combo.showPopup()
    app.processEvents()
    popup: QWidget | None = QApplication.activePopupWidget()
    assert popup is not None

    QTest.keyClick(popup, Qt.Key_Escape)
    assert QApplication.activePopupWidget() is None
    assert shape_window.controllers.tool() == "Raise"


def test_rail_click_keeps_view_focus(modern_features: MainWindow, app: QApplication) -> None:
    focus_terrain_view(modern_features)
    button: QWidget = modern_features.shell.rail_buttons["Height"]

    QTest.mouseClick(button, Qt.LeftButton)
    app.processEvents()
    assert modern_features.terrain_view.hasFocus()
    assert button.focusPolicy() == Qt.FocusPolicy.TabFocus


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_swapping_to_legacy_removes_escape_router(
    shape_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
) -> None:
    use(shape_window, "Raise")
    modern: ModernShell = shape_window.shell
    shape_window._replace_shell("legacy")
    assert shape_window.shell.name == "legacy"
    # Test the swap before Qt's deferred deletion can remove the filter for us.
    assert modern.parent() is shape_window

    # Legacy presents height controls in its Tools dock.
    control: QWidget = shape_window.tools_dock.buttons["Raise"]
    control.setFocus()
    assert control.hasFocus()

    view: D3DTerrainView | None = shape_window.terrain_view
    assert view is not None
    # A leaked router can call input even though Legacy declines the tool exit.
    handle_escape: Mock = Mock(wraps=view.input.handle_escape)
    monkeypatch.setattr(view.input, "handle_escape", handle_escape)
    QTest.keyClick(control, Qt.Key_Escape)
    handle_escape.assert_not_called()
    assert shape_window.controllers.tool() == "Raise"


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_pill_follows_ramp_draft(shape_window: MainWindow, app: QApplication) -> None:
    pill: HintPill = shape_window.shell.hint_pill
    use(shape_window, "Ramp")
    app.processEvents()
    assert pill.text.text() == "Click where the ramp starts, then where it ends."
    assert pill.done.isVisibleTo(pill)

    # A sampled ramp across this flat map would add no undo entry.
    assert shape_window.controllers.shape.set("ramp_ends", "Typed")
    assert shape_window.controllers.shape.set("ramp_h1", RAMP_END_HEIGHT_WORLD_UNITS)
    click(shape_window, DRAFT_START_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    click(shape_window, DRAFT_END_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    app.processEvents()
    assert pill.text.text() == "Enter applies, Backspace removes the last point."
    assert pill.apply.isVisibleTo(pill) and not pill.done.isVisibleTo(pill)

    document: MapDocument | None = shape_window.controllers.session.map_document
    assert document is not None
    before: int = len(document.history.labels)
    pill.apply.click()
    app.processEvents()
    assert not shape_window.controllers.shape.pending()
    assert len(document.history.labels) == before + 1
    assert pill.done.isVisibleTo(pill)

    pill.done.click()
    app.processEvents()
    assert shape_window.controllers.tool() == "Select"
    assert pill.isHidden()


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_pill_cancel_discards_draft(shape_window: MainWindow, app: QApplication) -> None:
    use(shape_window, "Ramp")
    click(shape_window, DRAFT_START_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    click(shape_window, DRAFT_END_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    app.processEvents()
    pill: HintPill = shape_window.shell.hint_pill
    assert pill.cancel.isVisibleTo(pill)

    pill.cancel.click()
    app.processEvents()
    assert not shape_window.controllers.shape.pending()
    assert shape_window.controllers.tool() == "Ramp"
    assert pill.done.isVisibleTo(pill)


@pytest.mark.parametrize("workspace", ["3d", "2d"])
@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_pill_cancel_clears_track_draft_and_keeps_tool(
    shape_window: MainWindow, app: QApplication, workspace: str,
) -> None:
    shape_window.view_host.show_workspace(workspace)
    app.processEvents()
    use(shape_window, "Tracks")
    tracks: TracksController = shape_window.controllers.tracks
    pill: HintPill = shape_window.shell.hint_pill
    assert pill.done.isVisibleTo(pill)

    assert tracks.start_at(DRAFT_START_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    assert pill.apply.isVisibleTo(pill)
    assert pill.cancel.isVisibleTo(pill)
    assert not pill.done.isVisibleTo(pill)
    assert pill.text.text() == TRACK_DRAFT_HINT
    assert tracks.extend_at(DRAFT_END_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)

    pill.cancel.click()
    assert not tracks.pending.active and not tracks.pending.points
    assert shape_window.controllers.tool() == "Tracks"
    assert pill.done.isVisibleTo(pill)


@pytest.mark.parametrize("workspace", ["3d", "2d"])
@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_pill_apply_finishes_track_draft(
    shape_window: MainWindow, feature_map: tuple[MapDocument, bytes], app: QApplication, workspace: str,
) -> None:
    shape_window.show_document(feature_map[0])
    shape_window.view_host.show_workspace(workspace)
    app.processEvents()
    use(shape_window, "Tracks")
    tracks: TracksController = shape_window.controllers.tracks
    pill: HintPill = shape_window.shell.hint_pill
    document: MapDocument | None = shape_window.document
    assert document is not None
    assert document.tracks is not None
    track_count: int = len(document.tracks)
    assert tracks.start_at(DRAFT_START_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    assert tracks.extend_at(DRAFT_END_X_WORLD_UNITS, MAP_CENTER_WORLD_UNITS)
    assert tracks.extend_at(DRAFT_END_X_WORLD_UNITS, TRACK_CORNER_Y_WORLD_UNITS)

    pill.apply.click()
    assert document.tracks is not None
    assert len(document.tracks) == track_count + 1
    assert not tracks.pending.active
    assert pill.done.isVisibleTo(pill)


def test_pill_shows_refusal_reason_on_space_map(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.show_document(MapDocument.from_bytes(fx.space_map(), "space.ted"))
    assert switch(window, app, "modern")[0]
    modern: ModernShell = window.shell

    assert not modern.activate_entry("Decals")
    app.processEvents()
    pill: HintPill = modern.hint_pill
    assert pill.text.text() == LAND_ONLY
    assert pill.done.isVisibleTo(pill)

    pill.done.click()
    assert modern.entry == "Select"
    assert pill.isHidden()


def test_pill_fits_between_corner_groups_at_1024(
    modern_features: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    modern_features.resize(NARROW_WINDOW_WIDTH_PX, NARROW_WINDOW_HEIGHT_PX)
    modern: ModernShell = modern_features.shell
    assert modern.activate_entry("Texture")
    app.processEvents()

    assert modern.hint_pill.isVisible()
    pill: QRect = modern.hint_pill.geometry()
    hints: QRect = modern.key_hint_strip.geometry()
    minimap: QRect = modern.minimap.geometry()
    assert not pill.intersects(minimap)
    assert modern.key_hint_strip.isHidden() or not pill.intersects(hints), (pill, hints)

    set_geometry: Mock = Mock(wraps=modern.hint_pill.setGeometry)
    monkeypatch.setattr(modern.hint_pill, "setGeometry", set_geometry)
    modern.overlays.layout()
    set_geometry.assert_not_called()


def test_pill_stays_on_bottom_row_at_1440(modern_features: MainWindow, app: QApplication) -> None:
    modern_features.resize(WIDE_WINDOW_WIDTH_PX, WIDE_WINDOW_HEIGHT_PX)
    modern: ModernShell = modern_features.shell
    assert modern.activate_entry("Texture")
    app.processEvents()

    assert modern.hint_pill.isVisible() and modern.minimap.isVisible()
    assert modern.hint_pill.maximumWidth() == SPEC_PILL_MAX_WIDTH_PX
    pill: QRect = modern.hint_pill.geometry()
    hints: QRect = modern.key_hint_strip.geometry()
    minimap: QRect = modern.minimap.geometry()
    assert not pill.intersects(hints) and not pill.intersects(minimap)
    assert pill.bottom() == minimap.bottom(), (pill, hints, minimap)


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_pill_follows_mask_polygon(shape_window: MainWindow, app: QApplication) -> None:
    use(shape_window, "Raise")
    pill: HintPill = shape_window.shell.hint_pill
    assert pill.text.text() == "Drag to raise the ground. Ctrl lowers."

    assert shape_window.controllers.height.mask_polygon_draw()
    app.processEvents()

    assert shape_window.controllers.tool() == "Raise"
    assert pill.text.text() == MASK_TIP
    assert pill.cancel.isVisibleTo(pill)
    pill.cancel.click()
    assert pill.text.text() == "Drag to raise the ground. Ctrl lowers."


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
@pytest.mark.parametrize("tool", ["Paint texture", "Paint passability"])
def test_pill_follows_polygon_fill(shape_window: MainWindow, tool: str) -> None:
    use(shape_window, tool)
    hub: Controllers = shape_window.controllers
    brush: TextureController | PassabilityController = hub.texture if tool == "Paint texture" else hub.passability
    assert brush.set("mode", "Polygon")
    assert shape_window.shell.hint_pill.text.text() == POLYGON_TIP


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_pill_hides_when_map_closes(shape_window: MainWindow, app: QApplication) -> None:
    use(shape_window, "Raise")
    modern: ModernShell = shape_window.shell
    assert modern.hint_pill.isVisible()

    shape_window._detach_document()
    app.processEvents()

    assert shape_window.session.map_document is None
    assert modern.hint_pill.isHidden()


def test_pill_can_show_refusal_without_map(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    assert switch(window, app, "modern")[0]
    modern: ModernShell = window.shell
    assert window.session.map_document is None

    assert not modern.activate_entry("Decals")
    assert modern.hint_pill.isVisible()
    assert modern.hint_pill.text.text() == "Open a map"


@pytest.mark.parametrize("shell", ["modern"], indirect=True)
def test_esc_in_2d_view_does_not_reach_3d_input(
    shape_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    shape_window.view_host.show_workspace("2d")
    shape_window.view.setFocus()
    app.processEvents()
    assert shape_window.view.hasFocus()

    terrain_view: D3DTerrainView | None = shape_window.terrain_view
    assert terrain_view is not None
    handle_escape: Mock = Mock(return_value=True)
    monkeypatch.setattr(terrain_view.input, "handle_escape", handle_escape)

    QTest.keyClick(shape_window.view, Qt.Key.Key_Escape)

    handle_escape.assert_not_called()
