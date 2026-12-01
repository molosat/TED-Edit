"""Modern rail, schema chrome, and presentation-only layout restoration."""
import json
from collections import Counter
import pytest
from PySide6.QtCore import QByteArray, QMargins, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QScrollArea, QWidget
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, land_map, settings_map,
                             tem_file, material_map, map_with_locked_slot, LOCKED)  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_controls import type_draft
from test_height_map import height_map  # noqa: F401


@pytest.fixture
def modern_window(request, make_window, app):
    from editing_helpers import selected_document
    window = make_window()
    window.show_document(selected_document(request))
    assert switch(window, app, "modern") == (True, "")
    return window


def click_rail(window, name):
    QTest.mouseClick(window.shell.rail_buttons[name], Qt.MouseButton.LeftButton)


@pytest.mark.parametrize("overflow", [False, True])
def test_switch_refusal_reveals_hidden_context_bar_draft(modern_window, app, overflow):
    window = modern_window
    click_rail(window, "Height")
    bar = window.shell.context_bar
    radius = bar.controls["height.radius"]
    editor = radius.draft_focus_widget()
    type_draft(radius, "-")
    before = window.controllers.height.get("radius")
    click_rail(window, "Texture")
    assert not editor.isVisible()
    if overflow:
        # Leave room for Radius and the fixed actions after the invalid draft takes priority.
        fixed_controls: tuple[QWidget, ...] = (bar.more, window.shell.interface_toggle)
        margins: QMargins = bar.row.contentsMargins() + bar.contentsMargins()
        fixed_width_px: int = sum(widget.sizeHint().width() + bar.row.spacing() for widget in fixed_controls)
        holder_width_px: int = radius.parentWidget().sizeHint().width()
        bar.setFixedWidth(fixed_width_px + holder_width_px + margins.left() + margins.right())
    ok, message = switch(window, app, "legacy")
    assert not ok and "Radius:" in message
    app.processEvents()
    assert window.shell.name == "modern" and bar.controller_id == "height"
    assert editor.isVisible() and window.focusWidget() is editor
    assert editor.text() == "-" and window.controllers.height.get("radius") == before
    bar._fit_to_width()
    assert editor.isVisible() and radius.parentWidget().geometry().right() < bar.width()
    assert "height.radius" not in [action.objectName() for action in bar.more_menu.actions()]
    if overflow:
        assert bar.more_menu.actions()
    type_draft(radius, "42")
    assert switch(window, app, "legacy") == (True, "")
    assert window.controllers.height.get("radius") == 42


def test_lazy_texture_page_and_popups_render_like_eager_page(make_window, flat_map, app):
    from PySide6.QtCore import QModelIndex, QPoint
    from tededit.ui.theme.tokens import DARK

    def colors(widget):
        image = widget.grab().toImage()
        assert not image.isNull()
        return Counter(image.pixelColor(x, y).name()
                       for y in range(image.height()) for x in range(image.width()))

    rendered = []
    for initial in ("Paint texture", "Select"):
        window = make_window()
        window.settings.remove("modernLayout")
        window.show_document(flat_map)
        window.controllers.session_controller.set("tool", initial, force=True)
        assert switch(window, app, "modern") == (True, "")
        if initial == "Select":
            assert set(window.shell.right_panel.pages) == {"objects"}
            click_rail(window, "Texture")
        panel = window.shell.right_panel
        app.processEvents()
        editor = panel.controls["texture.radius"].draft_focus_widget()
        editor.clearFocus()
        editor.deselect()
        page_colors = colors(panel.pages["texture"][0])
        editor_colors = colors(editor)
        assert page_colors[DARK.window] > 100 and page_colors[DARK.text] > 0
        assert editor_colors[DARK.surface_raised] > 100 and editor_colors[DARK.text] > 0
        combo = panel.controls["texture.shape"].combo
        combo.showPopup()
        view = combo.view()
        view.clearSelection()
        view.setCurrentIndex(QModelIndex())
        app.processEvents()
        popup_colors = colors(view.viewport())
        assert popup_colors[DARK.window] > 100 and popup_colors[DARK.text] > 0
        combo.hidePopup()
        bar = window.shell.context_bar
        bar._fit_to_width()
        assert bar.more_menu.actions()
        bar.more_menu.popup(bar.more.mapToGlobal(QPoint(0, bar.more.height())))
        app.processEvents()
        menu_colors = colors(bar.more_menu)
        assert menu_colors[DARK.window] > 100 and menu_colors[DARK.text] > 0
        bar.more_menu.hide()
        rendered.append((editor_colors, popup_colors))
    assert rendered[0] == rendered[1]


@pytest.mark.parametrize("tool,controller_id", [("Raise", "height"), ("Paint texture", "texture"),
                                                ("Water", "water"), ("Select", "objects")])
def test_cold_build_has_linear_theme_work_and_only_current_tool_controls(
        make_window, flat_map, monkeypatch, tool, controller_id):
    from tededit.ui.shells import context_bar, right_panel
    from tededit.ui.shells.modern import ModernShell
    from tededit.ui.theme import unthemed_widgets
    from tededit.ui.theme.style import modern_style
    window = make_window()
    window.show_document(flat_map)
    window.controllers.session_controller.set("tool", tool, force=True)
    built, styled, sheets, overflows = Counter(), Counter(), Counter(), []
    factory = context_bar.build_control

    def control(scope, key, setting, parent, **kwargs):
        built[key] += 1
        return factory(scope, key, setting, parent, **kwargs)

    set_style, set_sheet = QWidget.setStyle, QWidget.setStyleSheet

    def style(widget, value):
        styled[widget] += 1
        assert value is modern_style()
        return set_style(widget, value)

    def sheet(widget, value):
        sheets[widget] += 1
        return set_sheet(widget, value)

    monkeypatch.setattr(context_bar, "build_control", control)
    monkeypatch.setattr(right_panel, "build_control", control)
    monkeypatch.setattr(QWidget, "setStyle", style)
    monkeypatch.setattr(QWidget, "setStyleSheet", sheet)
    monkeypatch.setattr(context_bar.ContextBar, "_fit_to_width", lambda self: overflows.append(self))
    candidate = ModernShell(window)
    try:
        candidate.build()
        for name, widget in candidate.chrome().items():
            assert widget.parentWidget() is window.view_host.frame.regions[name]
            assert not widget.isVisible()
        expected = Counter()
        for key, (controller, setting) in window.controllers.registry.settings():
            if controller.id == controller_id and not right_panel.lazy_pending(controller, setting):
                expected[key] += 1 + (setting.surface == "bar")
        for key in context_bar.shared_detail_keys(controller_id):
            expected[key] += 2      # another controller's setting on this bar and page (the live mirror)
        if controller_id == "objects":
            expected["objects.scatter_shape"] += 1
        assert built == expected
        assert candidate.right_panel.layer_controls == {}
        assert set(candidate.context_bar.pages) == ({controller_id} if controller_id else set())
        assert set(candidate.right_panel.pages) == set(candidate.context_bar.pages)
        for holder in (candidate.right_panel.parked, candidate.context_bar.parked):
            assert holder in candidate._owned_widgets()   # retired with the shell, not left on the window
        assert overflows == [] and not candidate.context_bar._overflow_timer.isActive()
        assert styled and set(styled.values()) == {1}
        assert set(sheets.values()) == {1} and set(sheets) <= set(candidate.theme_roots())
        assert sum(sheets.values()) <= 12
        assert not [widget for root in candidate.theme_roots() for widget in unthemed_widgets(root)]
    finally:
        candidate.retire()


def test_an_edit_postpones_the_idle_page_prebuild(make_window, flat_map, app):
    """The idle prebuild builds a whole page in one GUI turn; an edit
    restarts its delay, and a pending chain stops while it runs, so the
    prebuild never lands inside a run of edits."""
    from tededit import brushes
    from tededit.brushes import Brush
    from tededit.ui.shells.right_panel import PREBUILD_DELAY_MS, PREBUILT
    window = make_window()
    window.show_document(flat_map)
    assert switch(window, app, "modern") == (True, "")
    panel = window.shell.right_panel
    pending = [c for c in PREBUILT if c not in panel.pages]
    assert pending, "the test needs a page left to prebuild"
    panel._prebuild_timer.stop()
    brushes.raise_height(window.document, Brush(radius=60, strength=20), (320, 320))
    app.processEvents()
    assert panel._prebuild_timer.isActive()
    assert panel._prebuild_timer.remainingTime() > PREBUILD_DELAY_MS - 200
    built = set(panel.pages)
    panel.prebuild()                       # a chain step while the delay runs
    assert set(panel.pages) == built
    panel._prebuild_timer.stop()
    panel.prebuild()                       # after the quiet delay
    assert set(panel.pages) == built | {pending[0]}


def test_the_idle_page_prebuild_waits_for_the_arriving_objects(make_window, flat_map, monkeypatch, app):
    """A page build while the map's objects load shares the GIL with them,
    so the prebuild waits for the arrival and builds once it has ended."""
    from tededit.ui.shells.right_panel import PREBUILT
    window = make_window()
    window.show_document(flat_map)
    assert switch(window, app, "modern") == (True, "")
    panel = window.shell.right_panel
    pending = [c for c in PREBUILT if c not in panel.pages]
    assert pending, "the test needs a page left to prebuild"
    built = set(panel.pages)
    monkeypatch.setattr(window, "_objects_arriving", lambda: True)
    panel._prebuild_timer.stop()
    panel.prebuild()
    assert set(panel.pages) == built and panel._prebuild_timer.isActive()
    monkeypatch.setattr(window, "_objects_arriving", lambda: False)
    panel._prebuild_timer.stop()
    panel.prebuild()
    assert set(panel.pages) == built | {pending[0]}


def test_missing_tool_pages_build_once_and_pin_defers_details(make_window, flat_map, monkeypatch, app):
    from tededit.ui.shells import context_bar, right_panel
    from tededit.ui.theme import unthemed_widgets
    window = make_window()
    window.show_document(flat_map)
    window.controllers.session_controller.set("tool", "Raise", force=True)
    assert switch(window, app, "modern") == (True, "")
    shell = window.shell
    # Height's page, plus the startup tool's if the idle prebuild built it.
    details = set(shell.right_panel.pages)
    assert "height" in details and "texture" not in details
    built = Counter()
    factory = context_bar.build_control

    def control(scope, key, setting, parent, **kwargs):
        built[key] += 1
        return factory(scope, key, setting, parent, **kwargs)

    monkeypatch.setattr(context_bar, "build_control", control)
    monkeypatch.setattr(right_panel, "build_control", control)
    shell.right_panel.pin(True)
    click_rail(window, "Texture")
    settings = {key: setting for key, (controller, setting) in window.controllers.registry.settings()
                if controller.id == "texture" and not right_panel.lazy_pending(controller, setting)}
    trail = Counter(context_bar.shared_detail_keys("texture"))   # the live mirror (W4) on the bar and page
    assert built == Counter({key: 1 for key, setting in settings.items() if setting.surface == "bar"}) + trail
    assert set(shell.right_panel.pages) == details
    shell.context_bar.more.click()
    assert built == (Counter({key: 1 + (setting.surface == "bar") for key, setting in settings.items()})
                     + trail + trail)
    pages = shell.context_bar.pages["texture"][0], shell.right_panel.pages["texture"][0]
    bindings, count = len(shell.binder._bindings), built.copy()
    for _ in range(3):
        click_rail(window, "Height")
        click_rail(window, "Texture")
    assert built == count and len(shell.binder._bindings) == bindings
    assert pages == (shell.context_bar.pages["texture"][0], shell.right_panel.pages["texture"][0])
    assert not [widget for root in shell.theme_roots() for widget in unthemed_widgets(root)]
    # Both cached editors still participate in captured pending-edit coalescing.
    for control in (shell.context_bar.controls["texture.radius"], shell.right_panel.controls["texture.radius"]):
        type_draft(control, "37")
    assert shell.validate_pending() is None
    shell.commit_pending()
    assert window.controllers.texture.get("radius") == 37


def test_layers_build_once_when_selected_and_bind_normally(modern_window, monkeypatch, app):
    from tededit.ui.shells import right_panel
    from tededit.ui.theme import unthemed_widgets
    panel = modern_window.shell.right_panel
    built = Counter()
    factory = right_panel.build_control

    def control(scope, key, setting, parent, **kwargs):
        built[key] += 1
        return factory(scope, key, setting, parent, **kwargs)

    monkeypatch.setattr(right_panel, "build_control", control)
    assert not panel.layer_controls
    panel.tabs.setCurrentWidget(panel.layers)
    app.processEvents()
    expected = {key for key, _ in modern_window.controllers.registry.settings() if right_panel.layer_setting(key)}
    assert built == Counter({key: 1 for key in expected})
    assert set(panel.layer_controls) == expected and unthemed_widgets(panel) == []
    bindings = len(modern_window.shell.binder._bindings)
    for _ in range(3):
        panel.tabs.setCurrentWidget(panel.details)
        panel.tabs.setCurrentWidget(panel.layers)
    assert built == Counter({key: 1 for key in expected})
    assert len(modern_window.shell.binder._bindings) == bindings
    before = modern_window.controllers.view.get("passability_visible")
    QTest.mouseClick(panel.layer_controls["view.passability_visible"], Qt.MouseButton.LeftButton)
    assert modern_window.controllers.view.get("passability_visible") != before


def test_rail_height_shows_ranked_bar_and_edits(
    modern_window: MainWindow, flat_map: MapDocument,
) -> None:
    click_rail(modern_window, "Height")
    bar = modern_window.shell.context_bar
    assert bar._ranked_keys() == ("height.operation", "height.radius", "height.strength")
    radius = bar.controls["height.radius"]
    type_draft(radius, "42")
    radius.finish()
    assert modern_window.controllers.height.get("radius") == 42


def test_more_focuses_tool_details_and_bar_never_scrolls(modern_window, land_map, app):
    modern_window.resize(1024, 768)
    click_rail(modern_window, "Water")
    shell = modern_window.shell
    assert not shell.context_bar.findChildren(QScrollArea)
    shell.context_bar.more.click()
    app.processEvents()
    assert shell.right_panel.current_tab() == "Tool Details"
    assert shell.right_panel.has_details_focus()
    shell.right_panel.pin(True)
    click_rail(modern_window, "Height")
    assert shell.right_panel.controller_id == "water"
    shell.context_bar.more.click()
    assert shell.right_panel.controller_id == "height" and not shell.right_panel.pinned


def test_deferred_rail_entries_still_offer_switch_to_legacy(modern_window):
    click_rail(modern_window, "Decals")
    assert "not in the Modern interface yet" in modern_window.shell.message_text()
    assert modern_window.shell.interface_toggle.isVisibleTo(modern_window.shell.context_bar)


def test_round_trip_preserves_bar_edits_and_tool(modern_window, app):
    click_rail(modern_window, "Texture")
    radius = modern_window.shell.context_bar.controls["texture.radius"]
    type_draft(radius, "33")
    radius.finish()
    for _ in range(10):
        assert switch(modern_window, app, "legacy") == (True, "")
        assert switch(modern_window, app, "modern") == (True, "")
    assert modern_window.controllers.texture.get("radius") == 33
    assert modern_window.controllers.tool() == "Paint texture"
    assert next(iter(modern_window.shell.context_bar.controls)) == "texture.mode"


def test_resumed_modern_layout_keeps_current_session_tool(modern_window, app):
    click_rail(modern_window, "Height")
    modern_window.controllers.height.set("radius", 40)
    assert switch(modern_window, app, "legacy") == (True, "")
    hub = modern_window.controllers
    hub.session_controller.set("tool", "Paint texture")
    hub.texture.set("radius", 33)
    changes = []
    hub.session_controller.changed.connect(changes.append)
    assert switch(modern_window, app, "modern") == (True, "")
    shell = modern_window.shell
    assert hub.tool() == "Paint texture" and hub.texture.get("radius") == 33
    assert hub.height.get("radius") == 40 and shell.rail_buttons["Texture"].isChecked()
    assert shell.right_panel.controller_id == "texture" and "tool" not in changes
    assert shell.restore_layout(QByteArray(json.dumps({"version": 1, "entry": "Height"}).encode("utf-8")))
    assert hub.tool() == "Paint texture" and "tool" not in changes


def test_new_modern_restores_pin_tab_and_current_tool_without_activation(modern_window):
    from tededit.ui.shells.modern import ModernShell
    window = modern_window
    click_rail(window, "Water")
    window.shell.right_panel.pin(True)
    window.shell.right_panel.tabs.setCurrentWidget(window.shell.right_panel.layers)
    window.controllers.session_controller.set("tool", "Paint texture")
    layout = window.shell.save_layout()
    changes = []
    window.controllers.session_controller.changed.connect(changes.append)
    candidate = ModernShell(window)
    candidate.build()
    try:
        assert candidate.restore_layout(layout)
        assert candidate.right_panel.pinned and candidate.right_panel.controller_id == "water"
        assert candidate.right_panel.current_tab() == "Layers"
        assert candidate.rail_buttons["Texture"].isChecked()
        assert window.controllers.tool() == "Paint texture" and "tool" not in changes
        before = candidate.save_layout()
        assert not candidate.restore_layout(QByteArray(b'{"version":1,"details":"invalid"}'))
        assert candidate.save_layout() == before and "tool" not in changes
    finally:
        candidate.retire()


@pytest.mark.parametrize("key", ["height.radius", "water.table_height"])
def test_text_entry_keeps_viewport_keys(modern_window, land_map, key, app):
    click_rail(modern_window, "Height" if key.startswith("height") else "Water")
    control = modern_window.shell.right_panel.controls[key]
    field = control.draft_focus_widget() if hasattr(control, "draft_focus_widget") else control.lineEdit()
    field.setFocus()
    hub = modern_window.controllers
    tool, camera = hub.tool(), hub.camera.current()
    radius = hub.height.get("radius")
    field.selectAll()
    QTest.keyClicks(field, "12[]")
    for keycode in (Qt.Key.Key_Home, Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Space):
        QTest.keyClick(field, keycode)
    from tededit.camera_math import same_pose
    assert hub.tool() == tool and same_pose(hub.camera.current(), camera)
    assert hub.height.get("radius") == radius and not hub.camera._held
    assert not modern_window.view_host.shortcut_owner().isAncestorOf(field)


@pytest.mark.parametrize("shell", ["modern", "legacy"])
def test_refresh_camera_and_palette_never_decode_the_map(modern_window, land_map, monkeypatch, app, shell):
    from collections import Counter
    from tededit import kernel
    from tededit.document import MapDocument
    from tededit.d3d.camera import EditorCamera
    counts = Counter()
    # Warm all delivered details once, then pin every refresh/navigation path.
    for name in ("Height", "Texture", "Passability", "Water"):
        click_rail(modern_window, name)
    if shell == "legacy":
        assert switch(modern_window, app, shell) == (True, "")
    def count(owner, name):
        original = getattr(owner, name)
        def wrapped(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)
        monkeypatch.setattr(owner, name, wrapped)
    for name in ("parse_readonly", "encode", "stage_object_operations", "stage_operations", "env_count", "current_env"):
        if hasattr(kernel, name):
            count(kernel, name)
    count(kernel.import_kernel_module("ted_format"), "parse")
    count(type(land_map.tree), "to_bytes")
    prop = MapDocument.preview_bytes
    def preview(doc):
        counts["preview_bytes"] += 1
        return prop.fget(doc)
    monkeypatch.setattr(MapDocument, "preview_bytes", property(preview))
    count(MapDocument, "environment_count")
    count(MapDocument, "current_environment")
    for _ in range(3):
        modern_window.shell.binder.refresh()
        modern_window.binder.refresh()
        if shell == "modern":
            modern_window.shell._refresh_overlays()
        modern_window.view_host.camera_changed.emit(EditorCamera((200, 200, 0), 80, 0, 500))
    modern_window.open_palette()
    modern_window.command_palette.query.setText("height")
    assert not +counts


@pytest.mark.parametrize("source", ["modern", "legacy"])
@pytest.mark.parametrize("texts", [("12.5", "0.6"), ("-", "1"), ("12.5", "-")])
def test_construction_failure_preserves_unfinished_source_text(modern_window, land_map, app, source, texts):
    window = modern_window
    if source == "legacy":
        assert switch(window, app, source) == (True, "")
    def water_field(name):
        if source == "modern":
            window.shell.activate_entry("Water")
            control = window.shell.right_panel.controls["water."+name]
            return control.draft_focus_widget() if hasattr(control, "draft_focus_widget") else control.lineEdit()
        return window.settings_dock.editors[window.controllers.water.field_for(name)].spins[0].lineEdit()
    editors = [water_field(name) for name in ("table_height", "opacity")]
    for editor, text in zip(editors, texts):
        editor.selectAll()
        QTest.keyClicks(editor, text)
    before = land_map.preview_bytes, land_map.history.labels
    raw = [editor.text() for editor in editors]
    window.interface_switcher.faults["construction"] = "construction refused"
    assert not switch(window, app, "legacy" if source == "modern" else "modern")[0]
    assert window.shell.name == source and [editor.text() for editor in editors] == raw
    assert (land_map.preview_bytes, land_map.history.labels) == before


@pytest.mark.parametrize("source", ["modern", "legacy"])
@pytest.mark.parametrize("stage", ["binding", "layout", "initialization", "rendering", "timeout"])
def test_post_commit_failure_retains_water_drafts_once(modern_window, land_map, app, fake_3d, source, stage, monkeypatch):
    window = modern_window
    if source == "legacy":
        assert switch(window, app, source, workspace="3d") == (True, "")
    else:
        window.shell.activate_entry("Water")
    opacity_text: str = "60%" if source == "modern" else "0.6"
    for name, text in (("table_height", "12.5"), ("opacity", opacity_text)):
        if source == "modern":
            control = window.shell.right_panel.controls["water."+name]
            editor = control.draft_focus_widget() if hasattr(control, "draft_focus_widget") else control.lineEdit()
        else:
            editor = window.settings_dock.editors[window.controllers.water.field_for(name)].spins[0].lineEdit()
        editor.selectAll()
        QTest.keyClicks(editor, text)
    window.interface_switcher.finished.disconnect(window.renderer_recovery._switch_finished)
    if stage == "rendering":
        from PySide6.QtCore import QTimer
        original_present = window.terrain_view.expect_first_present
        monkeypatch.setattr(window.terrain_view, "expect_first_present", lambda: QTimer.singleShot(
            0, lambda: window.interface_switcher.pending.failed_slot("render refused")))
    elif stage == "timeout":
        fake_3d.present_after_ms = None
        window.interface_switcher.timeout_ms = 10
    else:
        window.interface_switcher.faults[stage] = "switch refused"
    destination = "legacy" if source == "modern" else "modern"
    assert not switch(window, app, destination, workspace="3d")[0]
    assert window.shell.name == source
    assert window.controllers.water.get("table_height") == 12.5
    assert window.controllers.water.get("opacity") == pytest.approx(.6)
    assert len(land_map.history.labels) == 2
    window.interface_switcher.faults.clear()
    if stage == "rendering":
        monkeypatch.setattr(window.terrain_view, "expect_first_present", original_present)
    fake_3d.fail_on_present, fake_3d.present_after_ms = None, 0
    result = switch(window, app, destination, workspace="3d")
    assert result[0], result[1]
    assert len(land_map.history.labels) == 2
    assert land_map.undo() and land_map.undo()


def test_placement_and_overflow_focus_named_editors(modern_window, app):
    from tededit.controllers.terrain import HEIGHT_TOOLS
    window = modern_window
    window.resize(1024, 768)
    for name in ("Height", "Texture", "Passability", "Water"):
        click_rail(window, name)
        bar, details = window.shell.context_bar, window.shell.right_panel
        from tededit.ui.shells.context_bar import shared_detail_keys
        from tededit.ui.shells.right_panel import lazy_pending
        expected = {key for key, (controller, setting) in window.controllers.registry.settings()
                    if controller.id == name.lower() and not lazy_pending(controller, setting)}             | set(shared_detail_keys(name.lower()))
        assert set(details.controls) == expected
        bar._fit_to_width()
        for action in bar.more_menu.actions():
            if not action.isEnabled():
                assert action.toolTip()
                continue
            action.trigger()
            app.processEvents()
            control = details.controls[action.objectName()]
            focus = control.draft_focus_widget() if hasattr(control, "draft_focus_widget") else control
            assert (focus.hasFocus() or control is window.focusWidget() or
                    control.isAncestorOf(window.focusWidget()))


@pytest.mark.parametrize("cid", ["height.load_png", "height.export_png", "materials.load", "materials.save"])
def test_modern_parameterized_buttons_cancel_without_edit(modern_window, land_map, monkeypatch, cid):
    from PySide6.QtWidgets import QFileDialog, QPushButton
    click_rail(modern_window, "Height" if cid.startswith("height") else "Texture")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: ("", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: ("", ""))
    before = land_map.preview_bytes, land_map.history.labels
    button = modern_window.shell.right_panel.findChild(QPushButton, cid)
    assert button is not None
    button.click()
    assert (land_map.preview_bytes, land_map.history.labels) == before


def test_modern_material_buttons_load_save_undo(modern_window, land_map, tem_file, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QPushButton
    from tededit import kernel
    click_rail(modern_window, "Texture")
    before = land_map.preview_bytes
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tem_file), ""))
    modern_window.shell.right_panel.findChild(QPushButton, "materials.load").click()
    module = kernel.import_kernel_module("ted_materialsets")
    expected = module.load_tem(before, tem_file.read_bytes())
    assert land_map.preview_bytes == expected and len(land_map.history.labels) == 1
    output = tmp_path / "saved.tem"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(output), ""))
    modern_window.shell.right_panel.findChild(QPushButton, "materials.save").click()
    assert module.load_tem(before, output.read_bytes()) == expected
    assert land_map.undo() and land_map.preview_bytes == before


def test_modern_png_buttons_load_export(make_window, app, height_map, monkeypatch, tmp_path):
    import numpy as np
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QFileDialog, QPushButton
    from test_ui_height_map import png
    window = make_window()
    doc = height_map[0]
    window.show_document(doc)
    assert switch(window, app, "modern")[0]
    click_rail(window, "Height")
    window.controllers.height.set("height_min", 0)
    window.controllers.height.set("height_max", 100)
    path = png(tmp_path, [[0, 255, 85], [170, 0, 255]])
    before = doc.heights.copy()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    window.shell.right_panel.findChild(QPushButton, "height.load_png").click()
    assert not np.array_equal(doc.heights, before) and doc.history.labels == ("Load height map",)
    output = tmp_path / "export.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(output), ""))
    window.shell.right_panel.findChild(QPushButton, "height.export_png").click()
    image = QImage(str(output))
    assert (image.width(), image.height()) == (doc.width, doc.height)


@pytest.mark.parametrize("cid", ["height.load_png", "materials.load"])
def test_modern_invalid_file_buttons_are_atomic(modern_window, land_map, monkeypatch, tmp_path, cid):
    from PySide6.QtWidgets import QFileDialog, QPushButton
    click_rail(modern_window, "Height" if cid.startswith("height") else "Texture")
    before = land_map.preview_bytes, land_map.history.labels
    invalid = tmp_path / "invalid.dat"
    invalid.write_bytes(b"invalid content")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(invalid), ""))
    modern_window.shell.right_panel.findChild(QPushButton, cid).click()
    assert modern_window.statusBar().currentMessage()
    assert (land_map.preview_bytes, land_map.history.labels) == before


def test_modern_buttons_locked_import_and_denied_resize(modern_window, map_with_locked_slot, tem_file, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QMessageBox, QPushButton
    from test_ui_height_map import png
    window = modern_window
    before = map_with_locked_slot.preview_bytes, map_with_locked_slot.history.labels
    click_rail(window, "Texture")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tem_file), ""))
    window.shell.right_panel.findChild(QPushButton, "materials.load").click()
    assert f"Layer {LOCKED} is locked" in window.statusBar().currentMessage()
    click_rail(window, "Height")
    path = png(tmp_path, [[0, 255], [255, 0]])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.No)
    window.shell.right_panel.findChild(QPushButton, "height.load_png").click()
    assert (map_with_locked_slot.preview_bytes, map_with_locked_slot.history.labels) == before
