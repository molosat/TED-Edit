"""Schema controls and captured, atomic pending-input validation."""
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from tededit import fields
from tededit.controllers.schema import Choice, ValueState
from tededit.document import MapDocument
from tededit.ui.bindings import Binder
from tededit.ui.controls import build_control
from tededit.ui.main_window import MainWindow
from tededit.ui.settings_dock import SettingsDock, prepare_material_edit
from tededit.ui.theme import unthemed_widgets
from tededit.ui.theme.widgets import (ValueSlider, SearchableChoice, SegmentedControl,
                                      ToggleSwitch, SwatchStrip)
from editing_helpers import app, hub, flat_map, land_map, settings_map, material_map, mirror_map  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_shells import fake_3d, make_window, type_pending  # noqa: F401


@pytest.mark.parametrize("variant", ("dark", "light"))
def test_switch_caption_toggles_once(make_window: Callable[[], MainWindow], tmp_path: Path,
                                     app: QApplication, variant: str) -> None:
    window: MainWindow = make_window()
    window.show_document(mirror_map(tmp_path))
    assert switch(window, app, "modern")[0]
    shell = window.shell
    assert window.controllers.session_controller.set("theme", variant)
    panel = shell.right_panel
    panel.focus_details("height")
    panel.tabs.setCurrentWidget(panel.layers)
    controls_and_tabs: tuple[tuple[ToggleSwitch, QWidget, str], ...] = (
        (panel.check.controls["gameplay.check_on_save"], panel.check, "Check map on save"),
        (panel.gameplay.balance_controls["gameplay.balance_paths"], panel.gameplay, "Show paths"),
        (panel.gameplay.bounds_handles, panel.gameplay, "Drag playable bounds"),
        (panel.layer_controls["view.height_visible"], panel.layers, "Height"),
        (panel.controls["height.build_up"], panel.details, "Build up while held"),
    )
    for control in shell.root.findChildren(ToggleSwitch):
        caption: QLabel = control.findChild(QLabel, "switchCaption")
        assert caption is not None and caption.isVisibleTo(control)
        assert caption.text() == control.accessibleName()
        assert caption.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert caption.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        assert control.focusPolicy() & Qt.FocusPolicy.TabFocus

    for control, tab, expected_caption in controls_and_tabs:
        panel.tabs.setCurrentWidget(tab)
        app.processEvents()
        caption = control.findChild(QLabel, "switchCaption")
        assert caption is not None and caption.isVisible() and caption.text() == expected_caption
        assert control.isEnabled(), control.statusTip()
        committed = QSignalSpy(control.committed)
        initial: bool = control.binding_value()
        caption_center = caption.mapTo(control, caption.rect().center())
        QTest.mouseClick(control, Qt.MouseButton.LeftButton, pos=caption_center)
        assert committed.count() == 1 and control.binding_value() is not initial
        control.setFocus()
        QTest.keyClick(control, Qt.Key.Key_Space)
        assert committed.count() == 2 and control.binding_value() is initial

    panel.tabs.setCurrentWidget(panel.layers)
    arrival: ToggleSwitch = panel.layer_controls["view.arrival_visible"]
    assert not arrival.isEnabled() and arrival.statusTip() == "Space maps only"


@pytest.fixture
def controls(hub):
    root = QWidget()
    binder = Binder(hub.registry)
    scope = binder.scope(root)
    def build(key):
        return build_control(scope, key, hub.registry.setting(key)[1], root)
    yield root, binder, build
    binder.release()
    root.deleteLater()


@pytest.mark.parametrize("key,cls", [("height.radius", ValueSlider), ("height.shape", SearchableChoice),
    ("texture.mode", SegmentedControl), ("height.build_up", ToggleSwitch), ("texture.slot", SwatchStrip)])
def test_generator_picks_control(controls, key, cls):
    root, _, build = controls
    assert isinstance(build(key), cls)
    assert unthemed_widgets(root.children()[-1]) == []


def test_a_searchable_choice_list_keeps_its_rows_and_restyles_without_measuring_each(app):
    """One-line text items in one font: the list may skip measuring every
    item again at each style change (2222 object types cost about 135 ms a
    reparent natively), and every label still reads in full: the popup
    opens as wide as the longest label, wherever it sits in the list."""
    from PySide6.QtWidgets import QStyleFactory
    longest = "Empire_Upgrade_Ground_Heavy_Vehicle_Factory_Shield_Level_Three"
    choices = tuple(Choice(i, longest if i == 200 else f"Type {i:04d}" + "x" * (i % 37)) for i in range(400))
    widget = SearchableChoice(choices)
    view = widget.combo.view()
    assert view.uniformItemSizes()
    widget.setStyle(QStyleFactory.create("Fusion"))
    widget.show()
    widget.combo.showPopup()
    app.processEvents()
    heights = {view.visualRect(widget.combo.model().index(row, 0)).height() for row in (0, 1, 36, 399)}
    assert len(heights) == 1 and heights.pop() > 0
    assert [widget.combo.itemText(row) for row in range(400)] == [choice.label for choice in choices]
    assert widget.combo.width() < view.fontMetrics().horizontalAdvance(longest)
    index = widget.combo.model().index(200, 0)
    view.scrollTo(index)
    app.processEvents()
    rect = view.visualRect(index)
    assert rect.left() >= 0 and rect.right() < view.viewport().width()
    assert rect.width() >= view.sizeHintForIndex(index).width() > view.fontMetrics().horizontalAdvance(longest)
    widget.combo.hidePopup()
    widget.deleteLater()


def test_a_searchable_choice_popup_measures_again_on_another_screen_density(app, monkeypatch):
    """The widest-row measurement is kept while the font and the screen's
    density stay; a window moved to another density measures again."""
    from PySide6.QtCore import QSize
    widget = SearchableChoice(tuple(Choice(i, f"Type {i}") for i in range(5)))
    widget.show()
    combo, view = widget.combo, widget.combo.view()
    combo.showPopup()
    app.processEvents()
    combo.hidePopup()
    base = view.minimumWidth()
    monkeypatch.setattr(view, "sizeHintForIndex", lambda index: QSize(base + 300, 10))
    combo.showPopup()
    combo.hidePopup()
    assert view.minimumWidth() == base
    ratio = combo.devicePixelRatioF()
    monkeypatch.setattr(combo, "devicePixelRatioF", lambda: ratio + 1)
    combo.showPopup()
    combo.hidePopup()
    assert view.minimumWidth() >= base + 300
    widget.deleteLater()


def type_draft(control, text):
    editor = control.draft_focus_widget() if hasattr(control, "draft_focus_widget") else control.lineEdit()
    editor.selectAll()
    QTest.keyClicks(editor, text)


def test_composite_drafts_capture_raw_text_and_refuse_all(controls, hub):
    _, binder, build = controls
    radius, strength = build("height.radius"), build("height.strength")
    type_draft(radius, "-")
    type_draft(strength, "0.6")
    invalid = binder.pending_invalid()
    assert invalid[0] is radius.draft_focus_widget()
    assert hub.height.get("radius") == 100 and hub.height.get("strength") == 1
    type_draft(radius, "12.5")
    assert binder.pending_invalid() is None
    binder.commit_pending()
    assert hub.height.get("radius") == 12.5 and hub.height.get("strength") == .6


@pytest.mark.parametrize("same", [False, True])
def test_duplicate_drafts_conflict_or_coalesce(controls, hub, same):
    _, binder, build = controls
    first, second = build("height.radius"), build("height.radius")
    type_draft(first, "12.5")
    type_draft(second, "12.5" if same else "13")
    changed = []
    hub.height.changed.connect(changed.append)
    invalid = binder.pending_invalid()
    if same:
        assert invalid is None and len(binder._prepared) == 1
        binder.commit_pending()
        assert changed.count("radius") == 1
    else:
        assert invalid[0] is second.draft_focus_widget()
        assert "Conflicting pending values" in invalid[2]
        assert hub.height.get("radius") == 100


def test_mixed_state_shows_indeterminate_until_explicit_edit(controls, hub):
    _, _, build = controls
    control = build("height.radius")
    control.set_value_state(ValueState.MIXED)
    assert control.property("valueState") == "mixed" and control.text() == ""
    control.set_text("12")
    control.finish()
    assert hub.height.get("radius") == 12
    assert control.property("valueState") == "concrete"


def test_water_drafts_freeze_both_values_before_refresh(controls, hub, land_map):
    _, binder, build = controls
    a, b = build("water.table_height"), build("water.opacity")
    type_draft(a, "12.5")
    type_draft(b, "0.6")
    assert binder.pending_invalid() is None
    binder.commit_pending()
    assert fields.read_value(land_map, "terrain.water_table_height") == 12.5
    assert fields.read_value(land_map, "terrain.water_opacity") == pytest.approx(.6)
    assert len(land_map.history.labels) == 2


def test_record_float_unfinished_text_survives_sibling_refresh(controls, hub, land_map):
    _, binder, build = controls
    control = build("water.table_height")
    type_draft(control, "12.5")
    hub.water.set("opacity", .6)
    assert control.lineEdit().text() == "12.5"
    assert binder.pending_invalid() is None
    binder.commit_pending()
    assert hub.water.get("table_height") == 12.5 and len(land_map.history.labels) == 2


@pytest.mark.parametrize("cls", [SearchableChoice, SegmentedControl, SwatchStrip])
def test_choices_keep_stable_values_and_reasons(app, cls):
    widget = cls((Choice(7, "Seven"), Choice(2, "Two")))
    widget.set_binding_value(7)
    signals = []
    widget.committed.connect(lambda: signals.append(1))
    choices = (Choice(2, "Renamed"), Choice(7, "Imported", False, "Locked"))
    widget.replace_choices(choices, 7)
    assert widget.binding_value() == 7 and widget.choice_items() == choices
    assert not signals
    widget.deleteLater()


def test_escape_restores_composite_draft(controls, hub):
    _, _, build = controls
    widget = build("height.radius")
    type_draft(widget, "23")
    QTest.keyClick(widget.draft_focus_widget(), Qt.Key.Key_Escape)
    assert hub.height.get("radius") == 100 and float(widget.text()) == 100


def test_preview_composite_finishes_once_and_escape_restores(app):
    from test_ui_bindings import bound
    from tededit.controllers.schema import CommitPolicy, Setting
    widget = ValueSlider(0, 100, 2)
    controller, binder = bound(Setting("value", float, 10., "Value", "Test", 0,
        commit_policy=CommitPolicy.PREVIEW), widget)
    binder.bind(widget, "sample.value")
    widget.set_text("12")
    assert controller.get("value") == 12
    widget.finish()
    assert controller.calls[-1] == ("commit", "value")
    QTest.keyClick(widget.inner, Qt.Key.Key_Escape)
    assert controller.get("value") == 12
    widget.set_text("15")
    QTest.keyClick(widget.inner, Qt.Key.Key_Escape)
    assert controller.get("value") == 12 and float(widget.text()) == 12
    binder.release()


def test_explicit_composite_keeps_captured_value_across_resync(app):
    from test_ui_bindings import bound
    from tededit.controllers.schema import CommitPolicy, Setting
    widget = ValueSlider(0, 100, 2)
    controller, binder = bound(Setting("value", float, 10., "Value", "Test", 0,
        commit_policy=CommitPolicy.EXPLICIT), widget)
    binder.bind(widget, "sample.value")
    widget.set_text("12")
    widget.finish()
    binder.suspend()
    binder.resume()
    binder.refresh()
    assert float(widget.text()) == 12 and controller.get("value") == 10
    assert binder.pending_invalid() is None
    binder.commit_pending()
    assert controller.get("value") == 12
    binder.release()


def test_factory_material_fields_freeze_slot_on_finish(app, tmp_path, material_map):
    from tededit.document import MapDocument
    from tededit.controllers import Controllers
    from tededit.session import Session
    from tededit import kernel
    _, raw = material_map
    doc = MapDocument.from_bytes(raw, tmp_path / "materials.ted")
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.environment.configure(doc)
    hub.session_controller.set("tool", "Paint texture")
    hub.texture.set("slot", 2)
    root, binder = QWidget(), Binder(hub.registry)
    bundle = build_control(binder.scope(root), "texture.layer_material", hub.texture.setting("layer_material"), root)
    editor = bundle.editors["terrain.layer_shininess"]
    old7 = fields.read_value(doc, "terrain.layer_shininess", {"slot": 7})
    spin = editor.spins[0]
    spin.lineEdit().selectAll()
    QTest.keyClicks(spin.lineEdit(), "64")
    hub.texture.set("slot", 7)
    spin.editingFinished.emit()
    assert fields.read_value(doc, "terrain.layer_shininess", {"slot": 2}) == 64
    assert fields.read_value(doc, "terrain.layer_shininess", {"slot": 7}) == old7
    assert len(doc.history.labels) == 1
    assert doc.undo()
    binder.release()
    root.deleteLater()


def test_record_float_control_commits_once_on_editing_finished(controls, land_map):
    _, _, build = controls
    control = build("water.table_height")
    type_draft(control, "7")
    QTest.keyClick(control, Qt.Key.Key_Return)
    assert fields.read_value(land_map, "terrain.water_table_height") == 7
    assert len(land_map.history.labels) == 1


def test_water_colour_dialog_cancel_does_not_preview(controls, land_map):
    from PySide6.QtGui import QColor
    _, _, build = controls
    control = build("water.color_1")
    before = land_map.preview_bytes, land_map.history.labels
    control.choose_colour()
    control.dialog.setCurrentColor(QColor(10, 20, 30))      # previews the view, never the document
    control.dialog.reject()
    assert (land_map.preview_bytes, land_map.history.labels) == before and not land_map.colour_overrides


def test_generated_choice_refresh_after_material_load_and_undo(app, material_map):
    from tededit.controllers import Controllers
    from tededit.session import Session
    from tededit import kernel
    from test_materialsets import incoming_tem
    doc, raw = material_map
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.environment.configure(doc)
    hub.session_controller.set("tool", "Paint texture")
    hub.texture.set("slot", 7)
    root, binder = QWidget(), Binder(hub.registry)
    scope = binder.scope(root)
    swatches = build_control(scope, "texture.slot", hub.texture.setting("slot"), root)
    bundle = build_control(scope, "texture.layer_material", hub.texture.setting("layer_material"), root)
    doc.load_material_set(incoming_tem(raw))
    hub.texture.refresh()
    bundle.refresh()
    assert swatches.binding_value() == 7
    assert [c.value for c in swatches.choice_items()] == [0, 7, 63]
    assert next(c.label for c in swatches.choice_items() if c.value == 7).endswith("IMPORTED_7")
    # A refreshed imported value is a model update, never an unfinished old draft.
    assert bundle.prepare_pending() == []
    assert doc.undo()
    hub.texture.refresh()
    bundle.refresh()
    assert swatches.binding_value() == 7 and len(swatches.choice_items()) == 64
    assert bundle.prepare_pending() == []
    binder.release()
    root.deleteLater()


def test_swatch_click_commits_the_clicked_slot(controls, hub):
    _, _, build = controls
    hub.session_controller.set("tool", "Paint texture")
    control = build("texture.slot")
    expected = control.choice_items()[1].value
    control.buttons[1].click()
    assert hub.texture.get("slot") == expected and control.binding_value() == expected


def test_slider_keyboard_commits_value_once(controls, hub):
    _, _, build = controls
    control = build("height.radius")
    calls = []
    hub.height.changed.connect(lambda name: calls.append(name))
    QTest.keyClick(control.slider, Qt.Key.Key_Right)
    assert hub.height.get("radius") == control.binding_value() > 100
    assert calls.count("radius") == 1


def test_slider_escape_cancels_drag_before_release(controls, hub):
    _, _, build = controls
    control = build("height.radius")
    control.slider.setSliderDown(True)
    control.slider.setValue(200)
    assert control.capture_draft("height.radius") is not None
    QTest.keyClick(control.slider, Qt.Key.Key_Escape)
    control.slider.setSliderDown(False)
    assert hub.height.get("radius") == 100 and float(control.text()) == 100
    assert control.capture_draft("height.radius") is None


@pytest.fixture(autouse=True)
def retire_widgets(app):
    yield
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def source_settings(window, app, direction):
    if direction == "modern":
        assert switch(window, app, "modern") == (True, "")
        # Environment is intentionally deferred in Modern. Use its real
        # retained editor adapters with the active transaction's Binder.
        dock = SettingsDock(window, controllers=window.controllers, binder=window.shell.binder)
        dock.hide()
    else:
        dock = window.settings_dock
        dock.ensure_built()
    return dock


@pytest.mark.parametrize("direction", ["legacy", "modern"])
@pytest.mark.parametrize("rollback", [False, True])
@pytest.mark.parametrize("family", ["material", "environment"])
def test_pending_bundle_different_fields(make_window, material_map, app, direction, rollback, family):
    window = make_window()
    doc, _ = material_map
    window.show_document(doc)
    dock = source_settings(window, app, direction)
    if family == "material":
        dock.selectors["Layer materials"].setCurrentIndex(2)
        names = ("terrain.layer_shininess", "terrain.layer_texture_scale")
        values, target = (64, 32), {"slot": 2}
        prepare = dock.prepare_material_pending
        untouched = tuple(fields.read_value(doc, name, {"slot": 3}) for name in names)
    else:
        names, values, target = ("env.sun_z", "env.dome1_tilt"), (90, 45), {"env": 0}
        prepare = dock.prepare_pending
    for name, value in zip(names, values):
        type_pending(dock.editors[name].spins[0], str(value))
    prepared = prepare()
    assert len(prepared) == 2
    assert {edit.identity.field for edit in prepared} == set(names)
    assert {edit.identity.target for edit in prepared} == {tuple(sorted(target.items()))}
    if rollback:
        window.interface_switcher.faults["initialization"] = "identity rollback"
    ok, message = switch(window, app, "modern" if direction == "legacy" else "legacy", workspace="3d")
    assert ok is not rollback
    if rollback:
        assert "identity rollback" in message
    assert tuple(fields.read_value(doc, name, target) for name in names) == pytest.approx(values)
    assert len(doc.history.labels) == 2
    if family == "material":
        assert tuple(fields.read_value(doc, name, {"slot": 3}) for name in names) == untouched
    assert doc.undo() and doc.undo()
    if direction == "modern":
        dock.release()
        dock.deleteLater()


@pytest.mark.parametrize("separation", ["fields", "targets", "documents"])
@pytest.mark.parametrize("direction", ["legacy", "modern"])
@pytest.mark.parametrize("rollback", [False, True])
def test_pending_equal_values_different_fields_or_targets(make_window, material_map, app,
                                                        separation, direction, rollback):
    window = make_window()
    doc, raw = material_map
    window.show_document(doc)
    dock = source_settings(window, app, direction)
    dock.selectors["Layer materials"].setCurrentIndex(2)
    first = dock.editors["terrain.layer_shininess"]
    type_pending(first.spins[0], "64")
    edits = dock.prepare_material_pending()
    if separation == "fields":
        second = dock.editors["terrain.layer_texture_scale"]
        type_pending(second.spins[0], "64")
        edits = dock.prepare_material_pending()
    else:
        # A second real editor retains an independent slot/document while the
        # first draft stays captured, as a sibling refresh during commit does.
        other = doc if separation == "targets" else MapDocument.from_bytes(raw, "other.ted")
        target = {"slot": 3 if separation == "targets" else 2}
        from tededit.ui.settings_dock import FieldEditor
        host = type("MaterialHost", (), {"document": other, "_loading": True,
                    "target": lambda self, spec: target})()
        second = FieldEditor(host, first.spec, fields.read_field(other, first.spec.name, target))
        second.load(fields.read_field(other, first.spec.name, target))
        type_pending(second.spins[0], "64")
        controller = window.controllers.texture
        if separation == "documents":
            from tededit.controllers import Controllers
            from tededit.session import Session
            hub = Controllers(Session())
            hub.session.set_document("map", other)
            hub.texture.configure(other)
            controller = hub.texture
        edits.append(prepare_material_edit(second.spins[0], controller,
                     first.spec.name, second.value(pending=True), document=other, target=target))
        window.shell.binder.register_editor("texture.layer_material", second,
                                           prepare=lambda: [edits[-1]])
    assert len(edits) == 2 and edits[0].identity != edits[1].identity
    assert [edit.value for edit in edits] == [64, 64]
    assert window.shell.validate_pending() is None
    assert {edit.identity for edit in window.shell.binder._prepared} == {edit.identity for edit in edits}
    if rollback:
        window.interface_switcher.faults["initialization"] = "identity rollback"
    ok, message = switch(window, app, "modern" if direction == "legacy" else "legacy", workspace="3d")
    assert ok is not rollback
    if rollback:
        assert "identity rollback" in message
    assert fields.read_value(doc, first.spec.name, {"slot": 2}) == 64
    second_identity = edits[1].identity
    assert fields.read_value(second_identity.document, second_identity.field,
                             dict(second_identity.target)) == 64
    assert len(doc.history.labels) == (1 if separation == "documents" else 2)
    if separation == "documents":
        assert len(other.history.labels) == 1
    if separation != "fields":
        second.deleteLater()
    if direction == "modern":
        dock.release()
        dock.deleteLater()


@pytest.mark.parametrize("matching", [False, True])
@pytest.mark.parametrize("direction", ["legacy", "modern"])
@pytest.mark.parametrize("rollback", [False, True])
def test_pending_duplicate_same_field_conflicts(make_window, material_map, app, matching, direction, rollback):
    window = make_window()
    doc, _ = material_map
    window.show_document(doc)
    first = source_settings(window, app, direction)
    second = SettingsDock(window, controllers=window.controllers, binder=window.shell.binder)
    # An alias bundle can expose the same kernel field under a different
    # registry key. Only the captured field identity determines duplication.
    second.binder.release()
    second.binder = window.shell.binder.scope(second)
    second.binder.register_editor("environment.fields", second,
        prepare=lambda: [replace(edit, key="environment.fields") for edit in second.prepare_material_pending()])
    for dock, value in ((first, 64), (second, 64 if matching else 65)):
        dock.selectors["Layer materials"].setCurrentIndex(2)
        type_pending(dock.editors["terrain.layer_shininess"].spins[0], str(value))
    before = doc.preview_bytes
    if rollback:
        window.interface_switcher.faults["initialization"] = "identity rollback"
    ok, message = switch(window, app, "modern" if direction == "legacy" else "legacy", workspace="3d")
    assert ok == (matching and not rollback)
    if matching:
        if rollback:
            assert "identity rollback" in message
        assert fields.read_value(doc, "terrain.layer_shininess", {"slot": 2}) == 64
        assert len(doc.history.labels) == 1
    else:
        assert "Conflicting pending values" in message
        assert doc.preview_bytes == before and not doc.history.labels
        focus = window.focusWidget()
        editor = second.editors["terrain.layer_shininess"].spins[0]
        assert focus is editor or focus is editor.lineEdit()
    second.release()
    second.deleteLater()
    if direction == "modern":
        first.release()
        first.deleteLater()


@pytest.mark.parametrize("direction", ["legacy", "modern"])
def test_invalid_duplicate_is_validated_before_coalescing(make_window, material_map, app, direction):
    window = make_window()
    doc, _ = material_map
    window.show_document(doc)
    first = source_settings(window, app, direction)
    second = SettingsDock(window, controllers=window.controllers, binder=window.shell.binder)
    for dock, text in ((first, "64"), (second, "-")):
        dock.selectors["Layer materials"].setCurrentIndex(2)
        type_pending(dock.editors["terrain.layer_shininess"].spins[0], text)
    before = doc.preview_bytes
    ok, message = switch(window, app, "modern" if direction == "legacy" else "legacy", workspace="3d")
    assert not ok and "invalid pending input" in message
    assert doc.preview_bytes == before and not doc.history.labels
    assert first.editors["terrain.layer_shininess"].spins[0].lineEdit().text() == "64"
    assert second.editors["terrain.layer_shininess"].spins[0].lineEdit().text() == "-"
    second.release()
    second.deleteLater()
    if direction == "modern":
        first.release()
        first.deleteLater()


def test_object_position_and_heading_have_separate_identities(make_window, settings_map):
    window = make_window()
    doc, _ = settings_map
    window.show_document(doc)
    window.controllers.session_controller.set("tool", "Select", force=True)
    window._set_selection([11])
    window.flush_chrome()
    dock = window.properties_dock
    type_pending(dock.x, "40")
    type_pending(dock.y, "40")
    type_pending(dock.heading, "40")
    edits = dock.prepare_pending()
    assert [edit.identity.field for edit in edits] == ["object.position", "object.heading"]
    assert [edit.value for edit in edits] == [(40, 40), 40]
    assert all(edit.identity.document is doc and edit.identity.target == (("objectid", 11),)
               for edit in edits)
    assert window.shell.validate_pending() is None
    window.shell.commit_pending()
    assert doc.object(11).position[:2] == (40, 40) and doc.object(11).rotation[2] == 40
    assert len(doc.history.labels) == 2


def test_cinematic_vector_is_one_captured_record_edit(make_window):
    from tededit.cinematic import CinematicDocument, codec

    window = make_window()
    doc = CinematicDocument(codec().new_tec(camera=[codec().PositionKey(frame=10),
                                                   codec().PositionKey(frame=20)]))
    dock = window.cinematics_dock
    dock.set_document(doc)
    record = doc.key(0, 0)
    for axis, text in ((0, "64"), (1, "65")):
        type_pending(dock.table.cellWidget(0, dock.columns.index(("position", axis))), text)
    type_pending(dock.table.cellWidget(0, dock.columns.index(("frame", None))), "30")
    edits = dock.prepare_pending()
    vector = next(edit for edit in edits if edit.identity.field == "position")
    assert len(edits) == 2 and vector.value == (64, 65, record.position[2])
    assert vector.identity.target == (("record", id(record)), ("slot", 0))
    assert window.shell.validate_pending() is None
    window.shell.commit_pending()
    assert doc.key(0, 1) is record and record.frame == 30 and record.position == vector.value
    assert len(doc._undo) == 2


def test_replay_frame_and_detail_adapters_share_record_identity(make_window):
    window = make_window()
    controller = window.controllers.events
    controller.new()
    doc = controller.document
    doc.add_entry("Move", 10, 0, [])
    dock = window.events_dock
    record = doc.entry(0)
    type_pending(dock.current_frame, "30")
    type_pending(dock.x, "64")
    type_pending(dock.y, "65")
    frame_edits, detail_edits = dock.prepare_frame_pending(), dock.prepare_pending()
    playback = next(edit for edit in frame_edits if edit.identity.document is None)
    frame = next(edit for edit in frame_edits if edit.identity.document is doc)
    position = next(edit for edit in detail_edits if edit.identity.field == "position")
    assert playback.identity.field == "events.frame" and playback.value == 30
    assert frame.identity.field == "frame" and frame.value == 30
    assert frame.identity.target == position.identity.target == (("record", id(record)),)
    assert position.value == (64, 65, record.position[2])
