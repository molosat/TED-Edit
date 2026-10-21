"""Offscreen registry-generated settings dock and shipped-map smoke check."""

import math
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QAbstractSpinBox, QLineEdit

from tededit import fields, kernel
from tededit.document import MapDocument
from tededit.gamedata import GameData, find_game_roots
from tededit.ui.settings_dock import FieldEditor, SettingsDock
from test_settings import settings_map, space_settings_map, fx


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dock(app, settings_map):
    widget = SettingsDock()
    widget.configure(settings_map[0])
    widget.show()
    app.processEvents()
    yield widget
    widget.configure(None)
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_build_edit_spin_colour_string_and_undo(dock, settings_map, monkeypatch):
    doc, raw = settings_map
    assert set(dock.editors) == {spec.name for spec in fields.list_fields(doc)}
    pitch = dock.editors["camera.pitch"]
    pitch.spins[0].setValue(75)
    pitch.spins[0].editingFinished.emit()
    assert fields.read_value(doc, "camera.pitch") == 75
    assert len(doc.history.labels) == 1
    assert "camera.pitch" in pitch.spins[0].toolTip() and "cited" in pitch.toolTip()
    colour = dock.editors["env.sun_diffuse"]
    colour.colour.click()                                   # the live-preview dialog (I11)
    colour.colour_dialog.setCurrentColor(QColor(10, 20, 30))
    colour.colour_dialog.accept()
    assert fields.read_value(doc, "env.sun_diffuse", {"env": 0}) == pytest.approx((10/255, 20/255, 30/255))
    assert len(doc.history.labels) == 2
    string = dock.editors["map.name"]
    string.line.setText("Changed map")
    string.line.editingFinished.emit()
    assert fields.read_value(doc, "map.name") == "Changed map"
    assert len(doc.history.labels) == 3
    assert doc.undo() and string.line.text() == "Fixture"
    assert doc.undo() and colour.spins[0].value() == pytest.approx(.25*255)
    assert doc.undo() and pitch.spins[0].value() == 50
    assert doc.preview_bytes == raw and not doc.dirty
    assert doc.redo() and pitch.spins[0].value() == 75


def test_target_switching_unset_enum_and_limits(dock, settings_map):
    doc, _ = settings_map
    group = "Environment/Lighting"
    dock.selectors[group].setCurrentIndex(1)
    editor = dock.editors["env.sun_intensity"]
    editor.spins[0].setValue(.375)
    editor.spins[0].editingFinished.emit()
    assert fields.read_value(doc, "env.sun_intensity", {"env": 1}) == .375
    assert fields.read_value(doc, "env.sun_intensity", {"env": 0}) == .25
    layers = dock.selectors["Layer materials"]
    layers.setCurrentIndex(1)
    layer = dock.editors["terrain.layer_color"]
    layer.line.setText("Texture")
    layer.line.editingFinished.emit()
    assert layers.currentData() == {"slot": 1}
    assert layers.currentText() == "1: Texture"
    assert doc.layer_names[1] == "Texture"
    doc.undo()
    assert layers.currentText() == "1: FIXTURE" and doc.layer_names[1] == "FIXTURE"
    sky = dock.editors["env.skydome_secondary"]
    assert sky.line.maxLength() == 254
    sky.unset.click()
    assert fields.read_field(doc, sky.spec.name, {"env": 0}).state == "unset"
    assert not sky.line.isEnabled() and sky.unset.isEnabled()
    doc.undo()
    assert sky.line.text() == "FIXTURE" and sky.line.isEnabled()
    enum = dock.editors["map.faction_owner"]
    enum.combo.setCurrentIndex(enum.combo.findData("Empire"))
    enum.combo.activated.emit(enum.combo.currentIndex())
    assert fields.read_value(doc, enum.spec.name) == "Empire"
    assert dock.editors["terrain.layer_shininess"].spins[0].maximum() == 256
    assert dock.editors["map.num_players"].spins[0].maximum() == 0xFFFFFFFF


def test_non_integer_rgb_component_is_preserved(dock, settings_map):
    doc, _ = settings_map
    doc.set_field("env.sun_diffuse", {"env": 0}, (.123456, .234567, .345678))
    before = fields.read_value(doc, "env.sun_diffuse", {"env": 0})
    editor = dock.editors["env.sun_diffuse"]
    editor.spins[0].setValue(20)
    editor.spins[0].editingFinished.emit()
    after = fields.read_value(doc, "env.sun_diffuse", {"env": 0})
    assert after[0] == pytest.approx(20/255) and after[1:] == before[1:]


@pytest.mark.parametrize("radians", [.25, -1.234567, 1e-30, 1e20])
def test_radians_display_exact_f32_round_trip(dock, settings_map, radians):
    doc, _ = settings_map
    doc.set_field("env.sun_z", {"env": 0}, math.degrees(radians))
    before = doc.preview_bytes
    labels = doc.history.labels
    editor = dock.editors["env.sun_z"]
    assert "degrees" in editor.spins[0].suffix()
    assert editor.spins[0].value() == pytest.approx(fields.read_value(doc, "env.sun_z", {"env": 0}))
    editor.spins[0].editingFinished.emit()
    assert doc.preview_bytes == before and doc.history.labels == labels


def test_read_only_rows_and_document_disable_controls(dock, settings_map, monkeypatch):
    doc, _ = settings_map
    for name in ("env.name", "terrain.cloud_texture", "map.world_width", "map.world_height"):
        assert not dock.editors[name].isEnabled()
    monkeypatch.setattr(MapDocument, "editable", property(lambda self: False))
    dock.refresh()
    assert all(not editor.isEnabled() for editor in dock.editors.values())
    assert all(not selector.isEnabled() for selector in dock.selectors.values())
    assert all(not control.isEnabled() for control in dock.findChildren(QAbstractSpinBox))
    with pytest.raises(kernel.WriteRefusal, match="unavailable"):
        doc.set_field("camera.pitch", None, 75)


def test_invalid_string_reports_kernel_error_without_history(dock, settings_map):
    doc, raw = settings_map
    editor = dock.editors["terrain.layer_color"]
    editor.line.setText("\u2603")
    editor.line.editingFinished.emit()
    assert doc.preview_bytes == raw and not doc.history.labels
    assert "ConstraintViolation" in dock.notice.text()
    assert editor.line.text() == "FIXTURE"


def test_callbacks_detach_when_switching_documents(dock, settings_map):
    doc, _ = settings_map
    assert dock.refresh in doc.callbacks
    dock.configure(MapDocument.from_bytes(fx.space_map(), "space.ted"))
    assert dock.refresh not in doc.callbacks
    assert not dock.editors["camera.pitch"].isEnabled()


@pytest.mark.parametrize("replacement", ["none", "other"])
def test_reconfigure_ignores_focus_out_from_retiring_editors(dock, settings_map, monkeypatch, replacement):
    # Revert (Ctrl+R) with a Settings field focused: replacing the page moves
    # focus off the old editor, and its editingFinished must not commit
    # against the document being swapped in (or against no document).
    doc, raw = settings_map
    retiring = dock.editors["map.name"]
    layout = dock.editor._layout   # the shared editor swaps its page in this layout
    original = layout.removeWidget
    detached = []

    def remove_widget(widget):
        retiring.commit()   # the editingFinished slot; called directly so a failure raises here
        detached.append(True)
        return original(widget)

    monkeypatch.setattr(layout, "removeWidget", remove_widget)
    other = MapDocument.from_bytes(raw, "other.ted") if replacement == "other" else None
    dock.configure(other)
    assert detached == [True]
    assert not doc.history.labels and not doc.dirty
    if other is not None:
        assert not other.history.labels and not other.dirty
        assert dock.editors["map.name"].line.text() == "Fixture"


def test_space_settings_controls_and_environment_selector(dock, settings_map, space_settings_map):
    land, _ = settings_map
    land_only = next(spec for spec in fields.list_fields(land) if spec.name == "env.weather")
    land_read = fields.read_field(land, land_only.name, {"env": 0})
    space, _ = space_settings_map
    dock.configure(space)
    assert dock.editors["env.sun_diffuse"].isEnabled()
    assert dock.editors["map.name"].isEnabled()
    assert not dock.editors["env.name"].isEnabled()
    assert "env.weather" not in dock.editors
    editor = FieldEditor(dock, land_only, land_read)
    editor.load(land_read)
    assert not editor.isEnabled()
    selector = dock.selectors["Environment/Lighting"]
    assert selector.isEnabled() and selector.count() == 2
    selector.setCurrentIndex(1)
    colour = dock.editors["env.sun_diffuse"]
    colour.spins[0].setValue(25)
    colour.spins[0].editingFinished.emit()
    assert fields.read_value(space, "env.sun_diffuse", {"env": 1})[0] == pytest.approx(25/255)
    assert fields.read_value(space, "env.sun_diffuse", {"env": 0})[0] == .25


def test_shipped_ryloth_from_meg_in_memory_builds_and_reads_all(app):
    roots = find_game_roots()
    if not roots:
        pytest.skip("No game install found via tededit.gamedata")
    data = None
    for root in roots:
        game = GameData(root)
        for name in game.list("DATA/*_MP_LAND_RYLOTH.TED"):
            source = game._source(name)
            if source is not None and source[1] is not None:
                data = game.read(name)
                break
        if data is not None:
            break
    if data is None:
        pytest.skip("Shipped _MP_LAND_RYLOTH not found in install MEGs")
    doc = MapDocument.from_bytes(data, "_MP_LAND_RYLOTH.TED")
    dock = SettingsDock()
    try:
        dock.configure(doc)
        assert doc.editable and dock.editors
        for spec in fields.list_fields(doc):
            for target in spec.targets:
                fields.read_value(doc, spec.name, target)
                assert fields.read_field(doc, spec.name, target).state in {
                    "value", "unset", "absent", "unknown", "ambiguous"}
    finally:
        dock.configure(None)
        dock.close()
        dock.deleteLater()
