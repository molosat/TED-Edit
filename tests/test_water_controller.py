"""Water records, real Legacy adapters and notification ownership."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from tededit import fields, kernel
from tededit.controllers.schema import CommitPolicy, StateSource
from editing_helpers import (app, fake_3d, make_window, flat_map, hub, legacy_window, settings_map,
                             land_map, make_editable_map)  # noqa: F401

WATER_NAMES = ("table_height", "render_mode", "opacity", "fallback_opacity", "edge_fade_depth",
    "edge_fade_opacity", "reflection_distortion", "refraction_distortion", "color_1", "color_2",
    "bump_high", "bump_low", "texture_2", "bump_scroll_size", "bump_scroll_tilt", "bump_scroll_velocity",
    "bump_scroll_direction", "water_scroll_size", "water_scroll_tilt", "water_scroll_velocity", "water_scroll_direction")


def test_water_settings_order_and_round_trip(hub, land_map):
    names = [s.name for s in sorted(hub.water.SETTINGS, key=lambda s: s.pane_order)]
    assert names == list(WATER_NAMES)
    hub.water.set("table_height", 12.5)
    assert fields.read_value(land_map, "terrain.water_table_height") == 12.5
    assert len(land_map.history.labels) == 1 and land_map.dirty
    land_map.undo(); assert hub.water.get("table_height") != 12.5


def test_water_keys_reachable_in_legacy_without_visual_change(legacy_window):
    assert {f"water.{n}" for n in WATER_NAMES} <= legacy_window.shell.reachable()


@pytest.mark.parametrize("name,text,value", [("table_height", "12.5", 12.5),
    ("bump_scroll_tilt", "90", 90), ("water_scroll_velocity", ".001", .001),
    ("bump_high", "WATER_A.TGA", "WATER_A.TGA"), ("render_mode", "Lava", "Lava"),
    ("color_1", ("10", "20", "30"), (10/255, 20/255, 30/255))])
def test_water_adapters_edit_undo_and_parked_resume(legacy_window, land_map, app, name, text, value):
    from test_ui_interface_switch import switch
    w = legacy_window; water = w.controllers.water; field = water.field_for(name)
    editor = w.settings_dock.editors[field]; before = water.get(name)
    if editor.combo:
        editor.combo.setCurrentIndex(editor.combo.findData(text)); editor.combo.activated.emit(editor.combo.currentIndex())
    elif editor.line:
        editor.line.selectAll(); QTest.keyClicks(editor.line, text); QTest.keyClick(editor.line, Qt.Key_Return)
    else:
        texts = text if isinstance(text, tuple) else (text,)
        for spin, part in zip(editor.spins, texts):
            spin.lineEdit().selectAll(); QTest.keyClicks(spin.lineEdit(), part)
        QTest.keyClick(editor.spins[-1], Qt.Key_Return)
    assert water.get(name) == pytest.approx(value) if isinstance(value, (float, int, tuple)) else water.get(name) == value
    assert len(land_map.history.labels) == 1
    assert land_map.undo(); assert water.get(name) == before
    assert editor.value() == pytest.approx(before) if isinstance(before, (float, int, tuple)) else editor.value() == before
    assert switch(w, app, "modern")[0]
    water.set(name, value); land_map.undo()
    assert switch(w, app, "legacy")[0]
    assert editor.value() == pytest.approx(before) if isinstance(before, (float, int, tuple)) else editor.value() == before


def test_water_states_constraints_unset_noop_and_detach(hub, land_map, tmp_path):
    from tededit.controllers.terrain import WATER_FIELDS
    from tededit.controllers.schema import ValueState
    w = hub.water
    assert tuple(WATER_FIELDS) == WATER_NAMES
    specs = {f.name: f for f in fields.list_fields(land_map)}
    for setting in w.SETTINGS:
        assert setting.state_source is StateSource.RECORDS
        assert setting.commit_policy is CommitPolicy.EDITING_FINISHED
        assert setting.bounds(w) == specs[w.field_for(setting.name)].constraints.get("range")
    changes = []; w.changed.connect(changes.append)
    assert w.set("bump_low", None) and w.record_state("bump_low") is ValueState.UNSET
    assert land_map.undo() and isinstance(w.get("bump_low"), str)
    labels = land_map.history.labels; changes.clear()
    assert w.set("opacity", w.get("opacity")) and changes and land_map.history.labels == labels
    w.configure(None); changes.clear(); land_map._notify(); assert changes == []
    assert not w.set("table_height", 1)


def test_water_refusal_reports_and_preserves_both_displays(legacy_window, land_map, monkeypatch):
    w = legacy_window; water = w.controllers.water; reports = []
    water.status.connect(lambda level, text: reports.append((level, text)))
    before = land_map.preview_bytes, land_map.history.labels, water.get("table_height")
    def refuse(*args):
        raise kernel.WriteRefusal("synthetic", "Water refused")
    monkeypatch.setattr(land_map, "set_field", refuse)
    assert not water.set("table_height", 12.5)
    assert reports[-1][0] == "error"
    assert (land_map.preview_bytes, land_map.history.labels, water.get("table_height")) == before
    assert w.settings_dock.editors[water.field_for("table_height")].value() == before[2]


def test_water_pending_capture_commits_both_fields_once(legacy_window, land_map, app):
    from test_ui_interface_switch import switch
    w = legacy_window
    for name, text in (("table_height", "12.5"), ("opacity", ".6")):
        editor = w.settings_dock.editors[w.controllers.water.field_for(name)]
        editor.spins[0].lineEdit().selectAll(); QTest.keyClicks(editor.spins[0].lineEdit(), text)
    assert switch(w, app, "modern")[0]
    assert len(land_map.history.labels) == 2
    assert w.controllers.water.get("table_height") == 12.5
    assert w.controllers.water.get("opacity") == pytest.approx(.6)


def test_unavailable_water_values_cannot_dirty_flat_map(hub, flat_map):
    before = flat_map.preview_bytes, flat_map.history.labels
    assert not hub.water.applicability("bump_low").enabled
    assert hub.water.applicability("bump_low").reason
    assert not hub.water.set("bump_low", "WATER.TGA")
    assert (flat_map.preview_bytes, flat_map.history.labels) == before


def test_water_decode_kept_across_object_edits_and_renewed_by_settings(hub, land_map, monkeypatch, tmp_path):
    """Object edits never change a settings read (settings_revision): the
    decoded water records survive them, and equal a fresh decode; settings
    writes, their Undo and Save decode afresh."""
    w = hub.water
    decodes = []
    list_fields = fields.list_fields
    monkeypatch.setattr(fields, "list_fields", lambda doc: (decodes.append(1), list_fields(doc))[1])

    def held():
        return {n: (w.record_read(n), w.record_applicability(n), w.get(n)) for n in WATER_NAMES}

    def fresh():
        w._record_signature = None
        w._capture_records()
        return held()

    assert land_map.objects
    oid = land_map.objects[0].objectid
    for edit in (lambda: land_map.move_object(oid, 30, 40), lambda: land_map.rotate_object(oid, 45),
                 lambda: land_map.delete_object(oid), land_map.undo, land_map.redo):
        decodes.clear()
        before = held()
        edit()
        assert not decodes
        assert held() == before == fresh()
    for edit in (lambda: w.set("table_height", 12.5), land_map.undo, land_map.redo,
                 lambda: land_map.save(tmp_path / "saved.ted", backup=False)):
        decodes.clear()
        edit()
        assert decodes
        assert held() == fresh()
    assert w.get("table_height") == 12.5
