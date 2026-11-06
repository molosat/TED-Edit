"""Decals controller: selection, placement, drag, delete, scale lock, picker (Phase 4 verification criteria)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.controllers.features import ATLAS_MISSING, DECAL_RENDER_MODES, LAND_ONLY, NO_TERRAIN
from tededit.document import MapDocument
from tededit.session import Session
from tededit.ui.feature_editors import DecalPicker
from test_features import feature_map, fx, settings_map  # noqa: F401
from test_ui_editor import app, window  # noqa: F401


class Host:
    centre = (300.0, 300.0)

    def view_centre_ground(self):
        return self.centre


@pytest.fixture
def decal_hub(app, feature_map):
    doc, raw = feature_map
    hub = Controllers(Session(), host=Host(), prompts=Prompts())
    hub.session.set_document("map", doc)
    for family in ("decals", "tracks", "zones"):
        hub.by_id(family).configure_model(doc.to_model(), editable_land=doc.editable)
    reports = []
    hub.decals.status.connect(lambda level, text: reports.append((level, text)))
    return hub, doc, raw, reports


def history(doc):
    return doc.history.labels


def test_render_mode_names_store_same_index(decal_hub):
    hub, doc, raw, _ = decal_hub
    decals = hub.decals
    assert [c.label for c in decals.choices("render_mode")] == list(DECAL_RENDER_MODES)
    assert decals.choices("render_mode")[0].value == 0 and decals.choices("render_mode")[12].label == "Decal_Bump_Alpha"
    assert decals.choices("render_mode")[13].label == "13 (no effect)"
    decals.select_record(0)
    assert decals.set("render_mode", 5)
    assert hub.registry.run("decals.set")
    assert doc.decals[0].render_mode == 5


def test_place_world_one_entry_and_selects(decal_hub):
    hub, doc, raw, _ = decal_hub
    decals = hub.decals
    decals.select_decal(None)
    count = len(doc.decals)
    assert decals.place_world(100., 120.)
    assert len(doc.decals) == count + 1 and doc.decals[-1].position[:2] == pytest.approx((100., 120.))
    assert len(history(doc)) == 1 and doc.dirty
    assert decals.selection == (count,) and decals.record == count
    assert doc.undo()
    assert len(doc.decals) == count and decals.selection == ()
    assert doc.redo() and decals.selection == (count,)


def test_ctrl_toggle_drag_and_delete_selection(decal_hub):
    hub, doc, raw, _ = decal_hub
    decals = hub.decals
    assert decals.place_world(200., 200.)
    second = len(doc.decals) - 1
    decals.select_decal(0)
    decals.select_decal(second, toggle=True)
    assert decals.selection == (0, second)
    before = {i: tuple(doc.decals[i].position[:2]) for i in (0, second)}
    labels = len(history(doc))
    assert decals.begin_drag(0., 0.)
    decals.drag_to(30., -10.)
    assert decals.end_drag()
    assert len(history(doc)) == labels + 1 and history(doc)[-1] == "Move decals"
    for i, (x, y) in before.items():
        assert doc.decals[i].position[:2] == pytest.approx((x + 30., y - 10.))
    decals.select_decal(0, toggle=True)
    assert decals.selection == (second,)
    decals.select_decal(0, toggle=True)
    count = len(doc.decals)
    assert decals.delete_selection()
    assert len(doc.decals) == count - 2 and history(doc)[-1] == "Delete decals"
    assert decals.selection == ()
    assert doc.undo()
    assert len(doc.decals) == count and decals.selection == (second, 0)


def test_decal_selection_reconciles_after_delete_undo_and_replace(decal_hub, feature_map):
    hub, doc, raw, _ = decal_hub
    decals = hub.decals
    assert decals.place_world(200., 200.) and decals.place_world(260., 260.)
    assert len(doc.decals) == 3
    decals.select_decal(0)
    decals.select_decal(2, toggle=True)
    assert decals.selection == (0, 2)
    # Another route deletes decal 1: the survivors shift down.
    assert doc.delete_decal(1)
    assert decals.selection == (0,)
    assert doc.undo()
    assert decals.selection == (0,)  # an entry with no recorded selection keeps what still exists
    decals.select_decal(2, toggle=True)
    other = MapDocument.from_bytes(raw, "other.ted")
    hub.session.set_document("map", other)
    assert decals.selection == () and decals.drag is None


def test_scale_lock_sets_both_in_one_entry(decal_hub):
    hub, doc, raw, _ = decal_hub
    decals = hub.decals
    decals.select_record(0)
    assert decals.set("scale_lock", True)
    assert decals.set("scale_x", 25.)
    assert decals.get("scale_y") == 25.
    assert hub.registry.run("decals.set")
    assert tuple(doc.decals[0].scale) == pytest.approx((25., 25.)) and len(history(doc)) == 1
    decals.set("scale_lock", False)
    decals.set("scale_x", 30.)
    assert decals.get("scale_y") == 25.


def test_fields_without_selection_never_write(decal_hub):
    hub, doc, raw, _ = decal_hub
    decals = hub.decals
    decals.select_decal(None)
    assert decals.selection == () and decals.record == -1
    for name, value in (("angle", 45.), ("intensity", .5), ("scale_x", 40.), ("scale_y", 40.)):
        decals.set(name, value)
    for command in ("set", "rotate", "scale", "move", "delete"):
        assert not hub.registry.state(f"decals.{command}").enabled
    assert doc.preview_bytes == raw and not doc.history.labels and not doc.dirty
    # Clearing the selection keeps the placement settings.
    assert decals.get("angle") == 45. and decals.get("intensity") == .5


def test_place_centre_refuses_off_terrain(decal_hub):
    hub, doc, raw, reports = decal_hub
    hub.host.centre = None
    assert not hub.decals.place_centre()
    assert reports[-1] == ("warning", NO_TERRAIN) and doc.preview_bytes == raw
    hub.host.centre = (300., 300.)
    assert hub.registry.run("decals.place_centre")
    assert doc.decals[-1].position[:2] == pytest.approx((300., 300.))


def test_picker_without_atlas(decal_hub, app):
    hub, doc, raw, _ = decal_hub
    decals = hub.decals
    decals.set_atlas(None)
    assert decals.atlas_cell(1, 2) is None
    picker = DecalPicker(decals)
    assert picker.toolTip() == ATLAS_MISSING
    size = picker.width() / 4
    QTest.mouseClick(picker, Qt.MouseButton.LeftButton, pos=QPoint(int(3.5 * size), int(1.5 * size)))
    assert (decals.get("column"), decals.get("row")) == (3, 1)
    decals.select_decal(None)
    assert decals.place_world(150., 150.)
    assert tuple(doc.decals[-1].picker) == (3, 1)
    atlas = np.zeros((64, 64, 4), np.uint8)
    atlas[16:32, 48:64] = 200
    decals.set_atlas(atlas)
    assert picker.toolTip() != ATLAS_MISSING
    assert decals.atlas_cell(3, 1).shape == (16, 16, 4) and (decals.atlas_cell(3, 1) == 200).all()
    picker.grab()  # paints without raising
    picker.release()


def test_drag_cancel_restores_without_entry(decal_hub):
    hub, doc, raw, _ = decal_hub
    decals = hub.decals
    decals.select_decal(0)
    assert decals.begin_drag(0., 0.)
    decals.drag_to(50., 50.)
    decals.cancel_drag()
    assert not decals.end_drag()
    assert doc.preview_bytes == raw and not history(doc)


def test_decal_at_uses_rotated_footprint(decal_hub):
    hub, doc, raw, _ = decal_hub
    decals = hub.decals
    # The fixture decal: centre (20, 40), angle pi/4, scale (30, 15).
    assert decals.decal_at(20., 40.) == 0
    assert decals.decal_at(20. + 10., 40. + 10.) == 0       # along the rotated long axis
    assert decals.decal_at(20. + 10., 40. - 10.) is None    # across it, outside the 7.5 half-width
    corners = decals.footprint(0., 0.)
    assert len(corners) == 4


def test_space_map_refuses_with_land_reason(app):
    doc = MapDocument.from_bytes(fx.space_map(), "space.ted")
    hub = Controllers(Session(), host=Host(), prompts=Prompts())
    hub.session.set_document("map", doc)
    reports = []
    hub.decals.status.connect(lambda level, text: reports.append((level, text)))
    assert not hub.decals.place_world(10., 10.)
    assert reports[-1] == ("warning", LAND_ONLY)


def test_legacy_2d_shift_place_ctrl_toggle_and_delete(window, app, feature_map):
    doc, raw = feature_map
    window.show_document(doc)
    window.layers_dock.checkboxes["decals"].setChecked(True)
    window.tools_dock.set_tool("Decals")
    app.processEvents()
    decals = window.controllers.decals
    view = window.view

    def at(gx, gy):
        scene = view.grid_to_scene(gx, gy)
        view.centerOn(scene)
        app.processEvents()
        return view.mapFromScene(scene)

    count = len(doc.decals)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, at(12, 12))
    app.processEvents()
    assert len(doc.decals) == count + 1 and decals.selection == (count,)
    # A plain click on empty ground clears the decal selection and places nothing.
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=at(20, 20))
    app.processEvents()
    assert len(doc.decals) == count + 1 and decals.selection == ()
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=at(1, 2))
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, at(12, 12))
    app.processEvents()
    assert set(decals.selection) == {0, count}
    window.activateWindow()
    app.processEvents()
    view.setFocus()
    QTest.keyClick(view, Qt.Key.Key_Delete)
    app.processEvents()
    assert len(doc.decals) == count - 1 and doc.history.labels[-1] == "Delete decals"
    assert doc.undo() and len(doc.decals) == count + 1


def test_non_decal_edit_keeps_selection_and_drafts(decal_hub):
    # an object move or a height stamp must not reload the
    # selected decal's unapplied fields.
    hub, doc, raw, _ = decal_hub
    decals = hub.decals
    decals.select_decal(0)
    assert decals.set("angle", 30.)
    loads = []
    decals.record_loaded.connect(lambda: loads.append(1))
    assert doc.move_object(11, 40, 40)
    assert decals.get("angle") == 30. and decals.selection == (0,) and not loads
    assert doc.undo()
    assert decals.get("angle") == 30. and not loads


def test_drag_start_reports_refusal_and_skips_missing_positions(decal_hub, monkeypatch):
    from dataclasses import replace
    from tededit import kernel
    hub, doc, raw, reports = decal_hub
    decals = hub.decals
    decals.select_decal(0)
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "DECAL_POSITION_WRITES_VERIFIED", False)
    assert not decals.begin_drag(0., 0.) and decals.drag is None
    assert "DECAL_POSITION_WRITES_VERIFIED" in reports[-1][1]
    monkeypatch.undo()
    doc.decals = (replace(doc.decals[0], position=None),) + tuple(doc.decals[1:])
    assert not decals.begin_drag(0., 0.) and decals.drag is None   # nothing movable, no raise


def test_decal_edit_rereads_only_decals(decal_hub, monkeypatch):
    # A one-family edit re-reads its own leaf; the map's zones and tracks are
    # not read again (the real map's 96 zones cost most of a decal move). The
    # zone decode is memoized, so the zone reader itself is spied too.
    from tededit import features, kernel
    hub, doc, raw, _ = decal_hub
    tracks, zones = doc.tracks, doc.zones
    calls = []
    original_zones = features._zone_infos
    monkeypatch.setattr(features, "_zone_infos", lambda *a: calls.append("zones") or original_zones(*a))
    for module, name in (("ted_hint_zones", "parse"), ("ted_tracks", "read_tracks")):
        target = kernel.import_kernel_module(module)
        original = getattr(target, name)
        monkeypatch.setattr(target, name, lambda *a, __o=original, __n=name, **k: calls.append(__n) or __o(*a, **k))
    hub.decals.select_decal(0)
    x, y = doc.decals[0].position[:2]
    assert doc.move_decal(0, x + 5, y)
    assert not calls and doc.tracks is tracks and doc.zones is zones
    assert tuple(doc.decals[0].position[:2]) == pytest.approx((x + 5, y))

