"""AI zones controller: create, centre, click, stroke, footprint (Phase 4 verification criteria, H14-H17)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from tededit import kernel
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.controllers.features import LAND_ONLY, NO_ZONE
from tededit.document import MapDocument
from tededit.session import Session
from test_features import fx, settings_map, zone_geometry_map  # noqa: F401
from test_ui_editor import app, window  # noqa: F401


@pytest.fixture
def zone_hub(app, zone_geometry_map):
    doc, raw = zone_geometry_map
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    for family in ("decals", "tracks", "zones"):
        hub.by_id(family).configure_model(doc.to_model(), editable_land=doc.editable)
    reports = []
    hub.zones.status.connect(lambda level, text: reports.append((level, text)))
    return hub, doc, raw, reports


def cells(zone):
    return {tuple(cell[:2]) for cell in zone.cells}


def test_ctrl_click_create_has_no_cells_and_default_name(zone_hub):
    hub, doc, raw, _ = zone_hub
    zones = hub.zones
    count = len(doc.zones)
    assert zones.zone_at(2.75, .75) is None
    assert zones.ctrl_click(55., 15.)
    assert len(doc.zones) == count + 1 and len(doc.history.labels) == 1
    new = doc.zones[-1]
    assert new.cells == () and new.name == f"New Zone {count + 1}"
    assert tuple(new.centre[:2]) == pytest.approx((55., 15.))
    assert zones.record == count


def test_ctrl_click_inside_selected_moves_centre(zone_hub):
    hub, doc, raw, _ = zone_hub
    zones = hub.zones
    zones.select_record(0)
    assert zones.zone_at(1.5, 2.5) == 0
    assert zones.ctrl_click(1.5 * 20, 2.5 * 20)
    assert tuple(doc.zones[0].centre[:2]) == pytest.approx((30., 50.)) and len(doc.history.labels) == 1
    # Another zone's cell selects that zone and writes nothing.
    before = doc.preview_bytes
    assert zones.ctrl_click(.5 * 20, .5 * 20)
    assert zones.record == 1 and doc.preview_bytes == before


def test_click_cell_by_mode(zone_hub):
    hub, doc, raw, _ = zone_hub
    zones = hub.zones
    zones.select_record(0)
    assert zones.click_cell(.5, .5) and zones.record == 1 and doc.preview_bytes == raw
    assert not zones.click_cell(3.5, .5) and zones.record == 1
    zones.select_record(0)
    assert hub.registry.run("zones.connect") is None and zones.get("zone_mode") == "connect"
    before = dict(doc.zones[0].connections)
    assert zones.click_cell(.5, .5)
    assert dict(doc.zones[0].connections) != before and zones.record == 0
    assert zones.get("zone_mode") == "connect"  # connect toggles do not select the other zone
    hub.registry.run("zones.set_centre")
    assert zones.click_cell(2., 1.)
    assert tuple(doc.zones[0].centre[:2]) == pytest.approx((40., 20.))


def test_stroke_paints_unowned_only_one_entry(zone_hub):
    hub, doc, raw, _ = zone_hub
    zones = hub.zones
    zones.select_record(0)
    zones.set("brush", "Square")
    zones.set("cell_radius", 1)
    assert zones.begin_stroke("paint")
    preview = zones.stroke_to(1.5, 2.5)
    box = {(x, y) for x in range(0, 3) for y in range(1, 4)}
    assert preview == box - {(1, 2), (2, 2)}
    assert doc.preview_bytes == raw  # nothing is written while dragging
    assert zones.end_stroke()
    assert cells(doc.zones[0]) == box and doc.history.labels == ("Paint zone cells",)
    assert cells(doc.zones[1]) == {(0, 0)}
    assert zones.begin_stroke("erase")
    zones.stroke_to(1.5, 2.5)
    zones.stroke_to(.5, .5)   # the other zone cell is never erased from this zone
    assert zones.end_stroke()
    assert cells(doc.zones[0]) == set() and cells(doc.zones[1]) == {(0, 0)}
    assert doc.history.labels == ("Paint zone cells", "Erase zone cells")
    assert doc.undo() and cells(doc.zones[0]) == box


def test_zone_gestures_without_selection_or_gate(zone_hub, monkeypatch):
    hub, doc, raw, reports = zone_hub
    zones = hub.zones
    zones.select_record(-1)
    assert not zones.begin_stroke("paint") and reports[-1] == ("warning", NO_ZONE)
    assert zones.footprint(1.5, 1.5, shift=True) is None
    zones.set("zone_mode", "connect")
    assert not zones.click_cell(.5, .5) and reports[-1] == ("warning", NO_ZONE)
    zones.select_record(0)
    assert zones.get("zone_mode") == ""   # selecting a zone leaves connect mode
    assert zones.footprint(1.5, 1.5) is None
    assert zones.footprint(1.5, 1.5, shift=True) == frozenset({(1, 1)})
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "ZONE_CELL_WRITES_VERIFIED", False)
    assert not zones.begin_stroke("paint")
    assert "ZONE_CELL_WRITES_VERIFIED" in reports[-1][1]
    assert zones.get("zone_mode") == "" and zones.stroke is None
    assert doc.preview_bytes == raw


def test_space_map_refuses_with_land_reason(app):
    doc = MapDocument.from_bytes(fx.space_map(), "space.ted")
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    reports = []
    hub.zones.status.connect(lambda level, text: reports.append((level, text)))
    assert not hub.zones.ctrl_click(10., 10.)
    assert reports[-1] == ("warning", LAND_ONLY)


def test_cancel_stroke_writes_nothing(zone_hub):
    hub, doc, raw, _ = zone_hub
    zones = hub.zones
    zones.select_record(0)
    assert zones.begin_stroke("paint")
    zones.stroke_to(5.5, 5.5)
    zones.cancel_stroke()
    assert not zones.end_stroke() and doc.preview_bytes == raw and not doc.history.labels


def test_delete_zone_clears_mode_and_select_clears_connect(zone_hub):
    hub, doc, raw, _ = zone_hub
    zones = hub.zones
    zones.select_record(0)
    hub.registry.run("zones.paint_cells")
    assert zones.get("zone_mode") == "paint_cells"
    hub.registry.run("zones.delete")
    assert zones.get("zone_mode") == ""
    hub.registry.run("zones.connect")
    assert zones.get("zone_mode") == "connect"
    zones.select_record(zones.record)
    assert zones.get("zone_mode") == ""


def test_legacy_2d_shift_paint_shift_erase_ctrl_create(window, app, zone_geometry_map):
    doc, raw = zone_geometry_map
    window.show_document(doc)
    window.layers_dock.checkboxes["zones"].setChecked(True)
    window.tools_dock.set_tool("AI Zones")
    app.processEvents()
    zones, view = window.controllers.zones, window.view
    zones.select_record(0)
    window.features_dock.select("zones", 0)
    view.select_feature("zones", 0, center=False)
    view.centerOn(view.grid_to_scene(2, 2))
    view.scale(4, 4)
    app.processEvents()

    def at(gx, gy):
        return view.mapFromScene(view.grid_to_scene(gx, gy))

    shift = Qt.KeyboardModifier.ShiftModifier
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, shift, at(2.5, .5))
    QTest.mouseMove(view.viewport(), at(3.5, .5))
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, shift, at(3.5, .5))
    app.processEvents()
    assert {(2, 0), (3, 0)} <= cells(doc.zones[0]) and len(doc.history.labels) == 1
    QTest.mousePress(view.viewport(), Qt.MouseButton.MiddleButton, shift, at(2.5, .5))
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.MiddleButton, shift, at(2.5, .5))
    app.processEvents()
    assert (2, 0) not in cells(doc.zones[0]) and (3, 0) in cells(doc.zones[0])
    assert len(doc.history.labels) == 2
    count = len(doc.zones)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, at(1.5, .5))
    app.processEvents()
    assert len(doc.zones) == count + 1 and doc.zones[-1].cells == ()
    assert zones.record == count


def test_erase_takes_own_cells_shared_with_an_earlier_zone(zone_hub, monkeypatch):
    from dataclasses import replace
    hub, doc, raw, reports = zone_hub
    zones = hub.zones
    records = list(zones.records())
    shared = tuple(records[0].cells)[0]
    records[1] = replace(records[1], cells=tuple(records[1].cells) + (shared,))
    monkeypatch.setattr(type(zones), "records", lambda self: tuple(records))
    zones._owner_cache = None
    zones.select_record(1)
    assert zones.begin_stroke("erase")
    zones.stroke_to(shared[0] + .5, shared[1] + .5)
    assert (int(shared[0]), int(shared[1])) in zones.stroke.cells
    zones.cancel_stroke()



def test_stroke_decodes_zones_once(zone_hub, monkeypatch):
    # The next stroke resolves its zone on the bytes the last one read back:
    # TED-Edit decodes the zone leaf once per stroke (the readback), not twice.
    import sys
    hub, doc, _, _ = zone_hub
    zones = hub.zones
    zones.select_record(0)
    zones.set("brush", "Square")
    zones.set("cell_radius", 0)
    target = kernel.import_kernel_module("ted_hint_zones")
    original, calls = target.parse, []

    def spy(*args, **kwargs):
        if sys._getframe(1).f_globals.get("__name__") == "tededit.features":
            calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(target, "parse", spy)
    for x in (0.5, 2.5):
        calls.clear()
        assert zones.begin_stroke("paint")
        zones.stroke_to(x, 3.5)
        assert zones.end_stroke()
    assert len(calls) == 1
    assert (2, 3) in cells(doc.zones[0]) and doc.undo() and (2, 3) not in cells(doc.zones[0])
