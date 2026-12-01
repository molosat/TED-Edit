"""Phase 8 M3 verification criteria: align, distribute, arrange, snap, face, drop and raise
as commands in both shells (X3, G31, G32)."""
import os
from collections.abc import Callable

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QGroupBox, QPushButton

from tededit import arrange, object_ops
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from tededit.object_fields import ground_height
from tededit.placement_tools import facing_angle
from editing_helpers import app, make_window, object_map, seated_map, fake_3d  # noqa: F401
from test_mirror_strokes import hub_for
from test_ui_shaping import shell  # noqa: F401
from test_viewport_objects import ObjectSurface, press, release, click, rig  # noqa: F401

SETTINGS = ("align_axis", "align_to", "circle_radius", "circle_start", "circle_facing", "grid_columns",
            "grid_spacing", "snap_step", "raise_offset")
COMMANDS = ("objects.align", "objects.distribute", "objects.arrange_circle", "objects.arrange_grid",
            "objects.snap_headings", "objects.face_point", "objects.drop_to_terrain", "objects.raise_by")
LABELS = {"objects.align": "Align objects", "objects.distribute": "Distribute objects",
          "objects.arrange_circle": "Arrange on circle", "objects.arrange_grid": "Arrange on grid"}


def statuses(hub):
    entries = []
    hub.objects.status.connect(lambda level, text: entries.append((level, text)))
    return entries


def selected_hub(doc, ids):
    hub = hub_for(doc)
    hub.session_controller.set("tool", "Select")
    hub.objects.select(ids)
    return hub


def xy(doc):
    return {o.objectid: tuple(o.position[:2]) for o in doc.objects}


@pytest.mark.parametrize("cid", list(LABELS))
def test_align_distribute_circle_grid_commit_one_entry_each(app, cid):
    doc = object_map()
    hub = selected_hub(doc, (11, 12, 13, 14))
    hub.objects.set("align_axis", "Y")
    hub.objects.set("align_to", "Max")
    # Spread y first so align and distribute have something to change.
    doc.move_objects_keeping_offset({12: (60., 100.), 14: (100., 140.)}, label="Move objects")
    entries = len(doc.history.labels)
    before = xy(doc)
    points = {oid: before[oid] for oid in (11, 12, 13, 14)}
    expected = {"objects.align": lambda: arrange.align(points, "y", "max"),
                "objects.distribute": lambda: arrange.distribute(points, "y"),
                "objects.arrange_circle": lambda: arrange.circle(points, 200.0, 0.0),
                "objects.arrange_grid": lambda: arrange.grid(points, 4, 40.0)}[cid]()
    assert hub.registry.run(cid)
    for oid, (x, y) in expected.items():
        position = doc.object(oid).position
        assert position[:2] == pytest.approx((min(max(x, 0), 640), min(max(y, 0), 640)), abs=1e-3)
    assert doc.history.labels[entries:] == (LABELS[cid],)
    doc.undo()
    assert xy(doc) == before


def test_circle_faces_centre():
    doc = object_map()
    hub = selected_hub(doc, (11, 12, 13))
    hub.objects.set("circle_radius", 50.0)
    assert hub.registry.run("objects.arrange_circle")
    centre = (60.0, 60.0)
    for oid in (11, 12, 13):
        o = doc.object(oid)
        assert o.rotation[2] == pytest.approx(facing_angle(o.position[:2], centre), abs=1e-3)
    assert doc.history.labels == ("Arrange on circle",)


def test_snap_and_face_point(rig):
    doc, hub, surface, router = rig
    hub.objects.select((11, 12, 13))
    hub.objects.set("snap_step", 45)
    assert hub.registry.run("objects.snap_headings")
    assert all(doc.object(oid).rotation[2] % 45 == 0 for oid in (11, 12, 13))
    assert doc.history.labels == ("Snap headings",)
    assert hub.registry.run("objects.face_point")
    assert hub.objects.face_pending
    click(rig, 100, 200)
    for oid in (11, 12, 13):
        o = doc.object(oid)
        assert o.rotation[2] == pytest.approx(facing_angle(o.position[:2], (100, 200)), abs=1e-3)
    assert doc.history.labels == ("Snap headings", "Face point")
    assert not hub.objects.face_pending
    assert hub.session.selection == (11, 12, 13)


@pytest.mark.parametrize("cancel", ["escape", "mode", "map"])
def test_face_point_cancelled_never_fires_later(rig, cancel):
    doc, hub, surface, router = rig
    hub.objects.select((11, 12))
    assert hub.registry.run("objects.face_point")
    if cancel == "escape":
        router.focus_out()
    elif cancel == "mode":
        hub.objects.set("mode", "Ruler")
        hub.objects.set("mode", "Select")
        router.set_effective_tool(hub.tool())
    else:
        other = object_map()
        hub.session.set_document("map", other)
        doc = other
    assert not hub.objects.face_pending
    surface.hit = 13
    click(rig, 80, 60)
    assert hub.session.selection == (13,)
    assert doc.history.labels == ()


@pytest.mark.parametrize("mode", ["Eyedropper", "Ruler"])
def test_face_point_needs_select_mode(rig, mode):
    """M3 deferred minor: Face a point fires only on a Select press, so it
    cannot be armed in another object mode (the click would do the mode's
    action instead)."""
    doc, hub, surface, router = rig
    hub.objects.select((11, 12))
    assert hub.registry.state("objects.face_point").enabled
    assert hub.objects.set("mode", mode)
    state = hub.registry.state("objects.face_point")
    assert not state.enabled and state.reason == "Switch to Select mode to face a point"
    assert not hub.registry.run("objects.face_point") and not hub.objects.face_pending
    assert hub.objects.set("mode", "Select")
    assert hub.registry.state("objects.face_point").enabled
    assert doc.history.labels == ()


def test_face_point_off_the_ground_stays_armed(rig):
    doc, hub, surface, router = rig
    hub.objects.select((11,))
    hub.registry.run("objects.face_point")
    surface.pick_ground = lambda pos: None
    click(rig, 100, 200)
    assert hub.objects.face_pending and doc.history.labels == ()


def test_drop_and_raise(app, seated_map):
    doc = seated_map
    hub = selected_hub(doc, (12, 13))
    assert hub.registry.run("objects.drop_to_terrain")
    assert doc.object(12).position[2] == pytest.approx(ground_height(doc, 330., 320.))
    assert doc.object(13).position[2] == pytest.approx(ground_height(doc, 20., 20.))
    assert doc.history.labels == ("Drop to terrain",)
    hub.objects.set("raise_offset", 25.0)
    z = {oid: doc.object(oid).position[2] for oid in (12, 13)}
    assert hub.registry.run("objects.raise_by")
    for oid in (12, 13):
        assert doc.object(oid).position[2] == pytest.approx(z[oid] + 25)
    assert doc.history.labels == ("Drop to terrain", "Raise by")
    space = object_map("space")
    hub = selected_hub(space, (11, 12))
    state = hub.registry.state("objects.drop_to_terrain")
    assert not state.enabled and state.reason == "Space maps have no terrain"
    z = space.object(11).position[2]
    assert hub.registry.run("objects.raise_by")
    assert space.object(11).position[2] == pytest.approx(z + 10)


def test_degenerate_arrangements_make_no_entry(app):
    doc = object_map()
    hub = selected_hub(doc, (11, 12, 13))
    messages = statuses(hub)
    hub.objects.set("align_axis", "Y")
    assert not hub.registry.run("objects.align")            # all on y = 60
    assert not hub.registry.run("objects.distribute")       # x already even: y all equal
    hub.objects.set("align_axis", "X")
    assert not hub.registry.run("objects.distribute")       # 40, 60, 80 already even
    hub.objects.set("grid_columns", 3)
    hub.objects.set("grid_spacing", 20.0)
    assert not hub.registry.run("objects.arrange_grid")     # one row equal to now
    assert [text for _, text in messages] == [
        "Align objects: nothing to change", "Distribute objects: nothing to change",
        "Distribute objects: nothing to change", "Arrange on grid: nothing to change"]
    assert all(level == "info" for level, _ in messages)
    assert not doc.dirty and doc.history.labels == ()
    hub.objects.select((11,))
    for cid, minimum in (("objects.align", 2), ("objects.distribute", 3), ("objects.arrange_circle", 2),
                         ("objects.arrange_grid", 2)):
        state = hub.registry.state(cid)
        assert not state.enabled and state.reason == f"Select at least {minimum} objects"
    hub.objects.select(())
    assert not hub.registry.state("objects.snap_headings").enabled


@pytest.mark.parametrize("cid", COMMANDS)
def test_bulk_commands_skip_locked_objects(rig, monkeypatch, cid):
    doc, hub, surface, router = rig
    monkeypatch.setattr(object_ops, "locked_ids", lambda document: frozenset({12}))
    doc.move_objects_keeping_offset({13: (80., 90.)}, label="Move objects")
    hub.objects.select((11, 12, 13, 14))
    hub.objects.set("align_axis", "Y")
    hub.objects.set("snap_step", 90)
    messages = statuses(hub)
    before = {o.objectid: (tuple(o.position), tuple(o.rotation)) for o in doc.objects}
    assert hub.registry.run(cid)
    if cid == "objects.face_point":
        click(rig, 300, 300)
    after = {o.objectid: (tuple(o.position), tuple(o.rotation)) for o in doc.objects}
    assert after[12] == before[12]
    assert any(after[oid] != before[oid] for oid in (11, 13, 14))
    assert messages[-1][1].endswith("1 locked object skipped")


def test_hidden_objects_are_not_arranged(app):
    doc = object_map()
    hub = selected_hub(doc, (11, 12, 13, 14))
    doc.move_objects_keeping_offset({13: (80., 90.)}, label="Move objects")
    hub.view.set("faction_filter", frozenset({0}))
    before = xy(doc)
    hub.objects.set("align_axis", "Y")
    hub.objects.set("align_to", "Max")
    assert hub.registry.run("objects.align")
    after = xy(doc)
    assert after[12] == before[12] and after[14] == before[14]
    assert after[11][1] == after[13][1] == 90.0


def test_arrange_reachable_in_both_shells(
    make_window: Callable[[], MainWindow], seated_map: MapDocument, app: QApplication, shell: str,
) -> None:
    from test_ui_interface_switch import switch
    window = make_window()
    window.show_document(seated_map)
    app.processEvents()
    keys = {f"objects.{name}" for name in SETTINGS} | set(COMMANDS)
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
        right = window.shell.right_panel
        window.controllers.session_controller.set("tool", "Select")
        right.show_controller("objects", force=True)
        page, _controls = right.pages["objects"]
        disclosure: QPushButton = page.findChild(QPushButton, "objectsArrangeDisclosure")
        assert not disclosure.isChecked()
        names: set[str] = {button.objectName() for button in disclosure.parentWidget().findChildren(QPushButton)}
        assert set(COMMANDS) <= names
    else:
        dock = window.shell.docks["properties"]
        dock.show()
        app.processEvents()
        assert dock.findChild(QGroupBox, "arrangeGroup") is not None
    assert keys <= window.shell.reachable(), keys - window.shell.reachable()
    edit = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Edit")
    if window.shell.name == "legacy":
        edit = window.shell.classic_menus.ted_edit_menus["edit"]
    arrange_menu = next(a.menu() for a in edit.actions() if a.menu() is not None and a.text() == "Arrange")
    assert [a.data() for a in arrange_menu.actions()] == list(COMMANDS[:6])


def test_circle_headings_face_the_centre_from_the_clamped_positions(app):
    """Positions past the land edge are clamped by the write: the headings
    must be those of the final positions (review: 330 instead of about 315
    for an object clamped to (0, 0))."""
    from tededit import arrange
    from test_mirror_strokes import hub_for
    from editing_helpers import object_map
    doc = object_map()
    hub = hub_for(doc)
    ids = (11, 12, 13, 14)
    hub.objects.select(ids)
    points = {oid: tuple(doc.object(oid).position[:2]) for oid in ids}
    centre = (sum(x for x, _ in points.values()) / 4, sum(y for _, y in points.values()) / 4)
    assert hub.objects.set("circle_radius", 200.0)
    assert hub.objects.set("circle_start", 30.0)       # off the axes: a clamp turns the bearing
    assert hub.objects.set("circle_facing", "Face centre")
    assert hub.objects.arrange_circle()
    clamped = 0
    for oid in ids:
        x, y = doc.object(oid).position[:2]
        clamped += x in (0.0, (doc.width - 1) * 20.0) or y in (0.0, (doc.height - 1) * 20.0)
        assert doc.object(oid).rotation[2] == pytest.approx(arrange.face((x, y), centre), abs=1e-3), oid
    assert clamped


def test_circle_heading_of_a_discarded_move_uses_the_stored_position(app, tmp_path):
    """A clamped target within the 1e-5 move tolerance is not written: that
    object keeps its stored position, and its heading must face the centre
    from there."""
    import numpy as np
    from tededit import kernel
    from editing_helpers import make_editable_map, selected_record
    crc = kernel.import_kernel_module("crc").eaw_crc32
    doc = make_editable_map(tmp_path, np.zeros((33, 33), np.int16), objects=(
        selected_record(11, crc("PROP_A"), (0.000004, 0, 0), (0, 0, 0), 0),
        selected_record(12, crc("PROP_A"), (0, 0.000004, 0), (0, 0, 0), 0)))
    hub = hub_for(doc)
    stored = {oid: tuple(doc.object(oid).position[:2]) for oid in (11, 12)}
    centre = (sum(x for x, _ in stored.values()) / 2, sum(y for _, y in stored.values()) / 2)
    hub.objects.select((11, 12))
    assert hub.objects.set("circle_radius", 1.0)
    assert hub.objects.set("circle_start", 0.0)
    assert hub.objects.set("circle_facing", "Face centre")
    assert hub.objects.arrange_circle()
    kept = [oid for oid in (11, 12) if tuple(doc.object(oid).position[:2]) == stored[oid]]
    assert kept, "the boundary case needs a discarded move"
    for oid in (11, 12):
        xy = tuple(doc.object(oid).position[:2])
        assert doc.object(oid).rotation[2] == pytest.approx(arrange.face(xy, centre), abs=1e-3), oid
