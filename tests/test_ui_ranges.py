"""Object range rings in 2D and "Selection only" (Phase 8 X8, M8 Decision 4):
the radii resolve on a worker, the rings follow the layer, the selection, the
hidden objects and committed moves, and unknown ranges are counted, not drawn."""

import os
import threading
from typing import TYPE_CHECKING

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from collections import namedtuple

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest

from tededit import kernel
from tededit.d3d import objects as d3d_objects
from tededit.overlay_style import MODERN_STYLE, RGB_MASK
from editing_helpers import app, fake_3d, make_window, object_map, fake_provider  # noqa: F401
from test_ui_interface_switch import switch
from test_ui_objects_2d import event, click as click_2d

if TYPE_CHECKING:
    from tededit.ui.map_view import MapView

Type = namedtuple("Type", "range_radius")
crc = kernel.import_kernel_module("crc").eaw_crc32
PROP_A, PROP_B = crc("PROP_A"), crc("PROP_B")
RADII = {PROP_A: 100.0, PROP_B: 40.0}
RING_EXPOSURE_HALF_CELLS = 1.0
OFF_MAP_SCENE_CELL = 1000.0


class Catalogue:
    definitions = {"PROP_A": None, "PROP_B": None}


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


@pytest.fixture
def rig(make_window, app, shell):
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    hub = window.controllers
    window.template_provider = fake_provider(doc)
    hub.session_controller.set("tool", "Select")
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    window.view_host.show_workspace("2d")
    window.view.fit()
    app.processEvents()
    return window, doc, hub, window.view


@pytest.fixture
def stubbed(rig, monkeypatch):
    window = rig[0]
    monkeypatch.setattr(window, "cached_range_radii", lambda types: ({t: RADII[t] for t in types if t in RADII}, 0))
    return rig


def toggle(window, app, key, on):
    """The layer's own control: Legacy's Layers dock, Modern's Layers tab."""
    hub = window.controllers
    if window.shell.name == "legacy":
        dock = window.layers_dock
        dock.show()
        window.activateWindow()
        app.processEvents()
        control = dock.checkboxes["ranges"] if key == "ranges_visible" else dock.ranges_selection
    else:
        panel = window.shell.right_panel
        panel.tabs.setCurrentWidget(panel.layers)
        app.processEvents()
        control = panel.layer_controls[f"view.{key}"]           # a ToggleSwitch
        assert control.isEnabled(), control.toolTip()
        if control.binding_value() != on:
            QTest.mouseClick(control, Qt.LeftButton)
        app.processEvents()
        assert hub.view.get(key) is on
        return
    assert control.isEnabled(), control.toolTip()
    if control.isChecked() != on:
        control.click()               # the dock may be closed: a button click, as a user's
    app.processEvents()
    assert hub.view.get(key) is on


def ring_ids(doc, rings):
    by_position = {tuple(o.position): o.objectid for o in doc.objects}
    return [by_position[tuple(position)] for position, _radius in rings]


def test_2d_rings_follow_layer_and_selection(stubbed, app):
    window, doc, hub, view = stubbed
    assert view.range_rings() == ()
    toggle(window, app, "ranges_visible", True)
    assert ring_ids(doc, view.range_rings()) == [o.objectid for o in reversed(doc.objects)]
    assert [r for _, r in view.range_rings()] == [RADII[o.type_crc] for o in reversed(doc.objects)]
    toggle(window, app, "ranges_selection", True)
    assert view.range_rings() == ()
    first = doc.objects[0]
    click_2d(stubbed, first.position[0], first.position[1])
    assert hub.session.selection == (first.objectid,)
    assert ring_ids(doc, view.range_rings()) == [first.objectid]
    second = doc.objects[2]
    click_2d(stubbed, second.position[0], second.position[1])
    assert ring_ids(doc, view.range_rings()) == [second.objectid]
    toggle(window, app, "ranges_selection", False)
    hub.view.set("faction_filter", frozenset({0}))      # owner 1's objects are hidden
    app.processEvents()
    hidden = hub.objects.hidden_ids()
    assert hidden and not set(ring_ids(doc, view.range_rings())) & hidden
    toggle(window, app, "ranges_visible", False)
    assert view.range_rings() == ()


def test_2d_rings_are_drawn_in_the_exposed_rect(stubbed, app):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter
    window, doc, hub, view = stubbed
    toggle(window, app, "ranges_visible", True)
    if view.overlay_style == "modern":
        _assert_modern_rings_in_exposed_rect(view, doc.objects[0].position)
        return
    drawn = []
    image = QImage(64, 64, QImage.Format_ARGB32)

    class Recorder(QPainter):
        def drawEllipse(self, *args):
            drawn.append(args)
            return super().drawEllipse(*args)
    painter = Recorder(image)
    first = doc.objects[0]
    view.drawForeground(painter, QRectF(first.position[0] / 20 - 1, -first.position[1] / 20 - 1, 2, 2))
    painter.end()
    centres = {(round(a[0].x() * 20), round(-a[0].y() * 20)) for a in drawn if len(a) == 3}
    assert (round(first.position[0]), round(first.position[1])) in centres
    far = QRectF(1000, 1000, 2, 2)
    drawn.clear()
    painter = Recorder(image)
    view.drawForeground(painter, far)
    painter.end()
    assert not [a for a in drawn if len(a) == 3]


def _assert_modern_rings_in_exposed_rect(view: "MapView", position: tuple[float, float, float]) -> None:
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter, QPainterPath, QPen
    from tededit.terrain import CELL_SIZE

    colours: set[int] = set()
    image = QImage(view.viewport().size(), QImage.Format.Format_ARGB32)

    class Recorder(QPainter):
        def strokePath(self, path: QPainterPath, pen: QPen) -> None:
            colours.add(pen.color().rgb() & RGB_MASK)
            super().strokePath(path, pen)

    half: float = RING_EXPOSURE_HALF_CELLS
    diameter: float = half + half
    exposed = QRectF(position[0] / CELL_SIZE - half, -position[1] / CELL_SIZE - half, diameter, diameter)
    painter = Recorder(image)
    view.drawForeground(painter, exposed)
    painter.end()
    assert {MODERN_STYLE.neutral_argb & RGB_MASK, MODERN_STYLE.outline_argb & RGB_MASK} <= colours
    colours.clear()
    painter = Recorder(image)
    view.drawForeground(painter, QRectF(OFF_MAP_SCENE_CELL, OFF_MAP_SCENE_CELL, diameter, diameter))
    painter.end()
    assert not colours


def test_radii_resolve_on_a_worker(rig, app, monkeypatch):
    window, doc, hub, view = rig
    window.template_provider.xml = Catalogue()
    threads, jobs = [], []
    monkeypatch.setattr(d3d_objects, "resolve_type", lambda synth, definitions, name, crc_, kind: (
        threads.append(threading.current_thread()), Type(RADII[crc_]))[1])
    monkeypatch.setattr(window, "_start_task", lambda key, operation, **kw: jobs.append((key, operation)))
    toggle(window, app, "ranges_visible", True)
    assert threads == [] and view.range_rings() == ()
    jobs_now = [job for job in jobs if job[0][0] == "range_radii"]
    assert len(jobs_now) == 1
    key, operation = jobs_now[0]
    result = {}
    worker = threading.Thread(target=lambda: result.setdefault("value", operation()))
    worker.start(); worker.join()
    assert threads and all(t is not threading.main_thread() for t in threads)
    window._task_finished(key, result["value"])
    assert len(view.range_rings()) == len(doc.objects)
    # A job of an earlier catalogue delivering is dropped.
    window.template_provider.xml = Catalogue()
    window._task_finished(key, {PROP_A: 999.0, PROP_B: 999.0})
    assert window._range_radii.get(window._range_key(PROP_A)) != 999.0
    # A job of an earlier game generation delivering is dropped.
    window.set_game_folder(None)
    window.template_provider.xml = Catalogue()
    jobs.clear()
    window._push_ranges()
    stale = (key, operation)
    window._task_finished(stale[0], {PROP_A: 999.0, PROP_B: 999.0})
    assert all(r != 999.0 for _, r in view.range_rings())


def test_unknown_radii_counted_not_drawn(rig, app, monkeypatch):
    window, doc, hub, view = rig
    window.template_provider.xml = None          # no game data: every type is unknown
    messages = []
    show = window.statusBar().showMessage
    monkeypatch.setattr(window.statusBar(), "showMessage", lambda text, *a: (messages.append(text), show(text, *a)))
    toggle(window, app, "ranges_visible", True)
    assert view.range_rings() == ()
    window._push_ranges()
    window._push_ranges()
    unknown = [m for m in messages if "types' ranges unknown" in m]
    assert len(unknown) == 1 and unknown[0].startswith("2 types' ranges unknown")


def test_rings_after_a_move_commit(stubbed, app):
    window, doc, hub, view = stubbed
    toggle(window, app, "ranges_visible", True)
    first = doc.objects[0]
    x, y = first.position[0], first.position[1]
    event(stubbed, QMouseEvent.Type.MouseButtonPress, x, y)
    event(stubbed, QMouseEvent.Type.MouseMove, x + 20, y + 40)
    event(stubbed, QMouseEvent.Type.MouseMove, x + 40, y + 80)
    event(stubbed, QMouseEvent.Type.MouseButtonRelease, x + 40, y + 80)
    app.processEvents()
    moved = doc.object(first.objectid).position
    assert moved[:2] != first.position[:2]
    assert tuple(moved) in {tuple(p) for p, _ in view.range_rings()}
    assert doc.undo()
    app.processEvents()
    assert tuple(first.position) in {tuple(p) for p, _ in view.range_rings()}


def test_d3d_selection_only(make_window, app, monkeypatch, shell):
    from tededit.d3d.objects import ObjectType  # noqa: F401  (the views' type record)
    from tededit.ui import d3d_view, main_window
    from editing_helpers import TerrainPickingD3DView
    from test_d3d_view_lifecycle import FakeRenderer
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    doc = object_map()
    window.show_document(doc)
    window.template_provider = fake_provider(doc)
    window.view_host.show_workspace("3d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    view = window.terrain_view

    class Assets:
        types = {PROP_A: Type(100.0), PROP_B: Type(40.0)}
    view._object_assets = Assets()
    hub = window.controllers
    hub.view.set("ranges_visible", True)
    app.processEvents()
    assert len(view._range_rings()) == len(doc.objects)
    hub.view.set("ranges_selection", True)
    hub.objects.select([doc.objects[1].objectid])
    app.processEvents()
    assert view._range_rings() == ((tuple(doc.objects[1].position), 100.0),)
    window._retire_terrain_input()
    view.cleanup()


LAND_ONLY = 250.0                    # a land-only TURRET range: 0 in space


def kind_radius(synth, definitions, name, crc_, kind):
    return Type(LAND_ONLY if kind == "land" else 0.0)


def run_jobs(window, monkeypatch):
    """Range jobs queue as a worker's would; ``deliver`` runs and delivers
    them through _task_finished. The returned list keeps every job started."""
    started, queued = [], []

    def start(key, operation, **_kw):
        started.append((key, operation))
        if key[0] == "range_radii":
            queued.append((key, operation))

    def deliver():
        while queued:
            key, operation = queued.pop(0)
            window._task_finished(key, operation())
    monkeypatch.setattr(window, "_start_task", start)
    return started, deliver


def show(window, app, kind):
    from editing_helpers import object_map as make_map
    doc = make_map(kind)
    window.show_document(doc)
    window.template_provider = fake_provider(doc)
    window.template_provider.xml = CATALOGUE
    window.view_host.show_workspace("2d")
    app.processEvents()
    window._push_ranges()
    return doc


class MapCatalogue(Catalogue):
    """Enough catalogue for opening a map: the owner choices read the
    factions, the asset browser the types offered per kind."""
    factions = ()
    offered = {"land": (), "space": ()}


CATALOGUE = MapCatalogue()


@pytest.mark.parametrize("order", [("land", "space"), ("space", "land")])
def test_land_and_space_maps_never_share_radii(rig, app, monkeypatch, order):
    """The same types on a land and a space map, in both orders: each map's
    rings come from its own kind, and the cache and job identities differ."""
    window, _doc, hub, view = rig
    monkeypatch.setattr(d3d_objects, "resolve_type", kind_radius)
    started, deliver = run_jobs(window, monkeypatch)
    toggle(window, app, "ranges_visible", True)
    keys = {}
    for kind in order + order[:1]:                     # and back to the first
        doc = show(window, app, kind)
        deliver()
        rings = view.range_rings()
        expected = len(doc.objects) if kind == "land" else 0
        assert len(rings) == expected, (kind, rings)
        assert all(radius == LAND_ONLY for _, radius in rings)
        keys[kind] = window._range_key(PROP_A)
        assert window._range_radii[keys[kind]] == (LAND_ONLY if kind == "land" else 0.0)
    assert keys["land"] != keys["space"]
    assert {key[3] for key, _ in started if key[0] == "range_radii"} == {"land", "space"}


def test_a_land_job_delivering_on_a_space_map_is_dropped(rig, app, monkeypatch):
    window, _doc, hub, view = rig
    monkeypatch.setattr(d3d_objects, "resolve_type", kind_radius)
    toggle(window, app, "ranges_visible", True)
    jobs = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation, **kw: jobs.append((key, operation)))
    show(window, app, "land")
    (key, operation), = [job for job in jobs if job[0][0] == "range_radii"]
    result = operation()
    show(window, app, "space")
    window._task_finished(key, result)                 # resolved for land
    assert view.range_rings() == ()
    # Nothing is installed for inputs that are no longer current, the job's included.
    assert window._range_key(PROP_A) not in window._range_radii
    assert window._range_key(PROP_A, key[1:-1]) not in window._range_radii
