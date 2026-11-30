"""Arrival guide lines on space maps, both shells (Phase 8 M9 verification criteria,
Decision 3, Review Focus 4): the report's guides and warnings, the view-only
layer and its idle push, and the drawing in 2D and both 3D views."""
import hashlib
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tededit import gameplay, space_guides
from tededit.d3d import overlays as ov
from tededit.object_layers import UserLayer
from tededit.overlay_shapes import Polyline
from tededit.overlay_style import COLOUR_COLUMN, MODERN_STYLE
from tededit.ui.main_window import MainWindow
from tededit.ui.viewport_input import FeatureOverlays
from editing_helpers import app, fake_3d, layered, make_window  # noqa: F401
from gameplay_helpers import (catalogue, gameplay_map, record, space_catalogue, space_gameplay_map,
                              space_provider_for)
from test_ui_check import run_check
from test_ui_gameplay import OBJECTS as LAND_OBJECTS, show_panel
from test_ui_interface_switch import switch
import test_ui_objects_2d as two_d

ENTRY, HUGE, FIELD, SMALL = 1, 2, 3, 4
OBJECTS = (
    lambda: record(ENTRY, "Attacker Entry Position", (-1800, 0, 0)),
    lambda: record(HUGE, "Asteroid Huge", (-900, 0, 0)),
    lambda: record(FIELD, "Asteroid Field Large", (900, 300, 0)),
    lambda: record(SMALL, "Asteroid Small", (-400, 10, 0)),
)


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


def idle(app):
    """Run the zero-delay idle callbacks (the arrival push, the panel flush)."""
    for _ in range(3):
        app.processEvents()


def open_space(window, app, document, shell, xml=None, panel=True):
    window.show_document(document)
    window.template_provider.xml = space_catalogue() if xml is None else xml
    window._refresh_templates()
    app.processEvents()
    if shell == "modern" and window.shell.name != "modern":
        assert switch(window, app, "modern")[0]
    return show_panel(window, app) if panel else None


def hide(document, *ids):
    """Hide ``ids`` through a real sidecar layer (P8-D11)."""
    return layered(document, layers=[UserLayer("H", tuple(ids), hidden=True)])


@pytest.fixture
def arrival_window(make_window, app, shell):
    window = make_window()
    document = hide(space_gameplay_map([make() for make in OBJECTS]), SMALL)
    panel = open_space(window, app, document, shell)
    return window, panel


def click_box(check):
    """A real click on the checkbox's indicator (its left end)."""
    QTest.mouseClick(check, Qt.LeftButton, Qt.NoModifier, QPoint(6, check.height() // 2))


def layer_on(window, app, panel):
    """The layer on through the Gameplay panel's checkbox (a real click)."""
    check = panel.arrival_check
    assert check.isVisible() and check.isEnabled() and not check.isChecked()
    click_box(check)
    assert window.controllers.view.get("arrival_visible") is True
    idle(app)


def guide(report):
    (only,) = report.guides
    return only


def test_layer_off_by_default_and_space_only(make_window, app, shell):
    window = make_window()
    view = window.controllers.view
    assert view.get("arrival_visible") is False and view.setting("arrival_visible").default is False
    panel = open_space(window, app, space_gameplay_map([make() for make in OBJECTS]), shell)
    gameplay_controller = window.controllers.gameplay
    assert gameplay_controller.arrival_overlay() is None          # off: nothing drawn, nothing read
    state = view.setting("arrival_visible").applies(view)
    assert state.enabled and panel.arrival_check.isVisible()
    # A land map: the layer is disabled with its reason, the box hidden, no overlay.
    window.show_document(gameplay_map([make() for make in LAND_OBJECTS], num_players=2, path="land.ted"))
    window.template_provider.xml = catalogue()
    window._refresh_templates()
    idle(app)
    panel = show_panel(window, app)
    state = view.setting("arrival_visible").applies(view)
    assert not state.enabled and state.reason == "Space maps only" and state.tooltip == "Space maps only"
    assert not panel.arrival_check.isVisible()
    view.set("arrival_visible", True)
    idle(app)
    assert gameplay_controller.arrival_overlay() is None
    assert window.view._feature_overlays.arrival is None
    # Nothing is read for the layer on land, even with it on.
    window.document.move_objects({3: (340., 300.)})
    reads = gameplay_controller.report_reads
    assert gameplay_controller.arrival_overlay() is None and gameplay_controller.report_reads == reads


def test_report_flags_blocking_damaging_and_hidden(arrival_window, app):
    window, panel = arrival_window
    hub = window.controllers
    controller = hub.gameplay
    doc = window.document
    assert not hub.objects.visible(SMALL)
    layer_on(window, app, panel)
    first = controller.marker_report()
    line = guide(first)
    # The hidden rock counts (P8-D11); the field misses the line.
    assert line.objectid == ENTRY and line.blocking == (HUGE, SMALL) and line.damaging == ()
    assert line.start == (-1800., 0.) and line.end == (0., 0.)
    overlay = controller.arrival_overlay()
    assert window.view._feature_overlays.arrival is overlay
    assert [h.objectid for h in overlay.crossed] == [HUGE, SMALL]
    codes = {w.code: w for w in first.warnings}
    blocked = codes["arrival-blocked"]
    assert blocked.objectids == (ENTRY, HUGE, SMALL) and "arrival-damaging" not in codes
    assert blocked.message == ("Spawn or entry point 1's arrival line to the centre crosses 2 impassable asteroid "
                               "objects (ASTEROID HUGE, ASTEROID SMALL): impassable: in FoC, ships went round rocks at "
                               "z 0, -140 and -1140 and a fake field at z 0, outside the obstacle radius (E10)")
    assert blocked.confidence == ("OBSERVED in FoC (XML flag; ships went round rocks at z 0, "
                                  "-140, -1140 and a fake field at z 0, E10)")
    assert any(text.startswith("Spawn or entry point 1's arrival line") for text in panel.warning_texts())
    # A real 2D drag moves the field onto the line: the next idle push flags it.
    window.view_host.show_workspace("2d")
    hub.session_controller.set("tool", "Select")
    window.view.fit()
    app.processEvents()
    rig = (window, doc, hub, window.view)
    two_d.event(rig, QMouseEvent.Type.MouseButtonPress, 900, 300)
    two_d.event(rig, QMouseEvent.Type.MouseMove, 300, 150)
    two_d.event(rig, QMouseEvent.Type.MouseMove, -300, 0)
    two_d.event(rig, QMouseEvent.Type.MouseButtonRelease, -300, 0)
    moved = doc.object(FIELD).position
    assert abs(moved[0] - -300) < 40 and abs(moved[1]) < 40, moved
    assert window.view._feature_overlays.arrival is overlay       # until the idle push
    idle(app)
    line = guide(controller.marker_report())
    assert line.blocking == (HUGE, SMALL) and line.damaging == (FIELD,)
    shown = window.view._feature_overlays.arrival
    assert shown is controller.arrival_overlay() and shown is not overlay
    assert shown.guides[0].state == "blocking" and [h.objectid for h in shown.crossed] == [HUGE, FIELD, SMALL]
    damaging = [t for t in panel.warning_texts() if "asteroid field" in t]
    assert damaging == ["Spawn or entry point 1's arrival line to the centre crosses 1 asteroid field (ASTEROID FIELD "
                        "LARGE): not blocking (a corvette crossed one in FoC); in FoC a Nebulon-B "
                        "(ASTEROID_FIELD_DAMAGE) lost shield and hull only while moving inside one and was "
                        "routed round it (E10) "
                        "[OBSERVED in FoC (XML flag; passable; damages ASTEROID_FIELD_DAMAGE ships while they move, E10)]"]
    # Undo returns to the first state.
    window.command_actions["edit.undo"].trigger()
    idle(app)
    line = guide(controller.marker_report())
    assert line.blocking == (HUGE, SMALL) and line.damaging == ()
    assert window.view._feature_overlays.arrival.guides == first.guides
    assert not any("asteroid field" in t for t in panel.warning_texts())
    # Another space map replaces the overlay with its own.
    other = space_gameplay_map([record(7, "Player_1_Spawn_Point_Marker", (0, 1800, 0), owner=0),
                                record(8, "Asteroid Field Small", (0, 900, 0))], path="other.ted")
    window.show_document(other)
    window.template_provider.xml = space_catalogue()
    window._refresh_templates()
    idle(app)
    shown = window.view._feature_overlays.arrival
    assert shown is controller.arrival_overlay()
    assert [(g.objectid, g.start, g.damaging) for g in shown.guides] == [(7, (0., 1800.), (8,))]
    assert [h.objectid for h in shown.crossed] == [8]


@pytest.fixture
def d3d_arrival_window(make_window, app, shell, monkeypatch):
    """The 3D view is the real Direct3D view with only GPU work replaced."""
    from tededit.ui import d3d_view, main_window
    from editing_helpers import TerrainPickingD3DView
    from test_d3d_view_lifecycle import FakeRenderer
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    document = hide(space_gameplay_map([make() for make in OBJECTS]), SMALL)
    open_space(window, app, document, shell, panel=False)
    window.view_host.show_workspace("3d")
    app.processEvents()
    assert window.terrain_view is not None, window.renderer_failure
    panel = show_panel(window, app)
    yield window, panel
    window._retire_terrain_input()
    if window.terrain_view is not None:
        window.terrain_view.cleanup()


def test_drawn_in_2d_and_3d(d3d_arrival_window, app, monkeypatch):
    from tededit.ui.terrain3d import Terrain3DView
    window, panel = d3d_arrival_window
    controller = window.controllers.gameplay
    assert window.view._feature_overlays.arrival is None
    layer_on(window, app, panel)
    overlay = controller.arrival_overlay()
    assert overlay is not None
    assert window.view._feature_overlays.arrival is overlay
    assert window.terrain_view._feature_overlays.arrival is overlay
    # 2D: one cached path set per overlay.
    window.view_host.show_workspace("2d")
    app.processEvents()
    window.view.viewport().repaint()
    if window.view.overlay_style == "modern":
        assert_modern_arrival_draws(window, app, monkeypatch)
        return
    cached = window.view._arrival_paths
    assert cached[0] is overlay and set(cached[1]) == {space_guides.COLOURS["blocking"]}
    assert set(cached[2]) == {space_guides.COLOURS["blocking"]}
    window.view.viewport().repaint()
    assert window.view._arrival_paths is cached
    # Direct3D: the guide's two ends flat at FEATURE_LIFT, and a 64-segment circle per crossed rock.
    rows = ov.feature_overlay_lines(window.terrain_view._feature_overlays, None)
    segments = space_guides.CIRCLE_SEGMENTS
    assert len(rows) == 2 + 2 * 2 * segments
    np.testing.assert_allclose(rows[:2, :3], [(-1800., 0., ov.FEATURE_LIFT), (0., 0., ov.FEATURE_LIFT)])
    np.testing.assert_allclose(rows[:, 2], ov.FEATURE_LIFT)
    colours = rows[:, 3].view(np.uint32)
    assert set(colours.tolist()) == {ov.ARRIVAL["blocking"]} == {0xFFFF4040}
    huge = rows[2:2 + 2 * segments, :2]
    np.testing.assert_allclose(np.hypot(huge[:, 0] + 900., huge[:, 1]), 280., atol=1e-3)
    # The GL view draws the same lines.
    view = Terrain3DView()
    try:
        view.resize(400, 300)
        view.set_model(window.document.to_model())
        view.set_document(window.document)
        view.set_feature_overlays(window.terrain_view._feature_overlays)
        np.testing.assert_allclose(view.feature_overlay_vertices()[:, :3], rows[:, :3])
    finally:
        view.cleanup()
        view.deleteLater()
        app.processEvents()


def assert_modern_arrival_draws(window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_d3d_overlays import overlay_scene
    from test_ui_overlay_style import _d3d_object_rows
    from tededit.ui.d3d_view import D3DTerrainView
    from tededit.ui.terrain3d import Terrain3DView

    guide, *hazards = window.view._gameplay_shapes
    assert isinstance(guide, Polyline)
    assert tuple(tuple(map(float, point[:2])) for point in guide.points_world) == ((-1800.0, 0.0), (0.0, 0.0))
    assert guide.stroke_argb == 0xFFFF4040
    assert len(hazards) == 2
    for hazard in hazards:
        assert isinstance(hazard, Polyline) and hazard.stroke_argb == guide.stroke_argb
        assert len(hazard.points_world) == space_guides.CIRCLE_SEGMENTS + 1
        assert tuple(hazard.points_world[0]) == tuple(hazard.points_world[-1])

    d3d = window.terrain_view
    assert isinstance(d3d, D3DTerrainView) and d3d.overlay_style == "modern"
    scene, renderer, _loaded = overlay_scene(monkeypatch, model=window.document.to_model())
    scene.set_document(window.document)
    scene.set_overlay_style(d3d.overlay_style)
    monkeypatch.setattr(d3d, "_overlays", scene)
    window.view_host.show_workspace("3d")
    app.processEvents()
    gl = Terrain3DView()
    try:
        assert d3d._sync_overlays() == []
        assert not scene.feature_draws
        gl.resize(*d3d.view_size())
        gl.set_model(window.document.to_model())
        gl.set_document(window.document)
        gl.camera = d3d.camera
        gl.set_overlay_style("modern")
        gl.set_feature_overlays(d3d._feature_overlays)
        assert not len(gl.feature_overlay_vertices())
        for rows in (_d3d_object_rows(scene, renderer), gl.object_overlay_screen_rows(*gl.view_size(), 1.0)):
            assert {guide.stroke_argb, MODERN_STYLE.outline_argb} <= set(rows[:, COLOUR_COLUMN].view(np.uint32))
    finally:
        scene.clear()
        gl.cleanup()
        gl.deleteLater()
        app.processEvents()


def test_zero_length_and_no_bounds(make_window, app, shell):
    """An entry at the centre flags only a field containing it; radius 0
    and nebulae never flag; without playable bounds the centre is (0, 0)."""
    window = make_window()
    objects = [record(1, "Attacker Entry Position", (500, 500, 0)),
               record(2, "Asteroid Field Large", (900, 500, 0)),          # contains the centre (r 700)
               record(3, "Asteroid Huge", (900, 900, 0)),                 # does not (r 280)
               record(4, "Space_Junk_Large_NO_Collision", (500, 500, 0)),
               record(5, "Nebula Large", (500, 500, 0))]
    document = space_gameplay_map(objects, bounds=((-1000., -1000.), (2000., 2000.)))
    open_space(window, app, document, shell)
    report = window.controllers.gameplay.marker_report()
    line = guide(report)
    assert line.start == line.end == (500., 500.)
    assert line.damaging == (2,) and line.blocking == () and report.hazards_unknown == 0
    assert {h.objectid for h in report.hazards} == {2, 3}
    window.show_document(space_gameplay_map([record(1, "Attacker Entry Position", (-1800, 0, 0)),
                                             record(3, "Asteroid Huge", (-900, 0, 0))], bounds=None, path="nb.ted"))
    window.template_provider.xml = space_catalogue()
    window._refresh_templates()
    idle(app)
    line = guide(window.controllers.gameplay.marker_report())
    assert line.end == (0., 0.) and line.blocking == (3,)


UNKNOWN_ONE = ("1 object's asteroid flags are unknown (no game XML for its type, or an unreadable flag): the "
               "arrival lines may cross it unflagged")


def test_unknown_flags_are_noted(make_window, app, shell):
    window = make_window()
    objects = [record(1, "Attacker Entry Position", (-1800, 0, 0)), record(2, "Odd_Flag_Rock", (-900, 0, 0))]
    panel = open_space(window, app, space_gameplay_map(objects), shell)
    report = window.controllers.gameplay.marker_report()
    assert report.hazards_unknown == 1 and UNKNOWN_ONE in report.notes and UNKNOWN_ONE in panel.notes.text()
    assert guide(report).blocking == guide(report).damaging == ()
    assert not any(w.code.startswith("arrival-") for w in report.warnings)
    # review (Review Focus 4): the line is drawn grey "unknown", never clear blue, in 2D and 3D.
    layer_on(window, app, panel)
    assert_drawn_unknown(window, app)
    # No game XML (the names known from the map's own templates): every object's flags are unknown.
    window.template_provider = space_provider_for(window.document, xml=False)
    window._refresh_templates()
    idle(app)
    report = window.controllers.gameplay.marker_report()
    assert report.hazards_unknown == 2
    assert ("2 objects' asteroid flags are unknown (no game XML for their types, or an unreadable flag): the "
            "arrival lines may cross them unflagged") in report.notes
    assert not any(w.code.startswith("arrival-") for w in report.warnings)
    assert_drawn_unknown(window, app)


def assert_drawn_unknown(window, app):
    overlay = window.view._feature_overlays.arrival
    assert overlay is window.controllers.gameplay.arrival_overlay() and overlay.unknown > 0
    assert [overlay.state_of(g) for g in overlay.guides] == ["unknown"]
    window.view_host.show_workspace("2d")
    app.processEvents()
    window.view.viewport().repaint()
    if window.view.overlay_style == "modern":
        (shape,) = window.view._gameplay_shapes
        assert isinstance(shape, Polyline) and len(shape.points_world) == 2
        assert shape.stroke_argb == 0xFFA0A0A0
        return
    cached = window.view._arrival_paths
    assert cached[0] is overlay and set(cached[1]) == {space_guides.COLOURS["unknown"]} == {"#a0a0a0"}
    assert space_guides.COLOURS["clear"] not in cached[1]
    rows = ov.feature_overlay_lines(FeatureOverlays(arrival=overlay), None)
    assert len(rows) == 2 and set(rows[:, 3].view(np.uint32).tolist()) == {ov.ARRIVAL["unknown"]} == {0xFFA0A0A0}


def test_toggle_never_touches_the_document(arrival_window, app):
    window, panel = arrival_window
    if window.view.overlay_style == "modern":
        clear_map = space_gameplay_map([OBJECTS[0]()])
        panel = open_space(window, app, clear_map, window.view.overlay_style)
    doc = window.document
    before = (hashlib.sha256(doc.preview_bytes).hexdigest(), doc.history.entries(), doc.dirty,
              [(o.objectid, tuple(o.position)) for o in doc.objects])
    layer_on(window, app, panel)
    assert window.view._feature_overlays.arrival is not None
    window.view_host.show_workspace("2d")
    app.processEvents()
    window.view.viewport().repaint()
    if window.view.overlay_style == "modern":
        (shape,) = window.view._gameplay_shapes
        assert isinstance(shape, Polyline) and shape.stroke_argb == 0xFF60C0FF
    else:
        assert window.view._arrival_paths is not None
    click_box(panel.arrival_check)
    idle(app)
    assert window.controllers.view.get("arrival_visible") is False
    assert window.view._feature_overlays.arrival is None
    if window.view.overlay_style == "modern":
        assert not window.view._gameplay_shapes
    else:
        assert window.view._arrival_paths is None             # no cached paths kept while off
    after = (hashlib.sha256(doc.preview_bytes).hexdigest(), doc.history.entries(), doc.dirty,
             [(o.objectid, tuple(o.position)) for o in doc.objects])
    assert after == before


def test_no_work_while_off(make_window, app, shell):
    window = make_window()
    open_space(window, app, space_gameplay_map([make() for make in OBJECTS]), shell, panel=False)
    if window.shell.name == "modern":
        panel = window.shell.right_panel
        panel.tabs.setCurrentIndex(0 if panel.tabs.currentWidget() is panel.gameplay else panel.tabs.currentIndex())
        assert panel.tabs.currentWidget() is not panel.gameplay
    else:
        window.gameplay_dock.hide()
    idle(app)
    controller = window.controllers.gameplay
    reads = controller.report_reads
    window.document.move_objects({FIELD: (-300., 0.)})
    assert not controller._arrival_pending                  # no idle push is even scheduled
    assert controller.arrival_overlay() is None             # and asking reads nothing
    idle(app)
    assert controller.report_reads == reads
    # With the layer on, the same move is read at idle (the guard above is real).
    window.controllers.view.set("arrival_visible", True)
    idle(app)
    reads = controller.report_reads
    window.document.move_objects({FIELD: (900., 300.)})
    idle(app)
    assert controller.report_reads == reads + 1
    # another overlay_changed (the balance's) between edits and the
    # idle push makes the views push the announced overlay, never read the report.
    shown = window.view._feature_overlays.arrival
    assert shown is not None and shown is controller.shown_arrival()
    window.document.move_objects({FIELD: (-300., 0.)})
    reads = controller.report_reads
    controller.overlay_changed.emit()
    assert controller.report_reads == reads and window.view._feature_overlays.arrival is shown
    idle(app)
    assert controller.report_reads == reads + 1 and window.view._feature_overlays.arrival is not shown


def test_c5_lists_arrival_warnings(arrival_window):
    window, _panel = arrival_window
    findings = run_check(window)
    (blocked,) = [f for f in findings if "arrival line" in f.message]
    assert blocked.rule == "C5" and blocked.severity == "warning"
    assert blocked.confidence == ("OBSERVED in FoC (XML flag; ships went round rocks at z 0, "
                                  "-140, -1140 and a fake field at z 0, E10)")
    assert blocked.objectids == (ENTRY, HUGE, SMALL)
    assert gameplay.WARNING_CONFIDENCE["arrival-damaging"] == ("OBSERVED in FoC (XML flag; passable; damages "
                                                               "ASTEROID_FIELD_DAMAGE ships while they move, E10)")


@pytest.mark.parametrize("how", ["map", "catalogue", "game"])
def test_an_invalidation_drops_the_shown_lines(arrival_window, app, how):
    """a replaced map, another catalogue or a game
    switch drops the shown lines at once, in the controller and every view,
    before any idle turn; the idle push then reads the new inputs."""
    window, panel = arrival_window
    controller = window.controllers.gameplay
    layer_on(window, app, panel)
    old = controller.shown_arrival()
    assert old is not None and window.view._feature_overlays.arrival is old
    if how == "map":
        window.show_document(space_gameplay_map([record(7, "Player_1_Spawn_Point_Marker", (0, 1800, 0), owner=0),
                                                 record(8, "Asteroid Field Small", (0, 900, 0))], path="other.ted"))
    elif how == "catalogue":
        window.template_provider.xml = space_catalogue()
        window._refresh_templates()
    else:
        window.set_game_folder(None)
    assert controller.shown_arrival() is None and window.view._feature_overlays.arrival is None
    idle(app)
    shown = controller.shown_arrival()
    assert shown is not old and window.view._feature_overlays.arrival is shown
    if how != "game":
        assert shown is not None


def test_the_same_failure_on_a_new_map_is_reported_again(arrival_window, app, monkeypatch):
    """the report-once memory is dropped with the
    lines, so the same failure on a replaced map says why again."""
    window, panel = arrival_window
    controller = window.controllers.gameplay
    statuses = []
    controller.status.connect(lambda level, text: statuses.append((level, text)))
    layer_on(window, app, panel)

    def broken(_report):
        raise RuntimeError("broken lines")
    monkeypatch.setattr(space_guides, "overlay", broken)
    window.document.move_objects({FIELD: (-300., 0.)})
    idle(app)
    window.document.move_objects({FIELD: (-200., 0.)})
    idle(app)
    assert sum("broken lines" in text for _level, text in statuses) == 1
    window.show_document(space_gameplay_map([make() for make in OBJECTS], path="again.ted"))
    window.template_provider.xml = space_catalogue()
    window._refresh_templates()
    idle(app)
    assert controller.shown_arrival() is None
    assert sum("broken lines" in text for _level, text in statuses) == 2
