"""Phase 7 verification criteria: live mirror (W4) for object creation: single, line,
spline and Rate scatter placement; never moves, rotates, deletes or fields."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import random

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import kernel, symmetry
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.d3d import overlays
from tededit.session import Session
from editing_helpers import app, object_map, fake_provider, fx  # noqa: F401

crc = kernel.import_kernel_module("crc").eaw_crc32
TEAM = "Team_00_Base_Position_Marker"


def team_provider(document):
    """fake_provider plus an index template named like a Team_NN marker."""
    module = kernel.import_kernel_module("ted_templates")
    provider = fake_provider(document)
    templates = dict(provider.index.templates)
    record = module.normalize_record(fx.modern_object_record(1, crc(TEAM), (0, 0, 0), (0, 0, 0)))
    templates[TEAM.upper()] = module.Template(TEAM, document.kind, record, False)
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)
    return provider


@pytest.fixture
def objects(app):
    hub = Controllers(Session(), prompts=Prompts())
    doc = object_map()
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.objects.provider = team_provider(doc)
    choice = next(c for c in hub.objects.provider.choices() if c.name == "PROP_A")
    hub.objects.set("placement_type", choice)
    hub.objects.set("mode", "Place")
    return hub.objects


def new_objects(doc, count=6):
    return doc.objects[count:]


def test_place_x_mirror_places_two_with_mirrored_heading(objects):
    doc = objects.session.map_document
    objects.hub.session_controller.set("mirror", "X")
    assert objects.begin_place((100.0, 200.0, 0.0), line=False)
    objects.drag_place((60.0, 200.0, 0.0))           # faces -x: heading 90
    assert objects.end_place()
    placed = new_objects(doc)
    assert len(placed) == 2 and doc.history.labels == ("Place object",)
    (a, b) = placed
    assert a.position[:2] == pytest.approx((100.0, 200.0)) and b.position[:2] == pytest.approx((540.0, 200.0))
    assert a.rotation[2] == pytest.approx(90.0, abs=1e-3) and b.rotation[2] == pytest.approx(270.0, abs=1e-3)
    assert a.type_crc == b.type_crc == crc("PROP_A")
    assert doc.undo() and len(doc.objects) == 6


def test_mirror_off_places_one_as_before(objects):
    doc = objects.session.map_document
    objects.begin_place((100.0, 200.0, 0.0), line=False)
    assert objects.end_place() and len(new_objects(doc)) == 1


def test_4way_place_and_ghost_images(objects):
    doc = objects.session.map_document
    objects.hub.session_controller.set("mirror", "4-way")
    images = objects.mirror_images([(100.0, 200.0)], 30.0, objects.get("placement_type"))
    assert images == ([(540.0, 200.0, 330.0), (100.0, 440.0, 150.0), (540.0, 440.0, 210.0)], "")
    assert objects.place([(100.0, 200.0)], 30.0, False, False)
    placed = new_objects(doc)
    assert sorted((round(o.position[0]), round(o.position[1]), round(o.rotation[2])) for o in placed) == [
        (100, 200, 30), (100, 440, 150), (540, 200, 330), (540, 440, 210)]


def test_line_and_spline_mirror(objects):
    doc = objects.session.map_document
    hub = objects.hub
    hub.session_controller.set("mirror", "Y")
    objects.set("spacing", 30.0)
    objects.begin_place((100.0, 100.0, 0.0), line=True)
    objects.drag_place((220.0, 100.0, 0.0))
    count = len(objects.placement.points)
    assert count >= 2
    assert objects.end_place()
    placed = new_objects(doc)
    assert len(placed) == 2 * count and doc.history.labels == ("Place line",)
    sources = sorted(o.position[:2] for o in placed if o.position[1] < 320)
    images = sorted(o.position[:2] for o in placed if o.position[1] > 320)
    assert [(x, 640.0 - y) for x, y in sources] == pytest.approx(images)
    # The spline: every position and its image, one entry.
    objects.set("mode", "Spline")
    objects.set("spline_interval", 60.0)
    objects.spline.add_point(100.0, 60.0)
    objects.spline.add_point(300.0, 160.0)
    plan = objects.spline.plan()
    half = len(plan.positions) // 2
    assert half >= 3 and len(plan.positions) == 2 * half
    for (x, y), h, (mx, my), mh in zip(plan.positions[:half], plan.headings[:half],
                                     plan.positions[half:], plan.headings[half:]):
        assert (mx, my) == pytest.approx((x, 640.0 - y))
        assert mh == pytest.approx(symmetry.mirror_heading("Y", 1, h))
    assert len(objects.spline.overlay().ghosts) == len(plan.positions)
    assert objects.spline_apply()
    assert doc.history.labels == ("Place line", "Place along spline")
    assert len(doc.objects) == 6 + 2 * count + len(plan.positions)


def test_rate_scatter_mirrors(objects, monkeypatch):
    from tededit.controllers import objects as module
    monkeypatch.setattr(module, "monotonic", lambda: 0)
    doc = objects.session.map_document
    objects.hub.session_controller.set("mirror", "X")
    objects.set("mode", "Scatter")
    objects.set("scatter_radius", 40.0); objects.set("scatter_rate", 2.0)
    objects.set("random_angle", True)
    objects.rng = random.Random(3)
    objects.begin_scatter((150.0, 300.0, 0.0))
    for now in (0.5, 1.0, 1.5):
        objects.tick_scatter(now)
    ghosts = objects.scatter_ghosts
    assert len(ghosts) == 8 and len(doc.objects) == 6
    assert objects.end_scatter()
    placed = new_objects(doc)
    assert len(placed) == 8 and doc.history.labels == ("Scatter objects",)
    sources = [o for o in placed if o.position[0] < 320]
    for source in sources:
        image = next(o for o in placed if o.position[0] > 320 and
                     abs(o.position[0] - (640.0 - source.position[0])) < 1e-3 and
                     abs(o.position[1] - source.position[1]) < 1e-3)
        assert image.rotation[2] == pytest.approx((360.0 - source.rotation[2]) % 360.0, abs=1e-3)


def test_team_type_placed_once_with_status(objects):
    doc = objects.session.map_document
    team = next(c for c in objects.provider.choices() if c.name.upper() == TEAM.upper())
    objects.set("placement_type", team)
    objects.hub.session_controller.set("mirror", "X")
    objects.begin_place((100.0, 200.0, 0.0), line=False)
    assert objects.end_place()
    assert len(new_objects(doc)) == 1
    assert "placed once" in objects.mirror_note and "Team_NN" in objects.mirror_note
    assert objects.mirror_images([(100.0, 200.0)], 0.0, team) == ([], objects.mirror_note)


def test_moves_rotates_deletes_are_not_mirrored(objects):
    doc = objects.session.map_document
    objects.hub.session_controller.set("mirror", "4-way")
    before = {o.objectid: (o.position, o.rotation) for o in doc.objects}
    objects.select([11])
    objects.move_selection_by(20.0, 0.0)
    objects.rotate(15.0)
    objects.select([12])
    objects.delete()
    after = {o.objectid: (o.position, o.rotation) for o in doc.objects}
    assert set(after) == set(before) - {12}
    changed = {oid for oid in after if after[oid] != before[oid]}
    assert changed == {11}


def test_cell_snap_applies_per_image(objects):
    doc = objects.session.map_document
    objects.set("cell_snap", True)
    objects.hub.session_controller.set("mirror", "X")
    # Block the image's own cell: it snaps to a free cell of its own.
    doc._apply_plane("passability", slice(10, 11), slice(27, 28), np.full((1, 1), 256, np.uint16),
                     label="Paint passability")
    assert objects.place([(101.0, 203.0)], 0.0, False, False)
    a, b = new_objects(doc)
    assert a.position[:2] == pytest.approx((100.0, 200.0))
    assert b.position[:2] != pytest.approx((540.0, 200.0))
    assert b.position[0] % 20 == 0 and b.position[1] % 20 == 0
    assert abs(b.position[0] - 540.0) <= 20 and abs(b.position[1] - 200.0) <= 20


def test_off_grid_image_skipped(objects):
    doc = objects.session.map_document
    objects.hub.session_controller.set("mirror", "X")
    # x 650 is off the 640-unit grid (the kernel seats it on the edge); its
    # image at -10 is off the grid and skipped, never moved onto the edge.
    assert objects.mirror_images([(650.0, 200.0)], 0.0, objects.get("placement_type")) == (
        [], "1 mirrored image off the map skipped")
    assert objects.place([(650.0, 200.0)], 0.0, False, False)
    assert len(new_objects(doc)) == 1
    assert "off the map skipped" in objects.mirror_note


def test_image_on_its_source_is_not_doubled(objects):
    """A point on the axis is its own image: one object, not two stacked."""
    doc = objects.session.map_document
    objects.hub.session_controller.set("mirror", "X")
    assert objects.place([(320.0, 200.0)], 0.0, False, False)
    assert len(new_objects(doc)) == 1


def test_4way_axis_spline_and_line_place_each_image_once(objects):
    """Review fix: on the X axis a position's Y and 180° images coincide;
    the spline, as single, line and scatter placement, places it once."""
    doc = objects.session.map_document
    objects.hub.session_controller.set("mirror", "4-way")
    objects.set("mode", "Spline")
    objects.set("spline_interval", 30.0)
    objects.set("spline_skip_occupied", False)
    objects.spline.add_point(320.0, 100.0)
    objects.spline.add_point(320.0, 220.0)
    plan = objects.spline.plan()
    keys = [(round(x, 3), round(y, 3)) for x, y in plan.positions]
    assert len(keys) == len(set(keys))
    sources = [k for k in keys if k[1] < 320]
    assert sorted(keys) == sorted(sources + [(x, round(640.0 - y, 3)) for x, y in sources])
    objects.spline_cancel()
    # Line placement along the axis: one image per position.
    objects.set("mode", "Place")
    objects.set("spacing", 30.0)
    objects.begin_place((320.0, 100.0, 0.0), line=True)
    objects.drag_place((320.0, 220.0, 0.0))
    count = len(objects.placement.points)
    assert objects.end_place()
    placed = [(round(o.position[0], 3), round(o.position[1], 3)) for o in new_objects(doc)]
    assert len(placed) == 2 * count == len(set(placed))
    # Rate scatter shares mirror_images: a point on the axis gets one image.
    assert objects.mirror_images([(320.0, 150.0)], 0.0, objects.get("placement_type"))[0] == [
        (320.0, 490.0, pytest.approx(180.0))]


def team_choice(objects):
    return next(c for c in objects.provider.choices() if c.name.upper() == TEAM.upper())


def test_team_type_places_once_at_the_press_in_every_mode(objects, monkeypatch):
    """Review fix (design call): under Mirror a Team_NN gesture places one
    object, at the press point, with no images, in every creation mode."""
    from tededit.controllers import objects as module
    doc = objects.session.map_document
    objects.set("placement_type", team_choice(objects))
    objects.hub.session_controller.set("mirror", "X")
    objects.set("spacing", 10.0)
    # Line: the ghosts and the commit are the press point alone.
    objects.begin_place((100.0, 200.0, 0.0), line=True)
    objects.drag_place((220.0, 200.0, 0.0))
    assert objects.placement.points == ((100.0, 200.0),)
    assert objects.end_place()
    assert [o.position[:2] for o in new_objects(doc)] == [pytest.approx((100.0, 200.0))]
    assert "placed once" in objects.mirror_note
    # Spline: one position at the first control point.
    objects.set("mode", "Spline")
    objects.set("spline_interval", 30.0)
    objects.spline.add_point(100.0, 400.0)
    objects.spline.add_point(260.0, 400.0)
    plan = objects.spline.plan()
    assert plan.positions == ((100.0, 400.0),) and len(objects.spline.overlay().ghosts) == 1
    assert "placed once" in objects.spline.status_text()
    assert objects.spline_apply()
    assert len(new_objects(doc)) == 2
    # Rate scatter: the press point, whatever the ticks.
    monkeypatch.setattr(module, "monotonic", lambda: 0)
    objects.set("mode", "Scatter")
    objects.set("scatter_radius", 40.0); objects.set("scatter_rate", 4.0)
    objects.rng = random.Random(3)
    objects.begin_scatter((150.0, 500.0, 0.0))
    for now in (0.5, 1.0, 1.5):
        objects.tick_scatter(now)
    assert [g[1][:2] for g in objects.scatter_ghosts] == [pytest.approx((150.0, 500.0))]
    assert objects.end_scatter()
    assert len(new_objects(doc)) == 3
    assert new_objects(doc)[-1].position[:2] == pytest.approx((150.0, 500.0))


def test_team_type_line_without_mirror_is_unchanged(objects):
    doc = objects.session.map_document
    objects.set("placement_type", team_choice(objects))
    objects.set("spacing", 10.0)
    objects.begin_place((100.0, 200.0, 0.0), line=True)
    objects.drag_place((220.0, 200.0, 0.0))
    count = len(objects.placement.points)
    assert count > 1 and objects.end_place()
    assert len(new_objects(doc)) == count


def test_images_dedupe_across_the_whole_gesture(objects, monkeypatch):
    """Review fix (design call): an image that coincides with any position
    the gesture already places, original or image, is skipped; originals
    are always kept. A symmetric line across the X axis places each
    coordinate once."""
    from tededit.controllers import objects as module
    doc = objects.session.map_document
    objects.hub.session_controller.set("mirror", "X")
    objects.set("spacing", 10.0)
    objects.begin_place((260.0, 200.0, 0.0), line=True)
    objects.drag_place((380.0, 200.0, 0.0))
    xs = {round(p[0], 3) for p in objects.placement.points}
    assert xs == {260.0, 290.0, 320.0, 350.0}
    assert objects.end_place()
    placed = [(round(o.position[0], 3), round(o.position[1], 3)) for o in new_objects(doc)]
    # The originals and the one image (380) that stands on none of them.
    assert sorted(placed) == [(x, 200.0) for x in (260.0, 290.0, 320.0, 350.0, 380.0)]
    # The spline across the axis: its positions are their own images.
    objects.set("mode", "Spline")
    objects.set("spline_interval", 30.0)
    objects.set("spline_skip_occupied", False)
    objects.spline.add_point(260.0, 300.0)
    objects.spline.add_point(380.0, 300.0)
    keys = [(round(x, 3), round(y, 3)) for x, y in objects.spline.plan().positions]
    assert len(keys) == len(set(keys)) and objects.spline.plan().mirrored == 0
    objects.spline_cancel()
    # Rate scatter: a later original is kept even where an earlier image
    # stands; its own image, on the earlier original, is skipped.
    monkeypatch.setattr(module, "monotonic", lambda: 0)
    objects.set("mode", "Scatter")
    objects.set("random_angle", False)
    objects.begin_scatter((300.0, 500.0, 0.0))
    ticks = iter([[(300.0, 500.0)], [(340.0, 500.0)]])
    monkeypatch.setattr(objects.scatter, "tick", lambda now: next(ticks, []))
    objects.scatter_ghosts = ()
    objects._scatter_points, objects._scatter_headings, objects._scatter_snaps = [], [], []
    objects.tick_scatter(0.5)
    objects.tick_scatter(1.0)
    assert sorted(round(g[1][0], 3) for g in objects.scatter_ghosts) == [300.0, 340.0, 340.0]


def test_ghost_images_reach_both_views(app, make_window, monkeypatch):
    from test_ui_objects_2d import pixel, event  # noqa: F401
    from PySide6.QtGui import QMouseEvent
    window = make_window(); doc = object_map(); window.show_document(doc)
    hub = window.controllers; window.template_provider = fake_provider(doc)
    hub.objects.set("placement_type", next(c for c in hub.objects.provider.choices() if c.name == "PROP_A"))
    hub.objects.set("mode", "Place"); window.view.fit(); app.processEvents()
    hub.session_controller.set("mirror", "X")
    event((window, doc, hub, window.view), QMouseEvent.Type.MouseMove, 100, 200)
    state = window.view._object_overlays
    assert state.ghost is not None
    assert [g[1][:2] for g in state.mirror_ghosts] == [pytest.approx((540.0, 200.0), abs=1.0)]
    assert state.mirror_ghosts[0] in overlays.ghost_list(state)


def test_ghost_images_follow_a_mirror_change_without_motion(app, make_window):
    """Review fix: changing Mirror with the pointer still rebuilds the
    retained placement ghost's images (they were built on hover only)."""
    from test_ui_objects_2d import event
    from PySide6.QtGui import QMouseEvent
    window = make_window(); doc = object_map(); window.show_document(doc)
    hub = window.controllers; window.template_provider = fake_provider(doc)
    hub.objects.set("placement_type", next(c for c in hub.objects.provider.choices() if c.name == "PROP_A"))
    hub.objects.set("mode", "Place"); window.view.fit(); app.processEvents()
    event((window, doc, hub, window.view), QMouseEvent.Type.MouseMove, 100, 200)
    state = window.view._object_overlays
    assert state.ghost is not None and state.mirror_ghosts == ()
    hub.session_controller.set("mirror", "X")
    assert [g[1][:2] for g in window.view._object_overlays.mirror_ghosts] == [
        pytest.approx((540.0, 200.0), abs=1.0)]
    hub.session_controller.set("mirror", "Off")
    assert window.view._object_overlays.mirror_ghosts == ()
    assert window.view._object_overlays.ghost == state.ghost


def test_images_dedupe_after_cell_snap(objects, monkeypatch):
    """with Cell Snap an original at x 319 and its image at 321 both
    snap to 320: the image is compared after snapping and dropped."""
    from tededit.controllers import objects as module
    doc = objects.session.map_document
    objects.set("cell_snap", True)
    objects.hub.session_controller.set("mirror", "X")
    assert objects.place([(319.0, 200.0)], 0.0, False, False)
    assert [o.position[:2] for o in new_objects(doc)] == [pytest.approx((320.0, 200.0))]
    # Rate scatter: its ghosts are the snapped positions, deduplicated alike.
    monkeypatch.setattr(module, "monotonic", lambda: 0)
    ticks = iter([[(319.0, 500.0)]])
    monkeypatch.setattr(module.ScatterStroke, "tick", lambda self, now: next(ticks, []))
    objects.set("mode", "Scatter")
    objects.set("random_angle", False)
    assert objects.begin_scatter((319.0, 500.0, 0.0))
    assert [g[1][:2] for g in objects.scatter_ghosts] == [pytest.approx((320.0, 500.0))]
    assert objects.end_scatter()
    assert len(new_objects(doc)) == 2


def test_scatter_without_cell_snap_keeps_the_raw_dedupe(objects, monkeypatch):
    """with Cell Snap off the scatter dedupes on raw positions only.
    A sample past the left edge clamps to x 0 (its image is off the map), and
    a later sample at x 640 still places its image at x 0 (P7-D2)."""
    from tededit.controllers import objects as module
    objects.hub.session_controller.set("mirror", "X")
    monkeypatch.setattr(module, "monotonic", lambda: 0)
    ticks = iter([[(-1.0, 200.0)], [(640.0, 200.0)]])
    monkeypatch.setattr(module.ScatterStroke, "tick", lambda self, now: next(ticks, []))
    objects.set("mode", "Scatter")
    objects.set("random_angle", False)
    assert objects.begin_scatter((-1.0, 200.0, 0.0))
    objects.tick_scatter(1)
    assert [g[1][0] for g in objects.scatter_ghosts] == [
        pytest.approx(0.0), pytest.approx(640.0), pytest.approx(0.0)]
    assert objects.end_scatter()
    doc = objects.session.map_document
    assert [o.position[0] for o in new_objects(doc)] == [
        pytest.approx(0.0), pytest.approx(640.0), pytest.approx(0.0)]


def test_mirror_change_keeps_a_shift_ghost_in_3d_select(app):
    """in 3D Select mode the placement ghost needs Shift held; a
    Mirror change with the pointer still keeps it and rebuilds its images."""
    from PySide6.QtCore import Qt
    from test_viewport_objects import ObjectSurface, mouse_move
    from tededit.ui.viewport_input import ViewportInput
    hub = Controllers(Session(), prompts=Prompts())
    doc = object_map()
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.objects.provider = fake_provider(doc)
    hub.objects.set("placement_type", next(c for c in hub.objects.provider.choices() if c.name == "PROP_A"))
    hub.objects.set("mode", "Select")
    surface = ObjectSurface()
    router = ViewportInput(surface, hub)
    router.set_effective_tool(hub.tool())
    try:
        router.move(mouse_move(100, 200, Qt.NoButton, Qt.ShiftModifier))
        ghost = surface.overlays.ghost
        assert ghost is not None and tuple(ghost[1][:2]) == (100, 200)
        hub.session_controller.set("mirror", "X")
        assert surface.overlays.ghost == ghost
        assert [g[1][:2] for g in surface.overlays.mirror_ghosts] == [pytest.approx((540.0, 200.0))]
        hub.session_controller.set("mirror", "Off")
        assert surface.overlays.ghost == ghost and surface.overlays.mirror_ghosts == ()
    finally:
        router.focus_out()


def line_rig(app, make_window, mirror):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QMouseEvent
    from test_ui_objects_2d import event
    window = make_window(); doc = object_map(); window.show_document(doc)
    hub = window.controllers; window.template_provider = team_provider(doc)
    hub.objects.set("placement_type", team_choice(hub.objects))
    hub.objects.set("mode", "Place"); hub.objects.set("spacing", 10.0)
    hub.session_controller.set("mirror", mirror)
    window.view.fit(); app.processEvents()
    rig = (window, doc, hub, window.view)
    line = Qt.ControlModifier | Qt.ShiftModifier
    event(rig, QMouseEvent.Type.MouseButtonPress, 100, 200, line)
    event(rig, QMouseEvent.Type.MouseMove, 220, 200, line)
    return window, doc, hub, rig, line


def test_team_line_ghost_stays_at_the_press(app, make_window):
    """a Team_NN line under Mirror previews its one object at the
    press, not at the dragged end, in every view (the 3D views draw the
    same ObjectOverlays.ghost)."""
    window, doc, hub, rig, _line = line_rig(app, make_window, "X")
    state = window.view._object_overlays
    assert state.ghost[1][:2] == pytest.approx((100.0, 200.0), abs=1.0)
    assert [p[:2] for p in state.line_preview] == [pytest.approx((100.0, 200.0), abs=1.0)]
    assert state.mirror_ghosts == ()
    assert [g[1][:2] for g in overlays.ghost_list(state)] == [pytest.approx((100.0, 200.0), abs=1.0)]


def test_team_line_preview_follows_a_mirror_change(app, make_window):
    """a Team_NN line started with Mirror off shows every object;
    turning Mirror on without motion shows exactly what release places."""
    from PySide6.QtGui import QMouseEvent
    from test_ui_objects_2d import event
    window, doc, hub, rig, line = line_rig(app, make_window, "Off")
    assert len(window.view._object_overlays.line_preview) > 1
    hub.session_controller.set("mirror", "X")
    state = window.view._object_overlays
    assert [p[:2] for p in state.line_preview] == [pytest.approx((100.0, 200.0), abs=1.0)]
    assert state.ghost[1][:2] == pytest.approx((100.0, 200.0), abs=1.0)
    event(rig, QMouseEvent.Type.MouseButtonRelease, 220, 200, line)
    assert len(doc.objects) == 7
    assert doc.objects[-1].position[:2] == pytest.approx((100.0, 200.0), abs=1.0)


def test_team_spline_honours_skip_occupied(objects):
    """the Team_NN position is chosen before Skip occupied; an
    occupied press places nothing rather than moving a later sample onto
    it, and a free press is placed."""
    doc = objects.session.map_document
    objects.hub.session_controller.set("mirror", "X")
    objects.set("placement_type", team_choice(objects))
    objects.set("mode", "Spline")
    objects.set("spline_interval", 30.0)
    objects.set("spline_skip_occupied", True)
    doc._apply_plane("passability", slice(10, 11), slice(5, 6), np.full((1, 1), 256, np.uint16),
                     label="Paint passability")
    objects.spline.add_point(100.0, 200.0)      # cell (5, 10): blocked
    objects.spline.add_point(260.0, 200.0)
    plan = objects.spline.plan()
    assert plan.positions == () and plan.skipped == 1
    objects.spline_cancel()
    objects.spline.add_point(100.0, 400.0)      # free
    objects.spline.add_point(260.0, 400.0)
    assert objects.spline.plan().positions == ((100.0, 400.0),)


from editing_helpers import make_window, fake_3d  # noqa: E402,F401
