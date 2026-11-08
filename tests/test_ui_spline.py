"""The Objects Spline mode in both shells (W3, Phase 7 verification criteria)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

from tededit import kernel, seeded, splines
from tededit.controllers import Controllers
from tededit.controllers.spline_tool import LABEL
from tededit.d3d import overlays
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from tededit.palette import Palette
from tededit.placement_tools import cell_free, footprint_cells, world_cell
from tededit.session import Session
from tededit.ui.classic.float_spin import STORED_VALUE_LABEL
from tededit.ui.classic.pane import ClassicPage, PageRow
from tededit.ui.main_window import MainWindow
from PySide6.QtWidgets import QApplication
from editing_helpers import (app, fake_3d, make_window, object_map, fake_provider,  # noqa: F401
                             settings_map, TerrainPickingD3DView)
from test_ui_interface_switch import switch
from test_ui_shaping import shell, click, key, pixel  # noqa: F401

crc = kernel.import_kernel_module("crc").eaw_crc32
NAMES = {crc("PROP_A"): "PROP_A", crc("PROP_B"): "PROP_B"}
LINE = ((100.0, 320.0), (300.0, 360.0), (520.0, 320.0))


@pytest.fixture
def spline_window(make_window, monkeypatch, app, shell):
    """Real CPU camera and picking in the 3D view (only GPU work replaced)."""
    from tededit.ui import d3d_view, main_window
    from test_d3d_view_lifecycle import FakeRenderer
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    window.show_document(object_map())
    window.set_type_names(NAMES)
    window.view_host.show_workspace("3d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    assert window.terrain_view is not None, window.renderer_failure
    window.terrain_view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
    objects = window.controllers.objects
    assert objects.set("placement_type", choice(objects, "PROP_A"))
    assert objects.set("mode", "Spline")
    assert window.controllers.tool() == "Place" and window.terrain_view.input.effective_tool == "Place"
    yield window
    window._retire_terrain_input()
    if window.terrain_view is not None:
        window.terrain_view.cleanup()


def choice(objects, name):
    return next(c for c in objects.provider.choices() if c.name == name and c.source == "map")


def statuses(objects):
    found = []
    objects.status.connect(lambda level, text: found.append((level, text)))
    return found


def unchanged(doc, count=6):
    return len(doc.objects) == count and doc.history.labels == () and not doc.dirty


def test_spline_preview_ghosts_then_enter_one_entry(spline_window):
    window, objects = spline_window, spline_window.controllers.objects
    doc = window.document
    objects.set("spline_interval", 50.0)
    for x, y in LINE:
        click(window, x, y)
    spline = objects.spline
    assert len(spline.points) == 3 and all(
        p == pytest.approx(q, abs=3.0) for p, q in zip(spline.points, LINE))
    overlay = spline.overlay()
    assert overlay is not None and len(overlay.points) == 3 and len(overlay.curve) == 2 * 16 + 1
    plan = spline.plan()
    expected = splines.spline_positions(spline.points, 50.0, rng=seeded.rng_for(1, spline.gesture))
    assert [p for p in plan.positions] == [(x, y) for x, y, _h in expected]
    assert len(overlay.ghosts) == len(plan.positions) >= 9
    assert window.terrain_view._object_overlays.spline == overlay
    assert overlays.ghost_list(window.terrain_view._object_overlays) == overlay.ghosts
    assert unchanged(doc)
    key(window, Qt.Key_Return)
    assert doc.history.labels == (LABEL,) and doc.dirty
    placed = doc.objects[6:]
    assert len(placed) == len(overlay.ghosts)
    for obj, (crc_, (x, y, z), heading) in zip(placed, overlay.ghosts):
        assert obj.type_crc == crc_ == crc("PROP_A")
        assert obj.position == pytest.approx((x, y, z), abs=1e-3)
        assert obj.rotation[2] == pytest.approx(heading, abs=1e-3)
    assert not spline.pending() and spline.overlay() is None
    assert window.terrain_view._object_overlays.spline is None
    assert set(window.controllers.session.selection) == {o.objectid for o in placed}
    assert doc.undo() and len(doc.objects) == 6


def test_commit_places_several_objects_with_one_notification(spline_window, monkeypatch):
    """The commit is one object transaction: one kernel staging, one
    document notification, one window pass."""
    window, objects = spline_window, spline_window.controllers.objects
    doc = window.document
    objects.set("spline_interval", 40.0)
    for point in LINE:
        assert objects.spline_add_point(*point)
    count = len(objects.spline.plan().positions)
    assert count >= 10
    notified, changed, staged = [], [], []
    doc.callbacks.append(lambda d: notified.append(d))
    original_changed = window._document_changed
    doc.callbacks[doc.callbacks.index(original_changed)] = lambda d: (changed.append(d), original_changed(d))
    original_stage = kernel.stage_object_operations
    monkeypatch.setattr(kernel, "stage_object_operations",
                        lambda *a, **k: (staged.append(True), original_stage(*a, **k))[1])
    assert objects.spline_apply()
    assert len(doc.objects) == 6 + count
    assert len(staged) == 1 and len(notified) == 1 and len(changed) == 1
    assert window.undo_action.isEnabled() and LABEL in window.undo_action.text()
    assert not window.controllers.registry.state("objects.spline_apply").enabled


KERNEL_READS = ("stage_operations", "stage_object_operations", "object_position", "import_kernel_module",
                "document_kind", "parse_readonly")


def watch_reads(monkeypatch, doc):
    """Record each kernel call and game-data footprint read as (scope, name):
    the scope is "preview" inside SplineTool._preview (preview generation),
    "idle" inside the idle preparation, "prepare" inside a synchronous
    SplineTool.prepare (within a gesture or a setting change) and "other"
    elsewhere."""
    from tededit.controllers import spline_tool
    reads, stack = [], []

    def scope_now():
        for scope in ("preview", "idle", "prepare"):
            if scope in stack:
                return scope
        return "other"

    def scoped(scope, original):
        def run(*args, **kwargs):
            stack.append(scope)
            try:
                return original(*args, **kwargs)
            finally:
                stack.pop()
        return run

    def recorded(name, original):
        def run(*args, **kwargs):
            reads.append((scope_now(), name))
            return original(*args, **kwargs)
        return run

    for scope, name in (("prepare", "prepare"), ("preview", "_preview"), ("idle", "_idle_prepare")):
        monkeypatch.setattr(spline_tool.SplineTool, name,
                            scoped(scope, getattr(spline_tool.SplineTool, name)))
    for name in KERNEL_READS:
        monkeypatch.setattr(kernel, name, recorded(name, getattr(kernel, name)))
    monkeypatch.setattr(doc, "obstacle_footprint", recorded("obstacle_footprint", doc.obstacle_footprint))
    return reads


def test_preview_never_calls_the_kernel_and_follows_undo(spline_window, monkeypatch, app):
    """Preview generation never reads the kernel or the game data: not for
    the first point, not after a map edit, not for a type it has not seen.
    The retained inputs are read at idle in the Spline mode; a gesture or a
    map edit reads nothing; only choosing a type not read before reads (its
    footprint, when it is chosen)."""
    window, objects = spline_window, spline_window.controllers.objects
    doc = window.document
    footprints = {crc("PROP_A"): (31.0, 13.0, -8.0, -4.0), crc("INDEX_ONLY"): (21.0, 11.0, -5.0, -3.0)}
    doc.obstacle_footprint = footprints.get
    # INDEX_ONLY: a placeable type that is not on the map.
    window.template_provider.index = fake_provider(doc).index
    window._refresh_templates()
    objects.set("spline_interval", 50.0)
    app.processEvents()                       # the idle turn after entering the mode
    reads = watch_reads(monkeypatch, doc)
    # The first point: everything was read at idle.
    assert objects.spline_add_point(*LINE[0])
    assert not [r for r in reads if r[0] in ("preview", "prepare")], reads
    objects.spline_add_point(*LINE[1])
    assert len(objects.spline.overlay().ghosts) > 0
    # Another edit, then its undo, under the pending spline: the preview's
    # skip test follows the objects as they now are, with nothing read.
    seen = len(reads)
    before = objects.spline.plan().positions
    assert doc.move_objects({11: before[2]})
    assert objects.spline.plan().positions != before
    assert doc.undo()
    assert objects.spline.plan().positions == before
    assert not [r for r in reads[seen:] if r[0] in ("preview", "prepare")], reads[seen:]
    # A type never seen before: its footprint is read when it is chosen.
    seen = len(reads)
    objects.set("palette", Palette((("PROP_A", 50), ("INDEX_ONLY", 50))))
    objects.set("spline_types", "Palette")
    assert ("prepare", "obstacle_footprint") in reads[seen:]
    assert {c.name for c in objects.spline.plan().choices} == {"PROP_A", "INDEX_ONLY"}
    # Points, drags and settings rebuild the preview with no read at all.
    seen = len(reads)
    objects.spline_add_point(*LINE[2])
    objects.spline.begin_drag(1)
    objects.spline.drag_to(300.0, 400.0)
    objects.spline.end_drag()
    objects.set("spline_jitter_across", 10.0)
    objects.set("spline_heading", "Random")
    assert len(objects.spline.overlay().ghosts) > 0
    assert not [r for r in reads[seen:] if r[0] in ("preview", "prepare")], reads[seen:]
    # After Esc, the next spline's first point is ready again by idle.
    assert objects.spline_cancel()
    app.processEvents()
    seen = len(reads)
    assert objects.spline_add_point(*LINE[0])
    assert not [r for r in reads[seen:] if r[0] in ("preview", "prepare")], reads[seen:]
    assert not [r for r in reads if r[0] == "preview"], reads


def test_catalogue_arriving_after_idle_is_read_at_idle(spline_window, monkeypatch, app):
    """The XML catalogue completes between the idle preparation and the
    first point: the footprints and the default interval it brings are read
    at the next idle turn, and the first point reads nothing."""
    from tededit.templates import XmlCatalogue
    window, objects = spline_window, spline_window.controllers.objects
    doc = window.document
    footprint = (61.0, 21.0, 0.0, 0.0)       # wider than the 20-unit default step
    loaded = []
    doc.obstacle_footprint = lambda type_crc: footprint if loaded else None
    objects.set("spline_interval", 0.0)       # Spacing plus the model's extent
    app.processEvents()                       # idle: no catalogue, no footprints
    reads = watch_reads(monkeypatch, doc)
    # MainWindow's XML completion: the catalogue (and the game data) change.
    loaded.append(True)
    monkeypatch.setattr(window, "game_data", object(), raising=False)
    window.template_provider.xml = XmlCatalogue({}, [], (), {"land": (), "space": ()})
    window._refresh_templates()
    seen = len(reads)
    app.processEvents()
    assert ("idle", "obstacle_footprint") in reads[seen:], reads[seen:]
    assert ("idle", "import_kernel_module") in reads[seen:], reads[seen:]   # the cold extent lookup
    seen = len(reads)
    for point in LINE:
        assert objects.spline_add_point(*point)
    assert not [r for r in reads[seen:] if r[0] != "other"], reads[seen:]
    plan = objects.spline.plan()
    raw, kept = expected_kept(LINE, plan.step, doc, footprint, gesture=objects.spline.gesture)
    assert plan.positions == tuple(kept) and plan.skipped == len(raw) - len(kept) > 0


def test_catalogue_arriving_during_a_drag_reaches_the_commit(spline_window, monkeypatch, app):
    """The XML catalogue completes while a control point is dragged: the
    idle preparation reads it but leaves the dragged preview alone; the
    focus loss that drops the drag rebuilds the preview, and Enter places
    from the new footprints (never a plan built from older inputs)."""
    from tededit.templates import XmlCatalogue
    window, objects = spline_window, spline_window.controllers.objects
    doc = window.document
    footprint = (61.0, 21.0, 0.0, 0.0)       # wider than the 20-unit default step
    loaded = []
    doc.obstacle_footprint = lambda type_crc: footprint if loaded else None
    objects.set("spline_interval", 0.0)
    app.processEvents()
    for point in LINE:
        assert objects.spline_add_point(*point)
    assert objects.spline.plan().skipped == 0      # no footprints yet
    spline = objects.spline
    assert spline.begin_drag(2) and spline.drag_to(530.0, 330.0)
    # MainWindow's XML completion, then its idle preparation, mid-drag.
    loaded.append(True)
    window.template_provider.xml = XmlCatalogue({}, [], (), {"land": (), "space": ()})
    window._refresh_templates()
    app.processEvents()
    assert spline.dragging == 2
    objects.cancel_transients()                     # focus loss: the drag is dropped
    assert spline.dragging is None and spline.pending()
    points = tuple(spline.points)
    raw, kept = expected_kept(points, spline.plan().step, doc, footprint, gesture=spline.gesture)
    assert len(raw) > len(kept)
    assert spline.plan().positions == tuple(kept)  # the preview follows at once
    assert len(spline.overlay().ghosts) == len(kept)
    assert objects.spline_apply()
    assert [o.position[:2] for o in doc.objects[6:]] == pytest.approx(
        [tuple(float(np.float32(v)) for v in p) for p in kept], abs=1e-3)


def test_apply_never_commits_a_plan_older_than_its_inputs(spline_window, monkeypatch, app):
    """Enter rebuilds the plan from the retained inputs when they changed
    after it was built (here: a catalogue read at idle mid-drag, then the
    drag released without a move)."""
    from tededit.templates import XmlCatalogue
    window, objects = spline_window, spline_window.controllers.objects
    doc = window.document
    footprint = (61.0, 21.0, 0.0, 0.0)
    loaded = []
    doc.obstacle_footprint = lambda type_crc: footprint if loaded else None
    objects.set("spline_interval", 0.0)
    app.processEvents()
    for point in LINE:
        assert objects.spline_add_point(*point)
    spline = objects.spline
    assert spline.begin_drag(1)
    loaded.append(True)
    window.template_provider.xml = XmlCatalogue({}, [], (), {"land": (), "space": ()})
    window._refresh_templates()
    app.processEvents()
    spline.dragging = None                          # released by a path that rebuilds nothing
    raw, kept = expected_kept(LINE, spline.plan().step, doc, footprint, gesture=spline.gesture)
    assert len(raw) > len(kept)
    assert objects.spline_apply()
    assert len(doc.objects) == 6 + len(kept)


def test_2d_space_picking_follows_bounds_edits(make_window, app):
    """The 2D view's space picking bounds follow a settings edit, its Undo
    and its Redo without reopening the map: MapDocument.playable_bounds
    reads the space playable pair (minis 7/8), inset from the +-5000 outer
    extent, which picking no longer falls back to."""
    from tededit.raster import world_to_grid
    window = make_window()
    doc = object_map("space")
    window.show_document(doc)
    app.processEvents()
    view = window.view

    def picks(x, y):
        pos = view.mapFromScene(view.grid_to_scene(*world_to_grid(x, y)))
        return view._pick_ground(QPointF(pos), allow_outside=False) is not None

    assert view._ground_bounds == (-4600.0, -4600.0, 4600.0, 4600.0) and picks(4300.0, 0.0)
    assert not picks(4800.0, 0.0)      # inside the outer extent, outside the playable rectangle
    assert doc.set_field("map.space_playable_max", None, (4000.0, 4000.0, 0.0))
    app.processEvents()
    assert view._ground_bounds == (-4600.0, -4600.0, 4000.0, 4000.0) and not picks(4300.0, 0.0)
    window.undo()
    app.processEvents()
    assert view._ground_bounds == (-4600.0, -4600.0, 4600.0, 4600.0) and picks(4300.0, 0.0)
    window.redo()
    app.processEvents()
    assert view._ground_bounds == (-4600.0, -4600.0, 4000.0, 4000.0) and not picks(4300.0, 0.0)


def test_playable_bounds_read_once_per_settings_state(app, settings_map, monkeypatch):
    """The document keeps its playable bounds with the settings state:
    object edits reuse them; a settings edit reads them again, from the
    current preview."""
    doc, _raw = settings_map
    bounds = doc.playable_bounds()
    reads = []
    original = kernel.import_kernel_module
    monkeypatch.setattr(kernel, "import_kernel_module",
                        lambda name: (reads.append(name), original(name))[1])
    assert doc.playable_bounds() == bounds
    x, y, _z = doc.object(11).position
    assert doc.move_objects({11: (x + 20.0, y)})
    assert doc.playable_bounds() == bounds and "ted_canvas" not in reads
    assert doc.set_field("map.playable_max", None, (700.0, 500.0, 0.0))
    reads.clear()             # the write's bounds gate reads its corners with the same reader
    assert doc.playable_bounds() == ((20.0, 20.0), (700.0, 500.0)) and reads.count("ted_canvas") == 1
    assert doc.playable_bounds() == ((20.0, 20.0), (700.0, 500.0)) and reads.count("ted_canvas") == 1


def test_playable_bounds_follow_field_edits_undo_redo_and_save(app, settings_map):
    """A real map.playable_min edit moves the bounds that Cell Snap and the
    spline's Skip occupied use; Undo, Redo, Save and Undo after Save follow."""
    doc, _raw = settings_map
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.objects.provider = fake_provider(doc)
    objects = hub.objects
    objects.set("placement_type", objects.provider.choices()[0])
    objects.set("mode", "Spline")
    objects.set("spline_interval", 10.0)
    for point in ((5.0, 30.0), (55.0, 30.0)):
        assert objects.spline_add_point(*point)

    def state():
        snapped = doc.placement_positions([(20.0, 20.0)], cell_snap=True)[0][:2]
        return doc.playable_bounds(), objects.spline.plan().skipped, tuple(snapped)

    old = state()
    assert old[0] == ((20.0, 20.0), (760.0, 560.0))
    assert old[1] > 0 and old[2] != (20.0, 20.0)     # cells with x or y at most 20 are outside
    new = (((-1.0, -2.0), (760.0, 560.0)), 0, (20.0, 20.0))
    assert hub.environment.commit_field("map.playable_min", None, (-1.0, -2.0, 0.0))
    assert state() == new
    assert doc.undo() and state() == old
    assert doc.redo() and state() == new
    doc.save()
    assert state() == new
    assert doc.undo() and state() == old


def hub_objects(kind="land"):
    hub = Controllers(Session())
    doc = object_map(kind)
    hub.session.set_document("map", doc)
    hub.objects.provider = fake_provider(doc)
    objects = hub.objects
    objects.set("placement_type", choice(objects, "PROP_A"))
    objects.set("mode", "Spline")
    return hub, doc, objects


def expected_kept(points, interval, doc, footprint, *, seed=1, gesture=1):
    """The oracle: Cell Snap's free-cell test, earlier points blocking later ones."""
    raw = splines.spline_positions(points, interval, rng=seeded.rng_for(seed, gesture))
    blocked = set(doc.obstacle_cells())
    kept = []
    for x, y, heading in raw:
        if not cell_free(*world_cell(x, y), doc.passability, blocked, doc.playable_bounds()):
            continue
        blocked.update(footprint_cells(x, y, float(np.float32(heading)), *footprint))
        kept.append((x, y))
    return raw, kept


def test_skip_occupied_uses_cell_snap_free_test(app):
    hub, doc, objects = hub_objects()
    footprint = (31.0, 13.0, -8.0, -4.0)
    doc.obstacle_footprint = lambda type_crc: footprint
    doc.passability[16, 10] = 2           # a Steep cell under the line
    doc.passability[16, 20] = 0x100       # Impassable
    objects.set("spline_interval", 12.0)
    points = ((100.0, 320.0), (500.0, 320.0))
    for point in points:
        objects.spline_add_point(*point)
    plan = objects.spline.plan()
    raw, kept = expected_kept(points, 12.0, doc, footprint, gesture=objects.spline.gesture)
    assert plan.positions == tuple(kept)
    assert plan.skipped == len(raw) - len(kept) > 0
    assert (200.0, 320.0) not in plan.positions and (400.0, 320.0) not in plan.positions
    # Skip occupied off: every position on the map is placed.
    objects.set("spline_skip_occupied", False)
    assert len(objects.spline.plan().positions) == len(raw) and objects.spline.plan().skipped == 0
    objects.set("spline_skip_occupied", True)
    assert objects.spline_apply()
    assert [o.position[:2] for o in doc.objects[6:]] == pytest.approx(
        [tuple(float(np.float32(v)) for v in p) for p in kept], abs=1e-3)
    assert doc.history.labels == (LABEL,)


def test_palette_types_follow_weights_with_seed(app):
    hub, doc, objects = hub_objects()
    objects.set("palette", Palette((("PROP_A", 20), ("PROP_B", 80))))
    objects.set("spline_types", "Palette")
    objects.set("spline_interval", 20.0)
    objects.set("spline_seed", 9)
    objects.set("spline_skip_occupied", False)
    points = ((60.0, 200.0), (300.0, 260.0), (600.0, 200.0))
    for point in points:
        objects.spline_add_point(*point)
    gesture = objects.spline.gesture
    rng = seeded.rng_for(9, gesture)
    raw = splines.spline_positions(points, 20.0, rng=rng)
    names = objects.get("palette").choose(rng, len(raw))
    plan = objects.spline.plan()
    assert [c.name for c in plan.choices] == names
    assert names.count("PROP_B") > 2 * names.count("PROP_A") > 0
    assert [g[0] for g in objects.spline.overlay().ghosts] == [crc(n) for n in names]
    assert objects.spline_apply()
    assert [o.type_crc for o in doc.objects[6:]] == [crc(n) for n in names]
    # The same seed on the same gesture of a reopened map gives the same types.
    again = MapDocument.from_bytes(object_map().preview_bytes, doc.path)
    hub.session.set_document("map", again)
    objects.provider = fake_provider(again)
    while again.gesture_counter < gesture - 1:
        again.next_gesture()
    for point in points:
        objects.spline_add_point(*point)
    assert objects.spline.gesture == gesture
    assert [c.name for c in objects.spline.plan().choices] == names
    objects.set("spline_seed", 10)
    assert [c.name for c in objects.spline.plan().choices] != names
    # Re-roll picks a new seed, deterministically.
    objects.spline_reroll()
    assert objects.get("spline_seed") not in (9, 10)


def test_palette_commit_resolves_each_type_once(app):
    """A mixed-type commit resolves each distinct template once, not once
    per position."""
    hub, doc, objects = hub_objects()
    objects.set("palette", Palette((("PROP_A", 50), ("PROP_B", 50))))
    objects.set("spline_types", "Palette")
    objects.set("spline_interval", 20.0)
    objects.set("spline_skip_occupied", False)
    for point in ((60.0, 200.0), (300.0, 260.0), (600.0, 200.0)):
        objects.spline_add_point(*point)
    names = [c.name for c in objects.spline.plan().choices]
    assert len(names) > 10 and set(names) == {"PROP_A", "PROP_B"}
    resolved = []
    original = objects.provider.resolve
    objects.provider.resolve = lambda c: (resolved.append(c.name), original(c))[1]
    assert objects.spline_apply()
    assert sorted(resolved) == ["PROP_A", "PROP_B"]
    assert [o.type_crc for o in doc.objects[6:]] == [crc(n) for n in names]


def test_empty_palette_or_missing_type_refused_with_status(app):
    hub, doc, objects = hub_objects()
    reports = statuses(objects)
    objects.set("spline_types", "Palette")
    for point in LINE:
        objects.spline_add_point(*point)
    assert not objects.spline_apply() and unchanged(doc)
    assert "palette" in reports[-1][1]
    objects.set("spline_types", "Current type")
    objects.set("placement_type", None)
    assert not objects.spline_apply() and unchanged(doc)
    assert reports[-1] == ("warning", "Spline not placed: choose a type to place")


def drag(window, start, end, mods=Qt.NoModifier):
    view = window.terrain_view
    QTest.mousePress(view, Qt.LeftButton, mods, pixel(window, *start))
    QTest.mouseMove(view, pixel(window, *(np.add(start, end) / 2)))
    QTest.mouseMove(view, pixel(window, *end))
    QTest.mouseRelease(view, Qt.LeftButton, mods, pixel(window, *end))


def test_drag_and_remove_control_points(spline_window):
    window, objects = spline_window, spline_window.controllers.objects
    doc = window.document
    for x, y in LINE:
        click(window, x, y)
    spline = objects.spline
    middle = spline.points[1]
    drag(window, middle, (300.0, 440.0))
    assert len(spline.points) == 3 and spline.points[1] == pytest.approx((300.0, 440.0), abs=3.0)
    assert window.terrain_view._object_overlays.spline == spline.overlay()
    assert spline.overlay().points[1][:2] == pytest.approx(spline.points[1])
    # Ctrl+click off a point does nothing; on a point it removes it.
    click(window, 400.0, 200.0, Qt.ControlModifier)
    assert len(spline.points) == 3
    click(window, *spline.points[1], Qt.ControlModifier)
    assert len(spline.points) == 2 and spline.points[1] == pytest.approx(LINE[2], abs=3.0)
    # A plain click on a point does not add one.
    click(window, *spline.points[0])
    assert len(spline.points) == 2
    key(window, Qt.Key_Backspace)
    assert len(spline.points) == 1
    assert unchanged(doc)


def test_2d_route_reaches_the_spline(spline_window, app):
    window, objects = spline_window, spline_window.controllers.objects
    window.view_host.show_workspace("2d")
    app.processEvents()
    view = window.view
    assert view.object_tool == "Place"
    for gx, gy in ((5, 16), (15, 18), (26, 16)):
        QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(view.grid_to_scene(gx, gy)))
    assert len(objects.spline.points) == 3
    assert objects.spline.points[0] == pytest.approx((100.0, 320.0), abs=10)
    assert view._object_overlays.spline == objects.spline.overlay()
    view.setFocus()
    QTest.keyClick(view.viewport(), Qt.Key_Return)
    assert window.document.history.labels == (LABEL,)


def test_esc_and_tool_switch_cancel_without_entry(spline_window, app):
    window, objects = spline_window, spline_window.controllers.objects
    doc = window.document
    for x, y in LINE:
        click(window, x, y)
    key(window, Qt.Key_Escape)
    assert not objects.spline.pending() and window.terrain_view._object_overlays.spline is None
    assert unchanged(doc)
    # A focus loss keeps the pending spline.
    for x, y in LINE:
        click(window, x, y)
    window.terrain_view.input.focus_out()
    assert len(objects.spline.points) == 3
    # Another tool cancels it.
    assert window.controllers.session_controller.set("tool", "Raise")
    assert not objects.spline.pending() and unchanged(doc)
    window.controllers.session_controller.set("tool", "Place")
    assert objects.set("mode", "Spline")
    for x, y in LINE:
        objects.spline_add_point(x, y)
    # A mode change cancels it.
    assert objects.set("mode", "Place") and not objects.spline.pending()
    assert objects.set("mode", "Spline")
    for x, y in LINE:
        objects.spline_add_point(x, y)
    # A shell switch cancels it.
    target = "legacy" if window.shell.name == "modern" else "modern"
    assert switch(window, app, target) == (True, "")
    assert not objects.spline.pending() and unchanged(doc)
    assert objects.spline.overlay() is None


def test_map_replacement_cancels_the_spline(app):
    hub, doc, objects = hub_objects()
    for x, y in LINE:
        objects.spline_add_point(x, y)
    hub.session.set_document("map", object_map())
    assert not objects.spline.pending() and objects.spline.overlay() is None
    assert unchanged(doc)


def test_zero_length_spline_refused(app):
    hub, doc, objects = hub_objects()
    reports = statuses(objects)
    assert not objects.spline_apply()
    objects.spline_add_point(200.0, 200.0)
    objects.spline_add_point(200.0, 200.0)
    assert objects.spline.plan().positions == () and objects.spline.overlay().ghosts == ()
    assert not objects.spline_apply()
    assert reports[-1] == ("warning", "Spline not placed: a spline needs two distinct points")
    assert unchanged(doc) and objects.spline.pending()


def test_points_off_grid_are_clipped(app):
    hub, doc, objects = hub_objects()
    reports = statuses(objects)
    objects.set("spline_interval", 50.0)
    objects.set("spline_skip_occupied", False)
    points = ((-230.0, 330.0), (420.0, 330.0), (900.0, 330.0))
    for point in points:
        objects.spline_add_point(*point)
    raw = splines.spline_positions(points, 50.0, rng=seeded.rng_for(1, objects.spline.gesture))
    inside = [(x, y) for x, y, _h in raw if 0.0 <= x <= 640.0 and 0.0 <= y <= 640.0]
    plan = objects.spline.plan()
    assert plan.positions == tuple(inside) and plan.dropped == len(raw) - len(inside) > 0
    assert "off the map dropped" in reports[-1][1]
    assert objects.spline_apply()
    xs = [o.position[0] for o in doc.objects[6:]]
    # Dropped, never clamped onto the edge.
    assert len(xs) == len(inside) and all(0.0 < x < 640.0 for x in xs)
    assert xs.count(0.0) == 0 and xs.count(640.0) == 0
    assert f"{plan.dropped} off the map dropped" in reports[-1][1]


def test_space_map_spline(app):
    hub, doc, objects = hub_objects("space")
    objects.set("spline_interval", 100.0)
    for point in ((-300.0, 0.0), (300.0, 50.0)):
        objects.spline_add_point(*point)
    count = len(objects.spline.plan().positions)
    assert count >= 6 and objects.spline_apply()
    assert len(doc.objects) == 6 + count and doc.history.labels == (LABEL,)


def sloped_objects():
    """object_map's six props on terrain rising along x (vertex column i at
    i * 40 raw), so the ground differs under every spline position."""
    from pathlib import Path
    from editing_helpers import fx, selected_record
    records = [selected_record(11 + i, crc("PROP_A"), (40 + i * 20, 60, 0), (3, 4, 15), 0) for i in range(6)]
    cells = [(i % 33) * 40 for i in range(1089)]
    raw = fx.land_map(*records, grid=fx.height_grid(33, 33, cells=cells, layers=fx.layer_list(fx.retail_like_names())),
                      extra_terrain=fx.passability_chunk([1] * 1089))
    doc = MapDocument.from_bytes(raw, Path("sloped.ted"))
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.objects.provider = fake_provider(doc)
    objects = hub.objects
    objects.set("placement_type", choice(objects, "PROP_A"))
    objects.set("mode", "Spline")
    objects.set("spline_interval", 50.0)
    objects.set("spline_skip_occupied", False)
    return hub, doc, objects


def ground(doc, x, y):
    from tededit.terrain import sample_height
    return float(np.float32(sample_height(doc.heights.astype(np.float32) * doc.height_scale, x, y)))


def test_fixed_height_places_every_object_at_one_height(app):
    """Fixed height (QoL row 3.1a): every ghost and placed object at the
    terrain height under the first point, in one undo entry."""
    hub, doc, objects = sloped_objects()
    reports = statuses(objects)
    assert objects.set("spline_fixed_height", True)
    points = ((100.0, 320.0), (300.0, 360.0), (520.0, 320.0))
    for point in points:
        assert objects.spline_add_point(*point)
    plan = objects.spline.plan()
    start = ground(doc, *points[0])
    assert plan.z == start and len(plan.positions) >= 8
    assert {ghost[1][2] for ghost in objects.spline.overlay().ghosts} == {start}
    assert f"at height {start:.1f}" in reports[-1][1]
    assert objects.spline_apply()
    placed = doc.objects[6:]
    assert len(placed) == len(plan.positions) and doc.history.labels == (LABEL,)
    assert {float(o.position[2]) for o in placed} == {start}
    assert any(abs(ground(doc, *o.position[:2]) - start) > 10 for o in placed)    # not on the terrain
    assert doc.undo() and len(doc.objects) == 6


def test_typed_height_is_editable_until_commit(app):
    hub, doc, objects = sloped_objects()
    objects.set("spline_fixed_height", True)
    for point in ((100.0, 320.0), (520.0, 320.0)):
        objects.spline_add_point(*point)
    assert objects.set("spline_height", 75.5)
    assert objects.spline.plan().z == 75.5
    assert {ghost[1][2] for ghost in objects.spline.overlay().ghosts} == {75.5}
    assert objects.set("spline_height", 12.0)
    assert not objects.set("spline_height", float("nan"))
    assert objects.spline_apply()
    assert {float(o.position[2]) for o in doc.objects[6:]} == {12.0}
    assert doc.history.labels == (LABEL,)


def test_fixed_height_off_follows_the_terrain(app):
    hub, doc, objects = sloped_objects()
    assert objects.get("spline_fixed_height") is False
    objects.set("spline_height", 75.5)          # ignored while Fixed height is off
    for point in ((100.0, 320.0), (520.0, 320.0)):
        objects.spline_add_point(*point)
    assert objects.spline.plan().z is None
    assert objects.spline_apply()
    for obj in doc.objects[6:]:
        assert float(obj.position[2]) == pytest.approx(ground(doc, *obj.position[:2]), abs=1e-3)


def test_fixed_height_survives_save_reopen_and_redo(app, tmp_path):
    hub, doc, objects = sloped_objects()
    objects.set("spline_fixed_height", True)
    objects.set("spline_height", 33.25)
    for point in ((100.0, 320.0), (520.0, 320.0)):
        objects.spline_add_point(*point)
    assert objects.spline_apply()
    count = len(doc.objects) - 6
    assert doc.undo() and len(doc.objects) == 6
    assert doc.redo() and len(doc.objects) == 6 + count
    assert {float(o.position[2]) for o in doc.objects[6:]} == {33.25}
    path = tmp_path / "wall.ted"
    doc.save(path, backup=False)
    reopened = MapDocument.open(path)
    assert len(reopened.objects) == 6 + count
    assert {float(o.position[2]) for o in reopened.objects[6:]} == {33.25}


def test_fixed_height_is_absolute_with_a_layer_z_adjust(app):
    """Fixed height is the world z: a type's Layer_Z_Adjust is not added,
    so its Vertical Offset reads z - terrain - adjust."""
    from tededit.object_fields import FIELDS, stored_value
    hub, doc, objects = sloped_objects()
    doc.layer_z_adjust = lambda type_crc: 7.0
    objects.set("spline_fixed_height", True)
    objects.set("spline_height", 40.0)
    for point in ((100.0, 320.0), (520.0, 320.0)):
        objects.spline_add_point(*point)
    assert objects.spline_apply()
    field = next(f for f in FIELDS if f.key == "vertical_offset")
    for obj in doc.objects[6:]:
        assert float(obj.position[2]) == 40.0
        assert stored_value(obj, field, doc) == pytest.approx(40.0 - ground(doc, *obj.position[:2]) - 7.0, abs=1e-3)


def test_fixed_height_applies_to_mirror_images(app):
    hub, doc, objects = sloped_objects()
    hub.session_controller.set("mirror", "X")
    objects.set("spline_fixed_height", True)
    for point in ((100.0, 320.0), (220.0, 400.0)):
        objects.spline_add_point(*point)
    plan = objects.spline.plan()
    assert plan.mirrored > 0
    start = ground(doc, 100.0, 320.0)
    assert {ghost[1][2] for ghost in objects.spline.overlay().ghosts} == {start}
    assert objects.spline_apply()
    placed = doc.objects[6:]
    assert len(placed) == len(plan.positions) and any(o.position[0] > 320.0 for o in placed)
    assert {float(o.position[2]) for o in placed} == {start}


def test_fixed_height_is_land_only(app):
    hub, doc, objects = hub_objects("space")
    assert not objects.setting("spline_fixed_height").applies(objects).enabled
    objects.set("spline_fixed_height", True)
    for point in ((-300.0, 0.0), (300.0, 50.0)):
        objects.spline_add_point(*point)
    assert objects.spline.plan().z is None


@pytest.mark.parametrize("shell", ["legacy"])
def test_fixed_height_range_survives_a_switch_to_modern(spline_window, app):
    """Both shells' Height editors take the setting's full range: 6000 typed
    in Legacy shows in Modern and an edit there keeps the large value."""
    from tededit.ui.scatter_editors import OptionalNumber
    window, objects = spline_window, spline_window.controllers.objects
    assert objects.set("spline_fixed_height", True)
    legacy = window.placement_dock.spline_height
    legacy.check.setChecked(True)
    legacy.spin.setValue(6000.0)
    app.processEvents()
    assert objects.get("spline_height") == 6000.0
    assert switch(window, app, "modern") == (True, "")
    panel = window.shell.right_panel
    panel.focus_details("objects")
    app.processEvents()
    editor = panel.controls["objects.spline_height"]
    assert isinstance(editor, OptionalNumber)
    assert editor.spin.value() == 6000.0
    editor.spin.setValue(-7000.5)
    app.processEvents()
    assert objects.get("spline_height") == -7000.5


def test_settings_and_commands_reachable_in_both_shells(
    spline_window: MainWindow, app: QApplication,
) -> None:
    from PySide6.QtWidgets import QWidget
    from test_ui_shells import PHASE7_OBJECT_KEYS
    window = spline_window
    registry = window.controllers.registry
    settings = {k for k, _ in registry.settings() if k in PHASE7_OBJECT_KEYS}
    commands = {k for k, _ in registry.commands() if k in PHASE7_OBJECT_KEYS}
    assert settings | commands == PHASE7_OBJECT_KEYS and len(commands) == 6
    assert PHASE7_OBJECT_KEYS <= window.shell.reachable()
    # Concrete widgets: each setting bound to a live editor, each command to a trigger.
    shell = window.shell
    built = set()
    if shell.name == "modern":
        shell.right_panel.focus_details("objects")
        app.processEvents()
        built = set(shell.right_panel.controls) | set(shell.context_bar.controls)
    else:
        page: ClassicPage = shell.tool_pane.pages["objects"]
        assert "Advanced" not in page.groups
        assert page.groups["Object Add Tools"].isVisibleTo(window)
        app.processEvents()
    binder = shell.binder
    assert not {k for k in settings if not (binder.widgets.get(k) or binder.editors.get(k) or k in built)}
    assert not {c for c in commands if not (binder.triggers.get(c) or c in window.command_actions
                                            or window.findChild(QWidget, c))}
    assert "Spline" in [c.value for c in window.controllers.objects.choices("mode")]
    if window.shell.name == "legacy":
        spline_rows: list[PageRow] = [row for row in page.rows if row.key.startswith("objects.spline_")]
        assert {row.key for row in spline_rows} == {key for key in PHASE7_OBJECT_KEYS
                                                   if key.startswith("objects.spline_")}
        for row in spline_rows:
            # Owner policy keeps TED-Edit spline controls after the original groups.
            assert page.template_layout.row_groups[row.control] == "TED-Edit", row.key
            assert row.control.isVisibleTo(window), row.key
            assert row.label is not None and row.label.isVisibleTo(window), row.key
        assert window.controllers.objects.set("mode", "Place")
        # M2 keeps READ_ONLY rows visible with the controller's refusal reason.
        for row in spline_rows:
            assert row.control.isVisibleTo(window) and not row.control.isEnabled(), row.key
            if row.key in settings:
                # Classic spins retain the exact stored value after the refusal reason.
                reason: str = window.controllers.objects.applicability(row.key.split(".", 1)[1]).reason
                assert row.control.toolTip().partition(f"\n{STORED_VALUE_LABEL}")[0] == reason
            else:
                assert row.control.statusTip() == registry.state(row.key).reason


def test_palette_editor_edits_weights(spline_window, app):
    window, objects = spline_window, spline_window.controllers.objects
    registry = window.controllers.registry
    assert not registry.state("objects.palette_clear").enabled
    registry.run("objects.palette_add")
    objects.set("placement_type", choice(objects, "PROP_B"))
    registry.run("objects.palette_add")
    assert objects.get("palette").entries == (("PROP_A", 50), ("PROP_B", 50))
    if window.shell.name == "modern":
        window.shell.right_panel.focus_details("objects")
        app.processEvents()
        editor = window.shell.right_panel.controls["objects.palette"]
    else:
        editor = window.placement_dock.palette_editor
    assert editor.rowCount() == 2 and editor.item(1, 0).text() == "PROP_B"
    editor.cellWidget(1, 1).setValue(90)
    assert objects.get("palette").entries == (("PROP_A", 50), ("PROP_B", 90))
    registry.run("objects.palette_remove")
    assert objects.get("palette").entries == (("PROP_A", 50),) and editor.rowCount() == 1
    registry.run("objects.palette_clear")
    assert not objects.get("palette") and editor.rowCount() == 0


def test_spline_gestures_do_not_conflict(spline_window):
    registry = spline_window.controllers.registry
    assert registry.gesture_conflicts() == []
    ids = {g.id for g in registry.gestures()}
    assert {"objects.spline_point", "objects.spline_drag", "objects.spline_remove"} <= ids


# G14's rate Scatter and the line placement keep their behaviour: their tests run again here.
import test_object_placement_state as placement_tests  # noqa: E402
import test_object_scatter_ruler as g14  # noqa: E402


def scatter_objects():
    """test_object_scatter_ruler's ``objects`` fixture, fresh per test."""
    hub = Controllers(Session())
    hub.session.set_document("map", object_map())
    hub.objects.provider = fake_provider(hub.session.map_document)
    return hub.objects


def place_objects():
    """test_object_placement_state's ``objects`` fixture, fresh per test."""
    from types import SimpleNamespace
    hub = Controllers(Session(), host=SimpleNamespace(view_centre_point=lambda: (120, 120, 0)))
    hub.session.set_document("map", object_map())
    hub.objects.provider = fake_provider(hub.session.map_document)
    hub.objects.set("placement_type", next(c for c in hub.objects.provider.choices() if c.source == "map"))
    hub.objects.set("mode", "Place")
    return hub.objects


def test_rate_scatter_and_line_placement_unchanged(app, monkeypatch):
    with monkeypatch.context() as patch:
        g14.test_scatter_rate_and_one_entry(scatter_objects(), patch)
    g14.test_scatter_requires_type(scatter_objects())
    with monkeypatch.context() as patch:
        g14.test_scatter_commit_refusal_clears_previews(scatter_objects(), patch)
    placement_tests.test_place_press_release_one_entry(place_objects())
    placement_tests.test_line_place_one_entry(place_objects())


def spline_overlay():
    hub, doc, objects = hub_objects()
    objects.set("spline_interval", 60.0)
    for point in LINE:
        objects.spline_add_point(*point)
    return objects.spline.overlay()


def test_3d_lines_draw_the_curve_points_and_ghosts(app):
    from tededit.ui.viewport_input import ObjectOverlays
    overlay = spline_overlay()
    state = ObjectOverlays(spline=overlay)
    lines = overlays.object_overlay_lines(state)
    assert len(lines) == 2 * ((len(overlay.curve) - 1) + 3 * len(overlay.points))
    np.testing.assert_allclose(lines[0, :3], overlay.curve[0], atol=1e-4)
    boxes = overlays.object_overlay_lines(state, ghost_marker=True)
    assert len(boxes) == len(lines) + 24 * len(overlay.ghosts)
    # The curve is draped: each point sits LIFT above the ground (flat at 0 here).
    assert {z for _x, _y, z in overlay.curve} == {2.0}


from editing_helpers import flat_map, hub  # noqa: E402,F401
from test_terrain3d_editing import adapter, recorded_frame  # noqa: E402,F401


def test_gl_capture_draws_no_spline(adapter, monkeypatch, app):
    from tededit.ui.viewport_input import ObjectOverlays
    view = adapter
    overlay = spline_overlay()
    view.set_object_overlays(ObjectOverlays(spline=overlay))
    rows = view.object_overlay_vertices()
    assert len(rows) >= 2 * (len(overlay.curve) - 1) + 8 * len(overlay.ghosts)
    calls = recorded_frame(view, monkeypatch, capture=False)
    assert any(name == "glDrawArrays" and args[2] == len(rows) for name, args in calls)
    calls = recorded_frame(view, monkeypatch, capture=True)
    assert not any(name == "glDrawArrays" for name, _ in calls)


def test_hover_never_rebuilds_the_preview(spline_window, monkeypatch):
    from test_viewport_input import mouse_move
    window, objects = spline_window, spline_window.controllers.objects
    for x, y in LINE:
        click(window, x, y)
    overlay = objects.spline.overlay()
    built = []
    original = objects.spline._compute
    monkeypatch.setattr(objects.spline, "_compute", lambda doc: (built.append(doc), original(doc))[1])
    router = window.terrain_view.input
    for x, y in ((200.0, 250.0), (260.0, 300.0), (*LINE[1],), (420.0, 380.0)):
        point = pixel(window, x, y)
        router.move(mouse_move(point.x(), point.y(), Qt.NoButton))
    assert built == [] and objects.spline.overlay() is overlay
    assert window.terrain_view._object_overlays.spline is overlay
    # Over a control point the cursor offers the drag.
    point = pixel(window, *objects.spline.points[1])
    router.move(mouse_move(point.x(), point.y(), Qt.NoButton))
    assert objects.spline.hover == 1 and window.terrain_view.cursor().shape() == Qt.SizeAllCursor


@pytest.mark.parametrize("shell", ["modern"])
def test_modern_bar_shows_apply_and_cancel_while_pending(spline_window, app):
    window, objects = spline_window, spline_window.controllers.objects
    bar = window.shell.context_bar
    assert window.shell.entry == "Objects" or window.shell.activate_entry("Objects")
    app.processEvents()
    holder = bar.command_rows["objects"][0]
    assert holder.isHidden()
    for x, y in LINE:
        objects.spline_add_point(x, y)
    app.processEvents()
    assert not holder.isHidden()
    assert bar.controls["objects.spline_interval"].isVisibleTo(bar) or "objects.spline_interval" in {
        a.objectName() for a in bar.more_menu.actions()}
    objects.spline_cancel()
    app.processEvents()
    assert holder.isHidden()


def test_point_drag_refreshes_no_command_state(spline_window):
    """A drag move rebuilds the preview only: command availability (which
    reads the map's capabilities) is not re-evaluated per move."""
    window, objects = spline_window, spline_window.controllers.objects
    for x, y in LINE:
        objects.spline_add_point(x, y)
    refreshed = []
    objects.availability_changed.connect(lambda: refreshed.append(True))
    assert objects.spline.begin_drag(1)
    for step in range(5):
        objects.spline.drag_to(300.0, 360.0 + 10 * step)
    objects.spline.end_drag()
    assert refreshed == [] and objects.spline.points[1] == (300.0, 400.0)
