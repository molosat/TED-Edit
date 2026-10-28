"""Lock and hide at every entry point (P8-D11, Review Focus 2). Every lock
here is a real sidecar lock through ``layered``, never a monkeypatch."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent

from tededit import object_ops
from tededit.d3d.camera import EditorCamera
from tededit.object_layers import UserLayer
from editing_helpers import (TerrainPickingD3DView, app, event_pixel, fake_3d, fake_provider,  # noqa: F401
                             layered, make_window, object_map, object_offsets, retype_provider, seated_map)
from test_d3d_view_lifecycle import fake  # noqa: F401
from test_mirror_strokes import hub_for
from test_viewport_objects import click, move, press, release, rig  # noqa: F401
from test_map_transform import canvas_map, transform_map  # noqa: F401
from test_document_save import make_map  # noqa: F401
import test_ui_objects_2d as two_d

LOCKED = "Locked objects cannot be edited"


def lock(doc, *ids, hidden=()):
    layers = [UserLayer("L", tuple(ids), locked=True)] if ids else []
    if hidden:
        layers.append(UserLayer("H", tuple(hidden), hidden=True))
    return layered(doc, layers=layers)


def statuses(hub):
    entries = []
    hub.objects.status.connect(lambda level, text: entries.append((level, text)))
    return entries


def positions(doc):
    return {o.objectid: (tuple(o.position), tuple(o.rotation)) for o in doc.objects}


# --- Lock blocks -----------------------------------------------------------

def test_click_pick_skips_locked_rig(rig):
    doc, hub, surface, router = rig
    lock(doc, 12)
    surface.hit = 12
    press(rig, 60, 60); release(rig, 60, 60)
    assert hub.session.selection == ()
    move(rig, 60, 60, buttons=Qt.NoButton)
    assert surface.cursor == Qt.ArrowCursor


@pytest.fixture
def window_rig(make_window, app):
    """test_ui_objects_2d's rig: a Legacy window's real 2D map."""
    window = make_window(); doc = object_map(); window.show_document(doc)
    hub = window.controllers; window.template_provider = fake_provider(doc)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    hub.session_controller.set("tool", "Select"); window.view.fit(); app.processEvents()
    return window, doc, hub, window.view


def test_click_pick_skips_locked_2d(window_rig):
    window, doc, hub, view = window_rig
    lock(doc, 12)
    two_d.click(window_rig, 60, 60)
    assert hub.session.selection == ()
    two_d.click(window_rig, 40, 60)
    assert hub.session.selection == (11,)
    assert view.pick_object_at(QPointF(two_d.pixel(view, 60, 60))) is None


@pytest.fixture(params=["d3d", "gl"])
def view3d(request, app):
    from tededit.ui.terrain3d import Terrain3DView
    doc = object_map()
    if request.param == "d3d":
        request.getfixturevalue("fake")
        view = TerrainPickingD3DView()
    else:
        view = Terrain3DView()
    view.resize(800, 600)
    view.set_model(doc.to_model()); view.set_document(doc)
    view.camera = EditorCamera((60, 60, 0), 80, 0, 300)
    yield view, doc
    view.cleanup(); view.deleteLater(); app.processEvents()


def test_click_pick_skips_locked_3d(view3d):
    view, doc = view3d
    at = QPointF(event_pixel(view, (60.0, 60.0, 0.0)))
    assert view.pick_object_at(at) == 12
    view.set_locked_objects(frozenset({12}))
    assert view.pick_object_at(at) is None
    view.set_locked_objects(frozenset())
    assert view.pick_object_at(at) == 12


def test_hidden_not_picked_3d(view3d):
    view, doc = view3d
    at = QPointF(event_pixel(view, (60.0, 60.0, 0.0)))
    view.set_hidden_objects(frozenset({12}))
    assert view.pick_object_at(at) is None


class Recorder:
    def __init__(self): self.hidden, self.locked = [], []
    def set_hidden_objects(self, ids): self.hidden.append(frozenset(ids))
    def set_locked_objects(self, ids): self.locked.append(frozenset(ids))


def test_window_binds_hidden_and_locked_to_every_view(window_rig):
    window, doc, hub, view = window_rig
    recorder = Recorder()
    window._bind_object_visibility(recorder)
    lock(doc, 12, hidden=(14,))
    assert recorder.locked[-1] == {12} and recorder.hidden[-1] == {14}
    assert view.locked_objects == {12} and 14 in view.hidden_objects
    doc.undo()
    assert recorder.locked[-1] == frozenset() and recorder.hidden[-1] == frozenset()


def test_marquee_and_lasso_skip_locked(rig):
    doc, hub, surface, router = rig
    lock(doc, 12)
    press(rig, 30, 40); move(rig, 90, 80); release(rig, 90, 80)
    assert hub.session.selection == (11, 13)
    hub.objects.select(())
    from test_object_lasso import drag
    hub.objects.set("select_shape", "Lasso")
    drag(rig, [(30, 40), (90, 40), (90, 80), (30, 80), (30, 41)])
    assert set(hub.session.selection) == {11, 13}


def test_list_select_and_session_selection_drop_locked(app):
    doc = object_map()
    hub = hub_for(doc)
    hub.objects.select((11, 12))
    assert hub.session.selection == (11, 12)
    seen = []
    hub.objects.locked_changed.connect(seen.append)
    lock(doc, 12)
    assert hub.session.selection == (11,) and seen == [frozenset({12})]
    hub.objects.select((11, 12))
    assert hub.session.selection == (11,)
    assert not hub.objects.pickable(12) and hub.objects.locked_ids() == {12}


@pytest.mark.parametrize("via_redo", [False, True])
def test_drag_refuses_locked(app, via_redo):
    doc = object_map()
    hub = hub_for(doc)
    messages = statuses(hub)
    if via_redo:
        lock(doc, 12)
        doc.undo()
    hub.objects.select((11, 12))
    hub.objects.begin_drag(3, 3)
    labels = doc.history.labels
    if via_redo:
        doc.redo()
        labels = doc.history.labels
    else:
        lock(doc, 12)
        labels = doc.history.labels
    before = positions(doc)
    hub.objects.move_drag(5, 5, False)
    assert positions(doc) == before and doc.history.labels == labels
    assert LOCKED in messages[-1][1]


@pytest.mark.parametrize("how", ["rotate", "rotate_left", "rotate_right", "move_by"])
def test_nudge_refuses_locked(app, how):
    doc = object_map()
    hub = hub_for(doc)
    messages = statuses(hub)
    target = hub.objects.prepared_target() if how == "move_by" else None
    hub.objects.select((11, 12))
    target = hub.objects.prepared_target()
    lock(doc, 12)
    labels, before = doc.history.labels, positions(doc)
    if how == "rotate":
        hub.objects.rotate(objectids=(12,))
    elif how == "move_by":
        hub.objects.move_selection_by(10, 0, target=target)
    else:
        hub.session.set_selection((11, 12))      # a stale selection
        getattr(hub.objects, how)()
    assert positions(doc) == before and doc.history.labels == labels
    assert LOCKED in messages[-1][1]


def test_properties_draft_refuses_after_lock(app):
    doc = object_map()
    hub = hub_for(doc)
    messages = statuses(hub)
    hub.objects.select((11, 12))
    target = hub.objects.prepared_target()
    lock(doc, 12)
    labels, health = doc.history.labels, doc.field_values([12], "health")
    assert not hub.objects.set_field("health", 0.5, target=target)
    assert doc.history.labels == labels and doc.field_values([12], "health") == health
    assert LOCKED in messages[-1][1]
    with pytest.raises(ValueError):
        hub.objects.property_operations("health", 0.5, target=target)


def test_delete_refuses_locked(app):
    doc = object_map()
    hub = hub_for(doc)
    messages = statuses(hub)
    lock(doc, 12)
    labels = doc.history.labels
    hub.objects.delete((12,))
    assert 12 in {o.objectid for o in doc.objects} and doc.history.labels == labels
    assert LOCKED in messages[-1][1]


def test_replace_type_skips_locked(app):
    from tededit import kernel
    from tededit.templates import TemplateChoice
    doc = object_map()
    hub = hub_for(doc)
    hub.objects.provider = retype_provider(doc)
    messages = statuses(hub)
    lock(doc, 12)
    crc = kernel.import_kernel_module("crc").eaw_crc32
    result = hub.objects.replace_type(from_crc=crc("PROP_A"), to=TemplateChoice("PROP_C", "index"),
                                      scope="Whole map")
    assert list(result.mapping) == [11, 13] and 12 in {o.objectid for o in doc.objects}
    assert messages[-1][1].endswith("1 locked object skipped")


ARRANGE = ("objects.align", "objects.distribute", "objects.arrange_circle", "objects.arrange_grid",
           "objects.snap_headings", "objects.face_point", "objects.drop_to_terrain", "objects.raise_by")


@pytest.mark.parametrize("cid", ARRANGE)
def test_arrange_skips_locked(rig, cid):
    doc, hub, surface, router = rig
    doc.move_objects_keeping_offset({13: (80., 90.)}, label="Move objects")
    hub.objects.select((11, 12, 13, 14))
    lock(doc, 12)
    hub.objects.set("align_axis", "Y")
    hub.objects.set("snap_step", 90)
    before = positions(doc)
    assert hub.registry.run(cid)
    if cid == "objects.face_point":
        click(rig, 300, 300)
    after = positions(doc)
    assert after[12] == before[12]
    assert any(after[oid] != before[oid] for oid in (11, 13, 14))


def test_select_by_skips_locked(app):
    doc = object_map()
    hub = hub_for(doc)
    messages = statuses(hub)
    lock(doc, 12)
    hub.objects.select((11,))
    hub.objects.select_by("type", add=False)
    assert hub.session.selection == (13, 11)
    assert messages[-1][1].endswith("1 locked object skipped")


def test_face_point_armed_then_locked(rig):
    doc, hub, surface, router = rig
    hub.objects.select((11, 12))
    assert hub.registry.run("objects.face_point")
    lock(doc, 12)
    before = positions(doc)
    click(rig, 300, 300)
    after = positions(doc)
    assert after[12] == before[12] and after[11] != before[11]


def test_mirror_half_keeps_locked_target_objects(tmp_path):
    from test_mirror_half import build_map, provider_for
    doc = build_map(tmp_path, objects=[(11, "PROP_A", (100.0, 200.0, 0.0), 30.0, 2),
                                       (12, "PROP_B", (500.0, 300.0, 0.0), 0.0, 1),
                                       (13, "PROP_B", (520.0, 100.0, 0.0), 45.0, 1)])
    lock(doc, 12)
    plan = doc.mirror_plan("X", "left")
    assert plan.deleted == (13,) and plan.protected_kept == 1
    result = doc.mirror_half("X", "left", seam=0, renumber=False, provider=provider_for(doc))
    assert 12 in {o.objectid for o in doc.objects} and 13 not in {o.objectid for o in doc.objects}
    assert "1 locked or hidden object on the target side kept" in result.warnings


def test_mirror_half_keeps_hidden_target_objects(tmp_path):
    """Mirror map half protected locked objects only; a
    hidden one on the target side was deleted."""
    from test_mirror_half import build_map, provider_for
    doc = build_map(tmp_path, objects=[(11, "PROP_A", (100.0, 200.0, 0.0), 30.0, 2),
                                       (12, "PROP_B", (500.0, 300.0, 0.0), 0.0, 1),
                                       (13, "PROP_B", (520.0, 100.0, 0.0), 45.0, 1)])
    layered(doc, layers=(UserLayer("Hidden", (12,), hidden=True),))
    plan = doc.mirror_plan("X", "left")
    assert plan.deleted == (13,)
    doc.mirror_half("X", "left", seam=0, renumber=False, provider=provider_for(doc))
    ids = {o.objectid for o in doc.objects}
    assert 12 in ids and 13 not in ids


def test_mirror_half_status_names_the_kept_locked_objects(app, tmp_path):
    from test_mirror_half import build_map, provider_for
    doc = build_map(tmp_path, objects=[(11, "PROP_A", (100.0, 200.0, 0.0), 30.0, 2),
                                       (12, "PROP_B", (500.0, 300.0, 0.0), 0.0, 1)])
    hub = hub_for(doc)
    hub.objects.provider = provider_for(doc)
    lock(doc, 12)
    messages = statuses(hub)
    hub.session_controller.status.connect(lambda level, text: messages.append((level, text)))
    hub.session_controller.mirror_half("X", "left", 0, False)
    assert "1 locked or hidden object on the target side kept" in messages[-1][1]


def test_scripts_selection_helper_skips_locked():
    doc = object_map()
    lock(doc, 12)
    assert object_ops.selectable(doc, [o.objectid for o in doc.objects]) == ((11, 13, 14, 15, 16), 1)


# --- Lock does not block ---------------------------------------------------

def test_reseat_moves_locked(app, seated_map):
    doc = seated_map
    hub = hub_for(doc)
    lock(doc, 12)
    z = doc.object(12).position[2]
    hub.session_controller.set("tool", "Raise"); hub.height.set("radius", 20)
    assert hub.strokes.begin(16, 16) and hub.end_stroke()
    assert doc.object(12).position[2] > z
    assert object_offsets(doc)[:2] == pytest.approx((0, 75), abs=1e-3)
    assert doc.history.labels[-1] == "Raise" and object_ops.locked_ids(doc) == {12}


@pytest.mark.parametrize("kind", ["rotate", "shift", "resize"])
def test_map_transforms_move_locked(request, kind):
    """A locked object goes wherever its unlocked twin (the same map with no
    layer) goes, and stays locked by id."""
    from tededit.document import MapDocument
    doc, _ = (request.getfixturevalue("canvas_map")() if kind == "resize"
              else request.getfixturevalue("transform_map"))
    twin = MapDocument.from_bytes(doc.original_bytes, doc.path)
    lock(doc, 11)
    for d in (doc, twin):
        {"rotate": lambda: d.rotate_map(90.), "shift": lambda: d.shift_map(1, 1),
         "resize": lambda: d.resize_map(3, 2)}[kind]()
    assert doc.object(11).position == twin.object(11).position
    assert doc.history.labels[-1] == twin.history.labels[-1]
    assert object_ops.locked_ids(doc) == {11}


# --- Hidden ----------------------------------------------------------------

def test_hidden_not_drawn_or_picked_2d(window_rig):
    window, doc, hub, view = window_rig
    lock(doc, hidden=(12,))
    assert 12 in hub.objects.hidden_ids()
    marker = next(m for m in view.markers if m.data(1).objectid == 12)
    assert not marker.isVisible()
    two_d.click(window_rig, 60, 60)
    assert hub.session.selection == ()
    hub.objects.select((12,))
    assert hub.session.selection == ()


def test_hidden_counts_in_occupancy_snap_balance_and_lint(app):
    """Hidden objects count everywhere but drawing and picking (P8-D11)."""
    from tededit import balance, lint
    doc = object_map()
    doc.occupancy = lambda type_crc: ((40., 40., 0., 0.), None)
    doc.obstacle_footprint = lambda type_crc: (40., 40., 0., 0.)
    provider = fake_provider(doc)
    hub = hub_for(doc)

    def observed():
        return (doc.occupied_cells(), doc.obstacle_cells(),
                doc.placement_positions([(61.0, 61.0)], cell_snap=True, type_crc=doc.object(12).type_crc),
                lint.check_map(doc, provider), repr(balance.prepare(doc, provider, balance.DEFAULT_CLASS)))
    shown = observed()
    lock(doc, hidden=(12,))
    assert 12 in hub.objects.hidden_ids()
    assert observed() == shown


def test_hide_and_faction_filter_combine(app):
    doc = object_map()
    hub = hub_for(doc)
    lock(doc, hidden=(12,))
    hub.view.set("faction_filter", frozenset({0}))
    assert hub.objects.hidden_ids() == {12, 14, 16}
    hub.view.set("faction_filter", frozenset())
    assert hub.objects.hidden_ids() == {12}


def test_undo_of_hide_restores_drawing(window_rig):
    window, doc, hub, view = window_rig
    recorder = Recorder()
    window._bind_object_visibility(recorder)
    lock(doc, hidden=(12,))
    marker = next(m for m in view.markers if m.data(1).objectid == 12)
    assert not marker.isVisible() and 12 in recorder.hidden[-1]
    doc.undo()
    assert marker.isVisible() and 12 not in recorder.hidden[-1]


@pytest.mark.parametrize("flag", ["locked", "hidden"])
def test_density_erase_skips_locked_and_hidden(app, flag):
    # Erase scatter deletes what the brush may pick: never a locked object
    # or one in a hidden layer (review finding).
    from tededit.palette import Palette
    from test_ui_scatter_density import hub_objects, stroke
    hub, doc, objects = hub_objects()
    layered(doc, layers=(UserLayer("L", (11, 12), **{flag: True}),))
    objects.document_changed()
    objects.set("palette", Palette((("PROP_A", 50),)))
    stroke(objects, [(40.0, 60.0), (60.0, 60.0)], erase=True)
    objects.end_scatter()
    ids = {o.objectid for o in doc.objects}
    assert {11, 12} <= ids and 13 not in ids          # the unprotected palette object under the brush goes
    assert doc.history.labels[-1] == "Erase scatter"


@pytest.mark.parametrize("flag", ["locked", "hidden"])
def test_reapply_scatter_skips_locked_and_hidden(app, flag):
    # With nothing selected Reapply scatter removes only objects it may
    # pick; the locked and hidden ones still count for the spacing.
    from tededit.palette import Palette
    from test_ui_scatter_density import hub_objects
    hub, doc, objects = hub_objects()
    objects.set("palette", Palette((("PROP_A", 50),)))
    objects.set("scatter_spacing", 30.0)
    layered(doc, layers=(UserLayer("L", (11, 12), **{flag: True}),))
    objects.document_changed()
    objects.select([])
    assert objects.reapply_scatter()
    ids = {o.objectid for o in doc.objects}
    # 12 (protected) is too close to 11 and stays; 13 is too close to 12
    # and, unprotected, goes.
    assert {11, 12} <= ids and 13 not in ids


def test_3d_pick_inputs_are_memoised_and_follow_the_roster(view3d, monkeypatch):
    # A hover reads the pick boxes once per roster, scene and filter state
    # (a real map's hover walked every object per move); a moved object, a
    # new model or a lock change is picked from where it is now.
    view, doc = view3d
    if not hasattr(view, "_pick_boxes"):
        pytest.skip("the GL view picks without the memo")
    walks = []
    real = view._selection_boxes
    monkeypatch.setattr(view, "_selection_boxes", lambda *a, **k: walks.append(1) or real(*a, **k))
    at = QPointF(event_pixel(view, (60.0, 60.0, 0.0)))
    assert view.pick_object_at(at) == 12 and view.pick_object_at(at) == 12
    assert len(walks) == 1
    assert doc.move_object(12, 160.0, 160.0)
    view.set_model(doc.to_model())
    assert view.pick_object_at(at) is None and len(walks) == 2
    view.set_locked_objects(frozenset({11}))
    assert view.pick_object_at(at) is None and len(walks) == 3
