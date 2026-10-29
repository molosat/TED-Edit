"""Occupancy edits never take a failed footprint as empty.

An obstacle whose footprint failed to resolve (placement_tools.Unresolved)
refuses every edit that would consult it: Cell Snap placement, Cell Snap
moves, the scatter brush with Cell Snap, Skip occupied in the spline and the
Density fill. The refusal comes from one place, MapDocument.known_footprint,
before anything is staged: the bytes and the history are unchanged and the
status names the type. Edits that consult no footprint still run, and a type
still resolving (None meanwhile) keeps the earlier behaviour."""

import pytest

from tededit import kernel
from tededit.placement_tools import Unresolved
from test_ui_scatter_density import PATH, choice, hub_objects, statuses, stroke  # noqa: F401
from editing_helpers import app  # noqa: F401

crc = kernel.import_kernel_module("crc").eaw_crc32
DIMS = (40.0, 40.0, -20.0, -20.0)
FAILED = Unresolved("PROP_B", "W_PROP_B.ALO: not found")


def rig(state=FAILED, *, density=False):
    """object_map (PROP_A x3, PROP_B x3) with PROP_A's footprint known and
    PROP_B's ``state``."""
    hub, doc, objects = hub_objects(density=density)
    doc.obstacle_footprint = lambda type_crc: DIMS if type_crc == crc("PROP_A") else state
    return hub, doc, objects, statuses(objects)


def unchanged(doc, before):
    return doc.preview_bytes == before[0] and doc.history.labels == before[1]


def snapshot(doc):
    return doc.preview_bytes, doc.history.labels


def named(found):
    return any(level == "error" and "PROP_B" in text and "footprint" in text for level, text in found)


def test_the_document_refuses_before_staging(app):
    _hub, doc, objects, _found = rig()
    before = snapshot(doc)
    with pytest.raises(kernel.WriteRefusal) as caught:
        doc.placement_positions([(300.0, 300.0)], cell_snap=True, type_crc=crc("PROP_A"))
    assert caught.value.error_class == "footprint-unknown" and "PROP_B" in str(caught.value)
    with pytest.raises(kernel.WriteRefusal):
        doc.place_objects(objects.provider, choice(objects, "PROP_A"), [(300.0, 300.0)], cell_snap=True)
    with pytest.raises(kernel.WriteRefusal):
        doc.move_objects({11: (300.0, 300.0)}, cell_snap=True)
    assert unchanged(doc, before)
    # Nothing consulted: placing and moving without Cell Snap still write.
    assert doc.place_objects(objects.provider, choice(objects, "PROP_A"), [(300.0, 300.0)])
    assert doc.move_objects({11: (320.0, 300.0)})


@pytest.mark.parametrize("snap", [True, False])
def test_cell_snap_placement(app, snap):
    _hub, doc, objects, found = rig()
    assert objects.set("mode", "Place") and objects.set("cell_snap", snap)
    before = snapshot(doc)
    preview = objects.preview_positions([(300.0, 300.0)], 0.0, False)
    assert preview and preview[0][:2] == pytest.approx((300.0, 300.0), abs=1e-3)
    assert objects.begin_place((300.0, 300.0, 0.0), line=False)
    result = objects.end_place()
    if snap:
        assert not result and unchanged(doc, before) and named(found)
    else:
        assert result and len(doc.objects) == 7 and not named(found)


def test_cell_snap_move(app):
    _hub, doc, objects, found = rig()
    assert objects.set("cell_snap", True)
    objects.select([11])
    before = snapshot(doc)
    objects.begin_drag(40.0 / 20, 60.0 / 20)
    objects.move_drag(300.0 / 20, 300.0 / 20, False)
    objects.end_drag()
    assert unchanged(doc, before) and doc.history.stroke is None and named(found)


def test_scatter_brush_with_cell_snap(app):
    _hub, doc, objects, found = rig()
    assert objects.set("scatter_fill", "Rate") and objects.set("cell_snap", True)
    before = snapshot(doc)
    assert not objects.begin_scatter((300.0, 300.0, 0.0))
    assert objects.scatter is None and unchanged(doc, before) and named(found)


@pytest.mark.parametrize("skip", [True, False])
def test_spline_skip_occupied(app, skip):
    _hub, doc, objects, found = rig()
    assert objects.set("mode", "Spline") and objects.set("spline_skip_occupied", skip)
    objects.set("spline_interval", 40.0)
    for point in ((100.0, 320.0), (500.0, 320.0)):
        objects.spline_add_point(*point)
    before = snapshot(doc)
    if skip:
        assert "PROP_B" in objects.spline.status_text()
        assert not objects.spline_apply() and unchanged(doc, before) and named(found)
    else:
        assert objects.spline_apply() and len(doc.objects) > 6


@pytest.mark.parametrize("skip", [True, False])
def test_density_skip_occupied(app, skip):
    _hub, doc, objects, found = rig(density=True)
    assert objects.set("scatter_skip_occupied", skip)
    before = snapshot(doc)
    if skip:
        # The unknown occupied cells surface at the press (the
        # inputs' read keeps the refusal instead of swallowing it).
        assert not objects.begin_scatter((*PATH[0], 0.0))
        assert not objects.end_scatter() and unchanged(doc, before)
        assert any("PROP_B" in text and "footprint" in text for _level, text in found)
    else:
        stroke(objects, PATH)
        assert objects.end_scatter() and len(doc.objects) > 6


def test_a_type_still_resolving_keeps_the_earlier_behaviour(app):
    """Refusing while footprints resolve would break Cell Snap right after
    every map open: None (not yet delivered) is taken as before."""
    _hub, doc, objects, found = rig(state=None)
    assert objects.set("mode", "Place") and objects.set("cell_snap", True)
    assert objects.begin_place((300.0, 300.0, 0.0), line=False)
    assert objects.end_place() and len(doc.objects) == 7 and not named(found)


def test_a_snapped_viewport_drag_refuses_at_the_drop(app, monkeypatch):
    """The viewport's drag previews unsnapped once a consulted footprint is
    unknown, and the drop goes through MapDocument.move_objects, which
    refuses: bytes and history unchanged."""
    from test_viewport_objects import ObjectSurface, move, press, release
    from tededit.ui.viewport_input import ViewportInput
    hub, doc, objects, found = rig()
    assert objects.set("mode", "Select") and objects.set("cell_snap", True)
    objects.select([11])
    surface = ObjectSurface()
    surface.hit = 11
    router = ViewportInput(surface, hub)
    router.set_effective_tool("Select")
    test_rig = doc, hub, surface, router
    before = snapshot(doc)
    try:
        press(test_rig, 40, 60)
        move(test_rig, 300, 300)
        release(test_rig, 300, 300)
    finally:
        router.focus_out()
    assert unchanged(doc, before) and doc.history.stroke is None and named(found)


@pytest.mark.parametrize("failed", ["member", "other"])
@pytest.mark.parametrize("skip", [True, False])
def test_density_reapply(app, skip, failed):
    """Reapply with Skip occupied consults every
    footprint before choosing deletions (a palette member's, through the
    spacing callback, and another object's, through the occupied cells), so
    a failed one refuses with nothing deleted; without Skip occupied it
    deletes as before."""
    from tededit.palette import Palette
    _hub, doc, objects, found = rig(density=True)
    if failed == "other":                      # PROP_B is not in the palette: it only occupies
        assert objects.set("palette", Palette((("PROP_A", 100),)))
    assert objects.set("scatter_skip_occupied", skip) and objects.set("scatter_spacing", 50.0)
    before = snapshot(doc)
    result = objects.density.reapply()
    if skip:
        assert not result and unchanged(doc, before) and len(doc.objects) == 6 and named(found)
    else:
        assert result and len(doc.objects) < 6 and doc.history.labels


@pytest.mark.parametrize("skip", [True, False])
def test_spline_with_a_failed_selected_type(app, skip):
    """preparing the spline warms the selected type's raw
    state without consulting it, so a failed type places normally with Skip
    occupied off and refuses with a status (no exception) with it on."""
    _hub, doc, objects, found = rig()
    assert objects.set("placement_type", choice(objects, "PROP_B"))
    assert objects.set("mode", "Spline") and objects.set("spline_skip_occupied", skip)
    objects.set("spline_interval", 40.0)
    objects.spline.prepare(doc)
    for point in ((100.0, 320.0), (500.0, 320.0)):
        objects.spline_add_point(*point)
    before = snapshot(doc)
    if skip:
        assert "PROP_B" in objects.spline.status_text()
        assert not objects.spline_apply() and unchanged(doc, before) and named(found)
    else:
        assert objects.spline_apply() and len(doc.objects) > 6
        assert all(o.type_crc == crc("PROP_B") for o in doc.objects[6:])


def test_an_unresolved_footprint_is_never_a_footprint():
    """Structural: asking whether a failed footprint is
    one raises, so no consumer can take it as empty."""
    with pytest.raises(TypeError):
        bool(FAILED)
    with pytest.raises(TypeError):
        if FAILED:
            pass


@pytest.mark.parametrize("rejected_by", ["filters", "spacing"])
def test_density_reapply_preflights_rejected_members(app, rejected_by):
    """a palette member whose footprint failed and that
    the filters or the spacing reject never reaches the spacing callback, so
    Reapply with Skip occupied checks every footprint taking part before it
    chooses any deletion: refused, nothing deleted, the type named."""
    from tededit.palette import Palette
    _hub, doc, objects, found = rig(density=True)
    assert objects.set("scatter_skip_occupied", True)
    if rejected_by == "filters":
        # Only the failed type, every member outside the height range.
        assert objects.set("palette", Palette((("PROP_B", 100),)))
        assert objects.set("scatter_height_min", 10.0) and objects.set("scatter_height_max", 20.0)
    else:
        # The first PROP_A is kept; every other member, PROP_B's included, is too close.
        assert objects.set("scatter_spacing", 400.0)
    before = snapshot(doc)
    assert not objects.density.reapply()
    assert unchanged(doc, before) and len(doc.objects) == 6 and named(found)


def live_rig(*, density=False):
    """object_map with both types' footprints readable through a hook that
    reads the host's current states (as the window's cache does), and the
    footprint revision a delivery moves. ``fail()`` delivers a footprint
    worker's failure: PROP_B's state becomes Unresolved."""
    hub, doc, objects = hub_objects(density=density)
    states = {crc("PROP_A"): DIMS, crc("PROP_B"): DIMS}
    revision = [0]
    doc.obstacle_footprint = lambda type_crc: states.get(type_crc)
    doc.footprint_revision = lambda: revision[0]

    def fail(*, announced=True):
        states[crc("PROP_B")] = FAILED
        revision[0] += announced
    return hub, doc, objects, statuses(objects), fail


def test_reapply_after_a_later_failure(app):
    """Reapply warmed while PROP_B read, then a worker
    failure replaced it: the preflight reads the current state, not the
    tool's snapshot, and refuses with nothing deleted."""
    _hub, doc, objects, found, fail = live_rig(density=True)
    assert objects.set("scatter_skip_occupied", True) and objects.set("scatter_spacing", 50.0)
    objects.density.prepare(doc)
    assert objects.density.refusal(False) == ""
    fail()
    before = snapshot(doc)
    assert not objects.density.reapply()
    assert unchanged(doc, before) and len(doc.objects) == 6 and named(found)


def test_density_press_after_a_later_failure(app):
    """the Density fill's inputs, read while PROP_B read,
    are dropped with the footprint revision: the press refuses."""
    _hub, doc, objects, found, fail = live_rig(density=True)
    assert objects.set("scatter_skip_occupied", True)
    objects.density.prepare(doc)
    assert objects.density.refusal(False) == ""
    fail()
    before = snapshot(doc)
    assert not objects.begin_scatter((*PATH[0], 0.0))
    assert not objects.end_scatter() and unchanged(doc, before)
    assert any("PROP_B" in text and "footprint" in text for _level, text in found)


def test_spline_enter_after_a_later_failure(app):
    """a spline previewed while PROP_B read; a worker
    failure then replaced it: Enter rebuilds from the current state and
    refuses, the status naming the type."""
    _hub, doc, objects, found, fail = live_rig()
    assert objects.set("mode", "Spline") and objects.set("spline_skip_occupied", True)
    objects.set("spline_interval", 40.0)
    for point in ((100.0, 320.0), (500.0, 320.0)):
        objects.spline_add_point(*point)
    assert objects.spline.plan().positions and "PROP_B" not in objects.spline.status_text()
    fail()
    before = snapshot(doc)
    assert not objects.spline_apply() and unchanged(doc, before) and named(found)
    assert "PROP_B" in objects.spline.status_text()


def test_scatter_press_after_a_later_failure(app):
    """The scatter brush reads the current states at its press (a guard:
    a stroke warmed before the failure does not carry over)."""
    _hub, doc, objects, found, fail = live_rig()
    assert objects.set("scatter_fill", "Rate") and objects.set("cell_snap", True)
    assert objects.begin_scatter((300.0, 300.0, 0.0))
    objects.cancel_scatter()
    fail()
    before = snapshot(doc)
    assert not objects.begin_scatter((300.0, 300.0, 0.0))
    assert objects.scatter is None and unchanged(doc, before) and named(found)


def test_snapped_move_after_a_later_failure(app):
    """A snapped move after the failure refuses (a guard: the move reads
    the current states)."""
    _hub, doc, objects, found, fail = live_rig()
    assert objects.set("cell_snap", True)
    assert doc.move_objects({11: (300.0, 300.0)}, cell_snap=True)
    fail()
    objects.select([11])
    before = snapshot(doc)
    objects.begin_drag(300.0 / 20, 300.0 / 20)
    objects.move_drag(400.0 / 20, 400.0 / 20, False)
    objects.end_drag()
    assert unchanged(doc, before) and doc.history.stroke is None and named(found)


def test_a_viewport_drag_pressed_before_a_failure(app):
    """the viewport drag reads its types' states at the
    press; a failure delivered before the first snapped frame is seen there
    (Cell Snap unavailable, naming the type), not taken from the press's
    snapshot, and the drop refuses."""
    from test_viewport_objects import ObjectSurface, move, press, release
    from tededit.ui.viewport_input import ViewportInput
    hub, doc, objects, found, fail = live_rig()
    assert objects.set("mode", "Select") and objects.set("cell_snap", True)
    # Every PROP_B dragged: the occupied cells (the others') stay readable,
    # so only the dragged types' own states can refuse.
    objects.select([14, 15, 16])
    surface = ObjectSurface()
    surface.hit = 14
    router = ViewportInput(surface, hub)
    router.set_effective_tool("Select")
    test_rig = doc, hub, surface, router
    before = snapshot(doc)
    try:
        press(test_rig, 100, 60)
        fail()
        move(test_rig, 300, 300)
        assert any("Cell Snap unavailable" in text and "PROP_B" in text for _level, text in found)
        release(test_rig, 300, 300)
    finally:
        router.focus_out()
    assert unchanged(doc, before) and doc.history.stroke is None and named(found)


@pytest.mark.parametrize("tool", ["spline", "density"])
def test_staging_never_trusts_the_preview_states(app, tool):
    """the commit reads the
    document's current states even when the revision has not moved (the
    previews' retained states are never staged on)."""
    _hub, doc, objects, found, fail = live_rig(density=tool == "density")
    if tool == "spline":
        assert objects.set("mode", "Spline") and objects.set("spline_skip_occupied", True)
        objects.set("spline_interval", 40.0)
        for point in ((100.0, 320.0), (500.0, 320.0)):
            objects.spline_add_point(*point)
        assert objects.spline.plan().positions
        fail(announced=False)
        before = snapshot(doc)
        assert not objects.spline_apply()
    else:
        assert objects.set("scatter_skip_occupied", True)
        objects.density.prepare(doc)
        before = snapshot(doc)
        assert objects.begin_scatter((*PATH[0], 0.0))
        for point in PATH[1:]:
            objects.move_scatter((*point, 0.0))
        assert objects.density.stroke.placements
        fail(announced=False)
        assert not objects.end_scatter()
    assert unchanged(doc, before) and named(found)


def _viewport_rig(hub):
    from test_viewport_objects import ObjectSurface
    from tededit.ui.viewport_input import ViewportInput
    surface = ObjectSurface()
    surface.hit = 11
    router = ViewportInput(surface, hub)
    router.set_effective_tool("Select")
    return surface, router


@pytest.mark.parametrize("announced", [False, True])
def test_a_snapped_drop_after_a_later_failure(app, announced):
    """the first snapped frame reads every footprint
    readable; a worker failure then arrives before the release. The drop
    stages through MapDocument.move_snapped_objects, which reads the
    current footprints: refused, bytes and history unchanged. Announced
    (the window tells the tools), the drag's geometry is read again, so
    the next frame already shows Cell Snap unavailable."""
    from test_viewport_objects import move, press, release
    hub, doc, objects, found, fail = live_rig()
    assert objects.set("mode", "Select") and objects.set("cell_snap", True)
    objects.select([11])
    surface, router = _viewport_rig(hub)
    test_rig = doc, hub, surface, router
    before = snapshot(doc)
    try:
        press(test_rig, 40, 60)
        move(test_rig, 300, 300)                  # the first snapped frame: every footprint reads
        assert not named(found)
        fail()
        if announced:
            objects.footprints_changed()
            move(test_rig, 310, 300)
            assert any("Cell Snap unavailable" in text and "PROP_B" in text for _level, text in found)
        release(test_rig, 320, 300)
    finally:
        router.focus_out()
    assert unchanged(doc, before) and doc.history.stroke is None and named(found)


def test_a_snapped_drop_reresolves_when_footprints_change(app):
    """a footprint that changed (still readable) between
    the snapped frame and the release is not staged from the preview: the
    document resolves the drop again from the current footprints, as a
    fresh Cell Snap move would."""
    from test_viewport_objects import move, press, release
    hub, doc, objects, _found, _fail = live_rig()
    assert objects.set("mode", "Select") and objects.set("cell_snap", True)
    objects.select([11])
    surface, router = _viewport_rig(hub)
    test_rig = doc, hub, surface, router
    wide = (600.0, 600.0, -300.0, -300.0)    # PROP_B now covers the drop point
    try:
        press(test_rig, 40, 60)
        move(test_rig, 300, 300)
        doc.obstacle_footprint = lambda type_crc: wide if type_crc == crc("PROP_B") else DIMS
        release(test_rig, 300, 300)
    finally:
        router.focus_out()
    fresh = hub_objects(density=False)[1]
    fresh.obstacle_footprint = doc.obstacle_footprint
    assert fresh.move_objects({11: (300.0, 300.0)}, cell_snap=True)
    assert fresh.object(11).position[:2] != pytest.approx((300.0, 300.0), abs=1.0)
    assert doc.object(11).position[:2] == pytest.approx(fresh.object(11).position[:2], abs=1e-3)
