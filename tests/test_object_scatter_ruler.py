"""M1 scatter cadence, transient ruler and clipboard aliases."""
import math
import random
import pytest
from editing_helpers import app, object_map, fake_provider
from tededit.controllers import Controllers
from tededit.session import Session


@pytest.fixture
def objects(app):
    hub = Controllers(Session()); hub.session.set_document("map",object_map())
    hub.objects.provider = fake_provider(hub.session.map_document)
    return hub.objects


@pytest.mark.parametrize("random_angle", [False, True])
@pytest.mark.parametrize("snap", [False, True])
@pytest.mark.parametrize("kind", ["land", "space"])
@pytest.mark.parametrize("catch_up", [False, True])
def test_scatter_hold_previews_then_commits_once(objects, monkeypatch, random_angle, snap, kind, catch_up):
    from inspect import signature
    from tededit.controllers.object_tools import ScatterStroke
    assert tuple(signature(ScatterStroke).parameters) == ("centre","radius","rate","rng")
    from tededit.controllers import objects as module
    monkeypatch.setattr(module,"monotonic",lambda: 0)
    choice = next(c for c in objects.provider.choices() if c.source == "map")
    doc = object_map(kind)
    objects.session.set_document("map", doc)
    objects.provider = fake_provider(doc)
    choice = next(c for c in objects.provider.choices() if c.source == "map")
    objects.set("placement_type",choice); objects.set("mode","Scatter")
    objects.set("scatter_radius",20); objects.set("scatter_rate", 2.)
    objects.set("random_angle", random_angle); objects.set("cell_snap", snap)
    objects.rng = random.Random(7)
    doc = objects.session.map_document; before = doc.preview_bytes
    # Replay the old per-tick path independently, including RNG consumption
    # after tick() returns all due points and binary32 footprint occupancy.
    reference = object_map(kind); provider = fake_provider(reference)
    for target in (doc, reference):
        target.obstacle_footprint = lambda crc: (31., 13., -8., -4.)
    rng = random.Random(7); stroke = ScatterStroke((300,300,0), 20, 2., rng)
    times = (0., .5, 1., 1.5, 2.) if not catch_up else (0., 1.5, 2.)
    expected_ghosts = []
    reference.begin_stroke("Scatter objects")
    for now in times:
        for point in stroke.tick(now):
            heading = rng.uniform(0, 360) if random_angle else 0.
            ids = reference.place_objects(provider, choice, [point], heading=heading, cell_snap=snap)
            placed = reference.object(ids[0])
            expected_ghosts.append((choice.type_crc, placed.position, placed.rotation[2]))
    reference.end_stroke()
    from tededit import kernel
    edits = []; placements = []
    original_edit = kernel.stage_object_operations
    original_place = doc.place_objects
    def edit(*args, **kwargs):
        edits.append(True)
        return original_edit(*args, **kwargs)
    def place(*args, **kwargs):
        placements.append(True)
        return original_place(*args, **kwargs)
    monkeypatch.setattr(kernel, "stage_object_operations", edit)
    monkeypatch.setattr(doc, "place_objects", place)
    objects.begin_scatter((300,300,0))
    for now in times:
        objects.tick_scatter(now)
        assert len(doc.objects) == 6 and doc.preview_bytes == before
        assert not edits and not placements and not doc.history.labels
        assert not doc.pending_operations and not doc.dirty and doc.history.stroke is None
    assert objects.scatter_ghosts == tuple(expected_ghosts)
    assert objects.end_scatter()
    assert len(edits) == len(placements) == 1
    assert doc.history.labels == ("Scatter objects",)
    assert len(objects.session.selection) == 5
    assert [(o.position, o.rotation) for o in doc.objects[6:]] == [
        (o.position, o.rotation) for o in reference.objects[6:]]
    assert not objects.scatter_ghosts and objects.get("add_list")[0] == choice
    assert not objects.end_scatter() and len(placements) == 1
    assert doc.undo() and doc.preview_bytes == before and not objects.session.selection


def test_scatter_rate_and_one_entry(objects, monkeypatch):
    """G14: the hold previews at the configured rate; release is one entry."""
    from inspect import signature
    from tededit.controllers.object_tools import ScatterStroke
    assert tuple(signature(ScatterStroke).parameters) == ("centre","radius","rate","rng")
    from tededit.controllers import objects as module
    monkeypatch.setattr(module,"monotonic",lambda: 0)
    choice = next(c for c in objects.provider.choices() if c.source == "map")
    objects.set("placement_type",choice); objects.set("mode","Scatter")
    objects.set("scatter_radius",20); objects.rng = random.Random(7)
    doc = objects.session.map_document; before = doc.preview_bytes
    objects.begin_scatter((300,300,0))
    for now,count in ((0,1),(.8,2),(1.6,3),(2.4,4)):
        objects.tick_scatter(now)
        assert len(objects.scatter_ghosts) == count and len(doc.objects) == 6
    objects.end_scatter()
    assert len(doc.objects) == 10 and not objects.scatter_ghosts
    assert doc.history.labels == ("Scatter objects",)
    assert len(objects.session.selection) == 4
    assert all(math.hypot(o.position[0]-300,o.position[1]-300)<=20 for o in doc.objects[6:])
    assert doc.undo() and doc.preview_bytes == before and not objects.session.selection


def test_scatter_requires_type(objects):
    reports=[];objects.status.connect(lambda level,text:reports.append(text))
    assert not objects.set("mode","Scatter") and objects.get("mode") == "Select"
    assert reports[-1] == "Choose a type to scatter"
    assert not objects.begin_scatter((300,300,0))


class Reports:
    def __init__(self): self.messages = []
    def receive(self, level, text): self.messages.append((level, text))


def test_scatter_commit_refusal_clears_previews(objects, monkeypatch):
    from tededit import kernel
    monkeypatch.setattr("tededit.controllers.objects.monotonic", lambda: 0.)
    doc = objects.session.map_document
    objects.set("placement_type", objects.provider.choices()[0])
    objects.select((11,)); objects.set_field("angle_z", 90.)
    state = (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations))
    reports = Reports(); objects.status.connect(reports.receive)
    objects.begin_scatter((300,300,0)); objects.tick_scatter(1.6)
    calls = []
    def refuse(*args, **kwargs):
        calls.append(True)
        raise kernel.WriteRefusal("test-refusal", "Scatter point refused")
    monkeypatch.setattr(kernel, "stage_object_operations", refuse)
    assert not objects.end_scatter() and calls == [True]
    assert "Scatter point refused" in reports.messages[-1][1]
    assert (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations)) == state
    assert objects.scatter is None and not objects.scatter_ghosts
    assert doc.history.stroke is None and objects.selected_ids() == (11,)


def test_scatter_retains_per_tick_snap_and_random_settings(objects, monkeypatch):
    from tededit.controllers.object_tools import ScatterStroke
    monkeypatch.setattr("tededit.controllers.objects.monotonic", lambda: 0.)
    doc = objects.session.map_document; reference = object_map()
    provider = fake_provider(reference); choice = objects.provider.choices()[0]
    objects.set("placement_type", choice); objects.set("scatter_radius", 20.)
    for target in (doc, reference):
        target.obstacle_footprint = lambda crc: (31., 13., -8., -4.)
    objects.rng = random.Random(9); rng = random.Random(9)
    stroke = ScatterStroke((300,300,0), 20., 1.25, rng)
    for n, (now, snap, random_angle) in enumerate(((0., False, False), (.8, True, True),
                                                 (1.6, False, True), (2.4, True, False))):
        objects.set("cell_snap", snap); objects.set("random_angle", random_angle)
        if n == 0: objects.begin_scatter((300,300,0))
        else: objects.tick_scatter(now)
        for point in stroke.tick(now):
            heading = rng.uniform(0, 360) if random_angle else 0.
            reference.place_objects(provider, choice, [point], heading=heading, cell_snap=snap)
    assert len(doc.objects) == 6 and not doc.history.labels
    assert objects.end_scatter()
    assert [(o.position, o.rotation) for o in doc.objects[6:]] == [
        (o.position, o.rotation) for o in reference.objects[6:]]


def test_ruler_click_cycle(objects):
    objects.ruler_click((0,0,0));objects.ruler_hover((60,80,75))
    assert objects.ruler_text() == "Ruler: 125.00 (2D 100.00) · 6.25 cells"
    objects.ruler_click((60,80,75)); objects.ruler_hover((200,200,0))
    assert objects.ruler.fixed and objects.ruler.end == (60,80,75)
    objects.ruler_click((10,20,0)); assert objects.ruler.start == (10,20,0) and not objects.ruler.fixed
    objects.ruler_clear(); assert objects.ruler_text() == ""


def test_ruler_never_dirties(objects):
    doc=objects.session.map_document; raw=doc.preview_bytes
    objects.ruler_click((0,0,0)); objects.ruler_hover((60,80,75)); objects.ruler_click((60,80,75))
    objects.hub.end_stroke()
    assert doc.preview_bytes == raw and not doc.history.labels and not doc.dirty and not objects.session.selection


def test_hover_and_count_text(objects):
    assert objects.hover_text(13) == "PROP_A · 3 of 3"
    assert objects.hover_text(None) == "" and objects.count_text() == "6 Objects"


def test_clipboard_aliases_registered(objects):
    registry=objects.hub.registry
    for key,cid in (("Shift+Del","objects.cut"),("Ctrl+Ins","objects.copy"),("Shift+Ins","objects.paste")):
        assert (cid,"global") in registry.bindings()[key]
    assert not registry.conflicts()


@pytest.mark.parametrize("snap", [False, True])
@pytest.mark.parametrize("collision", [False, True])
@pytest.mark.parametrize("footprint", [None, (21., 13., -8., -4.)])
@pytest.mark.parametrize("toggle_snap", [False, True])
def test_snapped_scatter_ghosts_equal_commit(objects, monkeypatch, snap, collision, footprint, toggle_snap):
    import inspect
    import numpy as np
    from tededit import kernel
    monkeypatch.setattr("tededit.controllers.objects.monotonic", lambda: 0.)
    doc = objects.session.map_document
    # Include nonzero interpolated Z and rotated footprints in equality checks.
    yy, xx = np.indices(doc.heights.shape)
    doc.heights[:] = xx*19 + yy*7
    doc.obstacle_footprint = lambda crc: footprint
    doc.passability[15, 15] = 2 if collision else 1
    objects.set("placement_type", objects.provider.choices()[0])
    objects.set("mode", "Scatter"); objects.set("cell_snap", snap)
    objects.set("scatter_radius", 1. if collision else 20.)
    objects.set("random_angle", True); objects.rng = random.Random(7)
    before = (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations))
    assert objects.begin_scatter((300, 300, 0))
    def forbidden(*args, **kwargs):
        raise AssertionError("scatter tick accessed kernel or uncached geometry")
    with monkeypatch.context() as ticks:
        for name, function in vars(kernel).items():
            if inspect.isfunction(function) and function.__module__ == kernel.__name__:
                ticks.setattr(kernel, name, forbidden)
        for name in ("obstacle_cells", "playable_bounds", "_footprint_cells", "obstacle_footprint"):
            ticks.setattr(doc, name, forbidden)
        for now in (.8, 1.6, 2.4):
            if toggle_snap: objects.set("cell_snap", not objects.get("cell_snap"))
            objects.tick_scatter(now)
    ghosts = objects.scatter_ghosts
    assert len(ghosts) == 4
    if collision and snap and not toggle_snap:
        # Types without obstacle footprints may share a cell at commit, so
        # keep their overlapping ghosts instead of inventing deduplication.
        cells = {point[:2] for _, point, _ in ghosts}
        assert len(cells) == (len(ghosts) if footprint else 1)
        assert all(point[:2] != (300., 300.) for _, point, _ in ghosts)
    assert (doc.preview_bytes, doc.history.entries(), tuple(doc.pending_operations)) == before
    assert objects.end_scatter()
    committed = tuple((obj.type_crc, obj.position, obj.rotation[2]) for obj in doc.objects[6:])
    assert ghosts == committed
    assert doc.history.labels == ("Scatter objects",)
    assert doc.undo() and doc.preview_bytes == before[0]
    assert tuple(doc.pending_operations) == before[2] and not doc.history.labels
    assert doc.history.entries()[1] == ("Scatter objects",)
