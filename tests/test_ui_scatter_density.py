"""The Scatter mode's Density fill in both shells (W5, Phase 7 verification criteria)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import math
from statistics import median
from time import perf_counter

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from tededit.ui.main_window import MainWindow

from tededit import kernel, scatter
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.controllers.density_tool import ERASE_LABEL, LABEL, REAPPLY_LABEL
from tededit.controllers.objects import DENSITY_REASON, SPACE_FILTER_REASON
from tededit.d3d.camera import EditorCamera
from tededit.palette import Palette
from tededit.session import Session
from editing_helpers import (app, fake_3d, make_window, object_map, fake_provider, fx,  # noqa: F401
                             TerrainPickingD3DView)
from test_ui_interface_switch import switch
from test_ui_shaping import shell, pixel  # noqa: F401
from test_viewport_input import mouse_move

crc = kernel.import_kernel_module("crc").eaw_crc32
NAMES = {crc("PROP_A"): "PROP_A", crc("PROP_B"): "PROP_B"}
TEAM = "Team_00_Base_Position_Marker"
PALETTE = Palette((("PROP_A", 50), ("PROP_B", 50)))
from test_ui_shells import PHASE7_DENSITY_KEYS as DENSITY_KEYS  # noqa: E402


# -- hub-level rig ---------------------------------------------------------------

def team_provider(document):
    module = kernel.import_kernel_module("ted_templates")
    provider = fake_provider(document)
    templates = dict(provider.index.templates)
    record = module.normalize_record(fx.modern_object_record(1, crc(TEAM), (0, 0, 0), (0, 0, 0)))
    templates[TEAM.upper()] = module.Template(TEAM, document.kind, record, False)
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)
    return provider


def hub_objects(doc=None, *, density=True):
    hub = Controllers(Session(), prompts=Prompts())
    doc = object_map() if doc is None else doc
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.objects.provider = team_provider(doc)
    objects = hub.objects
    assert objects.set("placement_type", choice(objects, "PROP_A"))
    assert objects.set("mode", "Scatter")
    if density:
        assert objects.set("scatter_fill", "Density")
        assert objects.set("palette", PALETTE)
    return hub, doc, objects


def object_records(count):
    """object_map()'s object records (PROP_A, then PROP_B), for other grids."""
    import struct
    records = []
    for i in range(count):
        record = fx.modern_object_record(11 + i, crc("PROP_A" if i < 3 else "PROP_B"),
                                         (40 + i * 20, 60, i * 5), (3, 4, 15))
        tree, node = kernel.import_kernel_module("ted_templates").parse_record(record)
        minis = kernel._modules().objects._transform_minis(node)
        payload = b"".join(fx.mini(m.mini_id, bytes(m.payload)) for m in minis)
        extra = (fx.mini(2, struct.pack("<I", i % 2)) + fx.mini(3, struct.pack("<f", 1.0))
                 + fx.mini(0x0B, b"\0") + fx.mini(0x28, b"\1")
                 + fx.mini(0x29, b"\0") + fx.mini(0x34, b"\0") + fx.mini(0x09, b"\0" * 4))
        records.append(fx.chunk(0x44C, fx.chunk(0x454, fx.mini(0, b"\0" * 8) + fx.mini(1, b"\0" * 8))
                                + fx.chunk(0x459, fx.chunk(0x4B0, payload + extra), container_bit=True),
                                container_bit=True))
    return records


def choice(objects, name):
    return next(c for c in objects.provider.choices() if c.name == name and c.source in ("map", "index"))


def statuses(objects):
    found = []
    objects.status.connect(lambda level, text: found.append((level, text)))
    return found


def stroke(objects, path, *, erase=False):
    assert objects.begin_scatter((*path[0], 0.0), erase=erase)
    for point in path[1:]:
        objects.move_scatter((*point, 0.0))


def placed_state(objects):
    return tuple((obj.type_crc, obj.position, obj.rotation[2]) for obj in objects.session.map_document.objects[6:])


PATH = [(200.0 + 25.0 * n, 320.0) for n in range(9)]


# -- G14 and the Rate fill -------------------------------------------------------

def rate_objects():
    hub = Controllers(Session())
    hub.session.set_document("map", object_map())
    hub.objects.provider = fake_provider(hub.session.map_document)
    # Through the Density fill and back: the Rate fill is as it was.
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    hub.objects.set("mode", "Scatter")
    assert hub.objects.set("scatter_fill", "Density") and hub.objects.set("scatter_fill", "Rate")
    hub.objects.set("mode", "Select")
    hub.objects.set("placement_type", None)
    return hub.objects


def router_rig():
    """test_viewport_objects.py's ``rig`` fixture."""
    from test_viewport_objects import ObjectSurface
    from tededit.ui.viewport_input import ViewportInput
    doc = object_map()
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.objects.provider = fake_provider(doc)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    surface = ObjectSurface()
    router = ViewportInput(surface, hub)
    router.set_effective_tool("Select")
    return doc, hub, surface, router


def test_rate_is_default_and_unchanged(app, monkeypatch, make_window):
    """G14's tests, re-run: the Rate fill is the default and unchanged, its
    edge clamping, Cell Snap and occupancy boundary cases included."""
    import test_mirror_objects as mirror
    import test_object_scatter_ruler as g14
    import test_ui_objects_2d as two_d
    import test_viewport_objects as routed
    assert Controllers(Session()).objects.get("scatter_fill") == "Rate"
    with monkeypatch.context() as patch:
        g14.test_scatter_rate_and_one_entry(rate_objects(), patch)
    g14.test_scatter_requires_type(rate_objects())
    with monkeypatch.context() as patch:
        g14.test_scatter_commit_refusal_clears_previews(rate_objects(), patch)
    for random_angle, snap, kind, catch_up in ((False, False, "land", False), (True, True, "land", True),
                                               (True, True, "space", False)):
        with monkeypatch.context() as patch:
            g14.test_scatter_hold_previews_then_commits_once(rate_objects(), patch, random_angle, snap, kind,
                                                             catch_up)
    for snap, collision, footprint in ((True, True, (21., 13., -8., -4.)), (True, True, None),
                                       (False, False, None)):
        with monkeypatch.context() as patch:
            objects = rate_objects()
            g14.test_snapped_scatter_ghosts_equal_commit(objects, patch, snap, collision, footprint, False)
    with monkeypatch.context() as patch:
        hub, _doc, objects = hub_objects(density=False)
        objects.set("mode", "Place")
        mirror.test_scatter_without_cell_snap_keeps_the_raw_dedupe(objects, patch)
    with monkeypatch.context() as patch:
        routed.test_scatter_timer_ticks_through_router(router_rig(), patch)
    with monkeypatch.context() as patch:
        window = make_window()
        doc = object_map()
        window.show_document(doc)
        hub = window.controllers
        window.template_provider = fake_provider(doc)
        hub.objects.set("placement_type", hub.objects.provider.choices()[0])
        hub.session_controller.set("tool", "Select")
        window.view.fit()
        app.processEvents()
        two_d.test_2d_scatter_one_entry((window, doc, hub, window.view), patch)


def test_rate_keeps_ctrl_click_as_scatter(app):
    """objects.scatter_erase exists only in the Density fill: in the Rate
    fill Ctrl+LMB still scatters, on the timer, as before."""
    doc, hub, surface, router = router_rig()
    hub.objects.set("mode", "Scatter")
    router.set_effective_tool(hub.tool())
    registry = hub.registry

    def lookup(mods):
        return registry.lookup_gesture(tool=hub.tool(), trigger="pointer", buttons=frozenset({"LMB"}), key=None,
                                       modifiers=frozenset(mods), scope="viewport", mode="Scatter").operation_id
    assert lookup(()) == lookup(("Ctrl",)) == "objects.scatter"
    hub.objects.set("scatter_fill", "Density")
    assert lookup(()) == "objects.scatter" and lookup(("Ctrl",)) == "objects.scatter_erase"
    assert lookup(("Ctrl", "Shift")) == "objects.scatter_erase"
    assert not registry.gesture_conflicts()
    hub.objects.set("scatter_fill", "Rate")
    from test_viewport_objects import press, release
    rig = (doc, hub, surface, router)
    press(rig, 300, 300, Qt.ControlModifier)
    assert router.scatter_timer.isActive() and hub.objects.scatter is not None
    release(rig, 300, 300, Qt.ControlModifier)
    assert doc.history.labels == ("Scatter objects",) and len(doc.objects) == 7


# -- the stroke --------------------------------------------------------------------

def test_density_stroke_samples_the_disc_and_commits_once(app, monkeypatch):
    hub, doc, objects = hub_objects()
    objects.set("scatter_density", 10.0)
    before = doc.preview_bytes
    staged, notified = [], []
    original = kernel.stage_object_operations
    monkeypatch.setattr(kernel, "stage_object_operations", lambda *a, **k: (staged.append(1), original(*a, **k))[1])
    doc.callbacks.append(lambda d: notified.append(d))
    stroke(objects, PATH)
    ghosts = objects.scatter_ghosts
    assert len(ghosts) > 40
    assert doc.preview_bytes == before and not staged and not notified and doc.history.labels == ()
    assert objects.end_scatter()
    assert doc.history.labels == (LABEL,) and len(staged) == 1 and len(notified) == 1
    assert placed_state(objects) == ghosts
    names = {crc(name) for name in PALETTE.names}
    assert {g[0] for g in ghosts} == names                     # the palette's two types
    # Every object is within a stamp's disc, and the spacing holds between all of them.
    xy = np.array([g[1][:2] for g in ghosts])
    centres = np.array(PATH)
    assert (np.hypot(*(xy[:, None, :] - centres[None]).transpose(2, 0, 1)).min(axis=1) <= 100.0 + 1e-3).all()
    every = np.vstack((xy, [o.position[:2] for o in doc.objects[:6]]))
    gaps = np.hypot(*(every[:, None, :] - every[None]).transpose(2, 0, 1))
    np.fill_diagonal(gaps, np.inf)
    assert gaps.min() >= 20.0 - 1e-3
    assert set(objects.session.selection) == {o.objectid for o in doc.objects[6:]}
    assert doc.undo() and doc.preview_bytes == before


def test_density_stamps_at_the_brush_step(app):
    hub, doc, objects = hub_objects()
    assert objects.begin_scatter((200.0, 300.0, 0.0))
    stroke_ = objects.density.stroke
    assert stroke_.centres == [(200.0, 300.0)] and objects.scatter is None     # no Rate timer stroke
    objects.move_scatter((210.0, 300.0, 0.0))
    assert len(stroke_.centres) == 1                                         # under radius / 4
    objects.move_scatter((260.0, 300.0, 0.0))
    assert [round(c[0], 6) for c in stroke_.centres] == [200.0, 225.0, 250.0]
    objects.set("scatter_radius", 40.0)
    objects.move_scatter((285.0, 300.0, 0.0))
    assert [round(c[0], 6) for c in stroke_.centres[3:]] == [260.0, 270.0, 280.0]
    objects.cancel_scatter()
    assert objects.density.stroke is None and not objects.scatter_ghosts and doc.history.labels == ()


def test_same_seed_same_scatter_and_reroll(app):
    """P7-K3: the same seed and gesture number give the same objects."""
    results = []
    for _ in range(2):
        hub, doc, objects = hub_objects()
        objects.set("scatter_density", 8.0)
        stroke(objects, PATH)
        assert objects.end_scatter()
        results.append(placed_state(objects))
    assert results[0] == results[1] and len(results[0]) > 10
    hub, doc, objects = hub_objects()
    objects.set("scatter_density", 8.0)
    hub.registry.run("objects.reroll_seed")
    assert objects.get("scatter_seed") != 1
    stroke(objects, PATH)
    assert objects.end_scatter() and placed_state(objects) != results[0]


def test_repeated_strokes_do_not_pile_up(app):
    hub, doc, objects = hub_objects()
    objects.set("scatter_density", 5.0)
    objects.set("scatter_spacing", 0.0)
    target = 5.0 * math.pi * 100.0 ** 2 / 10_000
    counts = []
    for _ in range(5):
        stroke(objects, [(320.0, 320.0)])
        objects.end_scatter()
        counts.append(sum(math.hypot(o.position[0] - 320, o.position[1] - 320) <= 100 for o in doc.objects))
    assert counts[0] >= 15 and counts[-1] <= math.ceil(target) + 1


def test_filters_hold_for_every_scattered_object(app):
    doc = object_map()
    doc.heights[:, 16:] = np.arange(17, dtype=np.int16) * 300     # a slope on the right half
    doc.passability[:8, :] = 0x20                                  # water along the bottom
    hub, doc, objects = hub_objects(doc)
    objects.set("scatter_density", 20.0)
    objects.set("scatter_max_slope", 10.0)
    path = [(100.0 + 50.0 * n, 200.0 + 20.0 * n) for n in range(10)]
    stroke(objects, path)
    ghosts = objects.scatter_ghosts
    assert len(ghosts) > 20
    from tededit import slope_rule
    for _crc, (x, y, _z), _h in ghosts:
        ix, iy = int((x + 10) / 20), int((y + 10) / 20)
        assert doc.passability[iy, ix] == 1
        assert slope_rule.slope_degrees(doc.heights, x, y) <= 10.0 + 1e-4
    objects.set("scatter_max_slope", 0.0)
    objects.set("scatter_height_min", 1.0)                         # nothing on the flat left half
    ghosts = objects.scatter_ghosts
    assert ghosts and all(g[1][2] >= 1.0 for g in ghosts)
    assert objects.end_scatter() and placed_state(objects) == ghosts


def test_refusals_are_reported(app):
    hub, doc, objects = hub_objects()
    found = statuses(objects)
    objects.set("scatter_codes", frozenset())
    assert not objects.begin_scatter((300.0, 300.0, 0.0))
    assert found[-1] == ("warning", "Scatter refused: Allow at least one passability code to scatter on")
    objects.set("scatter_codes", frozenset({1}))
    objects.set("scatter_height_min", 50.0)
    objects.set("scatter_height_max", 10.0)
    assert not objects.begin_scatter((300.0, 300.0, 0.0))
    assert "height range is empty" in found[-1][1]
    objects.set("scatter_height_min", None)
    objects.set("scatter_codes", frozenset({0x20}))                # no water on this map
    assert objects.begin_scatter((300.0, 300.0, 0.0)) and not objects.scatter_ghosts
    assert not objects.end_scatter() and doc.history.labels == ()
    assert found[-1][0] == "warning" and "nothing placed" in found[-1][1]
    objects.set("palette", Palette((("NOT_A_TYPE", 10),)))
    assert not objects.begin_scatter((300.0, 300.0, 0.0))
    assert found[-1] == ("warning", "Scatter refused: The palette's types cannot be placed on this map: NOT_A_TYPE")
    # An empty palette scatters the current type alone.
    objects.set("palette", Palette(()))
    objects.set("scatter_codes", frozenset({1}))
    stroke(objects, PATH)
    assert {g[0] for g in objects.scatter_ghosts} == {crc("PROP_A")}
    objects.cancel_scatter()


# -- erase and reapply -------------------------------------------------------------

def test_ctrl_erases_palette_members(app):
    hub, doc, objects = hub_objects()
    objects.set("palette", Palette((("PROP_A", 50),)))
    found = statuses(objects)
    before = {o.objectid for o in doc.objects}
    # PROP_A is 11-13 at x 40, 60, 80; PROP_B 14-16 at x 100-140 (y 60).
    stroke(objects, [(40.0, 60.0), (60.0, 60.0)], erase=True)
    assert not objects.scatter_ghosts and len(doc.objects) == 6     # nothing before release
    assert objects.end_scatter()
    assert {o.objectid for o in doc.objects} == before - {11, 12, 13}
    assert doc.history.labels == (ERASE_LABEL,) and found[-1] == ("info", "Erased 3 palette objects")
    assert doc.undo() and {o.objectid for o in doc.objects} == before
    # Nothing of the palette under the brush: no entry, and the reason.
    objects.set("scatter_radius", 10.0)
    stroke(objects, [(500.0, 500.0)], erase=True)
    assert not objects.end_scatter() and doc.history.labels == ()
    assert found[-1] == ("info", "Erase scatter: no palette objects under the brush")


@pytest.mark.parametrize("operation", ["scatter", "erase", "reapply"])
def test_a_failed_kernel_call_rolls_back_and_is_reported(app, monkeypatch, operation):
    """The commit, the erase and the reapply each make one kernel call; when
    it fails the map, its history and its pending operations are exactly as
    before, the reason reaches the status bar, and the next try works."""
    hub, doc, objects = hub_objects()
    objects.set("palette", Palette((("PROP_A", 50),)))
    objects.set("scatter_spacing", 30.0)       # PROP_A sits 20 apart: reapply removes one
    found = statuses(objects)
    before = (tuple(doc.objects), doc.history.labels, doc.dirty, len(doc.pending_operations))
    original = kernel.stage_object_operations

    def run():
        if operation == "reapply":
            objects.select([])
            return objects.reapply_scatter()
        if operation == "erase":
            stroke(objects, [(40.0, 60.0), (60.0, 60.0)], erase=True)
        else:
            stroke(objects, [(400.0, 400.0), (420.0, 400.0)])
        return objects.end_scatter()

    def refuse(*args, **kwargs):
        raise RuntimeError("staging refused")
    monkeypatch.setattr(kernel, "stage_object_operations", refuse)
    assert not run()
    assert (tuple(doc.objects), doc.history.labels, doc.dirty, len(doc.pending_operations)) == before
    assert found[-1][0] == "error" and "staging refused" in found[-1][1]
    assert not objects.scatter_ghosts and objects.density.stroke is None
    monkeypatch.setattr(kernel, "stage_object_operations", original)
    assert run()
    assert len(doc.history.labels) == 1


def test_erase_is_not_mirrored(app):
    """W4: live mirror applies to creation only, never deletion."""
    hub, doc, objects = hub_objects()
    assert doc.move_objects({13: (600.0, 60.0)})                  # at the X image of (40, 60)
    hub.session_controller.set("mirror", "X")
    objects.set("palette", Palette((("PROP_A", 50),)))
    objects.set("scatter_radius", 30.0)
    stroke(objects, [(40.0, 60.0)], erase=True)
    assert objects.end_scatter()
    assert {o.objectid for o in doc.objects} == {13, 14, 15, 16}


def test_reapply_command_one_entry_with_count(app):
    hub, doc, objects = hub_objects()
    found = statuses(objects)
    registry = hub.registry
    objects.set("scatter_spacing", 30.0)
    # 11-16 stand 20 apart along y 60, in id order: of two too close the
    # older stays; unselected objects stay and still space the others.
    assert registry.state("objects.reapply_scatter").enabled
    objects.select([13, 15])
    registry.run("objects.reapply_scatter")
    assert doc.history.labels == (REAPPLY_LABEL,)
    assert {o.objectid for o in doc.objects} == {11, 12, 14, 16}
    assert found[-1] == ("info", "Reapply scatter removed 2 objects in the selection")
    assert doc.undo()
    objects.select([])
    registry.run("objects.reapply_scatter")
    assert {o.objectid for o in doc.objects} == {11, 13, 15}
    assert found[-1] == ("info", "Reapply scatter removed 3 objects on the map")
    assert doc.history.labels == (REAPPLY_LABEL,)
    registry.run("objects.reapply_scatter")
    assert doc.history.labels == (REAPPLY_LABEL,)                 # nothing left to remove: no entry
    assert found[-1] == ("info", "Reapply scatter: every palette object on the map meets the filters and the spacing")
    # A filter: the water code under 15 now breaks Passability.
    doc.passability[3, 6] = 0x20
    objects.document_changed()
    registry.run("objects.reapply_scatter")
    assert {o.objectid for o in doc.objects} == {11, 13}


def test_reapply_belongs_to_the_density_fill(app):
    hub, doc, objects = hub_objects(density=False)
    state = hub.registry.state("objects.reapply_scatter")
    assert not state.enabled and state.reason == DENSITY_REASON
    assert not hub.registry.state("objects.reroll_seed").enabled


# -- live mirror -------------------------------------------------------------------

def test_density_mirrors(app):
    hub, doc, objects = hub_objects()
    hub.session_controller.set("mirror", "X")
    objects.set("scatter_density", 10.0)
    path = [(100.0 + 20.0 * n, 400.0) for n in range(6)]      # every disc 20 or more from the axis
    stroke(objects, path)
    ghosts = objects.scatter_ghosts
    left = [g for g in ghosts if g[1][0] < 320.0]
    right = {(round(g[1][0], 2), round(g[1][1], 2), g[0]) for g in ghosts if g[1][0] > 320.0}
    assert len(left) > 10 and len(right) == len(left)
    for type_crc, (x, y, _z), heading in left:
        assert (round(640.0 - x, 2), round(y, 2), type_crc) in right
    assert objects.end_scatter() and placed_state(objects) == ghosts
    assert doc.history.labels == (LABEL,)


def test_density_mirror_team_type_placed_once_at_the_press(app):
    hub, doc, objects = hub_objects()
    hub.session_controller.set("mirror", "X")
    objects.set("palette", Palette(((TEAM, 50), ("PROP_A", 50))))
    objects.set("scatter_density", 10.0)
    found = statuses(objects)
    stroke(objects, [(150.0 + 25.0 * n, 400.0) for n in range(6)])
    teams = [g for g in objects.scatter_ghosts if g[0] == crc(TEAM)]
    assert len(teams) == 1 and teams[0][1][:2] == pytest.approx((150.0, 400.0))
    assert objects.end_scatter()
    assert "Team_NN types are placed once" in found[-1][1]
    # Off: a Team_NN type is scattered like any other.
    doc.undo()
    hub.session_controller.set("mirror", "Off")
    stroke(objects, [(150.0 + 25.0 * n, 400.0) for n in range(6)])
    assert len([g for g in objects.scatter_ghosts if g[0] == crc(TEAM)]) > 1
    objects.cancel_scatter()


def test_images_dedupe_across_the_gesture(app):
    """W4: a position the gesture already places, original or image, is not
    placed again; a candidate none of whose positions is new is refused
    (review item 8: a density candidate's original is one of its positions)."""
    hub, doc, objects = hub_objects()
    hub.session_controller.set("mirror", "X")
    objects.set("scatter_spacing", 0.0)
    assert objects.begin_scatter((100.0, 500.0, 0.0))
    density = objects.density
    ground = density.stroke.ground
    filters = density.filters()

    def accept(points):
        return scatter.accept_mask(points, ground, filters)
    placed = len(density.stroke.placements)
    # A point on the axis is its own image: placed once.
    assert density._claim(320.0, 500.0, (0.1, 0.0), accept) == [(320.0, 500.0)]
    # A point, then a candidate on its image: both its positions are
    # placed already, so it is refused.
    assert density._claim(200.0, 520.0, (0.1, 0.0), accept) == [(200.0, 520.0), (440.0, 520.0)]
    assert density._claim(440.0, 520.0, (0.1, 0.0), accept) is None
    assert [p[:2] for p in density.stroke.placements[placed:]] == [(320.0, 500.0), (200.0, 520.0),
                                                                   (440.0, 520.0)]
    objects.cancel_scatter()


def test_mirror_change_rebuilds_the_stroke_without_motion(app):
    """The preview rebuilds when an input changes under a held stroke (a
    setting, Mirror, an edit or its Undo), and release places what it shows."""
    hub, doc, objects = hub_objects()
    objects.set("scatter_density", 8.0)
    pushes = []
    objects.scatter_changed.connect(lambda: pushes.append(objects.scatter_ghosts))
    stroke(objects, PATH)
    plain = objects.scatter_ghosts
    assert not pushes
    hub.session_controller.set("mirror", "X")
    assert pushes and pushes[-1] == objects.scatter_ghosts != plain
    assert any(g[1][0] > 320.0 for g in objects.scatter_ghosts)
    objects.set("scatter_density", 4.0)
    assert len(pushes) == 2 and len(objects.scatter_ghosts) < len(pushes[0])
    # An edit under the stroke (an object moved into its path), then its
    # Undo: each replays at the next idle turn (its inputs are read there).
    shown = objects.scatter_ghosts
    assert doc.move_objects({16: (250.0, 320.0)})
    assert len(pushes) == 2
    app.processEvents()
    assert len(pushes) == 3 and objects.scatter_ghosts != shown
    assert doc.undo()
    app.processEvents()
    assert len(pushes) == 4 and objects.scatter_ghosts == shown
    assert objects.end_scatter() and placed_state(objects) == shown


# -- review fixes ----------------------------------------

def test_a_placed_team_type_does_not_starve_the_stamp(app):
    """Review fix 1: under Mirror a Team_NN type is placed once, at the
    press; a later draw of it is refused and the rest of the stamp fills."""
    hub, doc, objects = hub_objects()
    hub.session_controller.set("mirror", "X")
    objects.set("scatter_density", 10.0)
    objects.set("scatter_spacing", 0.0)
    objects.set("palette", Palette(((TEAM, 50), ("PROP_A", 50))))
    assert objects.begin_scatter((150.0, 400.0, 0.0))             # one stamp, its disc all Clear
    ghosts = objects.scatter_ghosts
    teams = [g for g in ghosts if g[0] == crc(TEAM)]
    props = [g for g in ghosts if g[0] == crc("PROP_A") and g[1][0] < 320.0]
    assert len(teams) == 1
    assert len(props) + 1 >= 25                                  # about 31 for a radius-100 disc
    # Tried once, and dropped from the stroke's live palette (second round).
    stroke_ = objects.density.stroke
    assert stroke_.team == 1 and stroke_.live.names == ("PROP_A",) and TEAM.upper() in stroke_.teams
    objects.cancel_scatter()
    # A refused press (water under it): the Team_NN type is tried once there,
    # refused, and dropped all the same; the stamp still fills.
    doc.passability[20, 8] = 0x20                                # the cell under (150, 400)
    objects.document_changed()
    app.processEvents()
    assert objects.begin_scatter((150.0, 400.0, 0.0))
    stroke_ = objects.density.stroke
    assert not [g for g in objects.scatter_ghosts if g[0] == crc(TEAM)]
    assert stroke_.team == 1 and stroke_.live.names == ("PROP_A",) and TEAM.upper() in stroke_.teams
    assert len([g for g in objects.scatter_ghosts if g[1][0] < 320.0]) >= 20
    objects.cancel_scatter()


def test_an_unplaceable_palette_mid_stroke_refuses_and_clears_the_ghosts(app):
    """Review fix 2: a palette that turns unplaceable under a held stroke
    publishes no ghosts and the reason; release places nothing and says why;
    a placeable palette again brings the same preview back."""
    hub, doc, objects = hub_objects()
    found = statuses(objects)
    pushes = []
    objects.scatter_changed.connect(lambda: pushes.append(objects.scatter_ghosts))
    stroke(objects, PATH)
    shown = objects.scatter_ghosts
    assert shown
    objects.set("palette", Palette((("NOT_A_TYPE", 50),)))
    assert objects.scatter_ghosts == () and pushes[-1] == ()
    assert found[-1][0] == "warning" and "NOT_A_TYPE" in found[-1][1]
    objects.set("palette", PALETTE)
    assert objects.scatter_ghosts == shown and pushes[-1] == shown
    objects.set("palette", Palette((("NOT_A_TYPE", 50),)))
    assert not objects.end_scatter()
    assert doc.history.labels == () and len(doc.objects) == 6 and not objects.scatter_ghosts
    assert found[-1][0] == "warning" and "NOT_A_TYPE" in found[-1][1]


def test_a_palette_change_under_a_held_stroke_is_read_at_idle(app, monkeypatch):
    """Review fix 3: a type new to the session, chosen under a held stroke,
    is read at the next idle turn, never by the change itself; the stroke
    then replays and release places it."""
    hub, doc, objects = hub_objects()
    app.processEvents()
    stroke(objects, PATH)
    reads, pushes = [], []
    monkeypatch.setattr(doc, "obstacle_footprint", lambda type_crc: (reads.append(type_crc), None)[1])
    objects.scatter_changed.connect(lambda: pushes.append(objects.scatter_ghosts))
    objects.set("palette", Palette((("INDEX_ONLY", 50),)))
    assert not reads
    app.processEvents()
    assert reads == [crc("INDEX_ONLY")]
    assert pushes and {g[0] for g in pushes[-1]} == {crc("INDEX_ONLY")} == {g[0] for g in objects.scatter_ghosts}
    shown = objects.scatter_ghosts
    assert objects.end_scatter() and placed_state(objects) == shown


def test_a_palette_change_released_before_idle_places_the_new_palette(app, monkeypatch):
    hub, doc, objects = hub_objects()
    app.processEvents()
    stroke(objects, PATH)
    objects.set("palette", Palette((("INDEX_ONLY", 50),)))
    assert objects.end_scatter()
    assert {o.type_crc for o in doc.objects[6:]} == {crc("INDEX_ONLY")}


def test_a_palette_enters_density_without_a_current_type(app):
    """Review fix 5: in the Density fill a placeable palette is enough to
    enter Scatter and press; the Rate fill still needs a current type."""
    from types import SimpleNamespace
    hub, doc, objects = hub_objects()
    objects.set("mode", "Select")
    assert objects.set("placement_type", None)
    found = statuses(objects)
    assert objects.set("mode", "Scatter")
    assert objects.gesture_available(SimpleNamespace(operation_id="objects.scatter"))
    stroke(objects, PATH)
    assert objects.end_scatter()
    assert {o.type_crc for o in doc.objects[6:]} == {crc(name) for name in PALETTE.names}
    # No placeable palette and no type: refused, with the reason.
    objects.set("mode", "Select")
    objects.set("palette", Palette(()))
    assert not objects.set("mode", "Scatter")
    assert found[-1][0] == "warning"
    assert not objects.gesture_available(SimpleNamespace(operation_id="objects.scatter"))
    # The Rate fill: a current type, as before.
    objects.set("palette", PALETTE)
    objects.set("scatter_fill", "Rate")
    assert not objects.set("mode", "Scatter") and found[-1] == ("warning", "Choose a type to scatter")


def test_erase_needs_only_palette_membership(app):
    """Review fix 6: erase deletes palette members by type CRC; it needs no
    placeable template, only a map whose objects can be deleted."""
    hub, doc, objects = hub_objects()
    objects.provider = None                               # no catalogue: nothing placeable
    found = statuses(objects)
    objects.set("scatter_radius", 100.0)
    stroke(objects, [(90.0, 60.0)], erase=True)
    assert objects.end_scatter()
    assert len(doc.objects) == 0 and doc.history.labels == (ERASE_LABEL,)
    assert found[-1] == ("info", "Erased 6 palette objects")
    # Scattering still needs placeable types, and says so.
    assert not objects.begin_scatter((300.0, 300.0, 0.0))
    assert found[-1][0] == "warning" and "cannot be placed" in found[-1][1]


def asymmetric_map():
    """object_map() with water on its left half (x < 310): Clear only on the right."""
    doc = object_map()
    doc.passability[:, :16] = 0x20
    return doc


def test_mirrored_density_does_not_depend_on_the_pressed_side(app, monkeypatch):
    """Review item 8 (the lead's rule): a candidate is kept when any of its
    positions passes on its own side, and each passing position is placed;
    the target counts the source area where some position is eligible. So
    with one seed and gesture, a press at P and at its mirror place the same
    objects, here all on the Clear right half."""
    hub, doc, objects = hub_objects(asymmetric_map())
    monkeypatch.setattr(doc, "next_gesture", lambda: 5)
    hub.session_controller.set("mirror", "X")
    objects.set("scatter_density", 10.0)
    results = []
    for press in ((150.0, 400.0), (490.0, 400.0)):        # the water side, then the Clear side
        assert objects.begin_scatter((*press, 0.0))
        results.append(sorted(objects.scatter_ghosts))
        objects.cancel_scatter()
    water, clear = results
    assert water == clear and len(clear) >= 20
    assert all(g[1][0] > 320.0 for g in clear)
    # 4-way on asymmetric terrain: the four quarter presses agree too.
    doc.passability[:16, :] = 0x20
    objects.document_changed()
    hub.session_controller.set("mirror", "4-way")
    quarters = []
    for press in ((150.0, 150.0), (490.0, 150.0), (150.0, 490.0), (490.0, 490.0)):
        assert objects.begin_scatter((*press, 0.0))
        quarters.append(sorted(objects.scatter_ghosts))
        objects.cancel_scatter()
    assert all(q == quarters[0] for q in quarters) and len(quarters[0]) >= 20


# -- second-round review fixes -------------------------

def test_an_empty_palette_cold_stroke_previews_and_replays_once(
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Second-round fix 1: with the palette empty (the current type alone)
    and every retained cache cold, the press previews at once, and a replay
    deferred to idle runs once, never queueing itself again."""
    hub, doc, objects = hub_objects()
    objects.set("palette", Palette(()))
    density = objects.density
    density._choices, density._footprints, density._map = None, {}, None
    replay_calls = 0
    original = density._compute

    def counted(added: list[tuple[float, float]] | None = None, *, prepared: bool = False) -> bool:
        nonlocal replay_calls
        if prepared:
            replay_calls += 1
        return original(added, prepared=prepared)
    monkeypatch.setattr(density, "_compute", counted)
    assert objects.begin_scatter((300.0, 300.0, 0.0))
    assert objects.scatter_ghosts and {g[0] for g in objects.scatter_ghosts} == {crc("PROP_A")}
    density.types_changed()                                      # the choices invalidated
    for _ in range(3):
        app.processEvents()
    assert replay_calls == 1 and not density._replay_timer.isActive()
    assert objects.scatter_ghosts and {g[0] for g in objects.scatter_ghosts} == {crc("PROP_A")}
    objects.cancel_scatter()


def test_release_never_commits_a_stale_or_failed_replay(app, monkeypatch):
    """Second-round fix 1: release replays a stroke whose inputs changed
    before the idle turn and places the new result; when the replay cannot
    run, it places nothing and says why."""
    hub, doc, objects = hub_objects()
    objects.set("palette", Palette(()))
    found = statuses(objects)
    stroke(objects, PATH)
    assert {g[0] for g in objects.scatter_ghosts} == {crc("PROP_A")}
    objects.density.types_changed()                              # the choices invalidated, then a new type
    assert objects.set("placement_type", choice(objects, "PROP_B"))
    assert objects.end_scatter()
    assert {o.type_crc for o in doc.objects[6:]} == {crc("PROP_B")}
    assert doc.undo()
    stroke(objects, PATH)
    objects.density.types_changed()

    def unreadable(*args, **kwargs):
        raise RuntimeError("inputs unreadable")
    monkeypatch.setattr(objects.density, "prepare", unreadable)
    assert not objects.end_scatter()
    assert doc.history.labels == () and len(doc.objects) == 6 and not objects.scatter_ghosts
    assert found[-1][0] == "warning" and "inputs unreadable" in found[-1][1]


def test_a_failed_idle_read_keeps_the_stroke_stale_until_a_read_succeeds(app, monkeypatch):
    """Third-round fix: when the idle replay's read fails, the stroke stays
    stale (nothing queued again): release reads again and refuses with the
    reason while the read still fails, and places the fresh result once it
    succeeds."""
    hub, doc, objects = hub_objects()
    objects.set("palette", Palette(()))
    found = statuses(objects)
    density = objects.density
    readable = density.prepare

    def unreadable(*args, **kwargs):
        raise RuntimeError("inputs unreadable")
    # The read still fails at release: refused, nothing placed.
    stroke(objects, PATH)
    density.types_changed()                                      # a replay queued for idle
    monkeypatch.setattr(density, "prepare", unreadable)
    app.processEvents()                                          # the idle read fails
    assert found[-1][0] == "warning" and "inputs unreadable" in found[-1][1]
    assert not density._replay_timer.isActive()
    assert not objects.end_scatter()
    assert doc.history.labels == () and len(doc.objects) == 6
    assert found[-1][0] == "warning" and "inputs unreadable" in found[-1][1]
    # A press whose read fails is refused, with the reason.
    assert not objects.begin_scatter((300.0, 300.0, 0.0))
    assert found[-1][0] == "warning" and "inputs unreadable" in found[-1][1]
    # The read succeeds by release: release replays and places the fresh
    # result (the type chosen while the reads failed).
    monkeypatch.setattr(density, "prepare", readable)
    stroke(objects, PATH)
    density.types_changed()
    assert objects.set("placement_type", choice(objects, "PROP_B"))
    monkeypatch.setattr(density, "prepare", unreadable)
    app.processEvents()                                          # fails again at idle
    assert {g[0] for g in objects.scatter_ghosts} != {crc("PROP_B")}
    monkeypatch.setattr(density, "prepare", readable)
    assert objects.end_scatter()
    assert {o.type_crc for o in doc.objects[6:]} == {crc("PROP_B")}


def test_a_held_space_stroke_reads_its_bounds_at_idle_after_an_edit(app, monkeypatch):
    """Second-round fix 2: a map edit under a held stroke (here a space map,
    whose extent is its playable bounds) replays at the next idle turn,
    where the fresh inputs are read; never synchronously."""
    hub, doc, objects = hub_objects(object_map("space"))
    objects.set("scatter_density", 10.0)
    app.processEvents()
    stroke(objects, [(0.0, 0.0)])
    assert objects.scatter_ghosts
    reads, pushes = [], []
    original = doc.playable_bounds
    monkeypatch.setattr(doc, "playable_bounds", lambda *a, **k: (reads.append(1), original(*a, **k))[1])
    objects.scatter_changed.connect(lambda: pushes.append(objects.scatter_ghosts))
    obj = doc.objects[0]
    assert doc.move_objects({obj.objectid: (obj.position[0] + 50.0, obj.position[1])})
    assert not reads and not pushes
    app.processEvents()
    assert reads and pushes and pushes[-1] == objects.scatter_ghosts
    shown = objects.scatter_ghosts
    assert objects.end_scatter() and placed_state(objects)[-len(shown):] == shown


# -- retained inputs ----------------------------------------------------------------

KERNEL_READS = ("stage_operations", "stage_object_operations", "object_position", "import_kernel_module",
                "document_kind", "parse_readonly", "object_capabilities")


def test_stamps_never_call_the_kernel(app, monkeypatch):
    """The inputs are read at idle; the press, the stamps and a replay read
    nothing from the kernel or the game data. Release stages once."""
    hub, doc, objects = hub_objects()
    footprints = {crc("PROP_A"): (31.0, 13.0, -8.0, -4.0)}
    doc.obstacle_footprint = footprints.get
    app.processEvents()                              # the idle preparation
    reads = []
    for name in KERNEL_READS:
        original = getattr(kernel, name)
        monkeypatch.setattr(kernel, name, lambda *a, _n=name, _o=original, **k: (reads.append(_n), _o(*a, **k))[1])
    monkeypatch.setattr(doc, "obstacle_footprint", lambda type_crc: (reads.append("footprint"), footprints.get(type_crc))[1])
    for name in ("obstacle_cells", "playable_bounds", "occupied_cells"):
        monkeypatch.setattr(doc, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} read during a stroke"))
    stroke(objects, PATH)
    objects.set("scatter_spacing", 30.0)             # a replay
    assert objects.scatter_ghosts and not reads, reads
    assert objects.end_scatter()
    assert "stage_object_operations" in reads


def test_a_type_new_to_the_session_is_read_at_idle(app, monkeypatch):
    hub, doc, objects = hub_objects()
    app.processEvents()
    reads = []
    monkeypatch.setattr(doc, "obstacle_footprint", lambda type_crc: (reads.append(type_crc), None)[1])
    objects.set("palette", Palette((("INDEX_ONLY", 50),)))
    assert not reads
    app.processEvents()
    assert reads == [crc("INDEX_ONLY")]
    reads.clear()
    stroke(objects, PATH)
    assert not reads and {g[0] for g in objects.scatter_ghosts} == {crc("INDEX_ONLY")}
    objects.cancel_scatter()


def test_footprints_block_later_objects(app):
    """Skip occupied: an existing object's footprint and each scattered
    object's footprint block later points."""
    hub, doc, objects = hub_objects()
    dims = (41.0, 41.0, -20.0, -20.0)
    doc.obstacle_footprint = lambda type_crc: dims
    objects.document_changed()
    objects.set("scatter_density", 20.0)
    objects.set("scatter_spacing", 0.0)
    stroke(objects, PATH)
    from tededit.placement_tools import footprint_cells, world_cell
    occupied = set()
    for obj in doc.objects:
        occupied |= footprint_cells(*obj.position[:2], obj.rotation[2], *dims)
    for _crc, (x, y, _z), heading in objects.scatter_ghosts:
        assert world_cell(x, y) not in occupied
        occupied |= footprint_cells(x, y, heading, *dims)
    objects.cancel_scatter()


def test_map_switch_cancels_the_stroke_and_reads_the_new_map(app):
    hub, doc, objects = hub_objects()
    stroke(objects, PATH)
    other = object_map()
    other.passability[:] = 0x20
    hub.session.set_document("map", other)
    objects.document_changed(replaced=True)
    hub.configure_tools(other, kernel.known_passability_codes())
    assert objects.density.stroke is None and not objects.scatter_ghosts
    app.processEvents()
    objects.provider = team_provider(other)
    assert objects.begin_scatter((300.0, 300.0, 0.0)) and not objects.scatter_ghosts   # all water now
    objects.cancel_scatter()


def test_space_map_scatters_without_terrain_filters(app):
    hub, doc, objects = hub_objects(object_map("space"))
    for name in ("scatter_max_slope", "scatter_height_min", "scatter_height_max", "scatter_codes"):
        state = objects.applicability(name)
        assert not state.enabled and state.reason == SPACE_FILTER_REASON, name
    assert objects.applicability("scatter_spacing").enabled
    objects.set("scatter_density", 10.0)
    stroke(objects, [(0.0, 0.0)])
    assert objects.scatter_ghosts and objects.end_scatter()
    assert all(o.position[2] == 0.0 for o in doc.objects[6:])


def test_scatter_stamp_budget(app, tmp_path):
    """The design notes: a density stamp within 8 ms (median of 20) on the 257
    x 257 fixture, with the slope, passability and occupancy filters on."""
    from editing_helpers import make_editable_map
    rng = np.random.default_rng(4)
    heights = np.cumsum(rng.integers(-40, 41, size=(257, 257)), axis=1).astype(np.int16)
    doc = make_editable_map(tmp_path, heights, objects=object_records(6))
    hub, doc, objects = hub_objects(doc)
    objects.set("palette", Palette((("INDEX_ONLY", 50),)))
    objects.set("scatter_max_slope", 30.0)
    doc.obstacle_footprint = lambda type_crc: (21.0, 13.0, -8.0, -4.0)
    objects.document_changed()
    app.processEvents()
    assert objects.begin_scatter((2000.0, 2600.0, 0.0))
    times = []
    for n in range(1, 21):
        started = perf_counter()
        objects.move_scatter((2000.0 + 25.0 * n, 2600.0, 0.0))
        times.append((perf_counter() - started) * 1000)
    assert len(objects.density.stroke.centres) == 21 and objects.scatter_ghosts
    assert median(times) <= 8.0, times
    objects.cancel_scatter()


# -- both shells -------------------------------------------------------------------

@pytest.fixture
def density_window(make_window, monkeypatch, app, shell):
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
    assert objects.set("mode", "Scatter") and objects.set("scatter_fill", "Density")
    assert objects.set("palette", PALETTE)
    window.terrain_view.setFocus()
    app.processEvents()
    yield window
    window._retire_terrain_input()
    if window.terrain_view is not None:
        window.terrain_view.cleanup()


def drag(window, path, mods=Qt.NoModifier):
    view = window.terrain_view
    QTest.mousePress(view, Qt.LeftButton, mods, pixel(window, *path[0]))
    for x, y in path[1:]:
        point = pixel(window, x, y)
        view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton, mods))
    QTest.mouseRelease(view, Qt.LeftButton, mods, pixel(window, *path[-1]))


def test_density_stroke_one_entry(density_window, monkeypatch):
    window, objects = density_window, density_window.controllers.objects
    doc = window.document
    objects.set("scatter_density", 10.0)
    notified, changed, staged = [], [], []
    doc.callbacks.append(lambda d: notified.append(d))
    original_changed = window._document_changed
    doc.callbacks[doc.callbacks.index(original_changed)] = lambda d: (changed.append(d), original_changed(d))
    original_stage = kernel.stage_object_operations
    monkeypatch.setattr(kernel, "stage_object_operations",
                        lambda *a, **k: (staged.append(True), original_stage(*a, **k))[1])
    view = window.terrain_view
    shown = []
    real = view.set_object_overlays
    monkeypatch.setattr(view, "set_object_overlays", lambda state: (shown.append(state), real(state))[1])
    path = [(250.0 + 20.0 * n, 330.0) for n in range(8)]
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, *path[0]))
    assert not view.input.scatter_timer.isActive()            # stamps follow the pointer, not a timer
    for x, y in path[1:]:
        point = pixel(window, x, y)
        view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton))
    ghosts = objects.scatter_ghosts
    assert len(ghosts) > 20 and shown[-1].scatter_ghosts == ghosts and shown[-1].scatter_ring is not None
    assert len(doc.objects) == 6 and doc.history.labels == () and not staged
    replays = []
    compute = objects.density._compute
    monkeypatch.setattr(objects.density, "_compute", lambda *a, **k: (replays.append(a), compute(*a, **k))[1])
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, pixel(window, *path[-1]))
    assert doc.history.labels == (LABEL,) and doc.dirty
    assert not replays                       # the commit places what was shown, recomputing nothing
    assert placed_state(objects) == ghosts
    assert len(staged) == 1 and len(notified) == 1 and len(changed) == 1
    assert not view._object_overlays.scatter_ghosts
    assert window.undo_action.isEnabled() and LABEL in window.undo_action.text()


def counters(window, monkeypatch):
    """(document notifications, window _document_changed passes, kernel stagings)."""
    doc = window.document
    notified, changed, staged = [], [], []
    doc.callbacks.append(lambda d: notified.append(d))
    original_changed = window._document_changed
    doc.callbacks[doc.callbacks.index(original_changed)] = lambda d: (changed.append(d), original_changed(d))
    original_stage = kernel.stage_object_operations
    monkeypatch.setattr(kernel, "stage_object_operations",
                        lambda *a, **k: (staged.append(True), original_stage(*a, **k))[1])
    return notified, changed, staged


def test_ctrl_drag_erases_in_both_shells(density_window, monkeypatch):
    window, objects = density_window, density_window.controllers.objects
    doc = window.document
    objects.set("palette", Palette((("PROP_B", 50),)))
    objects.set("scatter_radius", 30.0)
    notified, changed, staged = counters(window, monkeypatch)
    drag(window, [(100.0, 60.0), (130.0, 60.0)], Qt.ControlModifier)
    assert doc.history.labels == (ERASE_LABEL,)
    assert {o.objectid for o in doc.objects} == {11, 12, 13}
    assert len(notified) == len(changed) == len(staged) == 1
    assert window.statusBar().currentMessage() == "Erased 3 palette objects"


def test_setting_change_redraws_the_held_stroke(density_window, app):
    window, objects = density_window, density_window.controllers.objects
    view = window.terrain_view
    objects.set("scatter_density", 10.0)
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 300.0, 330.0))
    first = view._object_overlays.scatter_ghosts
    assert first
    objects.set("scatter_spacing", 60.0)                        # no pointer event
    assert view._object_overlays.scatter_ghosts == objects.scatter_ghosts != first
    objects.set("scatter_radius", 50.0)
    assert view._object_overlays.scatter_ring[1] == 50.0
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 300.0, 330.0))
    assert len(window.document.objects) == 6 + len(objects.session.selection)


def test_type_change_keeps_the_density_stroke_in_both_shells(density_window):
    """Review fix 4: choosing another type under a held Density stroke
    replays it (the empty palette's type follows) instead of cancelling it;
    the Rate fill still cancels its stroke as before."""
    window, objects = density_window, density_window.controllers.objects
    doc, view = window.document, window.terrain_view
    objects.set("palette", Palette(()))
    path = [(250.0 + 20.0 * n, 330.0) for n in range(6)]
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, *path[0]))
    for x, y in path[1:]:
        point = pixel(window, x, y)
        view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton))
    assert {g[0] for g in objects.scatter_ghosts} == {crc("PROP_A")}
    assert objects.set("placement_type", choice(objects, "PROP_B"))
    assert objects.density.stroke is not None
    ghosts = objects.scatter_ghosts
    assert ghosts and {g[0] for g in ghosts} == {crc("PROP_B")}
    assert view._object_overlays.scatter_ghosts == ghosts
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, pixel(window, *path[-1]))
    assert doc.history.labels == (LABEL,) and placed_state(objects) == ghosts
    # Rate: a type change cancels the held stroke, as before.
    objects.set("scatter_fill", "Rate")
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, *path[0]))
    assert objects.scatter is not None
    assert objects.set("placement_type", choice(objects, "PROP_A"))
    assert objects.scatter is None
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, pixel(window, *path[0]))
    assert doc.history.labels == (LABEL,)


def test_reapply_in_both_shells(density_window, monkeypatch):
    window, objects = density_window, density_window.controllers.objects
    objects.set("scatter_spacing", 30.0)
    objects.select([])
    notified, changed, staged = counters(window, monkeypatch)
    window.controllers.registry.run("objects.reapply_scatter")
    assert window.document.history.labels == (REAPPLY_LABEL,)
    assert len(notified) == len(changed) == len(staged) == 1
    assert {o.objectid for o in window.document.objects} == {11, 13, 15}
    assert window.statusBar().currentMessage() == "Reapply scatter removed 3 objects on the map"


def test_space_map_disables_terrain_filters_with_reason(make_window, app, shell):
    window = make_window()
    doc = object_map("space")
    window.show_document(doc)
    window.template_provider = fake_provider(doc)
    window.controllers.objects.provider = window.template_provider
    app.processEvents()
    window._replace_shell(shell)
    objects = window.controllers.objects
    assert objects.set("placement_type", choice(objects, "PROP_A"))
    assert objects.set("mode", "Scatter") and objects.set("scatter_fill", "Density")
    app.processEvents()
    keys = ("objects.scatter_max_slope", "objects.scatter_height_min", "objects.scatter_height_max",
            "objects.scatter_codes")
    widgets = controls(window, app)
    for key in keys:
        widget = widgets[key]
        assert not widget.isEnabled(), key
        assert SPACE_FILTER_REASON in widget.toolTip(), (key, widget.toolTip())
    assert widgets["objects.scatter_spacing"].isEnabled()


def controls(window: MainWindow, app: QApplication) -> dict[str, QWidget]:
    """The bound control of each Density key in the current shell."""
    if window.shell.name == "modern":
        window.shell.right_panel.focus_details("objects")
        app.processEvents()
        return dict(window.shell.right_panel.controls)
    dock = window.placement_dock
    dock.show()
    app.processEvents()
    binder = window.shell.binder
    return {key: widget for key, widgets in binder.widgets.items() for widget in widgets if dock.isAncestorOf(widget)}


def test_settings_and_commands_reachable_in_both_shells(density_window: MainWindow, app: QApplication) -> None:
    window = density_window
    registry = window.controllers.registry
    settings = {k for k, _ in registry.settings() if k in DENSITY_KEYS}
    commands = {k for k, _ in registry.commands() if k in DENSITY_KEYS}
    assert settings | commands == DENSITY_KEYS and len(commands) == 2
    assert DENSITY_KEYS <= window.shell.reachable()
    shell = window.shell
    built = set()
    if shell.name == "modern":
        shell.right_panel.focus_details("objects")
        app.processEvents()
        built = set(shell.right_panel.controls) | set(shell.context_bar.controls)
    else:
        window.placement_dock.show()
        app.processEvents()
    binder = shell.binder
    assert not {k for k in settings if not (binder.widgets.get(k) or binder.editors.get(k) or k in built)}
    assert not {c for c in commands if not (binder.triggers.get(c) or c in window.command_actions
                                            or window.findChild(QWidget, c))}
    objects = window.controllers.objects
    if shell.name == "legacy":
        dock = window.placement_dock
        assert dock.density_group.isVisibleTo(dock) and dock.palette_group.isVisibleTo(dock)
        objects.set("scatter_fill", "Rate")
        assert not dock.density_group.isVisibleTo(dock) and not dock.palette_group.isVisibleTo(dock)
        objects.set("mode", "Spline")
        assert dock.palette_group.isVisibleTo(dock) and dock.spline_group.isVisibleTo(dock)
    else:
        bar = shell.context_bar
        rows = dict(bar.pages["objects"][2])
        shape: QWidget = shell.right_panel.controls["objects.scatter_shape"]

        def shown():
            """The bar's Scatter settings shown on it or in its More menu."""
            bar._fit_to_width()
            more = {action.objectName() for action in bar.more_menu.actions()}
            return {key for key in rows if key.startswith("objects.scatter_")
                    and (not rows[key].isHidden() or key in more)}
        assert shape.isVisibleTo(shell.right_panel)
        assert shown() == {"objects.scatter_shape", "objects.scatter_fill", "objects.scatter_density", "objects.scatter_radius"}
        objects.set("scatter_fill", "Rate")
        assert shape.isVisibleTo(shell.right_panel)
        assert shown() == {"objects.scatter_shape", "objects.scatter_fill", "objects.scatter_rate", "objects.scatter_radius"}
        objects.set("mode", "Place")
        assert not shape.isVisibleTo(shell.right_panel)
        assert shown() == set()


def test_filter_editors_set_the_settings(density_window, app):
    window, objects = density_window, density_window.controllers.objects
    widgets = controls(window, app)
    codes = widgets["objects.scatter_codes"]
    codes.checks[0x20].setChecked(True)
    assert objects.get("scatter_codes") == frozenset({1, 0x20})
    low = widgets["objects.scatter_height_min"]
    low.check.setChecked(True)
    low.spin.setValue(12.5)
    assert objects.get("scatter_height_min") == 12.5
    low.check.setChecked(False)
    assert objects.get("scatter_height_min") is None
    objects.set("scatter_height_max", 40.0)
    high = widgets["objects.scatter_height_max"]
    assert high.check.isChecked() and high.spin.value() == 40.0


def test_palette_saved_by_name_in_qsettings(make_window, app):
    window = make_window()
    objects = window.controllers.objects
    assert objects.get("palette_name") == "Default" and not objects.get("palette")
    assert objects.set("palette", PALETTE)
    settings = window.settings
    assert settings.value("objects/palettes/Default") == "PROP_A=50;PROP_B=50"
    assert objects.set("palette_name", "Forest")                 # a new name: saved under it
    assert settings.value("objects/palettes/Forest") == "PROP_A=50;PROP_B=50"
    assert objects.set("palette", Palette((("PROP_C", 20),)))
    assert objects.set("palette_name", "Default")                # a saved name: loaded
    assert objects.get("palette") == PALETTE
    assert objects.set("palette_name", "Forest")
    assert objects.get("palette").entries == (("PROP_C", 20),)
    assert not objects.set("palette_name", "a/b")
    # The next window starts with the last palette.
    again = make_window()
    assert again.controllers.objects.get("palette_name") == "Forest"
    assert again.controllers.objects.get("palette").entries == (("PROP_C", 20),)
