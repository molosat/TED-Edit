"""The Path tool controller (X4): points, the list, presets, handles, Apply
and the rebase prompt, at hub level."""

from dataclasses import replace

import numpy as np
import pytest

from tededit import kernel, paths
from tededit.document import MapDocument
from tededit.paths import CLIFF_NOTE, PRESETS
from tededit.sidecar import Sidecar
from editing_helpers import app, path_map, map_with_locked_slot, material_map, settings_map  # noqa: F401
from test_mirror_strokes import hub_for

ROAD = ((200.0, 640.0), (640.0, 640.0), (1080.0, 640.0))


@pytest.fixture
def pmap(tmp_path):
    return path_map(tmp_path)


@pytest.fixture
def hub(app, pmap):
    hub = hub_for(pmap)
    hub.session_controller.set("tool", "Path")
    return hub


@pytest.fixture
def reports(hub):
    entries = []
    for controller in hub.all():
        controller.status.connect(lambda level, text: entries.append((level, text)))
    return entries


def click(hub, points=ROAD):
    for point in points:
        assert hub.paths.add_point(*point)


def road_settings(hub, preset="Road", slot=2):
    assert hub.paths.set("preset", preset)
    assert hub.paths.set("texture_slot", slot)


def labels(hub):
    return tuple(hub.session.map_document.history.labels)


def test_points_store_and_select(hub):
    click(hub)
    overlay = hub.paths.overlay()
    assert overlay.pending and len(overlay.points) == 3
    assert hub.registry.run("paths.store") is not False
    doc = hub.session.map_document
    assert labels(hub) == ("Add path",)
    assert doc.sidecar.paths[0].name == "Path 1"
    assert hub.paths.selected_index() == 0 and hub.paths.pending == []
    assert not hub.paths.overlay().pending


def test_apply_pending_is_one_entry(hub):
    doc = hub.session.map_document
    heights = doc.heights.copy()
    road_settings(hub)
    click(hub)
    assert hub.paths.apply()
    assert labels(hub) == ("Apply path",)
    assert len(doc.sidecar.paths) == 1 and doc.sidecar.paths[0].record is not None
    assert hub.paths.selected_index() == 0 and not hub.paths.pending
    doc.undo()
    assert doc.sidecar.paths == () and (doc.heights == heights).all()


def test_select_loads_the_recipe_and_preset(hub):
    road_settings(hub, "River")
    assert hub.paths.set("end_height", -20.0)
    click(hub, ((200.0, 600.0), (640.0, 640.0), (1080.0, 700.0)))
    assert hub.paths.apply()
    hub.paths.select(None)
    assert hub.paths.set("preset", "Road")
    assert hub.paths.get("width") == 120.0
    hub.paths.select(0)
    assert hub.paths.get("width") == 160.0 and hub.paths.get("preset") == "River"
    assert hub.paths.get("end_height") == -20.0
    assert hub.paths.set("width", 150.0)
    assert hub.paths.get("preset") == "Custom"


def test_load_preset_keeps_slot_and_end_height(hub):
    assert hub.paths.set("texture_slot", 3)
    assert hub.paths.set("end_height", -12.0)
    for name in PRESETS:
        assert hub.paths.set("preset", name)
        assert hub.paths.get("texture_slot") == 3 and hub.paths.get("end_height") == -12.0
        assert hub.paths.recipe() == replace(PRESETS[name], texture_slot=3, end_height=-12.0)
    assert hub.paths.get("preset") == "Cliff"


def test_handle_drag_does_no_grid_work(hub, monkeypatch):
    road_settings(hub)
    click(hub)
    assert hub.paths.apply()
    doc = hub.session.map_document
    sidecar, entries = doc.sidecar, labels(hub)

    def forbidden(*args, **kwargs):
        raise AssertionError("grid work during a drag")
    monkeypatch.setattr(paths, "path_field", forbidden)
    monkeypatch.setattr(MapDocument, "plan_path", forbidden)
    monkeypatch.setattr(kernel, "import_kernel_module", forbidden)
    assert hub.paths.begin_handle(1)
    for step in range(20):
        assert hub.paths.drag_handle(640.0 + step, 700.0)
    assert labels(hub) == entries and doc.sidecar is sidecar
    assert hub.paths.overlay().points[1] == (659.0, 700.0)
    monkeypatch.undo()
    assert hub.paths.end_handle()
    assert labels(hub) == (*entries, "Edit path")
    assert doc.sidecar.paths[0].points[1] == (659.0, 700.0)
    # The record stays: an edited path's terrain changes only on Apply.
    assert doc.sidecar.paths[0].record == sidecar.paths[0].record
    assert hub.paths.begin_handle(0)
    assert hub.paths.drag_handle(100.0, 100.0)
    hub.paths.cancel_drag()
    assert labels(hub) == (*entries, "Edit path")
    assert doc.sidecar.paths[0].points[0] == ROAD[0]
    assert hub.paths.overlay().points[0] == ROAD[0]


def test_remove_and_backspace_keep_two_points(hub, reports):
    click(hub, ROAD[:2])
    hub.registry.run("paths.store")
    entries = labels(hub)
    assert not hub.paths.remove_last()
    assert any(level == "warning" and "A path keeps at least two points" in text for level, text in reports)
    assert labels(hub) == entries
    assert hub.paths.add_point(*ROAD[2])
    assert labels(hub) == (*entries, "Edit path")
    assert len(hub.session.map_document.sidecar.paths[0].points) == 3
    assert hub.paths.remove_last()
    assert labels(hub) == (*entries, "Edit path", "Edit path")
    assert hub.paths.add_point(*ROAD[2])
    assert hub.paths.remove_point(0)
    assert hub.session.map_document.sidecar.paths[0].points == ROAD[1:]


def raise_part(doc):
    rows, cols = slice(28, 37), slice(12, 20)
    doc._apply_plane("heights", rows, cols, (doc.heights[rows, cols] + 500).astype(np.int16), label="Raise")


def test_rebase_prompt(hub, reports):
    doc = hub.session.map_document
    assert hub.paths.set("preset", "Path carve")
    click(hub)
    assert hub.paths.apply()
    raise_part(doc)
    # The same recipe again changes nothing (the kept vertices do not pull
    # the grade); a deeper carve does.
    assert hub.paths.set("carve", 20.0)
    entries, heights = labels(hub), doc.heights.copy()
    hub.prompts.answers = ["No"]
    assert not hub.paths.apply()
    assert "were edited since" in hub.prompts.asked[-1][2]
    assert labels(hub) == entries and (doc.heights == heights).all()
    assert reports[-1] == ("info", "Re-apply cancelled; nothing changed")
    hub.prompts.answers = ["Yes"]
    assert hub.paths.apply()
    assert labels(hub) == (*entries, "Apply path")
    assert "vertices edited since were kept" in reports[-1][1]


def test_locked_slot_refused_before_planning(app, map_with_locked_slot, monkeypatch):
    hub = hub_for(map_with_locked_slot)
    hub.session_controller.set("tool", "Path")
    entries = []
    hub.paths.status.connect(lambda level, text: entries.append((level, text)))
    hub.texture.status.connect(lambda level, text: entries.append((level, text)))
    calls = []
    monkeypatch.setattr(MapDocument, "plan_path", lambda *a, **k: calls.append(a))
    assert hub.paths.set("preset", "Road")
    assert hub.paths.set("texture_slot", 2)
    click(hub, ((100.0, 100.0), (300.0, 100.0)))
    assert not hub.paths.apply()
    assert ("warning", "Layer 2 is locked") in entries
    assert calls == [] and map_with_locked_slot.history.labels == ()


def test_delete_path_keeps_its_terrain(hub, reports):
    road_settings(hub)
    click(hub)
    assert hub.paths.apply()
    doc = hub.session.map_document
    heights = doc.heights.copy()
    assert hub.registry.run("paths.delete")
    assert labels(hub)[-1] == "Delete path" and doc.sidecar.paths == ()
    assert (doc.heights == heights).all()
    assert "its applied terrain and track stay" in reports[-1][1]


def test_rename(hub):
    click(hub, ROAD[:2])
    hub.registry.run("paths.store")
    click(hub, ROAD[1:])
    hub.paths.select(None)
    click(hub, ROAD[1:])
    hub.registry.run("paths.store")
    entries = labels(hub)
    assert hub.paths.rename(0, "Main road")
    assert labels(hub) == (*entries, "Rename path")
    assert hub.session.map_document.sidecar.paths[0].name == "Main road"
    assert not hub.paths.rename(0, "  ")
    assert not hub.paths.rename(1, "Main road")
    assert labels(hub) == (*entries, "Rename path")


def test_unreadable_paths_disable_the_commands(hub):
    doc = hub.session.map_document
    doc.set_sidecar(Sidecar(extra=(("paths", '{"format": 2}'),)), label="Raw")
    for command in ("paths.apply", "paths.store", "paths.new"):
        state = hub.paths.command_state(command)
        assert not state.enabled and state.reason == "This map's paths were written by a newer TED-Edit"


def test_tool_change_and_map_replace_cancel(hub, tmp_path):
    doc = hub.session.map_document
    click(hub, ROAD[:2])
    hub.registry.run("paths.store")
    hub.paths.select(None)
    click(hub, ROAD[1:])
    assert hub.paths.pending
    hub.session_controller.set("tool", "Raise")
    assert hub.paths.pending == [] and hub.paths.overlay() is None
    hub.session_controller.set("tool", "Path")
    hub.paths.select(0)
    assert hub.paths.begin_handle(0) and hub.paths.drag_handle(5.0, 5.0)
    hub.session_controller.set("tool", "Raise")
    assert hub.paths.dragging is None and hub.paths.selected_index() == 0
    assert doc.sidecar.paths[0].points == ROAD[:2]
    hub.session_controller.set("tool", "Path")
    click(hub, ROAD[2:])           # appended to the selected path: one entry
    entries, dirty = labels(hub), doc.dirty
    (tmp_path / "other").mkdir()
    other = path_map(tmp_path / "other")
    hub.session.set_document("map", other)
    assert hub.paths.selected_index() is None and hub.paths.pending == []
    assert tuple(doc.history.labels) == entries and doc.dirty == dirty
    assert other.history.labels == () and not other.dirty


def test_status_texts(hub, reports):
    road_settings(hub)
    click(hub)
    assert hub.paths.apply()
    level, text = reports[-1]
    assert level == "info" and text.startswith("Applied Path 1: ") and " objects reseated" in text
    hub.paths.select(None)
    assert hub.paths.set("preset", "Cliff")
    click(hub, ((200.0, 300.0), (1000.0, 300.0)))
    assert hub.paths.apply()
    assert reports[-1][1].endswith(CLIFF_NOTE)
    # G3 (ruling, 2026-11-01): E13 is OBSERVED in game and matches the D3D9 preview.
    # Ruling (2026-11-01): Z angle 0 was run; other Z angles are THEORY in game.
    assert CLIFF_NOTE == ("Faces stretch along their slope; a layer's Tilt angle, with its Z angle facing the "
                          "cliff, removes the stretch for faces facing that way (OBSERVED in game for Z angle 0, "
                          "E13: the game matches the editor's D3D9 preview; other Z angles follow the same texgen "
                          "formula, THEORY in game)")
    assert CLIFF_NOTE in hub.paths.setting("kind").tooltip
    hub.paths.select(None)
    road_settings(hub, "River")
    click(hub, ((200.0, 900.0), (640.0, 940.0), (1080.0, 1000.0)))
    assert hub.paths.apply()
    doc = hub.session.map_document
    doc.delete_track(len(doc.tracks) - 1)
    assert hub.paths.apply()
    level, text = reports[-1]
    assert level == "warning" and "so it was left in place" in text


def test_gesture_rows(hub):
    registry = hub.registry

    def lookup(mods=()):
        entry = registry.lookup_gesture(tool="Path", trigger="pointer", buttons=frozenset({"LMB"}), key=None,
                                        modifiers=frozenset(mods), scope="viewport")
        return entry.id if entry is not None else None
    assert lookup() == "path.point"
    hub.paths.hover_handle = 0
    assert lookup() == "path.handle"
    assert lookup(("Ctrl",)) == "path.remove"
    hub.paths.hover_handle = None
    assert lookup(("Ctrl",)) is None
    assert registry.gesture_conflicts() == []
    shape = registry.lookup_gesture(tool="Path", trigger="double-click", buttons=frozenset({"LMB"}), key=None,
                                    modifiers=frozenset(), scope="viewport")
    assert shape is None
    assert hub.shape.tool() is None


def test_tool_choice_prepares_at_idle_before_the_first_click(app, pmap, monkeypatch):
    # Real tool selection, then idle delivery: the preparation runs there,
    # and the first click (and the first Apply) does no preparation work.
    from tededit.controllers import paths as path_controller
    hub = hub_for(pmap)
    assert hub.tool() != "Path"
    imports, gates = [], []
    real_import, real_gate = kernel.import_kernel_module, MapDocument.feature_capability

    def spy_import(name, *args, **kwargs):
        imports.append(name)
        return real_import(name, *args, **kwargs)

    def spy_gate(doc, feature, command, *args, **kwargs):
        gates.append(command)
        return real_gate(doc, feature, command, *args, **kwargs)
    monkeypatch.setattr(kernel, "import_kernel_module", spy_import)
    monkeypatch.setattr(MapDocument, "feature_capability", spy_gate)
    assert hub.session_controller.set("tool", "Path")
    assert not set(path_controller.GATES) & set(gates)     # not inside the selection itself
    for _ in range(5):
        app.processEvents()
    assert set(path_controller.KERNEL_MODULES) <= set(imports)
    assert set(path_controller.GATES) <= set(gates)
    prepared = set(imports)
    imports.clear()
    gates.clear()
    road_settings(hub, "River")
    assert hub.paths.add_point(200.0, 600.0)
    assert imports == [] and gates == []
    for point in ((640.0, 640.0), (1080.0, 700.0)):
        assert hub.paths.add_point(*point)
    assert hub.paths.apply()
    assert set(imports) <= prepared, set(imports) - prepared


def test_choosing_a_row_reports_dropped_points(hub, reports):
    click(hub)
    assert hub.paths.store()
    click(hub, ROAD[:2])
    assert hub.paths.new_path() and hub.paths.pending == []
    click(hub, ROAD[:2])
    hub.paths.select(0)
    assert hub.paths.pending == []
    assert reports[-1] == ("info", "2 clicked points dropped: a stored path was chosen")


def test_reapply_restoring_into_a_locked_slot_is_refused(hub, reports):
    # apply slot 2 over slot 0, lock slot 0, turn texture
    # painting off, re-apply: refused, nothing changed.
    doc = hub.session.map_document
    assert hub.paths.set("preset", "Path carve")
    assert hub.paths.set("texture", True) and hub.paths.set("texture_slot", 2)
    click(hub)
    assert hub.paths.apply()
    assert (doc.layers[32, 20:40] == 2).all()
    doc.set_field("terrain.layer_lock", {"slot": 0}, 1)
    entries, layers, heights = labels(hub), doc.layers.copy(), doc.heights.copy()
    assert hub.paths.set("texture", False)
    assert not hub.paths.apply()
    assert labels(hub) == entries and (doc.layers == layers).all() and (doc.heights == heights).all()
    assert reports[-1][0] == "warning" and "Layer 0 is locked" in reports[-1][1]


def test_ramp_plateau_protect_unchanged(hub):
    from tededit.controllers.terrain import SHAPE_CONTROLLER_TOOLS, SHAPE_TOOLS
    assert SHAPE_CONTROLLER_TOOLS == ("Ramp", "Plateau", "Stamp", "Protect")
    assert SHAPE_TOOLS == ("Ramp", "Plateau", "Stamp", "Protect", "Path")
    for tool in ("Ramp", "Plateau", "Protect"):
        hub.session_controller.set("tool", tool)
        assert hub.shape.tool() == tool
    for point in ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0)):
        hub.shape.add_point(*point)
    assert hub.shape.apply()
    assert len(hub.session.map_document.sidecar.protect) == 1
    assert hub.for_tool("Path") is hub.paths and hub.for_tool("Ramp") is hub.shape
    assert hub.brush_for("Path") is None


def test_unreadable_sidecar_disables_protect_and_paths(app, pmap):
    import json
    from tededit import sidecar as sidecars
    sidecars.path_for(pmap.path).write_text(json.dumps({"format": 2, "protect": []}), encoding="utf-8")
    hub = hub_for(MapDocument(pmap.path))
    hub.session_controller.set("tool", "Path")
    assert not hub.protect.availability().enabled
    assert hub.protect.availability().reason == sidecars.UNREADABLE_TEXT
    assert hub.registry.state("paths.apply").enabled is False
