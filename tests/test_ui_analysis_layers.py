"""The Openness (chokes) and Symmetry differences layers in both shells
(Phase 8 X6, Decision 4): off by default, computed in the background,
stale results dropped, drawn in 2D, D3D and GL."""

import os
from types import ModuleType

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication
from tededit.ui.main_window import MainWindow

from tededit import balance, kernel, openness, placement_tools, symmetry_check
from tededit.controllers import view as view_module
from tededit.ui.map_view import TINT_LAYERS
from editing_helpers import app, fake_3d, make_editable_map, make_window, mirror_map, object_map  # noqa: F401
from test_mirror_strokes import stroke
from test_ui_shaping import shape_window, shell  # noqa: F401

KEYS = ("openness", "symmetry")


@pytest.fixture
def flat_map(tmp_path):
    """shape_window's document (its fallback fixture name): the X-symmetric mirror map."""
    return mirror_map(tmp_path)


@pytest.fixture
def jobs(shape_window, monkeypatch):
    found = []

    def record(name, operation, deliver):
        found.append((name, operation, deliver))
        return name
    monkeypatch.setattr(shape_window, "run_background", record)
    return found


def deliver(job):
    _name, operation, delivered = job
    return delivered(operation())


def names(jobs):
    return [name for name, *_ in jobs]


def turn_on(window, jobs, key):
    hub = window.controllers
    if key == "symmetry":
        hub.session_controller.set("mirror", "X")
    jobs.clear()
    assert hub.view.set(f"{key}_visible", True)
    assert names(jobs) == [key]
    return jobs.pop()


def timer_of(overlays, key):
    return overlays._tints[key].timer


def recompute(overlays, jobs, key):
    timer = timer_of(overlays, key)
    assert timer.isActive()
    timer.stop()
    timer.timeout.emit()
    assert names(jobs) == [key]
    return jobs.pop()


def result_of(overlays, key):
    return overlays.openness() if key == "openness" else overlays.symmetry()


def edit_for(window, key):
    """A passability stroke for Openness, a height stroke for Symmetry."""
    hub = window.controllers
    if key == "openness":
        stroke(hub, "Paint passability", [(6, 9), (7, 9)], code=0x80)
    else:
        stroke(hub, "Raise", [(6, 9)], radius=60.0, strength=25.0)


def test_layers_off_by_default_listed_and_explained(
    shape_window: MainWindow, shell: str, app: QApplication,
) -> None:
    window = shape_window
    hub = window.controllers
    overlays, view = hub.overlays, hub.view
    assert not overlays.openness_visible() and not overlays.symmetry_visible()
    assert set(KEYS) <= set(view_module.TOGGLE_ONLY_LAYERS)
    assert not set(KEYS) & set(view_module.DEFAULT_VISIBLE)
    hub.session_controller.set("mirror", "X")
    for key, note in (("openness", openness.NOTE), ("symmetry", symmetry_check.NOTE)):
        state = view.layer_applicability(key, slider=False)
        assert state.enabled and note in state.tooltip
    if shell == "legacy":
        dock = window.layers_dock
        dock.show()
        app.processEvents()
        for key, note in (("openness", openness.NOTE), ("symmetry", symmetry_check.NOTE)):
            assert key in dock.checkboxes and not dock.checkboxes[key].isChecked()
            assert not dock.sliders[key].isVisibleTo(dock)
            assert note in dock.checkboxes[key].toolTip()
        combo = dock.openness_class
        assert combo.count() == len(balance.CLASSES)
        assert combo.currentData() == view.get("openness_class") == balance.DEFAULT_CLASS
    else:
        right = window.shell.right_panel
        right.tabs.setCurrentWidget(right.layers)
        app.processEvents()
        assert {"view.openness_visible", "view.symmetry_visible", "view.openness_class"} <= set(right.layer_controls)
    assert {"view.openness_visible", "view.symmetry_visible", "view.openness_class"} <= window.shell.reachable()


def test_symmetry_layer_needs_a_mirror_mode(shape_window):
    hub = shape_window.controllers
    state = hub.view.layer_applicability("symmetry", slider=False)
    assert not state.enabled and state.reason == symmetry_check.MIRROR_REASON
    assert hub.session_controller.set("mirror", "X")
    assert hub.view.layer_applicability("symmetry", slider=False).enabled


@pytest.mark.parametrize("key", KEYS)
def test_turning_on_computes_in_the_background(shape_window, jobs, key):
    window = shape_window
    overlays = window.controllers.overlays
    job = turn_on(window, jobs, key)
    assert result_of(overlays, key) is None and window.view._tint_items.get(key) is None
    assert deliver(job)
    shown = result_of(overlays, key)
    doc = window.document
    item = window.view._tint_items[key]
    assert item.isVisible() and (item.pixmap().width(), item.pixmap().height()) == (doc.width, doc.height)
    assert (item.zValue(), item.opacity()) == TINT_LAYERS[key]
    assert window.terrain_view._tint_overlays[key] is shown
    window.flush_chrome()
    assert shown.summary in window.statusBar().currentMessage()
    window.controllers.view.set(f"{key}_visible", False)
    assert window.view._tint_items.get(key) is None and window.terrain_view._tint_overlays.get(key) is None
    assert result_of(overlays, key) is None


def test_openness_uses_cached_footprints_only(shape_window, jobs, monkeypatch):
    window = shape_window
    calls = []
    monkeypatch.setattr(placement_tools, "obstacle_footprint", lambda *a: calls.append(a) or (1, 1, 0, 0))
    ensured = []
    monkeypatch.setattr(window, "ensure_occupancy", lambda: ensured.append(True) or False)
    job = turn_on(window, jobs, "openness")
    assert deliver(job)
    assert calls == [] and ensured
    assert window.controllers.overlays.openness().unresolved > 0
    window.controllers.overlays.footprints_arrived()
    assert names(jobs) == ["openness"]


@pytest.mark.parametrize("key", KEYS)
def test_stale_results_are_dropped(shape_window, jobs, key, tmp_path):
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    first = turn_on(window, jobs, key)
    edit_for(window, key)
    assert not deliver(first) and result_of(overlays, key) is None
    second = recompute(overlays, jobs, key)
    assert deliver(second) and result_of(overlays, key) is not None
    # Undo: one recompute.
    assert hub.registry.run("edit.undo")
    assert jobs == []
    assert deliver(recompute(overlays, jobs, key))
    # The layer turned off before the delivery: no item.
    getattr(overlays, f"request_{key}")()
    fourth = jobs.pop()
    hub.view.set(f"{key}_visible", False)
    assert not deliver(fourth)
    assert window.view._tint_items.get(key) is None and window.terrain_view._tint_overlays.get(key) is None
    # Another map: the old map's result is dropped and the views are cleared.
    hub.view.set(f"{key}_visible", True)
    assert deliver(jobs.pop()) and window.view._tint_items.get(key) is not None
    getattr(overlays, f"request_{key}")()
    sixth = jobs.pop()
    other = mirror_map(tmp_path, name="other.ted")
    window.show_document(other)
    assert window.view._tint_items.get(key) is None and window.terrain_view._tint_overlays.get(key) is None
    assert result_of(overlays, key) is None
    assert not deliver(sixth)
    assert result_of(overlays, key) is None
    assert names(jobs) == [key]                 # the new map, recomputed because the layer is on
    assert deliver(jobs.pop()) and result_of(overlays, key) is not None


def test_class_or_mirror_change_mid_compute(shape_window, jobs):
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    old = turn_on(window, jobs, "openness")
    assert hub.view.set("openness_class", "hover")
    assert names(jobs) == ["openness"]
    hover = jobs.pop()
    assert not deliver(old) and overlays.openness() is None
    assert deliver(hover) and overlays.openness().cls == "hover"
    # The class itself is checked at delivery, whatever the serial.
    stale = hub.overlays.request_openness() and jobs.pop()
    hub.view._values["openness_class"] = "ground-infantry"
    assert not deliver(stale)
    hub.view._values["openness_class"] = "hover"
    # Symmetry: a job under X, then mirror Y, then the old delivery.
    old = turn_on(window, jobs, "symmetry")
    assert hub.session_controller.set("mirror", "Y")
    assert names(jobs) == ["symmetry"]
    y_job = jobs.pop()
    assert not deliver(old) and overlays.symmetry() is None
    assert deliver(y_job) and overlays.symmetry().mode == "Y"
    # A tolerance change recomputes; mirror Off clears the layer.
    assert hub.gameplay.set("symmetry_height_tolerance", 9)
    assert names(jobs) == ["symmetry"]
    pending = jobs.pop()
    assert hub.session_controller.set("mirror", "Off")
    assert overlays.symmetry() is None and window.view._tint_items.get("symmetry") is None
    assert not deliver(pending) and jobs == []


def test_delivery_during_a_stroke_is_dropped(shape_window, jobs):
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    job = turn_on(window, jobs, "symmetry")
    hub.session_controller.set("tool", "Raise")
    hub.height.set("radius", 60.0)
    hub.strokes.begin(6, 9)
    try:
        assert not deliver(job) and overlays.symmetry() is None
        timer = timer_of(overlays, "symmetry")
        assert timer.isActive()
        timer.stop()
        timer.timeout.emit()
        assert jobs == [] and timer.isActive()        # waits for the stroke's end
    finally:
        hub.end_stroke()
    recompute(overlays, jobs, "symmetry")


def test_space_map_disables_both(make_window, app):
    window = make_window()
    window.show_document(object_map("space"))
    app.processEvents()
    hub = window.controllers
    hub.session_controller.set("mirror", "X")
    for key in KEYS:
        assert not hub.view.layer_applicability(key, slider=False).enabled
        hub.view.set(f"{key}_visible", True)
    assert hub.overlays.openness() is None and hub.overlays.symmetry() is None


def test_draw_order(monkeypatch, tmp_path):
    from tededit import footprints, slope_map
    from test_d3d_overlays import overlay_scene, CAMERA
    doc = mirror_map(tmp_path)
    heights = doc.heights.copy()
    heights[3, 3] += 50
    shown = {"slope": slope_map.compute(doc.heights, doc.passability),
             "openness": openness.compute(doc.passability, "hover", [], {}, None),
             "footprints": footprints.compute([(1, 7, 100.0, 100.0, 0.0, 0)], {7: (40., 40., -20., -20.)},
                                              (33, 33)),
             "symmetry": symmetry_check.compute(heights, doc.layers, [], "X")}
    from dataclasses import replace as _replace
    from tededit import checkpoints
    before = checkpoints.capture(doc)
    shown["checkpoint"] = checkpoints.compute_diff(before, _replace(before, heights=heights))  # M8 X8
    scene, _renderer, _ = overlay_scene(monkeypatch, model=doc.to_model())
    scene.set_slope(shown["slope"])
    scene.set_footprints(shown["footprints"])
    scene.set_tint("symmetry", shown["symmetry"])
    scene.set_tint("openness", shown["openness"])
    scene.set_tint("checkpoint", shown["checkpoint"])
    scene.sync(CAMERA, 800, 600)
    textures = {"slope": scene._slope[0], "footprints": scene._footprints[0],
                "openness": scene._tints["openness"][0], "symmetry": scene._tints["symmetry"][0],
                "checkpoint": scene._tints["checkpoint"][0]}
    order = {texture: key for key, texture in textures.items()}
    drawn = [order[draw[7]] for draw in scene.zone_draws if draw[7] in order]
    assert drawn == ["slope", "openness", "footprints", "symmetry", "checkpoint"]
    texture = scene._tints["openness"][0]
    scene.sync(CAMERA, 800, 600)
    assert scene._tints["openness"][0] == texture          # rebuilt only for a new result
    scene.set_tint("openness", None)
    scene.sync(CAMERA, 800, 600)
    assert scene._tints.get("openness") is None
    scene.clear()


def test_gl_view_draws_the_tints_in_order(app, monkeypatch, tmp_path):
    from tededit.ui.terrain3d import Terrain3DView
    doc = mirror_map(tmp_path)
    shown = openness.compute(doc.passability, "hover", [], {}, None)
    view = Terrain3DView()
    try:
        drawn = []
        monkeypatch.setattr(view, "_draw_tint", lambda prefix, overlay, mvp, alpha: drawn.append((prefix, overlay)))
        view.set_tint_overlay("openness", shown)
        view._draw_tints(None)
        assert drawn == [("_slope", None), ("_openness", shown), ("_footprint", None), ("_symmetry", None),
                         ("_checkpoint", None),           # M8 X8: the checkpoint differences
                         ("_autopaint", None)]            # M10 X10: the auto-paint preview on top
    finally:
        view.cleanup(); view.deleteLater(); app.processEvents()


def test_openness_class_persists_in_isolated_settings(make_window, app, tmp_path):
    window = make_window()
    window.show_document(mirror_map(tmp_path))
    assert window.controllers.view.set("openness_class", "hover")
    settings = window.settings
    assert settings.value("view/openness_class") == "hover"
    # The window's settings file is the test profile's, never the real registry.
    root = os.path.dirname(os.environ["LOCALAPPDATA"])
    assert os.path.normcase(os.path.abspath(settings.fileName())).startswith(os.path.normcase(os.path.abspath(root)))
    fresh = make_window()
    assert fresh.controllers.view.get("openness_class") == "hover"
    fresh.settings.setValue("view/openness_class", "walker")
    again = make_window()
    assert again.controllers.view.get("openness_class") == balance.DEFAULT_CLASS


def test_symmetry_recomputes_on_a_catalogue_change(shape_window, jobs):
    """Review I2: the match keys come from the catalogue's names: a result
    computed before names arrived is dropped, and a catalogue change
    recomputes the shown layer."""
    from tededit import kernel
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    old = turn_on(window, jobs, "symmetry")
    crc = kernel.import_kernel_module("crc").eaw_crc32
    provider = window.template_provider
    provider.names = {**provider.names, crc("PROP_A"): "PROP_A"}
    window._refresh_templates()                # the window's catalogue-changed path
    fresh = recompute(overlays, jobs, "symmetry")      # at idle
    assert not deliver(old) and overlays.symmetry() is None     # read before the names changed
    assert deliver(fresh) and overlays.symmetry() is not None


@pytest.mark.parametrize("key", KEYS)
def test_a_result_from_the_previous_game_is_dropped(shape_window, jobs, key):
    """the game generation is one of the request's
    inputs, so a delivery read under another game is dropped whatever the
    serial; a game switch clears the shown layer at once and recomputes at
    idle."""
    window = shape_window
    overlays = window.controllers.overlays
    old = turn_on(window, jobs, key)
    window._game_generation += 1             # another game, before any controller heard of it
    assert not deliver(old) and result_of(overlays, key) is None
    assert deliver(recompute_now(overlays, jobs, key)) and result_of(overlays, key) is not None
    pending = getattr(overlays, f"request_{key}")() and jobs.pop()
    window.set_game_folder(None)              # the window's game switch
    assert result_of(overlays, key) is None and window.view._tint_items.get(key) is None
    assert jobs == []                         # nothing read inside the switch
    assert not deliver(pending) and result_of(overlays, key) is None
    assert deliver(recompute(overlays, jobs, key)) and result_of(overlays, key) is not None


def recompute_now(overlays, jobs, key):
    getattr(overlays, f"request_{key}")()
    assert names(jobs) == [key]
    return jobs.pop()


def test_openness_recomputes_on_a_catalogue_change(shape_window, jobs):
    """Openness's obstacles come from the catalogue's
    footprints, so it follows a catalogue change as Symmetry does."""
    from tededit import kernel
    window = shape_window
    overlays = window.controllers.overlays
    old = turn_on(window, jobs, "openness")
    window._refresh_templates()                # an ordinary refresh: the same catalogue
    assert jobs == [] and not timer_of(overlays, "openness").isActive()
    crc = kernel.import_kernel_module("crc").eaw_crc32
    provider = window.template_provider
    provider.names = {**provider.names, crc("PROP_A"): "PROP_A"}
    window._refresh_templates()
    assert jobs == []                          # nothing read inside the catalogue's arrival
    fresh = recompute(overlays, jobs, "openness")
    assert not deliver(old) and overlays.openness() is None
    assert deliver(fresh) and overlays.openness() is not None


def _unreadable_objects(tmp_path, name):
    doc = mirror_map(tmp_path, name=name)
    doc.errors["objects"] = "chunk 0x1 overflows"
    return doc


@pytest.mark.parametrize("key", KEYS)
def test_unreadable_object_list_shows_unknown(shape_window, jobs, key, tmp_path):
    """with the object list unreadable the layer shows
    nothing (not an empty, confident result), says why, and is unavailable."""
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    assert deliver(turn_on(window, jobs, key)) and result_of(overlays, key) is not None
    reports = []
    overlays.status.connect(lambda level, text: reports.append((level, text)))
    window.show_document(_unreadable_objects(tmp_path, f"bad_{key}.ted"))
    assert jobs == [] and result_of(overlays, key) is None
    assert window.view._tint_items.get(key) is None and window.terrain_view._tint_overlays.get(key) is None
    state = hub.view.layer_applicability(key, slider=False)
    assert not state.enabled and "object list is unreadable" in state.reason
    assert reports and reports[-1][0] == "warning" and "object list is unreadable" in reports[-1][1]
    assert not getattr(overlays, f"request_{key}")() and jobs == []


def test_unreadable_bounds_show_openness_unknown(shape_window, jobs, monkeypatch):
    """Openness never reads an unreadable playable
    rectangle as "nothing outside"."""
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    assert deliver(turn_on(window, jobs, "openness")) and overlays.openness() is not None

    def unreadable(_self):
        raise ValueError("c:103 truncated")
    monkeypatch.setattr(type(window.document), "playable_bounds", unreadable)
    assert not overlays.request_openness() and jobs == [] and overlays.openness() is None
    state = hub.view.layer_applicability("openness", slider=False)
    assert not state.enabled and "playable bounds are unreadable" in state.reason
    window.flush_chrome()
    assert "playable bounds are unreadable" in window.statusBar().currentMessage()


def _fail(job):
    """The replacement computation failing (run_background hands the
    exception its operation raised to the delivery)."""
    _name, _operation, delivered = job
    return delivered(RuntimeError("compute failed"))


@pytest.mark.parametrize("change", ["class", "mirror", "tolerance"])
def test_a_shown_result_goes_when_its_inputs_change(shape_window, jobs, change):
    """a displayed result whose inputs changed (the
    Openness class, the mirror mode, a symmetry tolerance) is cleared at
    once, held or failing replacement alike; never shown for the new
    inputs."""
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    key = "openness" if change == "class" else "symmetry"
    assert deliver(turn_on(window, jobs, key)) and result_of(overlays, key) is not None
    assert window.view._tint_items.get(key) is not None
    if change == "class":
        assert hub.view.set("openness_class", "hover")
    elif change == "mirror":
        assert hub.session_controller.set("mirror", "Y")
    else:
        assert hub.gameplay.set("symmetry_height_tolerance", 9)
    assert names(jobs) == [key]                       # the replacement, held
    assert result_of(overlays, key) is None
    assert window.view._tint_items.get(key) is None and window.terrain_view._tint_overlays.get(key) is None
    assert not _fail(jobs.pop())                      # and failing
    assert result_of(overlays, key) is None and window.view._tint_items.get(key) is None


@pytest.mark.parametrize("key", KEYS)
def test_unreadable_frame_shows_unknown(shape_window, jobs, key, tmp_path):
    """the map's frame is an input of both layers."""
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    assert deliver(turn_on(window, jobs, key)) and result_of(overlays, key) is not None
    doc = mirror_map(tmp_path, name=f"frame_{key}.ted")
    doc.errors["frame"] = "malformed world dims"
    window.show_document(doc)
    assert jobs == [] and result_of(overlays, key) is None
    state = hub.view.layer_applicability(key, slider=False)
    assert not state.enabled and "frame" in state.reason


def test_unsupported_kind_shows_layers_unknown(make_window, app, tmp_path):
    """a map whose header kind is unsupported carries a
    frame error; both layers are unavailable, saying why."""
    from test_document_save import fx
    from tededit.document import MapDocument
    path = tmp_path / "kind99.ted"
    path.write_bytes(fx.land_map(kind=99, grid=fx.height_grid(16, 16), extra_terrain=fx.passability_chunk([1] * 256)))
    doc = MapDocument(path)
    assert doc.kind == "unknown" and "unsupported" in doc.errors.get("frame", "")
    window = make_window()
    window.show_document(doc)
    hub = window.controllers
    hub.session_controller.set("mirror", "X")
    for key in KEYS:
        state = hub.view.layer_applicability(key, slider=False)
        assert not state.enabled and "frame" in state.reason, (key, state.reason)


def import_runtime_objects_or_skip() -> ModuleType:
    """test_runtime_objects' catalogue helpers; that module needs optional local tooling, so the footprint tests skip there."""
    return pytest.importorskip("test_runtime_objects", reason="test_runtime_objects is not in this checkout")


@pytest.fixture
def land_map(tmp_path):
    """One Crate obstacle (test_runtime_objects' catalogue) mid-map."""
    from editing_helpers import fx
    crc = import_runtime_objects_or_skip().crc
    return make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16),
                             objects=(fx.modern_object_record(11, crc("Crate"), (320, 320, 0), (0, 0, 0)),))


@pytest.mark.parametrize("failure", ["none", "missing model", "malformed model", "worker"])
def test_a_footprint_that_failed_counts_as_unresolved(shape_window, land_map, jobs, monkeypatch, tmp_path, failure):
    """an obstacle
    whose model cannot be read, or a whole footprint worker that failed, is
    an unresolved type with the note, not a confidently empty footprint;
    the document keeps the failed state, so a Cell Snap placement over it
    refuses rather than taking it as empty."""
    from test_d3d_sky import FakeGameData
    runtime_objects = import_runtime_objects_or_skip()
    catalogue, crc, game = runtime_objects.catalogue, runtime_objects.crc, runtime_objects.game
    window = shape_window
    xml, _names = catalogue()
    files = dict(game().files)
    if failure == "missing model":
        del files["DATA/ART/MODELS/W_LAMP.ALO"]
    elif failure == "malformed model":
        files["DATA/ART/MODELS/W_LAMP.ALO"] = files["DATA/ART/MODELS/W_LAMP.ALO"][:-3]
    data = FakeGameData(files)
    data.root = tmp_path
    monkeypatch.setattr("tededit.gamedata.GameData", lambda root, **kw: data)
    monkeypatch.setattr(window, "game_data", data)
    monkeypatch.setattr(window.template_provider, "xml", xml)
    tasks = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation, **kw: tasks.append((key, operation)))
    job = turn_on(window, jobs, "openness")
    assert deliver(job) and window.controllers.overlays.openness().unresolved == 1   # still resolving
    key, operation = next(task for task in tasks if task[0][0] == "footprints")
    window._task_finished(key, RuntimeError("archive unreadable") if failure == "worker" else operation())
    assert names(jobs) == ["openness"]
    assert deliver(jobs.pop())
    shown = window.controllers.overlays.openness()
    if failure == "none":
        assert shown.unresolved == 0 and "still resolving" not in shown.summary
        assert window.document.obstacle_footprint(crc("Crate")) == (20., 40., -10., -20.)
    else:
        assert shown.unresolved == 1, shown.summary
        assert "1 types still resolving or unreadable" in shown.summary
        state = window.document.obstacle_footprint(crc("Crate"))
        assert placement_tools.is_unresolved(state) and state.type_name.upper() == "CRATE"
        before = window.document.preview_bytes, window.document.history.labels
        with pytest.raises(kernel.WriteRefusal, match="(?i)crate"):
            window.document.placement_positions([(330.0, 320.0)], cell_snap=True, type_crc=crc("Crate"))
        assert (window.document.preview_bytes, window.document.history.labels) == before


@pytest.mark.parametrize("failure", ["compute", "worker"])
@pytest.mark.parametrize("key", KEYS)
def test_a_failed_replacement_after_an_edit_clears_the_tint(shape_window, jobs, monkeypatch, key, failure):
    """a map edit keeps the shown result until its
    replacement arrives; when that replacement fails, the old
    result goes, in 2D and 3D, with the reason, rather than stay shown
    over a map it no longer describes."""
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    found = []
    overlays.status.connect(lambda level, text: found.append((level, text)))
    assert deliver(turn_on(window, jobs, key)) and result_of(overlays, key) is not None
    edit_for(window, key)
    replacement = recompute(overlays, jobs, key)
    # Until the replacement lands the old result stays.
    assert result_of(overlays, key) is not None and window.view._tint_items.get(key) is not None
    if failure == "compute":
        module = openness if key == "openness" else symmetry_check
        monkeypatch.setattr(module, "compute", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("compute failed")))
        assert not deliver(replacement)
    else:
        assert not _fail(replacement)
    assert result_of(overlays, key) is None
    assert window.view._tint_items.get(key) is None and window.terrain_view._tint_overlays.get(key) is None
    assert any(level == "error" and "compute failed" in text for level, text in found)


@pytest.mark.parametrize("key", KEYS)
def test_an_older_requests_worker_failure_is_stale(shape_window, jobs, key):
    """a failure is judged by its request's identity as
    a result is. Request A, then B; B's result is shown; A's worker failure
    arriving last leaves B's tint, reports nothing and schedules nothing."""
    window = shape_window
    hub = window.controllers
    overlays = hub.overlays
    found = []
    overlays.status.connect(lambda level, text: found.append((level, text)))
    first = turn_on(window, jobs, key)
    assert (overlays.request_openness if key == "openness" else overlays.request_symmetry)()
    second = jobs.pop()
    assert deliver(second)
    shown = result_of(overlays, key)
    assert shown is not None and window.view._tint_items.get(key) is not None
    found.clear()
    assert not _fail(first)
    assert result_of(overlays, key) is shown and window.view._tint_items.get(key) is not None
    assert not [entry for entry in found if entry[0] in ("error", "warning")]
    assert not timer_of(overlays, key).isActive() and not jobs


@pytest.mark.parametrize("failure", ["none", "worker"])
def test_every_footprint_delivery_moves_the_revision(shape_window, land_map, jobs, monkeypatch, tmp_path, failure):
    """each footprint delivery, success or failure,
    moves the document's footprint revision and tells the tools, whose
    preview caches are read again; the edits read the current state."""
    from test_d3d_sky import FakeGameData
    runtime_objects = import_runtime_objects_or_skip()
    catalogue, crc, game = runtime_objects.catalogue, runtime_objects.crc, runtime_objects.game
    window = shape_window
    xml, _names = catalogue()
    data = FakeGameData(dict(game().files))
    data.root = tmp_path
    monkeypatch.setattr("tededit.gamedata.GameData", lambda root, **kw: data)
    monkeypatch.setattr(window, "game_data", data)
    monkeypatch.setattr(window.template_provider, "xml", xml)
    tasks, told = [], []
    monkeypatch.setattr(window, "_start_task", lambda key, operation, **kw: tasks.append((key, operation)))
    objects = window.controllers.objects
    monkeypatch.setattr(objects, "footprints_changed", lambda: told.append(True))
    assert deliver(turn_on(window, jobs, "openness"))
    key, operation = next(task for task in tasks if task[0][0] == "footprints")
    before = window.document.footprint_revision()
    window._task_finished(key, RuntimeError("archive unreadable") if failure == "worker" else operation())
    assert window.document.footprint_revision() != before and told == [True]
    if failure == "worker":
        with pytest.raises(kernel.WriteRefusal, match="(?i)crate"):
            window.document.known_footprint(crc("Crate"))
    else:
        assert window.document.known_footprint(crc("Crate")) == (20., 40., -10., -20.)
