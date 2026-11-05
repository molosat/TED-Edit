"""Drawing the generator previews (Phase 8 X10, M10 Decision 8) in both
shells and both 3D renderers: the 2D tint images, the auto-paint tint in the
Direct3D overlay scene and the GL view, and the erosion surface as the
predicted-surface x-ray in both. The meshes are built on the worker and
uploaded once per preview; every end of a preview removes every drawing.

The Direct3D view keeps its real state and setters (TerrainPickingD3DView);
its overlay scene is the real OverlayScene over test_d3d_overlays' fake
renderer, synced through the view's own ``_sync_overlays``. The GL view is
CpuGL (no context); its draws run under test_terrain3d_editing's GLRecorder."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import dataclasses
import threading
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest

from tededit import erosion, symmetry_check, tint_drape
from tededit.controllers.base import Prompts
from tededit.d3d import overlay_scene as scene_module
from tededit.d3d import overlays
from tededit.d3d.camera import EditorCamera
from tededit.paint_rules import PaintRule
from tededit.ui.map_view import TINT_LAYERS
from editing_helpers import TerrainPickingD3DView, app, fake_3d, fake_provider, make_window, object_map  # noqa: F401
from generator_helpers import Jobs, generator_map, jobs
from test_ui_d3d_wiring import CpuGL
from test_ui_interface_switch import switch
from test_ui_shaping import shell  # noqa: F401

KINDS = ("erosion", "autopaint")
THERMAL = dataclasses.replace(erosion.default_for(erosion.THERMAL), talus=20.0, iterations=12)
RULES = (PaintRule("rock", slope_min=20.0), PaintRule("sand", height_max=0.0))
CAMERA = EditorCamera((320, 320, 0), 80, 0, 900)
PLATEAU = ((200.0, 200.0), (440.0, 200.0), (440.0, 440.0))


@pytest.fixture(params=("d3d", "gl"))
def renderer(request):
    return request.param


@pytest.fixture
def rig(make_window, app, shell, renderer, monkeypatch, tmp_path):
    from tededit.ui import d3d_view, main_window
    from test_d3d_view_lifecycle import FakeRenderer
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView if renderer == "d3d" else CpuGL)
    window = make_window()
    window.controllers.prompts = Prompts()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    doc = generator_map(tmp_path)
    window.show_document(doc)
    window.view_host.show_workspace("3d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    assert window.terrain_view is not None, window.renderer_failure
    window.terrain_view.camera = CAMERA
    hub = window.controllers
    rig = SimpleNamespace(window=window, doc=doc, hub=hub, gen=hub.generators, app=app, shell=shell,
                          renderer=renderer, jobs=jobs(window, monkeypatch), scene=None, fake=None)
    assert rig.gen.set_erosion_params(THERMAL) and rig.gen.set_paint_rules(RULES)
    if renderer == "d3d":
        rig.scene, rig.fake = d3d_scene(window.terrain_view, window.model, monkeypatch)
    yield rig
    window._retire_terrain_input()
    if window.terrain_view is not None:
        window.terrain_view.cleanup()


class TerrainStub:
    """The terrain scene's slot: its lighting (which the overlay sync reads);
    every other call does nothing."""

    def __init__(self, lighting):
        self.lighting, self.failures, self.draws = lighting, [], []

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def d3d_scene(view, model, monkeypatch):
    """The real OverlayScene on the fake renderer, in the view's scene slot."""
    from test_d3d_overlays import overlay_scene
    scene, fake, _ = overlay_scene(monkeypatch, model=model)
    monkeypatch.setattr(view, "_overlays", scene)
    monkeypatch.setattr(view, "_scene", TerrainStub(scene.lighting))
    return scene, fake


def view3d(rig):
    return rig.window.terrain_view


def d3d_frame(rig):
    """One Direct3D frame's overlay work, through the view's own sync."""
    assert view3d(rig)._sync_overlays(CAMERA, (800, 600)) == []


def gl_frame(rig, monkeypatch, frames=1):
    """``frames`` whole GL frames (the view's ``_draw_gl``), the GL calls
    recorded in order."""
    from tededit.ui import terrain3d
    from test_terrain3d_editing import GLRecorder
    view = view3d(rig)
    recorder = GLRecorder()
    with monkeypatch.context() as patch:
        patch.setattr(terrain3d, "GL", recorder)
        patch.setattr(view, "_attributes", lambda sizes: None)
        patch.setattr(view, "_program", 3)
        patch.setattr(view, "_marker_program", 3)
        for _ in range(frames):
            view._draw_gl(view._mvp(), capture=False)
    return recorder.calls


def frame(rig, monkeypatch, frames=1):
    for _ in range(frames):
        if rig.renderer == "d3d":
            d3d_frame(rig)
    return gl_frame(rig, monkeypatch, frames) if rig.renderer == "gl" else None


def show(rig, kind, *, worker=False):
    """Preview on and its job delivered (its operation on a real thread
    when ``worker``): the preview shown."""
    assert rig.gen.set_preview(kind, True)
    name, operation, deliver = rig.jobs.take(kind)
    if worker:
        results = []
        thread = threading.Thread(target=lambda: results.append(operation()), daemon=True)
        thread.start()
        thread.join(60.0)
        assert results, "the job did not finish"
        assert Jobs.deliver((name, operation, deliver), results[0])
    else:
        assert Jobs.deliver((name, operation, deliver))
    preview = rig.gen.preview(kind)
    assert preview is not None and preview.changed > 0
    assert not preview.tint.empty if kind == "autopaint" else len(preview.indices)
    return preview


def gl_draws(calls, count):
    return [args for name, args in calls if name == "glDrawElements" and args[1] == count]


def gl_uploads(calls, preview):
    """The glBufferData calls that uploaded ``preview``'s rows or indices
    (the erosion surface), or the glTexImage2D of its blocks (a tint)."""
    from tededit.ui.terrain3d import gl_quad_indices, rgb_rows
    if hasattr(preview, "tint"):
        from OpenGL import GL
        return [args for name, args in calls if name == "glTexImage2D" and args[2] == GL.GL_RGBA8
                and args[3:5] == preview.tint.rgba.shape[1::-1]]
    sizes = {rgb_rows(preview.vertices).nbytes, gl_quad_indices(preview.indices).nbytes}
    return [args for name, args in calls if name == "glBufferData" and args[1] in sizes]


def gl_tint_drawn(calls):
    """Whether a frame drew a tint (its program's block size set): a tint
    over every row draws as many indices as the terrain."""
    return any(name == "glUniform1f" and args[0] == "block_cells" for name, args in calls)


def gl_count(preview):
    """The indices the GL view draws for ``preview``: the erosion surface's
    own, or a tint's rows of the terrain's (tint_drape)."""
    from tededit.ui.terrain3d import gl_quad_indices
    if hasattr(preview, "tint"):
        first, stop = preview.tint.span()
        return 6 * (stop - first) * (preview.tint.shape[1] - 1)
    return len(gl_quad_indices(preview.indices))


def same_mesh(fake, mesh, preview):
    vertices, _fvf, indices = uploads(fake)[mesh]
    return (vertices.tobytes() == np.ascontiguousarray(preview.vertices, np.float32).tobytes()
            and np.array_equal(indices, preview.indices))


def uploads(fake):
    """The meshes the fake renderer was given (none before the first)."""
    return getattr(fake, "prim_meshes", {})


def tint_item(rig, key):
    return rig.window.view._tint_items.get(key)


# --- drawing ------------------------------------------------------------------------------

def test_erosion_drawn_in_2d_and_3d(rig, monkeypatch):
    preview = show(rig, "erosion")
    assert TINT_LAYERS["erosion"] == (0.64, 0.6)
    item = tint_item(rig, "erosion")
    assert item is not None and (item.zValue(), item.opacity()) == TINT_LAYERS["erosion"]
    assert rig.window.view._tint_images["erosion"] is rig.gen.image("erosion")
    assert view3d(rig)._generator_surface is preview
    if rig.renderer == "d3d":
        scene, fake = rig.scene, rig.fake
        d3d_frame(rig)
        mesh, triangles = scene._generator
        assert [m for m in uploads(fake) if same_mesh(fake, m, preview)] == [mesh]     # uploaded once
        assert triangles == len(preview.indices) // 3
        before = len(uploads(fake))
        d3d_frame(rig)                                  # a second frame uploads nothing
        assert len(uploads(fake)) == before and scene._generator[0] == mesh
        draws = scene.zone_draws
        assert draws[-1][1] == mesh and draws[-1][6] == scene_module.PRESET_SHAPE_XRAY_AFTER
        assert draws[-1][3] == triangles
    else:
        calls = frame(rig, monkeypatch)
        count = gl_count(preview)
        view = view3d(rig)
        assert view._generator_count == count and view._generator_for is preview
        assert len(gl_draws(calls, count)) == 1
        assert len(gl_uploads(calls, preview)) == 2     # its vertices and its indices
        second = frame(rig, monkeypatch)
        assert len(gl_draws(second, count)) == 1 and gl_uploads(second, preview) == []   # not again
        draw = next(i for i, (name, args) in enumerate(calls) if name == "glDrawElements" and args[1] == count)
        depth = [name for name, args in calls[:draw] if name in ("glEnable", "glDisable")
                 and args[0] == 0x0B71]                 # GL_DEPTH_TEST
        assert depth[-1] == "glDisable"                 # an x-ray, as the shape surface
        opacity = [args[1] for name, args in calls[:draw] if name == "glUniform1f" and args[0] == "opacity"]
        assert opacity[-1] == pytest.approx(overlays.SHAPE_SURFACE_ALPHA)


def test_autopaint_drawn_as_a_tint(rig, monkeypatch):
    preview = show(rig, "autopaint")
    assert TINT_LAYERS["autopaint"] == (0.65, 0.6)
    item = tint_item(rig, "autopaint")
    assert item is not None and (item.zValue(), item.opacity()) == TINT_LAYERS["autopaint"]
    assert view3d(rig)._tint_overlays.get("autopaint") is preview
    assert view3d(rig)._generator_surface is None and tint_item(rig, "erosion") is None
    if rig.renderer == "d3d":
        scene, fake = rig.scene, rig.fake
        assert "autopaint" in scene_module.TINT_KEYS and scene_module.TINT_KEYS[-1] == "autopaint"
        assert scene_module.TINT_LABELS["autopaint"] == "Auto-paint preview"
        d3d_frame(rig)
        texture, first, stop = scene._tints["autopaint"]
        assert (first, stop) == preview.tint.span()
        before = len(uploads(fake))
        d3d_frame(rig)
        assert len(uploads(fake)) == before and scene._tints["autopaint"][0] == texture
        assert scene._generator is None
    else:
        calls = frame(rig, monkeypatch, frames=2)
        count = gl_count(preview)
        view = view3d(rig)
        assert view._autopaint_count == count and view._autopaint_for is preview
        blocks = [args for name, args in calls if name == "glUniform1f" and args[0] == "block_cells"]
        assert len(blocks) == 2 and len(gl_uploads(calls, preview)) == 1   # drawn twice, sent once
        opacity = [args[1] for name, args in calls if name == "glUniform1f" and args[0] == "opacity"]
        assert pytest.approx(symmetry_check.MESH_ALPHA) in opacity


def test_draw_order_in_the_d3d_scene(monkeypatch, tmp_path):
    """The auto-paint tint after the checkpoint differences, the erosion
    surface in the x-ray slot after the shape surface; each mesh is freed
    when its source goes and on clear (a device release)."""
    from test_d3d_overlays import overlay_scene
    from test_terrain3d_editing import shape_preview_overlays
    from tededit import checkpoints, generators
    from tededit.controllers.generators import _run
    from tededit.progress import Progress
    from test_generators import job_inputs
    doc = generator_map(tmp_path)
    scene, fake, _ = overlay_scene(monkeypatch, model=doc.to_model())
    heights = doc.heights.copy()
    heights[3, 3] += 500
    before = checkpoints.capture(doc)
    checkpoint = checkpoints.compute_diff(before, dataclasses.replace(before, heights=heights))
    snapshot = generators.take_snapshot(doc, frozenset())
    shown = {}
    for kind, job, params in (("erosion", generators.erosion_job, THERMAL),
                              ("autopaint", generators.paint_job, (RULES, 1))):
        shown[kind], _image = _run(job, snapshot, job_inputs(doc, kind, params), Progress(100))
    scene.set_tint("checkpoint", checkpoint)
    scene.set_tint("autopaint", shown["autopaint"])
    scene.set_feature_overlays(shape_preview_overlays(doc.heights))
    scene.set_generator_surface(shown["erosion"])
    scene.sync(CAMERA, 800, 600)
    meshes = {"shape": scene._shape_surface[0], "erosion": scene._generator[0]}
    textures = {scene._tints["checkpoint"][0]: "checkpoint", scene._tints["autopaint"][0]: "autopaint"}
    order = {mesh: key for key, mesh in meshes.items()}
    tinted = scene_module.PRESET_TINT
    draws = [(textures[draw[7]] if draw[5] == tinted else order[draw[1]], draw[6])
             for draw in scene.zone_draws if draw[1] in order or draw[5] == tinted]
    xray, tint = scene_module.PRESET_SHAPE_XRAY_AFTER, scene_module.PRESET_TINT_AFTER
    assert draws == [("checkpoint", tint), ("autopaint", tint), ("shape", xray), ("erosion", xray)]
    autopaint = scene._tints["autopaint"][0]
    scene.set_generator_surface(None)
    scene.set_tint("autopaint", None)
    scene.sync(CAMERA, 800, 600)
    assert scene._generator is None and scene._tints.get("autopaint") is None
    assert ("mesh", meshes["erosion"]) in fake.released and ("texture", autopaint) in fake.released
    scene.set_generator_surface(shown["erosion"])
    scene.sync(CAMERA, 800, 600)
    mesh = scene._generator[0]
    scene.clear()                                       # the device's resources released
    assert ("mesh", mesh) in fake.released and scene._generator is None
    scene.sync(CAMERA, 800, 600)                        # rebuilt from the same preview afterwards
    assert scene._generator is not None and same_mesh(fake, scene._generator[0], shown["erosion"])


def test_gl_cleanup_frees_the_generator_buffers(app, monkeypatch):
    from tededit.ui import terrain3d
    from test_terrain3d_editing import GLRecorder
    view = CpuGL()
    try:
        recorder = GLRecorder()
        with monkeypatch.context() as patch:
            patch.setattr(terrain3d, "GL", recorder)
            view._generator_vao, view._generator_vbo, view._generator_ebo = 41, 42, 43
            view._autopaint_tex, view._autopaint_count, view._autopaint_for = 51, 12, object()
            view._delete_mesh()                         # new heights: the tint's texture stays
            assert view._autopaint_tex == 51
            view._release_resources()
        buffers = [n for name, args in recorder.calls if name == "glDeleteBuffers" for n in args[1]]
        arrays = [n for name, args in recorder.calls if name == "glDeleteVertexArrays" for n in args[1]]
        textures = [n for name, args in recorder.calls if name == "glDeleteTextures" for n in args[0]]
        assert {42, 43} <= set(buffers) and 41 in arrays and 51 in textures
        assert view._generator_vao == view._generator_count == view._autopaint_tex == 0
        assert view._generator_for is None and view._autopaint_for is None
    finally:
        view.cleanup(); view.deleteLater(); app.processEvents()


def test_gl_tint_none_forgets_the_upload(app):
    """Final review (Minor 7): removing the auto-paint tint forgets the
    overlay it was uploaded from (whole-map arrays) and its count; the
    texture stays for the next one."""
    view = CpuGL()
    try:
        overlay = SimpleNamespace(tint=tint_drape.empty_tint((33, 33)))
        view.set_tint_overlay("autopaint", overlay)
        view._autopaint_tex, view._autopaint_count, view._autopaint_for = 51, 12, overlay   # as a draw uploads
        view.set_tint_overlay("autopaint", None)
        assert view._tint_overlays.get("autopaint") is None
        assert view._autopaint_for is None and view._autopaint_count == 0 and view._autopaint_tex == 51
    finally:
        view.cleanup(); view.deleteLater(); app.processEvents()


# --- ends ----------------------------------------------------------------------------------

def esc_2d(rig):
    rig.window.view_host.show_workspace("2d")
    rig.app.processEvents()
    QTest.keyClick(rig.window.view.viewport(), Qt.Key_Escape)


def esc_3d(rig):
    rig.window.view_host.show_workspace("3d")
    rig.app.processEvents()
    view = view3d(rig)
    view.setFocus(Qt.MouseFocusReason)                  # as the click that put the pointer there
    rig.app.processEvents()
    assert view.hasFocus()
    QTest.keyClick(view, Qt.Key_Escape)


def generator_windows(rig):
    """Both windows, opened through their Tools menu actions."""
    from tededit.ui.generator_windows import WINDOWS
    found = []
    for kind in KINDS:
        rig.window._update_actions()
        rig.window.command_actions[f"generators.{kind}"].trigger()
        rig.app.processEvents()
        window = rig.window._generator_windows[kind]
        assert isinstance(window, WINDOWS[kind]) and window.isVisible()
        found.append(window)
    return found


def esc_in_the_windows(rig):
    for window in generator_windows(rig):
        QTest.keyClick(window, Qt.Key_Escape)


def close_buttons(rig):
    for window in generator_windows(rig):
        QTest.mouseClick(window.close_button, Qt.LeftButton)


def title_bars(rig):
    for window in generator_windows(rig):
        window.close()


ENDS = {"Esc in the 2D view": esc_2d, "Esc in the 3D view": esc_3d, "Esc in the windows": esc_in_the_windows,
        "the windows' Close buttons": close_buttons, "the windows' title bars": title_bars}
VIEW_ESC = ("Esc in the 2D view", "Esc in the 3D view")


@pytest.mark.parametrize("end", list(ENDS))
def test_clear_removes_every_drawing(rig, monkeypatch, end):
    """Review Focus 5: each end leaves no 2D tint item, no 3D tint or
    surface, and frees the Direct3D meshes. Esc in a view is consumed by
    the preview: a pending Plateau polygon stays until the next Esc. Closing
    the windows (Esc in them, Close, the title bar) ends their previews
    through ``done()`` and ``release()`` and keeps the polygon."""
    hub = rig.hub
    assert hub.session_controller.set("tool", "Plateau")
    for x, y in PLATEAU:
        assert hub.shape.add_point(x, y)
    windows = generator_windows(rig) if end not in VIEW_ESC else ()
    shown = {kind: show(rig, kind) for kind in KINDS}
    calls = frame(rig, monkeypatch)
    meshes = texture = ()
    if rig.renderer == "d3d":
        meshes, texture = (rig.scene._generator[0],), rig.scene._tints["autopaint"][0]
    else:
        assert gl_draws(calls, gl_count(shown["erosion"])) and gl_draws(calls, gl_count(shown["autopaint"]))
    ENDS[end](rig)
    for kind in KINDS:
        assert rig.gen.preview(kind) is None and not rig.gen.preview_on(kind)
        assert tint_item(rig, kind) is None and kind not in rig.window.view._tint_images
    view = view3d(rig)
    assert view._generator_surface is None and view._tint_overlays.get("autopaint") is None
    calls = frame(rig, monkeypatch)
    if rig.renderer == "d3d":
        assert rig.scene._generator is None and rig.scene._tints.get("autopaint") is None
        assert ("mesh", meshes[0]) in rig.fake.released and ("texture", texture) in rig.fake.released
        assert not any(draw[1] in meshes or draw[7] == texture for draw in rig.scene.zone_draws)
    else:
        assert view._generator_count == 0 and view._generator_for is None
        assert not gl_draws(calls, gl_count(shown["erosion"])) and not gl_tint_drawn(calls)
    assert hub.shape.pending()                          # the Esc or the close ended the previews only
    if end in VIEW_ESC:
        (esc_2d if end == "Esc in the 2D view" else esc_3d)(rig)
        assert not hub.shape.pending()                  # the next Esc reaches the Plateau
    else:
        assert not any(window.isVisible() for window in windows) and rig.window._generator_windows == {}


def test_no_mesh_built_on_the_gui_thread(rig, monkeypatch):
    gui = threading.current_thread()
    counts = {"gui": 0, "worker": 0}

    def counted(real):
        def build(*args, **kwargs):
            counts["gui" if threading.current_thread() is gui else "worker"] += 1
            return real(*args, **kwargs)
        return build
    monkeypatch.setattr(overlays, "shape_surface_mesh", counted(overlays.shape_surface_mesh))
    monkeypatch.setattr(symmetry_check, "symmetry_tint", counted(symmetry_check.symmetry_tint))
    for kind in KINDS:
        show(rig, kind, worker=True)
    assert counts["worker"] >= 2
    frame(rig, monkeypatch, frames=10)
    rig.window.view_host.show_workspace("2d")
    rig.app.processEvents()
    assert counts["gui"] == 0


@pytest.mark.parametrize("tool", ["Plateau", "Place"])
def test_esc_unchanged_without_a_preview(make_window, app, monkeypatch, tmp_path, tool):
    """With no preview shown, Esc in the 2D view asks the generators first
    (nothing to end) and then does what it always did: it cancels the
    pending Plateau polygon, or drops the Place ghost."""
    window = make_window()
    if tool == "Plateau":
        window.show_document(generator_map(tmp_path))
    else:
        doc = object_map()
        window.show_document(doc)
        window.template_provider = fake_provider(doc)
    window.view_host.show_workspace("2d")
    app.processEvents()
    hub, view = window.controllers, window.view
    asked = []
    real = hub.generators.escape

    def escape():
        asked.append(real())
        return asked[-1]
    monkeypatch.setattr(hub.generators, "escape", escape)
    if tool == "Plateau":
        assert hub.session_controller.set("tool", "Plateau")
        for x, y in PLATEAU:
            assert hub.shape.add_point(x, y)
        assert hub.shape.pending()
    else:
        hub.objects.set("placement_type", hub.objects.provider.choices()[0])
        assert hub.session_controller.set("tool", "Select")
        hub.objects.set("mode", "Place")
        view.fit()
        app.processEvents()
        pos = QPointF(view.mapFromScene(view.grid_to_scene(300 / 20, 300 / 20)))
        QTest.mouseMove(view.viewport(), pos.toPoint())     # the pointer enters the map first, as a user's does
        view.viewport().event(QMouseEvent(QMouseEvent.Type.MouseMove, pos, pos, Qt.NoButton, Qt.NoButton,
                                          Qt.NoModifier))
        assert view._object_overlays.ghost is not None
    QTest.keyClick(view.viewport(), Qt.Key_Escape)
    assert asked == [False]
    if tool == "Plateau":
        assert not hub.shape.pending()
    else:
        assert view._object_overlays.ghost is None


def test_theme_switch_keeps_the_preview(rig, monkeypatch):
    """Review Focus 5: a theme switch keeps both previews and both drawings
    (nothing is rebuilt)."""
    shown = {kind: show(rig, kind) for kind in KINDS}
    frame(rig, monkeypatch)
    items = {kind: tint_item(rig, kind) for kind in KINDS}
    meshes = (rig.scene._generator[0], rig.scene._tints["autopaint"][0]) if rig.renderer == "d3d" else ()
    session = rig.hub.session_controller
    for theme in ("light" if session.get("theme") != "light" else "dark", session.get("theme")):
        assert session.set("theme", theme)
        rig.app.processEvents()
        for kind in KINDS:
            assert rig.gen.preview(kind) is shown[kind] and rig.gen.preview_on(kind)
            assert tint_item(rig, kind) is items[kind] and items[kind].scene() is rig.window.view.scene()
        view = view3d(rig)
        assert view._generator_surface is shown["erosion"] and view._tint_overlays["autopaint"] is shown["autopaint"]
        calls = frame(rig, monkeypatch)
        if rig.renderer == "d3d":
            assert (rig.scene._generator[0], rig.scene._tints["autopaint"][0]) == meshes
        else:
            assert gl_draws(calls, gl_count(shown["erosion"])) and gl_draws(calls, gl_count(shown["autopaint"]))
            assert not any(gl_uploads(calls, preview) for preview in shown.values())


@pytest.mark.parametrize("case", ["lasso open", "job running"])
def test_esc_with_preview_on_and_nothing_shown(make_window, app, monkeypatch, tmp_path, case):
    """Final review (controller ruling): with Preview on but nothing shown,
    Esc in the 2D view is not consumed by the generators: it ends the lasso,
    or cancels the pending Plateau, as before, and Preview stays on."""
    window = make_window()
    recorded = jobs(window, monkeypatch)
    window.show_document(generator_map(tmp_path))
    window.view_host.show_workspace("2d")
    app.processEvents()
    hub, view = window.controllers, window.view
    gen = hub.generators
    assert gen.set_erosion_params(THERMAL)
    assert hub.session_controller.set("tool", "Plateau")
    if case == "lasso open":
        assert hub.shape.begin_lasso(200.0, 200.0)
        hub.shape.extend_lasso(400.0, 200.0)
        assert gen.set_preview("erosion", True)         # the debounce waits for the lasso's end
        assert gen._timers["erosion"].isActive() and recorded.names() == []
    else:
        for x, y in PLATEAU:
            assert hub.shape.add_point(x, y)
        assert gen.set_preview("erosion", True)
        assert recorded.names() == ["generators.erosion"] and gen.state("erosion") == "running"
    assert hub.shape.pending() and gen.preview("erosion") is None
    QTest.keyClick(view.viewport(), Qt.Key_Escape)
    assert not hub.shape.pending() and not hub.shape.lasso
    assert gen.preview_on("erosion")
    if case == "job running":
        assert Jobs.deliver(recorded.take("erosion")) and gen.preview("erosion") is not None
