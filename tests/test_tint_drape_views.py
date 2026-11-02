"""The analysis tints in both 3D views (tint_drape): the Direct3D scene's
one drape over the heights it draws, the OpenGL view's draw on its own
terrain buffers; a new tint uploads a texture and no geometry."""

import ctypes
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import balance, openness, reference_image, slope_map, terrain_surface, tint_drape
from tededit.d3d import overlay_scene as scene_module
from tededit.d3d import overlays as ov
from test_ui_smoke import app, synthetic_model  # noqa: F401

SIDE = 260                       # 259^2 cells: over tint_drape.QUADS, 2 x 2 blocks


def world(seed):
    return np.random.default_rng(seed).normal(0, 40, (SIDE, SIDE)).astype(np.float32)


def model_of(heights):
    rows, cols = heights.shape
    return replace(synthetic_model(), width=cols, height=rows, heights=heights, layers=np.ones(heights.shape, np.uint8),
                   light=None, passability=np.ones(heights.shape, np.uint16))


def tints(heights):
    """The slope heat map, and Openness crossable only in rows 100 to 139."""
    raw = np.rint(heights / 0.05).astype(np.int16)
    passability = np.full(raw.shape, 0xFFFF, np.uint16)
    passability[100:140] = sorted(balance.passable_codes("ground-vehicle"))[0]
    return slope_map.compute(raw, None), openness.compute(passability, "ground-vehicle", [], {}, None)


def drawn_triangles(scene, renderer, draws):
    """The global vertex indices and drape rows of ``draws``: each band's
    local triangles, at its first row."""
    bands = {mesh: first for mesh, first, _ in scene._drape[2]}
    out, rows = [], []
    for draw in draws:
        vertices, _, indices = renderer.prim_meshes[draw[1]]
        out.append(indices[draw[2]:draw[2] + 3 * draw[3]].astype(np.int64) + bands[draw[1]] * SIDE)
    for mesh, first, last in scene._drape[2]:
        rows.append(renderer.prim_meshes[mesh][0])
    return np.concatenate(out), rows


def test_d3d_scene_draws_every_tint_on_one_drape(monkeypatch):
    from test_d3d_overlays import CAMERA, overlay_scene
    heights = world(1)
    scene, renderer, _ = overlay_scene(monkeypatch, model=model_of(heights))
    slope, open_map = tints(heights)
    scene.set_slope(slope)
    scene.set_tint("openness", open_map)
    scene.sync(CAMERA, 800, 600)
    assert not scene.failures
    bands = scene._drape[2]
    assert [(first, last) for _, first, last in bands] == tint_drape.bands(heights.shape)
    assert [last - first for _, first, last in bands] == [tint_drape.BAND] * 8 + [3]
    # The drape: every height sample raised by LIFT, each band split along the chunks' diagonal.
    full = tint_drape.drape(heights)
    for mesh, first, last in bands:
        vertices, _, indices = renderer.prim_meshes[mesh]
        np.testing.assert_array_equal(vertices.view(np.float32).reshape(-1, 6), full[first * SIDE:(last + 1) * SIDE])
        np.testing.assert_array_equal(indices, terrain_surface.D3D.triangles(tint_drape.quads((last - first + 1, SIDE))))
    np.testing.assert_array_equal(full[:, 2], heights.reshape(-1) + np.float32(tint_drape.LIFT))
    draws = [d for d in scene.zone_draws if d[5] == scene_module.PRESET_TINT]
    assert {d[6] for d in draws} == {scene_module.PRESET_TINT_AFTER}
    whole = terrain_surface.D3D.triangles(tint_drape.quads(heights.shape))
    for result, texture in ((slope, scene._slope[0]), (open_map, scene._tints["openness"][0])):
        first, stop = result.tint.span()
        mine = [d for d in draws if d[7] == texture]
        drawn, _ = drawn_triangles(scene, renderer, mine)
        # Exactly the chunks' triangles of the tint's rows, nothing else.
        np.testing.assert_array_equal(drawn, whole[6 * first * (SIDE - 1):6 * stop * (SIDE - 1)])
        assert renderer.texture_data[texture] == reference_image.tga_bytes(tint_drape.canvas(result.tint))
    assert [d[7] for d in draws] == sorted((d[7] for d in draws), key=[scene._slope[0],
                                                                      scene._tints["openness"][0]].index)
    assert 0 < open_map.tint.span()[0] and len([d for d in draws if d[7] == scene._tints["openness"][0]]) < 9
    meshes, textures = len(renderer.prim_meshes), len(renderer.texture_data)
    scene.sync(CAMERA, 800, 600)
    assert (len(renderer.prim_meshes), len(renderer.texture_data)) == (meshes, textures)   # nothing per frame
    # A new result: a texture, no geometry; the old texture is freed.
    old = scene._slope[0]
    scene.set_slope(slope_map.compute(np.rint(heights / 0.05).astype(np.int16), None))
    scene.sync(CAMERA, 800, 600)
    assert len(renderer.prim_meshes) == meshes and len(renderer.texture_data) == textures + 1
    assert ("texture", old) in renderer.released and scene._drape[2] == bands
    # An edit in rows 70 to 72 rebuilds only the band holding them; the textures stay.
    kept = (scene._slope[0], scene._tints["openness"][0])
    edited = heights.copy()
    edited[70:73, 10:20] += 25
    scene.set_model(model_of(edited))
    scene.sync(CAMERA, 800, 600)
    changed = [(old, new) for old, new in zip(bands, scene._drape[2]) if old != new]
    assert [(new[1], new[2]) for _, new in changed] == [(64, 96)]          # the other eight bands kept
    assert ("mesh", changed[0][0][0]) in renderer.released
    np.testing.assert_array_equal(renderer.prim_meshes[changed[0][1][0]][0]["position"][:, 2],
                                  edited[64:97].reshape(-1) + np.float32(tint_drape.LIFT))
    assert (scene._slope[0], scene._tints["openness"][0]) == kept
    # Another map's size: a new drape, and a tint of the old size is not drawn.
    scene.set_model(model_of(world(3)[:200, :200]))
    scene.sync(CAMERA, 800, 600)
    assert not [d for d in scene.zone_draws if d[5] == scene_module.PRESET_TINT]
    assert all(("mesh", mesh) in renderer.released for mesh, _, _ in bands if mesh != changed[0][0][0])
    # No tint: no drape.
    last = scene._drape[2]
    scene.set_slope(None)
    scene.set_tint("openness", None)
    scene.sync(CAMERA, 800, 600)
    assert scene._drape is None and scene._slope is None
    assert all(("mesh", mesh) in renderer.released for mesh, _, _ in last)
    scene.clear()


def test_d3d_drape_failure_is_reported_once_and_cleared_when_hidden(monkeypatch):
    from test_d3d_overlays import CAMERA, overlay_scene
    heights = world(5)
    scene, renderer, _ = overlay_scene(monkeypatch, model=model_of(heights))
    calls, failing, upload = [], [True], renderer.set_prim_mesh

    def refuse(vertices, fvf, indices=None):
        calls.append(len(vertices))
        if failing[0]:
            raise RuntimeError("no memory")
        return upload(vertices, fvf, indices)
    monkeypatch.setattr(renderer, "set_prim_mesh", refuse)
    scene.set_slope(tints(heights)[0])
    scene.sync(CAMERA, 800, 600)
    assert scene._drape is None and any("Analysis tints not drawn" in f for f in scene.failures)
    tried = len(calls)
    scene.sync(CAMERA, 800, 600)
    assert len(calls) == tried                                  # not retried every frame for the same heights
    # A new result, the same heights in a new model, and clear() each retry.
    for change in (lambda: scene.set_slope(tints(heights)[0]), lambda: scene.set_model(model_of(heights.copy())),
                   scene.clear):
        change()
        if not scene._slope_source:
            scene.set_slope(tints(heights)[0])
        before = len(calls)
        scene.sync(CAMERA, 800, 600)
        assert len(calls) > before, change
    failing[0] = False
    scene.set_slope(tints(heights)[0])
    scene.sync(CAMERA, 800, 600)
    assert scene._drape is not None and not any("Analysis tints" in f for f in scene.failures)
    failing[0] = True
    scene.set_model(model_of(heights + 1))
    scene.sync(CAMERA, 800, 600)
    assert any("Analysis tints" in f for f in scene.failures)
    scene.set_slope(None)
    scene.sync(CAMERA, 800, 600)
    assert not any("Analysis tints" in f for f in scene.failures)
    scene.clear()


def test_d3d_tint_states_point_sample_and_write_no_depth():
    from tededit.d3d.prims import RS
    from tededit.d3d.renderer import STATE_RENDER, STATE_SAMPLER
    before, after = ov.tint_states(scene_module.terrain_lighting(None))
    samplers = {state: value for kind, _, state, value in before if kind == STATE_SAMPLER}
    assert samplers == {1: 3, 2: 3, 5: 1, 6: 1, 7: 0}         # CLAMP; POINT min and mag, no mips
    assert (STATE_RENDER, 0, RS["ZWRITEENABLE"], 0) in after
    assert (STATE_RENDER, 0, RS["COLORWRITEENABLE"], 15) in before


def test_gl_tint_draws_the_terrain_buffers(app, monkeypatch):  # noqa: F811
    from tededit.ui import terrain3d
    from test_terrain3d_editing import GLRecorder
    from test_ui_d3d_wiring import CpuGL
    heights = world(4)
    slope, open_map = tints(heights)
    view = CpuGL()
    try:
        view.set_model(model_of(heights))
        view._vao = 9                                     # the terrain's buffers, as _upload_mesh leaves them
        recorder = GLRecorder()
        monkeypatch.setattr(terrain3d, "GL", recorder)
        monkeypatch.setattr(view, "_compile", lambda vertex, fragment: 3)
        for _ in range(2):
            view._draw_tint("_openness", open_map, np.eye(4), openness.MESH_ALPHA)
        calls = recorder.calls
        first, stop = open_map.tint.span()
        draws = [args for name, args in calls if name == "glDrawElements"]
        assert len(draws) == 2 and all(args[1] == 6 * (stop - first) * (SIDE - 1) for args in draws)
        assert all(args[3].value == 4 * 6 * first * (SIDE - 1) for args in draws)
        assert [args for name, args in calls if name == "glBindVertexArray"] == [(9,), (9,)]
        uploads = [args for name, args in calls if name == "glTexImage2D"]
        assert len(uploads) == 1 and uploads[0][3:5] == open_map.tint.rgba.shape[1::-1]   # once, blocks wide
        uniforms = {args[0]: args[1] for name, args in calls if name == "glUniform1f"}
        assert uniforms == {"lift": tint_drape.LIFT, "block_cells": 2.0, "opacity": openness.MESH_ALPHA}
        assert view._openness_for is open_map and view._openness_count == draws[0][1]
        # Another map size: not drawn.
        recorder.calls.clear()
        view.set_model(model_of(heights[:200, :200]))
        view._vao = 9
        view._draw_tint("_openness", open_map, np.eye(4), openness.MESH_ALPHA)
        assert not [name for name, _ in recorder.calls if name == "glDrawElements"]
        view.set_tint_overlay("openness", open_map)
        view.set_tint_overlay("openness", None)
        assert view._openness_for is None and view._openness_count == 0
        # Hiding the slope and footprints forgets their results too (the texture stays for reuse).
        view._slope_for, view._slope_count, view._footprint_for, view._footprint_count = slope, 5, open_map, 5
        view.set_slope_overlay(slope)
        view.set_footprint_overlay(open_map)
        view.set_slope_overlay(None)
        view.set_footprint_overlay(None)
        assert (view._slope_for, view._slope_count, view._footprint_for, view._footprint_count) == (None, 0, None, 0)
    finally:
        view.cleanup(); view.deleteLater(); app.processEvents()
