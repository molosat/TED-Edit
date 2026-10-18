"""Prim scene draw order, presets and textures with a fake native renderer."""

from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import prim_scene as module
from tededit.d3d import prims
from tededit.d3d.camera import EditorCamera
from tededit.d3d.renderer import TOPOLOGY_LINES, TOPOLOGY_TRIANGLES, copy_target_draw
from tededit.features import DecalInfo, TrackInfo
from test_d3d_scene import FakeRenderer
from test_ui_smoke import synthetic_model


def kernel_or_skip():
    from tededit import kernel
    try:
        kernel.import_kernel_module("ted_river_passability")
    except Exception as exc:
        pytest.skip(f"kernel unavailable: {exc}")


def decal(x, y, mode, intensity=1.):
    return DecalInfo((x, y, 0.), math.radians(15), (25., 25.), mode, intensity, (0, 0))


def track(texture, offset):
    props = (("edge1_opacity", 0.), ("edge_middle", 1.), ("edge2_opacity", 0.), ("segment_width", 20),
             ("track_type", 2), ("display_flags", 7), ("u_scroll", .5))
    points = tuple((40. + 40 * k, 40. + offset + 10 * (k % 2), 0.) for k in range(4))
    return TrackInfo(texture, points, (10., 10., 10., 10.), props)


def scene_with(decals=(), tracks=(), textures=None):
    renderer = FakeRenderer()
    loaded = []
    library = SimpleNamespace(resolve=lambda name: loaded.append(name) or SimpleNamespace(data=b"effect"))
    scene = module.PrimScene(renderer, library)
    model = replace(synthetic_model(), decals=tuple(decals), tracks=tuple(tracks))
    scene.set_model(model)
    scene.set_decals(model.decals)
    scene.set_tracks(model.tracks)
    scene.set_texture_bytes(textures if textures is not None else
                            {module.ATLAS_KEY: b"atlas", ("track", "w_road.tga"): b"track", 3: b"terrain"})
    camera = EditorCamera((100, 100, 0), 34, 70, 460)
    scene.sync(camera, 640, 480, seconds=1.25)
    return scene, renderer, loaded, model


def test_decals_draw_one_batch_per_drawn_mode_and_report_skipped_modes():
    decals = [decal(60, 60, 2), decal(120, 60, 0), decal(180, 60, 8), decal(240, 60, 2, .6), decal(100, 150, 13)]
    scene, renderer, loaded, _ = scene_with(decals)
    effects = {v: k for k, v in scene._effects.items()}
    draws = scene.draws
    # Mode 8 (StencilDarken) draws through its effect since pass46.
    assert [effects[d[0]] for d in draws] == ["PrimOpaque", "PrimAlpha", "StencilDarken"]
    assert sorted(loaded) == ["PrimAlpha", "PrimOpaque", "StencilDarken"]
    for d in draws:
        vertices, fvf, indices = renderer.prim_meshes[d[1]]
        assert fvf == prims.FVF_PRIM and indices.dtype == np.uint16 and d[3] == len(indices) // 3
        # Modes 0 and 2 keep their technique's Lighting = false (pass41 D5).
        assert d[8] == TOPOLOGY_TRIANGLES and d[5] == module.PRESET_TRIANGLES and d[6] == module.PRESET_UNLIT_AFTER
        assert renderer.texture_data[d[7]] == b"atlas"
    assert not any("mode 8 not drawn" in f for f in scene.failures)
    assert any("mode 13 not drawn" in f for f in scene.failures)
    world, view, projection, lights, materials = renderer.fixed_function
    assert len(lights) == 3 and materials == [prims.d3d_material()]
    np.testing.assert_array_equal(world, np.eye(4))
    unlit = dict((s, v) for _, _, s, v in renderer.state_presets[module.PRESET_UNLIT_AFTER])
    lit = dict((s, v) for _, _, s, v in renderer.state_presets[module.PRESET_TRIANGLES_AFTER])
    assert unlit[prims.RS["LIGHTING"]] == 0 and lit[prims.RS["LIGHTING"]] == 1
    key = next(iter(scene._effects.values()))
    assert (key, "DISTANCE_FADE_VALS") in renderer.values and (key, "VIEWINVERSE") in renderer.values


def test_heat_decals_sample_a_copy_of_the_frame_before_their_batch():
    # Mode 10 (PrimHeat) draws in mode order after a copy of the frame so far,
    # bound to its SceneTexture (deviation D3, pass47).
    scene, renderer, loaded, _ = scene_with([decal(60, 60, 2), decal(120, 60, 10), decal(180, 60, 11)])
    effects = {v: k for k, v in scene._effects.items()}
    draws = scene.draws
    target = scene._heat_target
    assert renderer.targets[target] == (640, 480)
    assert [effects.get(d[0], d) for d in draws] == ["PrimAlpha", copy_target_draw(target), "PrimHeat",
                                                     "PrimParticleBumpAlpha"]
    np.testing.assert_array_equal(renderer.values[scene._effects["PrimHeat"], "SceneTexture"], target)
    assert not any("mode 10" in f for f in scene.failures)
    # A new frame size replaces the copy; no heat decal releases it.
    scene.sync(EditorCamera((100, 100, 0), 34, 70, 460), 320, 240)
    assert renderer.targets[scene._heat_target] == (320, 240) and ("texture", target) in renderer.released
    second = scene._heat_target
    scene.set_decals((decal(60, 60, 2),))
    scene.sync(EditorCamera((100, 100, 0), 34, 70, 460), 320, 240)
    assert scene._heat_target is None and ("texture", second) in renderer.released
    assert all(d[8] != 5 for d in scene.draws)


def test_tracks_draw_reversed_before_decals_and_set_the_lit_material():
    kernel_or_skip()
    tracks = [track("W_Road.tga", 0), track("W_Road.tga", 80)]
    scene, renderer, _, model = scene_with([decal(60, 60, 0), decal(120, 200, 7)], tracks)
    effects = {v: k for k, v in scene._effects.items()}
    names = [effects[d[0]] for d in scene.draws]
    # markers, ribbon, spline per track (last track first), then decal modes 0 and 7.
    assert names == ["PrimOpaque", "PrimDiffuseAlpha", "PrimOpaque"] * 2 + ["PrimOpaque", "PrimDiffuseAlpha"]
    first_ribbon = scene.draws[1]
    assert first_ribbon[9] == 1 and first_ribbon[5] == module.PRESET_FIRST_TRACK + 1
    vertices, fvf, _ = renderer.prim_meshes[first_ribbon[1]]
    built = prims.track_prims(prims.TerrainSampler(model.heights), tracks[1])
    np.testing.assert_array_equal(vertices["position"], built.ribbon["position"])
    markers, spline = scene.draws[0], scene.draws[2]
    assert markers[8] == spline[8] == TOPOLOGY_LINES and markers[7] == -1
    assert markers[5] == spline[5] == module.PRESET_LINES and markers[6] == module.PRESET_LINES_AFTER
    assert (markers[2], markers[3]) == (0, len(built.markers) // 2)
    assert (spline[2], spline[3]) == (len(built.markers), len(built.spline) // 2)
    assert renderer.prim_meshes[markers[1]][1] == prims.FVF_LINE
    # Decals do not depend on an earlier track (pass41 D5): mode 0 stays unlit, mode 7 lit.
    assert scene.draws[6][5:7] == (module.PRESET_TRIANGLES, module.PRESET_UNLIT_AFTER)
    assert scene.draws[7][5:7] == (module.PRESET_TRIANGLES, module.PRESET_TRIANGLES_AFTER)
    without_tracks, *_ = scene_with([decal(60, 60, 0), decal(120, 200, 7)])
    assert [d[5:7] for d in without_tracks.draws] == [d[5:7] for d in scene.draws[6:]]
    track_preset = renderer.state_presets[module.PRESET_FIRST_TRACK]
    assert (prims.STATE_STAGE, 0, prims.TSS_TEXTURETRANSFORMFLAGS, 2) in track_preset
    assert renderer.texture_data[first_ribbon[7]] == b"track"
    np.testing.assert_allclose(renderer.texture_transforms[0][2, 0], .625)


def test_visibility_opacity_and_missing_textures():
    decals = [decal(60, 60, 0, .6)]
    scene, renderer, _, model = scene_with(decals, textures={})
    assert any("D_MASTER_DECAL" in f for f in scene.failures)
    full = renderer.prim_meshes[scene.draws[0][1]][0]["colour"] >> 24
    scene.set_decals(model.decals, True, .5)
    scene.sync(EditorCamera((0, 0, 0), 34, 70, 460), 640, 480)
    half = renderer.prim_meshes[scene.draws[0][1]][0]["colour"] >> 24
    np.testing.assert_array_equal(half, np.rint(full * .5))
    scene.set_decals(model.decals, False, 1.)
    scene.sync(EditorCamera((0, 0, 0), 34, 70, 460), 640, 480)
    assert scene.draws == []
    assert any(kind == "mesh" for kind, _ in renderer.released)


def test_effect_reload_and_texture_names():
    scene, renderer, _, model = scene_with([decal(60, 60, 0)])
    old = scene._effects["PrimOpaque"]
    assert scene.reload_effect("PrimOpaque") and scene._effects["PrimOpaque"] != old
    assert ("effect", old) in renderer.released and scene.draws[0][0] == scene._effects["PrimOpaque"]
    assert not scene.reload_effect("TerrainRenderBump")
    names = module.prim_texture_names(replace(model, tracks=(track("W_Road.TGA", 0),)))
    assert names == {module.ATLAS_KEY: prims.DECAL_ATLAS, ("track", "w_road.tga"): "W_Road.TGA"}
    assert module.is_prim_texture_key(module.ATLAS_KEY) and not module.is_prim_texture_key(3)
    assert module.water_level(None) is None


def test_failed_effect_is_reported_and_its_draws_omitted():
    renderer = FakeRenderer()
    def resolve(name):
        if name == "PrimAlpha":
            raise FileNotFoundError("Cannot resolve compiled game effect: PrimAlpha")
        return SimpleNamespace(data=b"effect")
    scene = module.PrimScene(renderer, SimpleNamespace(resolve=resolve))
    model = replace(synthetic_model(), decals=(decal(60, 60, 0), decal(120, 60, 2)))
    scene.set_model(model)
    scene.set_decals(model.decals)
    scene.set_texture_bytes({module.ATLAS_KEY: b"atlas"})
    scene.sync(EditorCamera((0, 0, 0), 34, 70, 460), 640, 480)
    assert len(scene.draws) == 1 and "PrimAlpha" in scene.effect_names
    assert any("PrimAlpha unavailable" in f for f in scene.failures)


def test_unchanged_inputs_and_layer_changes_reuse_geometry(monkeypatch):
    kernel_or_skip()
    calls = {"tracks": 0, "decals": 0}
    real_track, real_decal = module.track_prims, prims.decal_vertices
    def counted_track(*args):
        calls["tracks"] += 1
        return real_track(*args)
    def counted_decal(*args):
        calls["decals"] += 1
        return real_decal(*args)
    monkeypatch.setattr(module, "track_prims", counted_track)
    monkeypatch.setattr(prims, "decal_vertices", counted_decal)
    document = object()
    scene, renderer, _, model = scene_with([decal(60, 60, 0)], [track("W_Road.tga", 0)])
    scene.set_document(document)
    camera = EditorCamera((100, 100, 0), 34, 70, 460)
    scene.sync(camera, 640, 480)
    assert calls == {"tracks": 1, "decals": 1}
    meshes = len(renderer.prim_meshes)
    scene.set_document(document)
    scene.set_model(model)
    scene.sync(camera, 640, 480)
    assert len(renderer.prim_meshes) == meshes  # nothing rebuilt at all
    scene.set_model(replace(model, objects=(), heights=model.heights.copy()))
    scene.sync(camera, 640, 480)
    assert len(renderer.prim_meshes) == meshes  # an object edit rebuilds no prim
    scene.set_model(replace(model, heights=model.heights.copy()))
    scene.set_tracks(model.tracks, True, .5)
    scene.set_decals(model.decals, True, .25)
    scene.set_texture_bytes({module.ATLAS_KEY: b"atlas"})
    scene.sync(camera, 640, 480)
    assert len(renderer.prim_meshes) > meshes and calls == {"tracks": 1, "decals": 1}
    heights = model.heights.copy()
    heights[0, 0] += 1
    scene.set_model(replace(model, heights=heights))
    scene.sync(camera, 640, 480)
    assert calls == {"tracks": 2, "decals": 2}


class FailingRenderer(FakeRenderer):
    def load_texture(self, data):
        if data == b"bad":
            raise module.RendererError("D3DXCreateTextureFromFileInMemory failed")
        return super().load_texture(data)

    def set_prim_mesh(self, vertices, fvf, indices=None):
        if getattr(self, "fail_meshes", 0) and len(vertices) == self.fail_meshes:
            raise module.RendererError("CreateVertexBuffer failed", getattr(self, "fail_status", -1))
        return super().set_prim_mesh(vertices, fvf, indices)


def failing_scene(decals, tracks, textures, **renderer_fields):
    renderer = FailingRenderer()
    renderer.__dict__.update(renderer_fields)
    scene = module.PrimScene(renderer, SimpleNamespace(resolve=lambda name: SimpleNamespace(data=b"effect")))
    model = replace(synthetic_model(), decals=tuple(decals), tracks=tuple(tracks))
    scene.set_model(model)
    scene.set_decals(model.decals)
    scene.set_tracks(model.tracks)
    scene.set_texture_bytes(textures)
    return scene, renderer


def test_bad_textures_and_malformed_tracks_skip_only_that_item():
    kernel_or_skip()
    broken = TrackInfo("W_Road.tga", ((40., 40., 0.), (80., 50., 0.), (120., 40., 0.)), (10., 10., 10.),
                       (("segment_width", "wide"), ("display_flags", 5)))
    scene, renderer = failing_scene([decal(60, 60, 0)], [track("W_Road.tga", 0), broken],
                                    {module.ATLAS_KEY: b"bad", ("track", "w_road.tga"): b"track"})
    scene.sync(EditorCamera((0, 0, 0), 34, 70, 460), 640, 480)
    assert any(f.startswith("Track 1 skipped") for f in scene.failures)
    assert any("D_MASTER_DECAL failed to load" in f for f in scene.failures)
    effects = {v: k for k, v in scene._effects.items()}
    assert [effects[d[0]] for d in scene.draws] == ["PrimOpaque", "PrimDiffuseAlpha", "PrimOpaque", "PrimOpaque"]
    assert len(renderer.texture_data[scene.draws[-1][7]]) == 22  # white fallback


def test_a_failed_batch_upload_is_skipped_but_a_pending_reset_propagates():
    sampler = prims.TerrainSampler(synthetic_model().heights)
    decals = [decal(60, 60, 0), decal(140, 60, 2)]
    size = len(prims.decal_vertices(sampler, decals[1])[0])
    scene, _ = failing_scene(decals, (), {module.ATLAS_KEY: b"atlas"}, fail_meshes=size)
    scene.sync(EditorCamera((0, 0, 0), 34, 70, 460), 640, 480)
    assert len(scene.draws) == 1 and any("mode 2 batch skipped" in f for f in scene.failures)
    scene, _ = failing_scene(decals, (), {module.ATLAS_KEY: b"atlas"}, fail_meshes=size, fail_status=-4)
    with pytest.raises(module.RendererError):
        scene.sync(EditorCamera((0, 0, 0), 34, 70, 460), 640, 480)


def test_water_tracks_draw_after_the_water_with_the_plain_projection(monkeypatch):
    """DECOMPILED FUN_1400fcc60, OBSERVED trace_water (pass49): track_type 0
    tracks draw in the water phase (unbiased projection, RGBA writes), and
    not at all without water."""
    kernel_or_skip()
    water = replace(track("W_Road.tga", 80), properties=tuple(
        (k, 0 if k == "track_type" else v) for k, v in track("W_Road.tga", 80).properties))
    tracks = [track("W_Road.tga", 0), water]
    scene, renderer, _, model = scene_with((), tracks)
    # No water in the map: the water track is not drawn anywhere.
    assert len(scene.draws) == 3 and scene.water_track_draws == []
    assert all(d[9] in (-1, 0) for d in scene.draws)
    monkeypatch.setattr(module, "water_level", lambda document: -5.)
    scene.set_document(object())
    camera = EditorCamera((100, 100, 0), 34, 70, 460)
    scene.sync(camera, 640, 480, seconds=1.25)
    assert len(scene.draws) == 3 and len(scene.water_track_draws) == 3
    markers, ribbon, spline = scene.water_track_draws
    assert markers[5] == spline[5] == module.PRESET_LINES_WATER and ribbon[9] == 1
    ribbon_preset = renderer.state_presets[ribbon[5]]
    assert module.PRIM_PROJECTION_STATE not in ribbon_preset
    assert module.PRIM_PROJECTION_STATE not in renderer.state_presets[module.PRESET_LINES_WATER]
    assert (prims.STATE_RENDER, 0, prims.RS["COLORWRITEENABLE"], 15) in ribbon_preset
    terrain_ribbon = renderer.state_presets[scene.draws[1][5]]
    assert module.PRIM_PROJECTION_STATE in terrain_ribbon
    assert (prims.STATE_RENDER, 0, prims.RS["COLORWRITEENABLE"], 7) in terrain_ribbon
    vertices = renderer.prim_meshes[ribbon[1]][0]
    np.testing.assert_allclose(vertices["position"][:, 2], -4.)  # the water level + 1


def test_a_failed_prim_upload_is_retried_by_an_object_edit(monkeypatch):
    from tededit.d3d.renderer import RendererError
    scene, renderer, _, model = scene_with([decal(60, 60, 2)])
    draws = len(scene.draws)
    real = renderer.set_prim_mesh
    monkeypatch.setattr(renderer, "set_prim_mesh", lambda *args: (_ for _ in ()).throw(RendererError("busy")))
    scene.set_decals(model.decals, True, .5)
    camera = EditorCamera((100, 100, 0), 34, 70, 460)
    scene.sync(camera, 640, 480)
    assert len(scene.draws) < draws and scene.failures
    monkeypatch.setattr(renderer, "set_prim_mesh", real)
    scene.set_model(replace(model, objects=(), heights=model.heights.copy()))
    scene.sync(camera, 640, 480)
    assert len(scene.draws) == draws and not scene.failures
