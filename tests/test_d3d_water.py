"""Pure water, lava and ice inputs (pass42): no Qt, DLL or game data."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d import water as module
from tededit.d3d.camera import EditorCamera
from tededit.d3d.scene import WHOLE_CHUNK


def settings(mode=module.MODE_WATER, **changes):
    values = dict(mode=mode, level=0., opacity=.5, reflection_distortion=.5, refraction_distortion=.5,
                  colour1=(1., 1., 1.), colour2=(1., 1., 1.), bump_high="W_WaterBump00.tga",
                  bump_low="w_water_fallback_blue.tga", texture2=module.EMPTY_TEXTURE, edge_fade_depth=10.,
                  edge_fade_opacity=0., bump_bank=module.ScrollBank(108., 0., 0., 0.),
                  water_bank=module.ScrollBank(150., 0., 0., 0.),
                  sky_colour=(0.7058823108673096, 0.7333332896232605, 0.854901909828186))
    values.update(changes)
    return module.WaterSettings(**values)


def test_render_mode_names_and_missing_document():
    assert module.water_mode(None) == module.MODE_NONE
    assert module.water_settings(None, env=0) is None
    assert module.water_texture_names(None) == {}
    for name, value in (("None", 0), ("Water", 1), ("lava", 2), ("ICE", 3)):
        assert module.MODE_NAMES[name.lower()] == value
    assert settings().needs_reflection and settings().needs_refraction
    ice = settings(module.MODE_ICE)
    assert ice.needs_reflection and not ice.needs_refraction
    lava = settings(module.MODE_LAVA, texture2="w_lava00_bc.tga")
    assert not lava.needs_reflection and lava.texture_names["texture2"] == "w_lava00_bc.tga"
    assert "texture2" not in settings().texture_names


def test_scroll_texgen_follows_fun_1400e5f90():
    u, v = module.scroll_texgen(module.ScrollBank(108., 0., 0., 0.))
    np.testing.assert_array_equal(u, np.float32((1 / np.float32(108), 0, 0, 0)))
    np.testing.assert_array_equal(v, np.float32((-0., 1 / np.float32(108), 0, 0)))
    assert math.copysign(1, v[0]) == -1  # V.x is -0.0, not -sin(tilt)
    bank = module.ScrollBank(150., math.radians(30), .05, math.radians(62))
    u, v = module.scroll_texgen(bank, 4.)
    scale = np.float32(1) / np.float32(150)
    np.testing.assert_allclose(u, (scale * math.cos(bank.tilt), scale * math.sin(bank.tilt), 0,
                                   .05 * math.cos(bank.direction) * 4), rtol=1e-6)
    np.testing.assert_allclose(v, (0, scale * math.cos(bank.tilt), 0, .05 * math.sin(bank.direction) * 4), rtol=1e-6)
    # Exponents at or below 0x1D000000 skip cos/sin: cos 1, sin the angle.
    assert module._cos_sin(1e-30) == (np.float32(1), np.float32(1e-30))


def test_mode_constants():
    water = module.water_constants(settings(), 0., 311, 311)
    np.testing.assert_array_equal(water["WaterReflectC"], (.5, .5, .5, 1))
    np.testing.assert_array_equal(water["WaterRefractC"], (.5, .5, .5, 1))
    np.testing.assert_allclose(water["ReflectionDistortionScale"], (.01, .01))
    np.testing.assert_array_equal(water["Bump0TexU"], water["BaseTexU"])
    assert water["m_FOWTexV"][3] == np.float32(0.99999994)
    assert module.fow_texgen(187, 187)[1][3] == 1
    np.testing.assert_allclose(water["m_FOWTexU"], (1 / 6220, 0, 0, 0), rtol=1e-6)
    moving = settings(bump_bank=module.ScrollBank(108., 0., .1, 0.))
    turned = module.water_constants(moving, 10., 2, 2)
    np.testing.assert_allclose(turned["Bump0TexU"][3], .1 * math.cos(math.pi / 4) * 10, rtol=1e-5)
    np.testing.assert_allclose(turned["Bump1TexV"][3], .1 * math.sin(-math.pi / 4) * 10, rtol=1e-5)
    lava = module.water_constants(settings(module.MODE_LAVA, colour1=(0., 0., 0.),
                                           bump_bank=module.ScrollBank(153., 0., 0., 0.)))
    np.testing.assert_array_equal(lava["CrustSpecular"], (0, 0, 0, 1))
    np.testing.assert_allclose(lava["BaseTexU"][0], 1 / 153, rtol=1e-6)
    np.testing.assert_allclose(lava["CrustTexU"][0], 1 / 150, rtol=1e-6)
    ice = module.water_constants(settings(module.MODE_ICE))
    np.testing.assert_array_equal(ice["IceDiffuse"], (1, 1, 1, 1))
    np.testing.assert_array_equal(ice["IceReflectionDistortion"], (.5,))
    assert set(module.water_texture_parameters(module.MODE_WATER)) >= {"Bump0Texture", "Bump1Texture",
                                                                      "m_skyCubeTexture"}
    assert module.water_texture_parameters(module.MODE_ICE)["IceTexture"] == "bump_high"


def test_d3dcolor_truncates_like_the_editor_clear():
    # Naboo's water_sky_color as stored (float32 just below 180/255): 0xB4 would round.
    assert module.d3dcolor((0.7058823108673096, 0.7333332896232605, 0.854901909828186)) == 0xFFB3BAD9
    assert module.d3dcolor((1, 1, 1)) == 0xFFFFFFFF
    assert module.d3dcolor((.6, .6, .6)) == 0xFF999999


def test_edge_alpha_matches_observed_vertices():
    np.testing.assert_array_equal(module.edge_alpha([8.6426, 9.2285, 9.7168, 12, -3], 10, 0),
                                  (220, 235, 247, 255, 0))
    # A nonzero edge fade opacity lifts the ramp (ice trace, 0.001).
    np.testing.assert_array_equal(module.edge_alpha([2.6267187, 5.409922, -1], 10, .001), (67, 138, 0))


def test_water_chunk_cells_vertices_and_triangles():
    heights = np.full((63, 63), 5., dtype=np.float32)
    heights[3, 4] = -2.  # one sample below the level: its four cells
    chunk = module.water_chunk(heights, 0., 0, 0)
    vertices, indices = chunk
    assert indices.dtype == np.uint16 and len(indices) == 4 * 6
    assert len(vertices) == 9  # the 3x3 samples around (4, 3), row-major
    np.testing.assert_array_equal(vertices["position"][:3, :2], ((60, 40), (80, 40), (100, 40)))
    assert np.all(vertices["position"][:, 2] == 0) and np.all(vertices["normal"] == (0, 0, 1))
    assert np.all(vertices["specular"] == 0xFFFFFFFF)
    assert (vertices["colour"][4] >> 24) == 51 and (vertices["colour"][0] >> 24) == 0
    np.testing.assert_array_equal(indices[:6], (0, 1, 4, 0, 4, 3))
    assert module.water_chunk(heights, 0., 1, 1) is None
    chunks = module.water_chunks(heights, settings())
    assert [(c[0], c[1]) for c in chunks] == [(0, 0)]
    # The whole-chunk triangle list of the baked draws uses the same order.
    np.testing.assert_array_equal(WHOLE_CHUNK[:6], (0, 1, 33, 0, 33, 32))
    assert WHOLE_CHUNK.size == 1922 * 3


def test_reflection_and_refraction_clip_the_right_side():
    camera = EditorCamera((300., 300., 0.), 35, 0, 900)
    _, view, projection = camera.matrices(400, 300)
    level = 4.
    reflection = module.reflection_camera(view, projection, camera.eye, level)
    np.testing.assert_allclose(reflection.eye, (*camera.eye[:2], 2 * level - camera.eye[2]), rtol=1e-6)
    _, mirrored, oblique = reflection.matrices()
    assert np.linalg.det(mirrored[:3, :3]) < 0
    np.testing.assert_array_equal(oblique[:, 3], projection[:, 3])
    refraction = module.refraction_camera(view, projection, camera.eye, level)
    def clip_z(cam, point):
        return (np.array((*point, 1.)) @ cam.view.astype(np.float64) @ cam.projection.astype(np.float64))[2]
    above, below = (310., 320., level + 5), (310., 320., level - 5)
    assert clip_z(refraction, above) < 0 < clip_z(refraction, below)
    assert clip_z(reflection, below) < 0 < clip_z(reflection, above)
    # The mirrored view sees a point above the water where the main view sees its image below.
    point = np.array((310., 320., level + 30, 1.))
    image = point.copy()
    image[2] = 2 * level - point[2]
    np.testing.assert_allclose(point @ mirrored, image @ view, atol=1e-3)


def test_baked_texgen_and_bake_camera_cover_the_chunk():
    u, v = module.baked_texgen(4, 2)
    np.testing.assert_allclose(u, (1 / 620, 0, 0, -4), rtol=1e-6)
    np.testing.assert_allclose(v, (0, -1 / 620, 0, 3), rtol=1e-6)
    heights = np.fromfunction(lambda r, c: r - c, (63, 63), dtype=np.float32)
    camera = module.bake_camera(heights, 1, 1)
    _, view, projection = camera.matrices()
    corners = np.array(((620., 620., 0., 1.), (1240., 1240., 0., 1.)))
    clip = corners @ view.astype(np.float64) @ projection.astype(np.float64)
    np.testing.assert_allclose(clip[:, :2], ((-1 / .999999, -1 / .999999), (1 / .999999, 1 / .999999)), rtol=1e-5)
    assert np.all((clip[:, 2] > 0) & (clip[:, 2] < 1))
    sph = module.bake_lighting()["m_sphFill"]
    assert sph.shape == (3, 4, 4) and np.all(sph[:, 3, 3] == np.float32(.5))
    assert np.count_nonzero(sph) == 3


def test_bake_cameras_match_bake_camera_from_one_pass_and_a_cache():
    """A map that is not 31k + 1 vertices clamps its last chunks at the edge."""
    heights = np.fromfunction(lambda r, c: np.sin(r / 3) * 40 - c, (70, 45), dtype=np.float32)
    keys = [(cx, cy) for cy in range(3) for cx in range(2)]
    lowest, highest = module.chunk_extents(heights)
    assert lowest.shape == highest.shape == (3, 2)
    assert float(lowest[2, 1]) == float(heights[62:, 31:].min()) and float(highest[0, 0]) == float(heights[:32, :32].max())
    module._BAKE_CAMERAS.clear()
    cameras = module.bake_cameras(heights, keys)
    assert list(cameras) == keys
    for key in keys:
        single = module.bake_camera(heights, *key)
        for mine, theirs in zip(cameras[key].matrices(), single.matrices()):
            np.testing.assert_array_equal(mine, theirs)
        np.testing.assert_array_equal(cameras[key].eye, single.eye)
        assert cameras[key] is single and not single.view.flags.writeable
    # The same chunk extents answer from the cache: the bake after a texture
    # change builds no camera.
    again = module.bake_cameras(heights, keys)
    assert all(again[key] is cameras[key] for key in keys) and len(module._BAKE_CAMERAS) == 6
    raised = heights.copy()
    raised[5, 5] += 50
    changed = module.bake_cameras(raised, keys)
    assert changed[0, 0] is not cameras[0, 0] and all(changed[key] is cameras[key] for key in keys[1:])
    assert module.bake_cameras(heights, []) == {}


def test_settings_from_fields(monkeypatch):
    values = {"terrain.water_render_mode": "Lava", "terrain.water_table_height": -16.,
              "terrain.water_color_1": (0., 0., 0.), "terrain.water_bump_high": "w_lava01.tga",
              "terrain.water_bump_low": "w_lava00.tga", "terrain.water_texture_2": None,
              "terrain.bump_scroll_direction": 1., "terrain.bump_scroll_size": 153.,
              "env.water_sky_color": (0., 0., 0.)}
    monkeypatch.setattr(module, "_read", lambda document, name, target, default: values.get(name, default))
    monkeypatch.setattr(module, "current_environment", lambda document: pytest.fail("env was given"))
    result = module.water_settings(SimpleNamespace(), env=1)
    assert result.mode == module.MODE_LAVA and result.level == -16 and result.texture2 == module.EMPTY_TEXTURE
    assert result.bump_bank.size == 153 and result.bump_bank.direction == pytest.approx(math.radians(1))
    assert result.effect == "TerrainLava.fx"
    assert module.water_texture_names(SimpleNamespace()) == {
        "bump_high": "w_lava01.tga", "bump_low": "w_lava00.tga", "texture2": module.EMPTY_TEXTURE}


def test_hole_layers_add_water_cells():
    """DECOMPILED FUN_14014d1c0, OBSERVED trace_hole (pass49): a corner on a
    hole layer makes its cells water even above the level."""
    heights = np.full((63, 63), 5., dtype=np.float32)
    holes = np.zeros((63, 63), dtype=bool)
    holes[3, 4] = True
    assert module.water_chunk(heights, 0., 0, 0) is None
    vertices, indices = module.water_chunk(heights, 0., 0, 0, 10., .25, holes)
    assert len(indices) == 4 * 6 and len(vertices) == 9
    # Above the level: depth clamps to 0, so the alpha is the edge opacity.
    assert set((vertices["colour"] >> 24).tolist()) == {int(np.float32(.25) * np.float32(255))}
    assert [(c[0], c[1]) for c in module.water_chunks(heights, settings(), holes)] == [(0, 0)]
    lighting = SimpleNamespace(layers={0: SimpleNamespace(hidden=False), 2: SimpleNamespace(hidden=True)})
    layers = np.zeros((4, 4), dtype=np.uint8)
    layers[1, 2] = 2
    np.testing.assert_array_equal(module.hole_vertices(layers, lighting), layers == 2)
    assert module.hole_vertices(None, lighting) is None
    assert module.hole_vertices(layers, SimpleNamespace(layers={0: SimpleNamespace(hidden=False)})) is None
