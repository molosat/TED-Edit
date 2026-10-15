"""Independent hand-derived pass40 numeric and terrain-pass expectations."""

from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d.terrain_passes import (baked_chunk_indices, chunk_geometry, editor_normal_table,
    editor_normals, quantize_normals, stencil_normals, terrain_passes)
from tededit.d3d.terrain_lighting import (cloud_planes, current_environment, fog_values,
    light_direction, sph_matrices, terrain_lighting, texgen)


def test_halton_table_and_first_tie():
    table = editor_normal_table()
    assert table.dtype == np.float32 and table.shape == (256, 3)
    assert editor_normal_table() is table and not table.flags.writeable
    np.testing.assert_array_equal(table[0], (1, 0, 0))
    np.testing.assert_array_equal(table[255], (0, 0, 1))
    np.testing.assert_allclose(table[1], (-np.sqrt(2/3), 0, np.sqrt(1/3)), atol=1e-7)
    tied = np.array(((1, 0, 0), (0, 1, 0)), dtype=np.float32)
    np.testing.assert_array_equal(quantize_normals([[1, 1, 0]], tied), [[1, 0, 0]])
    np.testing.assert_array_equal(editor_normals(np.zeros((2, 2))), np.tile((0, 0, 1), (2, 2, 1)))


def test_asymmetric_stencil_clamped_hand_grid():
    z = np.array(((0, 1, 4), (2, 3, 6)), dtype=np.float32)
    # Hand differences gx=(2,8,6;6,12,10), gy=(4,6,10;4,6,10).
    raw = np.array((((0, -240, 4800), (-400, -160, 4800), (-80, -560, 4800)),
                    ((-320, -80, 4800), (-720, 0, 4800), (-400, -400, 4800))), dtype=np.float32)
    raw /= np.linalg.norm(raw, axis=-1, keepdims=True)
    np.testing.assert_allclose(stencil_normals(z), raw, atol=1e-7)
    table = editor_normal_table()
    # Independent scalar search, with strict greater-than retaining first ties.
    expected = np.empty_like(raw)
    for y, x in np.ndindex(z.shape):
        best, score = 0, -2.
        for i, n in enumerate(table):
            dot = sum(float(a)*float(b) for a, b in zip(n, raw[y, x]))
            if dot > score:
                best, score = i, dot
        expected[y, x] = table[best]
    np.testing.assert_array_equal(editor_normals(z), expected)


def test_minimum_equality_hard_hidden_and_editor_indices():
    slots = np.zeros((32, 32), dtype=np.uint8)
    slots[:2, :2] = ((1, 2), (3, 4))
    passes = {p.slot: p for p in terrain_passes(slots)}
    assert list(passes) == [0, 1, 2, 3, 4]
    expected = np.zeros((32, 32), dtype=np.uint8)
    expected[:2, :2] = 255  # Slot 1 is minimum only in cell (0,0).
    np.testing.assert_array_equal(passes[1].alpha, expected)
    expected[:] = 0
    expected[0, 1] = 255  # Slot 2 is never minimum: equality texel only.
    np.testing.assert_array_equal(passes[2].alpha, expected)
    np.testing.assert_array_equal(passes[1].indices, (0, 1, 33, 0, 33, 32))
    np.testing.assert_array_equal(passes[2].indices, (0, 1, 33, 0, 33, 32, 1, 2, 34, 1, 34, 33))
    assert [p.primitive_count for p in passes.values()] == [1920, 2, 4, 4, 8]
    hard = {p.slot: p for p in terrain_passes(slots, hard_slots={4})}[4]
    expected[:] = 0
    expected[:3, :3] = 255
    np.testing.assert_array_equal(hard.alpha, expected)
    assert [p.slot for p in terrain_passes(slots, hidden_slots={0, 3})] == [1, 2, 4]
    # A hidden minimum still participates in the cell-minimum comparison.
    hidden = {p.slot: p for p in terrain_passes(slots, hidden_slots={0})}
    np.testing.assert_array_equal(hidden[2].alpha, passes[2].alpha)


def test_chunks_offsets_partial_clamp_and_shared_boundary():
    passes = list(terrain_passes(np.zeros((63, 63), dtype=np.uint8)))
    assert [(p.cx, p.cy) for p in passes] == [(0, 0), (1, 0), (0, 1), (1, 1)]
    np.testing.assert_allclose(passes[-1].blendTexScale, (1/640, 1/640, 0, 0))
    np.testing.assert_allclose(passes[-1].blendTexOffset, (-610/640, -610/640, 0, 0))
    z = np.arange(64, dtype=np.float32).reshape(2, 32)
    normals = editor_normals(z)
    left, _ = chunk_geometry(z, normals, 0, 0)
    right, _ = chunk_geometry(z, normals, 1, 0)
    np.testing.assert_array_equal(left.reshape(32, 32, 3)[:, -1], right.reshape(32, 32, 3)[:, 0])
    p = next(terrain_passes(np.zeros((2, 2), dtype=np.uint8)))
    assert p.primitive_count == 1922 and np.all(p.alpha == 255)
    positions, _ = chunk_geometry(z, normals, 0, 0)
    np.testing.assert_array_equal(positions.reshape(32, 32, 3)[-1, -1], (620, 20, 63))


def test_texgen_light_fog_and_sh_capture_numbers():
    u, v = texgen(215, 168, 51)
    np.testing.assert_allclose(u, (-.0045493, -.0009670, 0, 0), atol=1e-6)
    np.testing.assert_allclose(v, (.0006081, -.0028628, -.0036145, 0), atol=1e-6)
    np.testing.assert_allclose(light_direction(220, 33), (-.53909, .64246, .54464), atol=5e-6)
    np.testing.assert_allclose(fog_values(200, 3500), (-.000303030, 1.0606061), atol=1e-7)
    fills = [(np.array((.745098, .733333, .850980))*.33, light_direction(349, -18)),
             (np.array((.850980, .807843, .733333))*.5, light_direction(85, -42))]
    m = sph_matrices(fills, np.array((.145098, .184314, .188235)))
    assert m.dtype == np.float32 and m.shape == (3, 4, 4)
    np.testing.assert_allclose(m[0, 0], (.00591, .00996, -.09234, .06759), atol=2e-5)
    assert m[0, 3, 3] == pytest.approx(.31524, abs=2e-5)
    np.testing.assert_array_equal(m, m.transpose(0, 2, 1))


def test_current_environment_slot_fields_and_defaults(monkeypatch):
    from tededit.d3d import terrain_lighting as module
    document = SimpleNamespace(preview_bytes=b"fixture")
    values = {"env.sun_diffuse": (1, .72941178, .35686275), "env.sun_intensity": .6458333,
              "env.sun_specular": (.8, .6, .4), "env.sun_z": 220, "env.sun_tilt": 33,
              "env.fog_start": 200, "env.fog_end": 3500, "env.wind_size": 1000,
              "terrain.layer_texture_scale": 215, "terrain.layer_z_angle": 168,
              "terrain.layer_tilt_angle": 51, "terrain.layer_normal": "normal_name",
              "terrain.layer_hole": 1, "terrain.layer_hard_edge": 1}
    targets = []
    def read(doc, name, target):
        targets.append((name, target))
        return values.get(name)
    monkeypatch.setattr(module.kernel, "current_env", lambda raw: 1)
    monkeypatch.setattr(module.fields, "read_value", read)
    lighting = terrain_lighting(document, [3], ("", "", "", "colour_name"))
    assert lighting.env == 1 and lighting.layers[3].colour == "colour_name"
    assert lighting.layers[3].normal == "normal_name" and lighting.layers[3].hidden and lighting.layers[3].hard
    assert all(target == {"env": 1} for name, target in targets if name.startswith("env."))
    assert all(target == {"slot": 3} for name, target in targets if name.startswith("terrain.layer_"))
    np.testing.assert_allclose(lighting.constants["m_light0Diffuse"][:3], (.64583, .47108, .23047), atol=5e-6)
    np.testing.assert_allclose(lighting.constants["m_light0Specular"][:3], np.array((.8, .6, .4))*1.2916666, atol=1e-7)
    np.testing.assert_allclose(lighting.constants["m_cloudTexU"], (.001, 0, 0, 0))
    default = terrain_lighting(None, [0])
    assert current_environment(None) == 0 and not default.fog_enabled
    assert default.cloud_texture == "W_Clouds00"
    np.testing.assert_array_equal(default.constants["m_light0Diffuse"], (.75, .75, .75, 1))
    np.testing.assert_allclose(default.constants["m_sphAll"] - default.constants["m_sphFill"],
        sph_matrices([(np.full(3, .75), light_direction(0, 45))]), atol=5e-8)


def test_missing_current_marker_uses_env_zero(monkeypatch):
    from tededit.d3d import terrain_lighting as module
    def absent(raw):
        raise module.kernel.WriteRefusal("missing", "no current marker")
    monkeypatch.setattr(module.kernel, "current_env", absent)
    assert current_environment(SimpleNamespace(preview_bytes=b"fixture")) == 0


def test_cloud_planes_scroll_with_the_scene_clock(monkeypatch):
    """OBSERVED trace_cloud (pass49): wind_size 1000, wind_speed2 40 and
    wind_heading 30 degrees give U.w -0.431054562 and V.w -0.248869479 at
    m_time 12.443471; the planes never rotate."""
    from tededit.d3d import terrain_lighting as module
    values = {"env.wind_size": 1000., "env.wind_speed2": 40., "env.wind_heading": 30.}
    monkeypatch.setattr(module.kernel, "current_env", lambda raw: 0)
    monkeypatch.setattr(module.fields, "read_value", lambda doc, name, target: values.get(name))
    lighting = terrain_lighting(SimpleNamespace(preview_bytes=b"fixture"))
    assert lighting.cloud[0] == 1000.
    np.testing.assert_allclose(lighting.cloud[1], (40 * np.cos(np.pi / 6), 20.), rtol=1e-6)
    u, v = cloud_planes(lighting, 12.443471)
    assert u.dtype == v.dtype == np.float32
    np.testing.assert_allclose(u, (.001, 0, 0, -.431054562), rtol=1e-6)
    np.testing.assert_allclose(v, (0, .001, 0, -.248869479), rtol=1e-6)
    # Time 0 (and the default environment) is the static plane.
    np.testing.assert_array_equal(cloud_planes(lighting, 0.)[0], lighting.constants["m_cloudTexU"])
    still = terrain_lighting(None)
    assert still.cloud == (500., (0., 0.))
    np.testing.assert_allclose(cloud_planes(still, 99.)[1], (0, .002, 0, 0))


def test_baked_chunks_leave_out_cells_whose_corners_are_all_holes():
    """OBSERVED trace_hole (pass49): the reflection's TerrainRenderBaked list
    keeps a cell unless all four corners are on hole layers."""
    slots = np.zeros((32, 32), dtype=np.uint8)
    slots[0:2, 0:2] = 1     # cell (0, 0) all hole
    slots[5, 5] = 1         # one corner: cells around it stay
    whole = baked_chunk_indices(slots, 0, 0)
    assert whole.size == 31 * 31 * 6
    np.testing.assert_array_equal(whole[:6], (0, 1, 33, 0, 33, 32))
    cut = baked_chunk_indices(slots, 0, 0, {1})
    assert cut.size == (31 * 31 - 1) * 6
    np.testing.assert_array_equal(cut[:6], (1, 2, 34, 1, 34, 33))
    assert baked_chunk_indices(slots, 0, 0, {7}).size == whole.size
