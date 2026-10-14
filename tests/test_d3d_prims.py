"""Decal and track prim geometry, colours and engine state (pass41), headless."""

import math
import struct

import numpy as np
import pytest

from tededit.d3d import prims
from tededit.d3d.terrain_lighting import terrain_lighting
from tededit.d3d.terrain_passes import editor_normals
from tededit.features import DecalInfo, TrackInfo


def decal(x=70., y=70., angle=0., scale=(20., 20.), mode=0, intensity=1., picker=(0, 0)):
    return DecalInfo((x, y, 0.), angle, scale, mode, intensity, picker)


def triangle_area(points):
    a, b, c = (np.asarray(p, dtype=np.float64) for p in points)
    return abs(np.cross(b - a, c - a)[2]) / 2


def test_flat_decal_is_clipped_to_its_rectangle_one_unit_up():
    sampler = prims.TerrainSampler(np.zeros((8, 8), dtype=np.float32))
    mesh = prims.decal_mesh(sampler, decal(scale=(30., 20.)))
    assert mesh.vertex_count and len(mesh.indices) % 3 == 0 and mesh.indices.dtype == np.uint16
    np.testing.assert_array_equal(mesh.positions[:, 2], 1)
    assert mesh.positions[:, 0].min() >= 55 - 1e-4 and mesh.positions[:, 0].max() <= 85 + 1e-4
    assert mesh.positions[:, 1].min() >= 60 - 1e-4 and mesh.positions[:, 1].max() <= 80 + 1e-4
    area = sum(triangle_area(mesh.positions[mesh.indices[i:i + 3]]) for i in range(0, len(mesh.indices), 3))
    assert area == pytest.approx(30 * 20, rel=1e-5)
    np.testing.assert_allclose(mesh.normals, np.tile((0, 0, 1), (mesh.vertex_count, 1)), atol=1e-6)
    # Positions are shared only when bit-identical.
    assert len({tuple(p) for p in mesh.positions.tolist()}) == mesh.vertex_count
    assert mesh.max_height == 0


def test_sloped_decal_follows_terrain_and_interpolates_quantized_normals():
    heights = np.fromfunction(lambda r, c: c * 4. + r * 2., (8, 8), dtype=np.float32).astype(np.float32)
    sampler = prims.TerrainSampler(heights)
    mesh = prims.decal_mesh(sampler, decal(angle=math.radians(20)))
    expected = mesh.positions[:, 0] / 20 * 4 + mesh.positions[:, 1] / 20 * 2 + 1
    np.testing.assert_allclose(mesh.positions[:, 2], expected, atol=1e-4)
    # A plane has one quantized interior normal; interpolation and renormalizing keep it.
    interior = editor_normals(heights)[3, 3]
    np.testing.assert_allclose(mesh.normals, np.tile(interior / np.linalg.norm(interior), (mesh.vertex_count, 1)),
                               atol=1e-5)


def test_uv_rule_picker_scale_and_angle():
    sampler = prims.TerrainSampler(np.zeros((10, 10), dtype=np.float32))
    angle = math.radians(30)
    d = decal(x=90., y=90., angle=angle, scale=(40., 20.), mode=2, picker=(2, 1))
    mesh = prims.decal_mesh(sampler, d)
    offset = mesh.positions[:, :2].astype(np.float64) - (90, 90)
    u_local = .5 + offset @ (math.cos(angle), math.sin(angle)) / 40
    v_local = .5 + offset @ (math.sin(angle), -math.cos(angle)) / 20
    np.testing.assert_allclose(mesh.uvs[:, 0], (2 + u_local) / 4 - 1, atol=1e-5)
    np.testing.assert_allclose(mesh.uvs[:, 1], (1 + v_local) / 4 - 1, atol=1e-5)
    assert u_local.min() > -1e-4 and u_local.max() < 1 + 1e-4
    assert v_local.min() > -1e-4 and v_local.max() < 1 + 1e-4


@pytest.mark.parametrize("mode, intensity, colour", [
    (1, .6, 0x99999999), (3, .6, 0x99656565), (6, 1., 0xFF000000), (0, 1., 0xFFFFFFFF),
    (2, .6, 0x99FFFFFF), (4, 1., 0xFFFFFFFF), (7, .6, 0x99FFFFFF)])
def test_decal_colour_rule(mode, intensity, colour):
    assert prims.decal_colour(mode, intensity) == colour


def test_mode_12_colour_carries_the_tangent():
    sampler = prims.TerrainSampler(np.zeros((8, 8), dtype=np.float32))
    tangent = prims.decal_tangent_colour(sampler, decal(angle=math.pi, mode=12))
    # Observed 0x007f7f for a flat decal at 180 degrees (pass41 D3).
    assert tangent == 0x007F7F
    vertices, _, _ = prims.decal_vertices(sampler, decal(angle=math.pi, mode=12))
    assert set(vertices["colour"].tolist()) == {0xFF007F7F}


def test_batches_group_by_mode_ascending_in_map_order_and_cull_under_water():
    sampler = prims.TerrainSampler(np.zeros((12, 12), dtype=np.float32))
    decals = [decal(40, 40, mode=2), decal(80, 80, mode=0), decal(120, 120, mode=2),
              decal(160, 160, mode=1), decal(mode=None)]
    batches = prims.decal_batches(sampler, decals)
    assert [b.mode for b in batches] == [0, 1, 2]
    assert [b.sources for b in batches] == [(1,), (3,), (0, 2)]
    first, _, _ = prims.decal_vertices(sampler, decals[0])
    two = batches[2]
    assert two.indices.dtype == np.uint16 and two.indices.max() == len(two.vertices) - 1
    assert two.indices[:len(two.indices) // 2].max() == len(first) - 1
    assert two.primitive_count == len(two.indices) // 3
    dry = prims.TerrainSampler(sampler.heights, water=-5.)
    wet = prims.TerrainSampler(sampler.heights, water=5.)
    assert len(prims.decal_batches(dry, decals)) == 3 and prims.decal_batches(wet, decals) == []


def test_skipped_modes_are_reported_not_drawn():
    assert set(prims.SKIPPED_MODES) == {13}
    assert prims.DRAWN_MODES == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) and prims.HEAT_MODE == 10
    assert prims.MODE_EFFECTS[10] == "PrimHeat"
    assert prims.MODE_EFFECTS[8] == "StencilDarken" and prims.MODE_EFFECTS[9] == "StencilDarkenFinalBlur"
    assert prims.MODE_EFFECTS[7] == "PrimDiffuseAlpha" and prims.MODE_EFFECTS[13] is None


def _kernel():
    from tededit import kernel
    try:
        kernel.import_kernel_module("ted_river_passability")
    except Exception as exc:
        pytest.skip(f"kernel unavailable: {exc}")


def track(**props):
    defaults = dict(edge1_opacity=0., edge_middle=1., edge2_opacity=0., opacity=1., start_opacity=.5,
                    end_opacity=.25, segment_width=10, track_type=2, z_adjust=2., display_flags=7)
    defaults.update(props)
    return TrackInfo("W_Road.tga", ((30., 30., 0.), (60., 40., 0.), (90., 30., 0.), (120., 45., 0.)),
                     (10., 12., 14., 16.), tuple(defaults.items()))


def test_ribbon_rows_columns_alpha_and_u():
    _kernel()
    sampler = prims.TerrainSampler(np.full((10, 10), 3., dtype=np.float32))
    vertices, indices = prims.track_ribbon(sampler, track())
    rows = len(vertices) // 3
    assert rows > 3 and len(vertices) == rows * 3
    grid = vertices.reshape(rows, 3)
    np.testing.assert_array_equal(grid["uv"][:, :, 1], np.tile((0, .5, 1), (rows, 1)))
    alpha = grid["colour"] >> 24
    # Edge opacity x opacity x 255, first row x start_opacity, last row x end_opacity.
    np.testing.assert_array_equal(alpha[1:-1], np.tile((0, 255, 0), (rows - 2, 1)))
    assert alpha[0].tolist() == [0, 127, 0] and alpha[-1].tolist() == [0, 63, 0]
    assert ((grid["colour"] & 0xFFFFFF) == 0xFFFFFF).all()
    u = grid["uv"][:, 0, 0]
    assert u[0] == 0 and np.all(np.diff(u) > 0) and u[-1] == pytest.approx(1, abs=1e-6)
    np.testing.assert_array_equal(grid["uv"][:, 0, 0], grid["uv"][:, 2, 0])
    # One z per row: the centre's terrain height plus z_adjust (track_type 2).
    np.testing.assert_allclose(grid["position"][:, :, 2], 5., atol=1e-5)
    assert len(indices) == (rows - 1) * 2 * 6 and indices.dtype == np.uint16


def test_track_lines_markers_and_spline():
    _kernel()
    sampler = prims.TerrainSampler(np.zeros((10, 10), dtype=np.float32))
    t = track()
    markers = prims.track_markers(sampler, t, selected=1)
    assert len(markers) == 6 * len(t.points)
    x, y = t.points[0][:2]
    np.testing.assert_allclose(markers["position"][:6], ((x, y - 4, 2), (x, y + 4, 2), (x - 4, y, 2),
                                                        (x + 4, y, 2), (x, y, -2), (x, y, 6)))
    assert set(markers["colour"][:6].tolist()) == {prims.MARKER_COLOUR}
    assert set(markers["colour"][6:12].tolist()) == {prims.SELECTED_MARKER_COLOUR}
    built = prims.track_prims(sampler, t)
    samples, _ = prims.track_samples(t)
    assert len(built.spline) == 4 * len(samples) + 2 * (len(samples) - 1)
    hidden = prims.track_prims(sampler, track(display_flags=4))
    assert not len(hidden.markers) and not len(hidden.spline) and len(hidden.ribbon)


def test_track_texture_transform_and_address_modes():
    t = track(u_scroll=.25, v_scroll=-.5, clamp_u=1)
    matrix = prims.track_texture_transform(t, 3.)
    assert matrix[2, 0] == pytest.approx(.75) and matrix[2, 1] == pytest.approx(.5)
    np.testing.assert_array_equal(prims.track_texture_transform(track()), np.eye(4))
    assert prims.track_address_modes(t) == (3, 1)


def test_fixed_function_records():
    light = prims.d3d_light((1, .5, .25, 1), (2, 2, 2, 0), (.1, .2, .3, 1), (0, .6, -.8))
    assert len(light) == 104 and struct.unpack_from("<I", light)[0] == 3
    values = struct.unpack("<I25f", light)[1:]
    assert values[15:18] == pytest.approx((0, .6, -.8)) and values[18] == 1e6
    material = prims.d3d_material()
    assert len(material) == 68 and struct.unpack_from("<I", material, 32)[0] == 0x3E199999
    assert struct.unpack("<17f", prims.FRAME_MATERIAL) == (0, 0, 0, 1) * 4 + (1,)
    lighting = terrain_lighting(None)
    assert len(prims.prim_lights(lighting)) == 3
    before, after = prims.prim_render_states(lighting)
    states = {state: value for _, _, state, value in before + after}
    assert states[prims.RS["CULLMODE"]] == 1 and states[prims.RS["FOGENABLE"]] == 0
    assert states[prims.RS["LIGHTING"]] == 1
    _, line_after = prims.prim_render_states(lighting, lines=True)
    assert dict((s, v) for _, _, s, v in line_after)[prims.RS["LIGHTING"]] == 0
    # pass41 D5: unlit FF decal modes keep their technique's Lighting = false.
    _, unlit_after = prims.prim_render_states(lighting, unlit=True)
    assert dict((s, v) for _, _, s, v in unlit_after)[prims.RS["LIGHTING"]] == 0
    assert prims.UNLIT_DECAL_MODES == (0, 1, 2, 8)


def test_vectorized_arc_lengths_equal_the_kernel_bit_for_bit():
    _kernel()
    from tededit import kernel
    rp = kernel.import_kernel_module("ted_river_passability")
    points = [(30., 30., 1.), (60., 47., 3.), (95., 31., 2.), (120., 80., 9.), (90., 140., 0.)]
    splines = [rp._spline_coeffs([p[axis] for p in points]) for axis in range(3)]
    coefficients = np.array([[[float(v) for v in axis[k]] for axis in splines] for k in range(4)], np.float32)
    rng = np.random.default_rng(7)
    segments = rng.integers(0, 4, 120)
    ends = rng.random(120).astype(np.float32)
    ends[:4], segments[:4] = 1, np.arange(4)
    fast = prims.arc_lengths(coefficients, segments, ends)
    expected = [np.float32(float(rp._seglen(splines, int(k), rp._F(0), rp._F(float(t)))))
                for k, t in zip(segments, ends)]
    np.testing.assert_array_equal(fast, expected)


def test_non_finite_spline_fails_fast_instead_of_splitting_forever():
    coefficients = np.zeros((1, 3, 4), np.float32)
    coefficients[0, 0, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        prims.arc_lengths(coefficients, np.array([0]), np.array([1.], np.float32))


def test_large_modes_split_into_batches_and_oversized_decals_are_reported(monkeypatch):
    sampler = prims.TerrainSampler(np.zeros((12, 12), dtype=np.float32))
    decals = [decal(40 + 40 * k, 60, mode=0) for k in range(4)] + [decal(100, 160, mode=0, scale=(90., 90.))]
    sizes = [len(prims.decal_vertices(sampler, d)[0]) for d in decals]
    monkeypatch.setattr(prims, "MAX_BATCH_VERTICES", max(sizes[:4]) * 2)
    failures = []
    batches = prims.decal_batches(sampler, decals, failures=failures)
    assert [b.mode for b in batches] == [0, 0] and [b.sources for b in batches] == [(0, 1), (2, 3)]
    assert all(b.indices.max() == len(b.vertices) - 1 for b in batches)
    assert failures == [f"Decal 4 skipped: {sizes[4]} vertices exceed one 16-bit batch"]
