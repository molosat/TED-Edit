"""Editor overlays (pass48): geometry, colours, states and the overlay scene."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from editing_helpers import app  # noqa: F401

from tededit.brushes import Brush
from tededit.d3d import overlay_scene as scene_module
from tededit.d3d import overlays as ov
from tededit.d3d import prim_scene
from tededit.d3d.camera import EditorCamera, PRIM_PLANE_OFFSET, prim_projection
from tededit.controllers.object_tools import SplineOverlay
from tededit.d3d.objects_scene import GhostScene
from tededit.d3d.prims import RS, STATE_RENDER, STATE_SAMPLER, TrackPrims
from tededit.d3d.renderer import (COPY_FRAME_DRAW, D3DTS_PROJECTION, FRAME_TEXTURE, STATE_TRANSFORM, TOPOLOGY_LINES,
                                  TOPOLOGY_SCREEN, TOPOLOGY_TRIANGLES, RendererError)
from tededit.d3d.scene import WHOLE_CHUNK
from tededit.d3d.terrain_lighting import terrain_lighting
from tededit.overlay_style import HALF_RATIO, MODERN_STYLE, apply_opacity
from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui.viewport_input import ObjectOverlays
from test_d3d_scene import FakeRenderer
from test_ui_smoke import synthetic_model


# --- colours ------------------------------------------------------------------

@pytest.mark.parametrize("flags, colour", [
    (0x0, 0x00000000), (0x1, 0xFF00FF00), (0x2, 0xFFFF0000), (0x3, 0xFFFFFF00), (0x22, 0xFFFF00FF),
    (0x4, 0xFFFF00FF), (0x5, 0xFFFFFFFF), (0x8, 0xFF00FFFF), (0x10, 0x0000FFFF), (0x11, 0xFF00FFFF),
    (0x30, 0xFF00FFFF), (0x20, 0xFF0000FF), (0x21, 0xFF00FFFF), (0x80, 0xFF008000), (0x81, 0xFF00FF00),
    (0xA0, 0xFF0080FF), (0x100, 0xFFFFFFFF), (0x120, 0xFFFFFFFF), (0x102, 0xFFFF0000), (0x180, 0xFF008000)])
def test_passability_colours_follow_the_decompiled_test_order(flags, colour):
    assert int(ov.passability_colours(np.array([flags]))[0]) == colour


def test_occupied_cells_lose_clear_and_gain_obstacle():
    codes = np.array([[0x1, 0x2], [0x80, 0x100]], dtype=np.uint16)
    mask = ov.obstacle_mask(codes.shape, {(0, 0), (1, 0), (0, 1), (5, 5), (-1, 0)})
    assert mask.tolist() == [[True, True], [True, False]]
    flags = ov.overlay_flags(codes, mask)
    assert flags.tolist() == [[0x4, 0x6], [0x84, 0x100]]
    # OBSERVED on Naboo: clear and infantry-only occupied vertices draw magenta,
    # steep ones stay red (Steep is tested first).
    assert [hex(c) for c in ov.passability_colours(flags).ravel()] == [
        "0xffff00ff", "0xffff0000", "0xffff00ff", "0xffffffff"]
    assert ov.wireframe_colours(mask).tolist() == [[ov.OBSTACLE_COLOUR] * 2, [ov.OBSTACLE_COLOUR, ov.WIRE_COLOUR]]


def test_chunk_vertices_carry_the_terrain_and_overlay_colour():
    heights = np.arange(40 * 40, dtype=np.float32).reshape(40, 40)
    normals = np.zeros((40, 40, 3), dtype=np.float32)
    normals[..., 2] = 1
    colours = np.arange(40 * 40, dtype=np.uint32).reshape(40, 40)
    out = ov.chunk_vertices(heights, normals, colours, 1, 0)
    assert len(out) == 1024
    # Partial chunks clamp to the last row and column (as the terrain does).
    assert tuple(out["position"][0]) == (620., 0., heights[0, 31])
    assert tuple(out["position"][31]) == (39 * 20., 0., heights[0, 39])
    np.testing.assert_array_equal(out["uv"], out["position"][:, :2])
    assert out["colour"][1] == colours[0, 32]
    assert ov.chunk_keys((40, 40)) == [(0, 0), (1, 0), (0, 1), (1, 1)]


# --- boundary -------------------------------------------------------------------

def test_land_boundary_drapes_each_segment_above_terrain_and_water():
    heights = np.zeros((6, 6), dtype=np.float32)
    heights[1, 2] = 50.
    lines = ov.land_boundary(heights, ((20., 20.), (60., 60.)), water=5.)
    assert len(lines) == 2 * 2 * 4  # two x steps (top, bottom) then two y steps (left, right)
    first = lines["position"][:4]
    # Top (y1) first, then bottom (y0) per x step.
    assert first[:, 1].tolist() == [60., 60., 20., 20.]
    assert first[:, 0].tolist() == [20., 40., 20., 40.]
    # max(terrain at the end's cell, water) + 0.01.
    assert first[3, 2] == np.float32(50.) + np.float32(0.01)
    assert first[0, 2] == np.float32(5.) + np.float32(0.01)
    left = lines["position"][8:12]
    assert left[:, 0].tolist() == [20., 20., 60., 60.] and left[:, 1].tolist() == [20., 40., 20., 40.]
    assert set(lines["colour"].tolist()) == {ov.BOUNDARY_COLOUR}


def test_space_draws_the_extent_then_the_playable_rectangle():
    bounds = {"extent": ((-5000., -5000.), (5000., 5000.)), "playable": ((-4600., -4600.), (4600., 4600.))}
    extent, playable = ov.boundary_lines("space", bounds)
    assert extent["position"][:, :2].tolist() == [
        [-5000, -5000], [-5000, 5000], [-5000, 5000], [5000, 5000],
        [5000, -5000], [5000, 5000], [-5000, -5000], [5000, -5000]]
    assert set(extent["colour"].tolist()) == {ov.EXTENT_COLOUR}
    assert set(playable["colour"].tolist()) == {ov.BOUNDARY_COLOUR}
    assert not np.any(extent["position"][:, 2])
    assert ov.boundary_lines("land", None) == []
    assert ov.boundary_lines("land", {"playable": None}, np.zeros((2, 2))) == []


# --- blob and highlight -------------------------------------------------------------

def test_brush_blob_matches_the_traced_grid():
    heights = np.full((200, 200), 134., dtype=np.float32)
    vertices, indices = ov.brush_blob(heights, (2000.1355, 1717.8264), 10.)
    # OBSERVED trace_o_brush2: 3 x 3 vertices from (1980, 1700), two triangles per cell.
    assert len(vertices) == 9 and vertices["position"][0][:2].tolist() == [1980., 1700.]
    assert indices.tolist() == [0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4, 3, 4, 7, 3, 7, 6, 4, 5, 8, 4, 8, 7]
    assert vertices["position"][0][2] == np.float32(134.) + np.float32(.1)
    np.testing.assert_allclose(vertices["uv"][0], (-0.5067749, -0.39131927), atol=1e-5)
    assert set(vertices["colour"].tolist()) == {ov.BLOB_COLOUR}


def test_brush_blob_clamps_to_the_map_and_vanishes_outside():
    heights = np.zeros((6, 6), dtype=np.float32)
    vertices, _ = ov.brush_blob(heights, (5., 5.), 30.)
    assert vertices["position"][:, 0].min() == 0 and vertices["position"][:, 0].max() == 40.
    for centre in ((-500., -500.), (float("nan"), 0.)):
        assert len(ov.brush_blob(heights, centre, 30.)[1]) == 0
    assert len(ov.brush_blob(heights, (40., 40.), 0.)[1]) == 0


def test_brush_blob_takes_one_column_past_an_exact_multiple():
    # DECOMPILED FUN_1400b7400: floor((c + r) * 0.05) + 1, so a square ending
    # on a grid line still takes the next column (ceil would stop on it).
    heights = np.zeros((20, 20), dtype=np.float32)
    vertices, _ = ov.brush_blob(heights, (100., 100.), 20.)
    xs = sorted(set(vertices["position"][:, 0].tolist()))
    assert xs == [80., 100., 120., 140.]
    # At the far edge TED-Edit stops at the last grid vertex (the editor adds
    # one off-map column, a recorded deviation).
    vertices, _ = ov.brush_blob(heights, (370., 370.), 20.)
    assert vertices["position"][:, 0].max() == 380.


def test_editor_height_is_the_clamped_float32_bilinear():
    heights = np.array([[0., 10.], [20., 40.]], dtype=np.float32)
    assert ov.editor_height(heights, np.float32(10.), np.float32(10.)) == np.float32(17.5)
    # Past the grid the corners clamp and the edge height holds.
    assert ov.editor_height(heights, np.float32(500.), np.float32(-30.)) == np.float32(10.)


def test_range_rings_follow_the_traced_segments():
    # OBSERVED trace_c_ranges2: 72 five-degree segments per ring, the second
    # end turned by five degrees, z = max(terrain + 1, water + 1) per end.
    heights = np.full((200, 200), 30., dtype=np.float32)
    rings = ov.range_rings([((2000., 2000., 0.), 240.), ((1000., 1000., 0.), 740.)], heights, water=50.)
    assert len(rings) == 288 and set(rings["colour"].tolist()) == {ov.RANGE_COLOUR}
    first = rings["position"][:144]
    np.testing.assert_allclose(first[0], (2240., 2000., 51.), atol=1e-3)
    np.testing.assert_allclose(first[1], (2000. + 240. * np.cos(np.radians(5)), 2000. + 240. * np.sin(np.radians(5)), 51.),
                               atol=1e-3)
    np.testing.assert_allclose(first[1], first[2], atol=1e-3)     # segments chain
    np.testing.assert_allclose(np.hypot(*(first[:, :2] - 2000.).T), 240., atol=1e-3)
    land = ov.range_rings([((2000., 2000., 0.), 100.)], heights, water=0.)
    assert set(land["position"][:, 2].tolist()) == {31.}
    # Space: the object's z; nothing for a zero or non-finite radius.
    space = ov.range_rings([((0., 0., -40.), 50.), ((0., 0., 0.), 0.), ((0., 0., 0.), float("nan"))])
    assert len(space) == 144 and set(space["position"][:, 2].tolist()) == {-40.}
    assert len(ov.range_rings([])) == 0


def test_selection_quad_is_twice_the_box_extent():
    vertices, indices = ov.selection_quad((1934.43, 1934.12, 157.32), (34.81, 32.91, 25.16))
    size = float(ov.selection_size((34.81, 32.91, 25.16)))
    assert size == pytest.approx(108.2188, abs=1e-3)
    assert vertices["position"][0].tolist() == pytest.approx([1934.43 - size / 2, 1934.12 - size / 2, 157.32], abs=1e-3)
    assert vertices["uv"].tolist() == [[0, 1], [1, 1], [1, 0], [0, 0]]
    assert indices.tolist() == [0, 1, 2, 0, 2, 3]
    assert float(ov.selection_size((0, 0, 0))) == pytest.approx(2 * np.sqrt(300.))
    # A SELECTABLE type's Scale_Factor x Select_Box_Scale above 1 replaces it
    # (DECOMPILED FUN_14007a2a0; OBSERVED 48 for an AT-ST, trace_c_select_atst).
    assert float(ov.selection_size((34.81, 32.91, 25.16), 48.)) == 48.
    assert float(ov.selection_size((0, 0, 0), 1.)) == pytest.approx(2 * np.sqrt(300.))
    assert ov.selection_quad((0., 0., 0.), (1., 1., 1.), 48.)[0]["position"][0].tolist()[:2] == [-24., -24.]


# --- states and projection --------------------------------------------------------------

def test_overlay_states_reproduce_the_traced_engine_states():
    lighting = terrain_lighting(None)
    lighting = replace(lighting, fog_enabled=True)
    solid = ov.expected_render_states(ov.passability_states(lighting))
    assert solid["CULLMODE"] == 2 and solid["COLORWRITEENABLE"] == 7 and solid["FOGENABLE"] == 1
    assert "COLORVERTEX" not in solid and "ZFUNC" not in solid
    assert ov.expected_render_states(ov.passability_states(lighting, fog=False))["FOGENABLE"] == 0
    assert ov.expected_render_states(ov.passability_states(lighting, wire=True))["AMBIENTMATERIALSOURCE"] == 1
    before, after = ov.boundary_states(lighting)
    assert ov.expected_render_states(before)["COLORWRITEENABLE"] == 15
    assert ov.expected_render_states(after) == {"FOGENABLE": 0, "LIGHTING": 0}
    blob, _ = ov.blob_states(lighting)
    selection, _ = ov.blob_states(lighting, selection=True)
    assert (STATE_SAMPLER, 0, 1, 3) in blob and (STATE_SAMPLER, 0, 1, 1) in selection
    assert ov.expected_render_states(blob)["COLORWRITEENABLE"] == 7
    assert ov.expected_render_states(selection)["COLORWRITEENABLE"] == 15


def test_prim_projection_is_the_traced_depth_biased_one():
    camera = EditorCamera((0, 0, 0), 34, 0, 900)
    p = prim_projection(camera, 640, 480)
    # OBSERVED on every prim draw: P[2][2] -1.0000217, P[3][2] -1.3000282 (near 1.3).
    assert p[2, 2] == pytest.approx(-1.0000217, abs=1e-6) and p[3, 2] == pytest.approx(-1.3000282, abs=1e-6)
    assert camera.near + PRIM_PLANE_OFFSET == pytest.approx(1.3)
    # DECOMPILED (pass51): the bias adds 0.3 to near and far, so a space camera
    # (near 10) draws its prims from 10.3, not 13.
    from dataclasses import replace
    space = prim_projection(replace(camera, near=10., far=100000.), 640, 480)
    assert -space[3, 2] / -space[2, 2] == pytest.approx(10.3, rel=1e-5)


# --- picking ----------------------------------------------------------------------------

def test_view_ray_and_terrain_picking():
    heights = np.zeros((51, 51), dtype=np.float32)
    heights[:, 25:] = np.linspace(0, 200, 26)[None, :]
    camera = EditorCamera((500, 500, 0), 45, 30, 800)
    _, view, projection = camera.matrices(640, 480)
    for target in ((500., 500.), (700., 300.)):
        z = float(ov._bilinear(heights.astype(np.float64), np.array([target[0]]), np.array([target[1]]))[0])
        clip = np.array((*target, z, 1.)) @ view @ projection
        px, py = (clip[0] / clip[3] + 1) * 320, (1 - clip[1] / clip[3]) * 240
        origin, direction = ov.view_ray(camera, 640, 480, px, py)
        hit = ov.pick_terrain(heights, origin, direction)
        assert hit is not None and np.allclose(hit[:2], target, atol=0.5)
    assert ov.pick_terrain(heights, np.array((500., 500., 1000.)), np.array((0., 0., 1.))) is None


def test_pick_boxes_takes_the_nearest_box_on_the_ray():
    boxes = [((0., 0., 0.), (5., 5., 5.)), ((0., 0., 50.), (5., 5., 5.)), ((100., 0., 0.), (5., 5., 5.))]
    assert ov.pick_boxes((0., 0., 100.), (0., 0., -1.), boxes) == 1
    assert ov.pick_boxes((50., 50., 100.), (0., 0., -1.), boxes) is None
    # A point box still picks within a unit extent.
    assert ov.pick_boxes((0., 0., 10.), (0., 0., -1.), [((0., 0., 0.), (0., 0., 0.))]) == 0


# --- overlay scene ------------------------------------------------------------------

class OverlayRenderer(FakeRenderer):
    def __init__(self):
        super().__init__()
        self.effect_passes = {}
        self.fail_meshes = 0

    def set_effect_pass(self, effect, pass_index=-1):
        self.effect_passes[effect] = pass_index

    def set_prim_mesh(self, vertices, fvf, indices=None):
        if self.fail_meshes:
            self.fail_meshes -= 1
            raise RendererError("CreateVertexBuffer failed", status=self.fail_status)
        return super().set_prim_mesh(vertices, fvf, indices)

    def load_texture(self, data):
        resource = self._id()
        self.texture_data[resource] = data
        return resource


def land_document():
    return SimpleNamespace(kind="land", tree=None)


def overlay_scene(monkeypatch, model=None, texture=b"ring"):
    renderer = OverlayRenderer()
    loaded = []
    library = SimpleNamespace(resolve=lambda name: loaded.append(name) or SimpleNamespace(data=b"effect"))
    scene = scene_module.OverlayScene(renderer, library)
    monkeypatch.setattr(ov, "map_bounds", lambda document: {"playable": ((40., 40.), (200., 160.))})
    model = model or replace(synthetic_model(), heights=np.zeros((40, 40), dtype=np.float32),
                             passability=np.ones((40, 40), dtype=np.uint16))
    scene.set_model(model)
    scene.set_document(land_document())
    scene.set_texture_bytes({scene_module.BRUSH_TEXTURE_KEY: texture, scene_module.HIGHLIGHT_TEXTURE_KEY: b"select"}
                            if texture is not None else {})
    return scene, renderer, loaded


CAMERA = EditorCamera((200, 200, 0), 34, 70, 460)
SPLINE_VIEWPORT_PX = (640, 480)
SPLINE_POINTS_WORLD = ((100.0, 120.0, 5.0), (200.0, 200.0, 5.0), (280.0, 180.0, 5.0))
DRAW_MESH_INDEX = 1
DRAW_START_INDEX = 2
DRAW_COUNT_INDEX = 3
DRAW_AFTER_PRESET_INDEX = 6
DRAW_TOPOLOGY_INDEX = 8
TRIANGLE_VERTICES = 3
D3D_COLOUR_CHANNEL_MAX = 255
ARGB_ALPHA_SHIFT = 24
DRAW_TEXTURE_INDEX = 7
D3DBLEND_SRCALPHA = 5
D3DBLEND_INVSRCALPHA = 6
D3DBLEND_DESTALPHA = 7
D3DBLEND_INVDESTALPHA = 8
D3DRS_BLENDFACTOR = 193
D3DCOLORWRITE_RGB = 7
D3DCOLORWRITE_ALPHA = 8
SCREEN_RADIUS_TOLERANCE_PX = 0.001
GHOST_OPACITY_RATIO = 0.65
LEGACY_BRUSH_CENTRE = (120.0, 100.0, 0.0)
LEGACY_BRUSH_RADIUS_WORLD = 50.0
SELECTION_EXTENTS_WORLD = (20.0, 10.0, 5.0)
PLAYABLE_CORNER_WORLD = (40.0, 40.0)
TEXTURE_TRANSPARENT_EDGE_UV = 0.25


def test_modern_spline_uploads_only_screen_triangles(monkeypatch: pytest.MonkeyPatch) -> None:
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    active_index = 1
    spline = SplineOverlay(SPLINE_POINTS_WORLD, SPLINE_POINTS_WORLD, active_index=active_index)
    scene.set_object_overlays(ObjectOverlays(spline=spline))
    scene.set_overlay_style("modern")
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    draw, = scene.object_draws
    assert draw[DRAW_TOPOLOGY_INDEX] == TOPOLOGY_SCREEN
    rows, _fvf, indices = renderer.prim_meshes[draw[DRAW_MESH_INDEX]]
    assert indices is None
    assert draw[DRAW_START_INDEX] == 0
    assert draw[DRAW_COUNT_INDEX] * TRIANGLE_VERTICES == len(rows)
    assert not rows["position"][:, -1].any()
    states: dict[str, int] = ov.expected_render_states(
        renderer.state_presets[draw[DRAW_AFTER_PRESET_INDEX]]
    )
    assert states["ZENABLE"] == states["ZWRITEENABLE"] == 0
    assert {MODERN_STYLE.neutral_argb, MODERN_STYLE.active_argb} <= set(rows["colour"])


def test_modern_brush_and_selection_replace_legacy_quads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    scene.set_brush(LEGACY_BRUSH_CENTRE, LEGACY_BRUSH_RADIUS_WORLD)
    scene.set_selection(((LEGACY_BRUSH_CENTRE, SELECTION_EXTENTS_WORLD),))
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    (legacy_brush,) = scene.brush_draws
    legacy_selection = scene.selection_draws[0]
    legacy_rows: tuple[bytes, ...] = tuple(
        renderer.prim_meshes[draw[DRAW_MESH_INDEX]][0].tobytes()
        for draw in (legacy_brush, legacy_selection)
    )
    scene.set_overlay_style("modern")
    scene.set_modern_brush(
        LEGACY_BRUSH_CENTRE, Brush(radius=LEGACY_BRUSH_RADIUS_WORLD), None
    )
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    assert not scene.brush_draws and not scene.selection_draws
    (modern,) = scene.ground_screen_draws
    rows, _fvf, _indices = renderer.prim_meshes[modern[DRAW_MESH_INDEX]]
    assert {MODERN_STYLE.neutral_argb, MODERN_STYLE.active_argb} <= set(rows["colour"])
    scene.set_overlay_style("legacy")
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    (legacy_brush,) = scene.brush_draws
    restored: tuple[bytes, ...] = tuple(
        renderer.prim_meshes[draw[DRAW_MESH_INDEX]][0].tobytes()
        for draw in (legacy_brush, scene.selection_draws[0])
    )
    assert restored == legacy_rows


def test_d3d_outside_dim_maps_playable_corner_to_clear_texel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    scene.set_overlay_style("modern")
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    assert not scene.outside_dim_draws
    scene.set_outside_dim_visible(True)
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    first_band = scene.outside_dim_draws[0]
    assert first_band[DRAW_TOPOLOGY_INDEX] == TOPOLOGY_TRIANGLES
    rows, _fvf, indices = renderer.prim_meshes[first_band[DRAW_MESH_INDEX]]
    assert indices is not None
    corner: np.ndarray = np.all(
        rows["position"][:, :2] == PLAYABLE_CORNER_WORLD, axis=1
    )
    assert corner.any()
    assert (rows[corner]["uv"] == TEXTURE_TRANSPARENT_EDGE_UV).all()
    assert not rows["position"][:, -1].any()
    scene.set_overlay_style("legacy")
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    assert not scene.outside_dim_draws


@pytest.mark.parametrize("ratio", [1.5, 2.0])
def test_d3d_spline_handle_radius_scales_with_dpi(monkeypatch: pytest.MonkeyPatch, ratio: float) -> None:
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    spline = SplineOverlay(points=(SPLINE_POINTS_WORLD[1],))
    scene.set_object_overlays(ObjectOverlays(spline=spline), ratio)
    scene.set_overlay_style("modern")
    width_px, height_px = (round(size * ratio) for size in SPLINE_VIEWPORT_PX)
    scene.sync(CAMERA, width_px, height_px)
    draw, = scene.object_draws
    rows, _fvf, _indices = renderer.prim_meshes[draw[DRAW_MESH_INDEX]]
    span_px: float = np.ptp(rows["position"][:, 0]) * width_px * HALF_RATIO
    radius_px: float = span_px * HALF_RATIO
    expected_px: float = (MODERN_STYLE.handle_radius_px + MODERN_STYLE.feather_px) * ratio
    assert radius_px == pytest.approx(expected_px, abs=SCREEN_RADIUS_TOLERANCE_PX)


def test_overlay_style_switch_invalidates_cache_and_restores_legacy_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    spline = SplineOverlay(SPLINE_POINTS_WORLD, SPLINE_POINTS_WORLD)
    state = ObjectOverlays(spline=spline)
    scene.set_object_overlays(state)
    scene.set_overlay_style("modern")
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    modern_key = scene._object_key
    scene.set_overlay_style("legacy")
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    assert scene._object_key != modern_key
    draw, = scene.object_draws
    assert draw[DRAW_TOPOLOGY_INDEX] == TOPOLOGY_LINES
    rows, _fvf, _indices = renderer.prim_meshes[draw[DRAW_MESH_INDEX]]
    expected = ov.object_overlay_lines(state, scene._object_geometry)
    assert rows.tobytes() == expected.tobytes()
    with pytest.raises(ValueError, match="Unknown overlay style"):
        scene.set_overlay_style("classic")


@pytest.mark.parametrize("uses_model", [False, True])
def test_modern_spline_draws_preview_markers_with_or_without_models(
    monkeypatch: pytest.MonkeyPatch, uses_model: bool
) -> None:
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    spline = SplineOverlay(ghosts=((1, SPLINE_POINTS_WORLD[0], 0.0),))
    scene.set_object_overlays(
        ObjectOverlays(spline=spline), ghost_marker=not uses_model
    )
    scene.set_overlay_style("modern")
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    draw, = scene.object_draws
    assert draw[DRAW_TOPOLOGY_INDEX] == TOPOLOGY_SCREEN
    rows, _fvf, _indices = renderer.prim_meshes[draw[DRAW_MESH_INDEX]]
    assert apply_opacity(MODERN_STYLE.neutral_argb, MODERN_STYLE.ghost_opacity_ratio) in rows["colour"]
    assert apply_opacity(MODERN_STYLE.outline_argb, MODERN_STYLE.ghost_opacity_ratio) in rows["colour"]


@pytest.mark.parametrize("texel_alpha", [0.0, 0.6, 1.0])
def test_spline_ghost_opacity_scales_material_alpha(
    monkeypatch: pytest.MonkeyPatch, texel_alpha: float
) -> None:
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    renderer.back_buffer_alpha = False
    ghosts = GhostScene(renderer, scene.effects)
    material_draw = (1, 1, 0, 1, -1, -1, -1, -1, TOPOLOGY_TRIANGLES, -1)
    ghosts._lists[1].append(material_draw)
    ghosts.set_opacity(MODERN_STYLE.ghost_opacity_ratio)
    ghosts.sync_preview(*SPLINE_VIEWPORT_PX)
    copy, draw, composite = ghosts.preview_draws
    assert copy == COPY_FRAME_DRAW
    preset = renderer.state_presets[draw[DRAW_AFTER_PRESET_INDEX]]
    states = {state: value for family, _stage, state, value in preset if family == STATE_RENDER}
    assert (states[RS["SRCBLEND"]], states[RS["DESTBLEND"]]) == (D3DBLEND_SRCALPHA, D3DBLEND_INVSRCALPHA)
    assert composite[DRAW_TEXTURE_INDEX] == FRAME_TEXTURE
    assert composite[DRAW_TOPOLOGY_INDEX] == TOPOLOGY_SCREEN
    rows, _fvf, _indices = renderer.prim_meshes[composite[DRAW_MESH_INDEX]]
    restore_alpha = (int(rows["colour"][0]) >> ARGB_ALPHA_SHIFT) / D3D_COLOUR_CHANNEL_MAX
    background = 0.2
    foreground = 0.9
    material_pixel = foreground * texel_alpha + background * (1 - texel_alpha)
    composed_pixel = material_pixel * (1 - restore_alpha) + background * restore_alpha
    expected_alpha = texel_alpha * MODERN_STYLE.ghost_opacity_ratio
    assert composed_pixel == pytest.approx(
        foreground * expected_alpha + background * (1 - expected_alpha),
        abs=1 / D3D_COLOUR_CHANNEL_MAX,
    )
    ghosts.set_opacity(1.0)
    assert ghosts.preview_draws == [material_draw]


@pytest.mark.usefixtures("app")
@pytest.mark.parametrize("style", ["legacy", "modern"])
def test_d3d_draws_guides_after_post_processing_in_editor_order(
    monkeypatch: pytest.MonkeyPatch, style: str,
) -> None:
    from tededit.d3d.renderer import CLEAR_DEPTH_DRAW

    scene, _renderer, _loaded = overlay_scene(monkeypatch)
    spline: SplineOverlay = SplineOverlay(
        SPLINE_POINTS_WORLD, SPLINE_POINTS_WORLD, active_index=1
    )
    state: ObjectOverlays = ObjectOverlays(spline=spline, ruler=SPLINE_POINTS_WORLD[:2])
    if style == "modern":
        # The ruler now draws on screen. A prefab fallback still exercises the world-line pass.
        state = replace(state, prefab_ghosts=((1, SPLINE_POINTS_WORLD[0], 0.0),))
    scene.set_object_overlays(state, ghost_marker=style == "modern")
    scene.set_overlay_style(style)
    scene.sync(CAMERA, *SPLINE_VIEWPORT_PX)
    scene._feature_meshes = [(1, 1)]
    scene._marker_meshes = [(2, 1)]
    world_draws: list[tuple[int, ...]] = [
        draw for draw in scene.object_draws if draw[DRAW_TOPOLOGY_INDEX] != TOPOLOGY_SCREEN
    ]
    screen_draws: list[tuple[int, ...]] = [
        draw for draw in scene.object_draws if draw[DRAW_TOPOLOGY_INDEX] == TOPOLOGY_SCREEN
    ]
    assert world_draws
    assert bool(screen_draws) is (style == "modern")
    view: D3DTerrainView = D3DTerrainView()
    try:
        view._scene = SimpleNamespace(draws=[])
        view._overlays = scene
        view._post = SimpleNamespace(draws=lambda _heat: [CLEAR_DEPTH_DRAW])
        expected_tail: list[tuple[int, ...]] = [
            CLEAR_DEPTH_DRAW,
            *scene.boundary_draws,
            *world_draws,
            *scene.feature_draws,
            *scene.ground_screen_draws,
            *screen_draws,
            *scene.compass_draws,
        ]
        assert view._scene_draws()[-len(expected_tail) :] == expected_tail
    finally:
        view._post = None
        view.close()


def test_overlapping_spline_ghost_materials_each_scale_their_alpha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, renderer, _loaded = overlay_scene(monkeypatch)
    renderer.back_buffer_alpha = True
    ghosts = GhostScene(renderer, scene.effects)
    first = (1, 1, 0, 1, -1, -1, -1, -1, TOPOLOGY_TRIANGLES, -1)
    second = (2, *first[1:])
    ghosts._lists[1].extend((first, second))
    ghosts.set_opacity(MODERN_STYLE.ghost_opacity_ratio)
    ghosts.sync_preview(*SPLINE_VIEWPORT_PX)
    alpha_first, colour_first, alpha_second, colour_second = ghosts.preview_draws
    pixel = 0.2
    samples = ((first, alpha_first, colour_first, 0.6, 0.9),
               (second, alpha_second, colour_second, 0.8, 0.4))
    for material, alpha_draw, colour_draw, texel_alpha, texel_colour in samples:
        assert alpha_draw[:DRAW_AFTER_PRESET_INDEX] == material[:DRAW_AFTER_PRESET_INDEX]
        assert colour_draw[:DRAW_AFTER_PRESET_INDEX] == material[:DRAW_AFTER_PRESET_INDEX]
        alpha_states = {state: value for family, _stage, state, value
                        in renderer.state_presets[alpha_draw[DRAW_AFTER_PRESET_INDEX]] if family == STATE_RENDER}
        colour_states = {state: value for family, _stage, state, value
                         in renderer.state_presets[colour_draw[DRAW_AFTER_PRESET_INDEX]] if family == STATE_RENDER}
        assert alpha_states[RS["COLORWRITEENABLE"]] == D3DCOLORWRITE_ALPHA
        assert colour_states[RS["COLORWRITEENABLE"]] == D3DCOLORWRITE_RGB
        assert (colour_states[RS["SRCBLEND"]], colour_states[RS["DESTBLEND"]]) == (
            D3DBLEND_DESTALPHA, D3DBLEND_INVDESTALPHA
        )
        opacity = (alpha_states[D3DRS_BLENDFACTOR] >> ARGB_ALPHA_SHIFT) / D3D_COLOUR_CHANNEL_MAX
        coverage = texel_alpha * opacity
        pixel = texel_colour * coverage + pixel * (1 - coverage)
    first_coverage: float = 0.6 * GHOST_OPACITY_RATIO
    second_coverage: float = 0.8 * GHOST_OPACITY_RATIO
    first_pixel: float = 0.9 * first_coverage + 0.2 * (1 - first_coverage)
    expected: float = 0.4 * second_coverage + first_pixel * (1 - second_coverage)
    assert pixel == pytest.approx(expected, abs=1 / D3D_COLOUR_CHANNEL_MAX)


def test_passability_replaces_the_terrain_with_solid_then_wire_chunks(monkeypatch):
    scene, renderer, loaded = overlay_scene(monkeypatch)
    scene.sync(CAMERA, 640, 480)
    assert scene.terrain_draws == [] and not scene.replaces_terrain
    scene.set_terrain_overlay(passability=True)
    scene.set_obstacles({(3, 3)})
    scene.sync(CAMERA, 640, 480)
    draws = scene.terrain_draws
    assert len(draws) == 8 and scene.replaces_terrain
    solid, wire = draws[:4], draws[4:]
    assert {renderer.effect_passes[d[0]] for d in solid} == {0} and {renderer.effect_passes[d[0]] for d in wire} == {1}
    assert [d[1] for d in solid] == [d[1] for d in wire]
    assert {d[5] for d in solid} == {scene_module.PRESET_PASS_SOLID}
    assert {d[5] for d in wire} == {scene_module.PRESET_PASS_WIRE}
    assert all(d[3] == 1922 and d[8] == TOPOLOGY_TRIANGLES for d in draws)
    vertices, fvf, indices = renderer.prim_meshes[solid[0][1]]
    np.testing.assert_array_equal(indices, WHOLE_CHUNK)
    assert vertices["colour"][3 * 32 + 3] == 0xFFFF00FF and vertices["colour"][0] == 0xFF00FF00
    effect = solid[0][0]
    np.testing.assert_array_equal(renderer.values[effect, "materialDiffuse"], ov.PASSABILITY_DIFFUSE)
    assert loaded.count(ov.PASSABILITY_EFFECT) == 2
    # Fog follows the mode: on for View Passability, off for Wireframe alone.
    fog = (STATE_RENDER, 0, RS["FOGENABLE"], 0)
    assert fog not in renderer.state_presets[scene_module.PRESET_PASS_SOLID] or not scene.lighting.fog_enabled
    scene.set_terrain_overlay(wireframe=True)
    scene.sync(CAMERA, 640, 480)
    assert fog in renderer.state_presets[scene_module.PRESET_PASS_SOLID]
    vertices, _, _ = renderer.prim_meshes[scene.terrain_draws[0][1]]
    assert vertices["colour"][0] == ov.WIRE_COLOUR
    # Both on: passability colours, fog off (Wireframe wins, OBSERVED trace_c_passwire).
    scene.set_terrain_overlay(passability=True, wireframe=True)
    scene.sync(CAMERA, 640, 480)
    assert fog in renderer.state_presets[scene_module.PRESET_PASS_SOLID]
    assert fog in renderer.state_presets[scene_module.PRESET_PASS_WIRE]
    vertices, _, _ = renderer.prim_meshes[scene.terrain_draws[0][1]]
    assert vertices["colour"][3 * 32 + 3] == 0xFFFF00FF


def test_a_passability_edit_reuploads_only_the_changed_chunk(monkeypatch):
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_terrain_overlay(passability=True)
    scene.sync(CAMERA, 640, 480)
    before = [d[1] for d in scene.terrain_draws[:4]]
    model = scene._model
    passability = model.passability.copy()
    passability[35, 35] = 0x2
    scene.set_model(replace(model, passability=passability))
    scene.sync(CAMERA, 640, 480)
    after = [d[1] for d in scene.terrain_draws[:4]]
    assert sum(a != b for a, b in zip(before, after)) == 1
    assert ("mesh", before[3]) in renderer.released
    # The blob follows the cursor without touching the chunk meshes.
    meshes = len(renderer.prim_meshes)
    scene.set_brush((100., 100.), 30.)
    scene.sync(CAMERA, 640, 480)
    scene.set_brush((140., 100.), 30.)
    scene.sync(CAMERA, 640, 480)
    assert len(renderer.prim_meshes) == meshes + 2
    assert [d[1] for d in scene.terrain_draws[:4]] == after


def test_brush_selection_and_boundary_draws(monkeypatch):
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_brush((100., 100.), 30.)
    scene.set_selection([((60., 60., 5.), (10., 10., 10.)), ((120., 60., 5.), (0., 0., 0.))])
    scene.sync(CAMERA, 640, 480)
    blob, = scene.brush_draws
    assert blob[5:8] == (scene_module.PRESET_BLOB, scene_module.PRESET_BLOB_AFTER, blob[7])
    # OBSERVED: the blob samples EDITOR_SELECT_OVERLAY, the highlight SELECT_OVERLAY.
    assert renderer.texture_data[blob[7]] == b"ring"
    assert prim_scene.PRIM_PROJECTION_STATE in renderer.state_presets[scene_module.PRESET_BLOB]
    np.testing.assert_allclose(renderer.texture_transforms[prim_scene.PRIM_PROJECTION],
                               prim_projection(CAMERA, 640, 480))
    selection = scene.selection_draws
    assert [d[2] for d in selection] == [0, 0, 6, 6] and all(d[3] == 2 for d in selection)
    assert {renderer.texture_data[d[7]] for d in selection} == {b"select"}
    assert {d[5] for d in selection} == {scene_module.PRESET_SELECTION}
    boundary, = scene.boundary_draws
    assert boundary[8] == TOPOLOGY_LINES and boundary[5:7] == (scene_module.PRESET_BOUNDARY,
                                                                 scene_module.PRESET_BOUNDARY_AFTER)
    lines, fvf, _ = renderer.prim_meshes[boundary[1]]
    assert boundary[3] == len(lines) // 2 and set(lines["colour"].tolist()) == {ov.BOUNDARY_COLOUR}
    # View > Show Object Ranges: one more line draw after the boundary, same states.
    scene.set_ranges([((100., 100., 0.), 60.), ((300., 300., 0.), 40.)])
    scene.sync(CAMERA, 640, 480)
    boundary2, rings = scene.boundary_draws
    assert boundary2 == boundary and rings[5:9] == boundary[5:9] and rings[3] == 144
    lines, _, _ = renderer.prim_meshes[rings[1]]
    assert len(lines) == 288 and set(lines["colour"].tolist()) == {ov.RANGE_COLOUR}
    mesh = rings[1]
    # Unchanged rings keep their mesh and read the water level (a document
    # read) only when they rebuild: a new model or document.
    reads = []
    real_water = scene._water
    scene._water = lambda: reads.append(1) or real_water()
    for _ in range(3):
        scene.set_ranges(scene._ranges_source)
        scene.sync(CAMERA, 640, 480)
    assert scene.boundary_draws[1][1] == mesh and reads == []
    scene.set_model(replace(scene._model))
    scene.sync(CAMERA, 640, 480)
    assert reads and scene.boundary_draws[1][1] != mesh   # (the boundary rebuild reads it too)
    mesh = scene.boundary_draws[1][1]
    scene.set_boundary_visible(False)
    assert scene.boundary_draws == []
    scene.set_boundary_visible(True)
    scene.set_ranges(())
    scene.sync(CAMERA, 640, 480)
    lone, = scene.boundary_draws        # the boundary alone (rebuilt for the new model)
    assert lone[3] == boundary[3] and ("mesh", mesh) in renderer.released
    scene.set_boundary_visible(False)
    scene.set_brush(None)
    scene.set_selection(())
    scene.sync(CAMERA, 640, 480)
    assert scene.brush_draws == [] and scene.selection_draws == []
    assert not scene.failures


def test_overlay_failures_are_reported_and_a_pending_reset_propagates(monkeypatch):
    scene, renderer, _ = overlay_scene(monkeypatch, texture=None)
    scene.set_brush((100., 100.), 30.)
    scene.sync(CAMERA, 640, 480)
    assert any("editor_select_overlay.tga" in f for f in scene.failures)
    assert not any("select_overlay.tga" in f and "editor_" not in f for f in scene.failures)
    assert renderer.texture_data[scene.brush_draws[0][7]][2] == 2  # the white fallback TGA
    # A failed chunk is skipped and reported on every sync; terrain draws stay.
    scene.set_terrain_overlay(passability=True)
    renderer.fail_meshes, renderer.fail_status = 1, -1
    scene.sync(CAMERA, 640, 480)
    assert len(scene.terrain_draws) == 6 and any("Overlay chunk" in f for f in scene.failures)
    scene.sync(CAMERA, 640, 480)
    assert any("Overlay chunk" in f for f in scene.failures)
    # A pending device reset is not an item failure: it propagates, and the
    # overlay stays dirty for the retry.
    scene.set_obstacles({(1, 1)})
    renderer.fail_meshes, renderer.fail_status = 1, -4
    with pytest.raises(RendererError):
        scene.sync(CAMERA, 640, 480)
    assert scene._terrain_dirty
    scene.sync(CAMERA, 640, 480)
    assert len(scene.terrain_draws) == 8


def test_a_missing_overlay_effect_keeps_the_terrain(monkeypatch):
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.effects = SimpleNamespace(resolve=lambda name: (_ for _ in ()).throw(FileNotFoundError(name)))
    scene.set_terrain_overlay(passability=True)
    scene.sync(CAMERA, 640, 480)
    assert scene.terrain_draws == [] and not scene.replaces_terrain
    assert any("TerrainPassability" in f for f in scene.failures)


def test_preset_ids_do_not_collide_across_scenes():
    from tededit.d3d import objects_scene, post, scene, shadows, sky_scene, water_scene
    ids = [scene.TERRAIN_PRESET, prim_scene.PRESET_TRIANGLES, prim_scene.PRESET_TRIANGLES_AFTER,
           prim_scene.PRESET_LINES, prim_scene.PRESET_LINES_AFTER, prim_scene.PRESET_UNLIT_AFTER,
           water_scene.WATER_PRESET, water_scene.REFLECTION_PRESET, water_scene.REFRACTION_PRESET,
           objects_scene.OBJECT_PRESET, objects_scene.OBJECT_TRANSPARENT_PRESET, objects_scene.OBJECT_HEAT_PRESET,
           sky_scene.SKY_PRESET, sky_scene.SKY_CUBE_PRESET, sky_scene.SKY_REFLECTION_PRESET,
           sky_scene.SKY_BACKGROUND_POST, sky_scene.SKY_OPAQUE_PRESET, shadows.DARKEN_PRESET, post.HEAT_PRESET,
           scene_module.PRESET_PASS_SOLID, scene_module.PRESET_PASS_WIRE, scene_module.PRESET_BOUNDARY,
           scene_module.PRESET_BOUNDARY_AFTER, scene_module.PRESET_BLOB, scene_module.PRESET_BLOB_AFTER,
           scene_module.PRESET_SELECTION, scene_module.PRESET_SHAPE_XRAY_AFTER]
    assert len(ids) == len(set(ids)) and max(ids) < prim_scene.PRESET_FIRST_TRACK


# --- the Tracks tool ------------------------------------------------------------------

def test_tracks_tool_shows_the_current_track_and_selected_point(monkeypatch):
    from test_d3d_prim_scene import kernel_or_skip, scene_with, track
    kernel_or_skip()
    tracks = [replace(track("W_Road.tga", 0), properties=tuple(
        (k, 4 if k == "display_flags" else v) for k, v in track("W_Road.tga", 0).properties)),
        track("W_Road.tga", 80)]
    scene, renderer, _, model = scene_with((), tracks)
    effects = {v: k for k, v in scene._effects.items()}
    # File flags: track 1 (drawn first) shows markers, ribbon and spline; track 0 the ribbon.
    assert [effects[d[0]] for d in scene.draws] == ["PrimOpaque", "PrimDiffuseAlpha", "PrimOpaque", "PrimDiffuseAlpha"]
    scene.set_track_tool(True, 0, 2)
    scene.sync(CAMERA, 640, 480)
    assert [effects[d[0]] for d in scene.draws] == ["PrimDiffuseAlpha", "PrimOpaque", "PrimDiffuseAlpha", "PrimOpaque"]
    markers = renderer.prim_meshes[scene.draws[1][1]][0]
    colours = markers["colour"][:len(tracks[0].points) * 6].reshape(-1, 6)[:, 0]
    assert colours.tolist() == [0xFFFF00FF, 0xFFFF00FF, 0xFFFFFF00, 0xFFFF00FF]
    # The map's own flags are never changed.
    assert dict(model.tracks[0].properties)["display_flags"] == 4
    scene.set_track_tool(False)
    scene.sync(CAMERA, 640, 480)
    assert len(scene.draws) == 4 and effects[scene.draws[0][0]] == "PrimOpaque"


def test_prims_draw_with_the_depth_biased_projection():
    from test_d3d_prim_scene import decal, scene_with
    scene, renderer, _, _ = scene_with([decal(60, 60, 0)])
    preset = renderer.state_presets[prim_scene.PRESET_TRIANGLES]
    assert (STATE_TRANSFORM, 0, D3DTS_PROJECTION, prim_scene.PRIM_PROJECTION) in preset
    assert (STATE_TRANSFORM, 0, D3DTS_PROJECTION, prim_scene.PRIM_PROJECTION) in renderer.state_presets[
        prim_scene.PRESET_LINES]
    camera = EditorCamera((100, 100, 0), 34, 70, 460)
    np.testing.assert_allclose(renderer.texture_transforms[prim_scene.PRIM_PROJECTION],
                               prim_projection(camera, 640, 480))
    # The fixed-function frame keeps the plain projection for the overlays.
    np.testing.assert_allclose(renderer.fixed_function[2], camera.matrices(640, 480)[2])
    assert isinstance(TrackPrims, type)


def test_a_height_edit_reuploads_only_the_chunks_it_touches(monkeypatch):
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_terrain_overlay(wireframe=True)
    scene.sync(CAMERA, 640, 480)
    before = [d[1] for d in scene.terrain_draws[:4]]
    heights = scene._model.heights.copy()
    heights[5, 5] = 40.   # chunk (0, 0) only: normals reach one vertex further
    scene.set_model(replace(scene._model, heights=heights))
    scene.sync(CAMERA, 640, 480)
    after = [d[1] for d in scene.terrain_draws[:4]]
    assert after[0] != before[0] and after[1:] == before[1:]
    vertices = renderer.prim_meshes[after[0]][0]
    assert vertices["position"][5 * 32 + 5][2] == 40.


def test_editor_normals_are_shared_and_read_only():
    from tededit.d3d.terrain_passes import editor_normals
    heights = np.random.default_rng(3).random((40, 40), dtype=np.float32)
    first = editor_normals(heights)
    assert editor_normals(heights.copy()) is first and not first.flags.writeable
    other = heights.copy()
    other[0, 0] += 1
    assert editor_normals(other) is not first


def test_wireframe_turns_fog_off_for_the_whole_frame():
    from test_d3d_scene import prepared_scene
    scene, _ = prepared_scene()
    lit = replace(scene.lighting, fog_enabled=True)
    scene._environment_lighting = scene.lighting = lit
    scene.set_fog_off(True)
    assert not scene.lighting.fog_enabled and scene.lighting.fog_colour == lit.fog_colour
    scene.set_fog_off(False)
    assert scene.lighting is lit


def test_track_ribbons_draw_without_depth_writes():
    from test_d3d_prim_scene import kernel_or_skip, scene_with, track
    kernel_or_skip()
    scene, renderer, _, _ = scene_with((), [track("W_Road.tga", 0)])
    ribbon = [d for d in scene.draws if d[5] >= prim_scene.PRESET_FIRST_TRACK]
    assert ribbon and prim_scene.RIBBON_DEPTH_WRITES in renderer.state_presets[ribbon[0][5]]


def test_a_pending_reset_retries_the_blob_and_the_highlight(monkeypatch):
    scene, renderer, _ = overlay_scene(monkeypatch)
    scene.set_brush((100., 100.), 30.)
    scene.set_selection([((60., 60., 5.), (10., 10., 10.))])
    renderer.fail_meshes, renderer.fail_status = 1, -4
    with pytest.raises(RendererError):
        scene.sync(CAMERA, 640, 480)   # the blob fails first
    renderer.fail_meshes = 1
    with pytest.raises(RendererError):
        scene.sync(CAMERA, 640, 480)   # then the highlight
    scene.sync(CAMERA, 640, 480)
    assert len(scene.brush_draws) == 1 and len(scene.selection_draws) == 2


def test_a_height_edit_then_a_hidden_brush_releases_the_outline(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stroke's release replaces the heights and can hide the brush before the next
    frame. Kept past that sync, the outline's lines mesh was drawn by brush_draws as a
    blob (triangles, no indices) and tedrender refused the frame: "Invalid draw index
    range", the Direct3D 9 view lost about once in 16 real-input drags."""
    scene, renderer, _ = overlay_scene(monkeypatch)
    outline_path: np.ndarray = np.array([(60., 60., 1.), (100., 60., 1.), (100., 100., 1.), (60., 60., 1.)])
    scene.set_brush_outline([outline_path])
    scene.sync(CAMERA, 640, 480)
    (outline_draw,) = scene.brush_draws
    assert outline_draw[8] == TOPOLOGY_LINES
    edited_heights: np.ndarray = scene._model.heights.copy()
    edited_heights[5, 5] += 10.
    scene.set_model(replace(scene._model, heights=edited_heights))
    scene.set_brush_outline(())
    scene.sync(CAMERA, 640, 480)
    assert scene.brush_draws == []
    assert ("mesh", outline_draw[1]) in renderer.released


# --- the predicted surface's colours (M10 Decision 4) ---------------------------

# shape_surface_mesh(seeded_surface()) recorded on base c596f7a, as the raw
# 32-bit words of each vertex row (x, y, z, colour, two zero columns).
SURFACE_Z = [[-41.5, -26.25, 30.25, 8.25], [-40.5, -6.75, -2.0, -34.0], [23.5, -38.75, -11.0, 1.75]]
SURFACE_ROWS_C596F7A = [
    [0, 1109393408, 3257139200, 859889919, 0, 0], [1101004800, 1109393408, 3251503104, 859889919, 0, 0],
    [1101004800, 1114636288, 3234332672, 859889919, 0, 0], [0, 1114636288, 3256877056, 859889919, 0, 0],
    [1109393408, 1114636288, 3217031168, 859889919, 0, 0], [1114636288, 1114636288, 3255173120, 859889919, 0, 0],
    [1114636288, 1117782016, 1074790400, 859889919, 0, 0], [1109393408, 1117782016, 3240624128, 859889919, 0, 0]]
SURFACE_INDICES_C596F7A = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]


def seeded_surface():
    from tededit.shaping import PredictedSurface
    z = np.round(np.random.default_rng(3).uniform(-50, 50, (3, 4)) * 4) / 4
    weight = np.zeros((3, 4), np.float32)
    weight[0, 0], weight[2, 3] = 1.0, 0.5
    return PredictedSurface(np.arange(4) * 20.0, np.arange(3) * 20.0 + 40.0, z, weight)


def test_shape_surface_default_unchanged():
    surface = seeded_surface()
    assert surface.z.tolist() == SURFACE_Z
    vertices, indices = ov.shape_surface_mesh(surface)
    assert vertices.dtype == np.float32 and indices.dtype == np.uint32
    assert vertices.view(np.uint32).tolist() == SURFACE_ROWS_C596F7A
    assert indices.tolist() == SURFACE_INDICES_C596F7A
    assert ov.SHAPE_SURFACE_COLOUR == SURFACE_ROWS_C596F7A[0][3]
    # argb= colours each sampled vertex; only the colour column changes.
    colours = (0x10000000 + np.arange(12, dtype=np.uint32).reshape(3, 4) * 0x010101)
    tinted, tinted_indices = ov.shape_surface_mesh(surface, argb=colours)
    assert np.array_equal(tinted_indices, indices)
    keep = [0, 1, 2, 4, 5]
    assert np.array_equal(tinted[:, keep].view(np.uint32), vertices[:, keep].view(np.uint32))
    corners = [(0, 0), (0, 1), (1, 1), (1, 0), (1, 2), (1, 3), (2, 3), (2, 2)]     # (row, col) of each row
    assert tinted[:, 3].view(np.uint32).tolist() == [int(colours[r, c]) for r, c in corners]


@pytest.mark.parametrize("shape", [(4, 4), (3, 5), (2, 4), (3, 4, 1), (12,)])
def test_shape_surface_argb_must_match_the_surface(shape):
    """M10 deferred minor: an ``argb`` not of ``surface.z``'s shape (say a
    full-resolution image over a sampled surface) is refused, never indexed."""
    surface = seeded_surface()
    with pytest.raises(ValueError, match="shape"):
        ov.shape_surface_mesh(surface, argb=np.zeros(shape, np.uint32))
