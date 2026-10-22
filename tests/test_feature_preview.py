"""Synthetic feature texture sampling, rasterisation and offscreen integration."""

import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

from tededit import kernel
from tededit.feature_preview import composite_features, decal_image, feature_previews, track_image, track_mesh
from tededit.features import DecalInfo, TrackInfo
from tededit.model import MapModel


def atlas():
    image = np.zeros((16, 16, 4), dtype=np.uint8)
    for row in range(4):
        for column in range(4):
            image[row*4:(row+1)*4, column*4:(column+1)*4] = (column*60, row*60, 80, 200)
    return image


def decal(**changes):
    return replace(DecalInfo((10., 20., 0.), 0., (8., 4.), 2, 1., (0, 1)), **changes)


def texture():
    image = np.zeros((8, 16, 4), dtype=np.uint8)
    image[:, :8] = (255, 0, 0, 255)
    image[:, 8:] = (0, 0, 255, 255)
    return image


def track(**properties):
    p = dict(spacing=10., display_flags=0, segment_width=50., track_type=2,
             u_stretch=20., u_scroll=0., v_scroll=0., opacity=1.,
             start_opacity=1., end_opacity=1., edge1_opacity=1., edge_middle=1.,
             edge2_opacity=1., clamp_u=False, clamp_v=False)
    p.update(properties)
    return TrackInfo("river.tga", ((0., 0., 0.), (0., 100., 0.)), (20., 20.), tuple(p.items()))


def pixel(result, x, y):
    image, origin, step = result
    return image[int((y-origin[1])/step), int((x-origin[0])/step)]


@pytest.mark.parametrize("picker,colour", [((0, 1), (0, 60, 80, 200)),
    ((2, 3), (120, 180, 80, 200)), ((-4, 99), (0, 180, 80, 200))])
def test_decal_atlas_slot_and_clamping(picker, colour):
    result = decal_image(atlas(), decal(picker=picker))
    assert result[0].dtype == np.uint8
    assert result[1:] == ((6., 18.), .5)
    np.testing.assert_array_equal(result[0], np.broadcast_to(colour, result[0].shape))


def test_decal_rotation_footprint_intensity_and_bilinear_filtering():
    result = decal_image(atlas(), decal(angle=np.pi/2, intensity=.25))
    assert result[1] == pytest.approx((8., 16.))
    assert result[0].shape[:2] == (16, 8)
    assert np.all(result[0][..., 3] == 50)
    tilted = decal_image(atlas(), decal(angle=np.pi/4))
    assert tilted[0][0, 0, 3] == 0
    assert tilted[0][tilted[0].shape[0]//2, tilted[0].shape[1]//2, 3] == 200
    gradient = np.array([[[0, 0, 0, 255], [200, 0, 0, 255]]], dtype=np.uint8)
    sampled = decal_image(gradient, decal(position=(0, 0, 0), scale=(1, 1)), cells=1)
    assert list(sampled[0][0, :, 0]) == [50, 150]
    assert np.all(decal_image(atlas(), decal(intensity=2))[0][..., 3] == 200)
    assert np.all(decal_image(atlas(), decal(intensity=-1))[0][..., 3] == 0)


def test_track_u_repeat_stretch_and_normalised_fallback():
    result = track_image(texture(), track(), world_per_pixel=1)
    np.testing.assert_array_equal(pixel(result, 0, 5), pixel(result, 0, 25))
    assert pixel(result, 0, 5)[0] == 255
    assert pixel(result, 0, 15)[2] == 255
    # u_scroll/v_scroll animate in game; FUN_1400D8E20 never reads them.
    for scroll in (dict(u_scroll=.5), dict(v_scroll=.5)):
        np.testing.assert_array_equal(track_image(texture(), track(**scroll), world_per_pixel=1)[0],
                                      result[0])
    for stretch in (0, -1):
        normalised = track_image(texture(), track(u_stretch=stretch), world_per_pixel=1)
        assert pixel(normalised, 0, 25)[0] == 255
        assert pixel(normalised, 0, 75)[2] == 255


def test_track_start_end_and_edge_opacity():
    white = np.full((2, 2, 4), 255, dtype=np.uint8)
    # DECOMPILED: start/end opacity scale only the first/last sample rows.
    ends = track_image(white, track(opacity=.5, start_opacity=0, end_opacity=0), world_per_pixel=1)
    assert pixel(ends, .5, 49.5)[3] == 128
    assert pixel(ends, .5, 1.5)[3] < pixel(ends, .5, 49.5)[3]
    assert pixel(ends, .5, 98.5)[3] < pixel(ends, .5, 49.5)[3]
    assert pixel(ends, .5, 15.5)[3] == 128
    edges = track_image(white, track(edge1_opacity=0, edge_middle=1, edge2_opacity=0), world_per_pixel=1)
    # Vertex products are interpolated linearly across each triangle.
    assert pixel(edges, .5, 49.5)[3] > pixel(edges, 9.5, 49.5)[3]
    assert pixel(edges, -9.5, 49.5)[3] == pixel(edges, 9.5, 49.5)[3]


def test_track_u_and_v_clamps():
    repeat = track_image(texture(), track(), world_per_pixel=1)
    clamped = track_image(texture(), track(clamp_u=True), world_per_pixel=1)
    assert pixel(repeat, 0, 25)[0] == 255
    assert pixel(clamped, 0, 25)[2] == 255


def test_shared_triangle_edges_do_not_double_alpha_and_spacing_reaches_ribbon(monkeypatch):
    import tededit.feature_preview as ribbon
    original = ribbon._ribbon
    calls = []

    def capture(points, widths, spacing, ncol):
        calls.append((spacing, ncol))
        return original(points, widths, spacing, ncol)

    monkeypatch.setattr(ribbon, "_ribbon", capture)
    diagonal = replace(track(spacing=50, opacity=.5), points=((0, 0, 0), (100, 100, 0)))
    result = track_image(np.full((2, 2, 4), 255, dtype=np.uint8), diagonal, world_per_pixel=1)
    assert calls == [(50, 3)]
    assert result[0][..., 3].max() == 128
    # Continuous centreline, including samples exactly on a shared edge.
    assert all(pixel(result, i+.5, i+.5)[3] in (127, 128) for i in range(100))


@pytest.mark.parametrize("changes", [dict(position=(np.nan, 0, 0)), dict(angle=np.inf),
    dict(scale=(0, 1)), dict(scale=(np.nan, 1)), dict(picker=(0, np.inf)),
    dict(intensity=np.nan), dict(position=None), dict(picker=None)])
def test_bad_decals_return_none(changes):
    assert decal_image(atlas(), decal(**changes)) is None


@pytest.mark.parametrize("changes", [dict(points=()), dict(points=((0, 0, 0),)),
    dict(points=((0, 0, 0), (0, 0, 0))),
    dict(points=((0, 0, 0), (np.nan, 10, 0))), dict(widths=(1,)), dict(widths=(np.inf, 20))])
def test_degenerate_tracks_return_none(changes):
    assert track_image(texture(), replace(track(), **changes)) is None
    assert track_mesh(replace(track(), **changes)) is None


def test_preview_ribbon_matches_kernel_and_handles_horizontal_tangents():
    rib = kernel.import_kernel_module("ted_river_passability")._ribbon
    from tededit.feature_preview import _ribbon
    points, widths = ((0, 0, 0), (40, 35, 0), (90, 20, 0), (130, 80, 0)), (20, 30, 25, 40)
    kv, kt = rib(points, widths, 10, 3)
    fv, ft = _ribbon(points, widths, 10, 3)
    assert [tuple(t) for t in kt] == [tuple(t) for t in ft]
    np.testing.assert_allclose(np.asarray(kv, float), fv, atol=1e-2)
    # The editor's slope form yields NaN for zero-dy tangents; the preview does not.
    assert track_image(texture(), replace(track(), points=((0, 0, 0), (10, 0, 0)))) is not None


def test_missing_textures_and_nonfinite_properties_return_none():
    assert decal_image(None, decal()) is None
    assert track_image(None, track()) is None
    for name in ("spacing", "u_stretch", "u_scroll", "opacity", "edge_middle"):
        assert track_image(texture(), track(**{name: np.nan})) is None
    assert track_image(texture(), track(spacing=0)) is None
    assert track_image(texture(), track(), world_per_pixel=np.nan) is None
    bad = texture().astype(float)
    bad[0, 0, 0] = np.inf
    assert track_image(bad, track()) is None


def test_long_track_rasterisation_under_one_second():
    kernel.import_kernel_module("ted_river_passability")
    long = replace(track(u_stretch=75), points=((0, 0, 0), (0, 3000, 0)), widths=(50, 50))
    start = perf_counter()
    result = track_image(texture(), long)
    elapsed = perf_counter()-start
    assert result is not None and result[0].shape == (1500, 25, 4)
    assert elapsed < 1., f"3000-unit track took {elapsed:.3f}s"


def model():
    return MapModel(Path("preview.ted"), 10, 10, None, None, None, None,
                    decals=(decal(),), tracks=(track(),))


@pytest.fixture
def qt_app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_pixmap_visibility_opacity_selection_picking_and_removal(qt_app):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtWidgets import QGraphicsPixmapItem
    from tededit.ui.map_view import MapView
    view = MapView()
    wide_track = replace(track(), widths=(200., 200.))
    view.show_model(replace(model(), tracks=(wide_track,)))
    view.set_features_visible("decals", False, .42)
    view.set_features_visible("tracks", True, .65)
    view.select_feature("decals", 0, center=False)
    view.set_feature_textures(atlas(), {"river.tga": texture()})
    for family, visible, opacity in (("decals", False, .42), ("tracks", True, .65)):
        previews = [item for item in view.feature_items[family] if isinstance(item, QGraphicsPixmapItem)]
        assert len(previews) == 1
        item = previews[0]
        assert item.isVisible() == visible and item.opacity() == opacity
        assert item.acceptedMouseButtons() == Qt.MouseButton.NoButton
        assert item.data(2) == (family, 0, -1)
        assert item.zValue() < 5
        result = decal_image(atlas(), decal()) if family == "decals" else track_image(texture(), wide_track)
        _, origin, step = result
        assert item.mapToScene(QPointF(0, 0)) == QPointF(origin[0]/20, -origin[1]/20)
        assert item.mapToScene(QPointF(1, 1)) == QPointF((origin[0]+step)/20, -(origin[1]+step)/20)
    view.select_feature("tracks", 0, center=False)  # Pixmaps have no pen.
    view.set_features_visible("tracks", False, .2)
    assert all(not item.isVisible() and item.opacity() == .2 for item in view.feature_items["tracks"])
    view.set_features_visible("tracks", True, 1.)
    view.scale(100, 100)
    # The texture's ribbon edge alone must not become a new hit target.
    edge = view.mapFromScene(view.grid_to_scene(4., 2.5))
    assert view._pick_feature("tracks", QPointF(edge)) is None
    centre = view.mapFromScene(view.grid_to_scene(0, 2.5))
    assert view._pick_feature("tracks", QPointF(centre)) == ("tracks", 0, -1)
    view.sync_features(replace(model(), decals=(), tracks=()))
    assert not view.feature_items["decals"] and not view.feature_items["tracks"]
    assert not any(isinstance(item, QGraphicsPixmapItem) and item.data(3) == "preview"
                   for item in view.scene().items())
    view.close()


def test_feature_loader_uses_own_game_data_and_reports_failures(monkeypatch):
    from tededit.ui import background
    instances = []

    class Data:
        def __init__(self, root):
            instances.append(root)

        def read(self, path):
            return path

    monkeypatch.setattr(background, "GameData", Data)
    monkeypatch.setattr(background, "texture_path", lambda data, name: None if name == "missing" else name)
    monkeypatch.setattr(background, "decode_dds", lambda raw: atlas())
    monkeypatch.setattr(background, "decode_tga", lambda raw: texture())
    result = background.load_feature_textures("game", ("RIVER.TGA", "missing"))
    assert instances == ["game"]
    np.testing.assert_array_equal(result[0], atlas())
    np.testing.assert_array_equal(result[1]["river.tga"], texture())
    assert len(result[2]) == 1 and "missing" in result[2][0]


def test_feature_tasks_ignore_stale_maps_games_and_clear_folder(qt_app, monkeypatch):
    from tededit.ui import main_window
    values = {}
    settings = SimpleNamespace(value=lambda key, default=None: values.get(key, default),
                               setValue=lambda key, value: values.update({key: value}),
                               remove=lambda key: values.pop(key, None))
    monkeypatch.setattr(main_window, "QSettings", lambda *args: settings)
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    window = main_window.MainWindow()
    requested = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation: requested.append((key, operation)))
    window.game_data = SimpleNamespace(list=lambda pattern: [])
    window.show_model(model())
    assert not requested  # A name listing alone is not a ready texture source.
    window.game_data = SimpleNamespace(root=Path("game"), list=lambda pattern: [])
    window.show_model(model())
    first = requested[-1][0]
    assert first[:3] == ("feature_textures", window._game_generation, window._map_generation)
    window.show_model(model())
    current = requested[-1][0]
    window._task_finished(first, (atlas(), {"river.tga": texture()}, []))
    assert window.view._feature_atlas is None
    window._task_finished(current, (atlas(), {"river.tga": texture()}, ["missing texture"]))
    assert window.view._feature_atlas is not None
    assert "missing texture" in window.statusBar().currentMessage()
    window.set_game_folder(None)
    assert window.view._feature_atlas is None and not window.view._track_textures
    window._task_finished(current, (atlas(), {"river.tga": texture()}, []))
    assert window.view._feature_atlas is None
    window.close()
    qt_app.processEvents()


def test_composite_offsets_clipping_and_source_over_order():
    a, b, t = decal(), decal(position=(0., 0., 0.)), track()
    snapshot = replace(model(), heights=np.zeros((3, 4), np.float32), decals=(a, b), tracks=(t,))
    # Preview origins deliberately include fractional offsets, negative edges,
    # and an image extending past both positive terrain boundaries.
    cache = {
        ("decals", a): (np.full((2, 2, 4), [255, 0, 0, 128], np.uint8), (4.5, 8.5), 2.),
        ("decals", b): (np.full((30, 40, 4), [0, 255, 0, 128], np.uint8), (-2., -2.), 2.),
        ("tracks", t): (np.full((2, 2, 4), [0, 0, 255, 128], np.uint8), (4.5, 8.5), 2.),
    }
    result = composite_features(snapshot, None, {}, cache=cache)
    assert (result.origin, result.step) == ((0., 0.), 2.)
    assert result[0].shape == (20, 30, 4)
    np.testing.assert_array_equal(result[0][0, 0], [0, 255, 0, 128])
    np.testing.assert_array_equal(result[0][-1, -1], [0, 255, 0, 128])
    # Green covers red, then blue covers both: straight-alpha source-over.
    np.testing.assert_allclose(result[0][4, 2], [36, 73, 146, 224], atol=1)
    np.testing.assert_array_equal(result[0][3, 2], [0, 255, 0, 128])
    np.testing.assert_array_equal(result[0][4, 4], [0, 255, 0, 128])


def test_composite_resamples_pixel_centres_and_reuses_mapview_cache(qt_app, monkeypatch):
    from tededit import feature_preview
    from tededit.ui.map_view import MapView
    snapshot = replace(model(), heights=np.zeros((10, 10), np.float32))
    view = MapView()
    view.show_model(snapshot)
    view.set_feature_textures(atlas(), {"river.tga": texture()})
    image, textures, cache = view.feature_preview_data()
    monkeypatch.setattr(feature_preview, "decal_image", lambda *a: pytest.fail("Cached decal was rendered again"))
    monkeypatch.setattr(feature_preview, "track_image", lambda *a: pytest.fail("Cached track was rendered again"))
    result = composite_features(snapshot, image, textures, cache=cache)
    assert result is not None
    # Rows increase toward +world y. Cached tracks at step 2 are not shifted.
    np.testing.assert_array_equal(result[0][2, 0], pixel(cache[("tracks", track())], 1, 5))
    view.close()


def test_composite_cap_empty_invalid_and_visibility_is_callers_choice():
    a = decal()
    snapshot = replace(model(), heights=np.zeros((2, 1001), np.float32), decals=(a,), tracks=())
    cache = {("decals", a): (np.full((10, 10, 4), 255, np.uint8), (0., 0.), 2.)}
    rgba, origin, step, _, _ = composite_features(snapshot, None, {}, cache=cache)
    assert max(rgba.shape[:2]) == 4096 and step == 20000/4096
    assert origin == (0., 0.)
    assert composite_features(replace(snapshot, decals=()), None, {}, cache=cache) is None
    assert composite_features(replace(snapshot, heights=None), atlas(), {}) is None
    for step in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            composite_features(snapshot, None, {}, step)
    # Hidden families are omitted by the caller, never guessed by the compositor.
    hidden = replace(snapshot, decals=())
    assert composite_features(hidden, None, {}, cache=cache) is None
    outside = {("decals", a): (np.full((2, 2, 4), 255, np.uint8), (-20., -20.), 2.)}
    assert composite_features(snapshot, None, {}, cache=outside) is None


def test_composite_populates_cache_once(monkeypatch):
    from tededit import feature_preview
    calls = []
    snapshot = replace(model(), heights=np.zeros((4, 4), np.float32), tracks=())
    original = feature_preview.decal_image
    monkeypatch.setattr(feature_preview, "decal_image", lambda *args: (calls.append(args), original(*args))[1])
    cache = {}
    first = composite_features(snapshot, atlas(), {}, cache=cache)
    second = composite_features(snapshot, atlas(), {}, cache=cache)
    assert len(calls) == 1
    np.testing.assert_array_equal(first[0], second[0])


@pytest.mark.parametrize("mode", [3, 6])
def test_composite_modulate_darkens_and_outside_is_white(mode):
    feature = decal(render_mode=mode, position=(10, 10, 0), scale=(8, 8), angle=np.pi/4)
    snapshot = replace(model(), heights=np.zeros((3, 3), np.float32), decals=(feature,), tracks=())
    image = np.full((16, 16, 4), [64, 128, 192, 128], np.uint8)
    result = composite_features(snapshot, image, {}, world_per_pixel=.5)
    # Modulate ignores texel alpha: the factor is the raw texel colour.
    expected = [64, 128, 192]
    np.testing.assert_array_equal(result.multiply[20, 20], expected)
    np.testing.assert_array_equal(result.multiply[0, 0], [255, 255, 255])
    # A rotated decal's bounding-box corner is outside its actual footprint.
    np.testing.assert_array_equal(result.multiply[8, 8], [255, 255, 255])
    assert np.all(result.multiply[20, 20]/255 * 200 < 200)
    assert not result.over.any() and not result.additive.any()


@pytest.mark.parametrize("mode", [1, 4])
def test_composite_additive_texel_times_alpha(mode):
    feature = decal(render_mode=mode, position=(10, 10, 0), scale=(8, 8))
    snapshot = replace(model(), heights=np.zeros((3, 3), np.float32), decals=(feature,), tracks=())
    image = np.full((16, 16, 4), [64, 128, 192, 128], np.uint8)
    result = composite_features(snapshot, image, {})
    np.testing.assert_array_equal(result.additive[5, 5], [32, 64, 96])
    assert not result.additive[0, 0].any() and not result.over.any()
    assert np.all(result.multiply == 255)


@pytest.mark.parametrize("mode", [8, 9, 10])
def test_composite_stencil_and_heat_produce_nothing(mode):
    feature = decal(render_mode=mode)
    snapshot = replace(model(), heights=np.zeros((3, 3), np.float32), decals=(feature,), tracks=())
    assert composite_features(snapshot, atlas(), {}) is None
    mixed = composite_features(replace(snapshot, decals=(feature, decal(render_mode=2))), atlas(), {})
    alpha_only = composite_features(replace(snapshot, decals=(decal(render_mode=2),)), atlas(), {})
    for actual, expected in zip((mixed.over, mixed.multiply, mixed.additive),
                                (alpha_only.over, alpha_only.multiply, alpha_only.additive)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("stretch", [0., 25.])
def test_track_mesh_attributes_and_raster_share_the_same_triangles(monkeypatch, stretch):
    from tededit import feature_preview
    feature = replace(track(u_stretch=stretch, opacity=.8, start_opacity=.2,
        end_opacity=.3, edge1_opacity=.1, edge_middle=.7, edge2_opacity=.4),
        points=((20, 20, 0), (40, 60, 0), (80, 100, 0)), widths=(20, 20, 20))
    mesh = track_mesh(feature)
    xy, triangles = feature_preview._ribbon(feature.points, feature.widths, 10, 3)
    np.testing.assert_array_equal(mesh.xy, xy)
    np.testing.assert_array_equal(mesh.triangles, triangles)
    centres = xy.reshape(-1, 3, 2)[:, 1]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]
    np.testing.assert_allclose(mesh.uv[:, 0], np.repeat(distance/(stretch or distance[-1]), 3))
    np.testing.assert_array_equal(mesh.uv[:, 1], np.tile([0, .5, 1], len(centres)))
    rows = np.full(len(centres), .8); rows[0] *= .2; rows[-1] *= .3
    np.testing.assert_allclose(mesh.alpha, (rows[:, None]*[.1, .7, .4]).ravel())
    # Independently interpolate mesh attributes at covered pixel centres and
    # compare texels/alpha to the raster, including the start/end/edge fades.
    image, origin, step = track_image(texture(), feature, world_per_pixel=1)
    attributes = np.column_stack((mesh.uv, mesh.alpha))
    checked = 0
    for indices in mesh.triangles:
        verts = mesh.xy[indices]
        centre = verts.mean(axis=0)
        px = np.floor(centre-np.asarray(origin)).astype(int)
        point = np.asarray(origin)+(px+.5)*step
        weights = np.linalg.solve(np.vstack((verts.T, np.ones(3))), np.r_[point, 1.])
        if min(weights) <= 1e-6:
            continue
        u, v, alpha = weights @ attributes[indices]
        expected = feature_preview._sample(texture(), u, v, repeat_u=True, repeat_v=True)
        expected[3] *= alpha
        np.testing.assert_allclose(image[px[1], px[0]], np.rint(expected), atol=1)
        checked += 1
    assert checked > 10
    # Rasterisation must consume the shared helper rather than recomputing it.
    changed = mesh._replace(alpha=np.zeros_like(mesh.alpha))
    monkeypatch.setattr(feature_preview, "track_mesh", lambda value: changed)
    assert not track_image(texture(), feature)[0].any()


@pytest.mark.parametrize("mode", [None, 2, 5, 7, 11, 12, 13])
def test_composite_other_modes_stay_alpha_over(mode):
    feature = decal(render_mode=mode, position=(10, 10, 0), scale=(8, 8))
    snapshot = replace(model(), heights=np.zeros((3, 3), np.float32), decals=(feature,), tracks=())
    image = np.full((16, 16, 4), [64, 128, 192, 128], np.uint8)
    result = composite_features(snapshot, image, {})
    np.testing.assert_array_equal(result.over[5, 5], [64, 128, 192, 128])
    assert np.all(result.multiply == 255) and not result.additive.any()


def test_opaque_decal_ignores_texel_alpha_inside_footprint():
    image = np.full((16, 16, 4), [64, 128, 192, 0], np.uint8)
    feature = decal(render_mode=0, angle=np.pi/4)
    rgba, _, _ = decal_image(image, feature)
    assert set(np.unique(rgba[..., 3])) == {0, 255}
    assert np.all(rgba[rgba[..., 3] == 255, :3] == [64, 128, 192])


@pytest.mark.parametrize("mode,expected", [
    (3, [39, 78, 118]), (6, [39, 78, 118]), (8, [39, 78, 118]),
    (9, [39, 78, 118]), (1, [225, 250, 255]), (4, [225, 250, 255]),
    (0, [50, 100, 150]), (2, [125, 150, 175]), (10, [200, 200, 200]),
])
def test_mapview_decal_composition_paints_terrain(qt_app, mode, expected):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter
    from PySide6.QtWidgets import QStyleOptionGraphicsItem
    from tededit.ui.map_view import MapView
    view = MapView()
    view.show_model(replace(model(), decals=(decal(render_mode=mode),), tracks=()))
    view.set_feature_textures(np.full((16, 16, 4), [50, 100, 150, 128], np.uint8), {})
    previews = [item for item in view.feature_items["decals"] if item.data(3) == "preview"]
    target = QImage(16, 8, QImage.Format.Format_ARGB32_Premultiplied)
    target.fill(QColor(200, 200, 200))
    if previews:
        painter = QPainter(target)
        option = QStyleOptionGraphicsItem()
        option.exposedRect = QRectF(0, 0, 16, 8)
        previews[0].paint(painter, option)
        assert painter.compositionMode() == QPainter.CompositionMode.CompositionMode_SourceOver
        painter.end()
    assert len(previews) == (0 if mode == 10 else 1)
    colour = target.pixelColor(8, 4)
    np.testing.assert_allclose([colour.red(), colour.green(), colour.blue()], expected, atol=1)
    view.close()


def test_terrain_composite_family_visibility_opacity_and_stale_results(qt_app, monkeypatch):
    from tededit.ui import main_window
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setattr(main_window, "QSettings", lambda *a: SimpleNamespace(value=lambda *a: None, setValue=lambda *a: None, remove=lambda *a: None))
    window = main_window.MainWindow()
    jobs, received = [], []
    monkeypatch.setattr(window, "_start_task", lambda key, operation: jobs.append((key, operation)))
    window.show_model(replace(model(), heights=np.zeros((10, 10), np.float32)))
    window.terrain_view = SimpleNamespace(set_features=lambda *args, **kwargs: received.append(args),
                                          set_textures=lambda *args: None)
    window.view.set_feature_textures(atlas(), {"river.tga": texture()})
    window.layers_dock.checkboxes["decals"].setChecked(True)
    # Control state directly to exercise opacity without widget ranges.
    original = window.layers_dock.state
    monkeypatch.setattr(window.layers_dock, "state", lambda family:
                        (True, .25) if family == "decals" else (False, .9) if family == "tracks" else original(family))
    window._rebuild_terrain_features()
    key, build = jobs[-1]
    result = build()
    expected_cache = dict(window.view.feature_preview_data()[2])
    rgba, origin, step = expected_cache[("decals", decal())]
    scaled = rgba.copy(); scaled[..., 3] = np.rint(scaled[..., 3]*.25).astype(np.uint8)
    expected_cache[("decals", decal())] = scaled, origin, step
    expected = composite_features(replace(window.model, tracks=()), atlas(), {}, cache=expected_cache)
    np.testing.assert_array_equal(result[0], expected[0])
    window._task_finished(key, result)
    np.testing.assert_array_equal(received[-1][0], expected[0])
    # Family opacity never changes the shared 2D raster.
    np.testing.assert_array_equal(window.view.feature_preview_data()[2][("decals", decal())][0], rgba)
    window.set_game_folder(None)
    assert received[-1] == (None,)
    window._task_finished(key, result)
    assert received[-1] == (None,)
    window.terrain_view = None
    window.close()


def test_3d_composite_excludes_visible_tracks_and_forwards_layer_state(qt_app, monkeypatch):
    from tededit.ui import main_window
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setattr(main_window, "QSettings", lambda *a: SimpleNamespace(value=lambda *a: None, setValue=lambda *a: None, remove=lambda *a: None))
    window = main_window.MainWindow()
    jobs, tracks = [], []
    monkeypatch.setattr(window, "_start_task", lambda key, operation: jobs.append((key, operation)))
    window.show_model(replace(model(), heights=np.zeros((10, 10), np.float32)))
    window.terrain_view = SimpleNamespace(set_features=lambda *a, **kw: None,
        set_tracks=lambda *a: tracks.append(a))
    window.view.set_feature_textures(atlas(), {"river.tga": texture()})
    monkeypatch.setattr(window.layers_dock, "state", lambda family: (True, .35) if
        family == "tracks" else (True, 1.))
    window._rebuild_terrain_features()
    result = jobs[-1][1]()
    expected = composite_features(replace(window.model, tracks=()), atlas(), {})
    for actual, wanted in zip((result.over, result.multiply, result.additive),
                             (expected.over, expected.multiply, expected.additive)):
        np.testing.assert_array_equal(actual, wanted)
    assert tracks[-1][0] == window.model.tracks and tracks[-1][2:] == (True, .35)
    np.testing.assert_array_equal(tracks[-1][1]["river.tga"], texture())
    window._clear_terrain_features()
    assert tracks[-1] == ((), {})
    window.terrain_view = None
    window.close()


@pytest.mark.parametrize("mode", [2, 3, 1])
def test_terrain_composite_rebuilds_when_textures_arrive_later(qt_app, monkeypatch, mode):
    from tededit.ui import main_window
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setattr(main_window, "QSettings", lambda *a: SimpleNamespace(value=lambda *a: None, setValue=lambda *a: None, remove=lambda *a: None))
    window = main_window.MainWindow()
    jobs = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation: jobs.append((key, operation)))
    window.show_model(replace(model(), heights=np.zeros((10, 10), np.float32),
                              decals=(decal(render_mode=mode),)))
    window.layers_dock.checkboxes["decals"].setChecked(True)
    window._rebuild_terrain_features()
    assert not jobs
    # The same map and layer state with newly loaded textures must still build.
    window.view.set_feature_textures(atlas(), {"river.tga": texture()})
    window._rebuild_terrain_features()
    assert jobs and jobs[-1][0][0] == "feature_composite"
    result = jobs[-1][1]()
    assert result.over.shape == (90, 90, 4)
    assert result.multiply.shape == result.additive.shape == (90, 90, 3)
    if mode == 2:
        assert np.any(result.over[..., 3])
    elif mode == 3:
        assert np.any(result.multiply < 255) and not result.over.any()
    else:
        assert np.any(result.additive) and not result.over.any()
    received = []
    window.terrain_view = SimpleNamespace(set_features=lambda *args, **kw: received.append((args, kw)))
    window._task_finished(jobs[-1][0], result)
    args, layers = received[-1]
    assert args[0] is result.over and args[1:] == (result.origin, result.step)
    assert layers["multiply"] is result.multiply and layers["additive"] is result.additive
    window.terrain_view = None
    window.close()


def test_feature_previews_render_what_the_view_would():
    bad = decal(scale=(float("nan"), 4.))
    unknown = replace(track(), texture="missing.tga")
    previews = feature_previews(atlas(), {"river.tga": texture()}, (decal(), bad), (track(), unknown))
    assert set(previews) == {("decals", decal()), ("decals", bad), ("tracks", track()), ("tracks", unknown)}
    expected = decal_image(atlas(), decal())
    np.testing.assert_array_equal(previews[("decals", decal())][0], expected[0])
    assert previews[("decals", decal())][1:] == expected[1:]
    expected = track_image(texture(), track())
    np.testing.assert_array_equal(previews[("tracks", track())][0], expected[0])
    assert previews[("tracks", track())][1:] == expected[1:]
    assert previews[("decals", bad)] is None and previews[("tracks", unknown)] is None
    assert feature_previews(None, {}, (decal(),), (track(),)) == {("decals", decal()): None, ("tracks", track()): None}


def test_feature_texture_task_renders_the_previews_off_the_gui_thread(qt_app, monkeypatch):
    """The task delivers the 2D previews with the textures; sync_features
    then lays the features out without rendering any preview itself."""
    from tededit.ui import main_window, map_view
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setattr(main_window, "QSettings", lambda *a: SimpleNamespace(value=lambda *a: None, setValue=lambda *a: None, remove=lambda *a: None))
    window = main_window.MainWindow()
    jobs = []
    monkeypatch.setattr(window, "_start_task", lambda key, operation: jobs.append((key, operation)))
    monkeypatch.setattr(main_window, "load_feature_textures",
                        lambda root, names, mods=(): (atlas(), {"river.tga": texture()}, ["one fallback"]))
    window.game_data = SimpleNamespace(root=Path("game"), list=lambda pattern: [])
    window.show_model(model())
    key, operation = next((key, op) for key, op in jobs if key[0] == "feature_textures")
    result = operation()
    assert len(result) == 4 and result[2] == ["one fallback"]
    previews = result[3]
    assert set(previews) == {("decals", decal()), ("tracks", track())}
    np.testing.assert_array_equal(previews[("tracks", track())][0], track_image(texture(), track())[0])
    rendered = []
    monkeypatch.setattr(map_view, "track_image", lambda *a: rendered.append("track") or None)
    monkeypatch.setattr(map_view, "decal_image", lambda *a: rendered.append("decal") or None)
    window._task_finished(key, result)
    assert rendered == []
    assert window.view.feature_preview_data()[2] == previews
    previews_shown = [item for item in window.view.feature_items["tracks"] if item.data(3) == "preview"]
    assert len(previews_shown) == 1
    assert "one fallback" in window.statusBar().currentMessage()
    # A plain texture result (no previews) still renders them in the view.
    window._task_finished(key, (atlas(), {"river.tga": texture()}, []))
    assert sorted(rendered) == ["decal", "track"]
    window.close()
    qt_app.processEvents()


def test_a_large_seed_survives_the_first_new_preview(qt_app):
    # More seeded previews than the default cap: the first miss must not clear them.
    from tededit.ui.map_view import MapView
    view = MapView()
    seeded = {("seed", index): index for index in range(600)}
    view.set_feature_textures(atlas(), {}, previews=seeded)
    assert view._cached_preview(("new", 0), lambda: "rendered") == "rendered"
    assert all(view._cached_preview(key, lambda: pytest.fail("seed re-rendered")) == value
               for key, value in seeded.items())
