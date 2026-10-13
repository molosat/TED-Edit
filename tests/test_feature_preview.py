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
from tededit.feature_preview import decal_image, track_image
from tededit.features import DecalInfo, TrackInfo
from tededit.model import MapModel


def atlas():
    image = np.zeros((16, 16, 4), dtype=np.uint8)
    for row in range(4):
        for column in range(4):
            image[row*4:(row+1)*4, column*4:(column+1)*4] = (column*60, row*60, 80, 200)
    return image


def decal(**changes):
    return replace(DecalInfo((10., 20., 0.), 0., (8., 4.), 0, 1., (0, 1)), **changes)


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
