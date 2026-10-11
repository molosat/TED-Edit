import numpy as np
import pytest

from tededit import raster


def test_raster_shapes_and_dtypes():
    heights = np.arange(12, dtype=np.float32).reshape(3, 4)
    shade = raster.hillshade(heights)
    assert shade.shape == (3, 4)
    assert shade.dtype == np.float32
    assert np.all((shade >= 0) & (shade <= 1))
    for result in (raster.elevation_ramp(heights),
                   raster.layer_rgba(np.zeros((3, 4), dtype=np.uint8)),
                   raster.light_rgba(np.arange(12, dtype=np.uint8).reshape(3, 4)),
                   raster.passability_rgba(np.ones((3, 4), dtype=np.uint16))):
        assert result.shape == (3, 4, 4)
        assert result.dtype == np.uint8
        assert np.all(result[..., 3] == 255)


@pytest.mark.parametrize("shape", [(3, 4), (1, 4), (4, 1), (1, 1)])
def test_flat_hillshade_is_uniform(shape):
    shade = raster.hillshade(np.full(shape, 42.0, dtype=np.float32))
    np.testing.assert_allclose(shade, np.sin(np.radians(45)))


def test_hillshade_azimuth_uses_world_positive_y():
    north_rising = np.tile(np.arange(5, dtype=np.float32)[:, None] * 20, (1, 5))
    # A north-facing light illuminates the south-rising face and darkens this face.
    assert raster.hillshade(north_rising, azimuth=0).mean() < 0.01
    assert raster.hillshade(north_rising, azimuth=180).mean() > 0.99


def test_palette_has_sixty_four_distinct_colours():
    palette = raster.slot_palette()
    assert palette.shape == (64, 4)
    assert palette.dtype == np.uint8
    assert len(np.unique(palette, axis=0)) == 64
    assert not np.any(np.all(palette == raster.UNKNOWN_COLOUR, axis=1))
    np.testing.assert_array_equal(raster.slot_palette(), palette)
    np.testing.assert_array_equal(raster.layer_rgba(np.arange(64).reshape(8, 8)), palette.reshape(8, 8, 4))
    np.testing.assert_array_equal(raster.layer_rgba([[64]])[0, 0], (255, 0, 255, 255))


@pytest.mark.parametrize("slot", [0, 15, 16, 63, 64, 255, -1])
def test_layer_rgba_boundaries(slot):
    expected = raster.slot_palette()[slot] if 0 <= slot <= 63 else raster.UNKNOWN_COLOUR
    np.testing.assert_array_equal(raster.layer_rgba([[slot]])[0, 0], expected)


def test_passability_known_colours_and_unknown():
    codes = np.array([[0x1, 0x2, 0x20, 0x80, 0x100, 0x4, 0x777]], dtype=np.uint16)
    expected = np.array([[
        (74, 174, 85, 255), (224, 164, 53, 255), (45, 125, 220, 255),
        (66, 207, 207, 255), (215, 55, 55, 255), (115, 83, 53, 255),
        (255, 0, 255, 255),
    ]], dtype=np.uint8)
    np.testing.assert_array_equal(raster.passability_rgba(codes), expected)


def test_baked_light_channels():
    np.testing.assert_array_equal(raster.light_rgba([[0, 127, 255]]),
                                  [[[0, 0, 0, 255], [127, 127, 127, 255], [255, 255, 255, 255]]])


def test_composite_opacity_and_alpha_math():
    red = np.array([[[255, 0, 0, 255]]], dtype=np.uint8)
    blue = np.array([[[0, 0, 255, 255]]], dtype=np.uint8)
    result = raster.composite([(red, 1), (blue, 0.5)])
    assert result.shape == (1, 1, 4) and result.dtype == np.uint8
    np.testing.assert_array_equal(result, [[[128, 0, 128, 255]]])
    np.testing.assert_array_equal(raster.composite([(red, 0.5), (blue, 0.5)]), [[[85, 0, 170, 191]]])
    np.testing.assert_array_equal(raster.composite([(red, 0), (blue, 0)]), [[[0, 0, 0, 0]]])
    half_blue = blue.copy()
    half_blue[..., 3] = 128
    np.testing.assert_array_equal(raster.composite([(red, 1), (half_blue, 0.5)]), [[[191, 0, 64, 255]]])


def test_world_grid_round_trip():
    for grid in ((0, 0), (3, 7), (-12.25, 56.5)):
        assert raster.world_to_grid(*raster.grid_to_world(*grid)) == grid
    assert raster.grid_to_world(3, 7) == (60, 140)


def test_elevation_window_uses_full_map_limits():
    heights = np.arange(35, dtype=np.float32).reshape(5, 7)
    window = (slice(1, 4), slice(2, 5))
    np.testing.assert_array_equal(
        raster.elevation_ramp(heights[window], limits=(float(heights.min()), float(heights.max()))),
        raster.elevation_ramp(heights)[window])
