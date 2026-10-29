"""The height map mapping, its encoding check, the height plan and the
export samples (Phase 8 M7, verification criteria), Qt-free."""

import numpy as np
import pytest

from tededit import grey_images, raster_import, shaping
from tededit.grey_images import GreyImage, ImageRefused
from editing_helpers import bumpy_map, flat_map, make_editable_map  # noqa: F401

SCALE = 0.048828125


def _image(values, bits=16):
    return GreyImage(np.asarray(values, dtype=np.uint16 if bits == 16 else np.uint8), bits, "test.png")


def test_defaults_map_the_file_range_to_the_map_range():
    samples = np.array([[1000, 2000], [3000, 1500]], dtype=np.uint16)
    world = raster_import.map_samples(samples, 1000, 3000, -50.0, 150.0)
    assert world[0, 0] == -50.0 and world[1, 0] == 150.0
    assert world[0, 1] == 50.0 and world[1, 1] == 0.0


def test_constant_image_maps_to_min():
    world = raster_import.map_samples(np.full((3, 3), 7, dtype=np.uint16), 7, 7, 12.5, 99.0)
    assert np.all(world == 12.5)
    plan = raster_import.height_plan(_image(np.full((2, 2), 7)), (33, 33), hmin=12.5, hmax=99.0, scale=SCALE)
    assert np.all(plan.values == np.int16(np.rint(12.5 / SCALE)))


def test_encode_refuses_rather_than_clamps():
    raw = raster_import.encode_heights(np.array([-32768 * SCALE, 0.0, 32767 * SCALE]), SCALE)
    assert raw.dtype == np.int16 and raw.tolist() == [-32768, 0, 32767]
    for bad in (32767.6 * SCALE, -32768.6 * SCALE, np.nan, np.inf):
        with pytest.raises(ImageRefused, match="do not fit this map's range"):
            raster_import.encode_heights(np.array([0.0, bad]), SCALE)


def test_top_row_is_north(flat_map):
    image = _image([[65535, 65535], [0, 0]])
    plan = raster_import.height_plan(image, flat_map.heights.shape, hmin=0.0, hmax=100.0, scale=SCALE)
    assert plan.values.shape == (33, 33)
    assert np.all(plan.values[32] == np.rint(100.0 / SCALE)) and np.all(plan.values[0] == 0)
    assert plan.inside.all() and (plan.rows, plan.cols) == (slice(0, 33), slice(0, 33))
    assert (plan.low, plan.high) == (0, 65535)


def test_polygon_plan(flat_map):
    triangle = ((100.0, 100.0), (500.0, 120.0), (300.0, 460.0))
    window = shaping.polygon_window(triangle, flat_map.heights.shape)
    image = _image(np.arange(16).reshape(4, 4) * 1000)
    plan = raster_import.height_plan(image, flat_map.heights.shape, hmin=0.0, hmax=50.0, scale=SCALE,
                                     polygon=triangle)
    assert (plan.rows, plan.cols) == (window.rows, window.cols)
    assert np.array_equal(plan.inside, window.weight > 0)
    assert plan.values.shape == window.weight.shape
    # The image is stretched over the polygon's vertex box: its corners land on the box's corners.
    assert plan.values[-1, 0] == 0 and plan.values[0, -1] == np.rint(50.0 / SCALE)
    thin = ((100.0, 100.0), (110.0, 300.0), (105.0, 500.0))
    with pytest.raises(ImageRefused, match="too small"):
        raster_import.height_plan(image, flat_map.heights.shape, hmin=0.0, hmax=50.0, scale=SCALE,
                                  polygon=thin)


@pytest.mark.parametrize("fmt", ["png", "r16"])
def test_export_import_round_trip_exact(bumpy_map, tmp_path, fmt):
    doc = bumpy_map
    doc.heights  # noqa: B018
    samples, low, high = raster_import.export_samples(doc.heights, doc.height_scale)
    assert samples.dtype == np.uint16 and samples.shape == doc.heights.shape
    assert (low, high) == tuple(float(v) for v in doc.height_range())
    path = tmp_path / f"h.{fmt}"
    data = grey_images.encode_png16(samples) if fmt == "png" else grey_images.encode_r16(samples)
    path.write_bytes(data)
    read = grey_images.read_heightfile(path)
    image = read if fmt == "png" else grey_images.shape_r16(read)
    plan = raster_import.height_plan(image, doc.heights.shape, hmin=low, hmax=high, scale=doc.height_scale)
    assert np.array_equal(plan.values, doc.heights)


def test_round_trip_exact_over_the_whole_int16_range(tmp_path):
    values = np.random.default_rng(11).integers(-32768, 32768, (33, 33)).astype(np.int16)
    values[0, 0], values[1, 1] = -32768, 32767
    doc = make_editable_map(tmp_path, values)
    samples, low, high = raster_import.export_samples(doc.heights, doc.height_scale)
    plan = raster_import.height_plan(_image(samples), doc.heights.shape, hmin=low, hmax=high,
                                     scale=doc.height_scale)
    assert np.array_equal(plan.values, doc.heights)


def test_flat_map_exports_zeros(flat_map):
    samples, low, high = raster_import.export_samples(flat_map.heights, flat_map.height_scale)
    assert not samples.any() and low == high == 0.0
