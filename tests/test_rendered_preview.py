"""Tests for the Rendered map preview: the framed rectangle, the box filter and
the capture request sent to the D3D view (a fake; no device is created)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tededit.agent.render_host import DeviceUnavailable
from tededit.d3d.camera import TopDownCamera
from tededit.model import MapModel
from tededit.rendered_preview import (
    OPAQUE_ALPHA,
    PREVIEW_SIZE_PX,
    SUPERSAMPLE_FACTOR,
    RenderedPreviewUnavailable,
    downsample_box,
    preview_frame,
    render_rendered_preview,
)
from tededit.terrain import CELL_SIZE

LAND_ROWS: int = 65
LAND_COLUMNS: int = 129
SPACE_EXTENT: tuple[tuple[float, float], tuple[float, float]] = ((-3000.0, -2000.0), (3000.0, 2000.0))
# The fake capture's colour channels; the downsample of a solid image keeps it.
FAKE_CAPTURE_GREY: int = 90
STILL_LOADING_REASON: str = "The 3D view is still loading the map"


def make_land_model() -> MapModel:
    shape: tuple[int, int] = (LAND_ROWS, LAND_COLUMNS)
    heights: np.ndarray = np.linspace(-15.0, 240.0, LAND_ROWS * LAND_COLUMNS, dtype=np.float32).reshape(shape)
    return MapModel(
        Path("synthetic.ted"), LAND_COLUMNS, LAND_ROWS, heights,
        np.ones(shape, dtype=np.uint8), np.full(shape, 128, dtype=np.uint8),
        np.full(shape, 0x20, dtype=np.uint16), tuple(f"texture{i}" for i in range(16)), (),
    )


def make_space_document(bounds: dict | None) -> SimpleNamespace:
    return SimpleNamespace(kind="space", map_bounds=lambda: bounds)


class RecordingView:
    """Stands in for D3DTerrainView: records the capture request and reports
    whether textures or object uploads are still arriving."""

    def __init__(self, error: Exception | None = None, *, loading_textures: bool = False,
                 uploading_objects: bool = False) -> None:
        self.error: Exception | None = error
        self.loading_textures: bool = loading_textures
        self.uploading_objects: bool = uploading_objects
        self.calls: list[tuple[TopDownCamera, int, dict[str, bool]]] = []

    def waiting_for_textures(self) -> bool:
        return self.loading_textures

    def uploads_pending(self) -> bool:
        return self.uploading_objects

    def capture_agent_frame(self, camera: TopDownCamera, size_px: int, **options: bool) -> np.ndarray:
        self.calls.append((camera, size_px, options))
        if self.error is not None:
            raise self.error
        frame: np.ndarray = np.full((size_px, size_px, 4), FAKE_CAPTURE_GREY, dtype=np.uint8)
        frame[..., 3] = 0
        return frame


def test_land_frame_is_the_flat_preview_rectangle() -> None:
    model: MapModel = make_land_model()
    camera: TopDownCamera = preview_frame(model)
    assert (camera.left, camera.right) == (0.0, (LAND_COLUMNS - 1) * CELL_SIZE)
    assert (camera.bottom, camera.top) == (0.0, (LAND_ROWS - 1) * CELL_SIZE)
    assert camera.lowest_z == pytest.approx(float(model.heights.min()))
    assert camera.highest_z == pytest.approx(float(model.heights.max()))


def test_space_frame_is_the_extent() -> None:
    document: SimpleNamespace = make_space_document({"extent": SPACE_EXTENT, "playable": None})
    camera: TopDownCamera = preview_frame(document)
    assert (camera.left, camera.right, camera.bottom, camera.top) == (-3000.0, 3000.0, -2000.0, 2000.0)
    assert camera.lowest_z < 0 < camera.highest_z


@pytest.mark.parametrize("bounds", [None, {"extent": None, "playable": None}])
def test_space_map_without_an_extent_has_no_rendered_frame(bounds: dict | None) -> None:
    with pytest.raises(RenderedPreviewUnavailable, match="This space map has no extent to frame"):
        preview_frame(make_space_document(bounds))


def test_downsample_box_averages_each_block() -> None:
    image: np.ndarray = np.zeros((4, 4, 4), dtype=np.uint8)
    image[0, 1] = image[1, 0] = 255
    image[2:, 2:] = 200
    reduced: np.ndarray = downsample_box(image, 2)
    assert reduced.shape == (2, 2, 4)
    assert reduced.dtype == np.uint8
    # np.rint rounds half to even: (0 + 255 + 255 + 0) / 4 = 127.5 -> 128.
    assert reduced[0, 0, 0] == 128
    assert reduced[1, 1, 0] == 200
    assert reduced[0, 1, 0] == 0
    with pytest.raises(ValueError):
        downsample_box(np.zeros((5, 4, 4), dtype=np.uint8), 2)


def test_render_asks_the_view_for_a_game_view_capture_at_twice_the_size() -> None:
    view: RecordingView = RecordingView()
    image: np.ndarray = render_rendered_preview(view, make_land_model())
    assert image.shape == (PREVIEW_SIZE_PX, PREVIEW_SIZE_PX, 4)
    assert image.dtype == np.uint8
    assert (image[..., 3] == OPAQUE_ALPHA).all()
    assert (image[..., :3] == FAKE_CAPTURE_GREY).all()
    [(camera, size_px, options)] = view.calls
    assert isinstance(camera, TopDownCamera)
    assert size_px == PREVIEW_SIZE_PX * SUPERSAMPLE_FACTOR
    assert options == {"game_view": True, "fog": False, "sky": False, "particles": False}


def test_view_without_direct3d_is_unavailable() -> None:
    with pytest.raises(RenderedPreviewUnavailable) as raised:
        render_rendered_preview(object(), make_land_model())
    assert str(raised.value) == "The 3D view is not using Direct3D"


def test_device_loss_is_unavailable() -> None:
    view: RecordingView = RecordingView(DeviceUnavailable("lost"))
    with pytest.raises(RenderedPreviewUnavailable) as raised:
        render_rendered_preview(view, make_land_model())
    assert str(raised.value) == "lost"


def test_unopened_3d_view_asks_to_open_it() -> None:
    with pytest.raises(RenderedPreviewUnavailable) as raised:
        render_rendered_preview(None, make_land_model())
    assert str(raised.value) == "Open the 3D view once to enable Rendered"


@pytest.mark.parametrize("loading", [{"loading_textures": True}, {"uploading_objects": True}])
def test_view_still_loading_is_unavailable(loading: dict[str, bool]) -> None:
    view: RecordingView = RecordingView(**loading)
    with pytest.raises(RenderedPreviewUnavailable) as raised:
        render_rendered_preview(view, make_land_model())
    assert str(raised.value) == STILL_LOADING_REASON
    assert view.calls == []
