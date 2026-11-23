"""The Rendered map preview image: frames the map top-down, asks the D3D view
for a supersampled game-view capture and box-filters it to the preview size.
It does not write files or show UI; MainWindow's export does both."""

from typing import TYPE_CHECKING

import numpy as np

from .agent.render_host import DeviceUnavailable
from .d3d.camera import TopDownCamera
from .d3d.renderer import RendererError
from .preview import _model
from .terrain import CELL_SIZE

if TYPE_CHECKING:
    from .document import MapDocument
    from .model import MapModel

PREVIEW_SIZE_PX = 512
SUPERSAMPLE_FACTOR = 2
# Space objects sit near z 0, so a fixed half-range covers them (world units).
SPACE_DEPTH_MARGIN = 2000.0
OPAQUE_ALPHA = 255


class RenderedPreviewUnavailable(RuntimeError):
    """The Rendered preview cannot be made; the message is the user-facing tooltip."""


def preview_frame(document: "MapDocument | MapModel") -> TopDownCamera:
    """Land: the Flat preview's terrain rectangle over the height range.
    Space: the map's extent over +-SPACE_DEPTH_MARGIN."""
    # Anything not marked space, including a bare MapModel, is land.
    if getattr(document, "kind", "land") == "space":
        return _frame_space(document)
    return _frame_land(document)


def _frame_space(document: "MapDocument") -> TopDownCamera:
    bounds: dict | None = document.map_bounds()
    extent: tuple[tuple[float, float], tuple[float, float]] | None = None if bounds is None else bounds.get("extent")
    if extent is None:
        raise RenderedPreviewUnavailable("This space map has no extent to frame")
    (left, bottom), (right, top) = extent
    return TopDownCamera(float(left), float(right), float(bottom), float(top),
                         -SPACE_DEPTH_MARGIN, SPACE_DEPTH_MARGIN)


def _frame_land(document: "MapDocument | MapModel") -> TopDownCamera:
    heights: np.ndarray | None = _model(document).heights
    if heights is None:
        raise ValueError("A land map preview needs a heightfield")
    rows, columns = heights.shape
    return TopDownCamera(0.0, (columns - 1) * CELL_SIZE, 0.0, (rows - 1) * CELL_SIZE,
                         float(heights.min()), float(heights.max()))


def downsample_box(image: np.ndarray, factor: int) -> np.ndarray:
    """Each output pixel is the rounded (np.rint) mean of a factor x factor block."""
    height, width = image.shape[:2]
    if height % factor or width % factor:
        raise ValueError(f"Image {width} x {height} does not divide into {factor} x {factor} blocks")
    blocks: np.ndarray = image.reshape(height // factor, factor, width // factor, factor, *image.shape[2:])
    return np.rint(blocks.mean(axis=(1, 3))).astype(np.uint8)


def render_rendered_preview(view: object, document: "MapDocument | MapModel") -> np.ndarray:
    """A (PREVIEW_SIZE_PX, PREVIEW_SIZE_PX, 4) opaque uint8 RGBA game-view image."""
    # MainWindow creates the 3D view the first time it is shown.
    if view is None:
        raise RenderedPreviewUnavailable("Open the 3D view once to enable Rendered")
    if not hasattr(view, "capture_agent_frame"):
        raise RenderedPreviewUnavailable("The 3D view is not using Direct3D")
    # A capture now would miss the textures or objects still arriving.
    if view.waiting_for_textures() or view.uploads_pending():
        raise RenderedPreviewUnavailable("The 3D view is still loading the map")
    try:
        # The lobby image shows the map, not the weather: no fog, sky or particles.
        capture: np.ndarray = view.capture_agent_frame(
            preview_frame(document), PREVIEW_SIZE_PX * SUPERSAMPLE_FACTOR,
            game_view=True, fog=False, sky=False, particles=False)
    except (DeviceUnavailable, RendererError) as error:
        raise RenderedPreviewUnavailable(str(error)) from error
    image: np.ndarray = downsample_box(capture, SUPERSAMPLE_FACTOR)
    image[..., 3] = OPAQUE_ALPHA
    return image
