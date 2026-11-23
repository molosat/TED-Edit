"""Real-renderer gates for the Rendered map preview (rendered_preview.py on the D3D view):
framing, orientation against the Flat preview, object placement, space background and DDS.
Run as the other natives, with TEDEDIT_REAL_MAP (land) and TEDEDIT_REAL_SPACE_MAP (space) set."""

import os
import struct
from collections.abc import Callable
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from test_native_ui_modern import (app, current_assets_ready, game_root, make_window,  # noqa: F401
                                   presents_again, qualify_d3d_scene, wait_for)

from tededit.d3d.camera import TopDownCamera
from tededit.d3d.objects import editor_marker_ids
from tededit.dds import decode_dds
from tededit.preview import export_preview, render_preview
from tededit.rendered_preview import PREVIEW_SIZE_PX, preview_frame, render_rendered_preview
from tededit.ui.d3d_view import PREVIEW_CLEAR_COLOUR, D3DTerrainView
from tededit.ui.main_window import MainWindow

pytestmark = pytest.mark.native_windows

EDGE_BAND_PX = 4
# Rec. 601 luma weights.
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])
# Orientation compares luminance structure at this coarse size, where Flat's
# mean texture colours and Rendered's shading still share the terrain's layout.
ORIENTATION_SIZE_PX = 64
# Flat draws black wherever baked light is 0; those pixels carry no layout.
FLAT_UNLIT_LUMA_MAX = 8.0
# Identity must out-correlate every flip by this much (Myrkr, measured
# 2026-11-23: identity 0.405, flips 0.03, 0.104, 0.078).
ORIENTATION_MARGIN = 0.15
OBJECT_DIFF_THRESHOLD = 24
OBJECT_TOLERANCE_PX = 8.0
# Fewer changed pixels than this cannot place an object's centroid.
MIN_OBJECT_PIXELS = 16
# The object is the densest window of object pixels; scattered shader noise
# that survives the hidden/hidden mask drags a plain centroid off it.
OBJECT_PEAK_WINDOW_PX = 15
MIN_EMPTY_SPACE_RATIO = 0.25
OPAQUE_ALPHA = 255
CHANNEL_MAX = 255
RGB_CHANNELS = 3
RGBA_CHANNELS = 4
ALPHA_CHANNEL = 3
DDS_HEIGHT_OFFSET_BYTES = 12
DDS_WIDTH_OFFSET_BYTES = 16
DDS_MIP_COUNT_OFFSET_BYTES = 28
DDS_FOURCC_OFFSET_BYTES = 84
DDS_FOURCC_LENGTH_BYTES = 4
PREVIEW_MIP_COUNT = 10
OPEN_TIMEOUT_MS = 60000
ASSETS_TIMEOUT_MS = 180000
BLACK_RGB = np.zeros(RGB_CHANNELS, np.uint8)
CLEAR_RGB = np.round(np.array(PREVIEW_CLEAR_COLOUR) * CHANNEL_MAX).astype(np.uint8)


def map_from_env(variable: str) -> Path:
    path: str | None = os.environ.get(variable)
    if not path:
        pytest.skip(f"Set {variable} for the Rendered map preview gates")
    assert Path(path).is_file(), f"{variable} names no file: {path}"
    return Path(path)


def open_in_d3d(make_window: Callable[..., MainWindow], game_root: Path, source: Path,
                tmp_path: Path) -> tuple[MainWindow, D3DTerrainView]:
    """A copy of ``source`` in a real window's D3D view, with every asset and object upload landed."""
    from tededit.ui import main_window
    main_window.QSettings("tededit", "tededit").setValue("gameFolder", str(game_root))
    path: Path = tmp_path / source.name
    copyfile(source, path)
    window: MainWindow = make_window("Direct3D9")
    assert window.open_map(path)
    window.view_host.show_workspace("3d")
    assert wait_for(lambda: window.terrain_view is not None or window.renderer_failure, OPEN_TIMEOUT_MS)
    if window.terrain_view is None:
        pytest.skip(f"Direct3D9 unavailable: {window.renderer_failure}")
    window.thumbnail_manager.stop()
    # Unattended: an unsaved-changes prompt answers Discard instead of blocking.
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"
    view: D3DTerrainView = (wait_for_space_scene(window) if window.document.kind == "space"
                            else qualify_d3d_scene(window))
    assert wait_for(lambda: not view._objects.uploads_pending, ASSETS_TIMEOUT_MS), "object uploads did not finish"
    QApplication.processEvents()
    return window, view


def wait_for_space_scene(window: MainWindow) -> D3DTerrainView:
    """qualify_d3d_scene without its terrain assertions: a space map has no terrain."""
    assert wait_for(lambda: current_assets_ready(window), ASSETS_TIMEOUT_MS), "assets did not become ready"
    view: object = window.terrain_view
    assert isinstance(view, D3DTerrainView), "the space gates need the Direct3D9 view"
    assert presents_again(view), "no successful presentation after asset readiness"
    return view


def coarse_luma(image: np.ndarray) -> np.ndarray:
    """Luminance box-averaged to ORIENTATION_SIZE_PX square."""
    luma: np.ndarray = image[..., :RGB_CHANNELS].astype(np.float64) @ LUMA_WEIGHTS
    factor: int = luma.shape[0] // ORIENTATION_SIZE_PX
    return luma.reshape(ORIENTATION_SIZE_PX, factor, ORIENTATION_SIZE_PX, factor).mean(axis=(1, 3))


def orientation_correlations(flat: np.ndarray, rendered: np.ndarray) -> dict[str, float]:
    """Absolute Pearson correlation of the lit Flat luminance with Rendered as-is and flipped.
    Absolute, because Flat's mean colours can invert brightness (Myrkr's rocks)."""
    flat_luma: np.ndarray = coarse_luma(flat)
    rendered_luma: np.ndarray = coarse_luma(rendered)
    is_lit: np.ndarray = flat_luma > FLAT_UNLIT_LUMA_MAX
    orientations: dict[str, np.ndarray] = {
        "identity": rendered_luma, "up-down": np.flipud(rendered_luma),
        "left-right": np.fliplr(rendered_luma), "rotated 180": np.rot90(rendered_luma, 2)}
    return {name: abs(float(np.corrcoef(flat_luma[is_lit], oriented[is_lit])[0, 1]))
            for name, oriented in orientations.items()}


def is_clear_line(pixels: np.ndarray) -> bool:
    return bool(np.all(pixels[..., :RGB_CHANNELS] == CLEAR_RGB))


def edge_lines(image: np.ndarray) -> list[np.ndarray]:
    """The outer EDGE_BAND_PX rows and columns on every side."""
    lines: list[np.ndarray] = []
    for depth in range(EDGE_BAND_PX):
        far: int = -1 - depth
        lines += [image[depth], image[far], image[:, depth], image[:, far]]
    return lines


def expected_pixel(frame: TopDownCamera, x: float, y: float) -> np.ndarray:
    """(column, row) of world (x, y) in the preview; row 0 is the frame's top."""
    column: float = (x - frame.left) / (frame.right - frame.left) * PREVIEW_SIZE_PX
    row: float = (frame.top - y) / (frame.top - frame.bottom) * PREVIEW_SIZE_PX
    return np.array([column, row])


def largest_visible_object(view: D3DTerrainView, frame: TopDownCamera) -> tuple[int, np.ndarray]:
    """(objectid, box centre) of the drawn non-marker object with the largest
    footprint whose centre lies inside the frame."""
    markers: frozenset[int] = editor_marker_ids(view._model, view._object_assets)
    boxes: dict[int, np.ndarray] = view._objects.object_boxes()
    candidates: list[tuple[float, int, np.ndarray]] = []
    for object_id, box in boxes.items():
        centre, half_extents = box[0], box[1]
        is_inside: bool = frame.left < centre[0] < frame.right and frame.bottom < centre[1] < frame.top
        if object_id in markers or not is_inside:
            continue
        candidates.append((float(half_extents[0] * half_extents[1]), object_id, centre))
    assert candidates, "the map has no drawn non-marker object inside the frame"
    _, object_id, centre = max(candidates, key=lambda candidate: candidate[0])
    return object_id, centre


def render_with_extra_hidden(view: D3DTerrainView, document: object, object_id: int) -> np.ndarray:
    """The Rendered preview with ``object_id`` hidden as well; the editor's hidden set is restored."""
    editor_hidden: frozenset[int] = view.hidden_objects
    view.set_hidden_objects(editor_hidden | {object_id})
    try:
        return render_rendered_preview(view, document)
    finally:
        view.set_hidden_objects(editor_hidden)


def changed_pixels(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Pixels where any RGB channel differs by more than OBJECT_DIFF_THRESHOLD."""
    difference: np.ndarray = np.abs(first[..., :RGB_CHANNELS].astype(np.int16)
                                    - second[..., :RGB_CHANNELS].astype(np.int16))
    return np.any(difference > OBJECT_DIFF_THRESHOLD, axis=2)


def window_counts(mask: np.ndarray, window_px: int) -> np.ndarray:
    """For each pixel, how many mask pixels lie in the window_px square centred on it
    (a summed-area table; outside the image counts as empty)."""
    half: int = window_px // 2
    padded: np.ndarray = np.pad(mask.astype(np.int32), half + 1)
    table: np.ndarray = padded.cumsum(axis=0).cumsum(axis=1)
    height, width = mask.shape
    # Window [r - half, r + half] in the mask is rows r + 1 .. r + window_px of padded.
    bottom_right: np.ndarray = table[window_px:window_px + height, window_px:window_px + width]
    top_right: np.ndarray = table[:height, window_px:window_px + width]
    bottom_left: np.ndarray = table[window_px:window_px + height, :width]
    top_left: np.ndarray = table[:height, :width]
    return bottom_right - top_right - bottom_left + top_left


def assert_opaque_preview(image: np.ndarray) -> None:
    assert image.shape == (PREVIEW_SIZE_PX, PREVIEW_SIZE_PX, RGBA_CHANNELS) and image.dtype == np.uint8
    assert np.all(image[..., ALPHA_CHANNEL] == OPAQUE_ALPHA)


def test_rendered_land_preview_fills_the_frame_and_matches_flat_orientation(
    make_window: Callable[..., MainWindow], game_root: Path, tmp_path: Path,
) -> None:
    window, view = open_in_d3d(make_window, game_root, map_from_env("TEDEDIT_REAL_MAP"), tmp_path)
    rendered: np.ndarray = render_rendered_preview(view, window.document)
    assert_opaque_preview(rendered)
    clear_lines: list[int] = [index for index, line in enumerate(edge_lines(rendered)) if is_clear_line(line)]
    assert not clear_lines, f"edge lines left at the clear colour: {clear_lines}"

    flat: np.ndarray = render_preview(window.document, window.game_data, prefer_gl=False)
    correlations: dict[str, float] = orientation_correlations(flat, rendered)
    identity: float = correlations.pop("identity")
    assert all(identity >= flipped + ORIENTATION_MARGIN for flipped in correlations.values()), (
        f"identity {identity:.3f} vs {correlations}")


def test_known_object_lands_on_its_map_relative_pixel(
    make_window: Callable[..., MainWindow], game_root: Path, tmp_path: Path,
) -> None:
    window, view = open_in_d3d(make_window, game_root, map_from_env("TEDEDIT_REAL_MAP"), tmp_path)
    frame: TopDownCamera = preview_frame(window.document)
    object_id, centre = largest_visible_object(view, frame)
    # Hidden, shown, hidden: shader time (water, clouds) moves between captures,
    # so the two hidden captures measure that noise and it is masked out.
    hidden: np.ndarray = render_with_extra_hidden(view, window.document, object_id)
    shown: np.ndarray = render_rendered_preview(view, window.document)
    hidden_again: np.ndarray = render_with_extra_hidden(view, window.document, object_id)

    is_object_change: np.ndarray = changed_pixels(shown, hidden)
    is_noise: np.ndarray = changed_pixels(hidden, hidden_again)
    is_object: np.ndarray = is_object_change & ~is_noise
    counts_per_window: np.ndarray = window_counts(is_object, OBJECT_PEAK_WINDOW_PX)
    peak_row, peak_column = np.unravel_index(int(np.argmax(counts_per_window)), counts_per_window.shape)
    counts: str = (f"object {object_id}: {int(is_object.sum())} object pixels, {int(is_noise.sum())} noise pixels, "
                   f"{int(is_object_change.sum())} shown/hidden changes, "
                   f"{int(counts_per_window[peak_row, peak_column])} in the peak window")
    assert is_object.sum() >= MIN_OBJECT_PIXELS, f"too few object pixels to place it; {counts}"
    # argmax picks the first window of a plateau (up to half a window off for
    # a small object), so the object pixel is the centroid inside that window.
    half: int = OBJECT_PEAK_WINDOW_PX // 2
    window_rows, window_columns = np.nonzero(is_object[max(0, peak_row - half):peak_row + half + 1,
                                                       max(0, peak_column - half):peak_column + half + 1])
    peak: np.ndarray = np.array([window_columns.mean() + max(0, peak_column - half),
                                 window_rows.mean() + max(0, peak_row - half)])
    expected: np.ndarray = expected_pixel(frame, float(centre[0]), float(centre[1]))
    assert np.linalg.norm(peak - expected) <= OBJECT_TOLERANCE_PX, (
        f"peak {peak.round(1).tolist()} vs expected {expected.round(1).tolist()}; {counts}")


def test_rendered_space_preview_has_a_black_background(
    make_window: Callable[..., MainWindow], game_root: Path, tmp_path: Path,
) -> None:
    window, view = open_in_d3d(make_window, game_root, map_from_env("TEDEDIT_REAL_SPACE_MAP"), tmp_path)
    assert window.document.kind == "space", window.document.kind
    rendered: np.ndarray = render_rendered_preview(view, window.document)
    assert_opaque_preview(rendered)
    is_black: np.ndarray = np.all(rendered[..., :RGB_CHANNELS] == BLACK_RGB, axis=2)
    assert is_black.mean() >= MIN_EMPTY_SPACE_RATIO, f"empty space ratio {is_black.mean():.3f}"
    assert not is_black.all(), "the space preview is entirely black"


def test_rendered_preview_writes_a_valid_dds(
    make_window: Callable[..., MainWindow], game_root: Path, tmp_path: Path,
) -> None:
    # The shipped space map opens much faster than the real land map; the export path is the same.
    window, view = open_in_d3d(make_window, game_root, map_from_env("TEDEDIT_REAL_SPACE_MAP"), tmp_path)
    rendered: np.ndarray = render_rendered_preview(view, window.document)
    written: Path = export_preview(window.document, path=tmp_path / "x.DDS", rgba=rendered)
    data: bytes = written.read_bytes()
    assert decode_dds(data).shape == (PREVIEW_SIZE_PX, PREVIEW_SIZE_PX, RGBA_CHANNELS)
    assert struct.unpack_from("<I", data, DDS_HEIGHT_OFFSET_BYTES)[0] == PREVIEW_SIZE_PX
    assert struct.unpack_from("<I", data, DDS_WIDTH_OFFSET_BYTES)[0] == PREVIEW_SIZE_PX
    assert struct.unpack_from("<I", data, DDS_MIP_COUNT_OFFSET_BYTES)[0] == PREVIEW_MIP_COUNT
    fourcc: bytes = data[DDS_FOURCC_OFFSET_BYTES:DDS_FOURCC_OFFSET_BYTES + DDS_FOURCC_LENGTH_BYTES]
    assert fourcc == b"DXT5"
