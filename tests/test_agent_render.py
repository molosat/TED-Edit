"""Pixel content for agent lighting and grid overlays; default lobby shading is pinned."""

import struct
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from tededit import preview
from tededit.document import MapDocument
from tededit.headless import Game
from tededit.templates import TemplateProvider
from tededit.agent import AgentContext, ToolResult
from tededit.agent import tools_render
from tededit.features import ZoneInfo
from tededit.model import MapModel

SIZE_GRID = 4
RENDER_SIZE_PX = 4
PREVIEW_SIZE_PX = 64
BOUNDS_WORLD = (0., 640., 0., 640.)
PNG_SIGNATURE_BYTES = 8
PNG_CHUNK_HEADER_BYTES = 8
PNG_CHUNK_LENGTH_BYTES = 4
PNG_CHUNK_CRC_BYTES = 4
RGBA_CHANNELS = 4


def decode_png(png: bytes) -> np.ndarray:
    offset_bytes: int = PNG_SIGNATURE_BYTES
    width_px: int = 0
    height_px: int = 0
    compressed: bytes = b""
    while offset_bytes < len(png):
        length_bytes: int = struct.unpack_from(">I", png, offset_bytes)[0]
        kind: bytes = png[offset_bytes + PNG_CHUNK_LENGTH_BYTES:offset_bytes + PNG_CHUNK_HEADER_BYTES]
        start_bytes: int = offset_bytes + PNG_CHUNK_HEADER_BYTES
        payload: bytes = png[start_bytes:start_bytes + length_bytes]
        if kind == b"IHDR":
            width_px, height_px = struct.unpack_from(">II", payload)
        if kind == b"IDAT":
            compressed += payload
        offset_bytes = start_bytes + length_bytes + PNG_CHUNK_CRC_BYTES
    rows: np.ndarray = np.frombuffer(zlib.decompress(compressed), dtype=np.uint8).reshape(
        height_px, width_px * RGBA_CHANNELS + 1)
    assert np.all(rows[:, 0] == 0)
    return rows[:, 1:].reshape(height_px, width_px, RGBA_CHANNELS)


def make_context(light: np.ndarray | None, monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    model: MapModel = MapModel(
        Path("lighting.ted"), SIZE_GRID, SIZE_GRID,
        np.zeros((SIZE_GRID, SIZE_GRID), np.float32),
        np.zeros((SIZE_GRID, SIZE_GRID), np.uint8), light, None)
    document: SimpleNamespace = SimpleNamespace(
        kind="land", light=light, to_model=lambda: model,
        placement_bounds=lambda: BOUNDS_WORLD, zones=(), objects=())
    textures: dict[int, np.ndarray] = {0: np.full((1, 1, RGBA_CHANNELS), 255, np.uint8)}
    monkeypatch.setattr(tools_render.gameplay, "marker_report", lambda *_: SimpleNamespace(rows=()))
    return AgentContext(cast(MapDocument, document),
                        cast(Game, SimpleNamespace(data=textures)),
                        cast(TemplateProvider, None))


@pytest.mark.parametrize("lighting", ["absent", "zero", "mixed", "baked"])
def test_agent_lighting_pixels(lighting: str, monkeypatch: pytest.MonkeyPatch) -> None:
    light: np.ndarray | None = None
    if lighting != "absent":
        light = np.zeros((SIZE_GRID, SIZE_GRID), np.uint8)
        if lighting == "mixed":
            light[:, SIZE_GRID // 2:] = 128
        elif lighting == "baked":
            light[:] = 128
    context: AgentContext = make_context(light, monkeypatch)
    result: ToolResult = tools_render.render_view(context, {"size": RENDER_SIZE_PX, "format": "png"})
    image: np.ndarray = decode_png(result.images[0].png)
    expected_mode: str = "fallback" if lighting in ("absent", "zero") else lighting
    assert result.data["lighting"] == expected_mode
    assert f"lighting: {expected_mode}" in result.summary
    assert np.all(image[..., :3] > 0)
    np.testing.assert_array_equal(image[..., 3], 255)
    if lighting == "mixed":
        np.testing.assert_array_equal(image[:, 0, :3], 214)
        np.testing.assert_array_equal(image[:, -1, :3], 107)
        assert np.all(image[:, 1, :3] > image[:, 2, :3])
    else:
        np.testing.assert_array_equal(image[..., :3], 107 if lighting == "baked" else 214)


def test_default_preview_keeps_zero_baked_pixels_black(monkeypatch: pytest.MonkeyPatch) -> None:
    light: np.ndarray = np.zeros((SIZE_GRID, SIZE_GRID), np.uint8)
    light[:, SIZE_GRID // 2:] = 128
    context: AgentContext = make_context(light, monkeypatch)
    image: np.ndarray = preview.render_preview(context.document, context.game.data, RENDER_SIZE_PX, prefer_gl=False)
    # Pin the pre-agent software output, including interpolation at the baked edge.
    expected: np.ndarray = np.empty_like(image)
    expected[..., :3] = np.array([0, 13, 94, 107], np.uint8)[None, :, None]
    expected[..., 3] = 255
    np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize("has_cell", [False, True])
def test_zone_cell_and_world_centre_project_to_same_pixel(
    monkeypatch: pytest.MonkeyPatch, has_cell: bool,
) -> None:
    context: AgentContext = make_context(None, monkeypatch)
    cells_grid: tuple[tuple[int, int, int], ...] = ((16, 16, 1),) if has_cell else ()
    centre_world: tuple[float, float, float] | None = None if has_cell else (320., 320., 0.)
    context.document.zones = (ZoneInfo(1, "Cell", centre_world, (), (), cells_grid, 0),)
    image: np.ndarray = np.zeros((PREVIEW_SIZE_PX, PREVIEW_SIZE_PX, RGBA_CHANNELS), np.uint8)
    tools_render._draw_overlays(context, image, ["zones"])
    expected: np.ndarray = np.zeros_like(image)
    expected[28:35, 29:36] = tools_render.OVERLAY_COLOURS["zones"]
    np.testing.assert_array_equal(image, expected)
