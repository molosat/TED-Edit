"""Real-display agent capture gates; the lead runs these with native_windows.
Offscreen camera and protocol coverage lives in test_agent_views.py.
"""

# ruff: noqa: F811
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from test_native_editing import screen_image
from test_native_tools import settled, tools_window
from test_native_ui_modern import app, game_root, make_window, wait_for  # noqa: F401

from tededit import headless
from tededit.agent.live import LiveSession
from tededit.agent.registry import AgentContext
from tededit.agent.render_host import render_document
from tededit.agent.results import ToolResult
from tededit.agent.tools_render import decode_png
from tededit.agent.views import CameraSpec
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from tededit.ui.agent_bridge import AgentBridge
from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui.main_window import MainWindow

pytestmark = pytest.mark.native_windows
SIZE_PX = 256
WAIT_TIMEOUT_MS = 180000
COLOUR_RANGE_MIN = 10
SIZE_HOLD_SECONDS = 0.5


def view_size_held(view: D3DTerrainView) -> bool:
    """True once the view size has not changed for SIZE_HOLD_SECONDS of event turns."""
    first_size: tuple[int, int] = view.renderer.view_size
    held_until: float = time.monotonic() + SIZE_HOLD_SECONDS
    while time.monotonic() < held_until:
        QApplication.processEvents()
        if view.renderer.view_size != first_size:
            return False
    return True


def test_live_render_keeps_presented_frame(
    app: QApplication,
    make_window: Callable[..., MainWindow],
    game_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow
    view: D3DTerrainView
    window, view = tools_window(make_window, "Direct3D9", game_root, tmp_path)
    settled(window)
    # The browser collapse in tools_window lays out on a later turn, so the
    # baseline waits for the view size to hold instead of sampling mid-layout.
    assert wait_for(lambda: view_size_held(view), WAIT_TIMEOUT_MS)
    bridge: AgentBridge = AgentBridge(window, tmp_path / "bridge")
    bridge.start()
    presented: list[int] = []
    before_camera: EditorCamera = view.camera
    before_size: tuple[int, int] = view.renderer.view_size
    original_capture: Callable[..., np.ndarray] = (
        view.capture_agent_frame
    )

    def capture(camera: EditorCamera, size_px: int, **options: bool) -> np.ndarray:
        # Check the complete capture callback without pumping the event loop;
        # an ordinary animated frame cannot hide an unwanted Present or tick.
        screen_before: QImage = screen_image(view)
        pacing_before: tuple[object, ...] = (
            view._frame_start,
            view._frame_end,
            view._frame_cost,
            view._last_frame,
            view._interactive_until,
        )
        resets_before: int = view.renderer.reset_count()
        image: np.ndarray = original_capture(camera, size_px, **options)
        assert screen_image(view) == screen_before
        assert (
            view._frame_start,
            view._frame_end,
            view._frame_cost,
            view._last_frame,
            view._interactive_until,
        ) == pacing_before
        assert view.renderer.reset_count() == resets_before
        presented.append(1)
        return image

    monkeypatch.setattr(view, "capture_agent_frame", capture)
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            attached: Future[LiveSession] = worker.submit(LiveSession, bridge.directory)
            assert wait_for(attached.done, WAIT_TIMEOUT_MS)
            client: LiveSession = attached.result()
            try:
                called: Future[ToolResult] = worker.submit(
                    client.call, "render_view", {"view": "game", "size": SIZE_PX, "format": "png"}
                )
                assert wait_for(called.done, WAIT_TIMEOUT_MS)
                result: ToolResult = called.result()
            finally:
                client.close()
        assert result.data["renderer"] == "game-shader"
        pixels: np.ndarray = decode_png(result.images[0].png)
        assert np.max(np.ptp(pixels[..., :3], axis=(0, 1))) > COLOUR_RANGE_MIN
        # A game view without a target reviews every default target, one live capture each.
        assert presented == [1] * len(result.images)
        np.testing.assert_array_equal(view.camera.target, before_camera.target)
        assert view.camera.pitch_deg == before_camera.pitch_deg
        assert view.renderer.view_size == before_size
    finally:
        bridge.stop()


@pytest.mark.parametrize("kind", ["LAND", "SPACE"])
def test_host_renders_shipped_map(game_root: Path, kind: str) -> None:
    game: headless.Game = headless.load_game(game_root)
    maps: list[str] = sorted(game.data.list(f"DATA/ART/MAPS/_MP_{kind}_*.TED"))
    assert maps, f"Native gate needs a shipped {kind} skirmish map in GameData"
    document: MapDocument = MapDocument.from_bytes(
        game.data.read(maps[0]), persist_cache=False
    )
    context: AgentContext = AgentContext(
        document, game, headless.provider_for(document, game)
    )
    bounds_world: tuple[float, float, float, float] = document.placement_bounds()
    camera: CameraSpec = CameraSpec(
        "game",
        (
            (bounds_world[0] + bounds_world[1]) / 2,
            (bounds_world[2] + bounds_world[3]) / 2,
        ),
    )
    images: list[bytes] = render_document(context, [camera], SIZE_PX)
    assert images[0].startswith(b"\x89PNG\r\n\x1a\n")
    pixels: np.ndarray = decode_png(images[0])
    assert np.max(np.ptp(pixels[..., :3], axis=(0, 1))) > COLOUR_RANGE_MIN


HEIGHTFIELD_RISE_RAW = 120.0
SKY_PITCH_DEGREES = 15.0
SKY_REGION_ROWS = SIZE_PX // 8
SCENE_DIFFERENCE_MIN = 1.0
WHITE_CHANNEL_VALUE = 255
EMITTER_PITCH_DEGREES = 30.0
EMITTER_DISTANCE_WORLD_UNITS = 400.0


def test_land_capture_tracks_heightfield_and_separates_sky(game_root: Path) -> None:
    game: headless.Game = headless.load_game(game_root)
    maps: list[str] = sorted(game.data.list("DATA/ART/MAPS/_MP_LAND_*.TED"))
    assert maps
    document: MapDocument = MapDocument.from_bytes(
        game.data.read(maps[0]), persist_cache=False
    )
    document.heights = np.zeros_like(document.heights)
    context: AgentContext = AgentContext(
        document, game, headless.provider_for(document, game)
    )
    left, right, bottom, top = document.placement_bounds()
    target: tuple[float, float] = ((left + right) / 2, (bottom + top) / 2)
    camera: CameraSpec = CameraSpec("top", target, target_height_world_units=0.0)
    flat: np.ndarray = decode_png(render_document(context, [camera], SIZE_PX)[0])
    rows, columns = document.heights.shape
    ridge: np.ndarray = np.zeros_like(document.heights)
    ridge[rows // 4 : 3 * rows // 4, columns // 4 : 3 * columns // 4] = (
        HEIGHTFIELD_RISE_RAW
    )
    document.heights = ridge
    raised: np.ndarray = decode_png(render_document(context, [camera], SIZE_PX)[0])
    # The same textures/camera must respond to a known central heightfield edit.
    centre: slice = slice(SIZE_PX // 4, 3 * SIZE_PX // 4)
    assert (
        np.mean(
            np.abs(raised[centre, centre, :3].astype(float) - flat[centre, centre, :3])
        )
        > SCENE_DIFFERENCE_MIN
    )
    horizon: CameraSpec = CameraSpec(
        "perspective",
        target,
        distance=(right - left) / 2,
        pitch_degrees=SKY_PITCH_DEGREES,
        target_height_world_units=0.0,
    )
    image: np.ndarray = decode_png(render_document(context, [horizon], SIZE_PX)[0])
    sky_colour: np.ndarray = image[:SKY_REGION_ROWS, :, :3].mean(axis=(0, 1))
    terrain_colour: np.ndarray = image[-SKY_REGION_ROWS:, :, :3].mean(axis=(0, 1))
    assert np.linalg.norm(sky_colour - terrain_colour) > SCENE_DIFFERENCE_MIN


def test_review_warmup_renders_known_emitter(
    app: QApplication, game_root: Path
) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget
    from test_d3d_particle_scene import assets, place, spread
    from test_particle_alo import system

    from tededit.agent.render_host import REVIEW_PARTICLE_SECONDS
    from tededit.d3d.effects import EffectLibrary
    from tededit.d3d.particle_scene import ParticleAssets, ParticleScene
    from tededit.d3d.renderer import Renderer
    from tededit.d3d.scene import solid_texture

    game: headless.Game = headless.load_game(game_root)
    window: QWidget = QWidget()
    window.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
    window.resize(SIZE_PX, SIZE_PX)
    particle_assets: ParticleAssets = assets(**{"P_REVIEW.ALO": system(spread())})
    particle_assets.textures["p_test.tga"] = solid_texture(
        WHITE_CHANNEL_VALUE, WHITE_CHANNEL_VALUE, WHITE_CHANNEL_VALUE
    )
    camera: EditorCamera = EditorCamera(
        (0, 0, 0), EMITTER_PITCH_DEGREES, 0, EMITTER_DISTANCE_WORLD_UNITS
    )
    try:
        with Renderer(int(window.winId()), SIZE_PX, SIZE_PX) as renderer:
            scene: ParticleScene = ParticleScene(renderer, EffectLibrary(game.data))
            scene.sources = lambda: [place("review", "P_REVIEW.ALO")]
            scene.set_assets(particle_assets)
            try:
                scene.warm(camera, SIZE_PX, SIZE_PX, 0.0)
                empty: np.ndarray = renderer.capture(
                    SIZE_PX, SIZE_PX, scene.transparent_draws
                )
                scene.warm(camera, SIZE_PX, SIZE_PX, REVIEW_PARTICLE_SECONDS)
                assert scene.transparent_draws, (
                    "Known emitter must generate particle geometry"
                )
                emitted: np.ndarray = renderer.capture(
                    SIZE_PX, SIZE_PX, scene.transparent_draws
                )
                assert np.any(emitted[..., :3] != empty[..., :3])
            finally:
                scene.clear()
    finally:
        window.close()
