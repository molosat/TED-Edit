"""Offscreen camera, overlay and host contracts; native devices are faked here."""

# ruff: noqa: F811
from __future__ import annotations

import base64
import json
import struct
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from threading import Event, get_ident
from time import monotonic
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication
from test_ui_agent_bridge import (  # noqa: F401
    app,
    bridge_window,
    client,
    fake_3d,
    finish,
    make_window,
    worker,
)

from tededit import camera_math, headless
from tededit.agent import tools_render
from tededit.agent.live import LiveSession
from tededit.agent.registry import AgentContext
from tededit.agent.render_host import (
    DEVICE_UNAVAILABLE_EXIT,
    HOST_TIMEOUT_SECONDS,
    DeviceUnavailable,
    render_document,
)
from tededit.agent.results import ToolResult
from tededit.agent.views import (
    OVERLAY_COLOURS,
    CameraSpec,
    _draw_overlays,
    project_point,
)
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from tededit.headless import Game
from tededit.ui.main_window import MainWindow
from tededit.ui.timers import call_later

SIZE_PX = 64
RGBA_CHANNELS = 4
OPAQUE_ALPHA = 255
COMPARISON_COLUMNS = 2
IMAGE_CENTRE_PX = SIZE_PX // 2
ELEVATED_HEIGHT_RAW = 100.0
TARGET_WORLD = (320.0, 320.0)
DISTANCE_WORLD_UNITS = 1000.0
PITCH_DEGREES = 55.0
YAW_DEGREES = 30.0
GAME_PITCH_DEGREES = 40.0
GAME_FOV_DEGREES = 50.0
GAME_DISTANCE_WORLD_UNITS = 1200.0
HEARTBEAT_TIMEOUT_SECONDS = 5.0


@pytest.fixture
def context() -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=False)
    return AgentContext(document, None, headless.provider_for(document, None))


@pytest.mark.parametrize("kind", ["land", "space"])
def test_game_camera_matches_editor(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    document: MapDocument = (
        context.document
        if kind == "land"
        else MapDocument.new("space", extent="1000x1000", persist_cache=False)
    )
    table: camera_math.GameCameraTable = camera_math.GameCameraTable(
        GAME_PITCH_DEGREES, GAME_FOV_DEGREES, GAME_DISTANCE_WORLD_UNITS
    )
    spaces: list[bool] = []

    def game_table(game: object, space: bool) -> camera_math.GameCameraTable:
        spaces.append(space)
        return table

    monkeypatch.setattr(camera_math, "game_table", game_table)
    camera: EditorCamera = CameraSpec(
        "game", TARGET_WORLD, yaw_degrees=YAW_DEGREES
    ).resolve(document, None)
    assert (camera.pitch_deg, camera.fov_deg, camera.distance) == (
        table.pitch,
        table.fov,
        table.distance,
    )
    assert camera.yaw_deg == YAW_DEGREES
    assert spaces == [kind == "space"]
    assert not camera.hor_plus  # Matches the editor's Game camera command.


def test_perspective_projects_target_and_rejects_behind_eye(
    context: AgentContext,
) -> None:
    camera: EditorCamera = CameraSpec(
        "perspective", TARGET_WORLD, DISTANCE_WORLD_UNITS, YAW_DEGREES, PITCH_DEGREES
    ).resolve(context.document, None)
    pixel: tuple[int, int] = project_point(camera, (*TARGET_WORLD, 0.0), SIZE_PX)
    assert all(abs(coordinate - IMAGE_CENTRE_PX) <= 1 for coordinate in pixel)
    behind: np.ndarray = camera.eye + (camera.eye - camera.target)
    assert project_point(camera, tuple(behind), SIZE_PX) is None


def test_projected_object_overlay_uses_camera(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        tools_render.gameplay, "marker_report", lambda *_: SimpleNamespace(rows=())
    )
    camera: EditorCamera = CameraSpec(
        "perspective", TARGET_WORLD, DISTANCE_WORLD_UNITS
    ).resolve(context.document, None)
    image: np.ndarray = np.zeros((SIZE_PX, SIZE_PX, RGBA_CHANNELS), np.uint8)
    # A known zone centre exercises the same projection as object positions.
    monkeypatch.setattr(
        context.document,
        "zones",
        (SimpleNamespace(cells=(), centre=(*TARGET_WORLD, 0.0)),),
    )
    _draw_overlays(context, image, ["zones"], camera)
    np.testing.assert_array_equal(
        image[IMAGE_CENTRE_PX, IMAGE_CENTRE_PX], OVERLAY_COLOURS["zones"]
    )
    assert not np.any(image[0, 0])


def test_device_fallback_reports_reason_and_actual_view(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(*arguments: object) -> list[bytes]:
        raise DeviceUnavailable("device lost")

    monkeypatch.setattr(tools_render, "render_document", unavailable)
    result: ToolResult = tools_render.render_view(
        context, {"view": "game", "size": SIZE_PX}
    )
    assert result.data["renderer"] == "terrain-only"
    assert result.data["reason"] == "device lost"
    assert result.data["view"] == "top"
    assert result.data["requested_view"] == "game"


def test_host_failure_is_not_misreported_as_device_fallback(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed(*arguments: object) -> list[bytes]:
        raise RuntimeError("bad asset")

    monkeypatch.setattr(tools_render, "render_document", failed)
    with pytest.raises(RuntimeError, match="bad asset"):
        tools_render.render_view(context, {"size": SIZE_PX})


def test_host_plumbs_folders_current_planes_and_cameras(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    context.game = cast(
        Game,
        SimpleNamespace(
            data=SimpleNamespace(root=tmp_path / "game", mods=(tmp_path / "mod",))
        ),
    )
    monkeypatch.setattr(
        context.document,
        "heights",
        np.full_like(context.document.heights, ELEVATED_HEIGHT_RAW),
    )
    monkeypatch.setattr(context.document, "path", tmp_path / "unsaved.ted")
    camera: CameraSpec = CameraSpec("game", TARGET_WORLD)
    png: bytes = tools_render.encode_png(
        np.full((SIZE_PX, SIZE_PX, RGBA_CHANNELS), OPAQUE_ALPHA, np.uint8)
    )
    captured: list[dict[str, object]] = []

    def run(
        command: list[str],
        *,
        input: bytes,
        capture_output: bool,
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        captured.append(json.loads(input))
        assert command[-1] == "tededit.agent.render_host"
        return subprocess.CompletedProcess(
            command, 0, struct.pack(">I", len(png)) + png, b""
        )

    from tededit.agent import render_host

    def run_request(
        render_context: AgentContext, request: dict[str, object]
    ) -> subprocess.CompletedProcess[bytes]:
        return run(
            ["python", "tededit.agent.render_host"],
            input=json.dumps(request).encode(),
            capture_output=True,
            timeout=HOST_TIMEOUT_SECONDS,
            check=False,
        )

    monkeypatch.setattr(render_host, "run_host", run_request)
    assert render_document(context, [camera], SIZE_PX) == [png]
    assert captured[0]["particle_seconds"] == tools_render.REVIEW_PARTICLE_SECONDS
    assert captured[0]["map_path"] == str(tmp_path / "unsaved.ted")
    assert captured[0]["game"] == str(tmp_path / "game")
    assert captured[0]["mods"] == [str(tmp_path / "mod")]
    assert captured[0]["cameras"][0]["target"] == list(TARGET_WORLD)
    assert (
        base64.b64decode(captured[0]["planes"]["heights"]["contents"])
        == context.document.heights.tobytes()
    )


def test_compare_reads_virtual_reference_and_uses_same_cameras(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fake game data has no texture store for texture_edge_contrast or the paint layer's rock carriers.
    monkeypatch.setattr("tededit.agent.census.measure_texture_edge_contrast", lambda *_: None)
    monkeypatch.setattr("tededit.agent.census.measure_paint_layer", lambda *_: None)
    reads: list[str] = []
    cameras: list[CameraSpec] = []
    poses: list[EditorCamera] = []
    monkeypatch.setattr(
        context.document,
        "heights",
        np.full_like(context.document.heights, ELEVATED_HEIGHT_RAW),
    )

    def read(path: str) -> bytes:
        reads.append(path)
        return context.document.preview_bytes

    def render(
        render_context: AgentContext,
        camera: CameraSpec,
        size_px: int,
        overlays: list[str],
        captured: tools_render.CaptureResult | None = None,
    ) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        cameras.append(camera)
        poses.append(camera.resolve(render_context.document, None))
        return np.full(
            (size_px, size_px, 4), len(cameras), np.uint8
        ), tools_render.RenderMetadata("game-shader", camera.kind, size_px, overlays)

    context.game = cast(Game, SimpleNamespace(data=SimpleNamespace(read=read)))
    monkeypatch.setattr(headless, "provider_for", lambda *_: context.provider)
    monkeypatch.setattr(tools_render, "_render_camera", render)
    result: ToolResult = tools_render.compare_views(
        context,
        {
            "reference_map": "DATA/ART/MAPS/_MP_LAND_shipped.ted",
            "format": "png",
            "views": [{"view": "game", "size": SIZE_PX}],
        },
    )
    # Cameras also resolve once more per view for the shared world-units-per-pixel scale.
    assert reads[0] == "DATA/ART/MAPS/_MP_LAND_shipped.ted"
    assert reads[1:] and set(reads[1:]) == {camera_math.tactical.PATH}
    assert cameras[0] == cameras[1]
    np.testing.assert_array_equal(poses[0].target, poses[1].target)
    np.testing.assert_array_equal(poses[0].eye, poses[1].eye)
    image: np.ndarray = tools_render.decode_png(result.images[0].png)
    assert image.shape == (SIZE_PX, SIZE_PX * COMPARISON_COLUMNS, RGBA_CHANNELS)
    assert np.all(image[:, :SIZE_PX] == 1)
    assert np.all(image[:, SIZE_PX:] == COMPARISON_COLUMNS)


def test_live_capture_runs_on_gui_thread(
    app: QApplication,
    bridge_window: MainWindow,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gui_thread: int = get_ident()
    captured_threads: list[int] = []

    def capture(camera: object, size_px: int, *, game_view: bool = False, fog: bool = True) -> np.ndarray:
        captured_threads.append(get_ident())
        return np.full((size_px, size_px, 4), OPAQUE_ALPHA, np.uint8)

    monkeypatch.setattr(bridge_window.agent_bridge, "_capture_view", capture)
    result: ToolResult = finish(
        app,
        worker.submit(
            client.call, "render_view", {"view": "perspective", "size": SIZE_PX}
        ),
    )
    assert result.data["renderer"] == "game-shader"
    assert captured_threads == [gui_thread]


def test_live_capture_restores_camera_and_size_without_advancing_scene(
    context: AgentContext,
) -> None:
    from tededit.ui.d3d_view import D3DView

    camera: EditorCamera = CameraSpec("game", TARGET_WORLD).resolve(
        context.document, None
    )
    saved_camera: object = object()
    sync_flags: list[bool] = []
    image: np.ndarray = np.zeros((SIZE_PX, SIZE_PX, RGBA_CHANNELS), np.uint8)

    def sync(renderer: object, *, advance_particles: bool) -> None:
        sync_flags.append(advance_particles)

    surface: SimpleNamespace = SimpleNamespace(
        renderer=SimpleNamespace(capture=lambda *_: image),
        _failed=False,
        look_through=saved_camera,
        _capture_size=None,
        _sync_scene=sync,
        _scene_draws=lambda **_: [],
        clear_colour=(0.0, 0.0, 0.0),
    )
    result: np.ndarray = D3DView.capture_agent_frame(surface, camera, SIZE_PX)
    assert result is image
    assert surface.look_through is saved_camera
    assert surface._capture_size is None
    assert sync_flags == [False, False]
    assert np.all(image[..., -1] == OPAQUE_ALPHA)


@pytest.mark.parametrize("game_view", [False, True])
@pytest.mark.parametrize("fail_capture", [False, True])
def test_live_game_capture_hides_only_track_lines_and_restores_editor(
    context: AgentContext, game_view: bool, fail_capture: bool,
) -> None:
    from tededit.ui.d3d_view import D3DTerrainView, D3DView
    from tededit.d3d.renderer import TOPOLOGY_LINES, TOPOLOGY_TRIANGLES

    ribbon: tuple[int, ...] = (1, 1, 0, 1, -1, 1, 1, 1, TOPOLOGY_TRIANGLES, 0)
    guide: tuple[int, ...] = (1, 2, 0, 1, -1, 1, 1, -1, TOPOLOGY_LINES, -1)
    water_ribbon: tuple[int, ...] = (1, 3, 0, 1, -1, 1, 1, 1, TOPOLOGY_TRIANGLES, 0)
    water_guide: tuple[int, ...] = (1, 4, 0, 1, -1, 1, 1, -1, TOPOLOGY_LINES, -1)
    prims: SimpleNamespace = SimpleNamespace(draws=[guide, ribbon], water_track_draws=[water_guide, water_ribbon])
    captured: list[tuple[int, ...]] = []

    def capture(width: int, height: int, draws: list[tuple[int, ...]], colour: object) -> np.ndarray:
        captured.extend(draws)
        if fail_capture:
            raise RuntimeError("injected capture failure")
        return np.zeros((height, width, RGBA_CHANNELS), np.uint8)

    surface: SimpleNamespace = SimpleNamespace(
        renderer=SimpleNamespace(capture=capture), _failed=False, _scene=SimpleNamespace(draws=[]),
        look_through=None, _capture_size=None, _sky=None, _objects=None, _particles=None,
        _overlays=None, _prims=prims, _show_water=True, _water=None, _shadows=None, _post=None,
        _sync_scene=lambda *args, **kwargs: None, clear_colour=(0., 0., 0.), ghost_draws=[])
    surface._scene_draws = lambda **kwargs: D3DTerrainView._scene_draws(surface, **kwargs)
    camera: EditorCamera = CameraSpec("game", TARGET_WORLD).resolve(context.document, None)
    if fail_capture:
        with pytest.raises(RuntimeError, match="injected capture failure"):
            D3DView.capture_agent_frame(surface, camera, SIZE_PX, game_view=game_view)
    else:
        D3DView.capture_agent_frame(surface, camera, SIZE_PX, game_view=game_view)
    assert ribbon in captured and water_ribbon in captured
    assert (guide in captured) == (not game_view)
    assert (water_guide in captured) == (not game_view)
    assert not surface._agent_game_capture
    assert D3DTerrainView._scene_draws(surface, editing=False) == [guide, ribbon, water_guide, water_ribbon]
    assert prims.draws == [guide, ribbon] and prims.water_track_draws == [water_guide, water_ribbon]


@pytest.mark.parametrize("view", ["top", "perspective", "game"])
@pytest.mark.parametrize("flags", [0, 1, 2, 3, 4, 7])
def test_background_game_model_masks_guides_and_preserves_ribbon(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch, view: str, flags: int,
) -> None:
    from dataclasses import replace
    from tededit.agent import views
    from tededit.features import TrackInfo
    from tededit.model import MapModel

    track: TrackInfo = TrackInfo("river.tga", (), (), (("display_flags", flags), ("track_type", 0)))
    model: MapModel = replace(context.document.to_model(), tracks=(track,))
    monkeypatch.setattr(views, "editor_marker_ids", lambda *_: frozenset())
    rendered: MapModel = views.model_for_view(model, cast(object, None), view)
    expected_flags: int = flags & views.TRACK_RIBBON_DISPLAY_FLAG if view == "game" else flags
    assert dict(rendered.tracks[0].properties)["display_flags"] == expected_flags
    assert dict(rendered.tracks[0].properties)["track_type"] == 0
    assert dict(model.tracks[0].properties)["display_flags"] == flags
    if view != "game":
        assert rendered is model


def test_top_camera_uses_editor_overview_fit(context: AgentContext) -> None:
    camera: EditorCamera = CameraSpec("top", TARGET_WORLD).resolve(
        context.document, None
    )
    overview: EditorCamera = camera_math.overhead(context.document)
    assert camera.pitch_deg == overview.pitch_deg
    assert camera.distance == overview.distance
    np.testing.assert_array_equal(camera.target[:2], TARGET_WORLD)


@pytest.mark.parametrize("returncode", [DEVICE_UNAVAILABLE_EXIT, 1])
def test_host_distinguishes_device_failure_from_render_errors(
    context: AgentContext,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    returncode: int,
) -> None:
    context.game = cast(
        Game, SimpleNamespace(data=SimpleNamespace(root=tmp_path, mods=()))
    )

    def run(
        command: list[str],
        *,
        input: bytes,
        capture_output: bool,
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, returncode, b"", b"render reason")

    from tededit.agent import render_host

    def run_request(
        render_context: AgentContext, request: dict[str, object]
    ) -> subprocess.CompletedProcess[bytes]:
        return run(
            ["python", "tededit.agent.render_host"],
            input=json.dumps(request).encode(),
            capture_output=True,
            timeout=HOST_TIMEOUT_SECONDS,
            check=False,
        )

    monkeypatch.setattr(render_host, "run_host", run_request)
    expected_error: type[RuntimeError] = (
        DeviceUnavailable if returncode == DEVICE_UNAVAILABLE_EXIT else RuntimeError
    )
    with pytest.raises(expected_error, match="render reason"):
        render_document(context, [CameraSpec("game", TARGET_WORLD)], SIZE_PX)


class RenderHeartbeat(QObject):
    def __init__(self, release: Event, stop: Callable[[], None] | None = None) -> None:
        super().__init__()
        self.release: Event = release
        self.stop: Callable[[], None] | None = stop
        self.beats = 0

    def _on_timer_elapsed(self) -> None:
        self.beats += 1
        self.release.set()
        if self.stop is not None:
            self.stop()


def test_render_preparation_and_response_encoding_leave_gui_responsive(
    app: QApplication,
    bridge_window: MainWindow,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tededit.ui.agent_bridge as bridge_module

    gui_thread: int = get_ident()
    release: Event = Event()
    heartbeat: RenderHeartbeat = RenderHeartbeat(release)
    parsed_threads: list[int] = []
    encoded_threads: list[int] = []
    original_parse = MapDocument.from_bytes
    original_encode = bridge_module.encode_frame

    def parse(*arguments: object, **keywords: object) -> MapDocument:
        parsed_threads.append(get_ident())
        assert get_ident() != gui_thread
        assert release.wait(timeout=HEARTBEAT_TIMEOUT_SECONDS), (
            "GUI heartbeat must release expensive preparation"
        )
        return original_parse(*arguments, **keywords)

    def encode(reply: dict[str, object]) -> bytes:
        if "result" in reply:
            encoded_threads.append(get_ident())
        return original_encode(reply)

    def capture(camera: object, size_px: int, *, game_view: bool = False, fog: bool = True) -> np.ndarray:
        assert get_ident() == gui_thread
        return np.full((size_px, size_px, RGBA_CHANNELS), OPAQUE_ALPHA, np.uint8)

    monkeypatch.setattr(MapDocument, "from_bytes", parse)
    monkeypatch.setattr(bridge_module, "encode_frame", encode)
    monkeypatch.setattr(bridge_window.agent_bridge, "_capture_view", capture)
    call_later(1, heartbeat, heartbeat._on_timer_elapsed)
    result: ToolResult = finish(
        app, worker.submit(client.call, "render_view", {"size": SIZE_PX})
    )
    assert result.images
    assert heartbeat.beats == 1
    assert parsed_threads and all(thread != gui_thread for thread in parsed_threads)
    assert encoded_threads and all(thread != gui_thread for thread in encoded_threads)


def test_stop_is_serviced_between_live_views(
    app: QApplication,
    bridge_window: MainWindow,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tededit.agent.registry import AgentToolError

    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(bridge_window.document.preview_bytes)
    captures: list[int] = []
    heartbeat: RenderHeartbeat = RenderHeartbeat(
        Event(), bridge_window.agent_bridge.stop
    )

    def capture(camera: object, size_px: int, *, game_view: bool = False, fog: bool = True) -> np.ndarray:
        captures.append(size_px)
        call_later(0, heartbeat, heartbeat._on_timer_elapsed)
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8)

    def reference_render(*arguments: object) -> list[bytes]:
        return [
            tools_render.encode_png(
                np.zeros((SIZE_PX, SIZE_PX, RGBA_CHANNELS), np.uint8)
            )
        ]

    monkeypatch.setattr(bridge_window.agent_bridge, "_capture_view", capture)
    monkeypatch.setattr(tools_render, "render_document", reference_render)
    with pytest.raises(
        (AgentToolError, OSError), match="cancelled|closed|connection|disconnected"
    ):
        finish(
            app,
            worker.submit(
                client.call,
                "compare_views",
                {
                    "reference_map": str(reference),
                    "views": [{"size": SIZE_PX}, {"size": SIZE_PX}],
                },
            ),
        )
    assert captures == [SIZE_PX]
    assert heartbeat.beats == 1


@pytest.mark.parametrize("status", [-4, -1])
def test_live_device_classification_is_explicit(
    status: int,
) -> None:
    from tededit.d3d.renderer import RendererError

    def capture(camera: object, size_px: int, *, game_view: bool = False, fog: bool = True) -> np.ndarray:
        raise RendererError("injected scene failure", status)

    from tededit.ui.agent_bridge import AgentBridge

    bridge: object = SimpleNamespace(
        window=SimpleNamespace(
            terrain_view=SimpleNamespace(capture_agent_frame=capture)
        )
    )
    expected: type[RuntimeError] = DeviceUnavailable if status == -4 else RendererError
    with pytest.raises(expected, match="injected scene failure"):
        AgentBridge._capture_view(bridge, object(), SIZE_PX)


def test_live_thread_error_is_a_tool_error() -> None:
    def capture(camera: object, size_px: int, *, game_view: bool = False, fog: bool = True) -> np.ndarray:
        raise RuntimeError("wrong device thread")

    from tededit.ui.agent_bridge import AgentBridge

    bridge: object = SimpleNamespace(
        window=SimpleNamespace(
            terrain_view=SimpleNamespace(capture_agent_frame=capture)
        )
    )
    with pytest.raises(RuntimeError, match="wrong device thread") as failure:
        AgentBridge._capture_view(bridge, object(), SIZE_PX)
    assert not isinstance(failure.value, DeviceUnavailable)


def test_incomplete_capture_is_labelled(context: AgentContext) -> None:
    def capture(camera: object, size_px: int, *, game_view: bool = False, fog: bool = True) -> np.ndarray:
        context.render_diagnostics.extend(
            ["Missing texture rock.dds", "Object uploads pending"]
        )
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8)

    context.capture_view = capture
    result: ToolResult = tools_render.render_view(context, {"size": SIZE_PX})
    assert result.data["complete"] is False
    assert "incomplete" in result.summary
    assert result.data["diagnostics"] == (
        "Missing texture rock.dds",
        "Object uploads pending",
    )
    assert result.data["particle_time"] == "live retained snapshot"


def test_compare_checks_cancellation_before_each_view(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tededit.agent.registry import AgentToolError

    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(context.document.preview_bytes)
    calls: list[AgentContext] = []
    cancelled: Event = Event()

    def check_cancelled() -> None:
        if cancelled.is_set():
            raise AgentToolError("Agent call cancelled")

    def render(
        render_context: AgentContext,
        camera: CameraSpec,
        size_px: int,
        overlays: list[str],
    ) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        calls.append(render_context)
        if len(calls) == COMPARISON_COLUMNS:
            cancelled.set()
        return np.zeros(
            (size_px, size_px, RGBA_CHANNELS), np.uint8
        ), tools_render.RenderMetadata(
            "game-shader",
            camera.kind,
            size_px,
            overlays,
        )

    context.check_cancelled = check_cancelled
    monkeypatch.setattr(tools_render, "_render_camera", render)
    with pytest.raises(AgentToolError, match="cancelled"):
        tools_render.compare_views(
            context,
            {
                "reference_map": str(reference),
                "views": [{"size": SIZE_PX}, {"size": SIZE_PX}],
            },
        )
    assert len(calls) == COMPARISON_COLUMNS


def test_host_cancel_terminates_and_reaps_child(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tededit.agent import render_host
    from tededit.agent.registry import AgentToolError

    class Child:
        args: tuple[str, ...] = ("render_host",)
        returncode: int | None = None
        terminated = False
        reaped = False

        def communicate(
            self, input: bytes | None = None, timeout: float | None = None
        ) -> tuple[bytes, bytes]:
            if self.terminated:
                self.reaped = True
                return b"", b""
            cancelled.set()
            raise subprocess.TimeoutExpired(self.args, timeout)

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = -1

    cancelled: Event = Event()
    child: Child = Child()

    def check_cancelled() -> None:
        if cancelled.is_set():
            raise AgentToolError("Agent call cancelled")

    context.check_cancelled = check_cancelled
    monkeypatch.setattr(subprocess, "Popen", lambda *arguments, **keywords: child)
    with pytest.raises(AgentToolError, match="cancelled"):
        render_host.run_host(context, {})
    assert child.terminated and child.reaped


def test_overall_render_deadline_prevents_child_launch(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tededit.agent import render_host
    from tededit.agent.registry import AgentToolError

    context.render_deadline_seconds = monotonic() - 1.0

    def launch(*arguments: object, **keywords: object) -> None:
        pytest.fail("Expired request must not launch a child")

    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(AgentToolError, match="deadline"):
        render_host.run_host(context, {})


@pytest.mark.parametrize("limit", ["child", "request"])
def test_host_deadlines_terminate_and_reap_active_child(
    context: AgentContext,
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
) -> None:
    from tededit.agent import render_host
    from tededit.agent.registry import AgentToolError

    class Child:
        args: tuple[str, ...] = ("render_host",)
        returncode: int | None = None
        terminated = False
        reaped = False

        def communicate(
            self, input: bytes | None = None, timeout: float | None = None
        ) -> tuple[bytes, bytes]:
            if self.terminated:
                self.reaped = True
                return b"", b""
            clock[0] += HOST_TIMEOUT_SECONDS + 1.0
            raise subprocess.TimeoutExpired(self.args, timeout)

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = -1

    clock: list[float] = [0.0]
    child: Child = Child()
    context.render_deadline_seconds = (
        HOST_TIMEOUT_SECONDS / COMPARISON_COLUMNS
        if limit == "request"
        else HOST_TIMEOUT_SECONDS * COMPARISON_COLUMNS
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *arguments, **keywords: child)
    monkeypatch.setattr(render_host, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tools_render, "monotonic", lambda: clock[0])
    with pytest.raises(AgentToolError, match="deadline|timeout"):
        render_host.run_host(context, {})
    assert child.terminated and child.reaped


def test_live_capture_budget_reports_clear_error(
    app: QApplication,
    bridge_window: MainWindow,
    client: LiveSession,
    worker: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tededit.ui.agent_bridge as bridge_module
    from tededit.agent.registry import AgentToolError

    clock: list[float] = [0.0]

    def capture(camera: object, size_px: int, *, game_view: bool = False, fog: bool = True) -> np.ndarray:
        clock[0] += bridge_module.LIVE_CAPTURE_TIMEOUT_SECONDS + 1.0
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8)

    monkeypatch.setattr(bridge_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(bridge_window.agent_bridge, "_capture_view", capture)
    with pytest.raises(AgentToolError, match="Live capture time limit exceeded"):
        finish(app, worker.submit(client.call, "render_view", {"size": SIZE_PX}))


def test_host_asset_diagnostics_are_returned(
    context: AgentContext, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tededit.agent import render_host

    context.game = cast(
        Game, SimpleNamespace(data=SimpleNamespace(root=tmp_path, mods=()))
    )
    png: bytes = tools_render.encode_png(
        np.zeros((SIZE_PX, SIZE_PX, RGBA_CHANNELS), np.uint8)
    )
    diagnostics: list[str] = [
        "Missing texture rock.dds",
        "Object model house.alo unavailable",
        "Particle system smoke.alo unavailable",
    ]

    def run(
        render_context: AgentContext, request: dict[str, object]
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            [],
            0,
            struct.pack(">I", len(png)) + png,
            (render_host.DIAGNOSTIC_PREFIX + json.dumps(diagnostics)).encode(),
        )

    monkeypatch.setattr(render_host, "run_host", run)
    result: ToolResult = tools_render.render_view(context, {"size": SIZE_PX})
    assert result.data["diagnostics"] == tuple(diagnostics)
    assert result.data["complete"] is False
    assert result.data["particle_seconds"] == render_host.REVIEW_PARTICLE_SECONDS


def test_live_readiness_reports_missing_assets_and_pending_uploads() -> None:
    from tededit.ui.d3d_view import D3DTerrainView

    surface: object = SimpleNamespace(
        _scene=None,
        _model=None,
        _reported_failures=("Missing colour texture",),
        _textures_delivered=False,
        _object_assets=None,
        _particle_assets=None,
        _objects=SimpleNamespace(uploads_pending=True),
    )
    diagnostics: list[str] = D3DTerrainView.agent_capture_diagnostics(surface)
    assert "Scene has not been initialized" in diagnostics
    assert "Missing colour texture" in diagnostics
    assert "Terrain textures have not been delivered" in diagnostics
    assert "Object assets have not been delivered" in diagnostics
    assert "Particle assets have not been delivered" in diagnostics
    assert "Object material uploads are pending" in diagnostics


def test_live_review_scene_errors_propagate() -> None:
    from tededit.ui.d3d_view import D3DTerrainView

    def fail_lighting(lighting: object) -> None:
        raise RuntimeError("injected object scene bug")

    surface: object = SimpleNamespace(
        _agent_capture=True,
        _objects=SimpleNamespace(set_lighting=fail_lighting),
        _model=None,
        _frame_inputs=lambda camera, size: (camera, size),
    )
    with pytest.raises(RuntimeError, match="injected object scene bug"):
        D3DTerrainView._sync_objects(surface, object(), (SIZE_PX, SIZE_PX))


def test_compare_labels_fallback_timing_and_incompleteness(
    context: AgentContext,
    tmp_path: Path,
) -> None:
    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(context.document.preview_bytes)
    context.capture_view = lambda camera, size_px: np.zeros(
        (size_px, size_px, RGBA_CHANNELS),
        np.uint8,
    )
    result: ToolResult = tools_render.compare_views(
        context,
        {
            "reference_map": str(reference),
            "views": [{"size": SIZE_PX}],
        },
    )
    assert result.data["complete"] is False
    assert "incomplete" in result.summary
    # One fallen-back side pairs both sides as terrain-only overviews at one scale.
    assert "session (left, terrain-only), reference (right, terrain-only)" in result.images[0].caption
    assert "particles omitted" in result.images[0].caption
    assert "None" not in result.images[0].caption


def test_host_disables_fog_only_for_top_review(
    app: QApplication, context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tededit.agent import render_host
    from tededit.d3d import effects, objects, particle_scene, renderer, scene, sky
    from tededit import gamedata
    from tededit.tools import render_capture

    monkeypatch.setattr(QApplication, "platformName", lambda self: "windows")
    monkeypatch.setattr(renderer, "load_dll", Mock())
    monkeypatch.setattr(renderer, "Renderer", MagicMock())
    monkeypatch.setattr(gamedata, "GameData", Mock())
    monkeypatch.setattr(effects, "EffectLibrary", Mock())
    monkeypatch.setattr(scene, "load_texture_bytes", Mock(return_value=({}, [])))
    monkeypatch.setattr(objects, "load_object_assets", Mock())
    monkeypatch.setattr(sky, "sky_settings", Mock(return_value=None))
    monkeypatch.setattr(sky, "load_sky_assets", Mock(return_value=None))
    monkeypatch.setattr(particle_scene, "object_sources", Mock(return_value=[]))
    monkeypatch.setattr(particle_scene, "sky_sources", Mock(return_value=[]))
    monkeypatch.setattr(particle_scene, "load_particle_assets", Mock())
    monkeypatch.setattr(camera_math, "game_table", Mock(return_value=camera_math.GameCameraTable(
        GAME_PITCH_DEGREES, GAME_FOV_DEGREES, GAME_DISTANCE_WORLD_UNITS)))
    capture: Mock = Mock(return_value=np.zeros((SIZE_PX, SIZE_PX, RGBA_CHANNELS), np.uint8))
    monkeypatch.setattr(render_capture, "capture_scene", capture)
    cameras: list[CameraSpec] = [CameraSpec("top", TARGET_WORLD), CameraSpec("game", TARGET_WORLD),
                                CameraSpec("perspective", TARGET_WORLD)]
    request: render_host.RenderRequest = {
        "map_path": None,
        "map_bytes": base64.b64encode(context.document.preview_bytes).decode("ascii"),
        "planes": {}, "game": "fake-game", "mods": [],
        "cameras": [cast(render_host.CameraFields, asdict(camera)) for camera in cameras],
        "size_px": SIZE_PX, "particle_seconds": render_host.REVIEW_PARTICLE_SECONDS,
    }
    images: list[bytes] = render_host.capture_request(request)
    assert len(images) == len(cameras)
    assert [call.kwargs["fog"] for call in capture.call_args_list] == [False, True, True]
    assert all(call.kwargs["boundary"] is False for call in capture.call_args_list)


@pytest.mark.parametrize("shell", ["modern", "legacy"])
def test_live_render_preserves_collapsed_browser_and_view_geometry(
    app: QApplication, bridge_window: MainWindow, worker: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch, shell: str,
) -> None:
    from PySide6.QtCore import QRect
    from PySide6.QtTest import QTest
    from test_ui_agent_bridge import LAYOUT_SETTLE_MS

    window: MainWindow = bridge_window
    window._replace_shell(shell)
    window.view_host.show_workspace("3d")
    if shell == "modern":
        window.shell.browser.set_collapsed(True)
    app.processEvents()
    QTest.qWait(LAYOUT_SETTLE_MS)
    app.processEvents()
    view_geometry: QRect = window.terrain_view.geometry()
    central_geometry: QRect = window.centralWidget().geometry()

    def capture(camera: EditorCamera, size_px: int, *, game_view: bool = False, fog: bool = True) -> np.ndarray:
        assert game_view
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8)

    monkeypatch.setattr(window.terrain_view, "capture_agent_frame", capture, raising=False)
    session: LiveSession = finish(app, worker.submit(LiveSession, window.agent_bridge.directory))
    try:
        finish(app, worker.submit(session.call, "render_view", {"view": "game", "size": SIZE_PX}))
    finally:
        session.close()
    QTest.qWait(LAYOUT_SETTLE_MS)
    assert window.terrain_view.geometry() == view_geometry
    assert window.centralWidget().geometry() == central_geometry
    if shell == "modern":
        assert window.shell.browser.collapsed
