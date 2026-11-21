"""One hidden D3D host per request; JSON stdin and length-prefixed PNG stdout.
Run with python -m tededit.agent.render_host; snapshots never become disk files.
"""

from __future__ import annotations

import base64
import json
import struct
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path
from time import monotonic
from typing import Literal, TypedDict, cast

import numpy as np

from tededit.document import MapDocument
from tededit.model import MapModel

from .registry import AgentContext, AgentToolError
from .views import CameraSpec, model_for_view

HOST_TIMEOUT_SECONDS = 180
REQUEST_TIMEOUT_SECONDS = 240
HOST_POLL_SECONDS = 0.05
HOST_REAP_TIMEOUT_SECONDS = 2.0
REVIEW_PARTICLE_SECONDS = 2.0
DIAGNOSTIC_PREFIX = "RENDER_DIAGNOSTICS: "
DEVICE_UNAVAILABLE_EXIT = 2
DEVICE_UNAVAILABLE_STATUSES = frozenset((1, -4, -5))
PNG_LENGTH_BYTES = 4
PLANE_NAMES = ("heights", "layers", "passability", "light")


class DeviceUnavailable(RuntimeError):
    """The caller can still provide the explicitly labelled terrain fallback."""


class PlaneSnapshot(TypedDict):
    dtype: str
    shape: list[int]
    contents: str


class CameraFields(TypedDict):
    kind: Literal["top", "game", "perspective"]
    target: tuple[float, float]
    distance: float | None
    yaw_degrees: float
    pitch_degrees: float | None
    target_height_world_units: float | None


class RenderRequest(TypedDict):
    map_path: str | None
    map_bytes: str
    planes: dict[str, PlaneSnapshot]
    game: str
    mods: list[str]
    cameras: list[CameraFields]
    size_px: int
    particle_seconds: float


def render_document(
    context: AgentContext, cameras: list[CameraSpec], size_px: int
) -> list[bytes]:
    context = replace(context)
    if context.game is None or not hasattr(context.game.data, "root"):
        raise DeviceUnavailable(
            "No configured game folder for the game-shader renderer"
        )
    planes: dict[str, PlaneSnapshot] = {}
    for name in PLANE_NAMES:
        plane: np.ndarray | None = getattr(context.document, name)
        if plane is not None:
            planes[name] = {
                "dtype": plane.dtype.str,
                "shape": list(plane.shape),
                "contents": base64.b64encode(plane.tobytes()).decode("ascii"),
            }
    request: RenderRequest = {
        "map_path": str(context.document.path) if context.document.path else None,
        "map_bytes": base64.b64encode(context.document.preview_bytes).decode("ascii"),
        "planes": planes,
        "game": str(context.game.data.root),
        "mods": [str(mod) for mod in context.game.data.mods],
        "cameras": [cast(CameraFields, asdict(camera)) for camera in cameras],
        "size_px": size_px,
        "particle_seconds": REVIEW_PARTICLE_SECONDS,
    }
    completed: subprocess.CompletedProcess[bytes] = run_host(context, request)
    if completed.returncode == DEVICE_UNAVAILABLE_EXIT:
        raise DeviceUnavailable(
            completed.stderr.decode("utf-8", errors="replace").strip()
        )
    if completed.returncode:
        raise RuntimeError(
            "Render host failed: " + completed.stderr.decode("utf-8", errors="replace")
        )
    for line in completed.stderr.decode("utf-8", errors="replace").splitlines():
        if line.startswith(DIAGNOSTIC_PREFIX):
            context.render_diagnostics.extend(
                json.loads(line[len(DIAGNOSTIC_PREFIX) :])
            )
    images: list[bytes] = []
    offset_bytes = 0
    for camera in cameras:
        length_bytes: int = struct.unpack_from(">I", completed.stdout, offset_bytes)[0]
        offset_bytes += PNG_LENGTH_BYTES
        images.append(completed.stdout[offset_bytes : offset_bytes + length_bytes])
        offset_bytes += length_bytes
    if offset_bytes != len(completed.stdout) or any(
        not png.startswith(b"\x89PNG\r\n\x1a\n") for png in images
    ):
        raise RuntimeError("Invalid render host PNG response")
    return images


def _exchange_host(child: subprocess.Popen[bytes], payload: bytes) -> tuple[bytes, bytes]:
    pending_payload: bytes | None = payload
    while True:
        try:
            return child.communicate(pending_payload, timeout=HOST_POLL_SECONDS)
        except subprocess.TimeoutExpired:
            # communicate retains the input buffer across timed waits.
            pending_payload = None


def run_host(
    context: AgentContext, request: RenderRequest
) -> subprocess.CompletedProcess[bytes]:
    from .tools_render import prepare_review

    prepare_review(context)
    child_deadline_seconds: float = monotonic() + HOST_TIMEOUT_SECONDS
    payload: bytes = json.dumps(request).encode("utf-8")
    child: subprocess.Popen[bytes] = subprocess.Popen(
        ([str(Path(sys.executable).with_name("tededit-mcp.exe")), "--render-host"]
         if getattr(sys, "frozen", False) else
         [sys.executable, "-m", "tededit.agent.render_host"]),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    exchange_worker: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=1)
    # On Windows communicate's stdin.write can block before its timeout starts.
    # Only this worker touches the pipes; the caller can always kill the child.
    exchange: Future[tuple[bytes, bytes]] = exchange_worker.submit(_exchange_host, child, payload)
    try:
        while True:
            prepare_review(context)
            if monotonic() >= child_deadline_seconds:
                raise AgentToolError("Render host child timeout exceeded")
            try:
                stdout: bytes
                stderr: bytes
                stdout, stderr = exchange.result(timeout=HOST_POLL_SECONDS)
                return subprocess.CompletedProcess(
                    child.args, child.returncode, stdout, stderr
                )
            except FutureTimeoutError:
                continue
    finally:
        if child.poll() is None:
            child.terminate()
        try:
            exchange.result(timeout=HOST_REAP_TIMEOUT_SECONDS)
        except FutureTimeoutError:
            child.kill()
            exchange.result()
        finally:
            exchange_worker.shutdown(wait=True)


def capture_request(request: RenderRequest) -> list[bytes]:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QWidget

    from tededit.d3d.effects import EffectLibrary
    from tededit.d3d.objects import ObjectAssets, load_object_assets, object_request
    from tededit.d3d.particle_scene import (
        ParticleAssetCache,
        ParticleAssets,
        ParticleSource,
        load_particle_assets,
        object_sources,
        particle_request,
        sky_sources,
        weather_scenario_name,
    )
    from tededit.d3d.prim_scene import prim_texture_names
    from tededit.d3d.renderer import Renderer, RendererError, load_dll
    from tededit.d3d.scene import load_texture_bytes, terrain_texture_names
    from tededit.d3d.sky import (
        SKY_ASSETS_KEY,
        SkyAssets,
        SkySettings,
        load_sky_assets,
        sky_settings,
    )
    from tededit.d3d.water_scene import water_texture_names
    from tededit.gamedata import GameData
    from tededit.tools.render_capture import capture_scene

    from .tools_render import encode_png

    application: QApplication = QApplication.instance() or QApplication([])
    if application.platformName().lower() != "windows":
        raise DeviceUnavailable("D3D9 requires the Windows display platform")
    try:
        load_dll()
    except (ImportError, OSError) as error:
        raise DeviceUnavailable(str(error)) from error
    document: MapDocument = MapDocument.from_bytes(
        base64.b64decode(request["map_bytes"]),
        path=request["map_path"],
        persist_cache=False,
    )
    for name, plane in request["planes"].items():
        setattr(
            document,
            name,
            np.frombuffer(
                base64.b64decode(plane["contents"]), dtype=plane["dtype"]
            ).reshape(plane["shape"]),
        )
    model: MapModel = document.to_model()
    game: GameData = GameData(request["game"], mods=request["mods"])
    xml: GameData = GameData(request["game"], mods=request["mods"], patches=False)
    texture_names: dict[object, str] = (
        terrain_texture_names(model, document) if model.heights is not None else {}
    )
    texture_names.update(prim_texture_names(model))
    texture_names.update(water_texture_names(document))
    textures: dict[object, bytes | SkyAssets]
    failures: list[str]
    textures, failures = load_texture_bytes(game, texture_names)
    for failure in failures:
        print(f"Texture lookup: {failure}", file=sys.stderr)
    settings: SkySettings | None = sky_settings(document)
    textures[SKY_ASSETS_KEY] = load_sky_assets(
        game, settings.request if settings else None
    )
    objects: ObjectAssets = load_object_assets(
        game, object_request(model, document), xml_gamedata=xml
    )
    sources: list[ParticleSource] = object_sources(model, objects) + sky_sources(
        textures[SKY_ASSETS_KEY], settings, model.heights
    )
    particles: ParticleAssets = load_particle_assets(
        game,
        particle_request(sources, weather_scenario_name(document)),
        ParticleAssetCache(),
        xml_gamedata=xml,
    )
    effects: EffectLibrary = EffectLibrary(game)
    window: QWidget = QWidget()
    window.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
    size_px: int = request["size_px"]
    window.resize(size_px, size_px)
    try:
        images: list[bytes] = []
        for camera_fields in request["cameras"]:
            try:
                renderer: Renderer = Renderer(int(window.winId()), size_px, size_px)
            except (OSError, ImportError) as error:
                raise DeviceUnavailable(str(error)) from error
            # capture_scene owns temporary GPU scenes until the device closes.
            # A fresh device bounds their lifetime while CPU assets stay shared.
            with renderer:
                camera: CameraSpec = CameraSpec(**camera_fields)
                image: np.ndarray = capture_scene(
                    renderer,
                    effects,
                    model_for_view(model, objects, camera.kind),
                    document,
                    textures,
                    camera.resolve(document, game),
                    size_px,
                    size_px,
                    objects=objects,
                    particles=particles,
                    boundary=False,
                    # Full-map review cameras sit beyond the map's gameplay fog, which washes them out.
                    fog=camera.kind != "top" and not camera.whole_playable_area,
                    seconds=request["particle_seconds"],
                    particle_seconds=request["particle_seconds"],
                )
                images.append(encode_png(image))
        return images
    except RendererError as error:
        if error.status in DEVICE_UNAVAILABLE_STATUSES:
            raise DeviceUnavailable(str(error)) from error
        raise
    finally:
        window.close()


def main() -> int:
    request: RenderRequest = cast(RenderRequest, json.load(sys.stdin))
    try:
        # Asset diagnostics must never contaminate the binary stdout protocol.
        with redirect_stdout(sys.stderr):
            diagnostics: StringIO = StringIO()
            with redirect_stderr(diagnostics):
                images: list[bytes] = capture_request(request)
            print(
                DIAGNOSTIC_PREFIX + json.dumps(diagnostics.getvalue().splitlines()),
                file=sys.stderr,
            )
    except DeviceUnavailable as error:
        print(str(error), file=sys.stderr)
        return DEVICE_UNAVAILABLE_EXIT
    for png in images:
        sys.stdout.buffer.write(struct.pack(">I", len(png)) + png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
