"""Acceptance regressions for clean review frames and bounded background batches.
Native D3D presentation remains the responsibility of the native acceptance run.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic
from types import ModuleType, SimpleNamespace
from typing import Any, Literal, cast
from collections.abc import Callable
from unittest.mock import Mock
from xml.etree.ElementTree import Element

import anyio
import numpy as np
import pytest
from mcp import ClientSession, types

from tededit import definitions, fields, headless, kernel
from tededit.agent import render_host, tools_render
from tededit.agent.background import BackgroundSession, GameFolders
from tededit.agent.registry import AgentContext, AgentToolError
from tededit.agent.results import ToolResult
from tededit.agent.sessions import SessionTable
from tededit.agent.views import CameraSpec, model_for_view
from tededit.d3d import particle_scene
from tededit.d3d.camera import EditorCamera
from tededit.d3d.objects import ObjectAssets, ObjectRequest, ObjectType, resolve_type
from tededit.d3d.sky import SkyAssets, SkySettings, load_sky_assets, sky_settings
from tededit.document import MapDocument
from tededit.features import ZoneInfo
from tededit.gamedata import GameData, find_game_roots
from tededit.model import MapModel, ObjectInfo
from tededit.templates import XmlCatalogue
from test_agent_server import data_of, run_with_client
from test_d3d_particle_scene import CAMERA, EFFECTS, FakeRenderer, assets, place, scene_with, spread
from test_particle_alo import system

SIZE_PX = 64
RGBA_CHANNELS = 4
VIEW_COUNT = 4
PIPE_PAYLOAD_BYTES = 2 * 1024 * 1024
PIPE_TIMEOUT_SECONDS = 0.2
BATCH_TIMEOUT_SECONDS = 15.0
WORKER_TIMEOUT_SECONDS = 3.0
STALLED_CHILD_SECONDS = 30.0
STDERR_PAYLOAD_BYTES = 256 * 1024
BYTE_VALUE_COUNT = 256
RANDOM_SEED = 0
PARTICLE_STEP_SECONDS = 0.5
SPACE_EXTENT_WORLD_UNITS = "1000x1000"
SUN_INTENSITY_RATIO = 0.75
BATCH_SIZE_PX = 256
TARGET_WORLD_UNITS = (320., 320.)
MARKER_CRC = 1
MINE_CRC = 2
STRUCTURE_MARKER_CRC = 3


@pytest.fixture
def background() -> BackgroundSession:
    document: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=False)
    return BackgroundSession("acceptance", document, None)


@pytest.mark.parametrize("missing, complete", [
    (("LENSFLARE0.ALO",), True),
    (("P_MISSING_MAP_SMOKE.ALO",), False),
    (("LENSFLARE0.ALO", "P_MISSING_MAP_SMOKE.ALO"), False),
])
def test_only_known_optional_proxy_leaves_render_complete(
    background: BackgroundSession, missing: tuple[str, ...], complete: bool,
) -> None:
    scene: particle_scene.ParticleScene = particle_scene.ParticleScene(FakeRenderer(), EFFECTS)
    scene.set_assets(particle_scene.ParticleAssets(
        particle_scene.ParticleRequest(missing), {}, {}, missing=missing,
    ))

    def capture(camera: EditorCamera, size_px: int, *, fog: bool = True) -> np.ndarray:
        background.context.render_diagnostics.extend(scene._status([]))
        return np.zeros((size_px, size_px, RGBA_CHANNELS), np.uint8)

    background.context.capture_view = capture
    result: ToolResult = background.call("render_view", {"view": "game", "size": SIZE_PX})
    assert result.data["complete"] is complete
    assert "LENSFLARE0.ALO" not in str(result.data["diagnostics"])
    if not complete:
        assert "P_MISSING_MAP_SMOKE.ALO" in str(result.data["diagnostics"])


def test_stock_kessel_lensflare_is_not_a_missing_particle_asset() -> None:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    game: GameData = GameData(roots[0])
    document: MapDocument = MapDocument.from_bytes(
        game.read("DATA/ART/MAPS/_MP_SPACE_KESSEL.TED"), persist_cache=False,
    )
    settings: SkySettings | None = sky_settings(document)
    assert settings is not None
    sky: SkyAssets = load_sky_assets(game, settings.request)
    sources: list[particle_scene.ParticleSource] = particle_scene.sky_sources(sky, settings, None)
    assert "LENSFLARE0.ALO" in {source.file for source in sources}
    assert not game.exists("DATA/ART/MODELS/LENSFLARE0.ALO")
    assert game.exists("DATA/XML/LENSFLARES.XML")
    loaded: particle_scene.ParticleAssets = particle_scene.load_particle_assets(
        game, particle_scene.particle_request(sources),
    )
    assert "LENSFLARE0.ALO" in loaded.missing
    scene: particle_scene.ParticleScene = particle_scene.ParticleScene(FakeRenderer(), EFFECTS)
    scene.set_assets(loaded)
    assert "LENSFLARE0.ALO" not in str(scene._status([]))


@pytest.mark.parametrize("marker_field", ["<Is_Marker>Yes</Is_Marker>", "<Behavior>MARKER</Behavior>"])
def test_xml_markers_are_hidden_only_from_game_models(
    background: BackgroundSession, marker_field: str,
) -> None:
    parser: ModuleType = kernel.import_kernel_module("xml_tolerant")
    synth: ModuleType = kernel.import_kernel_module("ted_object_synth")
    root: Any
    _warnings: list[object]
    root, _warnings = parser.parse_bytes((
        '<Objects><Marker Name="Aid">' + marker_field + '</Marker>'
        '<Marker Name="CustomAid"><Variant_Of_Existing_Type>Aid</Variant_Of_Existing_Type>'
        '</Marker><GenericObject Name="Mine"><LandBehavior>CAPTURE_POINT</LandBehavior>'
        '</GenericObject></Objects>'
    ).encode("utf-8"))
    catalogue: dict[str, object] = {node.attrib["Name"].upper(): node for node in root.children}
    marker: ObjectType = resolve_type(synth, catalogue, "CUSTOMAID", MARKER_CRC, "land")
    mine: ObjectType = resolve_type(synth, catalogue, "MINE", MINE_CRC, "land")
    assert marker.editor_only and not mine.editor_only
    assets: ObjectAssets = ObjectAssets(ObjectRequest("land", (MARKER_CRC, MINE_CRC)),
                                        {MARKER_CRC: marker, MINE_CRC: mine}, {}, {}, ())
    model: MapModel = replace(background.context.document.to_model(), objects=(
        ObjectInfo(MARKER_CRC, MARKER_CRC, (0., 0., 0.), (0., 0., 0.), False),
        ObjectInfo(MINE_CRC, MINE_CRC, (0., 0., 0.), (0., 0., 0.), False),
    ))
    assert model_for_view(model, assets, "game").objects == (model.objects[-1],)
    assert model_for_view(model, assets, "top") is model
    assert model_for_view(model, assets, "perspective") is model
    assert model.objects[0].objectid == MARKER_CRC


def test_structure_markers_stay_in_game_models(background: BackgroundSession) -> None:
    parser: ModuleType = kernel.import_kernel_module("xml_tolerant")
    synth: ModuleType = kernel.import_kernel_module("ted_object_synth")
    root: Any
    _warnings: list[object]
    root, _warnings = parser.parse_bytes((
        '<Objects><Marker Name="Aid"><Is_Marker>Yes</Is_Marker></Marker>'
        '<MultiplayerStructureMarker Name="Barracks"><Is_Marker>Yes</Is_Marker>'
        '<Marker_For_Specific_Object_Type>R_Ground_Barracks_Build_Pad</Marker_For_Specific_Object_Type>'
        '</MultiplayerStructureMarker></Objects>'
    ).encode("utf-8"))
    catalogue: dict[str, object] = {node.attrib["Name"].upper(): node for node in root.children}
    aid: ObjectType = resolve_type(synth, catalogue, "AID", MARKER_CRC, "land")
    barracks: ObjectType = resolve_type(synth, catalogue, "BARRACKS", STRUCTURE_MARKER_CRC, "land")
    assert barracks.editor_only and barracks.structure_stand_in and not aid.structure_stand_in
    assets: ObjectAssets = ObjectAssets(ObjectRequest("land", (MARKER_CRC, STRUCTURE_MARKER_CRC)),
                                        {MARKER_CRC: aid, STRUCTURE_MARKER_CRC: barracks}, {}, {}, ())
    model: MapModel = replace(background.context.document.to_model(), objects=(
        ObjectInfo(MARKER_CRC, MARKER_CRC, (0., 0., 0.), (0., 0., 0.), False),
        ObjectInfo(STRUCTURE_MARKER_CRC, STRUCTURE_MARKER_CRC, (0., 0., 0.), (0., 0., 0.), False),
    ))
    assert model_for_view(model, assets, "game").objects == (model.objects[-1],)


@pytest.mark.parametrize("view, overlays, has_zone", [
    ("top", [], False), ("top", ["zones"], True),
    ("perspective", [], False), ("game", ["zones", "markers", "grid"], False),
])
def test_planning_overlays_are_explicit_and_game_frames_are_clean(
    background: BackgroundSession, view: str, overlays: list[str], has_zone: bool,
) -> None:
    document: MapDocument = background.context.document
    zone: ZoneInfo = ZoneInfo(1, "Zone", (*TARGET_WORLD_UNITS, 0.), (), (), (), 0)
    context: AgentContext = replace(background.context)
    context.document = cast(MapDocument, SimpleNamespace(
        kind="land", zones=(zone,), objects=(), light=None,
        placement_bounds=document.placement_bounds, to_model=document.to_model,
    ))
    plain: np.ndarray = np.zeros((SIZE_PX, SIZE_PX, RGBA_CHANNELS), np.uint8)

    def capture(camera: EditorCamera, size_px: int, *, fog: bool = True) -> np.ndarray:
        return plain.copy()

    context.capture_view = capture
    context.capture_game_view = capture
    image: np.ndarray
    details: tools_render.RenderMetadata
    image, details = tools_render._render_camera(
        context, CameraSpec(cast(Literal["top", "game", "perspective"], view), TARGET_WORLD_UNITS), SIZE_PX, overlays,
    )
    assert bool(np.any(image)) is has_zone
    assert details.overlay == ([] if view == "game" else overlays)


def test_space_preset_discovery_loads_applicable_sets_and_explains_refusals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument = MapDocument.new("space", extent=SPACE_EXTENT_WORLD_UNITS, persist_cache=False)
    source: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=False)
    source.set_field("env.sun_intensity", {"env": 0}, SUN_INTENSITY_RATIO)
    source.set_field("env.skydome_primary", {"env": 0}, "SPACE_SKY")
    space_preset: str = "DATA/SPACE.TEE"
    land_preset: str = "DATA/TEMPERATE.TEE"
    multi_preset: str = "DATA/MULTI.TEE"
    contents: dict[str, bytes] = {space_preset: source.export_environment_set()}
    source.set_field("env.skydome_primary", {"env": 0}, "LAND_SKY")
    contents[land_preset] = source.export_environment_set()
    source.add_environment()
    contents[multi_preset] = source.export_environment_set()
    game_files: Mock = Mock()
    game_files.list.return_value = sorted(contents)
    game_files.read.side_effect = contents.__getitem__
    game: headless.Game = headless.Game(game_files, {}, XmlCatalogue({}, [], (), {"land": (), "space": ()}))
    session: BackgroundSession = BackgroundSession("space", document, None)
    session.context.game = game
    parsed: definitions.ParsedXml = definitions.ParsedXml({}, {
        "SPACE_SKY": Element("SpacePrimarySkydome", {"Name": "SPACE_SKY"}),
        "LAND_SKY": Element("LandPrimarySkydome", {"Name": "LAND_SKY"}),
    }, {})
    monkeypatch.setattr(definitions, "parsed_xml", Mock(return_value=parsed))
    result: ToolResult = session.call("list_environment_presets", {})
    assert result.data["presets"] == [space_preset]
    reasons: dict[str, str] = {row["name"]: row["reason"] for row in result.data["inapplicable_presets"]}
    assert "not a space primary skydome" in reasons[land_preset]
    assert "one environment record" in reasons[multi_preset]
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError, match="not a space primary skydome"):
        session.call("set_environment", {"preset": land_preset})
    assert document.preview_bytes == before
    assert session.call("set_environment", {"preset": result.data["presets"][0]}).data["changed"]
    assert fields.read_value(document, "env.sun_intensity", {"env": 0}) == SUN_INTENSITY_RATIO
    assert fields.read_value(document, "env.skydome_primary", {"env": 0}) == "SPACE_SKY"
    assert document.history.entries() == (("Agent: Set environment",), ())
    assert document.undo()
    assert document.preview_bytes == before


@pytest.mark.parametrize("preset", ["SPACE_LIGHTING", "DEFAULT_SPACE_LIGHTING"])
def test_stock_space_lighting_preset_loads_from_discovery(preset: str) -> None:
    roots: list[Path] = find_game_roots()
    if not roots:
        pytest.skip("Stock game data is unavailable")
    game: GameData = GameData(roots[0])
    document: MapDocument = MapDocument.new("space", extent=SPACE_EXTENT_WORLD_UNITS, persist_cache=False)
    session: BackgroundSession = BackgroundSession("stock-space", document, None)
    session.context.game = headless.Game(game, {}, XmlCatalogue({}, [], (), {"land": (), "space": ()}))
    listed: ToolResult = session.call("list_environment_presets", {})
    path: str = next(name for name in listed.data["presets"] if Path(name).stem == preset)
    before: bytes = document.preview_bytes
    assert session.call("set_environment", {"preset": path}).data["changed"]
    assert fields.read_value(document, "env.skydome_primary", {"env": 0}) == "STARS_MEDIUM"
    assert fields.read_value(document, "env.skydome_secondary", {"env": 0}) == "STAR_BACKDROP_BLUE"
    assert document.undo()
    assert document.preview_bytes == before


def test_retained_marker_particles_are_filtered_without_advancing_simulation() -> None:
    source: particle_scene.ParticleSource = replace(
        place("marker", "MARKER.ALO"), key=("object", MARKER_CRC, 0, "MARKER.ALO"),
    )
    scene: particle_scene.ParticleScene = scene_with([source], assets(**{"MARKER.ALO": system(spread())}))
    scene.sync(CAMERA, SIZE_PX, SIZE_PX, PARTICLE_STEP_SECONDS)
    assert scene.transparent_draws
    version: int = scene.sim.version
    seconds: float = scene.seconds
    scene.rebind_retained(CAMERA, SIZE_PX, SIZE_PX, hidden_objects=frozenset({MARKER_CRC}))
    assert not scene.transparent_draws
    scene.rebind_retained(CAMERA, SIZE_PX, SIZE_PX)
    assert scene.transparent_draws
    assert scene.sim.version == version
    assert scene.seconds == seconds


@pytest.mark.parametrize("failed", [False, True])
def test_live_game_marker_mask_restores_editor_state(
    background: BackgroundSession, failed: bool,
) -> None:
    from tededit.ui.d3d_view import D3DView

    marker: ObjectType = ObjectType(MARKER_CRC, "Aid", "aid.alo", editor_only=True)
    object_assets: ObjectAssets = ObjectAssets(ObjectRequest("land", (MARKER_CRC,)),
                                              {MARKER_CRC: marker}, {}, {}, ())
    model: MapModel = replace(background.context.document.to_model(), objects=(
        ObjectInfo(MARKER_CRC, MARKER_CRC, (0., 0., 0.), (0., 0., 0.), False),
    ))
    hidden: frozenset[int] = frozenset({MINE_CRC})
    objects: SimpleNamespace = SimpleNamespace(_hidden_objects=hidden)

    def hide(ids: frozenset[int]) -> None:
        objects._hidden_objects = ids

    def sync(renderer: object, *, advance_particles: bool) -> None:
        assert not advance_particles

    def capture(*arguments: object) -> np.ndarray:
        assert objects._hidden_objects == hidden | {MARKER_CRC}
        if failed:
            raise RuntimeError("injected readback failure")
        return np.zeros((SIZE_PX, SIZE_PX, RGBA_CHANNELS), np.uint8)

    objects.set_hidden_objects = hide
    saved_camera: object = object()
    surface: SimpleNamespace = SimpleNamespace(
        renderer=SimpleNamespace(capture=capture), _failed=False,
        _objects=objects, _model=model, _object_assets=object_assets,
        look_through=saved_camera, _capture_size=None, _sync_scene=sync,
        _scene_draws=lambda **_: [], clear_colour=(0., 0., 0.),
    )
    camera: EditorCamera = CameraSpec("game", TARGET_WORLD_UNITS).resolve(background.context.document, None)
    if failed:
        with pytest.raises(RuntimeError, match="readback failure"):
            D3DView.capture_agent_frame(surface, camera, SIZE_PX, game_view=True)
    else:
        D3DView.capture_agent_frame(surface, camera, SIZE_PX, game_view=True)
    assert objects._hidden_objects == hidden
    assert surface.look_through is saved_camera
    assert surface._capture_size is None
    assert not surface._agent_game_capture


def test_blocked_stdin_obeys_host_deadline_and_reaps_child(
    background: BackgroundSession, monkeypatch: pytest.MonkeyPatch,
) -> None:
    launch: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen
    children: list[subprocess.Popen[bytes]] = []

    def launch_stalled(command: object, **options: object) -> subprocess.Popen[bytes]:
        child: subprocess.Popen[bytes] = launch(
            [sys.executable, "-c", f"import time; time.sleep({STALLED_CHILD_SECONDS})"], **options,
        )
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", launch_stalled)
    monkeypatch.setattr(render_host, "HOST_TIMEOUT_SECONDS", PIPE_TIMEOUT_SECONDS)
    request: render_host.RenderRequest = cast(render_host.RenderRequest, {"map_bytes": "x" * PIPE_PAYLOAD_BYTES})
    started_seconds: float = monotonic()
    with pytest.raises(AgentToolError, match="timeout"):
        render_host.run_host(background.context, request)
    assert monotonic() - started_seconds < WORKER_TIMEOUT_SECONDS
    assert children and all(child.poll() is not None for child in children)


def test_four_view_background_comparison_drains_pipes_and_batches_hosts(
    background: BackgroundSession, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    reference: Path = tmp_path / "land.ted"
    reference.write_bytes(background.context.document.preview_bytes)
    background.context.game = cast(headless.Game, SimpleNamespace(data=SimpleNamespace(root=tmp_path, mods=())))
    monkeypatch.setattr(headless, "provider_for", lambda *_: background.context.provider)
    launch: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen
    host_view_counts: list[int] = []
    original_run_host: Callable[[AgentContext, render_host.RenderRequest], subprocess.CompletedProcess[bytes]] = render_host.run_host

    def record_request(context: AgentContext, request: render_host.RenderRequest) -> subprocess.CompletedProcess[bytes]:
        host_view_counts.append(len(request["cameras"]))
        return original_run_host(context, request)

    def launch_fixture(command: object, **options: object) -> subprocess.Popen[bytes]:
        # Both streams exceed pipe capacity, exercising the real Windows readers.
        script: str = (
            "import json,sys,struct,numpy as np; "
            "from tededit.agent.tools_render import encode_png; "
            "r=json.load(sys.stdin); "
            f"sys.stderr.write(' ' * {STDERR_PAYLOAD_BYTES}); "
            f"png=encode_png(np.random.default_rng({RANDOM_SEED}).integers(0,{BYTE_VALUE_COUNT},"
            f"(r['size_px'],r['size_px'],{RGBA_CHANNELS}),dtype=np.uint8)); "
            "[sys.stdout.buffer.write(struct.pack('>I',len(png))+png) for c in r['cameras']]"
        )
        return launch([sys.executable, "-c", script], **options)

    monkeypatch.setattr(subprocess, "Popen", launch_fixture)
    monkeypatch.setattr(render_host, "run_host", record_request)
    table: SessionTable = SessionTable(GameFolders)
    table.sessions[background.session_id] = background

    async def check(client: ClientSession) -> None:
        with anyio.fail_after(BATCH_TIMEOUT_SECONDS):
            result: types.CallToolResult = await client.call_tool("compare_views", {
                "session": background.session_id, "reference_map": str(reference),
                "views": [{"size": BATCH_SIZE_PX}] * VIEW_COUNT,
            })
        assert data_of(result)["complete"] is True
        assert sum(isinstance(block, types.ImageContent) for block in result.content) == VIEW_COUNT

    started_seconds: float = monotonic()
    asyncio.run(run_with_client(table, check))
    assert monotonic() - started_seconds < BATCH_TIMEOUT_SECONDS
    assert host_view_counts == [VIEW_COUNT, VIEW_COUNT]


def test_mcp_remains_responsive_during_background_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    table: SessionTable = SessionTable(GameFolders)
    started: Event = Event()
    release: Event = Event()
    released_in_time: list[bool] = []
    from tededit.agent import server

    original_call: Callable[[SessionTable, str, dict[str, object]], ToolResult] = server.call_tool

    def gated_call(sessions: SessionTable, name: str, arguments: dict[str, object]) -> ToolResult:
        if name == "check_map":
            started.set()
            released_in_time.append(release.wait(WORKER_TIMEOUT_SECONDS))
        return original_call(sessions, name, arguments)

    monkeypatch.setattr(server, "call_tool", gated_call)

    async def check(client: ClientSession) -> None:
        session: str = str(data_of(await client.call_tool("new_land_map", {
            "width_patches": 1, "height_patches": 1, "mode": "background",
        }))["session"])
        verification: asyncio.Task[types.CallToolResult] = asyncio.create_task(
            client.call_tool("check_map", {"session": session}),
        )
        try:
            assert await anyio.to_thread.run_sync(started.wait, WORKER_TIMEOUT_SECONDS)
            with anyio.fail_after(WORKER_TIMEOUT_SECONDS):
                await client.list_tools()
            assert not verification.done()
        finally:
            release.set()
        assert "findings" in data_of(await verification)

    asyncio.run(run_with_client(table, check))
    assert released_in_time == [True]
