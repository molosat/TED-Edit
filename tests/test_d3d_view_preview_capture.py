"""The D3D view's preview capture options (sky, particles) on a faked renderer.
Real pixels are checked by tests/test_native_map_preview.py, not here."""

from types import SimpleNamespace

import numpy as np
import pytest

from tededit.d3d.camera import TopDownCamera
from tededit.d3d.renderer import RendererError
from tededit.ui import d3d_view
from tededit.ui.d3d_view import PREVIEW_CLEAR_COLOUR, D3DTerrainView, D3DView

SIZE_PX = 8
RGBA_CHANNELS = 4
EDITOR_CLEAR_COLOUR = (0.12, 0.16, 0.20)
EDITOR_HIDDEN_OBJECT_ID = 7
MARKER_OBJECT_ID = 9
PARTICLE_DISTANCE = 1.0

SKY_DRAWS = (("sky", "background"), ("sky", "opaque"), ("sky", "transparent"))
PARTICLE_DRAWS = (("particle", "background"), ("particle", "transparent"), ("particle", "heat"))
TERRAIN_DRAW = ("terrain",)


class FakeObjects:
    """The ObjectScene members _scene_draws and the game-view hiding read; it draws nothing."""

    def __init__(self) -> None:
        self._hidden_objects: frozenset[int] = frozenset({EDITOR_HIDDEN_OBJECT_ID})
        self.background_draws: list[tuple] = []
        self.transparent_draws: list[tuple] = []
        self.transparent_distances: list[float] = []
        self.heat_draws: list[tuple] = []
        self.heat_distances: list[float] = []
        self.shadow_draws: list[tuple] = []
        self.opaque_draws: list[tuple] = []
        self.silhouette_draws: list[tuple] = []

    def set_hidden_objects(self, hidden: frozenset[int]) -> None:
        self._hidden_objects = hidden


class FakeTerrain:
    def __init__(self) -> None:
        self.draws: list[tuple] = [TERRAIN_DRAW]
        self.fog_off: bool = False

    def set_fog_off(self, off: bool) -> None:
        self.fog_off = off


def tagged_sky() -> SimpleNamespace:
    background, opaque, transparent = SKY_DRAWS
    return SimpleNamespace(background_draws=[background], opaque_draws=[opaque], transparent_draws=[transparent])


def tagged_particles() -> SimpleNamespace:
    background, transparent, heat = PARTICLE_DRAWS
    return SimpleNamespace(background_draws=[background],
                           transparent_draws=[transparent], transparent_distances=[PARTICLE_DISTANCE],
                           heat_draws=[heat], heat_distances=[PARTICLE_DISTANCE])


def make_view(capture: object) -> SimpleNamespace:
    """A stand-in D3DTerrainView whose scene sync does nothing and whose
    renderer's capture is ``capture``; _scene_draws is the real one."""
    view: SimpleNamespace = SimpleNamespace(
        renderer=SimpleNamespace(capture=capture), _failed=False,
        _scene=FakeTerrain(), _objects=FakeObjects(), _sky=tagged_sky(), _particles=tagged_particles(),
        _overlays=None, _prims=None, _show_water=False, _water=None, _shadows=None,
        # Heat draws reach the frame through the post scene's composite.
        _post=SimpleNamespace(draws=lambda heat: list(heat)),
        _model=None, _object_assets=None, look_through=None, _capture_size=None,
        clear_colour=EDITOR_CLEAR_COLOUR, ghost_draws=[],
        _sync_scene=lambda *args, **kwargs: None, _is_editor_fog_off=lambda: False)
    view._scene_draws = lambda **kwargs: D3DTerrainView._scene_draws(view, **kwargs)
    return view


def preview_camera() -> TopDownCamera:
    return TopDownCamera(0.0, 100.0, 0.0, 100.0, 0.0, 10.0)


def test_preview_capture_leaves_out_sky_and_particles() -> None:
    frames: list[tuple[int, int, list[tuple], tuple]] = []

    def capture(width: int, height: int, draws: list[tuple], clear: tuple) -> np.ndarray:
        frames.append((width, height, list(draws), clear))
        return np.zeros((height, width, RGBA_CHANNELS), np.uint8)

    view: SimpleNamespace = make_view(capture)
    tagged: set[tuple] = set(SKY_DRAWS + PARTICLE_DRAWS)

    D3DView.capture_agent_frame(view, preview_camera(), SIZE_PX, sky=False, particles=False)
    D3DView.capture_agent_frame(view, preview_camera(), SIZE_PX)

    _, _, preview_draws, preview_clear = frames[0]
    assert TERRAIN_DRAW in preview_draws
    assert tagged.isdisjoint(preview_draws)
    assert preview_clear == PREVIEW_CLEAR_COLOUR
    _, _, default_draws, default_clear = frames[1]
    assert tagged <= set(default_draws)
    assert default_clear == EDITOR_CLEAR_COLOUR


def test_preview_capture_restores_the_view(monkeypatch: pytest.MonkeyPatch) -> None:
    def capture(width: int, height: int, draws: list[tuple], clear: tuple) -> np.ndarray:
        raise RendererError("injected capture failure")

    monkeypatch.setattr(d3d_view, "editor_marker_ids", lambda *_: frozenset({MARKER_OBJECT_ID}))
    view: SimpleNamespace = make_view(capture)
    editor_camera: object = object()
    view.look_through = editor_camera
    draws_before: list[tuple] = D3DTerrainView._scene_draws(view)

    with pytest.raises(RendererError, match="injected capture failure"):
        D3DView.capture_agent_frame(view, preview_camera(), SIZE_PX, game_view=True, fog=False,
                                    sky=False, particles=False)

    assert view.look_through is editor_camera
    assert view._capture_size is None
    assert view._objects._hidden_objects == frozenset({EDITOR_HIDDEN_OBJECT_ID})
    assert view._scene.fog_off is False
    assert D3DTerrainView._scene_draws(view) == draws_before


def test_preview_capture_skips_the_sky_and_particle_rebind() -> None:
    synced: list[str] = []
    view: SimpleNamespace = make_view(lambda width, height, draws, clear: np.zeros((height, width, RGBA_CHANNELS),
                                                                                    np.uint8))
    view._sky.sync = lambda *args: synced.append("sky")
    view._sky.set_lighting = lambda lighting: None
    view._sky.clear_colour = EDITOR_CLEAR_COLOUR
    view._sky.failures = []
    view._particles.rebind_retained = lambda *args, **kwargs: synced.append("particles")
    view._particles.failures = []
    view._frame_inputs = lambda camera, size: (view.look_through, (SIZE_PX, SIZE_PX))
    view._clock = 0.0

    def sync_sky_and_particles(renderer: object, *, advance_particles: bool) -> None:
        D3DTerrainView._sync_sky(view)
        D3DTerrainView._sync_particles(view, advance=advance_particles)

    view._sync_scene = sync_sky_and_particles

    D3DView.capture_agent_frame(view, preview_camera(), SIZE_PX, sky=False, particles=False)

    # Only the editor's restore sync after the capture binds them; the
    # capture's own sync never hands the top-down camera to either.
    assert synced == ["sky", "particles"]


def test_preview_capture_setup_failure_restores_the_view(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_marker_lookup(*args: object) -> frozenset[int]:
        raise RuntimeError("injected setup failure")

    monkeypatch.setattr(d3d_view, "editor_marker_ids", fail_marker_lookup)
    view: SimpleNamespace = make_view(lambda width, height, draws, clear: np.zeros((height, width, RGBA_CHANNELS),
                                                                                    np.uint8))
    editor_camera: object = object()
    view.look_through = editor_camera
    draws_before: list[tuple] = D3DTerrainView._scene_draws(view)

    with pytest.raises(RuntimeError, match="injected setup failure"):
        D3DView.capture_agent_frame(view, preview_camera(), SIZE_PX, game_view=True, sky=False, particles=False)

    assert view.look_through is editor_camera
    assert view._capture_size is None
    assert not view._agent_capture
    assert D3DTerrainView._scene_draws(view) == draws_before
