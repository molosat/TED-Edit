"""Review captures rebind published particle geometry without servicing simulation work."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from test_d3d_particle_scene import CAMERA, _states, assets, place, scene_with, spread
from test_particle_alo import system

from tededit.agent.render_host import REVIEW_PARTICLE_SECONDS
from tededit.d3d.camera import EditorCamera
from tededit.d3d.particle_scene import ParticleScene, ParticleSystems, WeatherScenario
from tededit.ui.d3d_view import D3DTerrainView, D3DView

SIZE_PX = 64
QUEUED_STEP_SECONDS = 0.1
WEATHER_DURATION_SECONDS = 30.0
WEATHER_INTENSITY = 0.5
NEXT_FRAME_SECONDS = 1234.0
OVERDUE_FRAME_COUNT = 100
RGBA_CHANNELS = 4


def test_review_capture_preserves_particle_queue_timeline_and_pacing() -> None:
    scene: ParticleScene = scene_with(
        [place("review", "P_REVIEW.ALO")],
        assets(**{"P_REVIEW.ALO": system(spread())}),
    )
    scene.warm(CAMERA, SIZE_PX, SIZE_PX, REVIEW_PARTICLE_SECONDS)
    sim: ParticleSystems = scene.sim
    sim.set_timeline(
        WeatherScenario(
            "review",
            "P_REVIEW.ALO",
            ((WEATHER_INTENSITY, WEATHER_DURATION_SECONDS, 0.0),),
        )
    )
    sim.advance(QUEUED_STEP_SECONDS, 0.0)
    assert sim.pending
    sim._frame += OVERDUE_FRAME_COUNT  # Force the overdue-work case that advance(0) used to flush.
    sim._in_frame = True
    sim._window = (NEXT_FRAME_SECONDS, NEXT_FRAME_SECONDS + 1.0)
    before: tuple[object, ...] = (
        sim._frame,
        tuple(sim._queue),
        sim.version,
        _states(sim),
        vars(sim.timeline).copy(),
        sim._in_frame,
        sim._window,
        sim._running,
        sim._flushing,
        sim._cost.copy(),
        scene.seconds,
    )
    surface: SimpleNamespace = SimpleNamespace(
        renderer=SimpleNamespace(
            capture=lambda *_: np.zeros((SIZE_PX, SIZE_PX, RGBA_CHANNELS), np.uint8)
        ),
        _failed=False,
        look_through=CAMERA,
        _capture_size=None,
        _particles=scene,
        _last_frame=NEXT_FRAME_SECONDS,
        _frame_inputs=lambda camera, size: (camera, size),
        _scene_draws=lambda **_: scene.transparent_draws,
        clear_colour=(0.0, 0.0, 0.0),
    )

    def sync(renderer: object, *, advance_particles: bool) -> None:
        D3DTerrainView._sync_particles(
            surface, surface.look_through, (SIZE_PX, SIZE_PX), advance=advance_particles
        )

    surface._sync_scene = sync
    review_camera: EditorCamera = replace(CAMERA, yaw_deg=CAMERA.yaw_deg + 1.0)
    try:
        D3DView.capture_agent_frame(surface, review_camera, SIZE_PX)
        after: tuple[object, ...] = (
            sim._frame,
            tuple(sim._queue),
            sim.version,
            _states(sim),
            vars(sim.timeline).copy(),
            sim._in_frame,
            sim._window,
            sim._running,
            sim._flushing,
            sim._cost.copy(),
            scene.seconds,
        )
        assert after == before
        assert surface._last_frame == NEXT_FRAME_SECONDS
        assert scene.transparent_draws
    finally:
        scene.clear()


def test_review_warmup_generates_known_emitter_geometry() -> None:
    scene: ParticleScene = scene_with(
        [place("review", "P_REVIEW.ALO")],
        assets(**{"P_REVIEW.ALO": system(spread())}),
    )
    try:
        scene.warm(CAMERA, SIZE_PX, SIZE_PX, 0.0)
        assert not scene.transparent_draws
        scene.warm(CAMERA, SIZE_PX, SIZE_PX, REVIEW_PARTICLE_SECONDS)
        assert scene.seconds == REVIEW_PARTICLE_SECONDS
        assert scene.transparent_draws
        assert any(
            np.any(vertices["position"])
            for vertices, _, _ in scene.renderer.meshes.values()
        )
    finally:
        scene.clear()
