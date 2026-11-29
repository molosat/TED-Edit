"""Real-renderer gates for terrain view culling (TerrainScene.sync draws only the
chunks the camera can see): the culled frame is byte-identical to the unculled
one, and it costs a fraction of it. Needs TEDEDIT_REAL_MAP, a large land map."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from test_native_map_preview import map_from_env, open_in_d3d
from test_native_phase7 import cpu_ms, quiet
from test_native_ui_modern import app, game_root, make_window  # noqa: F401

from tededit import terrain
from tededit.terrain import CELL_SIZE
from tededit.d3d.camera import EditorCamera
from tededit.d3d.terrain_passes import CHUNK_CELLS
from tededit.tools.hotswap_spike import percentile
from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui.main_window import MainWindow

pytestmark = pytest.mark.native_windows

# The cull only pays on a map with many chunks; Myrkr and the showcase are 10 x 10.
MIN_CHUNK_COUNT = 64
# Working cameras as (distance, pitch_deg, target as fractions of the map's width and height).
PIXEL_CAMERAS: dict[str, tuple[float, float, tuple[float, float]]] = {
    "far": (1050.0, 62.0, (0.5, 0.5)),
    "close": (350.0, 62.0, (0.4, 0.6)),
    "corner": (1050.0, 62.0, (0.1, 0.1)),
}
# The default camera on a large map should submit few draws (the showcase:
# 1479 terrain draws unculled, 89 culled).
MAX_DEFAULT_CAMERA_DRAWS = 400
# Renderer.render of the culled terrain passes must cost at most this share
# of every pass (2026-11-26: Myrkr 0.26, the showcase 0.12), and the culled
# whole frame at most MAX_CULLED_FRAME_RATIO of the unculled one. The frame's
# share depends on how much of it is terrain (Myrkr 0.41-0.48, few layers per
# chunk; the showcase 0.19), so its bound only proves the cull is not lost in
# the frame.
MAX_CULLED_TERRAIN_RATIO = 0.5
MAX_CULLED_FRAME_RATIO = 0.75
RENDER_SAMPLES = 15


def chunk_draws_dropped(draws: list[tuple], mesh: int) -> list[tuple]:
    return [draw for draw in draws if draw[1] != mesh]


def first_visible_chunk_difference(view: D3DTerrainView, culled: list[tuple], unculled_shot: np.ndarray) -> int:
    """Pixels changed by dropping the first visible chunk whose removal changes the frame (0 if none does)."""
    width, height = view._pixel_size()
    drawn_meshes: set[int] = {draw[1] for draw in view._scene.draws}
    for mesh, *_ in view._scene.chunk_meshes.values():
        if mesh not in drawn_meshes:
            continue
        shot: np.ndarray = view.renderer.capture(width, height, chunk_draws_dropped(culled, mesh), view.clear_colour)
        changed: int = int((shot != unculled_shot).any(axis=-1).sum())
        if changed:
            return changed
    return 0


def unculled_frame(view: D3DTerrainView) -> tuple[list[tuple], list[tuple]]:
    """(the frame's draw list, the same list with every terrain pass put back)."""
    scene = view._scene
    frame: list[tuple] = list(view.draw_list)
    visible: list[tuple] = scene.draws
    assert visible, "no terrain draws in the frame"
    first: int = next(i for i, draw in enumerate(frame) if draw is visible[0])
    assert frame[first:first + len(visible)] == visible, "the terrain passes are not one run in the frame"
    return frame, frame[:first] + scene._draws + frame[first + len(visible):]


def look(window: MainWindow, distance: float, pitch_deg: float,
         target_ratio: tuple[float, float]) -> tuple[int, int]:
    """Point the view camera; returns the (cx, cy) chunk under its target, which is surely on screen."""
    rows, cols = window.document.heights.shape
    x, y = (cols - 1) * CELL_SIZE * target_ratio[0], (rows - 1) * CELL_SIZE * target_ratio[1]
    z: float = terrain.sample_height(window.document.heights, x, y) * window.document.height_scale
    window.controllers.camera.set_pose(EditorCamera((x, y, z), pitch_deg, 0.0, distance))
    return int(x // (CHUNK_CELLS * CELL_SIZE)), int(y // (CHUNK_CELLS * CELL_SIZE))


def opened_real_map(make_window: Callable[..., MainWindow], game_root: Path,
                    tmp_path: Path) -> tuple[MainWindow, D3DTerrainView]:
    window, view = open_in_d3d(make_window, game_root, map_from_env("TEDEDIT_REAL_MAP"), tmp_path)
    assert len(view._scene.chunk_meshes) >= MIN_CHUNK_COUNT, "TEDEDIT_REAL_MAP is too small for the cull gates"
    return window, view


def test_culled_terrain_captures_equal_the_unculled_frame(make_window: Callable[..., MainWindow],  # noqa: F811
                                                          game_root: Path, tmp_path: Path) -> None:
    """At three cameras, Renderer.capture of the culled frame equals the same
    frame with every terrain pass put back, byte for byte; dropping one
    visible chunk changes it (the comparison can fail)."""
    window, view = opened_real_map(make_window, game_root, tmp_path)
    results: dict[str, dict[str, int]] = {}
    for name, (distance, pitch_deg, target_ratio) in PIXEL_CAMERAS.items():
        target_chunk: tuple[int, int] = look(window, distance, pitch_deg, target_ratio)
        QApplication.processEvents()
        view.render()
        culled, unculled = unculled_frame(view)
        width, height = view._pixel_size()
        # No sync between captures: the same draw list and device values.
        shots: dict[str, np.ndarray] = {
            label: view.renderer.capture(width, height, draws, view.clear_colour)
            for label, draws in (("culled", culled), ("culled_again", culled), ("unculled", unculled),
                                 ("chunk_dropped", chunk_draws_dropped(culled, view._scene.chunk_meshes[target_chunk][0])))}
        differing: dict[str, int] = {label: int((shot != shots["unculled"]).any(axis=-1).sum())
                                     for label, shot in shots.items() if label != "unculled"}
        if differing["chunk_dropped"] == 0:
            # The target chunk can sit under water with only a sliver showing, which a
            # Modern guide band may cover; any other visible chunk proves the comparison can fail.
            differing["chunk_dropped"] = first_visible_chunk_difference(view, culled, shots["unculled"])
        results[name] = {"terrain_draws": len(view._scene.draws), "every_pass": len(view._scene._draws),
                         **differing}
        print(f"TERRAIN_CULL_PIXELS {name} {json.dumps(results[name])}", flush=True)
        assert len(culled) < len(unculled), results
        assert differing["culled"] == differing["culled_again"] == 0, results
        assert differing["chunk_dropped"] > 0, results


@pytest.mark.native_timing
def test_culled_terrain_costs_a_fraction_of_the_unculled_frame(make_window: Callable[..., MainWindow],  # noqa: F811
                                                               game_root: Path, tmp_path: Path) -> None:
    """At the default camera on a large map the frame submits under
    MAX_DEFAULT_CAMERA_DRAWS draws, and the GUI-thread CPU of Renderer.render
    is at most MAX_CULLED_TERRAIN_RATIO of every terrain pass for the terrain
    alone, and at most MAX_CULLED_FRAME_RATIO of the whole frame with every
    terrain pass put back. All lists alternate in one process after a warm-up."""
    window, view = opened_real_map(make_window, game_root, tmp_path)
    quiet(window)
    view.render()
    draw_count, _ = view.frame_stats()
    frame, unculled_whole_frame = unculled_frame(view)
    lists: dict[str, list[tuple]] = {"terrain": view._scene.draws, "terrain_unculled": view._scene._draws,
                                     "frame": frame, "frame_unculled": unculled_whole_frame}
    clock: Callable[[], float] = cpu_ms()
    samples: dict[str, list[float]] = {label: [] for label in lists}
    for i in range(RENDER_SAMPLES + 1):
        for label, draws in lists.items():
            started: float = clock()
            view.renderer.render(*view.clear_colour, draws)
            if i:                              # sample 0 is each list's untimed warm-up
                samples[label].append(clock() - started)
    medians: dict[str, float] = {label: percentile(values, .5) for label, values in samples.items()}
    terrain_ratio: float = medians["terrain"] / medians["terrain_unculled"]
    frame_ratio: float = medians["frame"] / medians["frame_unculled"]
    report = {"draws": {label: len(draws) for label, draws in lists.items()}, "frame_stats_draws": draw_count,
              "render_ms": {label: round(value, 2) for label, value in medians.items()},
              "terrain_ratio": round(terrain_ratio, 3), "frame_ratio": round(frame_ratio, 3)}
    print(f"TERRAIN_CULL_COST {json.dumps(report)}", flush=True)
    assert draw_count < MAX_DEFAULT_CAMERA_DRAWS, report
    assert terrain_ratio <= MAX_CULLED_TERRAIN_RATIO, report
    assert frame_ratio <= MAX_CULLED_FRAME_RATIO, report
