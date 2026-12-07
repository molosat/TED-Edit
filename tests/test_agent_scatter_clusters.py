"""Agent-only cluster and belt regressions; synthetic maps never access user settings."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tededit import placement_tools, scatter, shaping
from tededit.agent.authoring import forest_ground
from tededit.agent.background import BackgroundSession
from tededit.agent import AgentContext, AgentToolError, TOOLS, ToolResult, run_tool
from tededit.agent import tools_objects
from tededit.agent.tools_objects import ScatterPreview, compute_scatter
from tededit.agent.tools_space import BeltInputs, DensityPreview, capture_space_belt, compute_space_belt
from tededit.document import MapDocument
from tededit.templates import TemplateChoice, XmlCatalogue
from test_agent_objects import object_context as object_context, SCATTER_ARGUMENTS
from test_agent_space import space_context as space_context

POLYGON_WORLD = [[100., 100.], [600., 100.], [600., 600.], [100., 600.]]
DENSITY_PER_HECTARE = 4.
CLUSTER_RADIUS_WORLD = 130.
BELT_WIDTH_WORLD = 800.
BELT_DENSITY_PER_HECTARE = 0.4
PRESET_TYPE_NAMES = ("TREE_SMALL", "TREE_LARGE", "BUSH", "GRASS", "ROCK_SMALL", "ROCK_LARGE", "FALLEN_LOG")
PRESET_REFERENCE_COUNT = 10
PRESET_REFERENCE_AREA_HECTARES = 100.
# Layer targets round separately and outcrop anchors follow the rounded cluster count.
PRESET_TARGET_TOLERANCE_RATIO = 0.1
BELT_ARGUMENTS: dict[str, object] = {
    "curve": [[-2000., 0.], [2000., 0.]], "width_world": BELT_WIDTH_WORLD,
    "density_per_hectare": BELT_DENSITY_PER_HECTARE, "seed": 32,
    "types_with_weights": [{"type": "Asteroid Small", "weight": 1}], "z_spread": [-25., 50.]}


def test_cluster_statistics_and_category_report(object_context: AgentContext) -> None:
    arguments: dict[str, object] = {**SCATTER_ARGUMENTS, "polygon": POLYGON_WORLD,
        "density_per_hectare": DENSITY_PER_HECTARE, "min_spacing": 0.}
    even: ScatterPreview = compute_scatter(object_context, arguments)
    clustered: ScatterPreview = compute_scatter(object_context, {**arguments, "cluster_count": 4, "cluster_radius_world": CLUSTER_RADIUS_WORLD})
    assert len(even.positions) == len(clustered.positions)
    assert clustered.clustering[0].clark_evans_ratio < even.clustering[0].clark_evans_ratio
    assert len(clustered.centres) == 4
    before: bytes = object_context.document.preview_bytes
    result: ToolResult = TOOLS["scatter_objects"].commit(object_context, clustered)
    assert result.data["clustering"][0]["count"] == len(clustered.positions)
    assert object_context.document.history.entries() == (("Agent: Scatter objects",), ())
    assert object_context.document.undo() and object_context.document.preview_bytes == before


def test_automatic_clusters_and_explicit_even(object_context: AgentContext) -> None:
    arguments: dict[str, object] = dict(SCATTER_ARGUMENTS)
    arguments.pop("cluster_count")
    assert compute_scatter(object_context, arguments).centres
    assert not compute_scatter(object_context, {**arguments, "cluster_count": 0}).centres
    small: list[list[float]] = [[200., 200.], [400., 200.], [400., 400.], [200., 400.]]
    assert not compute_scatter(object_context, {**arguments, "polygon": small}).centres


def test_undergrowth_is_denser_and_nearer_centres(object_context: AgentContext) -> None:
    preview: ScatterPreview = compute_scatter(object_context, {**SCATTER_ARGUMENTS, "cluster_count": 2,
        "polygon": POLYGON_WORLD, "density_per_hectare": 2., "min_spacing": 0.,
        "cluster_radius_world": CLUSTER_RADIUS_WORLD,
        "undergrowth_types_with_weights": [{"type": "PROP_A", "weight": 1}]})
    centres: np.ndarray = np.asarray(preview.centres)
    distances: dict[str, list[float]] = {}
    for point, choice in zip(preview.positions, preview.choices):
        distances.setdefault(choice.name, []).append(float(np.linalg.norm(centres - point, axis=1).min()))
    assert len(distances["PROP_A"]) > len(distances["PROP_C"])
    assert max(distances["PROP_A"]) <= CLUSTER_RADIUS_WORLD * scatter.UNDERGROWTH_RADIUS_RATIO
    assert np.mean(distances["PROP_A"]) < np.mean(distances["PROP_C"])


@pytest.mark.parametrize("margin_world,allow_rim", [(0., False), (50., False), (0., True)])
def test_playable_clipping_and_opt_in_rim(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
                                        margin_world: float, allow_rim: bool) -> None:
    monkeypatch.setattr(object_context.document, "playable_bounds", lambda: ((300., 300.), (700., 700.)))
    preview: ScatterPreview = compute_scatter(object_context, {**SCATTER_ARGUMENTS, "polygon": POLYGON_WORLD,
        "min_spacing": 0., "density_per_hectare": 2., "playable_margin_world": margin_world,
        "allow_outside_playable": allow_rim})
    points: np.ndarray = np.asarray(preview.positions)
    if allow_rim:
        assert np.any((points < 300.) | (points > 700.))
    else:
        assert np.all((points >= 300. - margin_world) & (points <= 700. + margin_world))


def test_empty_clip_is_no_op(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(object_context.document, "playable_bounds", lambda: ((1000., 1000.), (1100., 1100.)))
    result: ToolResult = run_tool(object_context, "scatter_objects", SCATTER_ARGUMENTS)
    assert result.data["count"] == 0
    assert object_context.document.history.entries() == ((), ())


def mock_preset_reference(context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Give the synthetic map a planet whose land reference holds PRESET_REFERENCE_COUNT of each preset type."""
    choices: list[TemplateChoice] = context.provider.choices()
    replacements: dict[str, TemplateChoice] = {name: replace(choices[0], name=name) for name in PRESET_TYPE_NAMES}
    monkeypatch.setattr(context.provider, "choices", lambda: list(replacements.values()))
    monkeypatch.setattr(tools_objects.fields, "read_value", lambda *args: "TestPlanet")
    profile: SimpleNamespace = SimpleNamespace(kind="land", area_hectares=PRESET_REFERENCE_AREA_HECTARES,
        prop_types=tuple(SimpleNamespace(name=name, count=PRESET_REFERENCE_COUNT) for name in PRESET_TYPE_NAMES))
    profile_planet: Mock = Mock(return_value=(profile,))
    monkeypatch.setattr(tools_objects.reference, "profile_planet", profile_planet)
    monkeypatch.setattr(placement_tools, "measure_model_extent", lambda game, catalogue, name:
        placement_tools.ModelExtent(100. if "LARGE" in name else 20., 20., 0., 0., 100., 100. if "LARGE" in name else 20.))
    context.game = Mock(mod=None)
    return profile_planet


@pytest.mark.parametrize("preset", ["forest_stand", "rock_outcrop"])
def test_presets_resolve_reference_palette_and_model_sizes(object_context: AgentContext,
        monkeypatch: pytest.MonkeyPatch, preset: str) -> None:
    profile_planet: Mock = mock_preset_reference(object_context, monkeypatch)
    arguments: dict[str, object] = {key: value for key, value in SCATTER_ARGUMENTS.items() if key not in ("types_with_weights", "cluster_count")}
    preview: ScatterPreview = compute_scatter(object_context, {**arguments, "preset": preset, "min_spacing": 0., "cluster_count": 2})
    used: set[str] = {choice.name for choice in preview.choices}
    profile_planet.assert_called_with(object_context.game, "TestPlanet", "stock")
    assert len(used) > 1
    empty: ScatterPreview = compute_scatter(object_context, {**arguments, "preset": preset,
        "density_per_hectare": 0., "min_spacing": 0.})
    assert not empty.positions
    if preset == "rock_outcrop":
        assert sum(choice.name == "ROCK_LARGE" for choice in preview.choices) <= 4
        assert used <= {"ROCK_SMALL", "ROCK_LARGE"}
    else:
        assert "TREE_LARGE" in used and "TREE_SMALL" in used
        assert used & {"GRASS", "BUSH"}
        distances: dict[str, list[float]] = {}
        for point, choice in zip(preview.positions, preview.choices):
            distances.setdefault(choice.name, []).append(float(np.linalg.norm(np.asarray(preview.centres) - point, axis=1).min()))
        assert np.mean(distances["TREE_SMALL"]) > np.mean(distances["TREE_LARGE"])


@pytest.mark.parametrize("preset", tools_objects.DRESSING_PRESETS)
def test_preset_density_is_the_total_over_its_layers(object_context: AgentContext,
                                                     monkeypatch: pytest.MonkeyPatch, preset: str) -> None:
    """forest_stand at 0.575/ha placed 5,012 objects, every layer taking the full density."""
    mock_preset_reference(object_context, monkeypatch)
    arguments: dict[str, object] = {key: value for key, value in SCATTER_ARGUMENTS.items()
                                    if key not in ("types_with_weights", "cluster_count")}
    preview: ScatterPreview = compute_scatter(object_context, {**arguments, "preset": preset, "min_spacing": 0.,
        "polygon": POLYGON_WORLD, "density_per_hectare": DENSITY_PER_HECTARE})
    (xmin, ymin), _, (xmax, ymax), _ = POLYGON_WORLD
    polygon_hectares: float = (xmax - xmin) * (ymax - ymin) / scatter.AREA_UNIT
    assert preview.area_hectares == pytest.approx(polygon_hectares)
    assert preview.target == pytest.approx(DENSITY_PER_HECTARE * polygon_hectares, rel=PRESET_TARGET_TOLERANCE_RATIO)
    assert len(preview.positions) <= preview.target


def test_preset_warns_past_reference_density(object_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_preset_reference(object_context, monkeypatch)
    arguments: dict[str, object] = {key: value for key, value in SCATTER_ARGUMENTS.items()
                                    if key not in ("types_with_weights", "cluster_count")}
    sparse_per_hectare: float = PRESET_REFERENCE_COUNT / PRESET_REFERENCE_AREA_HECTARES
    sparse: ScatterPreview = compute_scatter(object_context, {**arguments, "preset": "forest_floor",
        "min_spacing": 0., "density_per_hectare": sparse_per_hectare})
    assert sparse.density_warning is None
    dense: ScatterPreview = compute_scatter(object_context, {**arguments, "preset": "forest_floor",
        "min_spacing": 0., "polygon": POLYGON_WORLD, "density_per_hectare": DENSITY_PER_HECTARE})
    assert dense.density_warning is not None and "DENSITY WARNING" in dense.density_warning


def test_belt_density_gaps_depth_and_undo(space_context: AgentContext) -> None:
    document: MapDocument = space_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(space_context, "space_belt", {**BELT_ARGUMENTS, "gap_positions": [0.5], "gap_width_fraction": 0.2})
    points: np.ndarray = np.array([document.object(object_id).position for object_id in result.data["ids"]])
    assert len(points) == pytest.approx(4000. * BELT_WIDTH_WORLD * BELT_DENSITY_PER_HECTARE / scatter.AREA_UNIT * 0.8, abs=2)
    assert np.all(np.abs(points[:, 0]) > 400.)
    assert np.all(np.abs(points[:, 1]) <= BELT_WIDTH_WORLD * scatter.HALF_RATIO)
    assert np.std(points[:, 1]) < BELT_WIDTH_WORLD / 3.
    assert np.ptp(points[:, 2]) > 0.
    assert document.history.entries() == (("Agent: Space belt",), ())
    assert document.undo() and document.preview_bytes == before
    repeated: ToolResult = run_tool(space_context, "space_belt", {**BELT_ARGUMENTS, "gap_positions": [0.5], "gap_width_fraction": 0.2})
    np.testing.assert_array_equal(points, [document.object(object_id).position for object_id in repeated.data["ids"]])


def test_belt_arc_snapshot_and_stale_commit(space_context: AgentContext) -> None:
    arguments: dict[str, object] = {key: value for key, value in BELT_ARGUMENTS.items() if key != "curve"}
    snapshot: BeltInputs = capture_space_belt(space_context, {**arguments, "arc": {
        "centre": [0., 0.], "radius_world": 1000., "start_degrees": 10., "end_degrees": 170.}})
    preview: DensityPreview = compute_space_belt(snapshot)
    catalogue: XmlCatalogue | None = space_context.provider.xml
    space_context.provider.xml = None
    assert compute_space_belt(snapshot).positions == preview.positions
    space_context.provider.xml = catalogue
    before: bytes = space_context.document.preview_bytes
    TOOLS["space_belt"].commit(space_context, preview)
    with pytest.raises(AgentToolError, match="map changed"):
        TOOLS["space_belt"].commit(space_context, preview)
    assert space_context.document.undo() and space_context.document.preview_bytes == before


def test_belt_rejects_land_and_bad_curve_atomically(object_context: AgentContext, space_context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match="space map"):
        run_tool(object_context, "space_belt", BELT_ARGUMENTS)
    before: bytes = space_context.document.preview_bytes
    with pytest.raises(AgentToolError, match="distinct"):
        run_tool(space_context, "space_belt", {**BELT_ARGUMENTS, "curve": [[0., 0.], [0., 0.]]})
    assert space_context.document.preview_bytes == before


@pytest.mark.parametrize("tool", ["scatter_objects", "space_belt"])
def test_background_call_is_one_undo_step(object_context: AgentContext, space_context: AgentContext, tool: str) -> None:
    context: AgentContext = space_context if tool == "space_belt" else object_context
    session: BackgroundSession = BackgroundSession("w2-test", context.document, None)
    session.context = context
    before: bytes = context.document.preview_bytes
    arguments: dict[str, object] = BELT_ARGUMENTS if tool == "space_belt" else {**SCATTER_ARGUMENTS, "cluster_count": 2}
    result: ToolResult = session.call(tool, arguments)
    assert result.data["count"] > 0
    assert len(context.document.history.entries()[0]) == 1
    assert context.document.undo() and context.document.preview_bytes == before


def test_downhill_rock_offsets_follow_height_gradient() -> None:
    from tededit.agent.tools_objects import _shift_centres_downhill
    world: np.ndarray = np.tile(np.arange(32, dtype=float), (32, 1))
    ground: scatter.Ground = scatter.Ground((0., 0., 620., 620.), world=world)
    centres: np.ndarray = np.array(((200., 200.), (400., 400.)))
    shifted: np.ndarray = _shift_centres_downhill(centres, CLUSTER_RADIUS_WORLD, ground)
    assert np.all(shifted[:, 0] < centres[:, 0])
    np.testing.assert_array_equal(shifted[:, 1], centres[:, 1])


def test_space_scatter_allows_explicit_playable_rim(space_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(space_context.document, "playable_bounds", lambda: ((-100., -100.), (100., 100.)))
    arguments: dict[str, object] = {"polygon": [[-500., -500.], [500., -500.], [500., 500.], [-500., 500.]],
        "types_with_weights": [{"type": "Asteroid Small", "weight": 1}], "density_per_hectare": 1.,
        "min_spacing": 0., "seed": 17, "cluster_count": 0}
    clipped: ScatterPreview = compute_scatter(space_context, arguments)
    rim: ScatterPreview = compute_scatter(space_context, {**arguments, "allow_outside_playable": True})
    assert np.all(np.abs(np.asarray(clipped.positions)) <= 100.)
    assert np.any(np.abs(np.asarray(rim.positions)) > 100.)


# Forest ground on the left half of the scatter polygon (test_in_forest_keeps_stands_on_forest_ground).
FOREST_ROWS_CELLS = slice(5, 31)
FOREST_COLUMNS_CELLS = slice(5, 18)
IN_FOREST_CLUSTER_COUNT = 4


def close_left_half(document: MapDocument) -> np.ndarray:
    """Forest ground written on FOREST_ROWS_CELLS by FOREST_COLUMNS_CELLS; returns the forest mask."""
    passability: np.ndarray = np.asarray(document.passability).copy()
    passability[FOREST_ROWS_CELLS, FOREST_COLUMNS_CELLS] = forest_ground.INFANTRY_ONLY_CODE
    full: tuple[slice, slice] = (slice(0, passability.shape[0]), slice(0, passability.shape[1]))
    document._apply_plane("passability", *full, passability, label="Close forest ground")
    return passability == forest_ground.INFANTRY_ONLY_CODE


def test_in_forest_keeps_stands_on_forest_ground(object_context: AgentContext) -> None:
    forest: np.ndarray = close_left_half(object_context.document)
    arguments: dict[str, object] = {**SCATTER_ARGUMENTS, "polygon": POLYGON_WORLD, "in_forest": True,
                                    "density_per_hectare": DENSITY_PER_HECTARE,
                                    "cluster_count": IN_FOREST_CLUSTER_COUNT}
    preview: ScatterPreview = compute_scatter(object_context, arguments)
    assert preview.positions
    cells: np.ndarray = np.rint(np.asarray([*preview.positions, *preview.centres]) / shaping.CELL).astype(int)
    assert forest[cells[:, 1], cells[:, 0]].all()
    result: ToolResult = TOOLS["scatter_objects"].commit(object_context, preview)
    assert "trees_per_forest_hectare" in result.data and "learned_trees_per_forest_hectare" in result.data


def test_in_forest_refuses_a_map_without_forest_ground(object_context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match="drop in_forest"):
        compute_scatter(object_context, {**SCATTER_ARGUMENTS, "in_forest": True})
