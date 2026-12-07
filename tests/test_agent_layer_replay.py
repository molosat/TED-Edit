"""Layer replay (layered map method, Review Focus 3): on one fresh map per planet family, run every layer tool in the
make_land_map order, read each layer's gates once its layer is built, and check that every gate passing then still
passes at the end, so later layers do not erase earlier ones. Gates come from compare_to_census, check_map,
apply_layout's purpose gate and playability_report. Needs TEDEDIT_GAME_ROOT; census rows are described per map."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from tededit import headless, kernel, shaping
from tededit.agent.authoring import landmarks
from tededit.agent import (AgentContext, ToolResult, census, layer_profiles, playability, reference, run_tool, tools_forest,
                           tools_layout, tools_reference, tools_review)
from tededit.agent.gc_skeleton import GcSkeleton
from tededit.agent.map_brief import LAYER_NAMES, MapBrief, ResolvedBrief, parse_brief
from tededit.agent.map_layers import (LayerAttempt, LayerBuilder, build_dressing, build_frame_canvas, build_look, build_paint,
                                      build_relief, build_rim, build_water)
from tededit.document import MapDocument
from tededit.agent.authoring.paint_profile import PaintProfile
from tededit.agent.authoring.sites import Point
from test_agent_routes_layer import plan_with_fair_markers
from test_agent_terrain_w7 import configured_game_root

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

FAMILY_PLANETS: dict[str, str] = {"arid": "Tatooine", "temperate": "Endor", "urban": "Mandalore"}
REFERENCE_MAPS: dict[str, str] = {planet: f"DATA/ART/MAPS/_MP_LAND_{planet.upper()}.TED"
                                  for planet in FAMILY_PLANETS.values()}
# 4960 world units: big enough for two bases, a district and ponds, small enough for the hang guard.
MAP_PATCHES = "8x8"
SEED = 0
TRAIL_WEB_INSET_SIDE_RATIO = 0.1
# The walled district takes a corner this share of the map side across, touching two edges like Mandalore's.
DISTRICT_SIDE_RATIO = 0.35
TRAIL_ROAD_RECIPE = "Dirt road"
# Bases as the route tests place them. Captures and reinforcement points go in before routes, where plan_markers
# stands them: the routes serve them.
BASE_POSITION_SIDE_RATIOS: tuple[tuple[float, float], ...] = ((0.25, 0.3), (0.75, 0.7))
LANE_COUNT = 2
CHOKE_COUNT = 1
# A label share is missing, not lost, while its dead end count is still read: by label-share metric prefix, that count.
LABEL_SHARE_COUNT_METRICS: dict[str, str] = {
    "purpose_corridor_dead_end_label_shares_": "purpose_corridor_dead_end_count",
    "purpose_dead_end_label_shares_": "purpose_dead_end_count"}
# Later layers may change a few sampled cells, but must not open a relief-backed base.
MAX_LATER_BASE_OPEN_SHARE_INCREASE_RATIO = 0.05
# Ponds and channels cut the heightfield the frame and relief were built on, so those gates are read once water is in
# (the prompt's water gate says the same).
GATE_READ_AFTER_LAYER: dict[str, str] = {"frame": "water", "relief": "water"}
# Layers whose gates must include at least one pass at their own reading, so the replay cannot pass vacuously.
LAYERS_WITH_PASSING_GATES: frozenset[str] = frozenset({"frame", "relief", "paint", "dressing", "gameplay"})
# Erasures this replay found that still need a build_base_site change, by family: metric-name prefixes it breaks. The
# test fails when one stops happening, so a fix removes its entry here. Fixed so far: the temperate base clearings'
# fringe paint over the trail ring (tools_sites._restore_stored_road_paint) and the urban clearing levelling the upper
# tier beyond its plate (tools_sites.choose_clearing_level).
# The urban fine relief entry went with ad8fa7f3: shelves stop at the reference's fine relief, so the relief layer
# already reads under the floor at its own reading and the district cannot erase it. Not a loss: the temperate base
# sites' clearing labels the routes' one unlabelled dead end, so the unlabelled share has no reading at the end.
KNOWN_BASE_SITE_ERASURES: dict[str, tuple[str, ...]] = {}


@dataclass(frozen=True)
class GateReading:
    value: float
    is_passing: bool
    layer: str


GateSnapshot = dict[str, GateReading]


@dataclass
class ReplayState:
    """What one layer hands the next: the reference, the learned profiles and the stored plan."""
    context: AgentContext
    planet: str
    frame_type: str
    paint: PaintProfile | None
    plan_arguments: dict[str, Any] = field(default_factory=dict)
    landmark_sites: list[list[float]] = field(default_factory=list)
    # apply_layout's purpose gate, read once at the routes layer; later readings rebuild it from the stored plan.
    has_purpose_gate: bool = False


@pytest.fixture(scope="module")
def game() -> headless.Game:
    return headless.load_game(configured_game_root())


@pytest.fixture(scope="module")
def described_shipped_rows(game: headless.Game) -> list[census.CensusRow]:
    """Census rows of only the three references. conftest gives every test an empty cache folder, so the full stock
    census (about 12 minutes cold) would rebuild inside one test and trip the hang guard."""
    stock: headless.Game = reference.stock_context(game)
    return [census.describe_map(stock, path) for path in REFERENCE_MAPS.values()]


@pytest.fixture
def shipped_game(game: headless.Game, described_shipped_rows: list[census.CensusRow],
                 monkeypatch: pytest.MonkeyPatch) -> headless.Game:
    """The game, with the layer tools and compare_to_census seeing only the described references."""
    monkeypatch.setattr(layer_profiles, "read_pool_rows", lambda _game, _role: described_shipped_rows)
    monkeypatch.setattr(census, "build_census", lambda *_arguments, **_options: census.CensusBuild(
        rows=described_shipped_rows, skipped=()))
    return game


def measure_side_world(document: MapDocument) -> float:
    return (document.heights.shape[0] - 1) * shaping.CELL


def find_slot_index(document: MapDocument, texture: str | None) -> int | None:
    names: list[str] = [name.casefold() for name in document.layer_names or ()]
    return names.index(texture.casefold()) if texture and texture.casefold() in names else None


def adapt_replay(state: ReplayState) -> tuple[ResolvedBrief, GcSkeleton]:
    """Give the GC builders the replay's existing skirmish references and marker positions."""
    style_map: str = REFERENCE_MAPS[state.planet]
    brief: MapBrief = parse_brief({"map_type": "gc_land", "planet": state.planet, "style_map": style_map, "seed": SEED})
    side: float = measure_side_world(state.context.document)
    base: Point
    entry: Point
    base, entry = [(x_ratio * side, y_ratio * side) for x_ratio, y_ratio in BASE_POSITION_SIDE_RATIOS]
    resolved: ResolvedBrief = ResolvedBrief(brief, "skirmish replay", tuple(REFERENCE_MAPS.values()), style_map,
                            landmarks.family_for_planet(state.planet), state.planet,
                            int(MAP_PATCHES.split("x")[0]), state.planet, dict.fromkeys(LAYER_NAMES, SEED), {}, ())
    return resolved, GcSkeleton(base, 0.0, entry, ())


def plan_fair_markers(context: AgentContext) -> dict[str, Any]:
    """plan_layout arguments with plan_markers' captures and reinforcement points: fair pairs at the session's
    clearings, pockets or open ground, read from the placed bases, as an agent chooses them before routes."""
    arguments: dict[str, Any] = plan_with_fair_markers(
        context, {"lane_count": LANE_COUNT, "choke_count": CHOKE_COUNT, "seed": SEED})[0]
    assert arguments["captures"], "plan_markers found no fair capture pair"
    return arguments


def replay_routes(state: ReplayState) -> None:
    """Layer 8a then 4: plan_markers' captures and reinforcement points become markers, then the routes serve them."""
    assert state.paint is not None
    # A reference without a trail web (Tatooine, Mandalore) has no trail slot; its plate ground is the worn road.
    trail_slot: int | None = find_slot_index(state.context.document, state.paint.trail_slot or state.paint.plate_slot)
    plan_arguments: dict[str, Any] = plan_fair_markers(state.context)
    for kind, positions in (("capture", plan_arguments["captures"]),
                            ("reinforcement", plan_arguments["reinforcements"])):
        for position in positions:
            run_tool(state.context, "place_marker", {"kind": kind, "position": position})
    plan: ToolResult = run_tool(state.context, "plan_layout", plan_arguments)
    assert trail_slot is not None, "neither the reference's trail slot nor its plate slot is loaded"
    core_slot: int | None = (find_slot_index(state.context.document, plan.data["route_profile"]["core_texture"])
                             if plan.data["route_profile"]["core_texture"] else None)
    applied: ToolResult = run_tool(state.context, "apply_layout", {
        **plan_arguments, "recipe": TRAIL_ROAD_RECIPE, "texture_slot": trail_slot,
        **({"core_slot": core_slot} if core_slot is not None else {})})
    state.plan_arguments = {**plan_arguments, **({"core_slot": core_slot} if core_slot is not None else {})}
    state.landmark_sites = [site["centre"] for site in plan.data["landmark_sites"]]
    # Only a trail web's purpose gate reads the painted map again; a plan without one is judged on the plan itself.
    state.has_purpose_gate = applied.data["trail_web"] is not None


def replay_set_pieces(state: ReplayState) -> None:
    """Layer 7: a landmark on a plan_layout site and, on the urban reference, a walled corner district."""
    kinds: list[dict[str, Any]] = run_tool(state.context, "list_landmark_kinds", {}).data["kinds"]
    available: list[str] = [kind["kind"] for kind in kinds if kind["available"]]
    assert available and state.landmark_sites, "plan_layout gave no landmark site or the family has no landmark"
    run_tool(state.context, "place_landmark", {"kind": available[0], "position": state.landmark_sites[0],
                                               "seed": SEED})
    if state.planet != FAMILY_PLANETS["urban"]:
        return
    side: float = measure_side_world(state.context.document)
    (_, bottom), (right, _) = state.context.document.playable_bounds()
    left: float = right - side * DISTRICT_SIDE_RATIO
    top: float = bottom + side * DISTRICT_SIDE_RATIO
    corner: list[list[float]] = [[left, bottom], [right, bottom], [right, top], [left, top]]
    run_tool(state.context, "build_district", {"area": corner, "composition": "walled", "seed": SEED})


def replay_gameplay(state: ReplayState) -> None:
    """Layer 8b: each base site in the reference's plate slot (captures and reinforcement points went in at 8a)."""
    assert state.paint is not None
    pad_slot: int | None = find_slot_index(state.context.document, state.paint.plate_slot)
    if pad_slot is None:
        pad_slot = find_slot_index(state.context.document, state.paint.trail_slot)
    assert pad_slot is not None, "neither the reference's plate slot nor its trail slot is loaded"
    for team in range(len(BASE_POSITION_SIDE_RATIOS)):
        run_tool(state.context, "build_base_site", {"team": team, "pad_slot": pad_slot, "seed": SEED})


REPLAY_LAYERS: dict[str, tuple[LayerBuilder, ...]] = {
    "frame": (build_frame_canvas,), "relief": (build_relief, build_rim), "water": (build_water,), "routes": (),
    "paint": (build_paint,), "dressing": (build_dressing,), "set_pieces": (), "gameplay": (), "look": (build_look,),
}


def read_gates(state: ReplayState) -> GateSnapshot:
    """Every gate the review reads, by metric name, from the current document."""
    context: AgentContext = state.context
    gates: list[tools_review.GateResult] = [
        *tools_review.read_census_gates(run_tool(context, "compare_to_census", {"frame_type": state.frame_type}).data),
        *tools_review.read_check_gates(run_tool(context, "check_map", {}).data["findings"]),
        *(tools_review.GateResult(**gate) for gate in run_tool(context, "playability_report", {}).data["gates"])]
    snapshot: GateSnapshot = {gate.metric: GateReading(gate.value, gate.is_passing, gate.layer) for gate in gates}
    if state.has_purpose_gate:
        stored: tools_layout.StoredLayoutPlan = context.document._agent_layout_plan
        has_core: bool = "core_slot" in state.plan_arguments
        corridor_width_world: float = reference.measure_relief_corridor_width_world(context.document)
        for name, gate in tools_layout.judge_purpose_gate(context, stored, has_core, corridor_width_world).items():
            # Gates not judged on this map (no corridor yet, no reference to compare) and table values are skipped.
            if gate["is_passing"] is None or not isinstance(gate["value"], (int, float)):
                continue
            snapshot["purpose_gate " + name] = GateReading(float(gate["value"]), bool(gate["is_passing"]), "routes")
    return snapshot


def replay_layers(state: ReplayState) -> list[tuple[str, GateSnapshot]]:
    """Build every layer in order, reading the gates after each layer that has its own reading."""
    readings: list[tuple[str, GateSnapshot]] = []
    deferred_layers: set[str] = set(GATE_READ_AFTER_LAYER)
    relief_bases: dict[int, playability.BaseApproach] = {}
    resolved, skeleton = adapt_replay(state)
    for layer, builders in REPLAY_LAYERS.items():
        for build in builders:
            attempt: LayerAttempt = build(state.context, resolved, skeleton, SEED)
            assert not any(gate.metric.endswith("_refused") for gate in attempt.gates), attempt.notes
        if layer == "frame":
            if state.planet == FAMILY_PLANETS["temperate"]:
                # The product's scaled frame bounds on Endor leave no landmark site for the trail web.
                side_world: float = measure_side_world(state.context.document)
                inset_world: float = side_world * TRAIL_WEB_INSET_SIDE_RATIO
                far_world: float = side_world - inset_world
                run_tool(state.context, "set_playable_bounds", {"rect": [[inset_world, inset_world], [far_world, far_world]]})
            for team, position in enumerate((skeleton.base_site, skeleton.entry)):
                run_tool(state.context, "place_marker", {"kind": "team", "player": team, "position": list(position)})
        if layer == "routes":
            replay_routes(state)
        if layer == "set_pieces":
            replay_set_pieces(state)
        if layer == "gameplay":
            replay_gameplay(state)
        if layer in ("relief", "routes", "dressing", "look"):
            bases: tuple[playability.BaseApproach, ...] = playability.measure_playability(
                state.context.document, state.context.provider).bases
            print(f"{state.planet} {layer} bases " + " ".join(
                f"team {base.team}: {base.approach_count}/{base.approach_ring_open_share:.3f}" for base in bases))
            if layer == "relief":
                relief_bases = {base.team: base for base in bases}
            if layer == "look":
                for base in bases:
                    assert base.approach_ring_open_share <= (relief_bases[base.team].approach_ring_open_share
                        + MAX_LATER_BASE_OPEN_SHARE_INCREASE_RATIO), (state.planet, relief_bases[base.team], base)
        if layer not in deferred_layers:
            readings.append((layer, read_gates(state)))
    learned: tools_forest.LearnedForest = tools_forest.read_learned_forest(state.context, {})
    end_gate: dict[str, dict[str, object]] = tools_forest.judge_forest_gate(
        state.context, learned, tools_forest.measure_written_forest(state.context), [])
    print(f"{state.planet} end forest_gate {end_gate}")
    return readings


def is_absent_label_share(metric: str, at_end: GateSnapshot) -> bool:
    """A label share missing from at_end while its dead end count is present reads as a share of zero:
    route_profile.measure_label_shares emits only the labels that occur, so one dead end changing label removes the
    key (arid, Stage 1 alone: base 0.0625 at routes, missing at the end, dead ends 16 to 15)."""
    count_metric: str | None = next((count for prefix, count in LABEL_SHARE_COUNT_METRICS.items()
                                     if metric.startswith(prefix)), None)
    return count_metric is not None and metric not in at_end and count_metric in at_end


def find_gates_at_their_layer(readings: list[tuple[str, GateSnapshot]]) -> dict[str, GateReading]:
    """Each gate as read right after its own layer was built."""
    own: dict[str, GateReading] = {}
    for reading_layer, snapshot in readings:
        for metric, gate in snapshot.items():
            if GATE_READ_AFTER_LAYER.get(gate.layer, gate.layer) == reading_layer:
                own[metric] = gate
    return own


@pytest.mark.parametrize("family", list(FAMILY_PLANETS))
def test_later_layers_keep_earlier_gates(shipped_game: headless.Game, family: str) -> None:
    planet: str = FAMILY_PLANETS[family]
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    headless.attach_game(document, shipped_game)
    context: AgentContext = AgentContext(document, shipped_game, headless.provider_for(document, shipped_game))
    targets: layer_profiles.LayerTargets = layer_profiles.read_layer_targets(
        context, reference_map=REFERENCE_MAPS[planet])[0]
    assert targets.reference is not None
    state: ReplayState = ReplayState(context, planet, tools_reference.read_census_frame_type(
        shipped_game, REFERENCE_MAPS[planet]), targets.reference.paint)
    readings: list[tuple[str, GateSnapshot]] = replay_layers(state)
    at_layer: dict[str, GateReading] = find_gates_at_their_layer(readings)
    # A gate missing from the last reading lost its measurement (a web no longer found), which also counts as erased.
    at_end: GateSnapshot = readings[-1][1]
    known_prefixes: tuple[str, ...] = KNOWN_BASE_SITE_ERASURES.get(family, ())
    erased: list[str] = []
    known_seen: set[str] = set()
    for metric, gate in sorted(at_layer.items(), key=lambda item: item[1].layer):
        end: GateReading = at_end.get(metric, GateReading(float("nan"), False, gate.layer))
        print(f"{family} {gate.layer:<10} {metric:<45} {gate.value:>10.4g} {gate.is_passing!s:<5} -> "
              f"{end.value:>10.4g} {end.is_passing}")
        if not gate.is_passing or end.is_passing or is_absent_label_share(metric, at_end):
            continue
        known_prefix: str | None = next((prefix for prefix in known_prefixes if metric.startswith(prefix)), None)
        if known_prefix is None:
            erased.append(f"{gate.layer} {metric}: {gate.value:.4g} at its layer, {end.value:.4g} at the end")
        else:
            known_seen.add(known_prefix)
    assert not erased, f"{planet}: later layers broke earlier gates: {erased}"
    assert known_seen == set(known_prefixes), f"fixed, remove from KNOWN_BASE_SITE_ERASURES: {set(known_prefixes) - known_seen}"
    passing_layers: set[str] = {gate.layer for gate in at_layer.values() if gate.is_passing}
    assert LAYERS_WITH_PASSING_GATES <= passing_layers, LAYERS_WITH_PASSING_GATES - passing_layers
    if planet == FAMILY_PLANETS["temperate"]:
        assert state.has_purpose_gate and at_layer["purpose_gate unlabelled_dead_ends"].is_passing
