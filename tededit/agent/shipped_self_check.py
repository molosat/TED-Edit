"""Shipped-map self-check: opens each shipped land skirmish map the way an agent session map is opened (a background
session over a saved copy) and scores it with the gate tools the scorecard reads (compare_to_census, check_map,
playability_report, find_regular_shapes, then build_scorecard), beside the same map's reference-row path (its census
row, its reference check counts, its playability measured as a reference). A shipped map is a good map by definition,
so a value that differs between the two paths is a measurement asymmetry, and a gate it fails against its own
reference is a gate bug. Reports only; it changes no gate or measurement.
Run: py -3.12 -m tededit.agent.shipped_self_check <out_dir> [--maps NAME ...] with TEDEDIT_GAME_ROOT set.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields as dataclass_fields
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import time
from typing import Any, cast
from uuid import uuid4

from tededit import fields, headless, shaping
from tededit.document import MapDocument

from .layer_profiles import read_document_role
from . import census, playability, reference, tools_review
from .background import BackgroundSession
from .registry import AgentContext, AgentToolError, run_tool
from .results import ToolResult
from .tools_terrain import open_planet_reference

# Two values are the same measurement within this share of the larger one (or this absolute floor near zero); the
# paths run the same arithmetic, so anything wider is a different input, not float noise.
SAME_VALUE_TOLERANCE_RATIO = 1e-6
SAME_VALUE_TOLERANCE_ABSOLUTE = 1e-9
# The census comparison runs. own_reference: reference_map is the map itself and the pool holds its row.
# agent_default: compare_to_census with no arguments, exactly as the agent calls it. leave_one_out: the map's own row
# is taken out of the pool, so a pool-learned range (quartiles, shipped extrema) is judged without the map in it and
# the planet reference falls to a sibling map, or to none.
RUN_OWN_REFERENCE = "own_reference"
RUN_AGENT_DEFAULT = "agent_default"
RUN_LEAVE_ONE_OUT = "leave_one_out"
RUN_SINGLE = "single"    # gate tools other than the census, called once each
STOCK_SOURCE = "stock"
SHIPPED_SOURCE = "shipped"
# A session copy of a shipped map reproduces that map's layout by design (novelty, not measurement), so its
# layout_similarity fails whenever the map's own row is in the pool.
SELF_MATCH_METRICS = ("layout_similarity",)
SELF_MATCH_NOTE = "self-match: a session copy reproduces the shipped layout"
NO_CHECK_GATES_NOTE = "check_map remembered no gates"
LAND_KIND = "land"
SKIRMISH_ROLE = "skirmish"
REGULARITY_SOURCE = "find_regular_shapes"
SCORECARD_SOURCE = "scorecard"
REPEATABILITY_SOURCE = "compare_to_census repeat"
FINDING_METRIC_PREFIX = "finding:"
TABLE_FILE_NAME = "self_check.csv"
SUMMARY_FILE_NAME = "summary.txt"
SESSION_COPY_DIRECTORY_NAME = "session_maps"


@dataclass(frozen=True)
class GateRow:
    """One gate or metric of one map: its session-path and reference-row-path readings."""
    map: str
    run: str
    source: str                       # the gate tool, or scorecard
    metric: str
    layer: str                        # "" for a metric outside the layered method
    session_value: float | None
    reference_value: float | None     # the same map's reference-row path; None where that path has no reading
    range_text: str
    is_session_passing: bool | None   # None where the path gates nothing
    is_reference_passing: bool | None
    is_asymmetric: bool
    note: str = ""


@dataclass(frozen=True)
class GateReading:
    value: float
    is_passing: bool
    range_text: str


def is_same_value(first: float | None, second: float | None) -> bool:
    """Equal within SAME_VALUE_TOLERANCE_*; two NaNs or two missing readings are the same."""
    if first is None or second is None:
        return first is None and second is None
    if math.isnan(first) or math.isnan(second):
        return math.isnan(first) and math.isnan(second)
    tolerance: float = max(SAME_VALUE_TOLERANCE_ABSOLUTE, SAME_VALUE_TOLERANCE_RATIO * max(abs(first), abs(second)))
    return abs(first - second) <= tolerance


def find_measurement_asymmetries(session_row: census.CensusRow,
                                 reference_row: census.CensusRow) -> dict[str, tuple[float | None, float | None]]:
    """census.measure_row metrics whose session-path and reference-row values differ, or that only one path
    measures: metric -> (session value, reference value)."""
    session_values: dict[str, float] = census.measure_row(session_row)
    reference_values: dict[str, float] = census.measure_row(reference_row)
    differing: dict[str, tuple[float | None, float | None]] = {}
    for metric in sorted(set(session_values) | set(reference_values)):
        session_value: float | None = session_values.get(metric)
        reference_value: float | None = reference_values.get(metric)
        if not is_same_value(session_value, reference_value):
            differing[metric] = (session_value, reference_value)
    return differing


def open_session_copy(game: headless.Game, map_path: str, copy_directory: Path) -> BackgroundSession:
    """A background session over a saved copy of the shipped map, as open_map opens an agent's saved map."""
    copy_directory.mkdir(parents=True, exist_ok=True)
    target: Path = copy_directory / PurePosixPath(map_path).name
    target.write_bytes(reference.stock_context(game).data.read(map_path))
    return BackgroundSession(uuid4().hex, MapDocument.open(target), game)


def measure_session_row(context: AgentContext) -> census.CensusRow:
    """The session document's census row, read by the call tools_reference.compare_to_census makes."""
    assert context.game is not None, "the self-check needs a configured game"
    return census.describe_document(context.document, context.provider, texture_data=context.game.data)


def list_shipped_land_skirmish_rows(rows: list[census.CensusRow]) -> list[census.CensusRow]:
    return sorted((row for row in rows if row["source"] == SHIPPED_SOURCE and row["kind"] == LAND_KIND
                   and row["role"] == SKIRMISH_ROLE), key=lambda row: row["map"])


def describe_metric_range(comparison: census.MetricComparison) -> str:
    """The range a census metric was judged by: the planet reference's, else the pool's allowed range, else its IQR."""
    if "reference_map" in comparison:
        lower: object = comparison.get("reference_minimum_allowed")
        upper: object = comparison.get("reference_maximum_allowed")
        return f"ref {PurePosixPath(comparison['reference_map']).name} [{lower}, {upper}]"
    if comparison.get("minimum_allowed") is not None or comparison.get("maximum_allowed") is not None:
        return (f"{comparison.get('cohort', 'pool')} [{comparison.get('minimum_allowed')}, "
                f"{comparison.get('maximum_allowed')}] n={comparison['comparison_count']}")
    if comparison["p25"] is not None:
        return f"IQR [{comparison['p25']:.4g}, {comparison['p75']:.4g}] n={comparison['comparison_count']}"
    return str(comparison["verdict"])


def read_comparison_gates(comparison: census.CensusComparison) -> dict[str, GateReading]:
    """Every metric of a compare_rows result, with gameplay requirements as gameplay_<category>; failing exactly when
    tools_review.read_census_gates fails it (a far departure)."""
    failing: set[str] = {departure["metric"] for departure in comparison["far_outside_iqr"]}
    readings: dict[str, GateReading] = {
        metric: GateReading(float(measured["value"]), metric not in failing, describe_metric_range(measured))
        for metric, measured in comparison["metrics"].items()}
    for requirement in comparison["gameplay_completeness"]["requirements"]:
        metric: str = tools_review.GAMEPLAY_CATEGORY_METRIC_PREFIX + requirement["category"]
        readings[metric] = GateReading(float(requirement["count"]), metric not in failing,
                                       f">= {requirement['required_count']}")
    return readings


def pair_census_gates(map_path: str, run: str, session: census.CensusComparison,
                      reference_side: census.CensusComparison) -> list[GateRow]:
    session_gates: dict[str, GateReading] = read_comparison_gates(session)
    reference_gates: dict[str, GateReading] = read_comparison_gates(reference_side)
    rows: list[GateRow] = []
    for metric in sorted(set(session_gates) | set(reference_gates)):
        session_gate: GateReading | None = session_gates.get(metric)
        reference_gate: GateReading | None = reference_gates.get(metric)
        session_value: float | None = None if session_gate is None else session_gate.value
        reference_value: float | None = None if reference_gate is None else reference_gate.value
        is_self_match: bool = metric in SELF_MATCH_METRICS and run != RUN_LEAVE_ONE_OUT
        rows.append(GateRow(
            map_path, run, tools_review.CENSUS_GATE_SOURCE, metric, tools_review.classify_metric_layer(metric) or "",
            session_value, reference_value, (session_gate or reference_gate).range_text,
            None if session_gate is None else session_gate.is_passing,
            None if reference_gate is None else reference_gate.is_passing,
            not is_same_value(session_value, reference_value),
            SELF_MATCH_NOTE if is_self_match else ""))
    return rows


def compare_census_runs(map_path: str, session_row: census.CensusRow, reference_row: census.CensusRow,
                        rows: list[census.CensusRow], agent_comparison: census.CensusComparison) -> list[GateRow]:
    """The census gates of the three runs, each judging the session row and the map's own row on the same options and
    pool; agent_comparison is the compare_to_census tool's own result for the agent_default session side."""
    own_options: census.ComparisonOptions = {"source": STOCK_SOURCE, "reference_map": map_path}
    default_options: census.ComparisonOptions = {"source": STOCK_SOURCE}
    without_map: list[census.CensusRow] = [row for row in rows
                                            if not (row["map"] == map_path and row["source"] == SHIPPED_SOURCE)]
    return [
        *pair_census_gates(map_path, RUN_OWN_REFERENCE, census.compare_rows(session_row, rows, own_options),
                           census.compare_rows(reference_row, rows, own_options)),
        *pair_census_gates(map_path, RUN_AGENT_DEFAULT, agent_comparison,
                           census.compare_rows(reference_row, rows, default_options)),
        *pair_census_gates(map_path, RUN_LEAVE_ONE_OUT, census.compare_rows(session_row, without_map, default_options),
                           census.compare_rows(reference_row, without_map, default_options)),
    ]


def compare_tool_repeat(map_path: str, session_row: census.CensusRow,
                        agent_comparison: census.CensusComparison) -> list[GateRow]:
    """Metrics where the compare_to_census tool's own measurement of the session differs from measure_session_row's
    (the same call twice): a non-repeatable measurement, or the mirror in measure_session_row has drifted."""
    repeated: dict[str, float] = census.measure_row(session_row)
    rows: list[GateRow] = []
    for metric, measured in agent_comparison["metrics"].items():
        if metric in repeated and not is_same_value(float(measured["value"]), repeated[metric]):
            rows.append(GateRow(map_path, RUN_SINGLE, REPEATABILITY_SOURCE, metric, "", float(measured["value"]),
                                repeated[metric], "", None, None, True, "tool value vs measure_session_row value"))
    return rows


def run_gate_tool(context: AgentContext, name: str, arguments: dict[str, object]) -> tuple[ToolResult | None, str]:
    """The tool's result and "" or, when it refuses, its partial result (if any) and the refusal: a shipped map a gate
    tool refuses is itself a finding, so the refusal is reported in the table instead of ending the run."""
    try:
        return run_tool(context, name, arguments), ""
    except AgentToolError as error:
        return error.result, f"{name} refused: {error}"


def compare_check_gates(map_path: str, context: AgentContext) -> list[GateRow]:
    """check_map's gates judged as the scorecard judges them, beside the reference check counts the session reads
    (the planet reference read_reference_check_counts picks: the same map when it is the nearest size)."""
    result: ToolResult | None
    refusal: str
    result, refusal = run_gate_tool(context, "check_map", {})
    tools_review.read_reference_check_counts(context)
    state: tools_review.ReviewState = tools_review.ensure_review_state(context.document)
    if result is None or tools_review.CHECK_GATE_SOURCE not in state.gates:
        return [GateRow(map_path, RUN_SINGLE, tools_review.CHECK_GATE_SOURCE, "check_map", "", None, None, "",
                        is_session_passing=False, is_reference_passing=None, is_asymmetric=False,
                        note=refusal or NO_CHECK_GATES_NOTE)]
    checks: tools_review.ReferenceCheckCounts | None = state.reference_checks
    is_own_reference: bool = checks is not None and checks.map_path == map_path
    note: str = "" if is_own_reference else f"reference counts from {None if checks is None else checks.map_path}"
    rows: list[GateRow] = []
    for gate in tools_review.list_judged_gates(context.document):
        if gate.source != tools_review.CHECK_GATE_SOURCE:
            continue
        reference_count: int | None = None if checks is None else checks.failing_counts.get(gate.metric)
        reference_value: float | None = None if reference_count is None else float(reference_count)
        limit_text: str = "0" if gate.reference_limit is None else f"<= {gate.reference_limit:.4g}"
        rows.append(GateRow(map_path, RUN_SINGLE, gate.source, gate.metric, gate.layer, gate.value, reference_value,
                            limit_text, gate.is_passing, None,
                            is_own_reference and reference_value is not None
                            and not is_same_value(gate.value, reference_value), note or refusal))
    return rows


def measure_reference_playability(game: headless.Game, map_path: str) -> playability.PlayabilityJudgement:
    """The map's playability gates on its reference path: opened and measured as playability_report opens and
    measures a planet reference, judged against itself."""
    stock: headless.Game = reference.stock_context(game)
    document: MapDocument = MapDocument.from_bytes(stock.data.read(map_path), persist_cache=False)
    headless.attach_game(document, stock)
    measured: playability.PlayabilityMeasurement = playability.measure_playability(
        document, headless.provider_for(document, stock))
    return playability.judge_playability(measured, measured)


def compare_playability_gates(map_path: str, context: AgentContext) -> list[GateRow]:
    """playability_report against the map itself (reference_map), beside the map's own gates on the reference path."""
    assert context.game is not None, "the self-check needs a configured game"
    result: ToolResult | None
    refusal: str
    result, refusal = run_gate_tool(context, playability.PLAYABILITY_GATE_SOURCE, {"reference_map": map_path})
    if result is None:
        return [GateRow(map_path, RUN_SINGLE, playability.PLAYABILITY_GATE_SOURCE, "playability_report", "", None,
                        None, "", is_session_passing=False, is_reference_passing=None, is_asymmetric=False,
                        note=refusal)]
    reference_gates: dict[str, tools_review.GateResult] = {
        gate.metric: gate for gate in measure_reference_playability(context.game, map_path).gates}
    session_gates: dict[str, dict[str, Any]] = {
        cast(str, gate["metric"]): gate for gate in cast(list[dict[str, Any]], result.data["gates"])}
    rows: list[GateRow] = []
    for metric in sorted(set(session_gates) | set(reference_gates)):
        session_gate: dict[str, Any] | None = session_gates.get(metric)
        reference_gate: tools_review.GateResult | None = reference_gates.get(metric)
        session_value: float | None = None if session_gate is None else float(session_gate["value"])
        reference_value: float | None = None if reference_gate is None else reference_gate.value
        layer: str = cast(str, session_gate["layer"]) if session_gate is not None else cast(
            tools_review.GateResult, reference_gate).layer
        rows.append(GateRow(map_path, RUN_SINGLE, playability.PLAYABILITY_GATE_SOURCE, metric, layer, session_value,
                            reference_value, str(result.data["reference_source"]),
                            None if session_gate is None else bool(session_gate["is_passing"]),
                            None if reference_gate is None else reference_gate.is_passing,
                            not is_same_value(session_value, reference_value), refusal))
    return rows


def compare_regularity(map_path: str, context: AgentContext, reference_row: census.CensusRow) -> list[GateRow]:
    """find_regular_shapes against the map itself: each finding kind is a gate (an open finding refuses a favourable
    overview review) failing only above the reference's own count of that kind, since a shipped map is acceptable by
    definition; its metrics sit beside the census row's."""
    result: ToolResult | None
    refusal: str
    result, refusal = run_gate_tool(context, REGULARITY_SOURCE, {"reference_map": map_path})
    if result is None:
        return [GateRow(map_path, RUN_SINGLE, REGULARITY_SOURCE, REGULARITY_SOURCE, "", None, None, "",
                        is_session_passing=False, is_reference_passing=None, is_asymmetric=False, note=refusal)]
    kind_counts: dict[str, int] = cast(dict[str, int], result.data["finding_counts"])
    reference_counts: dict[str, int] = cast(dict[str, int], result.data["reference_finding_counts"])
    rows: list[GateRow] = []
    for kind in sorted(set(kind_counts) | set(reference_counts)):
        count: int = kind_counts.get(kind, 0)
        reference_count: int = reference_counts.get(kind, 0)
        rows.append(GateRow(map_path, RUN_SINGLE, REGULARITY_SOURCE, FINDING_METRIC_PREFIX + kind, "", float(count),
                            float(reference_count), f"<= {reference_count}",
                            is_session_passing=count <= reference_count, is_reference_passing=True,
                            is_asymmetric=count != reference_count, note=refusal))
    reference_values: dict[str, float] = census.measure_row(reference_row)
    for metric, value in cast(dict[str, float], result.data["metrics"]).items():
        reference_value: float | None = reference_values.get(metric)
        rows.append(GateRow(map_path, RUN_SINGLE, REGULARITY_SOURCE, metric,
                            tools_review.classify_metric_layer(metric) or "", float(value), reference_value, "",
                            None, None, not is_same_value(float(value), reference_value), refusal))
    return rows


def read_scorecard_rows(map_path: str, context: AgentContext) -> list[GateRow]:
    """The per-layer scorecard save_map would write from the gates the tools above remembered (the census gates of
    the agent_default run, which ran last)."""
    rows: list[GateRow] = []
    for card in tools_review.build_scorecard(context.document):
        failing: list[str] = [gate.metric for gate in card.gates if not gate.is_passing]
        rows.append(GateRow(map_path, RUN_SINGLE, SCORECARD_SOURCE, card.layer, card.layer, float(len(failing)), None,
                            card.status, card.status in (tools_review.STATUS_PASSED, tools_review.STATUS_UNMEASURED),
                            None, False, ", ".join(failing)))
    return rows


def describe_reference_choices(map_path: str, context: AgentContext,
                               agent_comparison: census.CensusComparison) -> list[str]:
    """Where a gate tool's default planet reference is not the map itself: its gates are judged against a sibling."""
    assert context.game is not None, "the self-check needs a configured game"
    notes: list[str] = []
    census_references: set[str] = {measured["reference_map"] for measured in agent_comparison["metrics"].values()
                                   if "reference_map" in measured}
    if census_references - {map_path}:
        notes.append(f"{map_path}: compare_to_census default reference {sorted(census_references)}")
    # Picked as tools_review.read_reference_check_counts and playability_report pick it.
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, read_document_role(context.document), side_world=side_world)
    picked: str | None = None if found is None else found[0]
    if picked != map_path:
        notes.append(f"{map_path}: check_map and playability_report default reference {picked}")
    return notes


def self_check_map(game: headless.Game, map_path: str, reference_row: census.CensusRow,
                    rows: list[census.CensusRow], copy_directory: Path) -> tuple[list[GateRow], list[str]]:
    """Every gate row of one shipped map and its reference-choice notes."""
    session: BackgroundSession = open_session_copy(game, map_path, copy_directory)
    context: AgentContext = session.context
    session_row: census.CensusRow = measure_session_row(context)
    gate_rows: list[GateRow] = [*compare_check_gates(map_path, context),
                                *compare_playability_gates(map_path, context),
                                *compare_regularity(map_path, context, reference_row)]
    # Called last so the census gates the scorecard reads are the agent's default comparison.
    agent_result: ToolResult = run_tool(context, tools_review.CENSUS_GATE_SOURCE, {})
    agent_comparison: census.CensusComparison = cast(census.CensusComparison, agent_result.data)
    gate_rows += compare_census_runs(map_path, session_row, reference_row, rows, agent_comparison)
    gate_rows += compare_tool_repeat(map_path, session_row, agent_comparison)
    gate_rows += read_scorecard_rows(map_path, context)
    return gate_rows, describe_reference_choices(map_path, context, agent_comparison)


def summarize(gate_rows: list[GateRow], reference_notes: list[str]) -> str:
    asymmetric: list[GateRow] = [row for row in gate_rows if row.is_asymmetric and row.run != RUN_LEAVE_ONE_OUT]
    own_failures: list[GateRow] = [row for row in gate_rows if row.is_session_passing is False
                                   and row.run in (RUN_OWN_REFERENCE, RUN_SINGLE) and row.source != SCORECARD_SOURCE
                                   and row.note != SELF_MATCH_NOTE]
    leave_one_out_failures: list[GateRow] = [row for row in gate_rows
                                             if row.run == RUN_LEAVE_ONE_OUT and row.is_session_passing is False]
    layers_failing: list[GateRow] = [row for row in gate_rows
                                     if row.source == SCORECARD_SOURCE and row.is_session_passing is False]
    lines: list[str] = [f"Measurement asymmetries (session path != reference-row path): {len(asymmetric)}"]
    lines += [f"  {row.map} [{row.source}/{row.run}] {row.metric}: session {row.session_value} reference "
              f"{row.reference_value} {row.note}" for row in asymmetric]
    lines.append(f"Gates failed against the map's own reference (session path): {len(own_failures)}")
    reference_verdicts: dict[bool | None, str] = {True: "passes", False: "fails too", None: "n/a"}
    lines += [f"  {row.map} [{row.source}] {row.metric}: {row.session_value} range {row.range_text}; reference path "
              f"{reference_verdicts[row.is_reference_passing]} {row.note}" for row in own_failures]
    lines.append(f"Gates failed with the map left out of its pool: {len(leave_one_out_failures)}")
    lines += [f"  {row.map} {row.metric}: {row.session_value} range {row.range_text}"
              for row in leave_one_out_failures]
    lines.append(f"Scorecard layers not passed: {len(layers_failing)}")
    lines += [f"  {row.map} {row.metric}: {row.range_text} ({row.note})" for row in layers_failing]
    lines.append(f"Default references other than the map itself: {len(reference_notes)}")
    lines += [f"  {note}" for note in reference_notes]
    return "\n".join(lines) + "\n"


def write_table(gate_rows: list[GateRow], target: Path) -> None:
    with target.open("w", encoding="utf-8", newline="") as output:
        writer: csv.DictWriter[str] = csv.DictWriter(output, [item.name for item in dataclass_fields(GateRow)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in gate_rows)


def run_self_check(game: headless.Game, out_directory: Path, map_names: tuple[str, ...] = ()) -> list[GateRow]:
    """Check every shipped land skirmish map (or those whose file name map_names lists) and write the table and the
    summary to out_directory after each map, so a stopped run keeps what it measured."""
    out_directory.mkdir(parents=True, exist_ok=True)
    rows: list[census.CensusRow] = census.build_census(game, STOCK_SOURCE).rows
    wanted: set[str] = {name.casefold() for name in map_names}
    selected: list[census.CensusRow] = [row for row in list_shipped_land_skirmish_rows(rows)
                                        if not wanted or PurePosixPath(row["map"]).name.casefold() in wanted]
    gate_rows: list[GateRow] = []
    reference_notes: list[str] = []
    with tempfile.TemporaryDirectory(prefix="shipped_self_check_") as scratch:
        for index, reference_row in enumerate(selected, start=1):
            started_seconds: float = time.perf_counter()
            map_rows: list[GateRow]
            notes: list[str]
            map_rows, notes = self_check_map(game, reference_row["map"], reference_row, rows,
                                              Path(scratch) / SESSION_COPY_DIRECTORY_NAME / str(index))
            gate_rows += map_rows
            reference_notes += notes
            write_table(gate_rows, out_directory / TABLE_FILE_NAME)
            (out_directory / SUMMARY_FILE_NAME).write_text(summarize(gate_rows, reference_notes), encoding="utf-8")
            print(f"{index}/{len(selected)} {reference_row['map']}: {time.perf_counter() - started_seconds:.0f} s, "
                  f"{sum(row.is_asymmetric for row in map_rows)} asymmetric", flush=True)
    return gate_rows


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__,
                                                              formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_directory", type=Path)
    parser.add_argument("--maps", nargs="*", default=[], help="Map file names to check (default: every shipped land skirmish map).")
    parser.add_argument("--game-root", type=Path, default=os.environ.get("TEDEDIT_GAME_ROOT"),
                        help="The game's corruption folder (default: TEDEDIT_GAME_ROOT).")
    arguments: argparse.Namespace = parser.parse_args()
    if arguments.game_root is None:
        parser.error("set TEDEDIT_GAME_ROOT or pass --game-root")
    run_self_check(headless.load_game(arguments.game_root), arguments.out_directory, tuple(arguments.maps))
    sys.stdout.write((arguments.out_directory / SUMMARY_FILE_NAME).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
