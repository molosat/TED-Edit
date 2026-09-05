"""Texture-layer paint evidence manifest (ted-layer-paint-manifest/1):
typed parse, run recompute, coverage predicates, and the deterministic T2
precheck. Generic helpers come from ted_sculpt_evidence (slice 2 ruling 2)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping

from eaw_formats import ted_paint, ted_terrain
from eaw_formats.ted_format import parse
from eaw_formats.ted_populate import PlanError, PopulateRefusal
from eaw_formats.ted_sculpt_evidence import (
    Editor, EvidenceError, Game, decode_plan_bytes, evidence_error,
    expect_boolean_true, expect_exact_keys, expect_integer, expect_nonempty_list,
    expect_object, expect_sha256, expect_string, lookup_bytes, parse_editor,
    parse_game, read_grid_bytes, reject_plan_constant)

MANIFEST_SCHEMA = "ted-layer-paint-manifest/1"
LEDGER_SCHEMA = "ted-paint-evidence-ledger/1"
_CAPTURE_KIND = "foreground-verified-postmessage-capture/1"
COVERAGE_ORDER = (
    "paint_and_replace", "rect_and_circle", "name_and_index_addressing",
    "replace_unchanged_samples", "overlap_and_order", "multi_slot",
    "distinct_pristine_maps", "non_square_map", "byte013_preserved")
_COVERAGE_KEYS = frozenset(COVERAGE_ORDER)
_MANIFEST_KEYS = frozenset({
    "schema", "minimum_sample_count", "editor", "game",
    "source_archive_manifest_sha256", "coverage_contract", "runs"})
_RUN_KEYS = frozenset({
    "run_id", "artifact_id", "plan_id", "map_family", "provenance", "source_path",
    "source_byte_length", "pristine_sha256", "width", "height", "sample_count",
    "plan_json_base64", "plan_sha256", "layer_table_sha256", "expected_layers",
    "expected_counts", "expected_layers_written", "expected_staged_sha256",
    "expected_promoted_sha256", "t2"})
_COUNT_KEYS = frozenset({"cells_selected", "cells_changed", "cells_already_target"})
_T2_KEYS = frozenset({"canonical_artifact_name", "probes", "control_probes",
                      "capture_procedure", "oracle"})
_PROBE_KEYS = frozenset({"name", "x", "y", "sample_index",
                         "expected_pristine_slot", "expected_slot"})
_CONTROL_KEYS = frozenset({"name", "x", "y", "sample_index"})
_ORACLE_KEYS = frozenset({"load", "capture", "visual_texture_confirmation",
                          "recomputed_layer_relations"})


@dataclass(frozen=True)
class CoverageContract:
    values: tuple[bool, ...]  # in COVERAGE_ORDER


@dataclass(frozen=True)
class ExpectedLayer:
    slot: int
    texture: str


@dataclass(frozen=True)
class ExpectedCounts:
    cells_selected: int
    cells_changed: int
    cells_already_target: int


@dataclass(frozen=True)
class Probe:
    name: str
    x: float
    y: float
    sample_index: int
    expected_pristine_slot: int
    expected_slot: int


@dataclass(frozen=True)
class ControlProbe:
    name: str
    x: float
    y: float
    sample_index: int


@dataclass(frozen=True)
class T2:
    canonical_artifact_name: str
    probes: tuple[Probe, ...]
    control_probes: tuple[ControlProbe, ...]
    capture_steps: tuple[str, ...]
    visual_texture_confirmation: str


@dataclass(frozen=True)
class Run:
    run_id: str
    artifact_id: str
    plan_id: str
    map_family: str
    provenance: str
    source_path: str
    source_byte_length: int
    pristine_sha256: str
    width: int
    height: int
    sample_count: int
    plan_json_base64: str
    plan_sha256: str
    layer_table_sha256: str
    expected_layers: tuple[ExpectedLayer, ...]
    expected_counts: ExpectedCounts
    expected_layers_written: tuple[int, ...]
    expected_staged_sha256: str
    expected_promoted_sha256: str
    t2: T2


@dataclass(frozen=True)
class Manifest:
    schema: str
    minimum_sample_count: int
    editor: Editor
    game: Game
    source_archive_manifest_sha256: str
    coverage_contract: CoverageContract
    runs: tuple[Run, ...]


@dataclass(frozen=True)
class RunPredicates:
    run_id: str
    pristine_sha256: str
    pristine_bytes: bytes
    grid: ted_terrain.HeightGrid
    table: ted_paint.LayerTable
    plan: ted_paint.PaintPlan
    result: ted_paint.PaintResult
    staged_bytes: bytes
    changed_samples: frozenset[int]


@dataclass(frozen=True)
class RelationResult:
    probe_name: str
    pristine_slot: int
    staged_slot: int
    expected_pristine_slot: int | None
    expected_slot: int | None
    passes: bool


@dataclass(frozen=True)
class T2Precheck:
    identity_tuple: tuple[str, str, str, str]
    expected_staged_sha256: str
    expected_promoted_sha256: str
    computed_staged_sha256: str
    cells_selected: int
    cells_changed: int
    cells_already_target: int
    layers_written: tuple[int, ...]
    changed_samples: frozenset[int]
    relations: tuple[RelationResult, ...]


def _slot(value: object, where: str) -> int:
    return expect_integer(value, where, minimum=0) if not isinstance(value, bool) \
        and isinstance(value, int) and value <= ted_terrain.LAYER_INDEX_MAX \
        else _raise(evidence_error("invalid-probe", where, "slot must be in [0, 63]"))


def _raise(exc):
    raise exc


def _probe_position(doc: dict, where: str, width: int, height: int) -> tuple[float, float, int]:
    x = doc.get("x")
    y = doc.get("y")
    if (isinstance(x, bool) or isinstance(y, bool)
            or not isinstance(x, (int, float)) or not isinstance(y, (int, float))):
        raise evidence_error("invalid-probe", where, "x and y must be numbers")
    unit = ted_terrain.CELL_WORLD_UNITS
    if x % unit or y % unit or x < 0 or y < 0:
        raise evidence_error("invalid-probe", where, "x and y must be non-negative multiples of 20")
    ix, iy = int(x // unit), int(y // unit)
    if ix >= width or iy >= height:
        raise evidence_error("invalid-probe", where, "probe is outside the grid")
    index = expect_integer(doc.get("sample_index"), f"{where}.sample_index", minimum=0)
    if index != iy * width + ix:
        raise evidence_error("invalid-probe", where, "sample_index does not match x, y")
    return float(x), float(y), index


def _parse_t2(value: object, where: str, width: int, height: int) -> T2:
    doc = expect_object(value, where)
    expect_exact_keys(doc, _T2_KEYS, where)
    probes_doc = doc["probes"]
    controls_doc = doc["control_probes"]
    if not isinstance(probes_doc, list) or not probes_doc:
        raise evidence_error("invalid-probes", f"{where}.probes", "must be a non-empty array")
    if not isinstance(controls_doc, list) or not controls_doc:
        raise evidence_error("invalid-probes", f"{where}.control_probes", "must be a non-empty array")
    probes = []
    for i, p in enumerate(probes_doc):
        pw = f"{where}.probes[{i}]"
        pd = expect_object(p, pw)
        expect_exact_keys(pd, _PROBE_KEYS, pw)
        x, y, index = _probe_position(pd, pw, width, height)
        probes.append(Probe(
            name=expect_string(pd["name"], f"{pw}.name"), x=x, y=y, sample_index=index,
            expected_pristine_slot=_slot(pd["expected_pristine_slot"], f"{pw}.expected_pristine_slot"),
            expected_slot=_slot(pd["expected_slot"], f"{pw}.expected_slot")))
    controls = []
    for i, c in enumerate(controls_doc):
        cw = f"{where}.control_probes[{i}]"
        cd = expect_object(c, cw)
        expect_exact_keys(cd, _CONTROL_KEYS, cw)
        x, y, index = _probe_position(cd, cw, width, height)
        controls.append(ControlProbe(name=expect_string(cd["name"], f"{cw}.name"),
                                     x=x, y=y, sample_index=index))
    cap = expect_object(doc["capture_procedure"], f"{where}.capture_procedure")
    expect_exact_keys(cap, frozenset({"kind", "steps"}), f"{where}.capture_procedure")
    if cap["kind"] != _CAPTURE_KIND:
        raise evidence_error("invalid-capture-procedure", where, f"kind must be {_CAPTURE_KIND}")
    steps = tuple(expect_string(s, f"{where}.capture_procedure.steps[{i}]")
                  for i, s in enumerate(expect_nonempty_list(cap["steps"], f"{where}.capture_procedure.steps")))
    oracle = expect_object(doc["oracle"], f"{where}.oracle")
    expect_exact_keys(oracle, _ORACLE_KEYS, f"{where}.oracle")
    if oracle["load"] != "must-succeed" or oracle["capture"] != "must-succeed" \
            or oracle["recomputed_layer_relations"] != "all-must-pass":
        raise evidence_error("invalid-oracle", f"{where}.oracle", "fixed oracle values required")
    return T2(canonical_artifact_name=expect_string(doc["canonical_artifact_name"], f"{where}.canonical_artifact_name"),
              probes=tuple(probes), control_probes=tuple(controls), capture_steps=steps,
              visual_texture_confirmation=expect_string(oracle["visual_texture_confirmation"],
                                                        f"{where}.oracle.visual_texture_confirmation"))


def _parse_run(value: object, index: int, minimum_sample_count: int) -> Run:
    where = f"runs[{index}]"
    doc = expect_object(value, where)
    expect_exact_keys(doc, _RUN_KEYS, where)
    width = expect_integer(doc["width"], f"{where}.width", minimum=2)
    height = expect_integer(doc["height"], f"{where}.height", minimum=2)
    sample_count = expect_integer(doc["sample_count"], f"{where}.sample_count", minimum=4)
    if sample_count != width * height or sample_count < minimum_sample_count:
        raise evidence_error("invalid-run", where, "sample_count must equal width*height and meet the minimum")
    counts = expect_object(doc["expected_counts"], f"{where}.expected_counts")
    expect_exact_keys(counts, _COUNT_KEYS, f"{where}.expected_counts")
    layers = expect_nonempty_list(doc["expected_layers"], f"{where}.expected_layers")
    expected_layers = []
    for i, layer in enumerate(layers):
        lw = f"{where}.expected_layers[{i}]"
        ld = expect_object(layer, lw)
        expect_exact_keys(ld, frozenset({"slot", "texture"}), lw)
        expected_layers.append(ExpectedLayer(slot=_slot(ld["slot"], f"{lw}.slot"),
                                             texture=expect_string(ld["texture"], f"{lw}.texture")))
    written = doc["expected_layers_written"]
    if not isinstance(written, list) or any(isinstance(v, bool) or not isinstance(v, int) for v in written) \
            or written != sorted(set(written)):
        raise evidence_error("invalid-run", f"{where}.expected_layers_written", "must be a sorted array of distinct slots")
    decode_plan_bytes(doc["plan_json_base64"], f"{where}.plan_json_base64")
    return Run(
        run_id=expect_string(doc["run_id"], f"{where}.run_id"),
        artifact_id=expect_string(doc["artifact_id"], f"{where}.artifact_id"),
        plan_id=expect_string(doc["plan_id"], f"{where}.plan_id"),
        map_family=expect_string(doc["map_family"], f"{where}.map_family"),
        provenance=expect_string(doc["provenance"], f"{where}.provenance"),
        source_path=expect_string(doc["source_path"], f"{where}.source_path"),
        source_byte_length=expect_integer(doc["source_byte_length"], f"{where}.source_byte_length", minimum=1),
        pristine_sha256=expect_sha256(doc["pristine_sha256"], f"{where}.pristine_sha256"),
        width=width, height=height, sample_count=sample_count,
        plan_json_base64=doc["plan_json_base64"],
        plan_sha256=expect_sha256(doc["plan_sha256"], f"{where}.plan_sha256"),
        layer_table_sha256=expect_sha256(doc["layer_table_sha256"], f"{where}.layer_table_sha256"),
        expected_layers=tuple(expected_layers),
        expected_counts=ExpectedCounts(
            cells_selected=expect_integer(counts["cells_selected"], f"{where}.expected_counts.cells_selected", minimum=0),
            cells_changed=expect_integer(counts["cells_changed"], f"{where}.expected_counts.cells_changed", minimum=0),
            cells_already_target=expect_integer(counts["cells_already_target"], f"{where}.expected_counts.cells_already_target", minimum=0)),
        expected_layers_written=tuple(written),
        expected_staged_sha256=expect_sha256(doc["expected_staged_sha256"], f"{where}.expected_staged_sha256"),
        expected_promoted_sha256=expect_sha256(doc["expected_promoted_sha256"], f"{where}.expected_promoted_sha256"),
        t2=_parse_t2(doc["t2"], f"{where}.t2", width, height))


def parse_manifest(doc: object) -> Manifest:
    root = expect_object(doc, "manifest")
    expect_exact_keys(root, _MANIFEST_KEYS, "manifest")
    if root["schema"] != MANIFEST_SCHEMA:
        raise evidence_error("invalid-schema", "manifest.schema", f"must be {MANIFEST_SCHEMA}")
    minimum = expect_integer(root["minimum_sample_count"], "manifest.minimum_sample_count", minimum=4)
    contract = expect_object(root["coverage_contract"], "manifest.coverage_contract")
    expect_exact_keys(contract, _COVERAGE_KEYS, "manifest.coverage_contract")
    values = tuple(expect_boolean_true(contract[key], f"manifest.coverage_contract.{key}")
                   for key in COVERAGE_ORDER)
    runs = tuple(_parse_run(run, i, minimum)
                 for i, run in enumerate(expect_nonempty_list(root["runs"], "manifest.runs")))
    if len({run.run_id for run in runs}) != len(runs):
        raise evidence_error("invalid-run", "manifest.runs", "run_id values must be distinct")
    return Manifest(
        schema=MANIFEST_SCHEMA, minimum_sample_count=minimum,
        editor=parse_editor(root["editor"]), game=parse_game(root["game"]),
        source_archive_manifest_sha256=expect_sha256(
            root["source_archive_manifest_sha256"], "manifest.source_archive_manifest_sha256"),
        coverage_contract=CoverageContract(values), runs=runs)


def _compute_run(run: Run, pristine_bytes: bytes, plan_bytes: bytes) -> RunPredicates:
    where = f"run[{run.run_id!r}]"
    if hashlib.sha256(pristine_bytes).hexdigest() != run.pristine_sha256:
        raise evidence_error("pristine-hash-mismatch", f"{where}.pristine_sha256", "does not match supplied bytes")
    if len(pristine_bytes) != run.source_byte_length:
        raise evidence_error("source-length-mismatch", f"{where}.source_byte_length", "does not match supplied bytes")
    if decode_plan_bytes(run.plan_json_base64, f"{where}.plan_json_base64") != plan_bytes \
            or hashlib.sha256(plan_bytes).hexdigest() != run.plan_sha256:
        raise evidence_error("plan-hash-mismatch", f"{where}.plan_sha256", "does not match supplied plan bytes")
    ted = parse(pristine_bytes)
    grid = read_grid_bytes(pristine_bytes, f"{where}.pristine_bytes")
    if (grid.width, grid.height) != (run.width, run.height):
        raise evidence_error("grid-dimensions-mismatch", where, "decoded dimensions differ from the manifest")
    try:
        table = ted_paint.read_layer_table(ted)
    except ted_terrain.TerrainRefusal as exc:
        raise evidence_error("layer-table-unreadable", where, str(exc)) from exc
    if table.sha256 != run.layer_table_sha256:
        raise evidence_error("layer-table-mismatch", f"{where}.layer_table_sha256", "does not match the pristine layer table")
    try:
        plan = ted_paint.validate_plan(json.loads(plan_bytes.decode("utf-8"), parse_constant=reject_plan_constant))
        result = ted_paint.apply_operations(grid, table, plan)
        staged = ted_terrain.write_layer_indices(ted, grid, result.new_b2).to_bytes(use_cache=False)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, PlanError, PopulateRefusal,
            ted_terrain.TerrainRefusal) as exc:
        raise evidence_error("paint-recompute-failed", where, f"could not apply pinned plan: {exc}") from exc
    changed = frozenset(i for i, (a, b) in enumerate(zip(grid.layer_indices, result.new_b2)) if a != b)
    return RunPredicates(run_id=run.run_id, pristine_sha256=run.pristine_sha256,
                         pristine_bytes=pristine_bytes, grid=grid, table=table, plan=plan,
                         result=result, staged_bytes=staged, changed_samples=changed)


def _compute_runs(manifest: Manifest, pristine_by_sha: Mapping[str, bytes],
                  plan_by_sha: Mapping[str, bytes]) -> tuple[RunPredicates, ...]:
    return tuple(_compute_run(
        run, lookup_bytes(pristine_by_sha, run.pristine_sha256, f"run[{run.run_id!r}].pristine_sha256"),
        lookup_bytes(plan_by_sha, run.plan_sha256, f"run[{run.run_id!r}].plan_sha256"))
        for run in manifest.runs)


def _pair_order_changes(row: RunPredicates) -> bool:
    ops = row.plan.operations
    selections = tuple(ted_paint.rasterize_region(row.grid, op.region) for op in ops)
    for left in range(len(ops)):
        for right in range(left + 1, len(ops)):
            if not selections[left] & selections[right]:
                continue
            swapped = list(ops)
            swapped[left], swapped[right] = swapped[right], swapped[left]
            reordered = ted_paint.apply_operations(row.grid, row.table, ted_paint.PaintPlan(tuple(swapped)))
            if reordered.new_b2 != row.result.new_b2:
                return True
    return False


def _byte013_preserved(row: RunPredicates) -> bool:
    staged_grid = read_grid_bytes(row.staged_bytes, "staged")
    return all((a & 0xFF00FFFF) == (b & 0xFF00FFFF)
               for a, b in zip(row.grid.cells_u32, staged_grid.cells_u32))


def recompute_coverage(manifest: Manifest, pristine_by_sha: Mapping[str, bytes],
                       plan_by_sha: Mapping[str, bytes]) -> dict[str, bool]:
    rows = _compute_runs(manifest, pristine_by_sha, plan_by_sha)
    ops = [op for row in rows for op in row.plan.operations]
    refs = [op.layer for op in ops] + [op.from_layer for op in ops if op.from_layer is not None]
    written = {slot for row in rows for slot in row.result.layers_written}
    return {
        "paint_and_replace": {op.op for op in ops} == {"paint", "replace"},
        "rect_and_circle": any(isinstance(op.region, ted_paint.RectRegion) for op in ops)
                           and any(isinstance(op.region, ted_paint.CircleRegion) for op in ops),
        "name_and_index_addressing": any(isinstance(r, str) for r in refs)
                                     and any(isinstance(r, int) for r in refs),
        "replace_unchanged_samples": any(row.result.cells_already_target > 0 for row in rows),
        "overlap_and_order": any(_pair_order_changes(row) for row in rows),
        "multi_slot": len(written) >= 2,
        "distinct_pristine_maps": len({row.pristine_sha256 for row in rows}) >= 2,
        "non_square_map": any(row.grid.width != row.grid.height for row in rows),
        "byte013_preserved": all(_byte013_preserved(row) for row in rows),
    }


def coverage_passes(manifest: Manifest, pristine_by_sha: Mapping[str, bytes],
                    plan_by_sha: Mapping[str, bytes]) -> bool:
    if not all(v is True for v in manifest.coverage_contract.values):
        return False
    try:
        recomputed = recompute_coverage(manifest, pristine_by_sha, plan_by_sha)
    except EvidenceError:
        return False
    return all(recomputed.get(key) is True for key in COVERAGE_ORDER)


def t2_precheck(run: Run, pristine_bytes: bytes, plan_bytes: bytes) -> T2Precheck:
    row = _compute_run(run, pristine_bytes, plan_bytes)
    where = f"run[{run.run_id!r}]"
    r = row.result
    if (r.cells_selected, r.cells_changed, r.cells_already_target) != (
            run.expected_counts.cells_selected, run.expected_counts.cells_changed,
            run.expected_counts.cells_already_target):
        raise evidence_error("expected-counts-mismatch", f"{where}.expected_counts", "recomputed counts differ")
    if r.layers_written != run.expected_layers_written:
        raise evidence_error("expected-layers-mismatch", f"{where}.expected_layers_written", "recomputed slots differ")
    if tuple((op.layer.index, op.layer.color_texture) for op in r.operations) != tuple(
            (e.slot, e.texture) for e in run.expected_layers):
        raise evidence_error("expected-layers-mismatch", f"{where}.expected_layers", "resolved slots differ")
    computed_sha = hashlib.sha256(row.staged_bytes).hexdigest()
    if computed_sha != run.expected_staged_sha256:
        raise evidence_error("staged-hash-mismatch", f"{where}.expected_staged_sha256", "recomputed staged bytes differ")
    if run.expected_promoted_sha256 != run.expected_staged_sha256:
        raise evidence_error("promoted-hash-mismatch", f"{where}.expected_promoted_sha256", "promoted must equal staged")
    relations = []
    for probe in run.t2.probes:
        pristine_slot = row.grid.layer_indices[probe.sample_index]
        staged_slot = r.new_b2[probe.sample_index]
        ok = (probe.sample_index in row.changed_samples
              and pristine_slot == probe.expected_pristine_slot
              and staged_slot == probe.expected_slot and pristine_slot != staged_slot)
        relations.append(RelationResult(probe.name, pristine_slot, staged_slot,
                                        probe.expected_pristine_slot, probe.expected_slot, ok))
    for control in run.t2.control_probes:
        pristine_slot = row.grid.layer_indices[control.sample_index]
        staged_slot = r.new_b2[control.sample_index]
        ok = control.sample_index not in r.selected and pristine_slot == staged_slot
        relations.append(RelationResult(control.name, pristine_slot, staged_slot, None, None, ok))
    if not all(rel.passes for rel in relations):
        raise evidence_error("t2-relation-failed", f"{where}.t2", "a recomputed layer relation failed")
    return T2Precheck(
        identity_tuple=(run.run_id, run.pristine_sha256, run.plan_sha256, run.layer_table_sha256),
        expected_staged_sha256=run.expected_staged_sha256,
        expected_promoted_sha256=run.expected_promoted_sha256,
        computed_staged_sha256=computed_sha,
        cells_selected=r.cells_selected, cells_changed=r.cells_changed,
        cells_already_target=r.cells_already_target, layers_written=r.layers_written,
        changed_samples=row.changed_samples, relations=tuple(relations))
