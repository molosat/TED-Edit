"""Passability evidence manifest (ted-passability-manifest/1): typed parse,
run recompute, coverage predicates, and the deterministic T2 precheck.
Generic helpers come from ted_sculpt_evidence, as ted_paint_evidence's do."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping

from eaw_formats import ted_movement_evidence
from eaw_formats import ted_passability, ted_terrain
from eaw_formats.ted_format import TedParseError, parse
from eaw_formats.ted_populate import PlanError, PopulateRefusal
from eaw_formats.ted_sculpt_evidence import (
    Editor, EvidenceError, Game, decode_plan_bytes, evidence_error,
    expect_boolean_true, expect_exact_keys, expect_integer, expect_nonempty_list,
    expect_object, expect_sha256, expect_string, lookup_bytes, parse_editor,
    parse_game, read_grid_bytes, reject_plan_constant)

MANIFEST_SCHEMAS = ("ted-passability-manifest/1", "ted-passability-manifest/2",
                    "ted-passability-manifest/3", "ted-passability-manifest/4")
MANIFEST_SCHEMA = MANIFEST_SCHEMAS[0]     # the shipped /1 name, unchanged
# The schemas whose model is author-supplied and whose rows carry `subject`:
# /3 (scope-extension design 5.1) and /4 (= /3 + movement.code_source,
# natural-water verification criteria).
MODEL_SCHEMAS = MANIFEST_SCHEMAS[2:]
LEDGER_SCHEMA = "ted-passability-evidence-ledger/1"
_CAPTURE_KIND = "foreground-verified-postmessage-capture/1"
_MOVEMENT_ORACLE = {MANIFEST_SCHEMAS[0]: "deferred-to-movement-spec",
                    MANIFEST_SCHEMAS[1]: "minimap-track/1",
                    MANIFEST_SCHEMAS[2]: "minimap-track/1",
                    MANIFEST_SCHEMAS[3]: "minimap-track/1"}
COVERAGE_ORDER = (
    "paint_and_replace", "rect_and_circle", "name_and_value_addressing",
    "replace_unchanged_samples", "overlap_and_order", "multi_code",
    "impassable_written", "distinct_pristine_maps", "non_square_map",
    "heightfield_preserved")
_COVERAGE_KEYS = frozenset(COVERAGE_ORDER)
_MANIFEST_KEYS = frozenset({
    "schema", "minimum_sample_count", "editor", "game",
    "source_archive_manifest_sha256", "coverage_contract", "runs"})
_MANIFEST_KEYS_V2 = _MANIFEST_KEYS | {"calibrations"}
_MANIFEST_KEYS_V3 = (_MANIFEST_KEYS_V2 - {"coverage_contract"}) | {"model"}
_MANIFEST_KEYS_BY_SCHEMA = {MANIFEST_SCHEMAS[0]: _MANIFEST_KEYS,
                            MANIFEST_SCHEMAS[1]: _MANIFEST_KEYS_V2,
                            MANIFEST_SCHEMAS[2]: _MANIFEST_KEYS_V3,
                            MANIFEST_SCHEMAS[3]: _MANIFEST_KEYS_V3}
_RUN_KEYS = frozenset({
    "run_id", "artifact_id", "plan_id", "map_family", "provenance", "source_path",
    "source_byte_length", "pristine_sha256", "width", "height", "sample_count",
    "plan_json_base64", "plan_sha256", "passability_sha256", "expected_operations",
    "expected_counts", "expected_codes_written", "expected_staged_sha256",
    "expected_promoted_sha256", "t2"})
_RUN_KEYS_V2 = _RUN_KEYS | {"movement"}
_COUNT_KEYS = frozenset({"cells_selected", "cells_changed", "cells_already_target"})
_CODE_KEYS = frozenset({"value", "name"})
_OPERATION_KEYS = frozenset({"op", "code", "from"})
_T2_KEYS = frozenset({"canonical_artifact_name", "probes", "control_probes",
                      "capture_procedure", "oracle"})
_PROBE_KEYS = frozenset({"name", "x", "y", "sample_index",
                         "expected_pristine_code", "expected_code"})
_CONTROL_KEYS = frozenset({"name", "x", "y", "sample_index"})
_ORACLE_KEYS = frozenset({"load", "capture", "recomputed_code_relations", "movement_oracle"})


@dataclass(frozen=True)
class CoverageContract:
    values: tuple[bool, ...]


@dataclass(frozen=True)
class ExpectedCode:
    value: int
    name: str


@dataclass(frozen=True)
class ExpectedOperation:
    op: str
    code: ExpectedCode
    from_code: ExpectedCode | None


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
    expected_pristine_code: int
    expected_code: int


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
    passability_sha256: str
    expected_operations: tuple[ExpectedOperation, ...]
    expected_counts: ExpectedCounts
    expected_codes_written: tuple[ExpectedCode, ...]
    expected_staged_sha256: str
    expected_promoted_sha256: str
    t2: T2
    movement: ted_movement_evidence.Movement | None = None


@dataclass(frozen=True)
class Manifest:
    schema: str
    minimum_sample_count: int
    editor: Editor
    game: Game
    source_archive_manifest_sha256: str
    coverage_contract: CoverageContract | None
    runs: tuple[Run, ...]
    calibrations: tuple[ted_movement_evidence.Calibration, ...] = ()
    movement_enabled: bool = False
    # None on /1; MODEL_V2 on /2; the author's model on /3 (scope-extension design 5.1)
    model: ted_movement_evidence.Model | None = None


@dataclass(frozen=True)
class RunPredicates:
    run_id: str
    pristine_sha256: str
    pristine_bytes: bytes
    grid: ted_terrain.HeightGrid
    pgrid: ted_passability.PassabilityGrid
    plan: ted_passability.PassabilityPlan
    result: ted_passability.PassabilityResult
    staged_bytes: bytes
    changed_samples: frozenset[int]


@dataclass(frozen=True)
class RelationResult:
    probe_name: str
    pristine_code: int
    staged_code: int
    expected_pristine_code: int | None
    expected_code: int | None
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
    codes_written: tuple[int, ...]
    changed_samples: frozenset[int]
    relations: tuple[RelationResult, ...]
    staged_bytes: bytes = b""


def _expected_code(value: object, where: str) -> ExpectedCode:
    doc = expect_object(value, where)
    expect_exact_keys(doc, _CODE_KEYS, where)
    code = doc["value"]
    if isinstance(code, bool) or not isinstance(code, int) or code not in ted_passability.KNOWN_CODES:
        raise evidence_error("invalid-run", f"{where}.value", "must be one of the five authorable codes")
    name = expect_string(doc["name"], f"{where}.name")
    if name != ted_passability.KNOWN_CODES[code]:
        raise evidence_error("invalid-run", f"{where}.name", "does not match the code's name")
    return ExpectedCode(value=code, name=name)


def _probe_code(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) \
            or value not in ted_passability.PRESERVED_CODES:
        raise evidence_error("invalid-probe", where, "code must be a preserved passability code")
    return value


def _probe_position(doc: dict, where: str, width: int, height: int) -> tuple[float, float, int]:
    # doc's key set was already checked exact (_PROBE_KEYS / _CONTROL_KEYS)
    # by the caller, so "x", "y" and "sample_index" are guaranteed present.
    x = doc["x"]
    y = doc["y"]
    if (isinstance(x, bool) or isinstance(y, bool)
            or not isinstance(x, (int, float)) or not isinstance(y, (int, float))):
        raise evidence_error("invalid-probe", where, "x and y must be numbers")
    unit = ted_terrain.CELL_WORLD_UNITS
    if x % unit or y % unit or x < 0 or y < 0:
        raise evidence_error("invalid-probe", where, "x and y must be non-negative multiples of 20")
    ix, iy = int(x // unit), int(y // unit)
    if ix >= width or iy >= height:
        raise evidence_error("invalid-probe", where, "probe is outside the grid")
    index = expect_integer(doc["sample_index"], f"{where}.sample_index", minimum=0)
    # the transposed law: passability storage is ix*height+iy
    if index != ix * height + iy:
        raise evidence_error("probe-index-mismatch", where,
                             "sample_index does not match the transposed storage index of x, y")
    return float(x), float(y), index


def _parse_t2(value: object, where: str, width: int, height: int, schema: str) -> T2:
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
        pristine = _probe_code(pd["expected_pristine_code"], f"{pw}.expected_pristine_code")
        expected = _probe_code(pd["expected_code"], f"{pw}.expected_code")
        if pristine == expected:
            raise evidence_error("invalid-probe", pw, "expected_pristine_code and expected_code must differ")
        probes.append(Probe(name=expect_string(pd["name"], f"{pw}.name"), x=x, y=y,
                            sample_index=index, expected_pristine_code=pristine,
                            expected_code=expected))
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
    if (oracle["load"] != "must-succeed" or oracle["capture"] != "must-succeed"
            or oracle["recomputed_code_relations"] != "all-must-pass"
            or oracle["movement_oracle"] != _MOVEMENT_ORACLE[schema]):
        raise evidence_error("invalid-oracle", f"{where}.oracle", "fixed oracle values required")
    return T2(canonical_artifact_name=expect_string(doc["canonical_artifact_name"],
                                                    f"{where}.canonical_artifact_name"),
              probes=tuple(probes), control_probes=tuple(controls), capture_steps=steps)


def _parse_run(value: object, index: int, minimum_sample_count: int, schema: str,
               calibration_by_sha: Mapping[str, ted_movement_evidence.Calibration],
               model: ted_movement_evidence.Model | None) -> Run:
    where = f"runs[{index}]"
    doc = expect_object(value, where)
    expect_exact_keys(doc, _RUN_KEYS_V2 if schema in MANIFEST_SCHEMAS[1:] else _RUN_KEYS,
                      where)
    width = expect_integer(doc["width"], f"{where}.width", minimum=2)
    height = expect_integer(doc["height"], f"{where}.height", minimum=2)
    sample_count = expect_integer(doc["sample_count"], f"{where}.sample_count", minimum=4)
    if sample_count != width * height or sample_count < minimum_sample_count:
        raise evidence_error("invalid-run", where, "sample_count must equal width*height and meet the minimum")
    counts = expect_object(doc["expected_counts"], f"{where}.expected_counts")
    expect_exact_keys(counts, _COUNT_KEYS, f"{where}.expected_counts")
    operations = []
    for i, op in enumerate(expect_nonempty_list(doc["expected_operations"], f"{where}.expected_operations")):
        ow = f"{where}.expected_operations[{i}]"
        od = expect_object(op, ow)
        expect_exact_keys(od, _OPERATION_KEYS, ow)
        operations.append(ExpectedOperation(
            op=expect_string(od["op"], f"{ow}.op"),
            code=_expected_code(od["code"], f"{ow}.code"),
            from_code=None if od["from"] is None else _expected_code(od["from"], f"{ow}.from")))
    written_doc = doc["expected_codes_written"]
    if not isinstance(written_doc, list):
        raise evidence_error("invalid-run", f"{where}.expected_codes_written", "must be an array")
    written = tuple(_expected_code(w, f"{where}.expected_codes_written[{i}]")
                    for i, w in enumerate(written_doc))
    values = [w.value for w in written]
    if values != sorted(values) or len(set(values)) != len(values):
        raise evidence_error("invalid-run", f"{where}.expected_codes_written",
                             "must be sorted ascending by value and distinct")
    decode_plan_bytes(doc["plan_json_base64"], f"{where}.plan_json_base64")
    pristine_sha256 = expect_sha256(doc["pristine_sha256"], f"{where}.pristine_sha256")
    movement = None
    if schema in MANIFEST_SCHEMAS[1:]:
        calibration = calibration_by_sha.get(pristine_sha256)
        if calibration is None:
            raise evidence_error(
                "calibration-missing", where,
                f"no calibrations entry for pristine map {pristine_sha256}")
        movement = ted_movement_evidence.parse_movement(
            doc["movement"], f"{where}.movement", calibration, schema=schema)
        locomotor = movement.unit.locomotor
        if locomotor not in model.blocked:
            raise evidence_error(
                "invalid-model", "manifest.model",
                f"names no entry for locomotor {locomotor!r} used by {where}")
        if movement.subject not in model.blocked[locomotor]:
            raise evidence_error(
                "movement-subject-not-blocked", f"{where}.movement.subject",
                f"{ted_passability.KNOWN_CODES[movement.subject]} is not in "
                f"model.blocked[{locomotor!r}]; a row can only test a hypothesis its "
                "model states (scope-extension design 5.1)")
    return Run(
        run_id=expect_string(doc["run_id"], f"{where}.run_id"),
        artifact_id=expect_string(doc["artifact_id"], f"{where}.artifact_id"),
        plan_id=expect_string(doc["plan_id"], f"{where}.plan_id"),
        map_family=expect_string(doc["map_family"], f"{where}.map_family"),
        provenance=expect_string(doc["provenance"], f"{where}.provenance"),
        source_path=expect_string(doc["source_path"], f"{where}.source_path"),
        source_byte_length=expect_integer(doc["source_byte_length"], f"{where}.source_byte_length", minimum=1),
        pristine_sha256=pristine_sha256,
        width=width, height=height, sample_count=sample_count,
        plan_json_base64=doc["plan_json_base64"],
        plan_sha256=expect_sha256(doc["plan_sha256"], f"{where}.plan_sha256"),
        passability_sha256=expect_sha256(doc["passability_sha256"], f"{where}.passability_sha256"),
        expected_operations=tuple(operations),
        expected_counts=ExpectedCounts(
            cells_selected=expect_integer(counts["cells_selected"], f"{where}.expected_counts.cells_selected", minimum=0),
            cells_changed=expect_integer(counts["cells_changed"], f"{where}.expected_counts.cells_changed", minimum=0),
            cells_already_target=expect_integer(counts["cells_already_target"], f"{where}.expected_counts.cells_already_target", minimum=0)),
        expected_codes_written=written,
        expected_staged_sha256=expect_sha256(doc["expected_staged_sha256"], f"{where}.expected_staged_sha256"),
        expected_promoted_sha256=expect_sha256(doc["expected_promoted_sha256"], f"{where}.expected_promoted_sha256"),
        t2=_parse_t2(doc["t2"], f"{where}.t2", width, height, schema),
        movement=movement)


def parse_manifest(doc: object) -> Manifest:
    root = expect_object(doc, "manifest")
    schema = root.get("schema")
    if schema not in MANIFEST_SCHEMAS:
        raise evidence_error("invalid-schema", "manifest.schema",
                             f"must be one of {list(MANIFEST_SCHEMAS)}")
    movement_enabled = schema in MANIFEST_SCHEMAS[1:]
    expect_exact_keys(root, _MANIFEST_KEYS_BY_SCHEMA[schema], "manifest")
    minimum = expect_integer(root["minimum_sample_count"], "manifest.minimum_sample_count", minimum=4)
    contract = None
    if schema not in MODEL_SCHEMAS:
        contract_doc = expect_object(root["coverage_contract"], "manifest.coverage_contract")
        expect_exact_keys(contract_doc, _COVERAGE_KEYS, "manifest.coverage_contract")
        contract = CoverageContract(tuple(
            expect_boolean_true(contract_doc[key], f"manifest.coverage_contract.{key}")
            for key in COVERAGE_ORDER))
    model = None
    if schema == MANIFEST_SCHEMAS[1]:
        model = ted_movement_evidence.MODEL_V2
    elif schema in MODEL_SCHEMAS:
        model = ted_movement_evidence.parse_model(root["model"], "manifest.model")
    calibrations: tuple[ted_movement_evidence.Calibration, ...] = ()
    calibration_by_sha: dict[str, ted_movement_evidence.Calibration] = {}
    if movement_enabled:
        entries = []
        for index, entry in enumerate(
                expect_nonempty_list(root["calibrations"], "manifest.calibrations")):
            parsed = ted_movement_evidence.parse_calibration(
                entry, f"manifest.calibrations[{index}]", schema=schema)
            if parsed.pristine_sha256 in calibration_by_sha:
                raise evidence_error(
                    "calibration-duplicate", f"manifest.calibrations[{index}]",
                    f"a second entry for pristine map {parsed.pristine_sha256}")
            calibration_by_sha[parsed.pristine_sha256] = parsed
            entries.append(parsed)
        calibrations = tuple(entries)
    runs = tuple(_parse_run(run, i, minimum, schema, calibration_by_sha, model)
                 for i, run in enumerate(expect_nonempty_list(root["runs"], "manifest.runs")))
    if len({run.run_id for run in runs}) != len(runs):
        raise evidence_error("invalid-run", "manifest.runs", "run_id values must be distinct")
    if movement_enabled:
        used = {run.pristine_sha256 for run in runs}
        extra = sorted(set(calibration_by_sha) - used)
        if extra:
            raise evidence_error(
                "calibration-missing", "manifest.calibrations",
                f"entries for pristine maps no run uses: {extra}")
    if schema in MODEL_SCHEMAS:
        named = {run.movement.unit.locomotor for run in runs}
        if model.locomotors != named:
            raise evidence_error(
                "invalid-model", "manifest.model",
                f"names locomotors {sorted(model.locomotors)} but the runs use "
                f"{sorted(named)}; the two sets must be equal (design 5.1)")
    return Manifest(
        schema=schema, minimum_sample_count=minimum,
        editor=parse_editor(root["editor"]), game=parse_game(root["game"]),
        source_archive_manifest_sha256=expect_sha256(
            root["source_archive_manifest_sha256"], "manifest.source_archive_manifest_sha256"),
        coverage_contract=contract, runs=runs,
        calibrations=calibrations, movement_enabled=movement_enabled, model=model)


def _compute_run(run: Run, pristine_bytes: bytes, plan_bytes: bytes) -> RunPredicates:
    where = f"run[{run.run_id!r}]"
    if hashlib.sha256(pristine_bytes).hexdigest() != run.pristine_sha256:
        raise evidence_error("pristine-hash-mismatch", f"{where}.pristine_sha256", "does not match supplied bytes")
    if len(pristine_bytes) != run.source_byte_length:
        raise evidence_error("source-length-mismatch", f"{where}.source_byte_length", "does not match supplied bytes")
    if decode_plan_bytes(run.plan_json_base64, f"{where}.plan_json_base64") != plan_bytes \
            or hashlib.sha256(plan_bytes).hexdigest() != run.plan_sha256:
        raise evidence_error("plan-hash-mismatch", f"{where}.plan_sha256", "does not match supplied plan bytes")
    grid = read_grid_bytes(pristine_bytes, f"{where}.pristine_bytes")
    if (grid.width, grid.height) != (run.width, run.height):
        raise evidence_error("grid-dimensions-mismatch", where, "decoded dimensions differ from the manifest")
    try:
        ted = parse(pristine_bytes)
        pgrid = ted_passability.read_passability_grid(ted, grid)
    except (TedParseError, ted_terrain.TerrainRefusal) as exc:
        raise evidence_error("passability-grid-unreadable", where, str(exc)) from exc
    if hashlib.sha256(ted_passability.payload_bytes(pgrid)).hexdigest() != run.passability_sha256:
        raise evidence_error("passability-sha256-mismatch", f"{where}.passability_sha256",
                             "does not match the pristine passability payload")
    try:
        plan = ted_passability.validate_plan(
            json.loads(plan_bytes.decode("utf-8"), parse_constant=reject_plan_constant))
        result = ted_passability.apply_operations(grid, pgrid, plan)
        staged = ted_passability.write_passability_grid(ted, pgrid, result.new_codes).to_bytes(use_cache=False)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, PlanError, PopulateRefusal,
            ted_terrain.TerrainRefusal) as exc:
        raise evidence_error("passability-recompute-failed", where, f"could not apply pinned plan: {exc}") from exc
    changed = frozenset(p for p, (a, b) in enumerate(zip(pgrid.codes, result.new_codes)) if a != b)
    return RunPredicates(run_id=run.run_id, pristine_sha256=run.pristine_sha256,
                         pristine_bytes=pristine_bytes, grid=grid, pgrid=pgrid, plan=plan,
                         result=result, staged_bytes=staged, changed_samples=changed)


def _compute_runs(manifest: Manifest, pristine_by_sha: Mapping[str, bytes],
                  plan_by_sha: Mapping[str, bytes]) -> tuple[RunPredicates, ...]:
    return tuple(_compute_run(
        run, lookup_bytes(pristine_by_sha, run.pristine_sha256, f"run[{run.run_id!r}].pristine_sha256"),
        lookup_bytes(plan_by_sha, run.plan_sha256, f"run[{run.run_id!r}].plan_sha256"))
        for run in manifest.runs)


def _pair_order_changes(row: RunPredicates) -> bool:
    ops = row.plan.operations
    w, h = row.grid.width, row.grid.height
    selections = tuple(frozenset(ted_passability.transpose_index(w, h, i)
                                 for i in ted_passability.rasterize_region(row.grid, op.region))
                       for op in ops)
    for left in range(len(ops)):
        for right in range(left + 1, len(ops)):
            if not selections[left] & selections[right]:
                continue
            swapped = list(ops)
            swapped[left], swapped[right] = swapped[right], swapped[left]
            reordered = ted_passability.apply_operations(
                row.grid, row.pgrid, ted_passability.PassabilityPlan(tuple(swapped)))
            if reordered.new_codes != row.result.new_codes:
                return True
    return False


def _heightfield_preserved(row: RunPredicates) -> bool:
    staged_grid = read_grid_bytes(row.staged_bytes, "staged")
    return staged_grid.cells_u32 == row.grid.cells_u32


def recompute_coverage(manifest: Manifest, pristine_by_sha: Mapping[str, bytes],
                       plan_by_sha: Mapping[str, bytes]) -> dict[str, bool]:
    rows = _compute_runs(manifest, pristine_by_sha, plan_by_sha)
    ops = [op for row in rows for op in row.plan.operations]
    refs = [op.code_ref for op in ops] + [op.from_ref for op in ops if op.from_ref is not None]
    written = {code for row in rows for code in row.result.codes_written}
    return {
        "paint_and_replace": {op.op for op in ops} == {"paint", "replace"},
        "rect_and_circle": any(isinstance(op.region, ted_passability.RectRegion) for op in ops)
                           and any(isinstance(op.region, ted_passability.CircleRegion) for op in ops),
        "name_and_value_addressing": any(isinstance(r, str) for r in refs)
                                     and any(isinstance(r, int) for r in refs),
        "replace_unchanged_samples": any(row.result.cells_already_target > 0 for row in rows),
        "overlap_and_order": any(_pair_order_changes(row) for row in rows),
        "multi_code": len(written) >= 2,
        "impassable_written": 0x100 in written,
        "distinct_pristine_maps": len({row.pristine_sha256 for row in rows}) >= 2,
        "non_square_map": any(row.grid.width != row.grid.height for row in rows),
        "heightfield_preserved": all(_heightfield_preserved(row) for row in rows),
    }


def coverage_passes(manifest: Manifest, pristine_by_sha: Mapping[str, bytes],
                    plan_by_sha: Mapping[str, bytes]) -> bool:
    if manifest.coverage_contract is None:
        # A /3 manifest declares no write-coverage contract (design 5.1);
        # neither runner may evaluate coverage for it, so reaching here is a
        # caller-side programming error, never a True.
        raise ValueError("a ted-passability-manifest/3 document has no coverage contract")
    # Declared-contract check kept for parity with the sculpt and paint
    # siblings: parse_manifest already refuses any coverage_contract value
    # that is not True (invalid-coverage-contract), so on every Manifest
    # built by parse_manifest this is a no-op; a hand-built Manifest with a
    # False value fails closed here exactly as the siblings do.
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
    if r.codes_written != tuple(e.value for e in run.expected_codes_written):
        raise evidence_error("expected-codes-mismatch", f"{where}.expected_codes_written", "recomputed codes differ")
    if tuple((o.op, o.code, o.from_code) for o in r.operations) != tuple(
            (e.op, e.code.value, None if e.from_code is None else e.from_code.value)
            for e in run.expected_operations):
        raise evidence_error("expected-codes-mismatch", f"{where}.expected_operations", "resolved operations differ")
    computed_sha = hashlib.sha256(row.staged_bytes).hexdigest()
    if computed_sha != run.expected_staged_sha256:
        raise evidence_error("staged-hash-mismatch", f"{where}.expected_staged_sha256", "recomputed staged bytes differ")
    if run.expected_promoted_sha256 != run.expected_staged_sha256:
        raise evidence_error("promoted-hash-mismatch", f"{where}.expected_promoted_sha256", "promoted must equal staged")
    relations = []
    for probe in run.t2.probes:
        pristine_code = row.pgrid.codes[probe.sample_index]
        staged_code = r.new_codes[probe.sample_index]
        ok = (probe.sample_index in row.changed_samples
              and pristine_code == probe.expected_pristine_code
              and staged_code == probe.expected_code and pristine_code != staged_code)
        relations.append(RelationResult(probe.name, pristine_code, staged_code,
                                        probe.expected_pristine_code, probe.expected_code, ok))
    for control in run.t2.control_probes:
        pristine_code = row.pgrid.codes[control.sample_index]
        staged_code = r.new_codes[control.sample_index]
        ok = control.sample_index not in r.selected and pristine_code == staged_code
        relations.append(RelationResult(control.name, pristine_code, staged_code, None, None, ok))
    if not all(rel.passes for rel in relations):
        raise evidence_error("t2-relation-failed", f"{where}.t2", "a recomputed code relation failed")
    return T2Precheck(
        identity_tuple=(run.run_id, run.pristine_sha256, run.plan_sha256, run.passability_sha256),
        expected_staged_sha256=run.expected_staged_sha256,
        expected_promoted_sha256=run.expected_promoted_sha256,
        computed_staged_sha256=computed_sha,
        cells_selected=r.cells_selected, cells_changed=r.cells_changed,
        cells_already_target=r.cells_already_target, codes_written=r.codes_written,
        changed_samples=row.changed_samples, relations=tuple(relations),
        staged_bytes=row.staged_bytes)
