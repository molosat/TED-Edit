"""Passability movement oracle (follow-on to phase 2B slice 4): the offline
half. Pure functions over numbers and bytes -- manifest movement/calibration
parse, grid geometry, the recomputed precheck, the minimap affine fit, the
captures document, and the per-row verdict. No third-party imports and no
image library: pixel extraction is the local driver's job (design section 7).

Storage law (design section 4): every passability plane is in storage order
codes[ix * height + iy] (ted_passability.storage_index); the inverse is
(p // height, p % height). Every rule below is written in (ix, iy)."""
from __future__ import annotations

import hashlib
import heapq
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Sequence

from eaw_formats import ted_passability, ted_populate, ted_terrain, ted_views
from eaw_formats.ted_format import TedParseError, parse
from eaw_formats.ted_populate import PlanError, PopulateRefusal
from eaw_formats.ted_sculpt_evidence import (
    evidence_error, expect_exact_keys, expect_integer, expect_nonempty_list,
    expect_object, expect_sha256, expect_string)
from eaw_formats.ted_terrain import TerrainRefusal

CAPTURES_SCHEMA = "ted-passability-movement-captures/1"
LINE_RUN_MIN = 20
SPEED_FLOOR = 25.0
DEADLINE_SLACK_S = 15.0
DRIFT_PX = 2
BLIP_NOISE_PX = 1
SCALE_DRIFT_MAX = 0.025

CLASSES = frozenset({"barrier", "obstacle"})
LOCOMOTORS = frozenset({"ground-infantry", "ground-vehicle", "hover"})
TOLERANCE_KEYS = frozenset({
    "start", "arrival", "min_travel", "max_sample_step", "core_witnesses_min",
    "crossing_margin", "detour_min", "detour_max_control", "crossing_run",
    "locality_slack", "blip_spread_max", "blip_pixels_drop"})
OBSTACLE_ONLY_TOLERANCES = frozenset({
    "core_witnesses_min", "detour_min", "detour_max_control",
    "crossing_run", "locality_slack"})
_INTEGER_TOLERANCES = frozenset({"core_witnesses_min", "crossing_margin", "crossing_run"})
MOVEMENT_KEYS = frozenset({
    "class", "start", "stage", "target", "unit", "expected_line_run",
    "expected_max_run", "expected_authored_line_run", "expected_core_run",
    "expected_approach_units", "expected_stage_units", "expected_detour_units",
    "tolerances", "deadline_s", "stage_deadline_s", "sample_interval_s",
    "squad_count"})
MOVEMENT_KEYS_V3 = MOVEMENT_KEYS | {"subject"}       # scope-extension design 5.1
# natural-water verification criteria: /4 = /3 + `code_source`
MOVEMENT_KEYS_V4 = MOVEMENT_KEYS_V3 | {"code_source"}
CODE_SOURCES = frozenset({"authored", "natural"})
_SUBJECT_KEYS = frozenset({"code"})
_MODEL_KEYS = frozenset({"blocked", "passable"})
MODEL_SCHEMA = "ted-passability-manifest/3"          # the first schema whose model is author-supplied
NATURAL_SCHEMA = "ted-passability-manifest/4"        # /3 + movement.code_source
MODEL_SCHEMAS = frozenset({MODEL_SCHEMA, NATURAL_SCHEMA})
CALIBRATION_KEYS = frozenset({
    "pristine_sha256", "half", "marks", "marks_artifact_sha256",
    "residual_tolerance_px", "hidden_margin_px", "screen", "nominal_fit"})
# natural-water verification criteria: a /4 entry MAY pin the session's
# minimap `visible_rect`, which moves the hidden-edge rules offline.
CALIBRATION_KEYS_V4 = CALIBRATION_KEYS | {"visible_rect"}
_POINT_KEYS = frozenset({"x", "y"})
_UNIT_KEYS = frozenset({"name", "locomotor"})
_NOMINAL_FIT_KEYS = frozenset({"sx", "x0", "sy", "y0"})
_SCREEN_KEYS = frozenset({"width", "height"})
_MARK_KEYS = frozenset({"ix", "iy"})
_MARK_MIN = 4
_MARK_MAX = 8
_HALF_RANGE = (2, 8)
_MARK_VISIBLE_FRACTION = 0.70
_IMPASSABLE = 0x100
_CLEAR = 0x1
_STEEP = 0x2
_WATER = 0x20
_INFANTRY_ONLY = 0x80
_LEGACY = 0x4
# scope-extension design 5.1: the codes a /3 row may test; Steep is a probe,
# Clear is not a barrier
SUBJECT_CODES = frozenset({_WATER, _INFANTRY_ONLY, _IMPASSABLE})
# Design section 4 (r13): the codes a locomotor cannot enter. Measured in the
# 2026-09-07 dry run: ground infantry walks Clear and InfantryOnly and is
# blocked by Steep (both pinned maps) and Impassable. The vehicle/Water Stage
# A probes (scope-extension design rA, 2026-09-09) confirmed every entry
# below: Water blocks the squad (P-H3) and the walker (P-H4); the walker is
# blocked by Impassable (P-H1), InfantryOnly (P-H2 natural pass, P-H2b
# authored band) and Steep (P-H5). Sets unchanged by rA.
# The oracle never reads these two directly: a manifest carries its own
# Model (MODEL_V2 for /2), and code_model() serves check_model_drift alone.
# Obstacle 0x4 amendment (probe + pristine control, 2026-09-21; recorded in
# skills/format reference/references/the recorded test results, the 0x4 row):
# a full-corridor 0x4 band that globally severs the only route stopped a
# Stormtrooper squad (two loads) and an AT-ST walker at its face, while both
# crossed the same cells on the pristine map. So 0x4 is BLOCKED for the two
# ground locomotors: it joins their blocked sets (the model r1-r12 treated it
# as passable; the frozen MODEL_V2 still does). It is NOT authorable
# (resolve_code rejects it; only resolve_model_code names it, as "Obstacle" --
# the name OBSERVED 2026-09-22 in the editor binary, with "Legacy" kept as an
# alias -- for a manifest MODEL), so no plan can paint a 0x4 band and it is never a
# subject. Hover (probe + pristine control, later the same day): the bikes
# ROUTED AROUND the same band twice through the Water gap at its end (Water is
# hover-passable, so the band is not a global cut for hover) and ran straight
# through the same cells on the pristine map -- 0x4 joins the hover blocked set
# on the stage-A routed-around read. Air stays unmeasured.
BLOCKED_BY_LOCOMOTOR = {
    "ground-infantry": frozenset({_STEEP, _LEGACY, _WATER, _IMPASSABLE}),
    "ground-vehicle": frozenset({_STEEP, _LEGACY, _WATER, _INFANTRY_ONLY, _IMPASSABLE}),
    # hover (Scout Trooper speeder bikes, MovementClass Hover; verification criteria,
    # converted Fresia 2026-09-16, two concordant legs per statement): authored
    # 0x100 routed-around (P-V1), authored 0x80 routed-around (P-V2), natural
    # Steep routed-around (P-V4, dry-run only: Steep is not a manifest subject).
    # Water is CROSSED at full speed every time: authored (P-V3), natural
    # (P-V5 Fresia, P-Hv Dagobah 2026-09-14) -- it sits in the passable set.
    "hover": frozenset({_STEEP, _LEGACY, _INFANTRY_ONLY, _IMPASSABLE}),
}
# The codes a locomotor was MEASURED to cross. The confound rules (the barrier
# corridor precheck and verdict rule 1c) treat every other pristine code as a
# possible natural stop, so an unmeasured code (an unknown value) can only
# make a row SKIP, never PASS.
PASSABLE_BY_LOCOMOTOR = {
    "ground-infantry": frozenset({_CLEAR, _INFANTRY_ONLY}),
    "ground-vehicle": frozenset({_CLEAR}),
    "hover": frozenset({_CLEAR, _WATER}),
}


def blocked_codes(locomotor: str) -> frozenset[int]:
    """The blocked set of design section 4 for a manifest locomotor."""
    if locomotor not in BLOCKED_BY_LOCOMOTOR:
        raise evidence_error("invalid-run", "movement.unit.locomotor",
                             f"must be one of {sorted(BLOCKED_BY_LOCOMOTOR)}")
    return BLOCKED_BY_LOCOMOTOR[locomotor]


def passable_codes(locomotor: str) -> frozenset[int]:
    """The measured passable set of design section 4 for a manifest locomotor."""
    if locomotor not in PASSABLE_BY_LOCOMOTOR:
        raise evidence_error("invalid-run", "movement.unit.locomotor",
                             f"must be one of {sorted(PASSABLE_BY_LOCOMOTOR)}")
    return PASSABLE_BY_LOCOMOTOR[locomotor]


@dataclass(frozen=True)
class Model:
    """The movement model a manifest was authored against (scope-extension
    design 5.1 / 5.2): per locomotor, the codes it cannot enter and the codes
    it was MEASURED to cross. Read-only mappings. The code's live statement
    is BLOCKED_BY_LOCOMOTOR / PASSABLE_BY_LOCOMOTOR (code_model()); a /2
    document is pinned to MODEL_V2; a /3 document carries its own."""
    blocked: Mapping[str, frozenset[int]]
    passable: Mapping[str, frozenset[int]]

    @property
    def locomotors(self) -> frozenset[str]:
        return frozenset(self.blocked)

    def as_names(self) -> dict:
        """The model by code NAME, each list sorted by code value: the report
        header form (design 5.3)."""
        def names(codes):
            return [ted_passability.MODEL_CODE_NAMES[c] for c in sorted(codes)]
        return {"blocked": {loc: names(self.blocked[loc]) for loc in sorted(self.blocked)},
                "passable": {loc: names(self.passable[loc]) for loc in sorted(self.passable)}}


def _frozen_model(blocked: dict, passable: dict) -> Model:
    return Model(blocked=MappingProxyType({k: frozenset(v) for k, v in blocked.items()}),
                 passable=MappingProxyType({k: frozenset(v) for k, v in passable.items()}))


# FROZEN LITERAL (scope-extension design 5.1): the r15 sets as they stood when
# the /2 schema was pinned (2026-09-07). Every /2 document parses to THIS
# model, so an amendment of BLOCKED_BY_LOCOMOTOR / PASSABLE_BY_LOCOMOTOR can
# never change how the pinned 2026-09-07 manifest parses or what its report
# reproduces. Hex values on purpose -- not references to the names above.
MODEL_V2 = _frozen_model(
    {"ground-infantry": {0x2, 0x20, 0x100},
     "ground-vehicle": {0x2, 0x20, 0x80, 0x100}},
    {"ground-infantry": {0x1, 0x80},
     "ground-vehicle": {0x1}})


def code_model() -> Model:
    """The code's CURRENT model (the two module constants) as a Model. Read
    by check_model_drift alone; the oracle never reads it."""
    return _frozen_model(BLOCKED_BY_LOCOMOTOR, PASSABLE_BY_LOCOMOTOR)


def _code_list(value: object, where: str) -> frozenset[int]:
    if not isinstance(value, list) or not value:
        raise evidence_error("invalid-model", where,
                             "must be a non-empty array of passability codes")
    codes = []
    for i, ref in enumerate(value):
        try:
            # resolve_model_code (not resolve_code): a model list may name the
            # archive-only 0x4 ("Obstacle", alias "Legacy"), measured-blocked
            # but not plan-authorable.
            codes.append(ted_passability.resolve_model_code(ref, f"{where}[{i}]"))
        except PlanError as exc:
            raise evidence_error("invalid-model", f"{where}[{i}]", str(exc)) from exc
    if len(set(codes)) != len(codes):
        raise evidence_error("invalid-model", where, "codes must be distinct")
    return frozenset(codes)


def parse_model(value: object, where: str) -> Model:
    """The root `model` object of a /3 manifest (design 5.1): `blocked` and
    `passable` over the same locomotors, every code through resolve_code."""
    doc = expect_object(value, where)
    expect_exact_keys(doc, _MODEL_KEYS, where)
    blocked_doc = expect_object(doc["blocked"], f"{where}.blocked")
    passable_doc = expect_object(doc["passable"], f"{where}.passable")
    if set(blocked_doc) != set(passable_doc):
        raise evidence_error("invalid-model", where,
                             "blocked and passable must name the same locomotors")
    if not blocked_doc:
        raise evidence_error("invalid-model", where, "must name at least one locomotor")
    unknown = sorted(set(blocked_doc) - LOCOMOTORS)
    if unknown:
        raise evidence_error("invalid-model", where,
                             f"unknown locomotors {unknown}; must be among {sorted(LOCOMOTORS)}")
    blocked = {loc: _code_list(blocked_doc[loc], f"{where}.blocked.{loc}") for loc in blocked_doc}
    passable = {loc: _code_list(passable_doc[loc], f"{where}.passable.{loc}") for loc in passable_doc}
    for loc in blocked:
        both = blocked[loc] & passable[loc]
        if both:
            raise evidence_error(
                "invalid-model", f"{where}.{loc}",
                f"codes {[ted_passability.MODEL_CODE_NAMES[c] for c in sorted(both)]} are both "
                "blocked and passable")
    return _frozen_model(blocked, passable)


def check_model_drift(manifest) -> None:
    """Design 5.2 `model-drift`: a /3 document must be authored against the
    model the code currently states. Called under --verify-only ONLY (never
    under --movement, whose report must stay a pure function of its pinned
    inputs). A /2 document carries MODEL_V2, not an author's model, so there
    is nothing to check and it returns at once."""
    if manifest.schema not in MODEL_SCHEMAS:
        return
    current = code_model()
    for locomotor in sorted(manifest.model.locomotors):
        for field in ("blocked", "passable"):
            pinned = getattr(manifest.model, field)[locomotor]
            live = getattr(current, field).get(locomotor)
            if live is None:
                raise evidence_error(
                    "model-drift", f"manifest.model.{field}.{locomotor}",
                    "the code no longer states a model for this locomotor; "
                    "author the /3 or /4 manifest against the current model")
            if pinned != live:
                names = lambda codes: [ted_passability.MODEL_CODE_NAMES[c] for c in sorted(codes)]
                raise evidence_error(
                    "model-drift", f"manifest.model.{field}.{locomotor}",
                    f"the manifest pins {names(pinned)} but the code states {names(live)}; "
                    "author the /3 or /4 manifest against the current model")


_UNIT = ted_terrain.CELL_WORLD_UNITS      # 20.0


@dataclass(frozen=True)
class Unit:
    name: str
    locomotor: str


@dataclass(frozen=True)
class NominalFit:
    sx: float
    x0: float
    sy: float
    y0: float


@dataclass(frozen=True)
class Tolerances:
    start: float
    arrival: float
    min_travel: float
    max_sample_step: float
    core_witnesses_min: int | None
    crossing_margin: int
    detour_min: float | None
    detour_max_control: float | None
    crossing_run: int | None
    locality_slack: float | None
    blip_spread_max: float
    blip_pixels_drop: float


@dataclass(frozen=True)
class Calibration:
    pristine_sha256: str
    half: int
    marks: tuple[tuple[int, int], ...]
    marks_artifact_sha256: str
    residual_tolerance_px: float
    hidden_margin_px: int
    screen: tuple[int, int]
    nominal_fit: NominalFit
    visible_rect: "Bbox | None" = None     # /4 only; the pinned minimap rect


@dataclass(frozen=True)
class Movement:
    cls: str
    start: tuple[float, float]
    stage: tuple[float, float]
    target: tuple[float, float]
    unit: Unit
    expected_line_run: int
    expected_max_run: int
    expected_authored_line_run: int
    expected_core_run: int | None
    expected_approach_units: int | None
    expected_stage_units: int
    expected_detour_units: int
    tolerances: Tolerances
    deadline_s: int
    stage_deadline_s: int
    sample_interval_s: int
    squad_count: int
    subject: int = _IMPASSABLE   # the code the row tests (design 5.1); 0x100 on every /2 row
    # natural-water verification criteria: where the subject body
    # comes from. "authored" (every /2 and /3 row): the plan WRITES the body
    # and the promoted artifact carries it. "natural" (/4 only, class
    # obstacle): the PRISTINE map carries the body and the plan CLEARS it, so
    # the promoted artifact is the cleared control map.
    code_source: str = "authored"


def envelope_vertices(calibration: Calibration) -> float:
    """The admitted mapping envelope in VERTICES (design section 3): the
    calibration's residual tolerance plus the 2 px panel-drift allowance plus
    1 px of blip-centroid noise, divided by the conservative axis of the
    nominal fit. 2.81 on Hoth, 2.92 on Saleucami."""
    fit = calibration.nominal_fit
    axis = min(abs(fit.sx), abs(fit.sy))
    return (calibration.residual_tolerance_px + DRIFT_PX + BLIP_NOISE_PX) / axis


def envelope_ceiling(calibration: Calibration) -> int:
    return math.ceil(envelope_vertices(calibration))


def sample_interval_for(speed: float, max_sample_step: float) -> int:
    """The largest whole-second sampling interval the cadence allowance
    admits: floor(max_sample_step / (1.5 * speed)). The driver's dry run
    requires the manifest's sample_interval_s not to exceed it (section 7
    step 0b): 3 at the measured 32 units/s against 160, 2 at 40."""
    return int(math.floor(max_sample_step / (1.5 * speed)))


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise evidence_error("invalid-run", where, "must be a finite number")
    if isinstance(value, float) and not math.isfinite(value):
        raise evidence_error("invalid-run", where, "must be a finite number")
    return float(value)


def _positive(value: object, where: str) -> float:
    number = _number(value, where)
    if number <= 0:
        raise evidence_error("invalid-run", where, "must be positive")
    return number


def _point(value: object, where: str) -> tuple[float, float]:
    doc = expect_object(value, where)
    expect_exact_keys(doc, _POINT_KEYS, where)
    return _number(doc["x"], f"{where}.x"), _number(doc["y"], f"{where}.y")


def _unit(value: object, where: str) -> Unit:
    doc = expect_object(value, where)
    expect_exact_keys(doc, _UNIT_KEYS, where)
    locomotor = expect_string(doc["locomotor"], f"{where}.locomotor")
    if locomotor not in LOCOMOTORS:
        raise evidence_error("invalid-run", f"{where}.locomotor",
                             f"must be one of {sorted(LOCOMOTORS)}")
    return Unit(name=expect_string(doc["name"], f"{where}.name"), locomotor=locomotor)


def _tolerances(value: object, where: str, cls: str) -> Tolerances:
    doc = expect_object(value, where)
    expect_exact_keys(doc, TOLERANCE_KEYS, where)
    values: dict[str, object] = {}
    for key in sorted(TOLERANCE_KEYS):
        entry = doc[key]
        obstacle_only = key in OBSTACLE_ONLY_TOLERANCES
        if entry is None:
            if not obstacle_only or cls == "obstacle":
                raise evidence_error(
                    "movement-tolerance-null", f"{where}.{key}",
                    f"must not be null on a {cls} row")
            values[key] = None
            continue
        if obstacle_only and cls != "obstacle":
            raise evidence_error(
                "movement-tolerance-null", f"{where}.{key}",
                f"must be null on a {cls} row")
        if key in _INTEGER_TOLERANCES:
            values[key] = expect_integer(entry, f"{where}.{key}", minimum=1)
        else:
            values[key] = _positive(entry, f"{where}.{key}")
    if values["blip_pixels_drop"] >= 1.0:
        raise evidence_error("invalid-run", f"{where}.blip_pixels_drop",
                             "must be a fraction below 1.0")
    tolerances = Tolerances(**values)
    if cls == "obstacle" and not (tolerances.arrival < tolerances.detour_max_control
                                  < tolerances.detour_min):
        raise evidence_error(
            "movement-tolerance-order", where,
            "obstacle rows require arrival < detour_max_control < detour_min")
    return tolerances


def _run_int(value: object, where: str, *, minimum: int) -> int:
    """Like expect_integer, but a minimum violation raises the run-level
    "invalid-run" class instead of expect_integer's generic "invalid-value"
    -- every integer field of a movement row shares that class."""
    number = expect_integer(value, where)
    if number < minimum:
        raise evidence_error("invalid-run", where,
                             f"must be an integer greater than or equal to {minimum}")
    return number


def _expected_count(value: object, where: str, *, nullable: bool,
                    minimum: int = 0) -> int | None:
    if value is None:
        if nullable:
            return None
        raise evidence_error("invalid-run", where, "must not be null on this class")
    if nullable:
        raise evidence_error("invalid-run", where, "must be null on this class")
    return _run_int(value, where, minimum=minimum)


def _subject(value: object, where: str) -> int:
    doc = expect_object(value, where)
    expect_exact_keys(doc, _SUBJECT_KEYS, where)
    try:
        code = ted_passability.resolve_code(doc["code"], f"{where}.code")
    except PlanError as exc:
        raise evidence_error("invalid-run", f"{where}.code", str(exc)) from exc
    if code not in SUBJECT_CODES:
        raise evidence_error(
            "invalid-run", f"{where}.code",
            f"{ted_passability.KNOWN_CODES[code]} is not a Stage B subject: must be one of "
            "Water, InfantryOnly, Impassable (Steep is measured by probe, never authored; "
            "Clear is not a barrier -- scope-extension design 5.1)")
    return code


def parse_movement(value: object, where: str, calibration: Calibration, *,
                   schema: str) -> Movement:
    """Parse-time rules of design sections 4, 5 and 9. `calibration` is the
    entry for the run's pristine map: the margin rule reads its nominal fit,
    which is why parse_manifest parses `calibrations` BEFORE `runs`. `schema`
    selects the key set: MOVEMENT_KEYS_V3 (with `subject`) for
    ted-passability-manifest/3, MOVEMENT_KEYS otherwise; a /2 row's subject
    is 0x100 (design 5.1)."""
    doc = expect_object(value, where)
    v3 = schema in MODEL_SCHEMAS
    v4 = schema == NATURAL_SCHEMA
    expect_exact_keys(doc, MOVEMENT_KEYS_V4 if v4 else MOVEMENT_KEYS_V3 if v3
                      else MOVEMENT_KEYS, where)
    subject = _subject(doc["subject"], f"{where}.subject") if v3 else _IMPASSABLE
    cls = expect_string(doc["class"], f"{where}.class")
    if cls not in CLASSES:
        raise evidence_error("invalid-run", f"{where}.class",
                             f"must be one of {sorted(CLASSES)}")
    code_source = "authored"
    if v4:
        code_source = expect_string(doc["code_source"], f"{where}.code_source")
        if code_source not in CODE_SOURCES:
            raise evidence_error("invalid-run", f"{where}.code_source",
                                 f"must be one of {sorted(CODE_SOURCES)}")
        if code_source == "natural" and cls != "obstacle":
            # the class restriction (natural-water verification criteria
            # section 4): a natural lake with any land detour never separates,
            # so a natural BARRIER row can never be authored honestly.
            raise evidence_error("movement-class-mismatch", f"{where}.class",
                                 "a natural row must be class obstacle")
    start = _point(doc["start"], f"{where}.start")
    stage = _point(doc["stage"], f"{where}.stage")
    target = _point(doc["target"], f"{where}.target")
    if len({start, stage, target}) != 3:
        raise evidence_error("movement-endpoint", where,
                             "start, stage and target must be pairwise distinct")
    tolerances = _tolerances(doc["tolerances"], f"{where}.tolerances", cls)
    ceiling = envelope_ceiling(calibration)
    if tolerances.crossing_margin < 2 * ceiling:
        raise evidence_error(
            "movement-margin-thin", f"{where}.tolerances.crossing_margin",
            f"must be at least 2 * ceil(envelope_vertices) = {2 * ceiling}")
    interval = _run_int(doc["sample_interval_s"], f"{where}.sample_interval_s",
                        minimum=1)
    deadlines = {}
    for key in ("deadline_s", "stage_deadline_s"):
        seconds = _run_int(doc[key], f"{where}.{key}", minimum=1)
        if seconds % interval:
            raise evidence_error("invalid-run", f"{where}.{key}",
                                 f"must be a multiple of sample_interval_s {interval}")
        deadlines[key] = seconds
    squad_count = _run_int(doc["squad_count"], f"{where}.squad_count", minimum=1)
    if squad_count != 1:
        raise evidence_error("invalid-run", f"{where}.squad_count", "must be 1")
    return Movement(
        cls=cls, start=start, stage=stage, target=target,
        unit=_unit(doc["unit"], f"{where}.unit"),
        expected_line_run=_run_int(
            doc["expected_line_run"], f"{where}.expected_line_run", minimum=0),
        expected_max_run=_run_int(
            doc["expected_max_run"], f"{where}.expected_max_run", minimum=0),
        expected_authored_line_run=_run_int(
            doc["expected_authored_line_run"],
            f"{where}.expected_authored_line_run", minimum=0),
        expected_core_run=_expected_count(
            doc["expected_core_run"], f"{where}.expected_core_run",
            nullable=cls == "barrier"),
        expected_approach_units=_expected_count(
            doc["expected_approach_units"], f"{where}.expected_approach_units",
            nullable=cls == "obstacle"),
        expected_stage_units=_run_int(
            doc["expected_stage_units"], f"{where}.expected_stage_units", minimum=0),
        expected_detour_units=_run_int(
            doc["expected_detour_units"], f"{where}.expected_detour_units", minimum=1),
        tolerances=tolerances, deadline_s=deadlines["deadline_s"],
        stage_deadline_s=deadlines["stage_deadline_s"],
        sample_interval_s=interval, squad_count=squad_count, subject=subject,
        code_source=code_source)


def _nominal_fit(value: object, where: str) -> NominalFit:
    doc = expect_object(value, where)
    expect_exact_keys(doc, _NOMINAL_FIT_KEYS, where)
    fit = NominalFit(sx=_number(doc["sx"], f"{where}.sx"),
                     x0=_number(doc["x0"], f"{where}.x0"),
                     sy=_number(doc["sy"], f"{where}.sy"),
                     y0=_number(doc["y0"], f"{where}.y0"))
    if fit.sx <= 0 or fit.sy >= 0:
        raise evidence_error(
            "calibration-marks", where,
            "nominal_fit must have sx > 0 and sy < 0 (grid row 0 is at the bottom)")
    return fit


def _collinear(marks: Sequence[tuple[int, int]]) -> bool:
    """Rank-2 check on the CENTRED (ix, iy) matrix, in exact integer
    arithmetic: scale each centred vector by len(marks) so no division is
    needed. Rank < 2 iff every cross product vanishes."""
    n = len(marks)
    sx = sum(ix for ix, _ in marks)
    sy = sum(iy for _, iy in marks)
    centred = [(n * ix - sx, n * iy - sy) for ix, iy in marks]
    for i in range(n):
        for j in range(i + 1, n):
            if centred[i][0] * centred[j][1] - centred[i][1] * centred[j][0]:
                return False
    return True


def _calibration_rect(value: object, where: str, screen) -> "Bbox":
    """A /4 entry's pinned minimap rect: four non-negative integers enclosing
    a positive area inside the entry's `screen` (`calibration-visible-rect`)."""
    doc = expect_object(value, where)
    expect_exact_keys(doc, _RECT_KEYS, where)
    edges = {key: expect_integer(doc[key], f"{where}.{key}", minimum=0)
             for key in ("left", "top", "right", "bottom")}
    if edges["left"] >= edges["right"] or edges["top"] >= edges["bottom"]:
        raise evidence_error("calibration-visible-rect", where,
                             "must enclose a positive area")
    if edges["right"] > screen[0] or edges["bottom"] > screen[1]:
        raise evidence_error("calibration-visible-rect", where,
                             f"must lie inside the {screen[0]} x {screen[1]} screen")
    return Bbox(**edges)


def parse_calibration(value: object, where: str, *,
                      schema: str | None = None) -> Calibration:
    """Parse-time calibration rules (design section 5). The recompute-time
    rules (square inset, 70% visibility, marks_artifact_sha256) need the
    pristine bytes and live in calibration_recompute. A /4 entry may pin the
    session's minimap `visible_rect` (verification criteria): the
    captures-time mark-inset rule (`calibration-mark-hidden`) is then ALSO
    evaluated here, offline, so a mark set the panel would hide is refused
    before any attended load. The key is refused on /2 and /3."""
    doc = expect_object(value, where)
    pins_rect = schema == NATURAL_SCHEMA and "visible_rect" in doc
    expect_exact_keys(doc, CALIBRATION_KEYS_V4 if pins_rect else CALIBRATION_KEYS, where)
    half = expect_integer(doc["half"], f"{where}.half", minimum=0)
    if not _HALF_RANGE[0] <= half <= _HALF_RANGE[1]:
        raise evidence_error("calibration-marks", f"{where}.half",
                             f"must be in [{_HALF_RANGE[0]}, {_HALF_RANGE[1]}]")
    marks_doc = expect_nonempty_list(doc["marks"], f"{where}.marks")
    if not _MARK_MIN <= len(marks_doc) <= _MARK_MAX:
        raise evidence_error("calibration-marks", f"{where}.marks",
                             f"must hold between {_MARK_MIN} and {_MARK_MAX} marks")
    marks = []
    for index, mark in enumerate(marks_doc):
        mw = f"{where}.marks[{index}]"
        md = expect_object(mark, mw)
        expect_exact_keys(md, _MARK_KEYS, mw)
        marks.append((expect_integer(md["ix"], f"{mw}.ix", minimum=0),
                      expect_integer(md["iy"], f"{mw}.iy", minimum=0)))
    separation = 4 * half + 4
    for i in range(len(marks)):
        for j in range(i + 1, len(marks)):
            if max(abs(marks[i][0] - marks[j][0]),
                   abs(marks[i][1] - marks[j][1])) < separation:
                raise evidence_error(
                    "calibration-marks", f"{where}.marks",
                    f"marks {i} and {j} are closer than {separation} vertices; "
                    "their blobs would merge")
    if not any(marks[i][0] != marks[j][0] and marks[i][1] != marks[j][1]
               for i in range(len(marks)) for j in range(len(marks)) if i != j):
        raise evidence_error(
            "calibration-marks", f"{where}.marks",
            "at least one ordered pair must differ on BOTH axes; the two-point "
            "hypothesis divides by each delta")
    if _collinear(marks):
        raise evidence_error("calibration-marks", f"{where}.marks",
                             "marks must not be collinear")
    screen_doc = expect_object(doc["screen"], f"{where}.screen")
    expect_exact_keys(screen_doc, _SCREEN_KEYS, f"{where}.screen")
    screen_width = expect_integer(screen_doc["width"], f"{where}.screen.width")
    screen_height = expect_integer(screen_doc["height"], f"{where}.screen.height")
    if screen_width < 1 or screen_height < 1:
        raise evidence_error("calibration-marks", f"{where}.screen",
                             "width and height must be positive")
    screen = (screen_width, screen_height)
    residual = _number(doc["residual_tolerance_px"], f"{where}.residual_tolerance_px")
    if residual <= 0:
        raise evidence_error("calibration-marks", f"{where}.residual_tolerance_px",
                             "must be positive")
    fit = _nominal_fit(doc["nominal_fit"], f"{where}.nominal_fit")
    visible_rect = None
    if pins_rect:
        visible_rect = _calibration_rect(doc["visible_rect"], f"{where}.visible_rect", screen)
        _marks_hidden_checks(half, marks, fit, visible_rect, where)
    return Calibration(
        pristine_sha256=expect_sha256(doc["pristine_sha256"], f"{where}.pristine_sha256"),
        half=half, marks=tuple(marks),
        marks_artifact_sha256=expect_sha256(
            doc["marks_artifact_sha256"], f"{where}.marks_artifact_sha256"),
        residual_tolerance_px=residual,
        hidden_margin_px=expect_integer(
            doc["hidden_margin_px"], f"{where}.hidden_margin_px", minimum=0),
        screen=screen, nominal_fit=fit, visible_rect=visible_rect)


# ---- geometry primitives (design section 4) --------------------------------

@dataclass(frozen=True)
class PlayableRect:
    ix_min: int
    ix_max: int
    iy_min: int
    iy_max: int


@dataclass(frozen=True)
class ShortestPath:
    vertices: tuple[tuple[int, int], ...]
    length_units: float


_ORTHOGONAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_EIGHT = _ORTHOGONAL + _DIAGONAL
_DIAGONAL_UNITS = _UNIT * math.sqrt(2.0)


def _index(width: int, height: int, ix: int, iy: int) -> int:
    """The storage law: p = ix * height + iy (ted_passability.storage_index)."""
    return ix * height + iy


def _inside(width: int, height: int, ix: int, iy: int) -> bool:
    return 0 <= ix < width and 0 <= iy < height


def _fill(codes, width: int, height: int, start, neighbours,
          blocked: frozenset[int]) -> set[tuple[int, int]]:
    """Iterative flood fill over vertices whose code is not in `blocked` (the
    locomotor's set, design section 4). An explicit deque, never recursion: a
    218 x 249 plane recurses far too deep."""
    start = (int(start[0]), int(start[1]))
    if (not _inside(width, height, *start)
            or codes[_index(width, height, *start)] in blocked):
        return set()
    seen = {start}
    queue = deque([start])
    while queue:
        ix, iy = queue.popleft()
        for dix, diy in neighbours:
            nix, niy = ix + dix, iy + diy
            if not _inside(width, height, nix, niy) or (nix, niy) in seen:
                continue
            if codes[_index(width, height, nix, niy)] in blocked:
                continue
            seen.add((nix, niy))
            queue.append((nix, niy))
    return seen


def separates(codes, width: int, height: int, a, b, *,
              blocked: frozenset[int]) -> bool:
    """True iff no 4-connected path over non-blocked vertices runs from `a` to
    `b`. `blocked` is the locomotor's set (blocked_codes); the oracle's SUBJECT
    is still authored 0x100 -- the walk counts below read 0x100 only -- but
    movement is modelled over what the engine actually walks. Per-column
    existence of a blocked code is NOT separation."""
    return (int(b[0]), int(b[1])) not in _fill(codes, width, height, a, _ORTHOGONAL,
                                               blocked)


def separates_8(codes, width: int, height: int, a, b, *,
                blocked: frozenset[int]) -> bool:
    """separates over 8 neighbours: the barrier rows must not assume the
    engine cannot slip between diagonal neighbours."""
    return (int(b[0]), int(b[1])) not in _fill(codes, width, height, a, _EIGHT, blocked)


def label_components(codes, width: int, height: int, *,
                     blocked: frozenset[int]) -> tuple[int | None, ...]:
    """4-connected component label per vertex; None on every blocked vertex."""
    labels: list[int | None] = [None] * (width * height)
    next_label = 0
    for ix in range(width):
        for iy in range(height):
            p = _index(width, height, ix, iy)
            if codes[p] in blocked or labels[p] is not None:
                continue
            for vix, viy in _fill(codes, width, height, (ix, iy), _ORTHOGONAL, blocked):
                labels[_index(width, height, vix, viy)] = next_label
            next_label += 1
    return tuple(labels)


def line_walk(a, b) -> tuple[tuple[int, int], ...]:
    """The pinned walk of design section 4: n = max(|dix|, |diy|) >= 1 and
    vertex k at (round(ix0 + k*dix/n), round(iy0 + k*diy/n)) with Python's
    round (banker's rounding is STATED, not avoided: the manifest pins the
    counts this very function computes). A zero-length walk is the endpoint."""
    ix0, iy0 = int(a[0]), int(a[1])
    ix1, iy1 = int(b[0]), int(b[1])
    dix, diy = ix1 - ix0, iy1 - iy0
    n = max(abs(dix), abs(diy))
    if n == 0:
        return ((ix0, iy0),)
    return tuple((round(ix0 + k * dix / n), round(iy0 + k * diy / n))
                 for k in range(n + 1))


def shortest_path(codes, width: int, height: int, a, b, *,
                  blocked: frozenset[int]) -> ShortestPath | None:
    """Dijkstra over non-blocked vertices (the locomotor's set). Orthogonal
    steps are ALWAYS allowed (length 20); a diagonal step is allowed only when
    both of its orthogonal neighbours are non-blocked (length 20*sqrt(2)) --
    no corner cutting. Because every 4-connected path is admissible, a path
    exists whenever `separates` is False; None means the caller refuses
    movement-path-unreachable."""
    source = (int(a[0]), int(a[1]))
    sink = (int(b[0]), int(b[1]))
    if (not _inside(width, height, *source) or not _inside(width, height, *sink)
            or codes[_index(width, height, *source)] in blocked
            or codes[_index(width, height, *sink)] in blocked):
        return None
    best = {source: 0.0}
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    heap = [(0.0, source)]
    settled = set()
    while heap:
        distance, vertex = heapq.heappop(heap)
        if vertex in settled:
            continue
        settled.add(vertex)
        if vertex == sink:
            break
        ix, iy = vertex
        for dix, diy in _EIGHT:
            nix, niy = ix + dix, iy + diy
            if not _inside(width, height, nix, niy):
                continue
            if codes[_index(width, height, nix, niy)] in blocked:
                continue
            if dix and diy:
                if (codes[_index(width, height, nix, iy)] in blocked
                        or codes[_index(width, height, ix, niy)] in blocked):
                    continue
                step = _DIAGONAL_UNITS
            else:
                step = _UNIT
            candidate = distance + step
            if candidate < best.get((nix, niy), math.inf) - 1e-9:
                best[(nix, niy)] = candidate
                previous[(nix, niy)] = vertex
                heapq.heappush(heap, (candidate, (nix, niy)))
    if sink not in best:
        return None
    vertices = [sink]
    while vertices[-1] != source:
        vertices.append(previous[vertices[-1]])
    vertices.reverse()
    return ShortestPath(vertices=tuple(vertices), length_units=best[sink])


def _chebyshev_bfs(sources, width: int, height: int) -> tuple[int, ...]:
    """Multi-source BFS over 8 neighbours: each vertex's Chebyshev distance to
    the nearest source. The three distance fields of design section 4 differ
    only in their source set."""
    distances = [-1] * (width * height)
    queue = deque()
    for p in sources:
        if distances[p] == -1:
            distances[p] = 0
            queue.append((p // height, p % height))
    while queue:
        ix, iy = queue.popleft()
        here = distances[_index(width, height, ix, iy)]
        for dix, diy in _EIGHT:
            nix, niy = ix + dix, iy + diy
            if not _inside(width, height, nix, niy):
                continue
            p = _index(width, height, nix, niy)
            if distances[p] != -1:
                continue
            distances[p] = here + 1
            queue.append((nix, niy))
    return tuple(distances)


def core_depth(authored, width: int, height: int) -> tuple[int, ...]:
    """Chebyshev distance to the nearest NON-authored vertex. Pockets, natural
    0x100 and the exterior are all sources, so channels and pocket edges have
    depth <= 1 and never enter the core (design section 4)."""
    authored = frozenset(authored)
    return _chebyshev_bfs([p for p in range(width * height) if p not in authored],
                          width, height)


def clearance(codes, width: int, height: int, *,
              blocked: frozenset[int]) -> tuple[int, ...]:
    """Chebyshev distance to the nearest PROMOTED blocked vertex (the
    locomotor's set) -- a superset of the authored set, hence the stricter
    field used by every clearance rule."""
    return _chebyshev_bfs([p for p in range(width * height)
                           if codes[p] in blocked], width, height)


def authored_distance(authored, width: int, height: int) -> tuple[int, ...]:
    """Chebyshev distance to the nearest AUTHORED 0x100 vertex; 0 inside the
    band. Read by band_approach and by both barrier confound rules."""
    return _chebyshev_bfs(sorted(frozenset(authored)), width, height)


def region_samples(hgrid, region) -> frozenset[int]:
    """Heightfield sample indices inside `region`, evaluated exactly as the
    recomputed plane's kernel evaluates it (design section 4): this delegates
    to ted_sculpt.rasterize_region, which is INCLUSIVE on both rect bounds and
    on the circle radius. A vertex sitting exactly at r is therefore part of
    the region, matching the plane the plan actually wrote.

    Returns row-major heightfield indices `iy * width + ix`, as
    ted_sculpt.rasterize_region emits; convert with
    ted_passability.transpose_index(width, height, h) before indexing a
    storage-order plane."""
    from eaw_formats import ted_sculpt
    return ted_sculpt.rasterize_region(hgrid, region)


def read_playable_rect(map_bytes: bytes, where: str) -> PlayableRect:
    """The c:103 playable corners as a vertex range, rounded INWARD. Refuses
    movement-map-kind unless header_kind is "land" (the c:103 corner rows are
    land-only; a space map's m:0x05 corner is an OUTER bound, not the playable
    one), and -missing / -ambiguous on the FieldRead state. Every parse or
    populate refusal is converted, so no caller sees a traceback."""
    try:
        ted = parse(map_bytes)
        kind = ted_populate.header_kind(ted)
    except (TedParseError, TerrainRefusal, PopulateRefusal) as exc:
        raise evidence_error("movement-map-kind", where,
                             f"could not read the map header: {exc}") from exc
    if kind != "land":
        raise evidence_error("movement-map-kind", where,
                             f"expected a land map, found {kind!r}")
    view = ted_views.MapView(ted, "land")
    corners = {}
    for name in ("map.playable_min", "map.playable_max"):
        try:
            read = view.get(name)
        except (TedParseError, TerrainRefusal, PopulateRefusal) as exc:
            raise evidence_error("movement-playable-ambiguous", f"{where}.{name}",
                                 str(exc)) from exc
        if read.state in ("absent", "unset"):
            raise evidence_error("movement-playable-missing", f"{where}.{name}",
                                 f"c:103 corner state is {read.state!r}")
        if read.state != "value":
            raise evidence_error("movement-playable-ambiguous", f"{where}.{name}",
                                 f"c:103 corner state is {read.state!r}")
        value = read.value
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            raise evidence_error("movement-playable-ambiguous", f"{where}.{name}",
                                 "corner must decode to three components")
        corners[name] = (float(value[0]), float(value[1]))
    low = corners["map.playable_min"]
    high = corners["map.playable_max"]
    rect = PlayableRect(ix_min=math.ceil(low[0] / _UNIT),
                        ix_max=math.floor(high[0] / _UNIT),
                        iy_min=math.ceil(low[1] / _UNIT),
                        iy_max=math.floor(high[1] / _UNIT))
    if rect.ix_min > rect.ix_max or rect.iy_min > rect.iy_max:
        raise evidence_error("movement-playable-ambiguous", where,
                             "playable corners do not enclose a vertex")
    return rect


def marks_artifact(pristine_bytes: bytes, calibration: Calibration) -> bytes:
    """The pristine bytes with every mark square's codes set to 0x100, written
    through ted_passability.write_passability_grid. A PURE bytes -> bytes
    function: its only repository use is recomputing marks_artifact_sha256 in
    memory. No kernel CLI command emits it and no repository code writes it to a
    file (design section 5)."""
    try:
        ted = parse(pristine_bytes)
        hgrid = ted_terrain.read_height_grid(ted)
        pgrid = ted_passability.read_passability_grid(ted, hgrid)
        codes = list(pgrid.codes)
        half = calibration.half
        for mark_ix, mark_iy in calibration.marks:
            for ix in range(mark_ix - half, mark_ix + half + 1):
                for iy in range(mark_iy - half, mark_iy + half + 1):
                    if not _inside(pgrid.width, pgrid.height, ix, iy):
                        raise TerrainRefusal(
                            "structure-ambiguous",
                            f"mark square around ({mark_ix}, {mark_iy}) runs off "
                            "the passability plane")
                    codes[_index(pgrid.width, pgrid.height, ix, iy)] = _IMPASSABLE
        return ted_passability.write_passability_grid(
            ted, pgrid, codes).to_bytes(use_cache=False)
    except (TedParseError, TerrainRefusal, PopulateRefusal) as exc:
        raise evidence_error("calibration-artifact-mismatch", "calibration",
                             f"could not build the marks artifact: {exc}") from exc


# ---- the recomputed precheck (design section 4) ----------------------------

@dataclass(frozen=True)
class MovementFields:
    """The six grid-sized arrays plus the grid shape. NEVER serialised: the
    verdict resolves every vertex through this object alone, with no bytes and
    no second parse (design section 4). `subject` is the code the row tests
    (design 5.2); the verdict reads `authored`, which the precheck built from
    it.

    The two planes are held by ROLE (natural-water verification criteria
    section 4): `barrier_codes` is the plane with the subject body STANDING
    and `control_codes` the plane without it. On an `authored` row that is
    (promoted, pristine); on a `natural` row (pristine, promoted) -- the
    promoted artifact is the cleared map. `code_source` records which."""
    width: int
    height: int
    barrier_codes: tuple[int, ...]
    control_codes: tuple[int, ...]
    components: tuple[int | None, ...]
    core_depth: tuple[int, ...]
    clearance: tuple[int, ...]
    authored: frozenset[int]
    blocked: frozenset[int]
    passable: frozenset[int]
    subject: int = _IMPASSABLE
    code_source: str = "authored"


@dataclass(frozen=True)
class MovementPrecheck:
    run_id: str
    cls: str
    start_vertex: tuple[int, int]
    stage_vertex: tuple[int, int]
    target_vertex: tuple[int, int]
    separates_pristine: bool
    separates_promoted: bool
    separates_8_promoted: bool
    line_run: int
    max_run: int
    authored_line_run: int
    core_run: int | None
    approach_units: int | None
    walk_pristine_codes: dict[str, int]
    corridor_pristine_codes: dict[str, int] | None
    stage_units: int
    detour_units: int
    control_max_dev: float | None
    promoted_max_dev: float | None
    pocket_vertices: int | None
    pockets_reachable: int | None
    start_component_size: int
    target_component_size: int | None
    playable: tuple[int, int, int, int]
    envelope_vertices: float


def _world(vertex) -> tuple[float, float]:
    return vertex[0] * _UNIT, vertex[1] * _UNIT


def _distance(a, b) -> float:
    return math.hypot((a[0] - b[0]) * _UNIT, (a[1] - b[1]) * _UNIT)


def _ball(centre, radius_units: float, width: int, height: int):
    """B(p, r): every vertex within Euclidean distance r/20 of `centre`."""
    reach = int(math.floor(radius_units / _UNIT))
    limit = (radius_units / _UNIT) ** 2 + 1e-9
    for ix in range(centre[0] - reach, centre[0] + reach + 1):
        for iy in range(centre[1] - reach, centre[1] + reach + 1):
            if not _inside(width, height, ix, iy):
                continue
            if (ix - centre[0]) ** 2 + (iy - centre[1]) ** 2 <= limit:
                yield (ix, iy)


def _code_histogram(codes, indices) -> dict[str, int]:
    """{code name: count}; unknown values render as their hex form."""
    histogram: dict[str, int] = {}
    for p in indices:
        name = ted_passability.KNOWN_CODES.get(codes[p], f"0x{codes[p]:X}")
        histogram[name] = histogram.get(name, 0) + 1
    return dict(sorted(histogram.items()))


def _deviation(vertices, a, b) -> float:
    """Maximum perpendicular world distance from the a->b segment."""
    ax, ay = _world(a)
    bx, by = _world(b)
    length = math.hypot(bx - ax, by - ay)
    if length == 0:
        return 0.0
    worst = 0.0
    for vertex in vertices:
        vx, vy = _world(vertex)
        worst = max(worst, abs((bx - ax) * (ay - vy) - (ax - vx) * (by - ay)) / length)
    return worst


def chord_sag(radius_world: float | None, max_sample_step: float) -> float:
    """The deepest cut a chord of `max_sample_step` can make into an Impassable
    operation's region, in VERTICES (design section 4). `radius_world` None is
    a rect: its corner is a curvature singularity bounded by
    max_sample_step / (40*sqrt(2)), not sag 0."""
    if radius_world is None:
        return max_sample_step / (40.0 * math.sqrt(2.0))
    r = radius_world / _UNIT
    half_chord = max_sample_step / (2.0 * _UNIT)
    if half_chord >= r:
        return r
    return r - math.sqrt(r * r - half_chord * half_chord)


def _subject_regions(run, subject: int, *, natural: bool = False):
    """The plan's operation regions that write the row's SUBJECT, decoded from
    the run's own pinned plan bytes (design 5.2). On a natural row the plan
    CLEARS the subject instead, so the regions are the operations whose
    `from` is the subject (natural-water verification criteria)."""
    import json as _json
    from eaw_formats.ted_sculpt_evidence import decode_plan_bytes, reject_plan_constant
    where = f"run[{run.run_id!r}].plan_json_base64"
    plan_bytes = decode_plan_bytes(run.plan_json_base64, where)
    try:
        plan = ted_passability.validate_plan(
            _json.loads(plan_bytes.decode("utf-8"), parse_constant=reject_plan_constant))
    except Exception as exc:                       # PlanError, JSONDecodeError, ...
        raise evidence_error("movement-class-mismatch", where,
                             f"could not decode the pinned plan: {exc}") from exc
    if natural:
        return tuple(op.region for op in plan.operations
                     if getattr(op, "from_code", None) == subject)
    return tuple(op.region for op in plan.operations if op.code == subject)


def _natural_body_check(pristine_codes, staged_codes, changed, subject: int,
                        width: int, height: int, where: str) -> None:
    """The `movement-natural-plan` rule (natural-water verification criteria
    section 4): on a natural row the plan's changed set must be exactly ONE
    4-connected body of the pristine plane's subject cells, every changed
    cell going subject -> Clear. Anything else (a partial clearing, two
    bodies, a cell written to another code, a non-subject cell touched)
    would make the barrier plane and the control plane differ somewhere other
    than the body the row claims to test."""
    if not changed:
        raise evidence_error("movement-natural-plan", where,
                             "a natural row's plan must clear the subject body; "
                             "the changed set is empty")
    for p in changed:
        if pristine_codes[p] != subject or staged_codes[p] != _CLEAR:
            raise evidence_error(
                "movement-natural-plan", where,
                f"changed vertex ({p // height}, {p % height}) goes "
                f"0x{pristine_codes[p]:X} -> 0x{staged_codes[p]:X}; a natural plan "
                f"may only replace the subject 0x{subject:X} with Clear")
    seed = min(changed)
    body = {seed}
    frontier = [seed]
    while frontier:
        p = frontier.pop()
        ix, iy = p // height, p % height
        for nix, niy in ((ix + 1, iy), (ix - 1, iy), (ix, iy + 1), (ix, iy - 1)):
            if not _inside(width, height, nix, niy):
                continue
            q = _index(width, height, nix, niy)
            if pristine_codes[q] == subject and q not in body:
                body.add(q)
                frontier.append(q)
    if body != changed:
        raise evidence_error(
            "movement-natural-plan", where,
            f"the changed set ({len(changed)} vertices) is not exactly one "
            f"4-connected subject body of the pristine plane ({len(body)} vertices "
            "in the body the seed belongs to)")


def movement_precheck(run, pristine_bytes: bytes, staged_bytes: bytes,
                      changed, calibration: Calibration, *, model: Model):
    """Design section 4, in the spec's own order. `staged_bytes` is the T2
    precheck's own recomputed plane (never a promoted artifact) and `changed`
    its changed set. `model` is the DOCUMENT's model (Manifest.model): every
    blocked / passable read below comes from it, never from the module
    constants, so precheck and verdict run under one model and a pinned
    report survives a later amendment (design 5.2). Returns (MovementPrecheck,
    MovementFields)."""
    movement = run.movement
    where = f"run[{run.run_id!r}].movement"
    if movement is None:
        raise evidence_error("manifest-schema", where,
                             "the run carries no movement object")
    tolerances = movement.tolerances
    ceiling = envelope_ceiling(calibration)
    envelope = envelope_vertices(calibration)
    locomotor = movement.unit.locomotor
    if locomotor not in model.blocked:
        raise evidence_error("invalid-model", where,
                             f"the document model names no entry for locomotor {locomotor!r}")
    blocked = model.blocked[locomotor]
    passable = model.passable[locomotor]
    subject = movement.subject

    playable = read_playable_rect(pristine_bytes, f"{where}.pristine")
    staged_playable = read_playable_rect(staged_bytes, f"{where}.staged")
    if playable != staged_playable:
        raise evidence_error(
            "movement-playable-drift", where,
            f"pristine playable rect {playable} differs from the staged "
            f"{staged_playable}")

    pristine_plane = _plane_codes(pristine_bytes, f"{where}.pristine")
    staged_plane = _plane_codes(staged_bytes, f"{where}.staged")
    width, height = run.width, run.height
    if len(staged_plane) != width * height or len(pristine_plane) != width * height:
        raise evidence_error("movement-geometry-mismatch", where,
                             "plane length does not match the run's grid")

    changed = frozenset(changed)
    natural = movement.code_source == "natural"
    if natural:
        _natural_body_check(pristine_plane, staged_plane, changed, subject,
                            width, height, where)
    # Plane ROLES (natural-water verification criteria). From here
    # on `promoted_codes` is the BARRIER plane (the subject body standing) and
    # `pristine_codes` the CONTROL plane (the body absent): on an authored row
    # those are the staged and pristine planes as always; on a natural row
    # they swap, because the plan cleared the pristine body. The local names
    # keep the r13 rule text below readable against the design; the precheck
    # keys `separates_pristine` / `walk_pristine_codes` / ... therefore read
    # "control plane" and `separates_promoted` / `promoted_max_dev` "barrier
    # plane" on a natural row.
    if natural:
        promoted_codes, pristine_codes = pristine_plane, staged_plane
    else:
        promoted_codes, pristine_codes = staged_plane, pristine_plane
    authored = frozenset(p for p in changed if promoted_codes[p] == subject)
    components = label_components(promoted_codes, width, height, blocked=blocked)
    core = core_depth(authored, width, height)
    clear = clearance(promoted_codes, width, height, blocked=blocked)
    fields = MovementFields(width=width, height=height,
                            barrier_codes=tuple(promoted_codes),
                            control_codes=tuple(pristine_codes),
                            components=components, core_depth=core,
                            clearance=clear, authored=authored, blocked=blocked,
                            passable=passable, subject=subject,
                            code_source=movement.code_source)

    # --- points -----------------------------------------------------------
    vertices = {}
    for name in ("start", "stage", "target"):
        x, y = getattr(movement, name)
        if x % _UNIT or y % _UNIT or x < 0 or y < 0:
            raise evidence_error("movement-endpoint", f"{where}.{name}",
                                 "must be a non-negative multiple of 20")
        ix, iy = int(x // _UNIT), int(y // _UNIT)
        if not (playable.ix_min + 1 <= ix <= playable.ix_max - 1
                and playable.iy_min + 1 <= iy <= playable.iy_max - 1):
            raise evidence_error("movement-endpoint", f"{where}.{name}",
                                 "must lie inside the playable rect inset by one vertex")
        p = _index(width, height, ix, iy)
        if promoted_codes[p] in blocked or pristine_codes[p] in blocked:
            raise evidence_error("movement-endpoint", f"{where}.{name}",
                                 "must be passable for the locomotor on both planes")
        if p in changed:
            raise evidence_error("movement-endpoint", f"{where}.{name}",
                                 "must lie outside the changed set")
        vertices[name] = (ix, iy)
    start, stage, target = vertices["start"], vertices["stage"], vertices["target"]
    start_component = components[_index(width, height, *start)]
    target_component = components[_index(width, height, *target)]

    # --- obstacle region and pockets --------------------------------------
    region_indices: frozenset[int] = frozenset()
    regions = ()
    pocket_vertices = pockets_reachable = None
    if movement.cls == "obstacle":
        from eaw_formats.ted_format import parse as _parse
        hgrid = ted_terrain.read_height_grid(_parse(pristine_bytes))
        regions = _subject_regions(run, subject, natural=natural)
        samples = set()
        for region in regions:
            samples |= region_samples(hgrid, region)
        region_indices = frozenset(
            ted_passability.transpose_index(width, height, h) for h in samples)
        pockets = [p for p in region_indices if promoted_codes[p] != subject]
        pocket_vertices = len(pockets)
        pockets_reachable = sum(1 for p in pockets if components[p] == start_component)

    # --- balls -------------------------------------------------------------
    for vertex in _ball(start, tolerances.start, width, height):
        p = _index(width, height, *vertex)
        if promoted_codes[p] in blocked or p in region_indices:
            continue                       # design section 4 excludes both
        if p in changed or components[p] != start_component:
            raise evidence_error(
                "movement-start-ball", where,
                f"vertex {vertex} in the start ball is changed or outside the "
                "start's promoted component")
    for vertex in _ball(stage, tolerances.arrival, width, height):
        p = _index(width, height, *vertex)
        if (promoted_codes[p] in blocked or pristine_codes[p] in blocked
                or p in changed or components[p] != start_component):
            raise evidence_error("movement-stage-ball", where,
                                 f"vertex {vertex} violates the stage ball rule")
    for vertex in _ball(target, tolerances.arrival, width, height):
        p = _index(width, height, *vertex)
        if (promoted_codes[p] in blocked or pristine_codes[p] in blocked
                or p in changed):
            raise evidence_error("movement-target-ball", where,
                                 f"vertex {vertex} violates the target ball rule")
        if movement.cls == "obstacle":
            if components[p] != start_component:
                raise evidence_error("movement-target-ball", where,
                                     f"vertex {vertex} is outside the start's component")
        elif components[p] == start_component or components[p] != target_component:
            raise evidence_error("movement-target-ball", where,
                                 f"vertex {vertex} is not exclusively in the target's "
                                 "component")

    # --- stage distance and separation -------------------------------------
    if _distance(start, stage) < (tolerances.start + tolerances.arrival
                                  + tolerances.min_travel):
        raise evidence_error(
            "movement-stage-near", where,
            "dist(start, stage) must be at least start + arrival + min_travel")
    separates_pristine = separates(pristine_codes, width, height, stage, target,
                                   blocked=blocked)
    separates_promoted = separates(promoted_codes, width, height, stage, target,
                                   blocked=blocked)
    separates_8_promoted = separates_8(promoted_codes, width, height, stage, target,
                                       blocked=blocked)
    for plane, label in ((pristine_codes, "control"), (promoted_codes, "barrier")):
        if separates(plane, width, height, start, stage, blocked=blocked):
            raise evidence_error("movement-stage-unreachable", where,
                                 f"the stage is not in the start's {label}-plane component")

    # --- the walk -----------------------------------------------------------
    walk = line_walk(stage, target)
    walk_indices = [_index(width, height, *vertex) for vertex in walk]
    for p, vertex in zip(walk_indices, walk):
        if pristine_codes[p] in blocked:
            # renamed from movement-pristine-blocked (natural-water
            # verification criteria): the walk must be unblocked on
            # the plane WITHOUT the subject, whichever artifact carries it.
            raise evidence_error(
                "movement-control-blocked", where,
                f"walk vertex {vertex} is blocked for the locomotor on the control "
                f"plane (code 0x{pristine_codes[p]:X})")
    walk_pristine_codes = _code_histogram(pristine_codes, walk_indices)
    line_run, max_run, authored_line_run = walk_counts(promoted_codes, authored,
                                                       walk_indices, subject=subject)
    core_run = None
    if movement.cls == "obstacle":
        core_run = _longest_run(core[p] >= tolerances.crossing_margin
                                for p in walk_indices)
    straight = _distance(stage, target)
    n = max(len(walk) - 1, 1)
    step = straight / n
    approach_units = None
    if movement.cls == "barrier":
        first = next((i for i, p in enumerate(walk_indices)
                      if promoted_codes[p] == subject), None)
        if first is None or first == 0:
            raise evidence_error("movement-class-mismatch", where,
                                 "a barrier walk must cross the promoted subject after "
                                 "the stage")
        approach_units = round(straight - _distance(walk[first - 1], target))

    # --- pinned walk-count equalities (design section 4, Line walk bullet) --
    for name, computed in (("expected_line_run", line_run),
                           ("expected_max_run", max_run),
                           ("expected_authored_line_run", authored_line_run),
                           ("expected_core_run", core_run),
                           ("expected_approach_units", approach_units)):
        if getattr(movement, name) != computed:
            raise evidence_error(
                "movement-geometry-mismatch", f"{where}.{name}",
                f"pinned {getattr(movement, name)!r}, recomputed {computed!r}")

    # --- class agreement ----------------------------------------------------
    if movement.cls == "barrier":
        if not (separates_promoted and separates_8_promoted and not separates_pristine):
            if separates_promoted and not separates_8_promoted:
                raise evidence_error(
                    "movement-barrier-diagonal-gap", where,
                    "the promoted band separates on 4 neighbours but not on 8")
            raise evidence_error("movement-class-mismatch", where,
                                 "a barrier row must separate on the promoted plane only")
        if max_run < 2 * ceiling + 2 or max_run * step <= tolerances.max_sample_step:
            raise evidence_error(
                "movement-barrier-thin", where,
                f"coverage: max_run {max_run} must be at least {2 * ceiling + 2} and its "
                f"footprint {max_run * step:.1f} must exceed max_sample_step "
                f"{tolerances.max_sample_step}")
        authored_walk = [p for p in walk_indices if p in authored]
        if not authored_walk or max(core[p] for p in authored_walk) < ceiling + 1:
            raise evidence_error(
                "movement-barrier-thin", where,
                f"depth: the maximum core depth over the authored run must be at "
                f"least {ceiling + 1}")
    else:
        if separates_promoted or separates_pristine:
            raise evidence_error("movement-class-mismatch", where,
                                 "an obstacle row must separate on neither plane")
        if authored_line_run < LINE_RUN_MIN or core_run < 2 * tolerances.crossing_run:
            raise evidence_error(
                "movement-obstacle-core", where,
                f"authored_line_run {authored_line_run} must be at least "
                f"{LINE_RUN_MIN} and core_run {core_run} at least "
                f"{2 * tolerances.crossing_run}")
        core_units = core_run * step
        if math.floor(core_units / tolerances.max_sample_step) < \
                tolerances.core_witnesses_min + 1:
            raise evidence_error(
                "movement-sample-step", where,
                f"core_units {core_units:.1f} guarantees fewer than "
                f"{tolerances.core_witnesses_min + 1} witnesses at max_sample_step "
                f"{tolerances.max_sample_step}")
        sag = max((chord_sag(getattr(region, "radius", None),
                             tolerances.max_sample_step) for region in regions),
                  default=0.0)
        if sag + envelope > tolerances.crossing_margin - 0.5:
            raise evidence_error(
                "movement-sample-step", where,
                f"chord sag {sag:.2f} + envelope {envelope:.2f} exceeds "
                f"crossing_margin - 0.5 = {tolerances.crossing_margin - 0.5}")

    # --- confound (barrier precheck half) -----------------------------------
    corridor_pristine_codes = None
    if movement.cls == "barrier":
        away = authored_distance(authored, width, height)
        radius = ceiling + 2
        first_authored = next(i for i, p in enumerate(walk_indices) if p in authored)
        approach_side = [walk[i] for i in range(first_authored + 1)
                         if away[walk_indices[i]] <= radius]
        corridor = set()
        for vertex in approach_side:
            for ix in range(vertex[0] - radius, vertex[0] + radius + 1):
                for iy in range(vertex[1] - radius, vertex[1] + radius + 1):
                    if _inside(width, height, ix, iy):
                        corridor.add(_index(width, height, ix, iy))
        corridor_pristine_codes = _code_histogram(pristine_codes, sorted(corridor))
        if any(pristine_codes[p] not in passable for p in corridor):
            raise evidence_error(
                "movement-barrier-confound", where,
                f"the approach corridor holds pristine codes the locomotor was not "
                f"measured to cross: {corridor_pristine_codes}")
        if clear[_index(width, height, *target)] < (
                tolerances.crossing_margin + math.ceil(tolerances.arrival / _UNIT)):
            raise evidence_error(
                "movement-target-clearance", where,
                "the barrier target's clearance must admit a FAIL-eligible arrival")

    # --- shortest paths, deviations and deadlines ---------------------------
    stage_path = shortest_path(promoted_codes, width, height, start, stage,
                               blocked=blocked)
    detour_plane = promoted_codes if movement.cls == "obstacle" else pristine_codes
    detour_path = shortest_path(detour_plane, width, height, stage, target,
                                blocked=blocked)
    control_path = shortest_path(pristine_codes, width, height, stage, target,
                                 blocked=blocked)
    if stage_path is None or detour_path is None or control_path is None:
        raise evidence_error("movement-path-unreachable", where,
                             "a pinned shortest path does not exist")
    stage_units = round(stage_path.length_units)
    detour_units = round(detour_path.length_units)
    control_max_dev = promoted_max_dev = None
    if movement.cls == "obstacle":
        # M57: detour_plane IS promoted_codes on an obstacle row, so this is
        # the exact same Dijkstra call as detour_path above (same plane,
        # same stage/target, same blocked set); shortest_path is pure, so
        # reusing the already-computed result is behaviour-preserving (see
        # test_shortest_path_is_pure_so_the_obstacle_detour_dedup_is_safe).
        # detour_path is already known non-None by the check above.
        promoted_path = detour_path
        control_max_dev = _deviation(control_path.vertices, stage, target)
        promoted_max_dev = _deviation(promoted_path.vertices, stage, target)
        if control_max_dev > tolerances.detour_max_control:
            raise evidence_error(
                "movement-control-crooked", where,
                f"the control-plane path deviates {control_max_dev:.1f} units, above "
                f"detour_max_control {tolerances.detour_max_control}")
        if promoted_max_dev < tolerances.detour_min + tolerances.arrival:
            raise evidence_error(
                "movement-detour-small", where,
                f"the barrier-plane path deviates only {promoted_max_dev:.1f} units, below "
                f"detour_min + arrival {tolerances.detour_min + tolerances.arrival}")

    # --- pinned path-length equalities and deadlines ------------------------
    for name, computed in (("expected_stage_units", stage_units),
                           ("expected_detour_units", detour_units)):
        if getattr(movement, name) != computed:
            raise evidence_error(
                "movement-geometry-mismatch", f"{where}.{name}",
                f"pinned {getattr(movement, name)!r}, recomputed {computed!r}")
    if movement.stage_deadline_s < stage_units / SPEED_FLOOR + DEADLINE_SLACK_S:
        raise evidence_error(
            "movement-deadline-short", f"{where}.stage_deadline_s",
            f"must be at least {stage_units / SPEED_FLOOR + DEADLINE_SLACK_S:.1f} s")
    if movement.deadline_s < detour_units / SPEED_FLOOR + DEADLINE_SLACK_S:
        raise evidence_error(
            "movement-deadline-short", f"{where}.deadline_s",
            f"must be at least {detour_units / SPEED_FLOOR + DEADLINE_SLACK_S:.1f} s")

    sizes: dict[int, int] = {}
    for label in components:
        if label is not None:
            sizes[label] = sizes.get(label, 0) + 1
    precheck = MovementPrecheck(
        run_id=run.run_id, cls=movement.cls, start_vertex=start, stage_vertex=stage,
        target_vertex=target, separates_pristine=separates_pristine,
        separates_promoted=separates_promoted,
        separates_8_promoted=separates_8_promoted, line_run=line_run,
        max_run=max_run, authored_line_run=authored_line_run, core_run=core_run,
        approach_units=approach_units, walk_pristine_codes=walk_pristine_codes,
        corridor_pristine_codes=corridor_pristine_codes, stage_units=stage_units,
        detour_units=detour_units, control_max_dev=control_max_dev,
        promoted_max_dev=promoted_max_dev, pocket_vertices=pocket_vertices,
        pockets_reachable=pockets_reachable,
        start_component_size=sizes[start_component],
        target_component_size=(sizes[target_component]
                               if movement.cls == "barrier" else None),
        playable=(playable.ix_min, playable.ix_max, playable.iy_min, playable.iy_max),
        envelope_vertices=envelope)
    return precheck, fields


def _longest_run(flags) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def walk_counts(promoted_codes, authored, walk_indices, *,
                subject: int) -> tuple[int, int, int]:
    """The SUBJECT counts of design section 4 over a walk, generalised by the
    scope extension (5.2): `line_run` (walk vertices whose promoted code is
    `subject`), `max_run` (the longest consecutive such run) and
    `authored_line_run` (walk vertices in the authored set). Counts the
    subject and nothing else -- the locomotor's blocked set never enters
    these."""
    walk_indices = list(walk_indices)
    line_run = sum(1 for p in walk_indices if promoted_codes[p] == subject)
    max_run = _longest_run(promoted_codes[p] == subject for p in walk_indices)
    authored_line_run = sum(1 for p in walk_indices if p in authored)
    return line_run, max_run, authored_line_run


def _plane_codes(map_bytes: bytes, where: str) -> tuple[int, ...]:
    try:
        ted = parse(map_bytes)
        hgrid = ted_terrain.read_height_grid(ted)
        return ted_passability.read_passability_grid(ted, hgrid).codes
    except (TedParseError, TerrainRefusal, PopulateRefusal) as exc:
        raise evidence_error("movement-map-kind", where,
                             f"could not read the passability plane: {exc}") from exc


def pinned_paths(precheck: MovementPrecheck, fields: MovementFields):
    """The paths whose every vertex movement-endpoint-hidden checks: the
    promoted stage leg, the pristine control leg, and on obstacle rows the
    promoted detour (design section 5)."""
    args = (fields.width, fields.height)
    blocked = fields.blocked
    paths = [shortest_path(fields.barrier_codes, *args,
                           precheck.start_vertex, precheck.stage_vertex, blocked=blocked),
             shortest_path(fields.control_codes, *args,
                           precheck.stage_vertex, precheck.target_vertex, blocked=blocked)]
    if precheck.cls == "obstacle":
        paths.append(shortest_path(fields.barrier_codes, *args,
                                   precheck.stage_vertex, precheck.target_vertex,
                                   blocked=blocked))
    if any(path is None for path in paths):
        raise evidence_error("movement-path-unreachable", precheck.run_id,
                             "a pinned path does not exist")
    return tuple(paths)


# ---- the minimap affine fit (design section 5) -----------------------------

_MAX_SURVIVING_BLOBS = 12
_AREA_TOLERANCE = 0.40
_ASPECT_TOLERANCE = 0.30
_MATCH_RADIUS_FACTOR = 3.0
_ANISOTROPY_RANGE = (0.9, 1.1)
_AMBIGUITY_FACTOR = 2.0


@dataclass(frozen=True)
class Bbox:
    left: int
    top: int
    right: int
    bottom: int


@dataclass(frozen=True)
class Blob:
    px: float
    py: float
    pixels: int
    bbox: Bbox


@dataclass(frozen=True)
class CalibrationFit:
    sx: float
    x0: float
    sy: float
    y0: float
    matched: int
    rms_px: float
    assignment: tuple[tuple[int, int], ...]


def to_pixel(fit, ix: float, iy: float) -> tuple[float, float]:
    """Vertex -> screen pixel. `fit` is any object carrying sx, x0, sy, y0: a
    NominalFit (design section 5's margin rules) or a CalibrationFit (the
    driver's order pixels and every verdict readout)."""
    return fit.sx * ix + fit.x0, fit.sy * iy + fit.y0


def to_vertex(fit, px: float, py: float) -> tuple[float, float]:
    """Screen pixel -> FRACTIONAL vertex coordinates."""
    return (px - fit.x0) / fit.sx, (py - fit.y0) / fit.sy


def _least_squares(pairs) -> tuple[float, float] | None:
    """Separable 1-D least squares: slope and intercept of value on index."""
    n = len(pairs)
    if n == 0:
        return None
    mean_i = sum(i for i, _ in pairs) / n
    mean_v = sum(v for _, v in pairs) / n
    numerator = sum((i - mean_i) * (v - mean_v) for i, v in pairs)
    denominator = sum((i - mean_i) ** 2 for i, _ in pairs)
    if abs(denominator) < 1e-12:
        return None
    slope = numerator / denominator
    return slope, mean_v - slope * mean_i


def _filter_blobs(calibration: Calibration, blobs) -> list[tuple[int, Blob]]:
    fit = calibration.nominal_fit
    area = (2 * calibration.half + 1) ** 2 * abs(fit.sx * fit.sy)
    aspect = abs(fit.sx / fit.sy)
    kept = []
    for index, blob in enumerate(blobs):
        if abs(blob.pixels - area) > _AREA_TOLERANCE * area:
            continue
        wide = blob.bbox.right - blob.bbox.left + 1
        tall = blob.bbox.bottom - blob.bbox.top + 1
        if tall <= 0 or abs(wide / tall - aspect) > _ASPECT_TOLERANCE * aspect:
            continue
        kept.append((index, blob))
    return kept


def _score_hypothesis(calibration, kept, sx, x0, sy, y0):
    """Greedy match of each mark to the nearest unmatched blob within
    3 * residual_tolerance_px, then a separable refit over the matched set."""
    radius = _MATCH_RADIUS_FACTOR * calibration.residual_tolerance_px
    taken = set()
    assignment = []
    for mark_index, (ix, iy) in enumerate(calibration.marks):
        px, py = sx * ix + x0, sy * iy + y0
        best = None
        for slot, (_original, blob) in enumerate(kept):
            if slot in taken:
                continue
            distance = math.hypot(blob.px - px, blob.py - py)
            if distance <= radius and (best is None or distance < best[0]):
                best = (distance, slot)
        if best is not None:
            taken.add(best[1])
            assignment.append((mark_index, best[1]))
    if len(assignment) < 2:
        return None
    fit_x = _least_squares([(calibration.marks[m][0], kept[s][1].px)
                            for m, s in assignment])
    fit_y = _least_squares([(calibration.marks[m][1], kept[s][1].py)
                            for m, s in assignment])
    if fit_x is None or fit_y is None:
        return None
    total = 0.0
    for mark_index, slot in assignment:
        ix, iy = calibration.marks[mark_index]
        blob = kept[slot][1]
        total += (fit_x[0] * ix + fit_x[1] - blob.px) ** 2
        total += (fit_y[0] * iy + fit_y[1] - blob.py) ** 2
    rms = math.sqrt(total / (2 * len(assignment)))
    return {"matched": len(assignment), "rms": rms,
            "sx": fit_x[0], "x0": fit_x[1], "sy": fit_y[0], "y0": fit_y[1],
            "keys": tuple(sorted((m, kept[s][0]) for m, s in assignment))}


def fit_calibration(calibration: Calibration, blobs) -> CalibrationFit:
    """Blob filter, hypothesise-and-verify over ordered pairs, then the ordered
    refusals of design section 5 step 3 -- one class per condition."""
    where = f"calibration[{calibration.pristine_sha256[:12]}]"
    kept = _filter_blobs(calibration, blobs)
    if len(kept) > _MAX_SURVIVING_BLOBS:
        raise evidence_error(
            "calibration-blob-count", where,
            f"{len(kept)} blobs survived the area/aspect filter, above "
            f"{_MAX_SURVIVING_BLOBS}")
    marks = calibration.marks
    candidates = []
    for a in range(len(marks)):
        for b in range(len(marks)):
            if a == b:
                continue
            dix = marks[b][0] - marks[a][0]
            diy = marks[b][1] - marks[a][1]
            if dix == 0 or diy == 0:
                continue            # degenerate ordered pair: SKIP, never raise
            for i in range(len(kept)):
                for j in range(len(kept)):
                    if i == j:
                        continue
                    sx = (kept[j][1].px - kept[i][1].px) / dix
                    sy = (kept[j][1].py - kept[i][1].py) / diy
                    if sx == 0 or sy == 0:
                        continue
                    x0 = kept[i][1].px - sx * marks[a][0]
                    y0 = kept[i][1].py - sy * marks[a][1]
                    scored = _score_hypothesis(calibration, kept, sx, x0, sy, y0)
                    if scored is not None:
                        candidates.append(scored)
    if not candidates:
        raise evidence_error("calibration-unmatched", where,
                             "no hypothesis matched two or more marks")
    candidates.sort(key=lambda c: (-c["matched"], c["rms"]))
    best = candidates[0]
    if best["matched"] < _MARK_MIN:
        raise evidence_error(
            "calibration-unmatched", where,
            f"only {best['matched']} marks matched a blob; at least {_MARK_MIN} "
            "are required")
    if best["rms"] > calibration.residual_tolerance_px:
        raise evidence_error(
            "calibration-residual", where,
            f"RMS {best['rms']:.3f} px exceeds residual_tolerance_px "
            f"{calibration.residual_tolerance_px}")
    if best["sx"] <= 0 or best["sy"] >= 0:
        raise evidence_error(
            "calibration-orientation", where,
            "the fit must have sx > 0 and sy < 0; the y flip is a fact of this "
            "instrument and a fit without it means the marks were mis-assigned")
    ratio = abs(best["sx"]) / abs(best["sy"])
    if not _ANISOTROPY_RANGE[0] <= ratio <= _ANISOTROPY_RANGE[1]:
        raise evidence_error(
            "calibration-anisotropy", where,
            f"|sx|/|sy| = {ratio:.3f} is outside {list(_ANISOTROPY_RANGE)}")
    nominal = calibration.nominal_fit
    for label, fitted, expected in (("sx", best["sx"], nominal.sx),
                                    ("|sy|", abs(best["sy"]), abs(nominal.sy))):
        if abs(fitted - expected) > SCALE_DRIFT_MAX * abs(expected):
            raise evidence_error(
                "calibration-scale-drift", where,
                f"fitted {label} {fitted:.4f} differs from nominal {expected:.4f} by "
                f"more than {SCALE_DRIFT_MAX:.1%}; every margin in this spec was "
                "computed for the nominal scale")
    for other in candidates[1:]:
        if (other["keys"] != best["keys"] and other["matched"] == best["matched"]
                and other["rms"] <= _AMBIGUITY_FACTOR * calibration.residual_tolerance_px):
            raise evidence_error(
                "calibration-ambiguous", where,
                "a different mark-to-blob assignment fits comparably well; the "
                "authoring remedy is an asymmetric pattern")
    return CalibrationFit(sx=best["sx"], x0=best["x0"], sy=best["sy"], y0=best["y0"],
                          matched=best["matched"], rms_px=best["rms"],
                          assignment=best["keys"])


def _inset(px: float, py: float, rect: Bbox) -> float:
    """The smallest distance from (px, py) to any edge of `rect`."""
    return min(px - rect.left, rect.right - px, py - rect.top, rect.bottom - py)


def _marks_hidden_checks(half: int, marks, fit, visible_rect: Bbox, where: str) -> None:
    """Every mark's nominal pixel must lie at least half * max(|sx|, |sy|) + 8
    px inside every visible_rect edge (`calibration-mark-hidden`). Shared by
    the captures-time rule and a /4 entry's parse-time pinned-rect rule."""
    axis = max(abs(fit.sx), abs(fit.sy))
    required = half * axis + 8
    for ix, iy in marks:
        px, py = to_pixel(fit, ix, iy)
        if _inset(px, py, visible_rect) < required:
            raise evidence_error(
                "calibration-mark-hidden", where,
                f"mark ({ix}, {iy}) at ({px:.1f}, {py:.1f}) is less than "
                f"{required:.1f} px inside the visible rect")


def _rect_tuple(rect: Bbox) -> tuple[int, int, int, int]:
    return (rect.left, rect.top, rect.right, rect.bottom)


def calibration_hidden_checks(calibration: Calibration, screen, visible_rect: Bbox,
                              where: str) -> None:
    """The captures-time calibration rules of design section 5: the captures
    document's screen must equal the entry's (nominal_fit is a session-class
    constant and this binds it to the session); when the entry pins a
    `visible_rect` (/4, verification criteria) the captures rect must
    equal it (`calibration-visible-rect-mismatch`); and every mark's nominal
    pixel must lie at least half * max(|sx|, |sy|) + 8 px inside every
    visible_rect edge."""
    if tuple(screen) != tuple(calibration.screen):
        raise evidence_error(
            "calibration-screen-mismatch", where,
            f"captures screen {tuple(screen)} differs from the calibration's "
            f"{tuple(calibration.screen)}")
    if calibration.visible_rect is not None and visible_rect != calibration.visible_rect:
        raise evidence_error(
            "calibration-visible-rect-mismatch", where,
            f"captures visible_rect {_rect_tuple(visible_rect)} differs from the "
            f"calibration's pinned {_rect_tuple(calibration.visible_rect)}")
    _marks_hidden_checks(calibration.half, calibration.marks, calibration.nominal_fit,
                         visible_rect, where)


def endpoint_hidden_checks(movement: Movement, precheck: MovementPrecheck,
                           fields: MovementFields, calibration: Calibration,
                           visible_rect: Bbox, where: str) -> None:
    """movement-endpoint-hidden (design section 5): every stage and target at
    least hidden_margin_px + arrival * max(|sx|, |sy|) / 20 px inside every
    edge, every start at least hidden_margin_px + start * max / 20 (the first
    sample is read anywhere within the spawn tolerance), and every vertex of
    the pinned paths at least hidden_margin_px (a mid-detour sample in the
    hidden band would void the row)."""
    fit = calibration.nominal_fit
    axis = max(abs(fit.sx), abs(fit.sy))
    margin = calibration.hidden_margin_px
    checks = [
        (precheck.start_vertex, margin + movement.tolerances.start * axis / _UNIT, "start"),
        (precheck.stage_vertex, margin + movement.tolerances.arrival * axis / _UNIT, "stage"),
        (precheck.target_vertex, margin + movement.tolerances.arrival * axis / _UNIT,
         "target"),
    ]
    for vertex, required, label in checks:
        px, py = to_pixel(fit, *vertex)
        if _inset(px, py, visible_rect) < required:
            raise evidence_error(
                "movement-endpoint-hidden", f"{where}.{label}",
                f"{label} {vertex} at ({px:.1f}, {py:.1f}) is less than {required:.1f} px "
                "inside the visible rect")
    for path in pinned_paths(precheck, fields):
        for vertex in path.vertices:
            px, py = to_pixel(fit, *vertex)
            if _inset(px, py, visible_rect) < margin:
                raise evidence_error(
                    "movement-endpoint-hidden", f"{where}.path",
                    f"pinned path vertex {vertex} at ({px:.1f}, {py:.1f}) is less than "
                    f"{margin} px inside the visible rect")


def calibration_recompute(calibration: Calibration, pristine_bytes: bytes,
                          where: str, *, _marks_bytes_for_test: bytes | None = None) -> str:
    """The recompute-time calibration rules (design section 5): mark squares
    inside the playable rect inset by half + 1, each at least 70% pristine
    non-0x100, the marks-map playable rect equal to the pristine one, and
    marks_artifact_sha256 equal to the recomputed digest. Returns that digest.
    `_marks_bytes_for_test` substitutes the artifact for the drift tripwire and
    is never passed by production code."""
    playable = read_playable_rect(pristine_bytes, where)
    codes = _plane_codes(pristine_bytes, where)
    ted = parse(pristine_bytes)
    hgrid = ted_terrain.read_height_grid(ted)
    width, height = hgrid.width, hgrid.height
    half = calibration.half
    inset = half + 1
    for mark_ix, mark_iy in calibration.marks:
        if not (playable.ix_min + inset <= mark_ix <= playable.ix_max - inset
                and playable.iy_min + inset <= mark_iy <= playable.iy_max - inset):
            raise evidence_error(
                "calibration-marks", where,
                f"mark ({mark_ix}, {mark_iy}) square is not inside the playable "
                f"rect inset by {inset}")
        square = [(ix, iy) for ix in range(mark_ix - half, mark_ix + half + 1)
                  for iy in range(mark_iy - half, mark_iy + half + 1)]
        visible = sum(1 for ix, iy in square
                      if codes[_index(width, height, ix, iy)] != _IMPASSABLE)
        if visible < _MARK_VISIBLE_FRACTION * len(square):
            raise evidence_error(
                "calibration-mark-invisible", where,
                f"mark ({mark_ix}, {mark_iy}) is only {visible}/{len(square)} pristine "
                f"non-0x100; too few pixels would darken for the blob filter")
    marks_bytes = (_marks_bytes_for_test if _marks_bytes_for_test is not None
                   else marks_artifact(pristine_bytes, calibration))
    marks_playable = read_playable_rect(marks_bytes, f"{where}.marks_artifact")
    if marks_playable != playable:
        raise evidence_error(
            "movement-playable-drift", where,
            f"the marks map's playable rect {marks_playable} differs from the "
            f"pristine {playable}")
    digest = hashlib.sha256(marks_bytes).hexdigest()
    if digest != calibration.marks_artifact_sha256:
        raise evidence_error(
            "calibration-artifact-mismatch", f"{where}.marks_artifact_sha256",
            f"pinned {calibration.marks_artifact_sha256}, recomputed {digest}")
    return digest


# ---- the captures document (design section 7) ------------------------------

PARK_PIXEL_INSET_PX = 32
_CADENCE_RANGE = (0.5, 1.5)
_CAPTURES_KEYS = frozenset({"schema", "game", "screen", "visible_rect", "park_pixel",
                            "calibrations", "rows"})
_CAPTURES_CALIBRATION_KEYS = frozenset({
    "pristine_sha256", "baseline_slot_sha256", "marks_slot_sha256",
    "baseline_capture_sha256", "marks_capture_sha256", "elapsed_s",
    "baseline_window_rect", "marks_window_rect", "mark_blobs"})
_BLOB_KEYS = frozenset({"px", "py", "pixels", "bbox"})
_RECT_KEYS = frozenset({"left", "top", "right", "bottom"})
_PIXEL_KEYS = frozenset({"px", "py"})
_CAPTURES_ROW_KEYS = frozenset({"run_id", "owner_confirmed", "owner_note",
                                "promoted", "control"})
_LOAD_KEYS = frozenset({"slot_sha256", "window_rect", "squad_lost", "unit",
                        "captures_sha256", "legs"})
_LEG_KEYS = frozenset({"stage", "test"})
_SAMPLE_KEYS = frozenset({"t_s", "px", "py", "pixels", "blob_count", "bbox",
                          "hostile_pixels", "hostile_nearest_px"})


@dataclass(frozen=True)
class Sample:
    t_s: float
    px: float
    py: float
    pixels: int
    blob_count: int
    bbox: Bbox
    hostile_pixels: int
    hostile_nearest_px: float | None


@dataclass(frozen=True)
class Load:
    slot_sha256: str
    window_rect: Bbox
    squad_lost: bool
    unit: Unit
    captures_sha256: tuple[str, ...]
    stage: tuple[Sample, ...]
    test: tuple[Sample, ...]
    visible_rect: Bbox
    deadline_s: int
    stage_deadline_s: int
    sample_interval_s: int


@dataclass(frozen=True)
class CapturesCalibration:
    pristine_sha256: str
    baseline_slot_sha256: str
    marks_slot_sha256: str
    baseline_capture_sha256: str
    marks_capture_sha256: str
    elapsed_s: float
    baseline_window_rect: Bbox
    marks_window_rect: Bbox
    mark_blobs: tuple[Blob, ...]


@dataclass(frozen=True)
class CapturesRow:
    run_id: str
    owner_confirmed: bool
    owner_note: str
    promoted: Load
    control: Load


@dataclass(frozen=True)
class Captures:
    schema: str
    game: object
    screen: tuple[int, int]
    visible_rect: Bbox
    park_pixel: tuple[int, int]
    calibrations: tuple[CapturesCalibration, ...]
    rows: tuple[CapturesRow, ...]


def _captures_error(where: str, message: str):
    return evidence_error("captures-schema", where, message)


def _captures_object(value, keys, where) -> dict:
    if not isinstance(value, dict):
        raise _captures_error(where, "must be an object")
    if set(value) != keys:
        raise _captures_error(where, f"must contain exactly {sorted(keys)!r}")
    return value


def _captures_rect(value, where) -> Bbox:
    doc = _captures_object(value, _RECT_KEYS, where)
    edges = {}
    for key in ("left", "top", "right", "bottom"):
        edge = doc[key]
        if isinstance(edge, bool) or not isinstance(edge, int):
            raise _captures_error(f"{where}.{key}", "must be an integer")
        edges[key] = edge
    if edges["left"] >= edges["right"] or edges["top"] >= edges["bottom"]:
        raise _captures_error(where, "must enclose a positive area")
    return Bbox(**edges)


def _captures_number(value, where) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _captures_error(where, "must be a finite number")
    if isinstance(value, float) and not math.isfinite(value):
        raise _captures_error(where, "must be a finite number")
    return float(value)


def _captures_int(value, where, *, minimum=0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _captures_error(where, f"must be an integer at least {minimum}")
    return value


def _captures_blob(value, where) -> Blob:
    doc = _captures_object(value, _BLOB_KEYS, where)
    return Blob(px=_captures_number(doc["px"], f"{where}.px"),
                py=_captures_number(doc["py"], f"{where}.py"),
                pixels=_captures_int(doc["pixels"], f"{where}.pixels"),
                bbox=_captures_rect(doc["bbox"], f"{where}.bbox"))


def _captures_sample(value, where, screen) -> Sample:
    doc = _captures_object(value, _SAMPLE_KEYS, where)
    hostile = doc["hostile_nearest_px"]
    px = _captures_number(doc["px"], f"{where}.px")
    py = _captures_number(doc["py"], f"{where}.py")
    if not (0 <= px <= screen[0] and 0 <= py <= screen[1]):
        raise _captures_error(where, "blip centroid must lie inside the screen")
    return Sample(
        t_s=_captures_number(doc["t_s"], f"{where}.t_s"),
        px=px,
        py=py,
        pixels=_captures_int(doc["pixels"], f"{where}.pixels"),
        blob_count=_captures_int(doc["blob_count"], f"{where}.blob_count"),
        bbox=_captures_rect(doc["bbox"], f"{where}.bbox"),
        hostile_pixels=_captures_int(doc["hostile_pixels"], f"{where}.hostile_pixels"),
        hostile_nearest_px=(None if hostile is None
                            else _captures_number(hostile, f"{where}.hostile_nearest_px")))


def _rect_drift(a: Bbox, b: Bbox) -> int:
    return max(abs(a.left - b.left), abs(a.top - b.top),
               abs(a.right - b.right), abs(a.bottom - b.bottom))


def _inside_rect(px, py, rect: Bbox) -> bool:
    return rect.left <= px <= rect.right and rect.top <= py <= rect.bottom


def parse_captures(doc, manifest, precheck_by_run, fields_by_run,
                   marks_sha_by_pristine) -> Captures:
    """Every captures refusal of design section 7, all BEFORE any verdict.
    Twelve classes: captures-schema, -game-mismatch, -slot-mismatch,
    -visible-rect, -track-order, -track-cadence, -panel-drift, -unit-mismatch,
    -rows, plus the three section 5 classes invoked here."""
    root = _captures_object(doc, _CAPTURES_KEYS, "captures")
    if root["schema"] != CAPTURES_SCHEMA:
        raise _captures_error("captures.schema", f"must be {CAPTURES_SCHEMA}")
    if not manifest.movement_enabled:
        raise evidence_error("captures-rows", "captures",
                             "a captures document requires a /2 manifest")
    screen_doc = _captures_object(root["screen"], _SCREEN_KEYS, "captures.screen")
    screen = (_captures_int(screen_doc["width"], "captures.screen.width", minimum=1),
              _captures_int(screen_doc["height"], "captures.screen.height", minimum=1))
    visible_rect = _captures_rect(root["visible_rect"], "captures.visible_rect")
    park_doc = _captures_object(root["park_pixel"], _PIXEL_KEYS, "captures.park_pixel")
    park = (_captures_int(park_doc["px"], "captures.park_pixel.px"),
            _captures_int(park_doc["py"], "captures.park_pixel.py"))

    game_doc = root["game"]
    manifest_game = manifest.game
    expected_game = {
        "foc_executable_path": manifest_game.foc_executable_path,
        "foc_executable_sha256": manifest_game.foc_executable_sha256,
        "product_or_build_version": manifest_game.product_or_build_version,
        "launch_arguments": list(manifest_game.launch_arguments),
        "mod_root": manifest_game.mod_root,
        "map_installation_path": manifest_game.map_installation_path,
        "scenario_or_menu_identity": manifest_game.scenario_or_menu_identity,
    }
    if not isinstance(game_doc, dict) or set(game_doc) != set(expected_game):
        raise _captures_error("captures.game", "must mirror the manifest's game block")
    for key, expected in expected_game.items():
        if isinstance(expected, list):
            value = game_doc[key]
            if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
                raise _captures_error(f"captures.game.{key}",
                                     "must be an array of strings")
            actual = list(value)
        else:
            actual = game_doc[key]
        if actual != expected:
            raise evidence_error("captures-game-mismatch", f"captures.game.{key}",
                                 f"{actual!r} differs from the manifest's {expected!r}")

    if not (0 <= visible_rect.left and visible_rect.right <= screen[0]
            and 0 <= visible_rect.top and visible_rect.bottom <= screen[1]):
        raise evidence_error("captures-visible-rect", "captures.visible_rect",
                             "must lie inside the screen")
    if _inside_rect(park[0], park[1], visible_rect):
        raise evidence_error("captures-visible-rect", "captures.park_pixel",
                             "must lie OUTSIDE the visible rect")
    if min(park[0], park[1], screen[0] - park[0],
           screen[1] - park[1]) < PARK_PIXEL_INSET_PX:
        raise evidence_error(
            "captures-visible-rect", "captures.park_pixel",
            f"must be at least {PARK_PIXEL_INSET_PX} px inside every screen edge "
            "(FoC edge-scrolls when the pointer nears its viewport edge)")

    runs_by_id = {run.run_id: run for run in manifest.runs}
    rows_doc = root["rows"]
    if not isinstance(rows_doc, list):
        raise _captures_error("captures.rows", "must be an array")
    if [r.get("run_id") if isinstance(r, dict) else None for r in rows_doc] != \
            [run.run_id for run in manifest.runs]:
        raise evidence_error("captures-rows", "captures.rows",
                             "rows must be the manifest's runs, in order")

    calibration_by_sha = {c.pristine_sha256: c for c in manifest.calibrations}
    calibrations_doc = root["calibrations"]
    if not isinstance(calibrations_doc, list) or \
            [c.get("pristine_sha256") if isinstance(c, dict) else None
             for c in calibrations_doc] != [c.pristine_sha256
                                            for c in manifest.calibrations]:
        raise evidence_error("captures-rows", "captures.calibrations",
                             "calibrations must be the manifest's, in order")
    calibrations = []
    marks_rect_by_sha = {}
    for index, entry in enumerate(calibrations_doc):
        where = f"captures.calibrations[{index}]"
        cd = _captures_object(entry, _CAPTURES_CALIBRATION_KEYS, where)
        sha = cd["pristine_sha256"]
        calibration = calibration_by_sha[sha]
        baseline_rect = _captures_rect(cd["baseline_window_rect"],
                                       f"{where}.baseline_window_rect")
        marks_rect = _captures_rect(cd["marks_window_rect"], f"{where}.marks_window_rect")
        if baseline_rect != marks_rect:
            raise evidence_error("captures-panel-drift", where,
                                 "the baseline and marks window rects differ")
        if cd["baseline_slot_sha256"] != sha:
            raise evidence_error("captures-slot-mismatch",
                                 f"{where}.baseline_slot_sha256",
                                 "must equal the run's pristine_sha256")
        if cd["marks_slot_sha256"] != marks_sha_by_pristine[sha]:
            raise evidence_error("captures-slot-mismatch", f"{where}.marks_slot_sha256",
                                 "must equal the recomputed marks_artifact_sha256")
        blobs_doc = cd["mark_blobs"]
        if not isinstance(blobs_doc, list) or not blobs_doc:
            raise _captures_error(f"{where}.mark_blobs", "must be a non-empty array")
        calibration_hidden_checks(calibration, screen, visible_rect, where)
        marks_rect_by_sha[sha] = marks_rect
        calibrations.append(CapturesCalibration(
            pristine_sha256=sha, baseline_slot_sha256=cd["baseline_slot_sha256"],
            marks_slot_sha256=cd["marks_slot_sha256"],
            baseline_capture_sha256=cd["baseline_capture_sha256"],
            marks_capture_sha256=cd["marks_capture_sha256"],
            elapsed_s=_captures_number(cd["elapsed_s"], f"{where}.elapsed_s"),
            baseline_window_rect=baseline_rect, marks_window_rect=marks_rect,
            mark_blobs=tuple(_captures_blob(b, f"{where}.mark_blobs[{i}]")
                             for i, b in enumerate(blobs_doc))))

    rows = []
    for index, row_doc in enumerate(rows_doc):
        where = f"captures.rows[{index}]"
        rd = _captures_object(row_doc, _CAPTURES_ROW_KEYS, where)
        run = runs_by_id[rd["run_id"]]
        movement = run.movement
        calibration = calibration_by_sha[run.pristine_sha256]
        if not isinstance(rd["owner_confirmed"], bool):
            raise _captures_error(f"{where}.owner_confirmed", "must be a boolean")
        if not isinstance(rd["owner_note"], str):
            raise _captures_error(f"{where}.owner_note", "must be a string")
        loads = {}
        for role, expected_slot in (
                ("promoted", run.expected_promoted_sha256),
                ("control", run.pristine_sha256)):
            lw = f"{where}.{role}"
            ld = _captures_object(rd[role], _LOAD_KEYS, lw)
            if ld["slot_sha256"] != expected_slot:
                slot_label = ("expected_promoted_sha256" if role == "promoted"
                             else "pristine_sha256")
                raise evidence_error(
                    "captures-slot-mismatch", f"{lw}.slot_sha256",
                    f"must equal the run's {slot_label}")
            window_rect = _captures_rect(ld["window_rect"], f"{lw}.window_rect")
            # ADAPTATION (task-5, arithmetic): the brief's own order (drift
            # before park-inset) contradicts its test_captures_visible_rect
            # case 4 -- shrinking a load's window_rect to {0,0,300,320}
            # drifts 100 px off the shared marks_window_rect (>DRIFT_PX) AND
            # leaves park_pixel (320, 160) outside the shrunk rect, and the
            # test pins the outcome to captures-visible-rect. Checking the
            # park/window geometry before the drift comparison resolves that
            # case while every captures-panel-drift case (drift alone, no
            # park violation) still reaches its check unchanged.
            if not _inside_rect(park[0], park[1], window_rect) or min(
                    park[0] - window_rect.left, window_rect.right - park[0],
                    park[1] - window_rect.top, window_rect.bottom - park[1]
            ) < PARK_PIXEL_INSET_PX:
                raise evidence_error(
                    "captures-visible-rect", f"{lw}.window_rect",
                    f"park_pixel must be at least {PARK_PIXEL_INSET_PX} px inside "
                    "every load window edge")
            if _rect_drift(window_rect, marks_rect_by_sha[run.pristine_sha256]) > DRIFT_PX:
                raise evidence_error(
                    "captures-panel-drift", f"{lw}.window_rect",
                    f"differs from the map's marks_window_rect by more than {DRIFT_PX} px")
            unit = _captures_object(ld["unit"], _UNIT_KEYS, f"{lw}.unit")
            if (unit["name"] != movement.unit.name
                    or unit["locomotor"] != movement.unit.locomotor):
                raise evidence_error("captures-unit-mismatch", f"{lw}.unit",
                                     "differs from the run's pinned movement.unit")
            if not isinstance(ld["squad_lost"], bool):
                raise _captures_error(f"{lw}.squad_lost", "must be a boolean")
            shas = ld["captures_sha256"]
            if not isinstance(shas, list) or not all(isinstance(s, str) for s in shas):
                raise _captures_error(f"{lw}.captures_sha256", "must be an array of strings")
            legs_doc = _captures_object(ld["legs"], _LEG_KEYS, f"{lw}.legs")
            legs = {}
            for leg in ("stage", "test"):
                samples_doc = legs_doc[leg]
                if not isinstance(samples_doc, list) or not samples_doc:
                    raise _captures_error(f"{lw}.legs.{leg}", "must be a non-empty array")
                samples = tuple(_captures_sample(s, f"{lw}.legs.{leg}[{i}]", screen)
                                for i, s in enumerate(samples_doc))
                if samples[0].t_s != 0.0:
                    raise evidence_error("captures-track-order", f"{lw}.legs.{leg}",
                                         "each leg restarts at t_s 0")
                for i in range(1, len(samples)):
                    delta = samples[i].t_s - samples[i - 1].t_s
                    if delta <= 0:
                        raise evidence_error("captures-track-order",
                                             f"{lw}.legs.{leg}[{i}]",
                                             "t_s must strictly increase within a leg")
                    if not (_CADENCE_RANGE[0] * movement.sample_interval_s <= delta
                            <= _CADENCE_RANGE[1] * movement.sample_interval_s):
                        raise evidence_error(
                            "captures-track-cadence", f"{lw}.legs.{leg}[{i}]",
                            f"delta {delta} s is outside "
                            f"{_CADENCE_RANGE} x sample_interval_s "
                            f"{movement.sample_interval_s}")
                legs[leg] = samples
            loads[role] = Load(
                slot_sha256=ld["slot_sha256"], window_rect=window_rect,
                squad_lost=ld["squad_lost"],
                unit=Unit(unit["name"], unit["locomotor"]),
                captures_sha256=tuple(shas), stage=legs["stage"], test=legs["test"],
                visible_rect=visible_rect, deadline_s=movement.deadline_s,
                stage_deadline_s=movement.stage_deadline_s,
                sample_interval_s=movement.sample_interval_s)
        endpoint_hidden_checks(movement, precheck_by_run[run.run_id],
                               fields_by_run[run.run_id], calibration,
                               visible_rect, where)
        rows.append(CapturesRow(run_id=run.run_id,
                                owner_confirmed=rd["owner_confirmed"],
                                owner_note=rd["owner_note"],
                                promoted=loads["promoted"], control=loads["control"]))
    return Captures(schema=CAPTURES_SCHEMA, game=manifest.game, screen=screen,
                    visible_rect=visible_rect, park_pixel=park,
                    calibrations=tuple(calibrations), rows=tuple(rows))


# ---- the per-row verdict (design section 6) --------------------------------

SKIP_ORDER = (
    "squad-lost", "contact-at-band", "barrier-confounded", "track-short",
    "readout-hidden", "track-gap", "track-truncated", "blip-split",
    "squad-shrunk", "start-mismatch", "stage-no-arrival", "test-leg-no-motion",
    "readout-ambiguous", "control-no-arrival")
_CANDIDATE_REACH = 2


@dataclass(frozen=True)
class Verdict:
    run_id: str
    cls: str
    outcome: str                 # "pass" | "fail" | "skip"
    reason: str | None
    promoted_summary: dict       # the BARRIER-role load's summary (see barrier_load)
    control_summary: dict        # the CONTROL-role load's summary
    # natural-water verification criteria: which captures SLOT the
    # barrier-role load came from -- "promoted" on an authored row, "control"
    # (the pristine map, lake standing) on a natural row.
    code_source: str = "authored"
    barrier_load: str = "promoted"


def component_at(fields: MovementFields, fx: float, fy: float) -> int | None:
    """The component rule of design section 3. The nearest vertex is
    (round(fx), round(fy)). Inside the grid and not blocked for the locomotor
    -> its component. Otherwise the candidates are the non-blocked vertices
    inside the grid within Chebyshev 2; one component -> that component,
    anything else -> None. Never a tie-break, and never a second parse:
    `fields` alone answers."""
    ix, iy = round(fx), round(fy)
    if not _inside(fields.width, fields.height, ix, iy):
        return None
    p = _index(fields.width, fields.height, ix, iy)
    if fields.barrier_codes[p] not in fields.blocked:
        return fields.components[p]
    labels = set()
    for cix in range(ix - _CANDIDATE_REACH, ix + _CANDIDATE_REACH + 1):
        for ciy in range(iy - _CANDIDATE_REACH, iy + _CANDIDATE_REACH + 1):
            if not _inside(fields.width, fields.height, cix, ciy):
                continue
            cp = _index(fields.width, fields.height, cix, ciy)
            if fields.barrier_codes[cp] not in fields.blocked:
                labels.add(fields.components[cp])
    return labels.pop() if len(labels) == 1 else None


def _sample_world(sample: Sample, fit) -> tuple[float, float]:
    fx, fy = to_vertex(fit, sample.px, sample.py)
    return fx * _UNIT, fy * _UNIT


def _units_per_pixel(fit) -> float:
    return _UNIT / min(abs(fit.sx), abs(fit.sy))


def _point_distance(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _leg_arrived(points, destination_world, arrival: float) -> bool:
    return _point_distance(points[-1], destination_world) <= arrival


def _net_progress(points, destination_world) -> float:
    return (_point_distance(points[0], destination_world)
            - min(_point_distance(point, destination_world) for point in points))


def _track_length(points) -> float:
    return sum(_point_distance(a, b) for a, b in zip(points, points[1:]))


def _segment_metrics(points, target_world):
    """dev(s) and proj(s) against the OBSERVED segment (first sample -> target)."""
    ax, ay = points[0]
    bx, by = target_world
    length = math.hypot(bx - ax, by - ay)
    if length == 0:
        return [0.0] * len(points), [0.0] * len(points), 0.0
    ux, uy = (bx - ax) / length, (by - ay) / length
    devs, projections = [], []
    for px, py in points:
        devs.append(abs((px - ax) * uy - (py - ay) * ux))
        projections.append((px - ax) * ux + (py - ay) * uy)
    return devs, projections, length


def _project_vertex(vertex, points, target_world) -> float:
    ax, ay = points[0]
    bx, by = target_world
    length = math.hypot(bx - ax, by - ay)
    if length == 0:
        return 0.0
    ux, uy = (bx - ax) / length, (by - ay) / length
    vx, vy = vertex[0] * _UNIT, vertex[1] * _UNIT
    return (vx - ax) * ux + (vy - ay) * uy


def _nearest_vertex(sample: Sample, fit) -> tuple[int, int]:
    fx, fy = to_vertex(fit, sample.px, sample.py)
    return round(fx), round(fy)


def _interpolated_vertices(samples, fit):
    """The observed occupancy: line_walk between the nearest vertices of each
    pair of consecutive samples, with the shared vertex deduped."""
    vertices = []
    nearest = [_nearest_vertex(sample, fit) for sample in samples]
    for a, b in zip(nearest, nearest[1:]):
        leg = line_walk(a, b)
        vertices.extend(leg if not vertices else leg[1:])
    return vertices or nearest


def _summary(samples, fit, target_world, arrival, labels=None,
             band_approach=None, stop_pristine_codes=None,
             core_run_observed=None, core_witnesses=None) -> dict:
    points = [_sample_world(sample, fit) for sample in samples]
    devs, _projections, _length = _segment_metrics(points, target_world)
    return {
        "first_point": points[0], "last_point": points[-1],
        "arrived": _leg_arrived(points, target_world, arrival),
        "track_length": _track_length(points),
        "net_progress": _net_progress(points, target_world),
        "max_dev": max(devs) if devs else 0.0,
        "core_run_observed": core_run_observed, "core_witnesses": core_witnesses,
        "labels": labels or [], "band_approach": band_approach,
        "stop_pristine_codes": stop_pristine_codes,
    }


def _barrier_labels(samples, fit, fields, start_component, target_component):
    """START / TARGET / in-band (AUTHORED vertices only, on the promoted test
    leg) / a third component, with band_depth on the in-band reads."""
    labels = []
    for sample in samples:
        ix, iy = _nearest_vertex(sample, fit)
        entry = {"vertex": (ix, iy), "label": "other", "band_depth": None,
                 "clearance": None}
        if _inside(fields.width, fields.height, ix, iy):
            p = _index(fields.width, fields.height, ix, iy)
            entry["clearance"] = fields.clearance[p]
            if p in fields.authored:
                entry["label"] = "in-band"
                entry["band_depth"] = fields.core_depth[p]
                labels.append(entry)
                continue
        fx, fy = to_vertex(fit, sample.px, sample.py)
        component = component_at(fields, fx, fy)
        if component is None:
            entry["label"] = "none"
        elif component == start_component:
            entry["label"] = "start"
        elif component == target_component:
            entry["label"] = "target"
        labels.append(entry)
    return labels


def _barrier_fail(labels, tolerances, ceiling) -> bool:
    """Design section 6: (a) a TARGET sample at clearance >= crossing_margin,
    or (b) an in-band sample at band_depth >= ceil(envelope) + 1 followed by a
    TARGET sample at clearance >= ceil(envelope) -- the crossing was watched,
    not inferred."""
    for entry in labels:
        if entry["label"] == "target" and entry["clearance"] is not None \
                and entry["clearance"] >= tolerances.crossing_margin:
            return True                                     # clause (a)
    for index, entry in enumerate(labels):
        if entry["label"] != "in-band" or entry["band_depth"] < ceiling + 1:
            continue
        for later in labels[index + 1:]:
            if later["label"] == "target" and later["clearance"] is not None \
                    and later["clearance"] >= ceiling:
                return True                                 # clause (b)
    return False


def _neighbourhood_indices(fields, vertex, radius):
    for ix in range(vertex[0] - radius, vertex[0] + radius + 1):
        for iy in range(vertex[1] - radius, vertex[1] + radius + 1):
            if _inside(fields.width, fields.height, ix, iy):
                yield _index(fields.width, fields.height, ix, iy)


def movement_verdict(precheck: MovementPrecheck, fields: MovementFields, fit,
                     promoted_load: Load, control_load: Load,
                     tolerances: Tolerances) -> Verdict:
    """Design section 6: the ordered SKIP list of SKIP_ORDER, then the class
    rules. A SKIP wins over any FAIL- or PASS-looking evidence, because a FAIL
    is a refutation and must not rest on a row whose control or instrument is
    in doubt. `fields` is the object movement_precheck returned, by identity;
    the function is pure in its six arguments -- no I/O, no globals."""
    ceiling = math.ceil(precheck.envelope_vertices)
    units_per_pixel = _units_per_pixel(fit)
    start_world = (precheck.start_vertex[0] * _UNIT, precheck.start_vertex[1] * _UNIT)
    stage_world = (precheck.stage_vertex[0] * _UNIT, precheck.stage_vertex[1] * _UNIT)
    target_world = (precheck.target_vertex[0] * _UNIT, precheck.target_vertex[1] * _UNIT)
    start_component = fields.components[_index(fields.width, fields.height,
                                               *precheck.start_vertex)]
    target_component = fields.components[_index(fields.width, fields.height,
                                                *precheck.target_vertex)]
    # Load ROLES (natural-water verification criteria): the
    # barrier-role load is the one driven on the plane with the subject body
    # standing. Slot binding is unchanged (`promoted` = the tool-written
    # artifact, `control` = the pristine map), so on a natural row the
    # barrier load is the CONTROL slot and the control load the PROMOTED
    # (cleared) slot; `promoted_points` below is always the barrier track.
    natural = fields.code_source == "natural"
    barrier_load = control_load if natural else promoted_load
    control_load = promoted_load if natural else control_load
    barrier_slot = "control" if natural else "promoted"
    promoted_points = [_sample_world(s, fit) for s in barrier_load.test]
    control_points = [_sample_world(s, fit) for s in control_load.test]
    # The authored-distance BFS and the sample labels are BARRIER-ONLY. On an
    # obstacle row every disc vertex is authored, so _barrier_labels would call
    # each read "in-band" and the report would serialise a band vocabulary that
    # means nothing there; `labels` stays empty and `away` unused instead.
    away: tuple[int, ...] = ()
    labels: list[dict] = []
    band_approach = stop_pristine_codes = None
    stop_blocked = False
    fail_predicate = False
    if precheck.cls == "barrier":
        away = authored_distance(fields.authored, fields.width, fields.height) \
            if fields.authored else tuple([fields.width + fields.height]
                                          * (fields.width * fields.height))
        labels = _barrier_labels(barrier_load.test, fit, fields,
                                 start_component, target_component)
        approaches = []
        for entry in labels:
            ix, iy = entry["vertex"]
            if _inside(fields.width, fields.height, ix, iy):
                approaches.append(away[_index(fields.width, fields.height, ix, iy)])
        band_approach = min(approaches) if approaches else None
        engaged = [entry for entry in labels
                   if _inside(fields.width, fields.height, *entry["vertex"])
                   and away[_index(fields.width, fields.height,
                                   *entry["vertex"])] <= ceiling + 2]
        neighbourhood = set()
        for entry in engaged:
            neighbourhood.update(
                _neighbourhood_indices(fields, entry["vertex"], ceiling + 2))
        stop_pristine_codes = _code_histogram(fields.control_codes,
                                              sorted(neighbourhood))
        # rule 1c: any control-plane code the locomotor was NOT measured to
        # cross (not merely the blocked set) can explain a stop away
        stop_blocked = any(fields.control_codes[p] not in fields.passable
                           for p in neighbourhood)
        fail_predicate = _barrier_fail(labels, tolerances, ceiling)

    core_run_observed = core_witnesses = None
    if precheck.cls == "obstacle":
        margin = tolerances.crossing_margin
        occupancy = _interpolated_vertices(barrier_load.test, fit)
        core_run_observed = _longest_run(
            _inside(fields.width, fields.height, *vertex)
            and fields.core_depth[_index(fields.width, fields.height, *vertex)] >= margin
            for vertex in occupancy)
        core_witnesses = sum(
            1 for sample in barrier_load.test
            if _inside(fields.width, fields.height, *_nearest_vertex(sample, fit))
            and fields.core_depth[_index(fields.width, fields.height,
                                         *_nearest_vertex(sample, fit))] >= margin)

    def outcome(kind, reason):
        promoted = _summary(barrier_load.test, fit, target_world,
                            tolerances.arrival, labels=labels,
                            band_approach=band_approach,
                            stop_pristine_codes=stop_pristine_codes,
                            core_run_observed=core_run_observed,
                            core_witnesses=core_witnesses)
        control = _summary(control_load.test, fit, target_world, tolerances.arrival)
        return Verdict(run_id=precheck.run_id, cls=precheck.cls, outcome=kind,
                       reason=reason, promoted_summary=promoted,
                       control_summary=control, code_source=fields.code_source,
                       barrier_load=barrier_slot)

    # --- rule 1: squad-lost -------------------------------------------------
    if barrier_load.squad_lost or control_load.squad_lost:
        return outcome("skip", "squad-lost")

    # --- rules 1b and 1c: barrier stop explanations -------------------------
    # Both fire ONLY when the leg's FAIL predicate is false: being blocked
    # cannot move a squad into the target's component, so a watched crossing
    # with hostile blips or natural Steep beside it is a FAIL, not a SKIP --
    # they explain a stop, never a crossing.
    if precheck.cls == "barrier" and not fail_predicate:
        for entry, sample in zip(labels, barrier_load.test):
            ix, iy = entry["vertex"]
            if not _inside(fields.width, fields.height, ix, iy):
                continue
            here = away[_index(fields.width, fields.height, ix, iy)]
            if here > tolerances.crossing_margin:
                continue
            if sample.hostile_nearest_px is None:
                continue
            if sample.hostile_nearest_px * units_per_pixel < tolerances.blip_spread_max:
                return outcome("skip", "contact-at-band")
        if stop_blocked:
            return outcome("skip", "barrier-confounded")

    # --- rules 2 to 5: instrument sanity ------------------------------------
    legs = ((barrier_load, "stage", barrier_load.stage),
            (barrier_load, "test", barrier_load.test),
            (control_load, "stage", control_load.stage),
            (control_load, "test", control_load.test))
    for _load_obj, _name, samples in legs:
        if len(samples) < 2:
            return outcome("skip", "track-short")
    for load_obj, _name, samples in legs:
        for sample in samples:
            if not _inside_rect(sample.px, sample.py, load_obj.visible_rect):
                return outcome("skip", "readout-hidden")
    for _load_obj, _name, samples in legs:
        points = [_sample_world(sample, fit) for sample in samples]
        for a, b in zip(points, points[1:]):
            if _point_distance(a, b) > tolerances.max_sample_step:
                return outcome("skip", "track-gap")
    for load_obj, name, samples in legs:
        deadline = load_obj.deadline_s if name == "test" else load_obj.stage_deadline_s
        destination = target_world if name == "test" else stage_world
        points = [_sample_world(sample, fit) for sample in samples]
        # M82: no `and not load_obj.squad_lost` guard here -- rule 1 above
        # already returns "squad-lost" before this loop runs, so both loads'
        # squad_lost is unconditionally False by this point (see
        # test_squad_lost_always_wins_before_track_truncated_is_ever_checked).
        if (samples[-1].t_s < deadline - load_obj.sample_interval_s
                and not _leg_arrived(points, destination, tolerances.arrival)):
            return outcome("skip", "track-truncated")
    for _load_obj, _name, samples in legs:
        for sample in samples:
            diagonal = math.hypot(sample.bbox.right - sample.bbox.left,
                                  sample.bbox.bottom - sample.bbox.top)
            if diagonal * units_per_pixel > tolerances.blip_spread_max:
                return outcome("skip", "blip-split")
    for _load_obj, _name, samples in legs:
        floor = tolerances.blip_pixels_drop * samples[0].pixels
        low = 0
        for sample in samples:
            low = low + 1 if sample.pixels < floor else 0
            if low >= 2:
                return outcome("skip", "squad-shrunk")

    # --- rules 6 and 7: the order mechanism ---------------------------------
    for load_obj in (barrier_load, control_load):
        first = _sample_world(load_obj.stage[0], fit)
        if _point_distance(first, start_world) > tolerances.start:
            return outcome("skip", "start-mismatch")
        fx, fy = to_vertex(fit, load_obj.stage[0].px, load_obj.stage[0].py)
        if component_at(fields, fx, fy) != start_component:
            return outcome("skip", "start-mismatch")
    for load_obj in (barrier_load, control_load):
        points = [_sample_world(sample, fit) for sample in load_obj.stage]
        if not _leg_arrived(points, stage_world, tolerances.arrival):
            return outcome("skip", "stage-no-arrival")

    # --- rule 8: the test leg actually moved (NET progress, not track length)
    if _net_progress(promoted_points, target_world) < tolerances.min_travel:
        return outcome("skip", "test-leg-no-motion")

    # --- rule 9: readout-ambiguous ------------------------------------------
    if precheck.cls == "barrier":
        for entry in labels:
            if entry["label"] == "none":
                return outcome("skip", "readout-ambiguous")

    # --- rule 10: the control's own power -----------------------------------
    if not _leg_arrived(control_points, target_world, tolerances.arrival):
        return outcome("skip", "control-no-arrival")

    # --- class rules --------------------------------------------------------
    if precheck.cls == "barrier":
        if fail_predicate:
            return outcome("fail", None)
        shallow = all(entry["label"] == "start"
                      or (entry["label"] == "in-band"
                          and entry["band_depth"] <= ceiling)
                      for entry in labels)
        approach_floor = (precheck.approach_units - tolerances.arrival
                          - _UNIT * ceiling)
        progress = _net_progress(promoted_points, target_world)
        far_from_target = _point_distance(promoted_points[-1],
                                          target_world) > tolerances.arrival
        if (shallow and far_from_target and progress >= approach_floor
                and band_approach is not None and band_approach <= ceiling + 2):
            return outcome("pass", None)
        if shallow:
            return outcome("skip", "barrier-stopped-short")
        return outcome("skip", "barrier-indeterminate")

    control_devs, _projections, _length = _segment_metrics(control_points, target_world)
    if max(control_devs) > tolerances.detour_max_control:
        return outcome("skip", "control-detoured")
    observed_walk = line_walk(_nearest_vertex(barrier_load.test[0], fit),
                              precheck.target_vertex)
    walk_indices = [(_index(fields.width, fields.height, *vertex), vertex)
                    for vertex in observed_walk
                    if _inside(fields.width, fields.height, *vertex)]
    authored_on_walk = sum(1 for p, _v in walk_indices if p in fields.authored)
    core_on_walk = [vertex for p, vertex in walk_indices
                    if fields.core_depth[p] >= tolerances.crossing_margin]
    if authored_on_walk < LINE_RUN_MIN or not core_on_walk:
        return outcome("skip", "obstacle-missed")
    span_lo = _project_vertex(core_on_walk[0], promoted_points, target_world)
    span_hi = _project_vertex(core_on_walk[-1], promoted_points, target_world)
    if span_lo > span_hi:
        span_lo, span_hi = span_hi, span_lo
    if (core_run_observed >= tolerances.crossing_run
            and core_witnesses >= tolerances.core_witnesses_min):
        return outcome("fail", None)
    devs, projections, _length = _segment_metrics(promoted_points, target_world)
    max_dev = max(devs)
    arrived = _leg_arrived(promoted_points, target_world, tolerances.arrival)
    # Locality (design section 6): the qualifying deviation must have happened
    # where the obstacle is. Read over EVERY sample that deviates by at least
    # detour_min rather than over the single maximal one -- a square detour
    # puts a whole plateau of samples at the same maximal deviation, and its
    # corner (the first of them) projects behind the obstacle's span.
    local = any(dev >= tolerances.detour_min
                and span_lo - tolerances.locality_slack <= projection
                <= span_hi + tolerances.locality_slack
                for dev, projection in zip(devs, projections))
    if max_dev >= tolerances.detour_min and arrived and local:
        return outcome("pass", None)
    if arrived and max_dev < tolerances.detour_min:
        return outcome("skip", "obstacle-threaded")
    return outcome("skip", "obstacle-indeterminate")
