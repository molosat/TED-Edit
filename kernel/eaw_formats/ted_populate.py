"""Population engine for .ted maps.

Pure functions over bytes and parsed trees; file transactions, receipts,
and exit-code mapping live in the command-line front end. ted_edit is NOT in the
synthesis path: synthesis parses template subtrees into the kernel tree,
rewrites exactly the five section-3.4 minis, appends at the END of the
sole c:102/c:1 child list, and re-encodes once with
TedFile.to_bytes(use_cache=False).
"""
from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass, field, replace
from typing import NamedTuple

from . import ted_base_positions, ted_objects, ted_templates, ted_terrain
from .crc import eaw_crc32
from .ted_format import (
    ChunkBody, ChunkNode, CopyOnWrite, MiniBody, MiniNode, RelSpan, SrcSpan, TedFile,
    TedParseError, TreeMismatch, can_reuse, parse, restage, span_free_memo)

# E2 evidence flag: the mixed-generation transplant oracle PASSED
# 2026-09-02 (a normalized minted record kernel-inserted into a shipping-era
# retail map survived editor load + warm-save with all legacy records; the
# editor migrated the whole list). While False, target maps whose existing
# records are not proven modern-generation refuse (mixed-generation-
# unverified).
E2_TRANSPLANT_VERIFIED = True

# S2 evidence flag (phase 2A): editor-driven per-placement diffs on three
# space targets (a fresh New Space map, the Patch _MP_SPACE_HYPORI copy
# with root c:3, the maps.meg _SPACE_PLANET_KUAT_01 copy with three legacy
# markers) plus one synthesizer --editor-verify cycle per named input (the
# three space inputs and the g-series land prop save) PASSED 2026-09-02 on
# the proven build (report section "Phase 2A S2 - table creation
# (2026-09-02)"). The design notes re-scoped predicate (iv): when the EDITOR creates
# the table it backfills one entry per pre-existing marker, while this flag-off
# synthesizer writes entries only for its own placements; the 2026-09-02
# team-table regeneration design resolves that item
# (TEAM_TABLE_REGENERATION_VERIFIED below rebuilds the whole table). When True,
# a team-owning placement on a map without root
# c:2 inserts an empty container root c:2 immediately before the
# object-list root c:1; while False it refused placement-bookkeeping-
# unverified (phase-1 behaviour). Reset with the other evidence flags on a
# new editor binary.
S2_TABLE_CREATION_VERIFIED = True

# Team-table regeneration flag (2026-09-02 team-table regeneration design,
# section 5). When True, every populate / object-create run that reaches
# serialization rebuilds the root c:2 team table from the object list the
# way editor 1.6.1.8 does on every save (one entry per team-assignable
# record, list order, Frame.normalize_editor arithmetic; the root created
# when a c:2-less map carries such records), the registry gate recomputes
# the whole table (owner_crcs mode) and the editor gate requires the
# editor's resave to reproduce every entry (expected_table mode). Flipped
# True after the T2 attended wave of 2026-09-03 (report section
# "Team-table regeneration T2 — attended wave (2026-09-03)" in
# docs/the recorded test results). Resets with the other editor-build flags
# on a new editor binary.
TEAM_TABLE_REGENERATION_VERIFIED = True
assert not TEAM_TABLE_REGENERATION_VERIFIED or S2_TABLE_CREATION_VERIFIED, (
    "team-table regeneration requires the S2 creation gate to be verified")

# First-record flag (phase 3 slice C, design section 5.1). The editor's own
# first object on a blank SPACE mint sets bit 31 on the object list's size
# word and takes objectid 1 (design section 2, F1, OBSERVED on ONE editor
# chain 2026-09-18); the serializer carries that bit verbatim (F7), so the
# synthesizer must set it explicitly. VERIFIED 2026-09-19 by the three-wave
# gate P3-0a (offline replay) + P3-1 (editor survival) + P3-2 (attended FoC
# load), see docs/the recorded test results. While False a real run refuses
# first-record-unverified; a --dry-run is exempt (design 5.3).
# OBSERVED 2026-10-13: first LAND record replay also matches, modulo
# objectid and runtime pointer minis (FUN_140071a40 save).
# Resets with the other editor-build flags on a new editor binary.
FIRST_RECORD_VERIFIED = True

# The team-assignable classes (T0 census 2026-09-02: the 24 classes that own
# root c:2 entries across the 169 maps.meg-era corpus maps carrying the
# table; CRC = eaw_crc32(name), entry counts corpus-wide). Editor-internal
# (the game XML does not discriminate owners from non-owners), so pinned
# from the census rather than derived; extended only with fidelity-gate
# evidence (design section 10). Only DEFENDING FORCES POSITION owns entries
# on space maps; the set is global to both kinds.
TEAM_ASSIGNABLE_CLASSES = (
    "BASE SHIELD STRUCTURE POSITION",        # 0x5aa37424, 58
    "DEFENDING FORCES POSITION",             # 0x4babbcfa, 759 (575 land + 184 space)
    "GARRISON_BUNKER_CAPTURABLE",            # 0x35df71a4, 230
    "IN BASE SPECIAL STRUCTURE POSITION",    # 0x5f826e22, 219
    "OUT BASE SPECIAL STRUCTURE POSITION",   # 0xaa88ffeb, 144
    "PIRATE SHIELD STRUCTURE POSITION",      # 0x29b493bb, 25
    "POWER GENERATOR STRUCTURE POSITION",    # 0x16414420, 57
    "REINFORCEMENT_POINT",                   # 0x8552fdd4, 73
    "REINFORCEMENT_POINT_EMPIRE",            # 0xe3ae8510, 2
    "REINFORCEMENT_POINT_PLUS10_CAP",        # 0x1e7ff1d0, 5
    "REINFORCEMENT_POINT_PLUS1_CAP",         # 0x5f9637d5, 1
    "REINFORCEMENT_POINT_PLUS2_CAP",         # 0x18364d05, 43
    "REINFORCEMENT_POINT_PLUS3_CAP",         # 0x255664b5, 62
    "REINFORCEMENT_POINT_PLUS4_CAP",         # 0x9776b8a5, 19
    "REINFORCEMENT_POINT_PLUS5_CAP",         # 0xaa169115, 32
    "REINFORCEMENT_POINT_REBEL",             # 0x9c8814e7, 2
    "SKIRMISH_BUILD_PAD",                    # 0x09964bda, 1346
    "SKIRMISH_BUILD_PAD_DEFENSE",            # 0x8756366a, 2
    "TEAM_00_BASE SHIELD",                   # 0xb332a3ae, 12
    "TEAM_00_BASE_SHIELD_SMALL",             # 0x1c068835, 6
    "TEAM_01_BASE SHIELD",                   # 0x6ea47a2b, 11
    "TEAM_01_BASE_SHIELD_SMALL",             # 0xcbe4086d, 7
    "TEAM_02_BASE SHIELD",                   # 0xd36e16e5, 2
    "TURBOLASER STRUCTURE POSITION",         # 0xb7df79fc, 222
)
TEAM_ASSIGNABLE_CRCS = frozenset(
    eaw_crc32(name) for name in TEAM_ASSIGNABLE_CLASSES)

PLAN_SCHEMA_ID = "ted-population-plan/1"
SCATTER_ATTEMPTS_PER_POINT = 64
F32_MAX = struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]
_F32_MIN_NORMAL = struct.unpack("<f", b"\x00\x00\x80\x00")[0]   # 2 ** -126
U32_MAX = 0xFFFFFFFF

OBJECT_LIST_PATH = ted_objects.OBJECT_LIST_PATH
_HEADER_PATH = (("c", 0x00),)
_KIND_NAMES = {1: "land", 2: "space"}
_DIM_MINIS = (0x10, 0x11)   # c:0 header world width/height (binary32)
_BOUNDS_CHUNK = 0x103       # c:1/c:103 space bounds (s-series)
_OUTER_MIN, _OUTER_MAX = 0x04, 0x05

_ROOT_KEYS = ("schema", "seed", "placements", "scatters")
_PLACEMENT_KEYS = ("type", "at", "z", "rotate")
_SCATTER_KEYS = ("types", "region", "count", "z", "yaw", "min_spacing")


class PlanError(Exception):
    """Plan/argument validation failure (exit 2)."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


class PopulateRefusal(Exception):
    """Semantic refusal or verification-gate failure (exit 1)."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


@dataclass(frozen=True)
class PlacementEvidence:
    """E3-pinned allocation policy; "max-plus-one" is the only implemented
    policy, anything else refuses placement-bookkeeping-unverified."""

    policy: str


# E3 evidence value (2026-09-02 mint sessions + 379-map census): the first
# placement on an empty map got id 1, ids are unique-only (378/379 corpus
# maps non-contiguous, never reused), and no counter site exists outside the
# object list -- max(existing, default 0) + 1, refusing at the u32 boundary.
# The editor's own runtime counter may skip ids (observed on a retail copy);
# those gaps carry no on-disk state. None -> every placement refuses
# placement-bookkeeping-unverified (tests monkeypatch it back to None).
E3_PLACEMENT_EVIDENCE = PlacementEvidence(policy="max-plus-one")

# E3 bookkeeping (root c:2 team table): a team-owning class placement
# appends exactly one c:2/c:0B entry; entry order mirrors object-list order
# (100/100 corpus maps), so records appended at the list END get entries
# appended at the table END. Entry shape (3198/3198 corpus entries):
# m:0x0C objectid u32, m:0x0D type CRC u32, m:0x0E x / (20 * width vertices)
# f32, m:0x0F y / (20 * height vertices) f32 -- the denominators equal the
# c:0 m:0x10/0x11 header world dims wherever those are present.
_TEAM_ROOT = 0x02
_TEAM_ENTRY = 0x0B
_TEAM_MINIS = ((0x0C, 4), (0x0D, 4), (0x0E, 4), (0x0F, 4))
_TEAM_MINI_IDS = frozenset(mini_id for mini_id, _ in _TEAM_MINIS)


@dataclass(frozen=True)
class Placement:
    type_name: str  # canonical uppercase
    x: float
    y: float
    z: object       # float, or the string "terrain"
    rotate: tuple   # (rx, ry, rz)


@dataclass(frozen=True)
class Scatter:
    types: dict         # canonical uppercase name -> positive int weight
    region_kind: str    # "rect" | "circle"
    region: tuple       # rect: (x0, y0, x1, y1); circle: (cx, cy, r)
    count: int
    z: object           # float, or "terrain"
    yaw: object         # float degrees, or "random"
    min_spacing: float  # 0.0 = disabled


@dataclass(frozen=True)
class Plan:
    seed: object        # non-negative int, or None when scatters is empty
    placements: tuple
    scatters: tuple


@dataclass(frozen=True)
class ResolvedPlacement:
    """One synthesis job: an explicit placement or an accepted scatter
    point, in global placement order."""

    type_name: str
    x: float
    y: float
    z: object       # float or "terrain"
    rotate: tuple


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_f32(value, where) -> None:
    """The design notes: every number must be finite and representable in binary32
    (repository f32 codecs refuse values outside f32 range). Ints too large
    for float64 conversion refuse here instead of raising OverflowError."""
    try:
        as_float = float(value)
    except OverflowError:
        raise PlanError(
            "invalid-number",
            f"{where} is not a finite binary32 value: {value!r}")
    if not math.isfinite(as_float) or abs(as_float) > F32_MAX:
        raise PlanError(
            "invalid-number",
            f"{where} is not a finite binary32 value: {value!r}")


def _validate_type_name(value, where) -> str:
    if not isinstance(value, str) or not value or not value.isascii():
        raise PlanError(
            "invalid-type-name", f"{where} must be a non-empty ASCII string")
    return ted_templates.canonical_type_name(value)


def _validate_z_value(value, where):
    if value == "terrain":
        return "terrain"
    if not _is_number(value):
        raise PlanError(
            "invalid-z-source",
            f"{where} must be a number or the string 'terrain'")
    return value


def validate_seed(value):
    """The plan header's seed rules, reusable (phase 3 design section 4.1).

    Extracted from ``validate_plan`` unchanged -- same classes, same
    messages -- so a kernel CLI ``build`` verb ``populate.seed`` override refuses
    with the loader's own ``invalid-seed`` (not a non-negative integer) or
    ``invalid-number`` (not a finite binary32 value).
    """
    if (value is None or not isinstance(value, int) or isinstance(value, bool)
            or value < 0):
        raise PlanError("invalid-seed", "seed must be a non-negative integer")
    _check_f32(value, "seed")
    return value


def override_seed(plan, value):
    """Replace a validated ``Plan``'s seed (phase 3 design section 4.1).

    The one synthetic build arg: the value is validated by ``validate_seed``
    first, then a plan with no scatters -- where the seed decides nothing --
    refuses ``seed-inert``. Returns a new frozen ``Plan``; the original is
    untouched, so a cached plan object stays reusable.
    """
    validate_seed(value)
    if not plan.scatters:
        raise PlanError(
            "seed-inert",
            "seed has no effect on a population plan without scatters")
    return replace(plan, seed=value)


def validate_plan(doc) -> Plan:
    """The design notes validation contract: the first failing check in document
    order wins. Plan-header ruling: the placements/scatters array-type
    check precedes seed-required because "scatters is empty" is defined
    only over an array."""
    if not isinstance(doc, dict):
        raise PlanError("invalid-plan-shape", "plan must be a JSON object")
    if doc.get("schema") != PLAN_SCHEMA_ID:
        raise PlanError(
            "invalid-plan-shape",
            f"plan schema must be exactly {PLAN_SCHEMA_ID}")
    placements_doc = doc.get("placements", [])
    scatters_doc = doc.get("scatters", [])
    if not isinstance(placements_doc, list) or not isinstance(scatters_doc, list):
        raise PlanError(
            "invalid-plan-shape", "placements and scatters must be JSON arrays")
    seed_present = "seed" in doc
    seed = doc.get("seed")
    if not seed_present and scatters_doc:
        raise PlanError(
            "seed-required", "seed is required when scatters is non-empty")
    # `validate_seed` is the same pair of checks in the same order; an absent
    # seed still takes the 0 binary32 check the header always ran.
    if seed_present:
        validate_seed(seed)
    else:
        _check_f32(0, "seed")
    for key in doc:
        if key not in _ROOT_KEYS:
            raise PlanError("unsupported-key", f"unknown plan key {key!r}")
    placements = tuple(
        _validate_placement(p, i) for i, p in enumerate(placements_doc))
    scatters = tuple(
        _validate_scatter(s, i) for i, s in enumerate(scatters_doc))
    return Plan(seed=seed, placements=placements, scatters=scatters)


def _validate_placement(p, index) -> Placement:
    where = f"placements[{index}]"
    if not isinstance(p, dict):
        raise PlanError("invalid-plan-shape", f"{where} must be a JSON object")
    for key in ("type", "at"):
        if key not in p:
            raise PlanError("invalid-plan-shape", f"{where} requires {key!r}")
    for key in p:
        if key not in _PLACEMENT_KEYS:
            raise PlanError(
                "unsupported-key", f"{where} has unknown key {key!r}")
    type_name = _validate_type_name(p["type"], f"{where}.type")
    rotate = p.get("rotate", [0, 0, 0])
    if (not isinstance(rotate, list) or len(rotate) != 3
            or not all(_is_number(v) and math.isfinite(v) for v in rotate)):
        raise PlanError(
            "invalid-rotation",
            f"{where}.rotate must be an array of exactly 3 finite numbers")
    at = p["at"]
    if (not isinstance(at, list) or len(at) not in (2, 3)
            or not all(_is_number(v) for v in at[:2])):
        raise PlanError(
            "invalid-plan-shape", f"{where}.at must be [x, y] or [x, y, z]")
    z_sources = []
    if len(at) == 3:
        z_sources.append(at[2])
    if "z" in p:
        z_sources.append(p["z"])
    if len(z_sources) != 1:
        raise PlanError(
            "invalid-z-source",
            f"{where} requires exactly one Z source "
            "(a third at member, or a sibling z)")
    z = _validate_z_value(z_sources[0], f"{where} z")
    _check_f32(at[0], f"{where}.at[0]")
    _check_f32(at[1], f"{where}.at[1]")
    if z != "terrain":
        _check_f32(z, f"{where} z")
    for j, value in enumerate(rotate):
        _check_f32(value, f"{where}.rotate[{j}]")
    return Placement(
        type_name=type_name, x=float(at[0]), y=float(at[1]),
        z="terrain" if z == "terrain" else float(z),
        rotate=tuple(float(v) for v in rotate))


def _validate_scatter(s, index) -> Scatter:
    where = f"scatters[{index}]"
    if not isinstance(s, dict):
        raise PlanError("invalid-plan-shape", f"{where} must be a JSON object")
    for key in ("types", "region", "count", "z", "yaw"):
        if key not in s:
            raise PlanError("invalid-plan-shape", f"{where} requires {key!r}")
    for key in s:
        if key not in _SCATTER_KEYS:
            raise PlanError(
                "unsupported-key", f"{where} has unknown key {key!r}")
    types_doc = s["types"]
    if not isinstance(types_doc, dict) or not types_doc:
        raise PlanError(
            "invalid-type-name", f"{where}.types must be a non-empty map")
    validated = []
    for name, weight in types_doc.items():
        canonical = _validate_type_name(name, f"{where}.types key")
        if not isinstance(weight, int) or isinstance(weight, bool) or weight <= 0:
            raise PlanError(
                "invalid-weight",
                f"{where}.types[{name!r}] must be a positive integer")
        validated.append((name, canonical, weight))
    types = {}
    for name, canonical, weight in validated:
        if canonical in types:
            raise PlanError(
                "duplicate-type",
                f"{where}.types keys collide after uppercasing: {name!r}")
        types[canonical] = weight
    z = _validate_z_value(s["z"], f"{where}.z")
    yaw = s["yaw"]
    if yaw != "random" and not _is_number(yaw):
        raise PlanError(
            "invalid-rotation",
            f"{where}.yaw must be a number or the string 'random'")
    region_doc = s["region"]
    if not isinstance(region_doc, dict):
        raise PlanError(
            "invalid-region",
            f"{where}.region must contain exactly one of rect or circle")
    for key in region_doc:
        if key not in ("rect", "circle"):
            raise PlanError(
                "unsupported-key", f"{where}.region has unknown key {key!r}")
    if ("rect" in region_doc) == ("circle" in region_doc):
        raise PlanError(
            "invalid-region",
            f"{where}.region must contain exactly one of rect or circle")
    region_kind = "rect" if "rect" in region_doc else "circle"
    shape = region_doc[region_kind]
    arity = 4 if region_kind == "rect" else 3
    if (not isinstance(shape, list) or len(shape) != arity
            or not all(_is_number(v) for v in shape)):
        raise PlanError(
            "invalid-region",
            f"{where}.region.{region_kind} must be an array of "
            f"{arity} numbers")
    for type_key, weight in types.items():
        _check_f32(weight, f"{where}.types[{type_key!r}]")
    for j, value in enumerate(shape):
        _check_f32(value, f"{where}.region.{region_kind}[{j}]")
    if z != "terrain":
        _check_f32(z, f"{where}.z")
    if yaw != "random":
        _check_f32(yaw, f"{where}.yaw")
    if region_kind == "circle":
        cx, cy, r = shape
        for label, value in (("cx - r", cx - r), ("cx + r", cx + r),
                             ("cy - r", cy - r), ("cy + r", cy + r)):
            _check_f32(value, f"{where} circle bound {label}")
    count = s["count"]
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise PlanError(
            "invalid-count", f"{where}.count must be an integer of at least 1")
    _check_f32(count, f"{where}.count")
    min_spacing = s.get("min_spacing", 0.0)
    if "min_spacing" in s:
        if not _is_number(min_spacing) or min_spacing <= 0:
            raise PlanError(
                "invalid-spacing",
                f"{where}.min_spacing must be strictly positive")
        _check_f32(min_spacing, f"{where}.min_spacing")
    if region_kind == "circle":
        if shape[2] <= 0:
            raise PlanError(
                "invalid-region", f"{where} circle radius must be positive")
    else:
        x0, y0, x1, y1 = shape
        if not (x0 < x1 and y0 < y1):
            raise PlanError(
                "invalid-region",
                f"{where} rect requires x0 < x1 and y0 < y1")
    return Scatter(
        types=types, region_kind=region_kind,
        region=tuple(float(v) for v in shape), count=count,
        z="terrain" if z == "terrain" else float(z),
        yaw="random" if yaw == "random" else float(yaw),
        min_spacing=float(min_spacing))
def weighted_choice(rng, types) -> str:
    """The design notes weighted draw: exactly one u = rng.random(); walk the
    UPPERCASED keys in sorted order accumulating weights; select the first
    key whose cumulative weight STRICTLY exceeds u * total. Never
    random.choices or randrange (stream stability across Python versions).
    """
    u = rng.random()
    keys = sorted(types)
    total = sum(types[key] for key in keys)
    threshold = u * total
    cumulative = 0
    for key in keys:
        cumulative += types[key]
        if cumulative > threshold:
            return key
    return keys[-1]


def _draw_position(rng, scatter):
    """Exactly two uniforms per candidate attempt. Rect: x then
    y. Circle: uniform-disk — angle first, then radius = r * sqrt(u)."""
    if scatter.region_kind == "rect":
        x0, y0, x1, y1 = scatter.region
        x = x0 + rng.random() * (x1 - x0)
        y = y0 + rng.random() * (y1 - y0)
        return x, y
    cx, cy, r = scatter.region
    angle = rng.random() * (2.0 * math.pi)
    radius = r * math.sqrt(rng.random())
    return cx + radius * math.cos(angle), cy + radius * math.sin(angle)


def scatter_points(rng, scatter) -> list:
    """One scatter block: rejection sampling among THIS block's accepted
    points with a bounded budget of count * 64 candidate attempts; every
    attempt consumes its position draws even when spacing rejects it."""
    accepted = []
    attempts = 0
    budget = scatter.count * SCATTER_ATTEMPTS_PER_POINT
    while len(accepted) < scatter.count:
        if attempts >= budget:
            raise PopulateRefusal(
                "scatter-budget-exhausted",
                f"placed {len(accepted)} of {scatter.count} after "
                f"{budget} candidate attempts")
        attempts += 1
        x, y = _draw_position(rng, scatter)
        if scatter.min_spacing > 0 and any(
                math.hypot(x - p.x, y - p.y) < scatter.min_spacing
                for p in accepted):
            continue
        type_name = weighted_choice(rng, scatter.types)
        yaw = rng.random() * 360.0 if scatter.yaw == "random" else scatter.yaw
        accepted.append(ResolvedPlacement(
            type_name=type_name, x=x, y=y, z=scatter.z,
            rotate=(0.0, 0.0, yaw)))
    return accepted


def resolve_plan(plan) -> list:
    """Global placement order: all explicit placements in list
    order (no randomness), then scatter blocks in list order, one
    random.Random(seed) stream consumed in document order."""
    rng = random.Random(plan.seed if plan.seed is not None else 0)
    resolved = [
        ResolvedPlacement(type_name=p.type_name, x=p.x, y=p.y, z=p.z,
                          rotate=p.rotate)
        for p in plan.placements]
    for scatter in plan.scatters:
        resolved.extend(scatter_points(rng, scatter))
    return resolved
def _is_modern_generation(record) -> bool:
    """Generation via pointer-slot mini width: modern
    (editor-migrated) records carry exactly one 8-byte pointer slot at
    each of c:454 m:0x00, c:454 m:0x01, and c:4B0 m:0x06. Plan ruling: a
    record MISSING any pointer-slot mini has no width signal and is not
    proven modern."""
    c454 = None
    if isinstance(record.body, ChunkBody):
        for child in record.body.children:
            if child.type_id == 0x454 and isinstance(child.body, MiniBody):
                c454 = child.body.minis
    minis_4b0 = ted_templates.record_minis(record)
    if c454 is None or minis_4b0 is None:
        return False
    for mini_id in (0x00, 0x01):
        matches = [m for m in c454 if m.mini_id == mini_id]
        if len(matches) != 1 or len(matches[0].payload) != 8:
            return False
    matches = [m for m in minis_4b0 if m.mini_id == 0x06]
    return len(matches) == 1 and len(matches[0].payload) == 8


def header_kind(ted):
    """Header structure only: exactly one c:0 with
    exactly one 4-byte kind mini m:0x01, else structure-ambiguous.
    Returns "land", "space", or None for any other value (the caller
    decides between kind-mismatch and unsupported-kind)."""
    headers = ted.find_all(_HEADER_PATH)
    if len(headers) != 1 or not isinstance(headers[0].body, MiniBody):
        raise PopulateRefusal(
            "structure-ambiguous",
            f"expected exactly one c:0 header chunk, found {len(headers)}")
    kind_minis = [m for m in headers[0].body.minis if m.mini_id == 0x01]
    if len(kind_minis) != 1 or len(kind_minis[0].payload) != 4:
        raise PopulateRefusal(
            "structure-ambiguous",
            "expected exactly one 4-byte kind mini (c:0 m:0x01)")
    return _KIND_NAMES.get(struct.unpack("<I", kind_minis[0].payload)[0])


@dataclass(frozen=True)
class Preflight:
    """What preflight proved about the target: the sole object list, the
    header kind, and the root c:1 that carries that list (located by
    identity; there is no parent pointer)."""

    object_list: ChunkNode
    kind: str
    list_root: ChunkNode


def _locate_list_root(ted, obj_list):
    for root in ted.roots:
        if root.type_id != 0x01 or not isinstance(root.body, ChunkBody):
            continue
        for objects in root.body.children:
            if objects.type_id != 0x102 or not isinstance(objects.body, ChunkBody):
                continue
            if any(node is obj_list for node in objects.body.children):
                return root
    raise PopulateRefusal(
        "structure-ambiguous",
        "the object list is not carried by a root c:1/c:102 chunk")


def _f32(value):
    """The binary32 value actually written for a float64 input."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _inconsistent(detail):
    return PopulateRefusal(
        "structure-ambiguous", f"inconsistent space bounds: {detail}")


def _vec3_xy(node, what):
    if len(node.payload) != 12:
        raise _inconsistent(f"{what} is {len(node.payload)} bytes, not a vec3")
    x, y, _z = struct.unpack("<fff", node.payload)   # z is never read
    if not (math.isfinite(x) and math.isfinite(y)):
        raise _inconsistent(f"{what} carries a non-finite x or y")
    return x, y


def _outer_pair(candidate):
    """The c:103 outer pair (m:0x04 min corner, m:0x05 max corner) with the
    s-series sign rule min < 0 < max on x and y."""
    if not isinstance(candidate.body, MiniBody):
        raise _inconsistent("c:103 did not decode as minis")
    lows = [m for m in candidate.body.minis if m.mini_id == _OUTER_MIN]
    highs = [m for m in candidate.body.minis if m.mini_id == _OUTER_MAX]
    if len(lows) != 1 or len(highs) != 1:
        raise _inconsistent(
            f"expected exactly one m:0x04 and one m:0x05, found "
            f"{len(lows)} and {len(highs)}")
    low = _vec3_xy(lows[0], "c:103 m:0x04")
    high = _vec3_xy(highs[0], "c:103 m:0x05")
    if not (low[0] < 0 < high[0] and low[1] < 0 < high[1]):
        raise _inconsistent("outer pair is not min < 0 < max on x and y")
    return low, high


def space_extent(ted, list_root):
    """The SPACE extent (w, h) as binary32 values:
    header route (c:0 m:0x10/0x11) with an exact c:103 cross-check when
    a candidate exists, else the c:103 outer-pair fallback. Only c:103
    children of ``list_root`` are consulted."""
    header = ted.find_all(_HEADER_PATH)[0]
    dim_minis = [m for m in header.body.minis if m.mini_id in _DIM_MINIS]
    candidates = ([c for c in list_root.body.children
                   if c.type_id == _BOUNDS_CHUNK]
                  if isinstance(list_root.body, ChunkBody) else [])
    if dim_minis:
        if (sorted(m.mini_id for m in dim_minis) != list(_DIM_MINIS)
                or any(len(m.payload) != 4 for m in dim_minis)):
            raise PopulateRefusal(
                "structure-ambiguous",
                "malformed world dims: c:0 m:0x10/0x11 must each occur "
                "exactly once as a 4-byte binary32")
        dims = {m.mini_id: struct.unpack("<f", m.payload)[0]
                for m in dim_minis}
        width, height = dims[0x10], dims[0x11]
        if not (math.isfinite(width) and math.isfinite(height)
                and width > 0 and height > 0):
            raise PopulateRefusal(
                "structure-ambiguous",
                f"malformed world dims: {width}x{height} must be finite "
                "and positive")
        if len(candidates) > 1:
            raise _inconsistent(f"{len(candidates)} c:103 chunks under the list root")
        if candidates:
            low, high = _outer_pair(candidates[0])
            if (low[0] != -width / 2 or low[1] != -height / 2
                    or high[0] != width / 2 or high[1] != height / 2):
                raise _inconsistent(
                    f"c:103 outer pair {low}/{high} does not equal "
                    f"-/+({width / 2}, {height / 2})")
        return width, height
    if not candidates:
        raise PopulateRefusal(
            "structure-ambiguous",
            "space extent unobservable: no header world dims and no c:103")
    if len(candidates) > 1:
        raise _inconsistent(f"{len(candidates)} c:103 chunks under the list root")
    low, high = _outer_pair(candidates[0])
    if high[0] != -low[0] or high[1] != -low[1]:
        raise _inconsistent(f"outer pair {low}/{high} is not an exact negation")
    extent = []
    for corner in high:
        doubled = 2.0 * corner
        if not math.isfinite(doubled) or abs(doubled) > F32_MAX:
            raise _inconsistent(f"doubled corner {corner} overflows binary32")
        extent.append(_f32(doubled))
    return extent[0], extent[1]


def preflight(ted, kind_assert=None) -> Preflight:
    """The design notes structural preflight, kind-generalized. Order: header structure -> --kind assertion -> unknown kind
    -> S1 gate for space -> object-list count (absent, or empty with E2
    off -> generation-unobservable FIRST) -> child validity -> generation gate.
    Returns Preflight(object_list, kind, list_root)."""
    kind = header_kind(ted)
    if kind_assert is not None and kind_assert != kind:
        raise PlanError(
            "kind-mismatch",
            f"--kind {kind_assert} contradicts the header kind "
            f"{kind or 'unknown'} (the header is the source of truth)")
    if kind is None:
        raise PopulateRefusal(
            "unsupported-kind", "header kind is neither land (1) nor space (2)")
    if kind == "space" and not ted_templates.S1_SPACE_TEMPLATES_VERIFIED:
        raise PopulateRefusal(
            "unsupported-kind",
            "space targets are not verified until S1 (space mint pilot)")
    lists = ted.find_all(OBJECT_LIST_PATH)
    if not lists:
        raise PopulateRefusal(
            "generation-unobservable",
            "cannot observe record generation: no c:102 object list")
    if len(lists) > 1:
        raise PopulateRefusal(
            "structure-ambiguous",
            f"expected exactly one c:102/c:1 object list, found {len(lists)}")
    obj_list = lists[0]
    if not isinstance(obj_list.body, ChunkBody):
        raise PopulateRefusal(
            "structure-ambiguous",
            "object list body did not decode as chunks")
    if not obj_list.body.children:
        # OBSERVED 2026-10-13: first LAND records match the editor save
        # (STORMTROOPER and REINFORCEMENT_POINT), as on SPACE. E2 still
        # gates the empty-list transplant; FIRST_RECORD_VERIFIED still
        # gates the real write in synthesize. An absent list refuses.
        if not E2_TRANSPLANT_VERIFIED:
            raise PopulateRefusal(
                "generation-unobservable",
                "cannot observe record generation: the object list is empty")
    for child in obj_list.body.children:
        if child.type_id != ted_templates.RECORD_TYPE:
            raise PopulateRefusal(
                "structure-ambiguous",
                f"object list child is c:{child.type_id:X}, not c:44C")
        if _record_shape_proven(child):
            continue  # a sealed record already found to pass the checks below
        if not isinstance(child.body, ChunkBody):
            raise PopulateRefusal(
                "structure-ambiguous",
                "object record body did not decode as chunks")
        c459s = [c for c in child.body.children if c.type_id == 0x459]
        if len(c459s) != 1 or not isinstance(c459s[0].body, ChunkBody):
            raise PopulateRefusal(
                "structure-ambiguous",
                f"expected exactly one chunk-bodied c:459 per record, "
                f"found {len(c459s)}")
        c4b0s = [c for c in c459s[0].body.children if c.type_id == 0x4B0]
        if len(c4b0s) != 1 or not isinstance(c4b0s[0].body, MiniBody):
            raise PopulateRefusal(
                "structure-ambiguous",
                f"expected exactly one mini-bodied c:4B0 per record, "
                f"found {len(c4b0s)}")
    if not E2_TRANSPLANT_VERIFIED:
        for child in obj_list.body.children:
            if not _is_modern_generation(child):
                raise PopulateRefusal(
                    "mixed-generation-unverified",
                    "existing records are not proven modern-generation and "
                    "the E2 transplant oracle has not passed")
    return Preflight(object_list=obj_list, kind=kind,
                     list_root=_locate_list_root(ted, obj_list))


def _record_shape(record) -> bool:
    """Whether a record passes preflight's per-record checks below its type:
    a chunk body holding exactly one chunk-bodied c:459 that holds exactly
    one mini-bodied c:4B0."""
    if not isinstance(record.body, ChunkBody):
        return False
    c459s = [c for c in record.body.children if c.type_id == 0x459]
    if len(c459s) != 1 or not isinstance(c459s[0].body, ChunkBody):
        return False
    c4b0s = [c for c in c459s[0].body.children if c.type_id == 0x4B0]
    return len(c4b0s) == 1 and isinstance(c4b0s[0].body, MiniBody)


_SHAPE = "ted_populate.record_shape"  # span-free memo keys
_SOLE_OBJECTID = "ted_populate.sole_objectid"


def _record_shape_proven(record) -> bool:
    """_record_shape of a sealed record, kept in its span-free memo (it reads
    types and bodies only); False for any other record, whose checks then
    run in full. A False only sends the caller to its own checks, which
    refuse."""
    memo = span_free_memo(record)
    if memo is None:
        return False
    shape = memo.get(_SHAPE)
    if shape is None:
        shape = memo[_SHAPE] = _record_shape(record)
    return shape


def allocate_ids(existing_ids, count, evidence=None):
    """The design notes: E3-gated. The numeric rule is NOT asserted in advance;
    until E3 pins it, production evidence is None and every placement
    refuses. Tests inject PlacementEvidence("max-plus-one"). Refuses
    object-id-exhausted at the u32 boundary rather than wrapping."""
    if evidence is None:
        evidence = E3_PLACEMENT_EVIDENCE
    if evidence is None or evidence.policy != "max-plus-one":
        raise PopulateRefusal(
            "placement-bookkeeping-unverified",
            "ID allocation and out-of-record placement bookkeeping are "
            "unverified (E3)")
    start = max(existing_ids, default=0) + 1
    if start + count - 1 > U32_MAX:
        raise PopulateRefusal(
            "object-id-exhausted",
            f"allocating {count} ids from {start} exceeds the u32 boundary")
    return list(range(start, start + count))


def _check_team_entry(entry, index):
    """One root c:2 child in the census-proven shape (every entry of the
    E3/S0 censuses and of the T0 corpus census, 3,339/3,339): a
    mini-bodied c:0B carrying exactly the four 4-byte minis
    0x0C/0x0D/0x0E/0x0F, else placement-bookkeeping-unverified."""
    if entry.type_id != _TEAM_ENTRY or not isinstance(entry.body, MiniBody):
        raise PopulateRefusal(
            "placement-bookkeeping-unverified",
            f"root c:2 child {index} is not a mini-bodied c:0B entry")
    for mini_id, size in _TEAM_MINIS:
        matches = [m for m in entry.body.minis if m.mini_id == mini_id]
        if len(matches) != 1 or len(matches[0].payload) != size:
            raise PopulateRefusal(
                "placement-bookkeeping-unverified",
                f"root c:2 entry {index} lacks exactly one {size}-byte "
                f"m:{mini_id:#04x}; the table shape is not the proven one")
    # The proven shape is EXACTLY the four minis (3,339/3,339 T0 corpus
    # entries; 3401/3401 at phase 1); anything else is a table we have no
    # evidence for.
    extras = [m.mini_id for m in entry.body.minis
              if m.mini_id not in _TEAM_MINI_IDS]
    if extras:
        raise PopulateRefusal(
            "placement-bookkeeping-unverified",
            f"root c:2 entry {index} carries unproven mini "
            f"m:{extras[0]:#04x}; the table shape is not the proven one")


def _team_table(ted):
    """The sole root c:2 team table in the census-proven shape (every
    child a mini-bodied c:0B carrying exactly the four proven minis), or a
    placement-bookkeeping-unverified refusal. Phase 2A creates the table
    only through _team_table_or_create (S2-gated); this helper still verifies
    exactly one existing table."""
    roots = [r for r in ted.roots if r.type_id == _TEAM_ROOT]
    if len(roots) != 1 or not isinstance(roots[0].body, ChunkBody):
        raise PopulateRefusal(
            "placement-bookkeeping-unverified",
            f"a team-owning class needs exactly one existing root c:2 team "
            f"table to append its entry to; found {len(roots)}")
    for index, entry in enumerate(roots[0].body.children):
        _check_team_entry(entry, index)
    return roots[0]


def _root_index(ted, node):
    for index, root in enumerate(ted.roots):
        if root is node:
            return index
    raise PopulateRefusal(
        "structure-ambiguous", "the object-list root is not a root chunk")


def _team_table_or_create(ted, list_root):
    """The design notes, the three table branches on the first
    team-owning job: (a) two or more root c:2 refuse; (b) none while
    S2_TABLE_CREATION_VERIFIED is False refuses; (c) none while True
    inserts an empty container root c:2 immediately before the
    object-list root. Exactly one takes the phase-1 shape check.
    Returns (table node, created)."""
    roots = [r for r in ted.roots if r.type_id == _TEAM_ROOT]
    if len(roots) > 1:
        raise PopulateRefusal(
            "placement-bookkeeping-unverified",
            f"a team-owning class needs exactly one root c:2 team table; "
            f"found {len(roots)}")
    if not roots:
        if not S2_TABLE_CREATION_VERIFIED:
            raise PopulateRefusal(
                "placement-bookkeeping-unverified",
                "a team-owning class needs a root c:2 team table and table "
                "creation is unverified until S2")
        created = ChunkNode(type_id=_TEAM_ROOT, raw_size_word=0x80000000,
                            body=ChunkBody([]), src_span=SrcSpan(0, 0))
        ted.roots.insert(_root_index(ted, list_root), created)
        return created, True
    return _team_table(ted), False


def _team_table_shape(ted):
    """Regeneration design sections 3 and 5 (step 2): the map's sole root
    c:2 in the proven shape, or None when the map has no root c:2. Two or
    more roots, an opaque sole root, or any child outside the proven shape
    refuse placement-bookkeeping-unverified -- the table is never rebuilt
    from a shape the census did not prove."""
    roots = [r for r in ted.roots if r.type_id == _TEAM_ROOT]
    if not roots:
        return None
    if len(roots) > 1:
        raise PopulateRefusal(
            "placement-bookkeeping-unverified",
            f"the team table cannot be rebuilt: {len(roots)} root c:2 "
            "chunks, expected at most one")
    if not isinstance(roots[0].body, ChunkBody):
        raise PopulateRefusal(
            "placement-bookkeeping-unverified",
            "the team table cannot be rebuilt: root c:2 is opaque (it did "
            "not decode as c:0B entries)")
    for index, entry in enumerate(roots[0].body.children):
        _check_team_entry(entry, index)
    return roots[0]


def _table_crcs(table):
    """The m:0x0D type CRCs of a shape-checked table (None -> empty)."""
    if table is None:
        return frozenset()
    return frozenset(
        struct.unpack("<I", m.payload)[0]
        for entry in table.body.children
        for m in entry.body.minis if m.mini_id == 0x0D)


def owner_crcs_for(index, table):
    """Section 3: the CRCs of TEAM_ASSIGNABLE_CLASSES, of every index
    template declaring team_entry true (the whole index), and of every
    entry of the map's shape-checked existing table. The union can add or
    renormalize entries; it never drops a class the editor or the index has
    already declared."""
    declared = frozenset(
        eaw_crc32(template.type_name)
        for template in index.templates.values() if template.team_entry)
    return TEAM_ASSIGNABLE_CRCS | declared | _table_crcs(table)


def _first_u32(minis, mini_id):
    """The roster decoder's rule (ted_objects): the first mini of the id
    with the right size, else None."""
    for m in minis:
        if m.mini_id == mini_id and len(m.payload) == 4:
            return struct.unpack("<I", m.payload)[0]
    return None


def _first_vec3(minis, mini_id):
    for m in minis:
        if m.mini_id == mini_id and len(m.payload) == 12:
            return struct.unpack("<fff", m.payload)
    return None


def _team_record_inputs(children):
    """Section 3 record reading: (objectid, type CRC, x, y) per record in
    list order, read with the roster decoder's rules -- objectid m:0x00,
    type CRC c:4B0 m:0x01, position m:0x04 (mirrors and rotation are not
    consulted). A record whose CRC or position does not decode, whose x or
    y is non-finite, or whose objectid occurs on more than one record
    refuses placement-bookkeeping-unverified."""
    out = []
    seen = set()
    for index, record in enumerate(children):
        # ted_objects' record decode: the same transform minis as
        # record_minis, the same first-of-id-and-size rule as _first_u32 and
        # _first_vec3, kept in a sealed record's span-free memo
        fields = ted_objects._record_fields(record)
        objectid, type_crc, position = (None, None, None) if fields is None else fields[:3]
        if objectid is None or type_crc is None or position is None:
            raise PopulateRefusal(
                "placement-bookkeeping-unverified",
                f"cannot rebuild the team table from record {index}: its "
                "objectid, type CRC or position does not decode")
        x, y = position[0], position[1]
        if not (math.isfinite(x) and math.isfinite(y)):
            raise PopulateRefusal(
                "placement-bookkeeping-unverified",
                f"cannot rebuild the team table from record {index}: its "
                "position x or y is not finite")
        if objectid in seen:
            raise PopulateRefusal(
                "placement-bookkeeping-unverified",
                f"cannot rebuild the team table from record {index}: "
                f"objectid {objectid} occurs on more than one record")
        seen.add(objectid)
        out.append((objectid, type_crc, x, y))
    return out


def table_classes_have_records(ted) -> bool:
    """Whether every type CRC in the map's root c:2 table also types an
    object record (vacuously true without a table).

    A rebuild keeps exactly the owner classes that have records, so on such
    a map no table class drops out of the section-3 owner set between
    calls. N one-object synthesize calls then equal one N-job call,
    provided each job's template comes from its own call's index and the
    indexes agree on every type name they share (merged into one): a class
    only a later call's index declares is declared by that call's own
    template too, so owning it from the start changes nothing. An
    entry whose class has no record is dropped by the first rebuild: a
    later one-object call no longer counts that class as owned, while one
    batched call still does. False also when the table or the records do
    not decode; one-object calls then meet that refusal themselves."""
    try:
        table_crcs = _table_crcs(_team_table_shape(ted))
        if not table_crcs:
            return True
        lists = ted.find_all(OBJECT_LIST_PATH)
        if len(lists) != 1 or not isinstance(lists[0].body, ChunkBody):
            return False
        records = _team_record_inputs(lists[0].body.children)
    except PopulateRefusal:
        return False
    return table_crcs <= {type_crc for _, type_crc, _, _ in records}


def _check_space_bounds(position, extent):
    """Inclusive binary32 bounds: |f32(x)| <= w/2 and
    |f32(y)| <= h/2; w/2 and h/2 are exact halves of binary32 values."""
    width, height = extent
    fx, fy = _f32(position[0]), _f32(position[1])
    if abs(fx) > width / 2 or abs(fy) > height / 2:
        raise PopulateRefusal(
            "position-outside-bounds",
            f"position ({fx}, {fy}) lies outside the space extent "
            f"+/-({width / 2}, {height / 2})")


def _team_denominators(ted):
    """(20 * width vertices, 20 * height vertices), cross-checked against
    the c:0 m:0x10/0x11 header world dims when the header carries them."""
    try:
        # The dimensions only, with read_height_grid's refusals: decoding
        # the samples cost 15 ms per call on a 249x249 map, twice a place.
        width, height = ted_terrain.height_grid_dims(ted)
    except ted_terrain.TerrainRefusal as exc:
        raise PopulateRefusal(exc.error_class, str(exc))
    wx = ted_terrain.CELL_WORLD_UNITS * width
    wy = ted_terrain.CELL_WORLD_UNITS * height
    header = ted.find_all(_HEADER_PATH)[0]
    dim_minis = [m for m in header.body.minis if m.mini_id in (0x10, 0x11)]
    if dim_minis:
        # Exactly one of each (a duplicated mini is an ambiguous header,
        # not a value to pick from) and both binary32.
        if (sorted(m.mini_id for m in dim_minis) != [0x10, 0x11]
                or any(len(m.payload) != 4 for m in dim_minis)):
            raise PopulateRefusal(
                "placement-bookkeeping-unverified",
                "header world dims (c:0 m:0x10/0x11) are malformed")
        dims = {m.mini_id: m.payload for m in dim_minis}
        hx = struct.unpack("<f", dims[0x10])[0]
        hy = struct.unpack("<f", dims[0x11])[0]
        if not (math.isfinite(hx) and math.isfinite(hy)):
            raise PopulateRefusal(
                "placement-bookkeeping-unverified",
                f"header world dims {hx}x{hy} are not finite")
        if abs(hx - wx) > 1e-3 or abs(hy - wy) > 1e-3:
            raise PopulateRefusal(
                "placement-bookkeeping-unverified",
                f"header world dims {hx}x{hy} do not equal 20 * grid "
                f"vertices {wx}x{wy}; team-entry denominators are ambiguous")
    return wx, wy


@dataclass(frozen=True)
class Frame:
    """Kind-conditional team-entry NORMALIZATION only;
    bounds and terrain are separate per-job checks. Two normalizations
    coexist (regeneration design section 4): ``normalize`` is the phase-1 /
    phase-2A rule every flag-off path uses; ``normalize_editor`` is the
    editor-1.6.1.8 rule the table rebuild and the flag-on gates use."""

    kind: str
    extent: tuple

    def normalize(self, x, y):
        """UNCHANGED phase-2A rule. LAND: origin-0 x / (20 * w_vertices)
        on the float64 input (phase-1 byte identity). SPACE: centred
        (f32(x) + w/2) / w on the binary32 value written."""
        wx, wy = self.extent
        if self.kind == "space":
            return (_f32(x) + wx / 2) / wx, (_f32(y) + wy / 2) / wy
        return x / wx, y / wy

    def normalize_editor(self, x, y):
        """The editor-1.6.1.8 rule (T0: 16/16 space saves, 3/3 + 174/174 +
        86/86 land captures bit-exact): binary32 steps rounded to nearest
        on the binary32 value the record stores. LAND f32(f32(x) / w);
        SPACE f32(f32(f32(x) + w/2) / w) with the half computed in float64
        from the binary32 extent -- exact for every normal binary32 w; a
        subnormal half refuses structure-ambiguous. Both results are
        clamped to [0, 1] after binary32 rounding (FUN_140078cc0).
        In-range bits, including -0.0, survive; packing with <f is exact."""
        wx, wy = self.extent
        xs, ys = _f32(x), _f32(y)
        if self.kind == "space":
            half_x, half_y = wx / 2, wy / 2
            if abs(half_x) < _F32_MIN_NORMAL or abs(half_y) < _F32_MIN_NORMAL:
                raise PopulateRefusal(
                    "structure-ambiguous",
                    f"space extent half ({half_x}, {half_y}) is subnormal "
                    "in binary32; the editor arithmetic is undefined there")
            fractions = (_f32(_f32(xs + half_x) / wx),
                         _f32(_f32(ys + half_y) / wy))
        else:
            fractions = (_f32(xs / wx), _f32(ys / wy))
        return tuple(0.0 if v < 0 else 1.0 if v > 1 else v for v in fractions)


def frame_for_kind(kind, ted, extent=None) -> Frame:
    """Build the frame lazily on the first team-owning job. SPACE callers
    pass the derived space_extent(ted, list_root); LAND derives
    _team_denominators(ted). A missing SPACE extent or a supplied LAND
    extent is a programming error (ValueError), never a refusal."""
    if kind == "space":
        if extent is None:
            raise ValueError("the space frame requires the derived extent")
        return Frame("space", (float(extent[0]), float(extent[1])))
    if kind == "land":
        if extent is not None:
            raise ValueError("the land frame derives its own denominators")
        return Frame("land", _team_denominators(ted))
    raise ValueError(f"unknown map kind {kind!r}")


def _gate_frame(ted, obj_list) -> Frame:
    """Gate-side frame from the gate's OWN parsed tree, derived only when
    a team placement is validated: header kind (None
    is a header failure), list root by identity, extent, frame."""
    kind = header_kind(ted)
    if kind is None:
        raise PopulateRefusal(
            "structure-ambiguous", "header kind is neither land nor space")
    if kind == "land":
        return frame_for_kind("land", ted)
    list_root = _locate_list_root(ted, obj_list)
    return frame_for_kind("space", ted, extent=space_extent(ted, list_root))


def _team_entry_payloads(objectid, type_crc, position, frame):
    u, v = frame.normalize(position[0], position[1])
    return {0x0C: struct.pack("<I", objectid),
            0x0D: struct.pack("<I", type_crc),
            0x0E: struct.pack("<f", u),
            0x0F: struct.pack("<f", v)}


def _team_entry_node(payloads):
    minis = [MiniNode(mini_id=mini_id, payload=payloads[mini_id],
                      rel_span=RelSpan(0, 0))
             for mini_id, _ in _TEAM_MINIS]
    return ChunkNode(type_id=_TEAM_ENTRY, raw_size_word=0,
                     body=MiniBody(minis), src_span=SrcSpan(0, 0))


def _rebuilt_entry_payloads(objectid, type_crc, x, y, frame):
    """The four proven payloads of a rebuilt entry, in mini order, with the
    editor arithmetic (regeneration design section 4)."""
    u, v = frame.normalize_editor(x, y)
    return {0x0C: struct.pack("<I", objectid),
            0x0D: struct.pack("<I", type_crc),
            0x0E: struct.pack("<f", u),
            0x0F: struct.pack("<f", v)}


class RebuiltTable(NamedTuple):
    """What rebuild_team_table did: the root c:2 now carrying the entries
    (None when the map has none and needs none), whether this call
    inserted it, and the entry nodes in list order."""

    root: object          # ChunkNode | None
    created: bool
    entries: tuple        # ChunkNode per rebuilt entry


def rebuild_team_table(ted, frame, owner_crcs) -> RebuiltTable:
    """Regeneration design section 3: rebuild the root c:2 team table from
    the object list, in place. One entry per record whose type CRC is in
    ``owner_crcs``, in list order, editor arithmetic. No root and no entry
    -> (None, False, ()); no root and entries -> a new container root
    inserted immediately before the object-list root; the sole proven root
    -> its children replaced (bit 31 carried verbatim); an existing root
    whose rebuild would be EMPTY is removed. ``frame`` may be None only
    when no record is team-assignable (the caller's trigger); an owner
    record without a frame is a programming error."""
    table = _team_table_shape(ted)
    lists = ted.find_all(OBJECT_LIST_PATH)
    if len(lists) != 1 or not isinstance(lists[0].body, ChunkBody):
        raise PopulateRefusal(
            "structure-ambiguous",
            "the team table needs exactly one chunk-bodied c:102/c:1 "
            "object list to rebuild from")
    entries = []
    for objectid, type_crc, x, y in _team_record_inputs(lists[0].body.children):
        if type_crc not in owner_crcs:
            continue
        if frame is None:
            raise ValueError(
                "rebuild_team_table needs a frame when a record is "
                "team-assignable (the caller evaluates the trigger)")
        entries.append(_team_entry_node(
            _rebuilt_entry_payloads(objectid, type_crc, x, y, frame)))
    entries = tuple(entries)
    if not entries:
        if table is not None:
            # DECOMPILED 2026-10-13: FUN_140078cc0 emits c:2 only
            # when at least one entry exists.
            ted.roots.remove(table)
        return RebuiltTable(None, False, ())
    if table is None:
        list_root = _locate_list_root(ted, lists[0])
        table = ChunkNode(type_id=_TEAM_ROOT, raw_size_word=0x80000000,
                          body=ChunkBody(list(entries)), src_span=SrcSpan(0, 0))
        # With the flag on, this creation path is unconditional (spec section
        # 3) and supersedes the S2_TABLE_CREATION_VERIFIED gate of
        # _team_table_or_create; the two flags roll over together on a new
        # editor binary.
        ted.roots.insert(_root_index(ted, list_root), table)
        return RebuiltTable(table, True, entries)
    table.body.children[:] = list(entries)
    return RebuiltTable(table, False, entries)


def _entry_bytes(entry):
    """The serialized bytes of one c:0B entry node -- its framing word plus
    its minis -- exactly as TedFile.to_bytes(use_cache=False) emits them
    (the node re-encoded on its own)."""
    return TedFile(roots=[entry], tail=b"", degradations=[]).to_bytes(
        use_cache=False)


def expected_team_table(rebuilt):
    """objectid -> serialized entry bytes of a rebuilt table; empty when no
    root was written. The editor gate's ``expected_table``."""
    out = {}
    for entry in rebuilt.entries:
        objectid = _first_u32(entry.body.minis, 0x0C)
        out[objectid] = _entry_bytes(entry)
    return out


@dataclass(frozen=True)
class PlacedRecord:
    type_name: str
    type_crc: int
    objectid: int
    position: tuple  # (x, y, z) float64 inputs; compare through f32 packs
    rotation: tuple
    # Flag off: the template's declaration (E3: an entry was appended for
    # it). Flag on: type_crc in owner_crcs, which the contradiction check
    # keeps equal to the declaration.
    team_entry: bool = False


@dataclass(frozen=True)
class StagedResult:
    staged_bytes: bytes
    placed: tuple     # PlacedRecord per appended record, placement order
    prior_count: int  # object-list children before the append
    # root c:2 entries before, if sole (flag off; None flag on)
    prior_team_count: int | None = None
    table_created: bool = False  # synthesis inserted root c:2 and reached serialization
    # rebuilt entry count (flag on; None flag off)
    team_entries: int | None = None
    # objectid -> serialized c:0B bytes (flag on; None flag off)
    expected_table: dict | None = None
    # The gates' one fresh parse of staged_bytes. Callers may reuse it (for
    # example as the next call's ``tree``) but must never mutate it.
    staged_tree: TedFile | None = field(default=None, compare=False, repr=False)


def _f32x3(vec) -> bytes:
    return struct.pack("<fff", *vec)


def _record_objectid_payloads(children):
    ids = []
    for child in children:
        memo = span_free_memo(child)
        objectid = None if memo is None else memo.get(_SOLE_OBJECTID)
        if objectid is not None:
            ids.append(objectid)  # this sealed record's id, read below before
            continue
        minis = ted_templates.record_minis(child)
        matches = [m for m in minis if m.mini_id == 0x00]
        if len(matches) != 1 or len(matches[0].payload) != 4:
            raise PopulateRefusal(
                "structure-ambiguous",
                "object record lacks exactly one 4-byte id mini (m:0x00)")
        objectid = struct.unpack("<I", matches[0].payload)[0]
        if memo is not None:
            memo[_SOLE_OBJECTID] = objectid
        ids.append(objectid)
    return ids


# What synthesis mutates: the object-list path (append, bit 31), the root
# c:2 team table, the root c:0 header's m:0x12 and root c:3 (both via
# ted_base_positions.apply). A supplied tree is privatised along these
# before anything reads it, so preflight's identities are the view's own.
_SYNTHESIS_OWNED_PATHS = (OBJECT_LIST_PATH, (("c", _TEAM_ROOT),),
                          (("c", 0x00),), (("c", 0x03),))


def synthesize(map_bytes, resolved, index, *, evidence=None,
               kind_assert=None, dry_run=False, tree=None,
               verify="full") -> StagedResult:
    """The pure synthesis/write transaction core: one
    in-memory tree, one forced re-encode, gates
    on the staged bytes. Raises PlanError (exit 2), PopulateRefusal or
    NoTemplate (exit 1), or TedParseError (unreadable map, exit 2). Never
    touches files.

    ``dry_run`` exempts the FIRST_RECORD_VERIFIED write flag of design
    section 5.1, exactly as the terrain verbs exempt theirs; it changes
    nothing else (no other flag on this path is a write flag).

    ``tree`` is an optional ``parse(map_bytes)`` the caller already holds.
    Synthesis then works on a copy-on-write view of it and leaves it exactly
    as parsed, so the input is not parsed again. It is used only if
    ``ted_format.can_reuse(tree, map_bytes)`` (a sealed tree of these bytes
    at once, any other only after a full check); otherwise the bytes are
    parsed. The staged bytes are always
    parsed afresh, once, for both gates (kernel_gate's re-parse is the
    deliberate validation that the output reads back); the result carries
    that parse as ``staged_tree``.

    ``verify="local"`` (RT5) skips that re-encode and re-parse when ``tree``
    is a sealed parse of ``map_bytes``: the staged bytes are built from the
    edited copy-on-write view (``ted_format.restage``: every untouched node
    a slice of ``map_bytes``, every new or changed node encoded and proven
    to frame and re-decode), and ``staged_tree`` is that view, re-spanned
    and sealed, with ``deferred_verification`` set. Both gates still run on
    it (degradation count, registry readback); the caller must run
    ``ted_edit.verify_full(staged_bytes, staged_tree)`` before relying on
    the bytes. When the view is not one restage can prove, or ``tree`` is
    not sealed, the full path runs and the flag is False."""
    if verify not in ("full", "local"):
        raise ValueError(f"verify must be 'full' or 'local', not {verify!r}")
    if tree is not None and not can_reuse(tree, map_bytes):
        # Synthesise from the bytes, never from a tree that says otherwise
        # (a sealed parse of them is taken at once, any other tree only
        # after ted_format.tree_represents proves it their parse).
        tree = None
    if tree is None:
        source = ted = parse(map_bytes)
    else:
        source, view = tree, CopyOnWrite(tree)
        for path in _SYNTHESIS_OWNED_PATHS:
            view.own_all(path)
        ted = view.tree
    pre = preflight(ted, kind_assert=kind_assert)
    obj_list, kind, list_root = pre.object_list, pre.kind, pre.list_root
    prior_count = len(obj_list.body.children)
    if prior_count == 0 and resolved and not dry_run \
            and not FIRST_RECORD_VERIFIED:
        # Design section 5.1: the first record on an empty list is the one
        # case that writes bit 31 on the list's size word. A reset flag
        # requires the first-record evidence gate again.
        raise PopulateRefusal(
            "first-record-unverified",
            "placing the FIRST record on an empty object list is unverified "
            "(P3-0a/P3-1/P3-2 pending); use --dry-run")
    existing_ids = _record_objectid_payloads(obj_list.body.children)
    ids = allocate_ids(existing_ids, len(resolved), evidence=evidence)
    regen = TEAM_TABLE_REGENERATION_VERIFIED
    team_roots = [r for r in ted.roots if r.type_id == _TEAM_ROOT]
    prior_team_count = (
        len(team_roots[0].body.children)
        if len(team_roots) == 1 and isinstance(team_roots[0].body, ChunkBody)
        else None)
    team_table = None
    frame = None
    extent = None          # SPACE extent, derived at the first bounds check
    table_created = False
    owner_crcs = None
    team_entries = None
    expected = None
    grid = None            # the heightfield, read at the first terrain job
    if regen:
        # Regeneration design section 5, steps 2 and 3: the shape check
        # before any placement (no record is placed on a map whose table
        # cannot be rebuilt), then the owner union.
        prior_team_count = None
        owner_crcs = owner_crcs_for(index, _team_table_shape(ted))

    placed = []
    for placement_job, objectid in zip(resolved, ids):
        template = ted_templates.get_template(index, placement_job.type_name)
        if template.kind != kind:
            raise PopulateRefusal(
                "template-kind-mismatch",
                f"template {template.type_name} was minted on a "
                f"{template.kind} map; the target is {kind}")
        type_crc = eaw_crc32(placement_job.type_name)
        if regen and not template.team_entry and type_crc in owner_crcs:
            # Step 4c: the index contradicts the census or the map.
            raise PopulateRefusal(
                "placement-bookkeeping-unverified",
                f"template {template.type_name} declares team_entry false "
                "but its class is team-assignable (pinned census, index or "
                "the map's table); re-mint the index or revise "
                "TEAM_ASSIGNABLE_CLASSES")
        z = placement_job.z
        if z == "terrain":
            if kind == "space":
                raise PopulateRefusal(
                    "terrain-unavailable",
                    "space maps carry no heightfield; z: terrain is "
                    "unavailable, use a numeric z")
            try:
                # ted_terrain.terrain_z, reading the unchanged grid once.
                if grid is None:
                    grid = ted_terrain.read_height_grid(ted)
                z = ted_terrain.sample_height(grid, *ted_terrain.world_to_grid(
                    grid, placement_job.x, placement_job.y))
            except ted_terrain.TerrainRefusal as exc:
                raise PopulateRefusal(exc.error_class, str(exc))
        position = (placement_job.x, placement_job.y, float(z))
        for value in position + placement_job.rotate:
            _check_f32(value, "synthesized transform value")
        if kind == "space":
            if extent is None:
                extent = space_extent(ted, list_root)
            _check_space_bounds(position, extent)
        _, record = ted_templates.parse_record(template.record_bytes)
        payloads = {
            0x00: struct.pack("<I", objectid),
            0x04: _f32x3(position),
            0x15: _f32x3(position),
            0x05: _f32x3(placement_job.rotate),
            0x12: _f32x3(placement_job.rotate),
        }
        for m in ted_templates.record_minis(record):
            if m.mini_id in payloads:
                m.payload = payloads[m.mini_id]
        obj_list.body.children.append(record)
        if regen:
            team_entry = type_crc in owner_crcs
        else:
            team_entry = template.team_entry
            if template.team_entry:
                # E3 bookkeeping (flag off): the team entry is appended at
                # the table END, mirroring the record appended at the list
                # END.
                if team_table is None:
                    team_table, created = _team_table_or_create(ted, list_root)
                    if created:
                        table_created = True
                        prior_team_count = 0
                    frame = frame_for_kind(
                        kind, ted, extent=extent if kind == "space" else None)
                team_table.body.children.append(_team_entry_node(
                    _team_entry_payloads(objectid, type_crc, position, frame)))
        placed.append(PlacedRecord(
            type_name=placement_job.type_name,
            type_crc=type_crc,
            objectid=objectid, position=position,
            rotation=placement_job.rotate,
            team_entry=team_entry))

    if prior_count == 0 and placed:
        # Design section 5.1 (F1 + F7): the editor's first object turns the
        # empty list's size word from `01000000 00000000` into
        # `01000000 <len>|0x80000000`. `_encode_chunk` recomputes the length
        # and carries bit 31 of `raw_size_word` verbatim, so the bit must be
        # set here, on the live node. Scoped to `prior_count == 0`: nothing
        # measures bit 31 on a list that already had children.
        obj_list.raw_size_word |= 0x80000000

    if regen:
        # Step 6: the frame trigger (a record CRC in the owner set), then
        # one rebuild. The SPACE extent is reused from the jobs' bounds
        # checks or derived here when no job derived one.
        inputs = _team_record_inputs(obj_list.body.children)
        if any(type_crc in owner_crcs for _, type_crc, _, _ in inputs):
            if kind == "space" and extent is None:
                extent = space_extent(ted, list_root)
            frame = frame_for_kind(
                kind, ted, extent=extent if kind == "space" else None)
        rebuilt = rebuild_team_table(ted, frame, owner_crcs)
        table_created = rebuilt.created
        team_entries = len(rebuilt.entries)
        expected = expected_team_table(rebuilt)

    ted_base_positions.apply(ted)
    try:
        restaged = (restage(view, map_bytes)
                    if verify == "local" and tree is not None else None)
    except TreeMismatch as exc:
        raise PopulateRefusal(
            "kernel-gate", f"the supplied tree is not the parse of the map bytes: {exc}")
    if restaged is None:
        staged = ted.to_bytes(use_cache=False)
    else:
        staged = restaged[0]
    try:
        # ``source`` is only read for its degradation count, recorded at
        # parse time and untouched by synthesis.
        staged_tree = kernel_gate(source, staged if restaged is None else restaged[1])
        if regen:
            registry_gate(staged_tree, tuple(placed), prior_count,
                          owner_crcs=owner_crcs)
        else:
            registry_gate(staged_tree, tuple(placed), prior_count,
                          prior_team_count=prior_team_count)
    except PopulateRefusal as exc:
        # The receipt contract reports per-placement outcomes even when a
        # gate refuses: the staged records and ids existed before the
        # gate failed. promoted=false marks them as never landing.
        exc.placed = tuple(placed)
        exc.table_created = table_created
        exc.team_entries = team_entries
        raise
    return StagedResult(staged_bytes=staged, placed=tuple(placed),
                        prior_count=prior_count,
                        prior_team_count=prior_team_count,
                        table_created=table_created,
                        team_entries=team_entries,
                        expected_table=expected,
                        staged_tree=staged_tree)


def kernel_gate(original_bytes, staged_bytes) -> TedFile:
    """Gate 1: staged output re-parses; degradation count
    unchanged (the forced re-encode already guarantees size-word
    integrity by construction). Either argument may instead be a tree
    already parsed from those bytes (apply_edits passes its own parses).
    Returns the staged tree, for later gates to read instead of parsing
    the same bytes again."""
    before = (original_bytes if isinstance(original_bytes, TedFile)
              else parse(original_bytes))
    try:
        # Sealed: the tree is returned for later gates and callers to read
        # (synthesize publishes it), and a sealed tree is reused as it is.
        after = (staged_bytes if isinstance(staged_bytes, TedFile)
                 else parse(staged_bytes, sealed=True))
    except TedParseError as exc:
        raise PopulateRefusal(
            "kernel-gate", f"staged bytes do not re-parse: {exc}")
    if len(after.degradations) != len(before.degradations):
        raise PopulateRefusal(
            "kernel-gate",
            f"degradation count changed: {len(before.degradations)} -> "
            f"{len(after.degradations)}")
    return after


def registry_gate(staged_bytes, placed, prior_count,
                  prior_team_count=None, owner_crcs=None) -> None:
    """Gate 2: typed-view roster readback (requested type
    CRC, unique ids, position/rotation round-trip) PLUS the mandatory raw
    readback of ALL FIVE rewritten minis with both mirror equalities, PLUS
    the E3 team-entry readback (every placed record's has_team_entry equals
    its template's declaration). Two exclusive table modes: with
    ``prior_team_count`` (flag off, phase 2A) the root c:2 table grew by
    exactly the team placements, appended in order with the proven
    payloads; with ``owner_crcs`` (TEAM_TABLE_REGENERATION_VERIFIED on) the
    whole table is recomputed from this gate's own roster and must match
    entry by entry. Passing both is a programming error. ``staged_bytes``
    may instead be the tree kernel_gate parsed from them; the gate only
    reads it."""
    if prior_team_count is not None and owner_crcs is not None:
        raise ValueError(
            "registry_gate takes prior_team_count (flag off) or owner_crcs "
            "(flag on), never both")
    ted = (staged_bytes if isinstance(staged_bytes, TedFile)
           else parse(staged_bytes))
    try:
        # objects_roster's reads and refusals, as rows
        roster, team = ted_objects.roster_fields(ted)
    except ted_objects.ObjectError as exc:
        raise PopulateRefusal("registry-gate", f"roster readback failed: {exc}")
    ids = [objectid for objectid, _, _, _ in roster]
    if len(ids) != len(set(ids)):
        raise PopulateRefusal(
            "registry-gate", "object ids are not unique across the map")
    by_id = {fields[0]: fields for fields in roster}
    lists = ted.find_all(OBJECT_LIST_PATH)
    if len(lists) != 1:
        raise PopulateRefusal(
            "registry-gate", "staged object list is not unique")
    if prior_count == 0 and placed \
            and not lists[0].raw_size_word & 0x80000000:
        # Design section 5.1's ONE readback clause, scoped to the empty-list
        # case: the editor's first record sets bit 31 on the list's size word
        # (F1). It is NOT asserted on a list that already had children --
        # nothing measures the bit there, and this gate runs on every
        # populate and object create of either kind.
        raise PopulateRefusal(
            "registry-gate",
            "the staged object list took its first record without setting "
            "bit 31 on its size word")
    children = lists[0].body.children
    if len(children) != prior_count + len(placed):
        raise PopulateRefusal(
            "registry-gate",
            f"object list has {len(children)} children; expected "
            f"{prior_count + len(placed)}")
    appended = children[prior_count:]
    for record, expect in zip(appended, placed):
        minis = ted_templates.record_minis(record)

        def payload(mini_id):
            matches = [m for m in minis if m.mini_id == mini_id]
            if len(matches) != 1:
                raise PopulateRefusal(
                    "registry-gate",
                    f"object {expect.objectid}: expected exactly one "
                    f"m:{mini_id:#04x}")
            return matches[0].payload

        # Within the per-record loop the raw five-mini readback runs
        # before the typed-view checks, so a corrupted mini refuses on
        # its own named branch. Roster decode and the global id
        # uniqueness check above necessarily precede this loop.
        if payload(0x00) != struct.pack("<I", expect.objectid):
            raise PopulateRefusal(
                "registry-gate",
                f"object {expect.objectid}: m:0x00 id readback mismatch")
        if payload(0x04) != _f32x3(expect.position):
            raise PopulateRefusal(
                "registry-gate",
                f"object {expect.objectid}: m:0x04 position readback mismatch")
        if payload(0x15) != payload(0x04):
            raise PopulateRefusal(
                "registry-gate",
                f"object {expect.objectid}: m:0x15 is not byte-equal to "
                "m:0x04")
        if payload(0x05) != _f32x3(expect.rotation):
            raise PopulateRefusal(
                "registry-gate",
                f"object {expect.objectid}: m:0x05 rotation readback mismatch")
        if payload(0x12) != payload(0x05):
            raise PopulateRefusal(
                "registry-gate",
                f"object {expect.objectid}: m:0x12 is not byte-equal to "
                "m:0x05")
        obj = by_id.get(expect.objectid)
        if obj is None:
            raise PopulateRefusal(
                "registry-gate",
                f"placed object {expect.objectid} is not readable back")
        objectid, type_crc, position, rotation = obj
        if type_crc != expect.type_crc:
            raise PopulateRefusal(
                "registry-gate",
                f"object {expect.objectid} reads back type CRC "
                f"{type_crc:#010x}, not the requested "
                f"{expect.type_crc:#010x}")
        if _f32x3(position) != _f32x3(expect.position) \
                or _f32x3(rotation) != _f32x3(expect.rotation):
            raise PopulateRefusal(
                "registry-gate",
                f"object {expect.objectid} position/rotation does not "
                "round-trip through the registry codecs")
        has_team_entry = objectid in team
        if has_team_entry != expect.team_entry:
            raise PopulateRefusal(
                "registry-gate",
                f"object {expect.objectid}: team entry readback "
                f"{has_team_entry} contradicts the template "
                f"declaration {expect.team_entry}")

    team_placed = [p for p in placed if p.team_entry]
    if prior_team_count is not None:
        entries = ted.find_all((("c", _TEAM_ROOT), ("c", _TEAM_ENTRY)))
        if len(entries) != prior_team_count + len(team_placed):
            raise PopulateRefusal(
                "registry-gate",
                f"root c:2 team table has {len(entries)} entries; expected "
                f"{prior_team_count + len(team_placed)}")
        if team_placed:
            frame = _gate_frame(ted, lists[0])
            for entry, expect in zip(entries[prior_team_count:], team_placed):
                want = _team_entry_payloads(
                    expect.objectid, expect.type_crc, expect.position, frame)
                got = {m.mini_id: m.payload for m in entry.body.minis}
                for mini_id, payload in want.items():
                    if got.get(mini_id) != payload:
                        raise PopulateRefusal(
                            "registry-gate",
                            f"object {expect.objectid}: team entry "
                            f"m:{mini_id:#04x} readback mismatch")
    if owner_crcs is not None:
        _registry_gate_rebuilt_table(ted, lists[0], owner_crcs)


def _registry_gate_rebuilt_table(ted, obj_list, owner_crcs) -> None:
    """Flag-on gate 2 (regeneration design section 6): recompute the
    expected table from the gate's OWN roster -- gate-side frame,
    normalize_editor, list order, the section-3 decoding rules -- and
    require the staged table to equal it: the same entry count and, entry
    by entry, the same four payloads byte for byte. No root c:2 when the
    expectation is empty; otherwise the sole root c:2, immediately before
    the object-list root, bit 31 set."""
    try:
        records = _team_record_inputs(obj_list.body.children)
    except PopulateRefusal as exc:
        raise PopulateRefusal(
            "registry-gate",
            f"staged records do not decode for the team table: {exc}") from exc
    owners = [r for r in records if r[1] in owner_crcs]
    roots = [r for r in ted.roots if r.type_id == _TEAM_ROOT]
    if not owners:
        if roots:
            raise PopulateRefusal(
                "registry-gate",
                f"staged map carries {len(roots)} root c:2 but no record is "
                "team-assignable")
        return
    if len(roots) != 1 or not isinstance(roots[0].body, ChunkBody):
        raise PopulateRefusal(
            "registry-gate",
            f"staged map has {len(roots)} root c:2 chunks; expected exactly "
            "one chunk-bodied table")
    root = roots[0]
    if not root.raw_size_word & 0x80000000:
        raise PopulateRefusal(
            "registry-gate", "staged root c:2 lacks the container bit")
    index = _root_index(ted, root)
    list_root = _locate_list_root(ted, obj_list)
    if index + 1 >= len(ted.roots) or ted.roots[index + 1] is not list_root:
        raise PopulateRefusal(
            "registry-gate",
            "staged root c:2 is not immediately before the object-list root")
    # Frame derivation runs only after root count/container-bit/position are
    # proven, so a wrong root count reports "root c:2 chunks" before any
    # frame-derivation refusal can fire.
    frame = _gate_frame(ted, obj_list)
    expected = [_rebuilt_entry_payloads(objectid, type_crc, x, y, frame)
                for objectid, type_crc, x, y in owners]
    entries = root.body.children
    if len(entries) != len(expected):
        raise PopulateRefusal(
            "registry-gate",
            f"root c:2 team table has {len(entries)} entries; the rebuild "
            f"expects {len(expected)}")
    for position, (entry, want) in enumerate(zip(entries, expected)):
        if entry.type_id != _TEAM_ENTRY or not isinstance(entry.body, MiniBody):
            raise PopulateRefusal(
                "registry-gate",
                f"root c:2 child {position} is not a mini-bodied c:0B entry")
        # Exactly the four proven minis, in the pinned order, 4 bytes each:
        # an extra, duplicated or reordered mini is not the rebuilt entry
        # even when the four payloads can be found. Deliberately
        # order-SENSITIVE (unlike _editor_entry_shape_or_refuse) -- this
        # gate checks OUR OWN rebuild output, which is pinned-order by
        # construction, so it is not the shared helper.
        shape = [(m.mini_id, len(m.payload)) for m in entry.body.minis]
        if shape != list(_TEAM_MINIS):
            raise PopulateRefusal(
                "registry-gate",
                f"root c:2 entry {position} is not the ordered four-mini "
                f"shape: {shape}")
        for m in entry.body.minis:
            if m.payload != want[m.mini_id]:
                raise PopulateRefusal(
                    "registry-gate",
                    f"root c:2 entry {position}: m:{m.mini_id:#04x} does not "
                    "equal the rebuilt payload")


def editor_survival_check(after_bytes, placed, expected_table=None) -> None:
    """Gate 3 semantic-survival core: every placed record
    still present with its id/type/position, the REQUESTED rotation, and
    mirror m:0x12 byte-equal to m:0x05. Byte-identity is NOT the bar --
    the editor legitimately rewrites pointer minis on save. Table check:
    without ``expected_table`` (flag off) the phase-1 per-placement entry
    survival; with it (TEAM_TABLE_REGENERATION_VERIFIED on) the fidelity
    check of the regeneration design section 6 -- root topology, then the
    resaved entries equal the staged entries as complete serialized c:0B
    bytes keyed by objectid (inter-entry order excluded)."""
    try:
        ted = parse(after_bytes)
        roster = ted_objects.objects_roster(ted)
    except (TedParseError, ted_objects.ObjectError) as exc:
        raise PopulateRefusal(
            "editor-gate", f"editor resave is unreadable: {exc}")
    by_id = {obj.objectid: obj for obj in roster}
    lists = ted.find_all(OBJECT_LIST_PATH)
    if len(lists) != 1:
        raise PopulateRefusal(
            "editor-gate", "editor resave object list is not unique")
    minis_by_id = {}
    for child in lists[0].body.children:
        minis = ted_templates.record_minis(child)
        if minis is None:
            continue
        matches = [m for m in minis if m.mini_id == 0x00]
        if len(matches) == 1 and len(matches[0].payload) == 4:
            minis_by_id[struct.unpack("<I", matches[0].payload)[0]] = minis
    for expect in placed:
        obj = by_id.get(expect.objectid)
        minis = minis_by_id.get(expect.objectid)
        if obj is None or minis is None:
            raise PopulateRefusal(
                "editor-gate",
                f"placed object {expect.objectid} is missing after the "
                "editor warm-save")
        if obj.type_crc != expect.type_crc:
            raise PopulateRefusal(
                "editor-gate",
                f"object {expect.objectid} type changed in the editor save")
        if _f32x3(obj.position) != _f32x3(expect.position):
            raise PopulateRefusal(
                "editor-gate",
                f"object {expect.objectid} position changed in the editor "
                "save")
        if _f32x3(obj.rotation) != _f32x3(expect.rotation):
            raise PopulateRefusal(
                "editor-gate",
                f"object {expect.objectid} rotation did not survive the "
                "editor save")
        rot = [m.payload for m in minis if m.mini_id == 0x05]
        mirror = [m.payload for m in minis if m.mini_id == 0x12]
        if len(rot) != 1 or len(mirror) != 1 or mirror[0] != rot[0]:
            raise PopulateRefusal(
                "editor-gate",
                f"object {expect.objectid}: m:0x12 mirror is not byte-equal "
                "to m:0x05 after the editor save")
    if expected_table is None:
        _team_entries_survived(ted, placed, lists[0])
    else:
        _team_table_fidelity(ted, lists[0], expected_table)


def _editor_entry_shape_or_refuse(entry, index):
    """Shared order-insensitive four-mini entry shape check used by both
    _team_entries_after_editor and _team_table_fidelity: refuse unless
    ``entry`` is a mini-bodied c:0B child carrying exactly the four proven
    minis, in any order. (The order-SENSITIVE check in
    _registry_gate_rebuilt_table is deliberately separate -- see the
    comment there.)"""
    if (entry.type_id != _TEAM_ENTRY
            or not isinstance(entry.body, MiniBody)):
        raise PopulateRefusal(
            "editor-gate",
            f"root c:2 child {index} after the editor save is not a "
            "mini-bodied c:0B entry (unproven table shape)")
    ids = [m.mini_id for m in entry.body.minis]
    sizes = {m.mini_id: len(m.payload) for m in entry.body.minis}
    if (sorted(ids) != sorted(_TEAM_MINI_IDS)
            or any(sizes[mid] != size for mid, size in _TEAM_MINIS)):
        raise PopulateRefusal(
            "editor-gate",
            f"root c:2 entry {index} after the editor save is not "
            "the proven four-mini shape")


def _team_entries_after_editor(ted):
    """objectid -> list of (type CRC, x, y) for every root c:2/c:0B entry
    in the editor's resave. The editor keeps a proven table proven (replay
    oracle: 0 sites), so any child that is not EXACTLY the four proven
    minis is an editor-gate refusal, never skipped — a malformed entry
    could otherwise hide bookkeeping for a placed object."""
    entries = {}
    for root in ted.roots:
        if root.type_id != _TEAM_ROOT or not isinstance(root.body, ChunkBody):
            continue
        for index, entry in enumerate(root.body.children):
            _editor_entry_shape_or_refuse(entry, index)
            minis = {m.mini_id: m.payload for m in entry.body.minis}
            objectid = struct.unpack("<I", minis[0x0C])[0]
            entries.setdefault(objectid, []).append((
                struct.unpack("<I", minis[0x0D])[0],
                struct.unpack("<f", minis[0x0E])[0],
                struct.unpack("<f", minis[0x0F])[0]))
    return entries


def _team_entries_survived(ted, placed, obj_list) -> None:
    """Every team placement keeps exactly one entry whose type CRC and
    normalized position still describe it; no other placement gained one.
    The frame comes from the resave's OWN tree and is derived only when a
    team placement is validated."""
    entries = _team_entries_after_editor(ted)
    frame = None
    for expect in placed:
        found = entries.get(expect.objectid, [])
        if not expect.team_entry:
            if found:
                raise PopulateRefusal(
                    "editor-gate",
                    f"object {expect.objectid}: unexpected root c:2 team "
                    "entry after the editor save (not a team-owning class)")
            continue
        if len(found) != 1:
            raise PopulateRefusal(
                "editor-gate",
                f"object {expect.objectid}: expected exactly one root c:2 "
                f"team entry after the editor save, found {len(found)}")
        if frame is None:
            try:
                frame = _gate_frame(ted, obj_list)
            except PopulateRefusal as exc:
                raise PopulateRefusal(
                    "editor-gate",
                    f"editor resave team frame: {exc}") from exc
        crc, x, y = found[0]
        if crc != expect.type_crc:
            raise PopulateRefusal(
                "editor-gate",
                f"object {expect.objectid}: team entry type CRC changed in "
                "the editor save")
        want = _team_entry_payloads(
            expect.objectid, expect.type_crc, expect.position, frame)
        wx = struct.unpack("<f", want[0x0E])[0]
        wy = struct.unpack("<f", want[0x0F])[0]
        # NaN never fails an abs(a - b) > tol test: require finite first.
        if (not (math.isfinite(x) and math.isfinite(y))
                or abs(x - wx) > 1e-6 or abs(y - wy) > 1e-6):
            raise PopulateRefusal(
                "editor-gate",
                f"object {expect.objectid}: team entry normalized position "
                f"changed in the editor save ({x}, {y}) != ({wx}, {wy})")


def _team_table_fidelity(ted, obj_list, expected_table) -> None:
    """Regeneration design section 6: the editor's resave must reproduce
    the staged table. Empty expectation -> no root c:2 (the editor writes
    none for a map without team-assignable objects; a resave that adds an
    empty root is a finding). Otherwise exactly one root c:2, immediately
    before the object-list root, bit 31 set, every child in the proven
    four-mini shape, the same objectid set with no objectid twice, and per
    objectid the identical serialized entry bytes. The editor adding an
    entry means a team-assignable class outside the pinned set; a changed
    payload means the arithmetic drifted."""
    roots = [r for r in ted.roots if r.type_id == _TEAM_ROOT]
    if not expected_table:
        if roots:
            raise PopulateRefusal(
                "editor-gate",
                f"the editor resave carries {len(roots)} root c:2 although "
                "the staged map has none")
        return
    if len(roots) != 1 or not isinstance(roots[0].body, ChunkBody):
        raise PopulateRefusal(
            "editor-gate",
            f"the editor resave has {len(roots)} root c:2 chunks; expected "
            "exactly one chunk-bodied table")
    root = roots[0]
    if not root.raw_size_word & 0x80000000:
        raise PopulateRefusal(
            "editor-gate", "root c:2 after the editor save lacks the container bit")
    try:
        list_root = _locate_list_root(ted, obj_list)
    except PopulateRefusal as exc:
        raise PopulateRefusal("editor-gate", f"editor resave: {exc}") from exc
    index = _root_index(ted, root)
    if index + 1 >= len(ted.roots) or ted.roots[index + 1] is not list_root:
        raise PopulateRefusal(
            "editor-gate",
            "root c:2 after the editor save is not immediately before the "
            "object-list root")
    got = {}
    for position, entry in enumerate(root.body.children):
        _editor_entry_shape_or_refuse(entry, position)
        objectid = _first_u32(entry.body.minis, 0x0C)
        if objectid in got:
            raise PopulateRefusal(
                "editor-gate",
                f"objectid {objectid} has two root c:2 entries after the "
                "editor save")
        got[objectid] = _entry_bytes(entry)
    missing = sorted(set(expected_table) - set(got))
    added = sorted(set(got) - set(expected_table))
    if missing or added:
        raise PopulateRefusal(
            "editor-gate",
            f"root c:2 entry set changed in the editor save: missing "
            f"objectids {missing}, added objectids {added}")
    for objectid, want in expected_table.items():
        if got[objectid] != want:
            raise PopulateRefusal(
                "editor-gate",
                f"root c:2 entry for objectid {objectid} changed in the "
                "editor save (payload or framing)")
