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
from dataclasses import dataclass

from . import ted_objects, ted_templates, ted_terrain
from .crc import eaw_crc32
from .ted_format import ChunkBody, MiniBody, TedParseError, parse

# E2 evidence flag: the mixed-generation transplant oracle. While False,
# target maps whose existing records are not proven modern-generation
# refuse (mixed-generation-unverified).
E2_TRANSPLANT_VERIFIED = False

# E3 evidence value: the placement-bookkeeping wave's proven ID-allocation
# policy. None -> every placement refuses placement-bookkeeping-unverified.
# Tests inject PlacementEvidence(policy="max-plus-one") through function
# parameters; production stays None until E3 lands.
E3_PLACEMENT_EVIDENCE = None

PLAN_SCHEMA_ID = "ted-population-plan/1"
SCATTER_ATTEMPTS_PER_POINT = 64
F32_MAX = struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]
U32_MAX = 0xFFFFFFFF

OBJECT_LIST_PATH = ted_objects.OBJECT_LIST_PATH
_HEADER_PATH = (("c", 0x00),)
_KIND_NAMES = {1: "land", 2: "space"}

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
    if seed_present and (
            seed is None or not isinstance(seed, int)
            or isinstance(seed, bool) or seed < 0):
        raise PlanError("invalid-seed", "seed must be a non-negative integer")
    _check_f32(seed if seed is not None else 0, "seed")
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


def preflight(ted, kind_assert=None):
    """The design notes structural preflight. Order: header structure, kind
    assertion, land-only, object-list count (absent/empty ->
    generation-unobservable FIRST), child validity, generation gate.
    Returns the sole c:102/c:1 object-list node."""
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
    kind_value = struct.unpack("<I", kind_minis[0].payload)[0]
    kind = _KIND_NAMES.get(kind_value)
    if kind_assert is not None and kind_assert != kind:
        raise PlanError(
            "kind-mismatch",
            f"--kind {kind_assert} contradicts the header kind "
            f"{kind or kind_value} (the header is the source of truth)")
    if kind != "land":
        raise PopulateRefusal(
            "unsupported-kind",
            f"phase 1 is land-only; header kind is {kind or kind_value}")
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
        raise PopulateRefusal(
            "generation-unobservable",
            "cannot observe record generation: the object list is empty")
    for child in obj_list.body.children:
        if child.type_id != ted_templates.RECORD_TYPE:
            raise PopulateRefusal(
                "structure-ambiguous",
                f"object list child is c:{child.type_id:X}, not c:44C")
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
    return obj_list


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
@dataclass(frozen=True)
class PlacedRecord:
    type_name: str
    type_crc: int
    objectid: int
    position: tuple  # (x, y, z) float64 inputs; compare through f32 packs
    rotation: tuple


@dataclass(frozen=True)
class StagedResult:
    staged_bytes: bytes
    placed: tuple     # PlacedRecord per appended record, placement order
    prior_count: int  # object-list children before the append


def _f32x3(vec) -> bytes:
    return struct.pack("<fff", *vec)


def _record_objectid_payloads(children):
    ids = []
    for child in children:
        minis = ted_templates.record_minis(child)
        matches = [m for m in minis if m.mini_id == 0x00]
        if len(matches) != 1 or len(matches[0].payload) != 4:
            raise PopulateRefusal(
                "structure-ambiguous",
                "object record lacks exactly one 4-byte id mini (m:0x00)")
        ids.append(struct.unpack("<I", matches[0].payload)[0])
    return ids


def synthesize(map_bytes, resolved, index, *, evidence=None,
               kind_assert=None) -> StagedResult:
    """The pure synthesis/write transaction core: one
    in-memory tree, one forced re-encode, gates on the staged bytes.
    Raises PlanError (exit 2), PopulateRefusal or NoTemplate (exit 1),
    or TedParseError (unreadable map, exit 2). Never touches files."""
    ted = parse(map_bytes)
    obj_list = preflight(ted, kind_assert=kind_assert)
    prior_count = len(obj_list.body.children)
    existing_ids = _record_objectid_payloads(obj_list.body.children)
    ids = allocate_ids(existing_ids, len(resolved), evidence=evidence)

    placed = []
    for placement_job, objectid in zip(resolved, ids):
        template = ted_templates.get_template(index, placement_job.type_name)
        z = placement_job.z
        if z == "terrain":
            try:
                z = ted_terrain.terrain_z(ted, placement_job.x, placement_job.y)
            except ted_terrain.TerrainRefusal as exc:
                raise PopulateRefusal(exc.error_class, str(exc))
        position = (placement_job.x, placement_job.y, float(z))
        for value in position + placement_job.rotate:
            _check_f32(value, "synthesized transform value")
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
        placed.append(PlacedRecord(
            type_name=placement_job.type_name,
            type_crc=eaw_crc32(placement_job.type_name),
            objectid=objectid, position=position,
            rotation=placement_job.rotate))

    staged = ted.to_bytes(use_cache=False)
    try:
        kernel_gate(map_bytes, staged)
        registry_gate(staged, tuple(placed), prior_count)
    except PopulateRefusal as exc:
        # The receipt contract reports per-placement outcomes even when a
        # gate refuses: the staged records and ids existed before the
        # gate failed. promoted=false marks them as never landing.
        exc.placed = tuple(placed)
        raise
    return StagedResult(staged_bytes=staged, placed=tuple(placed),
                        prior_count=prior_count)


def kernel_gate(original_bytes, staged_bytes) -> None:
    """Gate 1: staged output re-parses; degradation count
    unchanged (the forced re-encode already guarantees size-word
    integrity by construction)."""
    before = parse(original_bytes)
    try:
        after = parse(staged_bytes)
    except TedParseError as exc:
        raise PopulateRefusal(
            "kernel-gate", f"staged bytes do not re-parse: {exc}")
    if len(after.degradations) != len(before.degradations):
        raise PopulateRefusal(
            "kernel-gate",
            f"degradation count changed: {len(before.degradations)} -> "
            f"{len(after.degradations)}")


def registry_gate(staged_bytes, placed, prior_count) -> None:
    """Gate 2: typed-view roster readback (requested type
    CRC, unique ids, position/rotation round-trip) PLUS the mandatory raw
    readback of ALL FIVE rewritten minis with both mirror equalities."""
    ted = parse(staged_bytes)
    try:
        roster = ted_objects.objects_roster(ted)
    except ted_objects.ObjectError as exc:
        raise PopulateRefusal("registry-gate", f"roster readback failed: {exc}")
    ids = [obj.objectid for obj in roster]
    if len(ids) != len(set(ids)):
        raise PopulateRefusal(
            "registry-gate", "object ids are not unique across the map")
    by_id = {obj.objectid: obj for obj in roster}
    lists = ted.find_all(OBJECT_LIST_PATH)
    if len(lists) != 1:
        raise PopulateRefusal(
            "registry-gate", "staged object list is not unique")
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
        if obj.type_crc != expect.type_crc:
            raise PopulateRefusal(
                "registry-gate",
                f"object {expect.objectid} reads back type CRC "
                f"{obj.type_crc:#010x}, not the requested "
                f"{expect.type_crc:#010x}")
        if _f32x3(obj.position) != _f32x3(expect.position) \
                or _f32x3(obj.rotation) != _f32x3(expect.rotation):
            raise PopulateRefusal(
                "registry-gate",
                f"object {expect.objectid} position/rotation does not "
                "round-trip through the registry codecs")


def editor_survival_check(after_bytes, placed) -> None:
    """Gate 3 semantic-survival core: every placed record
    still present with its id/type/position, the REQUESTED rotation, and
    mirror m:0x12 byte-equal to m:0x05. Byte-identity is NOT the bar —
    the editor legitimately rewrites pointer minis on save."""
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
