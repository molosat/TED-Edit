"""Skirmish-enable a campaign land .ted offline.

The FoC skirmish base spawner pre-builds bases only when a map carries BOTH
(OBSERVED: four-way in-game bisect, 2026-09-15, the recorded test results):

  (a) the root ``c:0`` header mini ``0x12`` (u8) set to ``01`` -- it is ``01``
      on every retail skirmish map and ``00`` on campaign maps; and
  (b) a per-team ``Team_NN_*`` marker family in the object list (Command
      Center, Barracks, factories, Power_Generator, Research_Facility,
      Communications_Array, Base_Position_Marker, Spawn_Point_Marker xN,
      BuildPads_Position xN, Reinforcement_Point_Plus2_Cap). The team lives
      in the TYPE NAME; these records own no root ``c:2`` entry.

Either alone leaves every player at pop 0/0 with no base. The listing/load
gates found the day before (2026-09-14) are the header fields
``map.num_players`` (LAND: 2 did not list, 6 lists; the SPACE sibling below
lists at 2 -- F5 and P3-2, 2026-09-19), a root ``c:3`` start-positions
chunk (``u32 count`` + ``count x (f32 x, f32 y)`` world units), plus the
harmless ``map.levels`` / ``map.game_types`` matches, and ``map.custom = 0``
when the header carries the flag (a File > New canvas ships 1, which lists
the map only under the lobby's Custom Maps; canvas C2 wave, 2026-09-17).

This module reproduces the passing artifact's recipe as pure functions over
bytes: header fields through ``ted_edit.apply_edits``; the ``c:3`` root
inserted directly after ``c:0`` (retail root order c0, c3, c2, c1); each
donor team family deep-copied with fresh ids and re-sited at
``site + (record - Base_Position_Marker) * scale`` with z bilinear-sampled
from the target heightfield; the ``c:2`` table rebuilt only when a
transplanted class is team-assignable; the kernel gate on the staged bytes.
File transactions, receipts and exit codes live in the command-line front end.

Team membership is recognised by name: the donor's type CRCs are matched
against ``Team_00`` .. ``Team_07`` x TEAM_FAMILY_KINDS (both spellings the
engine hashes). A donor family member of a kind outside that list is
invisible to the census and is NOT transplanted; pass ``extra_names`` to
extend the universe.

Phase 3 slice C adds the SPACE sibling ``stage_space``: no donor, every
record minted from a template index at the positions of a
``ted-space-layout/1`` document. VERIFIED 2026-09-19 by the three-wave gate
``SPACE_SKIRMISH_SEED_VERIFIED`` (True) -- P3-0a (offline replay) + P3-1
(editor survival) + P3-2 (attended FoC load); see docs/the recorded test results.

OBSERVED (2026-09-16, attended loads of this tool's output): the lobby
preview's faction markers follow the ``c:3`` order, the pre-built base
binds to the ``Team_NN`` numbering (slot 1 -> Team_00 even with ``c:3``
reversed); the tool writes both in site order so they agree. ``m:0x12``
gates on non-zero (``02`` behaves like ``01``); the retail ``01`` is written.
"""
from __future__ import annotations

import copy
import math
import struct
from dataclasses import dataclass, field

from . import ted_edit, ted_populate, ted_templates, ted_terrain
from .crc import eaw_crc32
from .ted_format import ChunkNode, MiniBody, RawBody, SrcSpan, parse

# The family kinds seen on the retail Dagobah / Utapau skirmish maps
# (2026-09-15 census) plus the two Team_NN shield classes pinned in
# ted_populate.TEAM_ASSIGNABLE_CLASSES.
TEAM_FAMILY_KINDS = (
    "Command_Center",
    "Barracks",
    "Light_Vehicle_Factory",
    "Heavy_Vehicle_Factory",
    "Power_Generator",
    "Research_Facility",
    "Communications_Array",
    "Base_Position_Marker",
    "Spawn_Point_Marker",
    "BuildPads_Position",
    "Reinforcement_Point_Plus2_Cap",
    "Base Shield",
    "Base_Shield_Small",
)
TEAM_COUNT_MAX = 8
_ANCHOR_KIND = "Base_Position_Marker"

# Phase 3 slice C, design section 5.2: the three space classes the harvested
# C2S chain minted (design section 2, F2 -- station, base marker, spawn
# markers, OBSERVED on ONE editor chain 2026-09-18). Retail space maps also
# carry neutral pads; which other kinds a space skirmish honours is
# UNVERIFIED and deferred (design section 8.2).
SPACE_FAMILY_KINDS = (
    "Space_Station",
    "Base_Position_Marker",
    "Spawn_Point_Marker",
)

# Space-seed write flag (design sections 5.2 and 6). VERIFIED 2026-09-19 by
# the three-wave gate P3-0a (offline replay) + P3-1 (editor survival) + P3-2
# (attended FoC load: the tool-seeded map listed as a 2-player row and both
# seeded teams instantiated), see docs/the recorded test results. While False a
# real run refuses space-seed-unverified; a --dry-run is exempt (design 5.3).
# Resets with the other editor-build flags on a new editor binary.
SPACE_SKIRMISH_SEED_VERIFIED = True

SPACE_LAYOUT_SCHEMA = "ted-space-layout/1"
_SPACE_STATION_KIND = "Space_Station"
_SPACE_SPAWN_KIND = "Spawn_Point_Marker"

DEFAULT_NUM_PLAYERS = 6
DEFAULT_LEVELS = 5
DEFAULT_GAME_TYPES = "control"

# The header fields a caller may ask a seed to leave UNWRITTEN, in the order
# `_header_ops` emits them. Design section 5.2 step 1 writes all five; the
# first offline P3-0a run (2026-09-19) measured an editor chain save whose
# root `c:0` equalled the blank's except `m:0x12`, so a row that must
# reproduce THAT header pins the five away. `m:0x12` and the root `c:3` are
# NOT skippable -- they are the seed itself.
HEADER_FIELDS = ("custom", "num_players", "levels", "game_types", "name")
HEADER_SKIPPABLE = frozenset(HEADER_FIELDS)

_HEADER_ROOT = 0x00
_START_ROOT = 0x03
_SKIRMISH_FLAG_MINI = 0x12
_ID_MINI, _CRC_MINI, _POS_MINI, _POS_MIRROR_MINI = 0x00, 0x01, 0x04, 0x15


class SkirmishRefusal(Exception):
    """Named-class refusal (exit 1 at the CLI)."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def team_prefix(index: int) -> str:
    return f"Team_{index:02d}"


def team_name_table(extra_names=(), *, kinds=TEAM_FAMILY_KINDS) -> dict:
    """type CRC -> canonical ``Team_NN_<kind>`` name for every team-family
    spelling the engine may have hashed (as written and upper-cased).

    ``kinds`` is KEYWORD-ONLY (design section 5.2, r4-M2): both in-module
    callers and the suite pass ``extra_names`` POSITIONALLY, so a leading
    ``kinds`` parameter would silently rebind them and empty the land donor
    census. The space census passes ``kinds=SPACE_FAMILY_KINDS``.
    """
    names = [f"{team_prefix(i)}_{kind}"
             for i in range(TEAM_COUNT_MAX) for kind in kinds]
    names.extend(str(name) for name in extra_names)
    table = {}
    for name in names:
        for spelling in (name, name.upper()):
            table.setdefault(eaw_crc32(spelling), name)
    return table


@dataclass(frozen=True)
class TeamSite:
    """One team's placement: the world-unit anchor the donor's
    Base_Position_Marker lands on."""

    x: float
    y: float


@dataclass(frozen=True)
class TransplantedTeam:
    team: str
    site: tuple
    records: int
    kinds: dict
    objectids: tuple


@dataclass(frozen=True)
class StagedSkirmish:
    staged_bytes: bytes
    metadata: tuple           # (field, value, status) per header edit
    start_positions: dict     # {"count", "action"}
    skirmish_flag: dict       # {"before", "after"}
    teams: tuple              # TransplantedTeam per site
    team_table: str           # "unchanged" | "rebuilt" | "created"
    prior_count: int
    warnings: tuple = field(default_factory=tuple)
    # The header fields this transaction was asked to leave UNWRITTEN, in
    # HEADER_FIELDS order; always empty on the land transaction.
    header_skipped: tuple = ()


def _minis_by_id(record):
    return {m.mini_id: m for m in (ted_templates.record_minis(record) or [])}


def _u32(minis, mini_id):
    m = minis.get(mini_id)
    if m is None or len(m.payload) != 4:
        return None
    return struct.unpack("<I", m.payload)[0]


def _vec3(minis, mini_id):
    m = minis.get(mini_id)
    if m is None or len(m.payload) != 12:
        return None
    return struct.unpack("<fff", m.payload)


def _sole_object_list(ted, what):
    lists = ted.find_all(ted_populate.OBJECT_LIST_PATH)
    if len(lists) != 1 or not hasattr(lists[0].body, "children"):
        raise SkirmishRefusal(
            "structure-ambiguous",
            f"the {what} needs exactly one chunk-bodied c:102/c:1 object "
            f"list; found {len(lists)}")
    return lists[0]


def _require_land(ted, what):
    try:
        kind = ted_populate.header_kind(ted)
    except ted_populate.PopulateRefusal as exc:
        raise SkirmishRefusal(exc.error_class, f"{what}: {exc}")
    if kind != "land":
        raise SkirmishRefusal(
            "kind-mismatch",
            f"the {what} header kind is {kind or 'unknown'}; skirmish "
            "base spawn is a land-map gate")


def donor_families(donor_bytes: bytes, extra_names=()) -> dict:
    """``Team_NN`` -> [(canonical name, record)] in donor list order, read
    through the type-name table. Records whose CRC is not a known team
    name are ignored."""
    donor = parse(donor_bytes)
    _require_land(donor, "donor")
    table = team_name_table(extra_names)
    families: dict = {}
    for record in _sole_object_list(donor, "donor").body.children:
        minis = _minis_by_id(record)
        crc = _u32(minis, _CRC_MINI)
        name = table.get(crc) if crc is not None else None
        if name is None:
            continue
        families.setdefault(name[:7], []).append((name, record))
    return families


def _skirmish_flag(ted):
    headers = [r for r in ted.roots if r.type_id == _HEADER_ROOT]
    if len(headers) != 1 or not isinstance(headers[0].body, MiniBody):
        raise SkirmishRefusal(
            "structure-ambiguous",
            f"expected exactly one mini-bodied root c:0 header, found "
            f"{len(headers)}")
    flags = [m for m in headers[0].body.minis
             if m.mini_id == _SKIRMISH_FLAG_MINI]
    if len(flags) != 1 or len(flags[0].payload) != 1:
        raise SkirmishRefusal(
            "header-flag-absent",
            "the root c:0 header carries no single 1-byte m:0x12 skirmish "
            "flag; the tool only flips a flag the map already has")
    return flags[0]


def _check_site(value, what):
    if not isinstance(value, (int, float)) or isinstance(value, bool) \
            or not math.isfinite(float(value)):
        raise SkirmishRefusal(
            "invalid-site", f"{what} must be a finite number, got {value!r}")
    return float(value)


def _check_header_skip(header_skip) -> tuple:
    """Validate a per-field "leave this header field unwritten" request.

    Returns the requested names in ``HEADER_FIELDS`` order, so the receipt
    and the report report one canonical spelling. Raises
    ``SkirmishRefusal("invalid-header-skip")`` for anything outside the closed
    set -- nothing is skipped on a guess, and ``m:0x12`` / the root ``c:3``
    are not in the set at all.
    """
    if isinstance(header_skip, str):
        raise SkirmishRefusal(
            "invalid-header-skip",
            "header_skip is a collection of field names, not a single string")
    try:
        names = {name for name in header_skip}
    except TypeError:
        raise SkirmishRefusal(
            "invalid-header-skip",
            f"header_skip must be an iterable of hashable field names, got "
            f"{header_skip!r}")
    unknown = sorted(
        repr(name) for name in names
        if not isinstance(name, str) or name not in HEADER_SKIPPABLE)
    if unknown:
        raise SkirmishRefusal(
            "invalid-header-skip",
            f"unknown header field(s) {', '.join(unknown)}; the skippable "
            f"fields are {sorted(HEADER_SKIPPABLE)}")
    return tuple(field_name for field_name in HEADER_FIELDS
                 if field_name in names)


def _header_ops(name, num_players, levels, game_types, clear_custom=False,
                skip=()):
    """The header edits, minus every field named in ``skip``.

    ``skip`` is already validated (``_check_header_skip``); a field in it is
    left exactly as the input map carries it, which is how a ``seed`` row
    reproduces a save the editor made without touching these fields.
    ``name=None`` has always meant "do not write" and still does.
    """
    ops = []
    if clear_custom and "custom" not in skip:
        # C2 (2026-09-17): a File > New product carries map.custom = 1 and the
        # lobby lists it only under Custom Maps; retail skirmish maps are 0.
        ops.append(ted_edit.SetField("map.custom", None, 0))
    if num_players is not None and "num_players" not in skip:
        ops.append(ted_edit.SetField("map.num_players", None, int(num_players)))
    if levels is not None and "levels" not in skip:
        ops.append(ted_edit.SetField("map.levels", None, int(levels)))
    if game_types is not None and "game_types" not in skip:
        ops.append(ted_edit.SetField("map.game_types", None, str(game_types)))
    if name is not None and "name" not in skip:
        ops.append(ted_edit.SetField("map.name", None, str(name)))
    return ops


def _insert_start_positions(ted, sites) -> str:
    """The root ``c:3`` start-positions chunk, directly after ``c:0``.

    ``u32 count`` + ``count x (f32 x, f32 y)``, size word WITHOUT bit 31 --
    the framing design section 2 (F4) measured on the editor chain and the
    one this module has always written for land. Returns ``"inserted"`` or
    ``"replaced"``; extracted unchanged in slice C so ``stage_space`` shares
    it (design section 5.2). ``stage_space`` refuses ``already-teamed`` on an
    existing root c:3 BEFORE calling this, so the ``"replaced"`` branch is
    reachable only from the land transaction, whose behaviour is untouched.
    """
    payload = struct.pack("<I", len(sites)) + b"".join(
        struct.pack("<ff", s.x, s.y) for s in sites)
    starts = [r for r in ted.roots if r.type_id == _START_ROOT]
    if len(starts) > 1:
        raise SkirmishRefusal(
            "structure-ambiguous",
            f"{len(starts)} root c:3 start-position chunks; expected at most one")
    if starts:
        starts[0].body = RawBody(payload)
        return "replaced"
    header_index = next(
        i for i, r in enumerate(ted.roots) if r.type_id == _HEADER_ROOT)
    ted.roots.insert(header_index + 1, ChunkNode(
        type_id=_START_ROOT, raw_size_word=0, body=RawBody(payload),
        src_span=SrcSpan(0, 0)))
    return "inserted"


def stage(map_bytes: bytes, donor_bytes: bytes, sites, *, scale=1.0,
          name=None, num_players=DEFAULT_NUM_PLAYERS, levels=DEFAULT_LEVELS,
          game_types=DEFAULT_GAME_TYPES, extra_names=(),
          evidence=None) -> StagedSkirmish:
    """The pure transaction: header edits, the c:3 root, one donor family
    per site, the conditional table rebuild, the kernel gate. Raises
    SkirmishRefusal, ted_edit.TedEditError, ted_populate.PopulateRefusal
    (exit 1) or TedParseError (exit 2). Never touches files."""
    sites = [TeamSite(_check_site(s[0], f"site {i} x"),
                      _check_site(s[1], f"site {i} y"))
             for i, s in enumerate(sites)]
    if not sites:
        raise SkirmishRefusal("invalid-site", "at least one --site is required")
    if len(sites) > TEAM_COUNT_MAX:
        raise SkirmishRefusal(
            "invalid-site",
            f"{len(sites)} sites exceed the {TEAM_COUNT_MAX} Team_NN families")
    scale = _check_site(scale, "scale")
    if scale <= 0.0:
        raise SkirmishRefusal("invalid-site", "scale must be positive")

    # 1. Header fields, through the typed-field byte engine (map.custom is
    #    cleared only when the header carries it: the engine refuses to
    #    materialize an absent mini, and retail maps already hold 0).
    has_custom = any(
        m.mini_id == 0x0B and len(m.payload) == 1
        for m in parse(map_bytes).find_all((("c", 0x00),))[0].body.minis)
    ops = _header_ops(name, num_players, levels, game_types, clear_custom=has_custom)
    edited, results = ted_edit.apply_edits(map_bytes, ops, kind="land") \
        if ops else (map_bytes, [])
    metadata = tuple((op.field_name, op.value, result.status)
                     for op, result in zip(ops, results))

    ted = parse(edited)
    _require_land(ted, "target")
    obj_list = _sole_object_list(ted, "target")
    prior_count = len(obj_list.body.children)
    flag = _skirmish_flag(ted)
    flag_before = flag.payload[0]

    # 2. The donor families and the target's freedom from them.
    families = donor_families(donor_bytes, extra_names)
    table = team_name_table(extra_names)
    present = sorted({
        table[crc][:7] for crc in (
            _u32(_minis_by_id(r), _CRC_MINI) for r in obj_list.body.children)
        if crc in table})
    if present:
        raise SkirmishRefusal(
            "already-teamed",
            f"the target already carries {', '.join(present)} family "
            "records; the tool does not merge or replace a base set")

    # 3. Start positions: one c:3 root directly after c:0.
    start_action = _insert_start_positions(ted, sites)

    # 4. Transplant one family per site.
    existing_ids = []
    for index, record in enumerate(obj_list.body.children):
        objectid = _u32(_minis_by_id(record), _ID_MINI)
        if objectid is None:
            raise SkirmishRefusal(
                "structure-ambiguous",
                f"target record {index} has no decodable objectid")
        existing_ids.append(objectid)
    total = 0
    plans = []
    for index, site in enumerate(sites):
        team = team_prefix(index)
        members = families.get(team, [])
        anchors = [rec for n, rec in members if n.endswith("_" + _ANCHOR_KIND)]
        if not members or len(anchors) != 1:
            raise SkirmishRefusal(
                "donor-team-missing",
                f"the donor carries {len(members)} {team} records with "
                f"{len(anchors)} {team}_{_ANCHOR_KIND}; each site needs a "
                "family with exactly one anchor")
        anchor = _vec3(_minis_by_id(anchors[0]), _POS_MINI)
        if anchor is None:
            raise SkirmishRefusal(
                "donor-team-missing",
                f"{team}_{_ANCHOR_KIND} carries no decodable position")
        plans.append((team, site, members, anchor))
        total += len(members)
    try:
        ids = ted_populate.allocate_ids(existing_ids, total, evidence=evidence)
    except ted_populate.PopulateRefusal as exc:
        raise SkirmishRefusal(exc.error_class, str(exc))

    owner_crcs = ted_populate.TEAM_ASSIGNABLE_CRCS | ted_populate._table_crcs(
        ted_populate._team_table_shape(ted))
    teams = []
    touches_table = False
    cursor = 0
    for team, site, members, anchor in plans:
        kinds: dict = {}
        first = cursor
        for canonical, record in members:
            minis = _minis_by_id(record)
            position = _vec3(minis, _POS_MINI)
            if position is None:
                raise SkirmishRefusal(
                    "donor-team-missing",
                    f"{canonical} carries no decodable position")
            nx = site.x + (position[0] - anchor[0]) * scale
            ny = site.y + (position[1] - anchor[1]) * scale
            try:
                nz = ted_terrain.terrain_z(ted, nx, ny)
            except ted_terrain.TerrainRefusal as exc:
                raise SkirmishRefusal(
                    exc.error_class, f"{canonical} at ({nx}, {ny}): {exc}")
            for value in (nx, ny, nz):
                if not math.isfinite(value) or abs(value) > ted_populate.F32_MAX:
                    raise SkirmishRefusal(
                        "invalid-site",
                        f"{canonical} lands at a non-binary32 position")
            clone = copy.deepcopy(record)
            packed = struct.pack("<fff", nx, ny, nz)
            payloads = {_ID_MINI: struct.pack("<I", ids[cursor]),
                        _POS_MINI: packed, _POS_MIRROR_MINI: packed}
            for m in ted_templates.record_minis(clone):
                if m.mini_id in payloads:
                    m.payload = payloads[m.mini_id]
            obj_list.body.children.append(clone)
            if _u32(minis, _CRC_MINI) in owner_crcs:
                touches_table = True
            kinds[canonical[8:]] = kinds.get(canonical[8:], 0) + 1
            cursor += 1
        teams.append(TransplantedTeam(
            team=team, site=(site.x, site.y), records=len(members),
            kinds=kinds, objectids=tuple(ids[first:cursor])))

    # 5. The team table, only when a transplanted class owns an entry.
    team_table = "unchanged"
    if touches_table:
        try:
            rebuilt = ted_populate.rebuild_team_table(
                ted, ted_populate.frame_for_kind("land", ted), owner_crcs)
        except ted_populate.PopulateRefusal as exc:
            raise SkirmishRefusal(exc.error_class, str(exc))
        team_table = "created" if rebuilt.created else "rebuilt"

    # 6. The skirmish flag.
    flag.payload = b"\x01"

    staged = ted.to_bytes(use_cache=False)
    try:
        ted_populate.kernel_gate(map_bytes, staged)
    except ted_populate.PopulateRefusal as exc:
        raise SkirmishRefusal(exc.error_class, str(exc))
    _readback(staged, prior_count + total, len(sites))
    return StagedSkirmish(
        staged_bytes=staged, metadata=metadata,
        start_positions={"count": len(sites), "action": start_action},
        skirmish_flag={"before": flag_before, "after": 1},
        teams=tuple(teams), team_table=team_table, prior_count=prior_count)


def _readback(staged: bytes, expected_records: int, expected_starts: int):
    """The staged bytes re-read to the shape this transaction promised."""
    ted = parse(staged)
    if _skirmish_flag(ted).payload != b"\x01":
        raise SkirmishRefusal(
            "readback-gate", "the staged header flag m:0x12 is not 01")
    count = len(_sole_object_list(ted, "staged map").body.children)
    if count != expected_records:
        raise SkirmishRefusal(
            "readback-gate",
            f"staged object list holds {count} records, expected "
            f"{expected_records}")
    starts = [r for r in ted.roots if r.type_id == _START_ROOT]
    if len(starts) != 1 or not isinstance(starts[0].body, RawBody) \
            or struct.unpack_from("<I", starts[0].body.payload)[0] != expected_starts:
        raise SkirmishRefusal(
            "readback-gate", "the staged root c:3 does not hold the start count")
    if ted.roots[0].type_id != _HEADER_ROOT or ted.roots[1] is not starts[0]:
        raise SkirmishRefusal(
            "readback-gate", "the staged root c:3 does not follow root c:0")


# ==================== offline space skirmish seeding (slice C, section 5.2)


@dataclass(frozen=True)
class SpaceTeam:
    """One ``ted-space-layout/1`` team: world units CENTRED ON THE MAP ORIGIN.

    This is NOT the land 0..w frame the ``--site`` anchors use; it is the
    frame ``ted_populate._check_space_bounds`` enforces
    (``|f32(x)| <= w/2``). ``station`` and ``base`` are (x, y) pairs and
    ``spawns`` holds at least one.
    """

    base: tuple
    station: tuple
    spawns: tuple


def _layout_error(message: str):
    return ted_populate.PlanError("invalid-layout", message)


def _layout_point(value, where: str) -> tuple:
    if not isinstance(value, list) or len(value) != 2:
        raise _layout_error(f"{where} must be a two-number [x, y] list")
    out = []
    for axis, item in zip("xy", value):
        if not isinstance(item, (int, float)) or isinstance(item, bool) \
                or not math.isfinite(float(item)) \
                or abs(float(item)) > ted_populate.F32_MAX:
            raise _layout_error(
                f"{where} {axis} must be a finite binary32 number, "
                f"got {item!r}")
        out.append(float(item))
    return tuple(out)


def validate_space_layout(doc) -> tuple:
    """Validate a ``ted-space-layout/1`` document (design section 5.2).

    ``{"teams": [{"base": [x, y], "station": [x, y], "spawns": [[x, y], ...]},
    ...]}``: team 0 first, 2..8 teams, at least one spawn each, every
    coordinate a finite binary32 world unit centred on the map origin. A
    ``schema`` key is optional -- the design writes the document without one
    -- but must equal ``ted-space-layout/1`` when present. Raises
    ``ted_populate.PlanError("invalid-layout")`` (exit 2); the BOUNDS are not
    checked here (they need the map's extent) but by the placement engine.
    """
    if not isinstance(doc, dict):
        raise _layout_error("the layout document must be a JSON object")
    extra = set(doc) - {"schema", "teams"}
    if extra:
        raise _layout_error(
            f"unknown layout keys: {', '.join(sorted(extra))}")
    if "schema" in doc and doc["schema"] != SPACE_LAYOUT_SCHEMA:
        raise _layout_error(f"layout schema must be {SPACE_LAYOUT_SCHEMA}")
    entries = doc.get("teams")
    if not isinstance(entries, list):
        raise _layout_error("teams must be a JSON list, team 0 first")
    if not 2 <= len(entries) <= TEAM_COUNT_MAX:
        raise _layout_error(
            f"a space skirmish layout needs 2..{TEAM_COUNT_MAX} teams, "
            f"got {len(entries)}")
    teams = []
    for index, entry in enumerate(entries):
        where = f"teams[{index}]"
        if not isinstance(entry, dict) or set(entry) != {
                "base", "station", "spawns"}:
            raise _layout_error(
                f"{where} keys are exactly base, station, spawns")
        spawns = entry["spawns"]
        if not isinstance(spawns, list) or not spawns:
            raise _layout_error(f"{where}.spawns needs at least one point")
        teams.append(SpaceTeam(
            base=_layout_point(entry["base"], f"{where}.base"),
            station=_layout_point(entry["station"], f"{where}.station"),
            spawns=tuple(_layout_point(point, f"{where}.spawns[{n}]")
                         for n, point in enumerate(spawns))))
    return tuple(teams)


def _require_space(ted, what):
    try:
        kind = ted_populate.header_kind(ted)
    except ted_populate.PopulateRefusal as exc:
        raise SkirmishRefusal(exc.error_class, f"{what}: {exc}")
    if kind != "space":
        raise SkirmishRefusal(
            "kind-mismatch",
            f"the {what} header kind is {kind or 'unknown'}; "
            "--kind space seeds a space map")


def space_placements(teams) -> list:
    """The synthesis jobs for one layout, TEAM-MAJOR: station, base marker,
    then the spawns (design section 5.2 step 2; the C2S chain's own click
    order, F2/F3, so the ids line up with the editor's). z = 0.0 and
    rotation (0, 0, 0), both measured on every record of that chain (F2)."""
    jobs = []
    for index, team in enumerate(teams):
        prefix = team_prefix(index)
        points = [(_SPACE_STATION_KIND, team.station),
                  (_ANCHOR_KIND, team.base)]
        points.extend((_SPACE_SPAWN_KIND, spawn) for spawn in team.spawns)
        for kind, (x, y) in points:
            jobs.append(ted_populate.ResolvedPlacement(
                type_name=f"{prefix}_{kind}", x=x, y=y, z=0.0,
                rotate=(0.0, 0.0, 0.0)))
    return jobs


def stage_space(map_bytes: bytes, layout, index, *, name=None,
                num_players=None, levels=DEFAULT_LEVELS,
                game_types=DEFAULT_GAME_TYPES, extra_names=(), evidence=None,
                dry_run: bool = False,
                header_skip=frozenset()) -> StagedSkirmish:
    """The sibling of ``stage`` for SPACE maps (design section 5.2).

    No donor: every record is minted from the template ``index``, team-major,
    from a validated ``ted-space-layout/1``. The write order is the land
    transaction's: the five ``map.*`` header fields, then ``synthesize`` over
    those bytes, then ONE parse carrying both remaining tree writes (the
    ``m:0x12`` skirmish flag and the root ``c:3``) and one serialization,
    then ``kernel_gate`` against the ORIGINAL bytes, then the readback.

    ``num_players`` defaults to the team count (design section 5.2 step 1,
    F5); ``map.type`` is NOT written (UNVERIFIED, design section 2).
    ``dry_run`` exempts SPACE_SKIRMISH_SEED_VERIFIED and the populate
    engine's FIRST_RECORD_VERIFIED, exactly as the terrain verbs exempt
    theirs. Raises SkirmishRefusal, ted_edit.TedEditError or TedParseError;
    never touches files.

    ``header_skip`` (KEYWORD-ONLY, default empty, so every existing caller is
    byte-identical) names header fields to leave UNWRITTEN -- any subset of
    ``HEADER_SKIPPABLE``. It exists for the P3-0a evidence replay, whose
    editor-made oracle carries the BLANK's header: with all five skipped the
    root ``c:0`` this transaction emits is the input's, except ``m:0x12``.
    The flag and the root ``c:3`` are not skippable; they are the seed.
    """
    skipped = _check_header_skip(header_skip)
    teams = tuple(layout)
    if not 2 <= len(teams) <= TEAM_COUNT_MAX:
        raise SkirmishRefusal(
            "invalid-layout",
            f"a space skirmish layout needs 2..{TEAM_COUNT_MAX} teams, "
            f"got {len(teams)}")

    # 0. Everything that refuses before a byte is written.
    original = parse(map_bytes)
    _require_space(original, "target")
    obj_list = _sole_object_list(original, "target")
    prior_count = len(obj_list.body.children)
    flag_before = _skirmish_flag(original).payload[0]
    table = team_name_table(extra_names, kinds=SPACE_FAMILY_KINDS)
    present = sorted({
        table[crc][:7] for crc in (
            _u32(_minis_by_id(r), _CRC_MINI) for r in obj_list.body.children)
        if crc in table})
    if present:
        raise SkirmishRefusal(
            "already-teamed",
            f"the target already carries {', '.join(present)} family "
            "records; the tool does not merge or replace a base set")
    if any(r.type_id == _START_ROOT for r in original.roots):
        # The land transaction replaces a root c:3; this one refuses, so
        # `_insert_start_positions`' "replaced" branch is unreachable here.
        raise SkirmishRefusal(
            "already-teamed",
            "the target already carries a root c:3 start-positions chunk")
    if not dry_run and not SPACE_SKIRMISH_SEED_VERIFIED:
        raise SkirmishRefusal(
            "space-seed-unverified",
            "offline space skirmish seeding is unverified in the editor and "
            "in game (P3-0a/P3-1/P3-2 pending); use --dry-run")

    # 1. The five map.* header fields, through the typed-field byte engine.
    has_custom = any(
        m.mini_id == 0x0B and len(m.payload) == 1
        for m in original.find_all((("c", _HEADER_ROOT),))[0].body.minis)
    ops = _header_ops(name, len(teams) if num_players is None else num_players,
                      levels, game_types, clear_custom=has_custom,
                      skip=skipped)
    edited, results = ted_edit.apply_edits(map_bytes, ops, kind="space") \
        if ops else (map_bytes, [])
    metadata = tuple((op.field_name, op.value, result.status)
                     for op, result in zip(ops, results))

    # 2. The records, through the populate synthesis path (its own kernel and
    #    registry gates run inside). Its input MUST be step 1's bytes.
    jobs = space_placements(teams)
    try:
        synthesized = ted_populate.synthesize(
            edited, jobs, index, evidence=evidence, kind_assert="space",
            dry_run=dry_run)
    except ted_templates.NoTemplate as exc:
        raise SkirmishRefusal(exc.error_class, str(exc))
    except ted_populate.PopulateRefusal as exc:
        raise SkirmishRefusal(exc.error_class, str(exc))

    # 3. ONE parse carrying both remaining tree writes, then one encode. The
    #    relative order of (a) and (b) is byte-neutral (disjoint nodes).
    ted = parse(synthesized.staged_bytes)
    flag = _skirmish_flag(ted)
    flag.payload = b"\x01"
    sites = [TeamSite(team.base[0], team.base[1]) for team in teams]
    start_action = _insert_start_positions(ted, sites)
    staged = ted.to_bytes(use_cache=False)

    # 4. The kernel gate against the ORIGINAL bytes.
    try:
        ted_populate.kernel_gate(map_bytes, staged)
    except ted_populate.PopulateRefusal as exc:
        raise SkirmishRefusal(exc.error_class, str(exc))

    # 5. The shared readback plus the space-only additions.
    _readback_space(staged, jobs, prior_count, len(teams))

    placed = list(synthesized.placed)
    cursor = 0
    transplanted = []
    for team_index, team in enumerate(teams):
        count = 2 + len(team.spawns)
        members = placed[cursor:cursor + count]
        kinds: dict = {}
        for member in members:
            kind = member.type_name[8:]
            kinds[kind] = kinds.get(kind, 0) + 1
        transplanted.append(TransplantedTeam(
            team=team_prefix(team_index), site=team.base, records=count,
            kinds=kinds,
            objectids=tuple(member.objectid for member in members)))
        cursor += count

    return StagedSkirmish(
        staged_bytes=staged, metadata=metadata,
        start_positions={"count": len(teams), "action": start_action},
        skirmish_flag={"before": flag_before, "after": 1},
        teams=tuple(transplanted),
        team_table="created" if synthesized.table_created else "unchanged",
        prior_count=prior_count, header_skipped=skipped)


def _readback_space(staged: bytes, jobs, prior_count: int,
                    expected_starts: int) -> None:
    """``_readback`` (flag, c:3 count/order/placement, record count) plus the
    space-only additions of design section 5.2 step 5: one record per layout
    entry, of the requested class, and every position inside the playable
    space bounds."""
    _readback(staged, prior_count + len(jobs), expected_starts)
    ted = parse(staged)
    obj_list = _sole_object_list(ted, "staged map")
    list_root = ted_populate._locate_list_root(ted, obj_list)
    try:
        extent = ted_populate.space_extent(ted, list_root)
    except ted_populate.PopulateRefusal as exc:
        raise SkirmishRefusal(exc.error_class, str(exc))
    for job, record in zip(jobs, obj_list.body.children[prior_count:]):
        minis = _minis_by_id(record)
        canonical = ted_templates.canonical_type_name(job.type_name)
        if _u32(minis, _CRC_MINI) != eaw_crc32(canonical):
            raise SkirmishRefusal(
                "readback-gate",
                f"the staged record for {canonical} does not read back its "
                "requested type CRC")
        position = _vec3(minis, _POS_MINI)
        if position is None:
            raise SkirmishRefusal(
                "readback-gate",
                f"the staged record for {canonical} carries no decodable "
                "position")
        try:
            ted_populate._check_space_bounds(position, extent)
        except ted_populate.PopulateRefusal as exc:
            raise SkirmishRefusal(exc.error_class, f"{canonical}: {exc}")
