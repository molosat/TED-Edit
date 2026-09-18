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
``map.num_players`` (2 did not list; 6 lists), a root ``c:3`` start-positions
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

DEFAULT_NUM_PLAYERS = 6
DEFAULT_LEVELS = 5
DEFAULT_GAME_TYPES = "control"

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


def team_name_table(extra_names=()) -> dict:
    """type CRC -> canonical ``Team_NN_<kind>`` name for every team-family
    spelling the engine may have hashed (as written and upper-cased)."""
    names = [f"{team_prefix(i)}_{kind}"
             for i in range(TEAM_COUNT_MAX) for kind in TEAM_FAMILY_KINDS]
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


def _header_ops(name, num_players, levels, game_types, clear_custom=False):
    ops = []
    if clear_custom:
        # C2 (2026-09-17): a File > New product carries map.custom = 1 and the
        # lobby lists it only under Custom Maps; retail skirmish maps are 0.
        ops.append(ted_edit.SetField("map.custom", None, 0))
    if num_players is not None:
        ops.append(ted_edit.SetField("map.num_players", None, int(num_players)))
    if levels is not None:
        ops.append(ted_edit.SetField("map.levels", None, int(levels)))
    if game_types is not None:
        ops.append(ted_edit.SetField("map.game_types", None, str(game_types)))
    if name is not None:
        ops.append(ted_edit.SetField("map.name", None, str(name)))
    return ops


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
    payload = struct.pack("<I", len(sites)) + b"".join(
        struct.pack("<ff", s.x, s.y) for s in sites)
    starts = [r for r in ted.roots if r.type_id == _START_ROOT]
    if len(starts) > 1:
        raise SkirmishRefusal(
            "structure-ambiguous",
            f"{len(starts)} root c:3 start-position chunks; expected at most one")
    if starts:
        starts[0].body = RawBody(payload)
        start_action = "replaced"
    else:
        header_index = next(
            i for i, r in enumerate(ted.roots) if r.type_id == _HEADER_ROOT)
        ted.roots.insert(header_index + 1, ChunkNode(
            type_id=_START_ROOT, raw_size_word=0, body=RawBody(payload),
            src_span=SrcSpan(0, 0)))
        start_action = "inserted"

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
