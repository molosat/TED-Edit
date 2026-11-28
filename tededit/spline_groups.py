"""Store editable object splines in the map sidecar and check their member identities."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from types import ModuleType
from typing import TYPE_CHECKING

from . import kernel
from .model import ObjectInfo
from .palette import Palette
from .sidecar import Sidecar
from .templates import TemplateChoice

if TYPE_CHECKING:
    from eaw_formats.ted_format import ChunkNode

SPLINE_GROUPS_KEY = "spline_groups_v1"
RECORD_PROOF_PREFIX = "record-team-sha256:"
MIN_CONTROL_POINTS = 2
WORLD_XY_COORDINATES = 2
DECODED_HISTORY_LIMIT = 8

WorldPoint = tuple[float, float]


@dataclass(frozen=True)
class SplineSettings:
    spline_types: str
    placement_type: TemplateChoice | None
    palette: Palette
    spline_interval: float
    spacing: float
    spline_jitter_along: float
    spline_jitter_across: float
    spline_heading: str
    spline_heading_offset: float
    spline_skip_occupied: bool
    spline_fixed_height: bool
    spline_height: float | None
    spline_seed: int


@dataclass(frozen=True)
class SplineMember:
    object_id: int
    proof: str | None


@dataclass(frozen=True)
class SplineGroup:
    group_id: int
    points: tuple[WorldPoint, ...]
    settings: SplineSettings
    gesture: int
    mirror: str
    members: tuple[SplineMember, ...]

    @property
    def member_ids(self) -> tuple[int, ...]:
        return tuple(member.object_id for member in self.members)


@lru_cache(maxsize=DECODED_HISTORY_LIMIT)
def _decode_groups(encoded: str) -> tuple[SplineGroup, ...]:
    records: object = json.loads(encoded)
    if not isinstance(records, list):
        raise ValueError("Expected a list of spline groups")
    groups: list[SplineGroup] = []
    group_ids: set[int] = set()
    member_ids: set[int] = set()
    for record in records:
        group_id: int = record["group_id"]
        if type(group_id) is not int or group_id in group_ids:
            raise ValueError("Invalid or repeated spline group ID")
        group_ids.add(group_id)
        gesture: int = record["gesture"]
        if type(gesture) is not int:
            raise ValueError("Invalid spline gesture number")
        settings: dict[str, object] = record["settings"]
        choice: dict[str, object] | None = settings["placement_type"]
        settings["placement_type"] = TemplateChoice(**choice) if choice is not None else None
        settings["palette"] = Palette(settings["palette"]["entries"])
        points: tuple[WorldPoint, ...] = tuple(tuple(point) for point in record["points"])
        if len(set(points)) < MIN_CONTROL_POINTS or any(
            len(point) != WORLD_XY_COORDINATES or not all(math.isfinite(value) for value in point) for point in points
        ):
            raise ValueError("Invalid spline control points")
        stored_members: tuple[SplineMember, ...] = tuple(
            SplineMember(member["object_id"], member.get("proof")) for member in record["members"]
        )
        members: list[SplineMember] = []
        for member in stored_members:
            if type(member.object_id) is not int or member.object_id in member_ids:
                raise ValueError("Invalid or repeated spline member ID")
            if member.proof is not None and not isinstance(member.proof, str):
                raise ValueError("Invalid spline member proof")
            # Older proofs omit record bytes or team membership, so retain only their guides.
            if member.proof is not None and not member.proof.startswith(RECORD_PROOF_PREFIX):
                member = replace(member, proof=None)
            members.append(member)
            member_ids.add(member.object_id)
        groups.append(
            SplineGroup(group_id, points, SplineSettings(**settings), gesture, record["mirror"], tuple(members))
        )
    return tuple(groups)


def read_groups(sidecar: Sidecar) -> tuple[SplineGroup, ...]:
    encoded: str | None = dict(sidecar.extra).get(SPLINE_GROUPS_KEY)
    if encoded is None:
        return ()
    try:
        return _decode_groups(encoded)
    except (KeyError, TypeError, ValueError):
        # Unknown or damaged records stay in the sidecar verbatim. A write checks them again and reports the failure.
        return ()


def write_groups(sidecar: Sidecar, groups: tuple[SplineGroup, ...]) -> Sidecar:
    extra: dict[str, str] = dict(sidecar.extra)
    if SPLINE_GROUPS_KEY in extra:
        _decode_groups(extra[SPLINE_GROUPS_KEY])
    if groups:
        extra[SPLINE_GROUPS_KEY] = json.dumps([asdict(group) for group in groups], sort_keys=True)
    else:
        extra.pop(SPLINE_GROUPS_KEY, None)
    return replace(sidecar, extra=tuple(sorted(extra.items())))


def calculate_member_proofs(
    map_bytes: bytes, roster: tuple[ObjectInfo, ...], object_ids: set[int],
) -> dict[int, SplineMember]:
    if not object_ids or not roster:
        return {}
    objects: ModuleType = kernel.import_kernel_module("ted_objects")
    records: list[ChunkNode] = objects._object_records(kernel.parse_readonly(map_bytes))
    source: memoryview = memoryview(map_bytes)
    seen_ids: set[int] = set()
    members: dict[int, SplineMember] = {}
    # The roster follows record occurrence order. A repeated ID cannot prove ownership.
    for object_info, record in zip(roster, records, strict=True):
        object_id: int = object_info.objectid
        if object_id not in object_ids:
            continue
        if object_id in seen_ids:
            members.pop(object_id, None)
            continue
        seen_ids.add(object_id)
        offset: int = record.src_span.offset
        end: int = offset + record.src_span.length
        # Team membership lives outside the serialized object record.
        team_flag: bytes = bytes((object_info.has_team_entry,))
        digest: str = hashlib.sha256(source[offset:end].tobytes() + team_flag).hexdigest()
        members[object_id] = SplineMember(object_id, RECORD_PROOF_PREFIX + digest)
    return members


def matching_members(
    members: tuple[SplineMember, ...], roster: tuple[ObjectInfo, ...], map_bytes: bytes,
) -> frozenset[SplineMember]:
    tracked_ids: set[int] = {member.object_id for member in members if member.proof is not None}
    current: dict[int, SplineMember] = calculate_member_proofs(map_bytes, roster, tracked_ids)
    return frozenset(member for member in members if current.get(member.object_id) == member)


def prune_members(sidecar: Sidecar, roster: tuple[ObjectInfo, ...], map_bytes: bytes) -> Sidecar:
    groups: tuple[SplineGroup, ...] = read_groups(sidecar)
    if not groups:
        return sidecar
    matched: frozenset[SplineMember] = matching_members(
        tuple(member for group in groups for member in group.members), roster, map_bytes
    )
    kept: list[SplineGroup] = []
    for group in groups:
        members: tuple[SplineMember, ...] = tuple(member for member in group.members if member in matched)
        # Keep guides whose sidecar predates the current ownership proof.
        has_legacy_guide: bool = all(member.proof is None for member in group.members)
        if members or has_legacy_guide:
            kept.append(replace(group, members=members))
    return sidecar if tuple(kept) == groups else write_groups(sidecar, tuple(kept))


def shift_groups(
    sidecar: Sidecar, before: tuple[ObjectInfo, ...], before_bytes: bytes,
    after: tuple[ObjectInfo, ...], after_bytes: bytes, offset: WorldPoint,
) -> Sidecar:
    checked: Sidecar = prune_members(sidecar, before, before_bytes)
    groups: tuple[SplineGroup, ...] = read_groups(checked)
    if not groups:
        return checked
    # Shift preserves record IDs, so only previously proven members can take a proof from the shifted roster.
    member_ids: set[int] = {member_id for group in groups for member_id in group.member_ids}
    shifted_members: dict[int, SplineMember] = calculate_member_proofs(after_bytes, after, member_ids)
    dx_world: float
    dy_world: float
    dx_world, dy_world = offset
    shifted: list[SplineGroup] = []
    for group in groups:
        members: tuple[SplineMember, ...] = tuple(
            shifted_members[member_id] for member_id in group.member_ids if member_id in shifted_members
        )
        if members or not group.members:
            points: tuple[WorldPoint, ...] = tuple((x + dx_world, y + dy_world) for x, y in group.points)
            shifted.append(replace(group, points=points, members=members))
    return write_groups(checked, tuple(shifted))
