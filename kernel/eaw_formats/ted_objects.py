"""Placed-object roster + OBJECTID resolution for .ted maps."""
from __future__ import annotations

import struct
from dataclasses import dataclass

from .ted_format import ChunkBody, ChunkNode, MiniBody, MiniNode

OBJECT_LIST_PATH = (("c", 0x01), ("c", 0x102), ("c", 0x01))
TRANSFORM_PATH_TAIL = (("c", 0x459), ("c", 0x4B0))
TEAM_PATH = (("c", 0x02), ("c", 0x0B))
_OBJECTID, _CRC, _POS, _ROT = 0x00, 0x01, 0x04, 0x05
_TEAM_KEY = 0x0C


class ObjectError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.reason = type(self).__name__
        self.message = message


class ObjectNotFound(ObjectError):
    pass


class ObjectAmbiguous(ObjectError):
    pass


class ObjectListUnreadable(ObjectError):
    pass


class TeamEntryUndecodable(ObjectError):
    pass


@dataclass(frozen=True)
class ObjectRead:
    objectid: int
    type_crc: int
    position: tuple
    rotation: tuple
    has_team_entry: bool
    occurrence_index: int


def _u32(minis, mid):
    for m in minis:
        if m.mini_id == mid and len(m.payload) == 4:
            return struct.unpack("<I", m.payload)[0]
    return None


def _vec3(minis, mid):
    for m in minis:
        if m.mini_id == mid and len(m.payload) == 12:
            return struct.unpack("<3f", m.payload)
    return None


def _object_records(ted):
    """Return the list of 0x44C ChunkNodes, or None if 0x102 absent/empty."""
    lst = ted.find_all(OBJECT_LIST_PATH)
    if not lst:
        return []
    body = lst[0].body
    if not isinstance(body, ChunkBody):
        raise ObjectListUnreadable("object list 0x102/0x01 is not chunk-framed")
    return [c for c in body.children if c.type_id == 0x44C]


def _transform_minis(record):
    if isinstance(record.body, ChunkBody):
        for c459 in record.body.children:
            if c459.type_id != 0x459 or not isinstance(c459.body, ChunkBody):
                continue
            for c4b0 in c459.body.children:
                if c4b0.type_id == 0x4B0 and isinstance(c4b0.body, MiniBody):
                    return c4b0.body.minis
    return None


def _team_keys(ted):
    root_02 = [r for r in ted.roots if r.type_id == 0x02]
    if root_02 and not all(isinstance(r.body, ChunkBody) for r in root_02):
        raise TeamEntryUndecodable(
            "root 0x02 present but opaque (does not decode to 0x0B entries)")
    keys = {}
    for i, entry in enumerate(ted.find_all(TEAM_PATH)):
        if not isinstance(entry.body, MiniBody):
            raise TeamEntryUndecodable(
                f"team entry 0x0B occurrence {i} is not mini-framed")
        oid = _u32(entry.body.minis, _TEAM_KEY)
        if oid is None:
            raise TeamEntryUndecodable(
                f"team entry 0x0B occurrence {i} lacks a u32 mini 0x0C")
        keys.setdefault(oid, []).append(i)
    return keys


def objects_roster(ted):
    records = _object_records(ted)
    team = _team_keys(ted)
    out = []
    for idx, rec in enumerate(records):
        minis = _transform_minis(rec)
        if minis is None:
            raise ObjectListUnreadable(
                f"object record {idx} has no 0x4B0 transform")
        out.append(ObjectRead(
            objectid=_u32(minis, _OBJECTID),
            type_crc=_u32(minis, _CRC),
            position=_vec3(minis, _POS),
            rotation=_vec3(minis, _ROT),
            has_team_entry=_u32(minis, _OBJECTID) in team,
            occurrence_index=idx,
        ))
    return out


class ObjectIndex:
    """One scan of the object list, answering any number of OBJECTID lookups.

    An unreadable list or record makes every lookup refuse, whatever the
    OBJECTID: resolution has always checked the whole list, not only the
    records before a hit. The tree must not change after construction.
    """

    def __init__(self, ted):
        self._unreadable = None
        self._hits = {}
        try:
            records = _object_records(ted)
        except ObjectListUnreadable as exc:
            self._unreadable = exc.message
            return
        for idx, rec in enumerate(records):
            minis = _transform_minis(rec)
            if minis is None:
                self._unreadable = f"object record {idx} has no 0x4B0 transform"
                return
            self._hits.setdefault(_u32(minis, _OBJECTID), []).append(idx)

    def resolve(self, objectid):
        if self._unreadable is not None:
            raise ObjectListUnreadable(self._unreadable)
        try:
            hits = self._hits.get(objectid, ())
        except TypeError:  # unhashable: equal to no stored OBJECTID
            hits = ()
        if not hits:
            raise ObjectNotFound(f"no object with OBJECTID {objectid}")
        if len(hits) > 1:
            raise ObjectAmbiguous(f"OBJECTID {objectid} matches {len(hits)} records")
        return hits[0]


def resolve_objectid(ted, objectid):
    return ObjectIndex(ted).resolve(objectid)


def team_entry_indices(ted, objectid):
    return _team_keys(ted).get(objectid, [])
