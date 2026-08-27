"""Typed read views over a parsed .ted. Five-state total reads
via a two-phase algorithm; no writes, no heuristics. Stdlib only."""
from __future__ import annotations
from dataclasses import dataclass

from . import ted_fields
from .ted_format import ANY, ChunkBody, MiniBody, RawBody

def _hex(b: bytes) -> str:
    return b.hex()  # lowercase, no separators

def path_str(path) -> str:
    """Campaign string form. `path` is a tuple of (element, occurrence) pairs
    where element is ("c", id) or ("m", id)."""
    parts = []
    for (kind, ident), occ in path:
        parts.append(f"{kind}:{ident}:{occ}")
    return "/".join(parts)

@dataclass(frozen=True)
class FieldRead:
    state: str
    row: object = None
    value: object = None
    raw_bytes: "bytes | None" = None
    ambiguous_kind: "str | None" = None
    occurrences: tuple = ()

    @classmethod
    def value_(cls, value, raw, row): return cls("value", row, value=value, raw_bytes=raw)
    @classmethod
    def unset(cls, row): return cls("unset", row)
    @classmethod
    def absent(cls, row): return cls("absent", row)
    @classmethod
    def unknown(cls, row): return cls("unknown", row)
    @classmethod
    def ambiguous(cls, kind, row, raw=None, occurrences=()):
        return cls("ambiguous", row, raw_bytes=raw, ambiguous_kind=kind,
                   occurrences=tuple(occurrences))

    def to_json(self) -> dict:
        if self.state == "value":
            return {"state": "value", "value": self.value, "raw_bytes": _hex(self.raw_bytes)}
        if self.state == "ambiguous":
            out = {"state": "ambiguous", "ambiguous_kind": self.ambiguous_kind}
            if self.ambiguous_kind == "codec-invalid":
                out["raw_bytes"] = _hex(self.raw_bytes)
            else:
                out["occurrences"] = [
                    {"path": o["path"], "raw_bytes": _hex(o["raw_bytes"])}
                    for o in self.occurrences]
            return out
        return {"state": self.state}  # unset | absent | unknown


@dataclass(frozen=True)
class EnvView:
    _map: "MapView"
    index: int

    def get(self, field_name) -> FieldRead:
        return self._map.get(field_name, target={"env": self.index})


class ObjectRoster:
    state = "blocked"

    def __iter__(self):
        raise RuntimeError("object roster is blocked")

    def get(self, field_name):
        raise RuntimeError("object roster is blocked")


_BLOCKED_OBJECT_ROSTER = ObjectRoster()


def _resolve_single(view, row, target):
    """Classify Phase A without decoding the uniquely resolved payload.

    The tagged result is shared by reads and write preflight so their
    structural precedence cannot diverge.
    """
    if row.access == "blocked":
        return ("unknown-blocked",)

    placements = row.paths
    if any(view._placement_is_degraded(p) for p in placements):
        return ("degraded",)

    matched = []
    for placement in placements:
        occurrences = view._placement_occurrences(
            placement, row.mini_id, target)
        if len(occurrences) > 1:
            return ("duplicate", tuple(occurrences))
        if occurrences:
            matched.append((placement, occurrences[0]))

    if not matched:
        return ("absent",)
    if len(matched) > 1:
        return ("multiple", tuple(occ for _, occ in matched))
    return ("one", matched[0][0], matched[0][1])


class MapView:
    def __init__(self, ted, kind="Unknown"):
        self.ted = ted
        self.kind = kind
        self._deg_paths = {d.path for d in ted.degradations}

    @staticmethod
    def _matching_chunks(nodes, expected_id):
        counts = {}
        for node in nodes:
            occurrence = counts.get(node.type_id, 0)
            counts[node.type_id] = occurrence + 1
            if expected_id == ANY or node.type_id == expected_id:
                yield node, occurrence

    def _placement_is_degraded(self, placement):
        path = placement.path
        if not path:
            return False

        candidates = []
        for node, occurrence in self._matching_chunks(
                self.ted.roots, path[0][1]):
            candidates.append((node, (("c", node.type_id),), occurrence))

        for depth in range(len(path)):
            next_candidates = []
            for node, node_path, _ in candidates:
                if (isinstance(node.body, RawBody)
                        and node_path in self._deg_paths):
                    return True
                if depth + 1 == len(path):
                    continue
                if not isinstance(node.body, ChunkBody):
                    continue
                expected_id = path[depth + 1][1]
                for child, occurrence in self._matching_chunks(
                        node.body.children, expected_id):
                    next_candidates.append((
                        child,
                        node_path + (("c", child.type_id),),
                        occurrence,
                    ))
            candidates = next_candidates
        return False

    def _placement_occurrences(self, placement, mini_id, target):
        path = placement.path
        if not path:
            return []

        candidates = []
        for node, occurrence in self._matching_chunks(
                self.ted.roots, path[0][1]):
            candidates.append((
                node,
                ((("c", node.type_id), occurrence),),
            ))

        for depth in range(1, len(path)):
            next_candidates = []
            expected_id = path[depth][1]
            for node, occurrence_path in candidates:
                if not isinstance(node.body, ChunkBody):
                    continue
                for child, occurrence in self._matching_chunks(
                        node.body.children, expected_id):
                    next_candidates.append((
                        child,
                        occurrence_path + ((("c", child.type_id), occurrence),),
                    ))
            candidates = next_candidates

        if target is not None and "env" in target:
            env_candidates = [
                candidate for candidate in candidates
                if candidate[0].type_id == 0x6
            ]
            env_index = target["env"]
            candidates = (
                [env_candidates[env_index]]
                if 0 <= env_index < len(env_candidates) else []
            )

        if target is not None and "slot" in target:
            slot = target["slot"]
            candidates = (
                [candidates[slot]]
                if 0 <= slot < len(candidates) else []
            )

        if target is not None and "objectid" in target:
            from . import ted_objects
            idx = ted_objects.resolve_objectid(self.ted, target["objectid"])
            candidates = [
                candidate for candidate in candidates
                if any(
                    element == ("c", 0x44C) and occurrence == idx
                    for element, occurrence in candidate[1]
                )
            ]

        occurrences = []
        for node, occurrence_path in candidates:
            if not isinstance(node.body, MiniBody):
                continue
            mini_occurrence = 0
            for mini in node.body.minis:
                if mini.mini_id != mini_id:
                    continue
                occurrences.append({
                    "path": occurrence_path + ((("m", mini_id), mini_occurrence),),
                    "payload": mini.payload,
                })
                mini_occurrence += 1

        return occurrences

    def get(self, field_name, target=None):
        row = ted_fields.REGISTRY[field_name]

        # Phase A: resolve one structurally certain occurrence.
        resolved = _resolve_single(self, row, target)
        tag = resolved[0]
        if tag in ("unknown-blocked", "degraded"):
            return FieldRead.unknown(row)
        if tag == "absent":
            return FieldRead.absent(row)
        if tag in ("duplicate", "multiple"):
            ambiguous_kind = (
                "duplicate-target" if tag == "duplicate"
                else "multiple-placements"
            )
            return FieldRead.ambiguous(
                ambiguous_kind,
                row,
                occurrences=[
                    {
                        "path": path_str(o["path"]),
                        "raw_bytes": o["payload"],
                    }
                    for o in resolved[1]
                ],
            )

        # Phase B: decode only the uniquely resolved payload.
        occurrence = resolved[2]
        payload = occurrence["payload"]
        if row.codec.is_unset(payload):
            return FieldRead.unset(row)
        try:
            value = row.codec.decode(payload)
        except ted_fields.CodecInvalid as exc:
            return FieldRead.ambiguous(
                "codec-invalid", row, raw=(exc.raw or payload))
        return FieldRead.value_(value, payload, row)

    def _placement_count(self, placement):
        path = placement.path
        if not path:
            return 0

        candidates = [
            node for node, _ in self._matching_chunks(
                self.ted.roots, path[0][1])
        ]
        for expected_kind, expected_id in path[1:]:
            if expected_kind != "c":
                return 0
            candidates = [
                child
                for node in candidates
                if isinstance(node.body, ChunkBody)
                for child, _ in self._matching_chunks(
                    node.body.children, expected_id)
            ]
        return len(candidates)

    @property
    def envs(self) -> list[EnvView]:
        placement = ted_fields.REGISTRY["env.fog_start"].paths[0]
        return [EnvView(self, index) for index in range(
            self._placement_count(placement))]

    @property
    def objects(self) -> ObjectRoster:
        return _BLOCKED_OBJECT_ROSTER

    @property
    def map_name(self) -> FieldRead:
        return self.get("map.name")

    def terrain_strings(self) -> dict[str, FieldRead]:
        names = (
            "terrain.water_texture_0",
            "terrain.water_texture_1",
            "terrain.water_texture_2",
        )
        return {name: self.get(name) for name in names}

    def layer_strings(self) -> list[dict]:
        names = ("terrain.layer_color", "terrain.layer_normal")
        placement = ted_fields.REGISTRY[names[0]].paths[0]
        return [
            {name: self.get(name, target={"slot": index}) for name in names}
            for index in range(self._placement_count(placement))
        ]

    def show(self) -> dict:
        fields = []
        envs = self.envs
        for name, row in ted_fields.REGISTRY.items():
            grade_limited = (
                row.applicability != "both"
                and (self.kind == "Unknown" or self.kind != row.applicability)
            )

            def entry(read, env=None):
                result = {
                    "name": name,
                    "read": read.to_json(),
                    "grade": row.grade,
                    "access": row.access,
                    "applicability": row.applicability,
                    "grade_limited": grade_limited,
                }
                if env is not None:
                    result["env"] = env
                return result

            env_scoped = any(
                ("c", 0x06) in placement.path
                for placement in row.paths
            )
            if env_scoped and envs:
                fields.extend(
                    entry(self.get(name, target={"env": env.index}), env.index)
                    for env in envs
                )
            else:
                fields.append(entry(self.get(name)))

        return {"kind": self.kind, "fields": fields}
