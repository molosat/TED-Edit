"""Typed read views over a parsed .ted. Five-state total reads
via a two-phase algorithm; no writes, no heuristics. Stdlib only."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import struct

from . import ted_fields
from .ted_format import ANY, ChunkBody, MiniBody, RawBody
from .ted_fields import layout_is_valid

def _hex(b: bytes) -> str:
    return b.hex()  # lowercase, no separators


def _raw_json(raw):
    """Serialize inline bytes while preserving bounded raw-byte objects."""
    return raw if isinstance(raw, dict) else _hex(raw)


def _bounded_raw(payload: bytes) -> dict:
    return {"sha256": hashlib.sha256(payload).hexdigest(),
            "length": len(payload)}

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
    raw_bytes: "bytes | dict | None" = None
    ambiguous_kind: "str | None" = None
    occurrences: tuple = ()
    context: "dict | None" = None
    at_info: "dict | None" = None

    @classmethod
    def value_(cls, value, raw, row): return cls("value", row, value=value, raw_bytes=raw)
    @classmethod
    def value_at(cls, value, element_raw, row, at_info):
        return cls("value", row, value=value, raw_bytes=element_raw,
                   at_info=at_info)
    @classmethod
    def unset(cls, row): return cls("unset", row)
    @classmethod
    def absent(cls, row): return cls("absent", row)
    @classmethod
    def unknown(cls, row): return cls("unknown", row)
    @classmethod
    def ambiguous(cls, kind, row, raw=None, occurrences=(), context=None):
        return cls("ambiguous", row, raw_bytes=raw, ambiguous_kind=kind,
                   occurrences=tuple(occurrences), context=context)

    def to_json(self) -> dict:
        if self.state == "value":
            if self.at_info is not None:
                return {"state": "value", "value": self.value,
                        "at": self.at_info,
                        "raw_bytes": _raw_json(self.raw_bytes)}
            return {"state": "value", "value": self.value,
                    "raw_bytes": _raw_json(self.raw_bytes)}
        if self.state == "ambiguous":
            out = {"state": "ambiguous", "ambiguous_kind": self.ambiguous_kind}
            if self.ambiguous_kind == "codec-invalid":
                out["raw_bytes"] = _raw_json(self.raw_bytes)
            elif self.ambiguous_kind in {
                    "context-missing", "context-invalid", "context-duplicate"}:
                out["context"] = self.context
                if self.ambiguous_kind == "context-invalid":
                    out["raw_bytes"] = _raw_json(self.raw_bytes)
                elif self.ambiguous_kind == "context-duplicate":
                    out["occurrences"] = [
                        {"path": o["path"],
                         "raw_bytes": _raw_json(o["raw_bytes"])}
                        for o in self.occurrences]
            else:
                out["occurrences"] = [
                    {"path": o["path"],
                     "raw_bytes": _raw_json(o["raw_bytes"])}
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
        # A blob-window placement addresses a cell inside a raw leaf, so
        # it resolves the chunk itself even when the row has a mini_id
        # (t-series: the land c:10C mini vs space c:105 cell pairing).
        occurrences = (
            view._chunk_occurrences(placement)
            if row.mini_id is None or placement.blob_window is not None
            else view._placement_occurrences(placement, row.mini_id, target)
        )
        if len(occurrences) > 1:
            return ("duplicate", tuple(occurrences))
        if occurrences:
            matched.append((placement, occurrences[0]))

    if not matched:
        return ("absent",)
    if len(matched) > 1:
        return ("multiple", tuple(occ for _, occ in matched))
    return ("one", matched[0][0], matched[0][1])


class ViewMemos:
    """The memos a MapView derives from one tree, independent of ``kind``.

    They reference the tree's nodes but not the TedFile itself, so a cache
    can keep them per tree (ted_edit keeps them while the tree lives)
    without keeping the tree alive.
    """

    __slots__ = ("deg_paths", "walks", "degraded", "object_groups", "object_index")

    def __init__(self, ted):
        self.deg_paths = {d.path for d in ted.degradations}
        self.walks = {}
        self.degraded = {}
        self.object_groups = {}
        self.object_index = None

    def rebased(self, ted, replaced, *, keep_object_index):
        """These memos for ``ted``, a tree of exactly this tree's shape.

        ``replaced`` maps id(node) of this tree to ``(node, new_node)`` for
        every node ``ted`` holds in its place (CopyOnWrite.replaced); every
        other node must be shared, at the same position, and the
        degradations must be the same. Only valid then: the caller proves
        the shape (ted_edit's local checks). ``keep_object_index`` keeps the
        OBJECTID index, valid only if no OBJECTID payload changed.
        """
        memos = ViewMemos.__new__(ViewMemos)
        memos.deg_paths = {d.path for d in ted.degradations}
        if memos.deg_paths != self.deg_paths:
            raise ValueError("rebased memos need the same degradations")
        memos.degraded = dict(self.degraded)
        memos.walks = {
            key: _rebased_candidates(candidates, replaced)
            for key, candidates in self.walks.items()}
        memos.object_groups = {
            key: {idx: list(_rebased_candidates(candidates, replaced))
                  for idx, candidates in groups.items()}
            for key, groups in self.object_groups.items()}
        memos.object_index = self.object_index if keep_object_index else None
        return memos


def _rebased_candidates(candidates, replaced):
    out = []
    for node, occurrence_path in candidates:
        pair = replaced.get(id(node))
        if pair is not None and pair[0] is node:
            node = pair[1]
        out.append((node, occurrence_path))
    return tuple(out)


class MapView:
    """Read view over one parsed tree.

    Placement walks, degradation verdicts and OBJECTID lookups are memoized
    per path, so resolving N targets costs one walk per distinct placement
    rather than N. The view treats its tree as immutable; call
    ``invalidate()`` after mutating ``self.ted`` in place. ``memos`` adopts
    a ViewMemos of this same tree (shared, not copied).
    """

    def __init__(self, ted, kind="Unknown", *, memos=None):
        self.ted = ted
        self.kind = kind
        if memos is None:
            self.invalidate()
        else:
            self._adopt(memos)

    def invalidate(self):
        """Drop every memo derived from the tree."""
        self._adopt(ViewMemos(self.ted))

    def _adopt(self, memos):
        self.memos = memos
        self._deg_paths = memos.deg_paths
        self._walks = memos.walks
        self._degraded = memos.degraded
        self._object_groups = memos.object_groups

    @staticmethod
    def _matching_chunks(nodes, expected_id):
        counts = {}
        for node in nodes:
            occurrence = counts.get(node.type_id, 0)
            counts[node.type_id] = occurrence + 1
            if expected_id == ANY or node.type_id == expected_id:
                yield node, occurrence

    def resolve_objectid(self, objectid):
        """``ted_objects.resolve_objectid`` over a once-built index."""
        if self.memos.object_index is None:
            from . import ted_objects
            self.memos.object_index = ted_objects.ObjectIndex(self.ted)
        return self.memos.object_index.resolve(objectid)

    def _path_is_degraded(self, path):
        key = tuple(path)
        verdict = self._degraded.get(key)
        if verdict is None:
            verdict = self._degraded[key] = self._walk_degraded(key)
        return verdict

    def _walk_degraded(self, path):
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

    def _placement_is_degraded(self, placement):
        return self._path_is_degraded(placement.path)

    def _walk(self, path):
        """Memoized ``_walk_chunks``: the ``(node, occurrence_path)`` tuple."""
        key = tuple(path)
        candidates = self._walks.get(key)
        if candidates is None:
            candidates = self._walks[key] = tuple(self._walk_chunks(key))
        return candidates

    def _walk_chunks(self, path):
        """Every chunk node at a bare placement path, in tree order."""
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
        return candidates

    def _candidates_of_object(self, path, idx):
        """The walk candidates under object record occurrence ``idx``."""
        key = tuple(path)
        groups = self._object_groups.get(key)
        if groups is None:
            groups = self._object_groups[key] = {}
            for candidate in self._walk(key):
                for occurrence in {occurrence
                                   for element, occurrence in candidate[1]
                                   if element == ("c", 0x44C)}:
                    groups.setdefault(occurrence, []).append(candidate)
        return groups.get(idx, [])

    def _placement_occurrences(self, placement, mini_id, target):
        path = placement.path
        if not path:
            return []

        candidates = list(self._walk(path))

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
            idx = self.resolve_objectid(target["objectid"])
            if "env" in target or "slot" in target:
                candidates = [
                    candidate for candidate in candidates
                    if any(
                        element == ("c", 0x44C) and occurrence == idx
                        for element, occurrence in candidate[1]
                    )
                ]
            else:
                candidates = self._candidates_of_object(path, idx)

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

    def _chunk_occurrences(self, placement):
        """Return raw chunk nodes at a chunk-payload placement."""
        path = placement.path
        if not path:
            return []

        return [
            {"path": occurrence_path, "node": node}
            for node, occurrence_path in self._walk(path)
            if isinstance(node.body, RawBody)
        ]

    @staticmethod
    def _bare_path(path):
        return tuple(element for element, _ in path)

    def _node_at_occurrence_path(self, path):
        """Find a chunk node by its canonical occurrence-qualified path."""
        if not path:
            return None

        siblings = self.ted.roots
        node = None
        for index, (element, occurrence) in enumerate(path):
            kind, expected_id = element
            if kind != "c":
                return None
            matching = [child for child in siblings
                        if child.type_id == expected_id]
            if occurrence < 0 or occurrence >= len(matching):
                return None
            node = matching[occurrence]
            if index + 1 < len(path):
                if not isinstance(node.body, ChunkBody):
                    return None
                siblings = node.body.children
        return node

    def _node_body_payload(self, node):
        """Return a node's body bytes, excluding its eight-byte header."""
        source = getattr(self.ted, "_source", None)
        if source is not None:
            start = node.src_span.offset + 8
            end = node.src_span.offset + node.src_span.length
            return bytes(source[start:end])
        if isinstance(node.body, RawBody):
            return node.body.payload
        if isinstance(node.body, MiniBody):
            return b"".join(
                bytes((mini.mini_id, len(mini.payload))) + mini.payload
                for mini in node.body.minis
            )
        return b"".join(
            struct.pack("<II", child.type_id, child.raw_size_word)
            + self._node_body_payload(child)
            for child in node.body.children
        )

    @staticmethod
    def _context_info(binding, intended, resolved_prefix):
        return {
            "name": binding["name"],
            "mini_id": binding["mini_id"],
            "intended_path": path_str(tuple(intended)),
            "resolved_prefix": path_str(tuple(resolved_prefix)),
        }

    def _resolve_context_binding(self, binding, anchor_path, anchor_node):
        rel_path = tuple(binding["rel_path"])
        intended = list(anchor_path)
        intended.extend((element, 0) for element in rel_path)
        intended.append((("m", binding["mini_id"]), 0))

        current = anchor_node
        resolved_prefix = list(anchor_path)
        if current is None:
            info = self._context_info(binding, intended, resolved_prefix)
            return ("context-missing", binding, info)
        for rel_index, element in enumerate(rel_path):
            kind, expected_id = element
            if kind != "c" or not isinstance(current.body, ChunkBody):
                info = self._context_info(binding, intended, resolved_prefix)
                return ("context-missing", binding, info)
            matches = [
                (child, occurrence)
                for child, occurrence in self._matching_chunks(
                    current.body.children, expected_id)
            ]
            if not matches:
                info = self._context_info(binding, intended, resolved_prefix)
                return ("context-missing", binding, info)
            if len(matches) > 1:
                occurrences = []
                for child, occurrence in matches:
                    child_path = tuple(resolved_prefix) + (
                        (("c", child.type_id), occurrence),)
                    occurrences.append({
                        "path": path_str(child_path),
                        "raw_bytes": _bounded_raw(
                            self._node_body_payload(child)),
                    })
                info = self._context_info(binding, intended, resolved_prefix)
                return ("context-duplicate", binding, info, occurrences)

            child, occurrence = matches[0]
            actual_path = tuple(resolved_prefix) + (
                (("c", child.type_id), occurrence),)
            intended[len(anchor_path) + rel_index] = (
                ("c", child.type_id), occurrence)
            current = child
            resolved_prefix = list(actual_path)

        if not isinstance(current.body, MiniBody):
            info = self._context_info(binding, intended, resolved_prefix)
            return ("context-missing", binding, info)

        mini_matches = [
            (mini, occurrence)
            for mini, occurrence in self._matching_minis(
                current.body.minis, binding["mini_id"])
        ]
        if not mini_matches:
            info = self._context_info(binding, intended, resolved_prefix)
            return ("context-missing", binding, info)
        if len(mini_matches) > 1:
            occurrences = []
            for mini, occurrence in mini_matches:
                mini_path = tuple(resolved_prefix) + (
                    (("m", mini.mini_id), occurrence),)
                occurrences.append({
                    "path": path_str(mini_path),
                    "raw_bytes": mini.payload,
                })
            info = self._context_info(binding, intended, resolved_prefix)
            return ("context-duplicate", binding, info, occurrences)

        mini, occurrence = mini_matches[0]
        mini_path = tuple(resolved_prefix) + (
            (("m", mini.mini_id), occurrence),)
        intended[-1] = (("m", mini.mini_id), occurrence)
        resolved_prefix = list(mini_path)
        info = self._context_info(binding, intended, resolved_prefix)
        codec = ted_fields.CODECS[binding["codec_name"]]
        try:
            value = codec.decode(mini.payload)
        except ted_fields.CodecInvalid:
            return ("context-invalid", binding, info, mini.payload)
        return ("ok", binding["name"], value)

    @staticmethod
    def _matching_minis(minis, expected_id):
        occurrence = 0
        for mini in minis:
            if mini.mini_id == expected_id:
                yield mini, occurrence
                occurrence += 1

    def _resolve_context(self, row, grid_occurrence):
        """Resolve all grid dimensions from the matched grid's anchor."""
        grid_path = grid_occurrence["path"]

        # Degradation has global precedence over every binding failure.  The
        # kernel degradation paths are occurrence-free, so the selected
        # occurrence path is reduced to the same representation here.
        for binding in row.context:
            anchor_path = grid_path[:binding["anchor_depth"]]
            context_path = self._bare_path(anchor_path) + tuple(
                binding["rel_path"])
            if self._path_is_degraded(context_path):
                return ("unknown",)

        context = {}
        for binding in row.context:
            anchor_path = grid_path[:binding["anchor_depth"]]
            anchor_node = self._node_at_occurrence_path(anchor_path)
            result = self._resolve_context_binding(
                binding, anchor_path, anchor_node)
            if result[0] != "ok":
                return result
            context[result[1]] = result[2]
        return ("ok", context)

    @staticmethod
    def _addressed_grid_read(row, payload, value, at):
        """Build an addressed read from a successfully decoded grid.

        The grid codec's flat value is in storage order.  This view-layer
        operation applies the independently recorded visible-axis mapping to
        select one element without changing that codec value.
        """
        if row.mini_id is not None:
            raise ValueError("at is only valid for grid fields")

        layout = row.layout
        if not layout_is_valid(layout):
            raise ValueError("grid layout is invalid")
        if (layout is None
                or any(layout[key] is None for key in (
                    "x_axis_storage", "y_axis_storage",
                    "x_reversed", "y_reversed"))
                or {layout["x_axis_storage"],
                    layout["y_axis_storage"]} != {"fast", "slow"}):
            raise ValueError("grid layout is unavailable for addressed reads")

        try:
            x, y = at
        except (TypeError, ValueError):
            raise ValueError("at must be a two-element (x, y) pair") from None
        if (type(x) is not int or type(y) is not int):
            raise ValueError("at coordinates must be integers")

        nx, ny = value["nx"], value["ny"]
        fast_axis_mini = layout["fast_axis_mini"]
        if fast_axis_mini is None:
            if nx != ny:
                raise ValueError(
                    "addressed reads need fast_axis_mini for non-square grids")
            fast_count = slow_count = nx
        else:
            dimensions = (nx, ny)
            fast_count = dimensions[fast_axis_mini]
            slow_count = dimensions[1 - fast_axis_mini]

        x_count = (fast_count if layout["x_axis_storage"] == "fast"
                    else slow_count)
        y_count = (fast_count if layout["y_axis_storage"] == "fast"
                    else slow_count)
        if not (0 <= x < x_count and 0 <= y < y_count):
            raise ValueError("at coordinate is out of bounds")

        x_index = x_count - 1 - x if layout["x_reversed"] else x
        y_index = y_count - 1 - y if layout["y_reversed"] else y
        if layout["x_axis_storage"] == "fast":
            fast, slow = x_index, None
        else:
            slow, fast = x_index, None
        if layout["y_axis_storage"] == "fast":
            fast = y_index
        else:
            slow = y_index

        index = slow * fast_count + fast
        byte_offset = index * 4
        element_raw = payload[byte_offset:byte_offset + 4]
        return FieldRead.value_at(
            value["elements"][index],
            element_raw,
            row,
            {"x": x, "y": y, "index": index,
             "byte_offset": byte_offset},
        )

    def get(self, field_name, target=None, at=None):
        row = ted_fields.REGISTRY[field_name]

        # An addressed read is a grid-only API.  Check this independently of
        # placement resolution so a scalar field cannot silently return
        # Absent when the caller supplied an invalid addressed-read request.
        if at is not None and row.mini_id is not None:
            raise ValueError("at is only valid for grid fields")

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
                        "raw_bytes": (
                            o["payload"] if "payload" in o
                            else _bounded_raw(o["node"].body.payload)
                        ),
                    }
                    for o in resolved[1]
                ],
            )

        # Phase B: decode only the uniquely resolved payload.
        placement, occurrence = resolved[1], resolved[2]
        if placement.blob_window is not None:
            # Blob-window placement (p-series scrolling banks; per-
            # placement since the t-series space camera): a fixed guarded
            # byte offset inside a raw-leaf chunk payload.
            if at is not None:
                raise ValueError("at is only valid for grid fields")
            window = placement.blob_window
            payload = bytes(occurrence["node"].body.payload)
            off = window["byte_offset"]
            length = window["byte_length"]
            ok = (window["blob_length"] is None
                  or len(payload) == window["blob_length"])
            ok = ok and off + length <= len(payload)
            guard = window["guard_prefix"]
            if ok and guard is not None:
                ok = payload[off - len(guard):off] == guard
            if not ok:
                return FieldRead.ambiguous(
                    "codec-invalid", row, raw=_bounded_raw(payload))
            cell = payload[off:off + length]
            if row.codec.is_unset(cell):
                return FieldRead.unset(row)
            try:
                value = row.codec.decode(cell)
            except ted_fields.CodecInvalid:
                return FieldRead.ambiguous("codec-invalid", row, raw=cell)
            return FieldRead.value_(value, cell, row)
        if row.mini_id is None:
            context_result = self._resolve_context(row, occurrence)
            context_tag = context_result[0]
            if context_tag == "unknown":
                return FieldRead.unknown(row)
            if context_tag != "ok":
                raw = context_result[3] if len(context_result) > 3 else None
                occurrences = (
                    context_result[3]
                    if context_tag == "context-duplicate" else ()
                )
                info_index = 2
                return FieldRead.ambiguous(
                    context_tag,
                    row,
                    raw=raw if context_tag == "context-invalid" else None,
                    occurrences=occurrences,
                    context=context_result[info_index],
                )
            ctx = context_result[1]
            payload = occurrence["node"].body.payload
            if len(payload) != ctx["nx"] * ctx["ny"] * row.payload_lengths:
                return FieldRead.ambiguous(
                    "codec-invalid", row, raw=_bounded_raw(payload))
            try:
                value = row.codec.decode(payload, ctx)
            except ted_fields.CodecInvalid:
                return FieldRead.ambiguous(
                    "codec-invalid", row, raw=_bounded_raw(payload))
            if at is not None:
                return self._addressed_grid_read(row, payload, value, at)
            return FieldRead.value_(value, _bounded_raw(payload), row)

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
            "terrain.water_bump_high",
            "terrain.water_bump_low",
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

    def layer_materials(self) -> list[dict]:
        """Per-slot roster of every registered layer material field
        (2026-08-29 decode-tail promotion) plus the two texture strings."""
        names = (
            "terrain.layer_color", "terrain.layer_normal",
            "terrain.layer_shininess", "terrain.layer_texture_scale",
            "terrain.layer_z_angle", "terrain.layer_tilt_angle",
            "terrain.layer_diffuse", "terrain.layer_specular",
            "terrain.layer_lock", "terrain.layer_hard_edge",
            "terrain.layer_surface_type", "terrain.layer_hole",
        )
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
