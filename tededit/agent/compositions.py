"""Agent composition ownership in sidecar extras; editor placement and scatter remain unchanged.
Builders record their own objects, paint deltas and area records for atomic replacement."""
from __future__ import annotations

from dataclasses import replace
import json
from typing import NotRequired, TypedDict

import numpy as np

from tededit import object_layers
from tededit.agent.authoring import district
from tededit.document import MapDocument
from tededit.history import CHANGED
from tededit.model import ObjectInfo

COMPOSITIONS_KEY = "agent_compositions_v1"
INTERIOR_PROBE_OFFSET_WORLD = 2 * district.GEOMETRY_EPSILON_WORLD


class CompositionRecord(TypedDict):
    kind: str
    owner: str
    area: list[list[float]]
    object_ids: list[int]
    object_proofs: dict[str, str]
    paint_indices: list[int]
    paint_before: list[int]
    paint_after: list[int]
    shape: list[int]
    area_key: str
    added_areas: list[list[list[float]]]
    # Builder measurements later tools read back, such as a district's effective_min_block_size_world.
    details: NotRequired[dict[str, float]]


def read_compositions(document: MapDocument) -> list[CompositionRecord]:
    return json.loads(dict(document.sidecar.extra).get(COMPOSITIONS_KEY, "[]"))


def composition_object_proof(placed: ObjectInfo) -> str:
    # Terrain tools reseat Z automatically. Ignore that coordinate and its raw
    # transform copy, while retaining XY, type and other authored properties.
    normalized: ObjectInfo = replace(placed, position=(*placed.position[:2], 0.0), fields=tuple(
        (name, value) for name, value in placed.fields if name not in ("object.position", "object.transform_minis")))
    return object_layers.record_proof(normalized)


def polygons_overlap(first: district.Polygon, second: district.Polygon) -> bool:
    # Districts can be concave: the convex-footprint separating-axis test misses their overlap.
    if any(_contains_interior(second, point) for point in first):
        return True
    if any(_contains_interior(first, point) for point in second):
        return True

    def side(start: district.Point, end: district.Point, point: district.Point) -> float:
        return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])

    if any(side(start, end, other_start) * side(start, end, other_end) < 0
           and side(other_start, other_end, start) * side(other_start, other_end, end) < 0
           for start, end in district.edges(first) for other_start, other_end in district.edges(second)):
        return True
    # Coincident outlines can overlap with no strictly contained vertices or crossing
    # edges. Probe just inside each edge so adjacent districts sharing a boundary survive.
    for polygon in (first, second):
        winding: float = float(np.sign(sum(start[0] * end[1] - end[0] * start[1]
                                          for start, end in district.edges(polygon))))
        for start, end in district.edges(polygon):
            delta: np.ndarray = np.subtract(end, start)
            length_world: float = float(np.linalg.norm(delta))
            if length_world <= district.GEOMETRY_EPSILON_WORLD:
                continue
            point: district.Point = tuple((np.add(start, end) * district.HALF_RATIO
                + winding * np.array([-delta[1], delta[0]]) * INTERIOR_PROBE_OFFSET_WORLD / length_world).tolist())
            if _contains_interior(first, point) and _contains_interior(second, point):
                return True
    return False


def _contains_interior(polygon: district.Polygon, point: district.Point) -> bool:
    return district.contains_point(polygon, point) and all(
        district.distance(point, start, end) > district.GEOMETRY_EPSILON_WORLD
        for start, end in district.edges(polygon))


def remove_compositions(document: MapDocument, removed: list[CompositionRecord]) -> set[int]:
    if not removed:
        return set()
    extra: dict[str, str] = dict(document.sidecar.extra)
    records: list[CompositionRecord] = read_compositions(document)
    existing_ids: set[int] = {placed.objectid for placed in document.objects}
    ids: set[int] = {object_id for record in removed for object_id in record["object_ids"]} & existing_ids
    # The kernel reuses deleted ids; a replacement object must never be deleted as old dressing.
    proofs: dict[str, str] = {key: proof for record in removed for key, proof in record["object_proofs"].items()}
    ids = {object_id for object_id in ids
           if proofs.get(str(object_id)) == composition_object_proof(document.object(object_id))}
    if ids:
        document.delete_objects(sorted(ids))
    restored: np.ndarray = document.layers.copy()
    for record in reversed(removed):
        # Later manual painting wins; a resized map cannot safely reuse old vertex indices.
        if list(restored.shape) == record["shape"]:
            indices: np.ndarray = np.asarray(record["paint_indices"], dtype=np.intp)
            matches: np.ndarray = restored.flat[indices] == np.asarray(record["paint_after"])
            restored.flat[indices[matches]] = np.asarray(record["paint_before"])[matches]
        areas: list[list[list[float]]] = json.loads(extra.get(record["area_key"], "[]"))
        extra[record["area_key"]] = json.dumps([area for area in areas if area not in record["added_areas"]])
        records.remove(record)
    document._apply_plane("layers", slice(0, document.height), slice(0, document.width),
                          restored, label="Replace composition paint")
    extra[COMPOSITIONS_KEY] = json.dumps(records, sort_keys=True)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Replace composition")
    return ids


def record_composition(document: MapDocument, *, kind: str, owner: str, area: list[list[float]],
                       object_ids: list[int], layers_before: np.ndarray, area_key: str,
                       areas_before: list[list[list[float]]], details: dict[str, float] | None = None) -> None:
    # Metadata alone must not turn an empty district into an undoable map edit.
    if document._run is None or document._run.outcome(document) != CHANGED:
        return
    extra: dict[str, str] = dict(document.sidecar.extra)
    indices: np.ndarray = np.flatnonzero(layers_before != document.layers)
    areas: list[list[list[float]]] = json.loads(extra.get(area_key, "[]"))
    record: CompositionRecord = CompositionRecord(
        kind=kind, owner=owner, area=area, object_ids=object_ids,
        object_proofs={str(object_id): composition_object_proof(document.object(object_id)) for object_id in object_ids},
        paint_indices=indices.tolist(), paint_before=layers_before.flat[indices].tolist(),
        paint_after=document.layers.flat[indices].tolist(), shape=list(layers_before.shape),
        area_key=area_key, added_areas=[polygon for polygon in areas if polygon not in areas_before])
    if details:
        record["details"] = details
    extra[COMPOSITIONS_KEY] = json.dumps([*read_compositions(document), record], sort_keys=True)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Record composition")
