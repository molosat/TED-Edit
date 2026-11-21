"""Bridge deck records and deck geometry: where each place_bridge deck lies, its graded approaches, whether the ground
under it still sits at the deck's walk height and Clear, and how far a point is from it. A natural crossing (a land
bridge or a ford, which place_bridge grades where the planet's own maps place no bridge) is recorded and read as a deck
with no object: a negative id, its walk surface the graded ground. Writes only inside the caller's edit step:
record_bridge_deck and record_natural_crossing (sidecar records) and restore_graded_ground (the ground a deleted
crossing graded, causeway and ramps, put back). It measures no models (tools_terrain does) and refuses nothing
(blockers does)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import json
import math
from typing import Any, TypedDict

import numpy as np

from tededit import shaping, sidecar, slope_rule
from tededit.document import MapDocument
from tededit.terrain import sample_height, sample_heights

# Units walk the terrain, never a prop's mesh: they crossed the forest map's Dathomir bridges on the ford under the
# deck, hidden by it, and shipped UM06_DARK_ALLY's Dathomir bridge stands on a terrain causeway within 2 world units of
# its deck. Points sampled along the deck centre line, on the model and on the ground beneath it:
BRIDGE_DECK_SAMPLE_COUNT = 21
# Ground rising through a deck can poke up anywhere under it, not only on its centre line: the cover check samples the
# whole drawn footprint on this grid, half a terrain cell.
BRIDGE_DECK_COVER_STEP_WORLD = 10.0
# Ground this far below the deck surface hides a standing infantry figure's legs under the deck (and ground this far
# above it buries the deck); a deck whose walk surface rises more than this along its span (an arch) cannot sit on a
# flat causeway.
BRIDGE_DECK_MAX_GAP_WORLD = 4.0
# Sidecar key of the place_bridge deck records: object id -> type CRC, the deck's measured shape, its approaches and
# its causeway bed and graded ground.
BRIDGE_DECKS_KEY = sidecar.AGENT_BRIDGE_DECKS_KEY
BRIDGE_DECKS_UNDO_LABEL = "Bridge deck record"
BRIDGE_GROUND_RESTORE_LABEL = "Remove bridge ground"
# Record keys beside the DeckShape fields: the graded approaches, the bed under the causeway, and every vertex
# place_bridge changed (causeway, pads, ramps and their paint).
APPROACHES_KEY = "approaches"
CAUSEWAY_BED_KEY = "causeway_bed"
GRADED_GROUND_KEY = "graded_ground"
# Record keys of a natural crossing, which has no object to locate it: its kind, where it lies, the rocks dressing it.
CROSSING_KIND_KEY = "crossing"
NATURAL_DECK_KEY = "deck"
DRESSING_IDS_KEY = "dressing_ids"
# Crossing kinds: a bridge prop on its causeway, a land bridge over a dry channel, a ford across a wet one.
BRIDGE_CROSSING = "bridge"
LAND_BRIDGE_CROSSING = "land_bridge"
FORD_CROSSING = "ford"
HALF_RATIO = 0.5
QUARTER_TURN_DEGREES = 90.0


@dataclass(frozen=True)
class DeckShape:
    """A bridge type's deck, measured from its model in pivot-relative world units."""
    walk_height_world: float
    span_world: float
    usable_span_world: float
    width_world: float
    centre_x_world: float
    centre_y_world: float
    is_long_x: bool


@dataclass(frozen=True)
class BridgeDeck:
    """One placed deck in world space, located from its object's current position and heading."""
    object_id: int
    midpoint: tuple[float, float]
    direction: tuple[float, float]
    span_world: float
    usable_span_world: float
    width_world: float
    surface_world: float


@dataclass(frozen=True)
class DeckGround:
    """The ground under a deck against its walk surface: the gap and passability along its centre line, the cover over
    its whole drawn footprint."""
    lowest_gap_world: float
    highest_cover_world: float
    blocked_point_count: int


@dataclass(frozen=True)
class DeckApproaches:
    """The ground place_bridge graded past each deck end, as wide as the approach: an abutment pad at the deck's
    height, then a ramp down (or up) to the bank."""
    width_world: float
    pad_length_world: float
    ramp_lengths_world: tuple[float, float]


class CausewayBed(TypedDict):
    """The vertices place_bridge changed in and beside the deck footprint (the causeway over the channel), as flat
    indices into the planes of ``shape``, with their heights and passability before and after the bridge."""
    shape: list[int]
    indices: list[int]
    heights_before: list[int]
    heights_after: list[int]
    passability_before: list[int]
    passability_after: list[int]


class GradedGround(CausewayBed):
    """Every vertex place_bridge changed anywhere on the map (causeway, pads, both ramps), with its paint slot before
    and after as well."""
    layers_before: list[int]
    layers_after: list[int]


@dataclass(frozen=True)
class RecordedCrossing:
    """A recorded crossing still on the map: its deck, and its approaches, causeway bed and graded ground when its
    record holds them (records written before each was kept lack it); a natural crossing also names its kind and the
    rocks place_bridge dressed it with."""
    deck: BridgeDeck
    approaches: DeckApproaches | None
    causeway_bed: CausewayBed | None
    graded_ground: GradedGround | None
    kind: str = BRIDGE_CROSSING
    dressing_ids: tuple[int, ...] = ()


def locate_deck(object_id: int, position: tuple[float, float, float], heading_degrees: float,
                shape: DeckShape) -> BridgeDeck:
    """The deck of a bridge at ``position`` and ``heading_degrees``: the renderer lays a model's x axis along world
    (cos, sin) of heading + 90 degrees, the convention place_bridge places by."""
    angle: float = math.radians(heading_degrees + QUARTER_TURN_DEGREES)
    cosine: float = math.cos(angle)
    sine: float = math.sin(angle)
    midpoint: tuple[float, float] = (
        position[0] + cosine * shape.centre_x_world - sine * shape.centre_y_world,
        position[1] + sine * shape.centre_x_world + cosine * shape.centre_y_world)
    direction: tuple[float, float] = (cosine, sine) if shape.is_long_x else (-sine, cosine)
    return BridgeDeck(object_id, midpoint, direction, shape.span_world, shape.usable_span_world, shape.width_world,
                      position[2] + shape.walk_height_world)


def measure_deck_ground(document: MapDocument, deck: BridgeDeck) -> DeckGround:
    ground_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    offsets_world: np.ndarray = np.linspace(-deck.usable_span_world * HALF_RATIO, deck.usable_span_world * HALF_RATIO,
                                            BRIDGE_DECK_SAMPLE_COUNT)
    points: np.ndarray = np.asarray(deck.midpoint) + offsets_world[:, None] * np.asarray(deck.direction)
    heights_world: list[float] = [sample_height(ground_world, *point) for point in points]
    cells: np.ndarray = np.rint(points / shaping.CELL).astype(int)
    rows: np.ndarray = np.clip(cells[:, 1], 0, document.passability.shape[0] - 1)
    columns: np.ndarray = np.clip(cells[:, 0], 0, document.passability.shape[1] - 1)
    codes: np.ndarray = document.passability[rows, columns]
    cover_points: np.ndarray = sample_footprint_points(deck, BRIDGE_DECK_COVER_STEP_WORLD)
    cover_heights_world: np.ndarray = sample_heights(ground_world, cover_points[:, 0], cover_points[:, 1])
    return DeckGround(deck.surface_world - min(heights_world), float(cover_heights_world.max()) - deck.surface_world,
                      int(np.count_nonzero(codes != slope_rule.CLEAR)))


def sample_footprint_points(deck: BridgeDeck, step_world: float) -> np.ndarray:
    """(n, 2) world points over the deck's drawn footprint (span by width), centred in ``step_world`` cells so none
    lies on its outer edge, where the causeway's falloff begins."""
    along_count: int = max(1, math.ceil(deck.span_world / step_world))
    across_count: int = max(1, math.ceil(deck.width_world / step_world))
    along_world: np.ndarray = ((np.arange(along_count) + HALF_RATIO) / along_count - HALF_RATIO) * deck.span_world
    across_world: np.ndarray = ((np.arange(across_count) + HALF_RATIO) / across_count - HALF_RATIO) * deck.width_world
    direction: np.ndarray = np.asarray(deck.direction)
    normal: np.ndarray = np.array((-direction[1], direction[0]))
    return (np.asarray(deck.midpoint) + along_world[:, None, None] * direction
            + across_world[None, :, None] * normal).reshape(-1, 2)


def describe_deck_ground_problem(ground: DeckGround) -> str | None:
    """Why units cannot walk a deck over this ground, or None when they can."""
    if ground.lowest_gap_world > BRIDGE_DECK_MAX_GAP_WORLD:
        return (f"the ground under the deck lies up to {ground.lowest_gap_world:.0f} world units below its walk "
                "surface, so units walk beneath the deck, hidden")
    if ground.highest_cover_world > BRIDGE_DECK_MAX_GAP_WORLD:
        return f"the ground rises up to {ground.highest_cover_world:.0f} world units over the deck, burying it"
    if ground.blocked_point_count:
        return (f"{ground.blocked_point_count} of {BRIDGE_DECK_SAMPLE_COUNT} points along the deck are not Clear, so "
                "ground units cannot cross it")
    return None


def measure_deck_distance_world(deck: BridgeDeck, point: tuple[float, float]) -> float:
    """Distance from ``point`` to the deck's footprint rectangle (whole visual span by width); 0 inside it."""
    return float(measure_deck_distances_world(deck, np.asarray([point], dtype=np.float64))[0])


def measure_vertex_deck_distances_world(shape: tuple[int, int], deck: BridgeDeck) -> np.ndarray:
    """measure_deck_distance_world at every terrain vertex of a plane of ``shape``."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    points: np.ndarray = np.stack((cols.ravel(), rows.ravel()), axis=1) * shaping.CELL
    return measure_deck_distances_world(deck, points).reshape(shape)


def measure_deck_distances_world(deck: BridgeDeck, points: np.ndarray) -> np.ndarray:
    """measure_deck_distance_world for each row of an (n, 2) array of world points."""
    offsets: np.ndarray = np.asarray(points, dtype=np.float64).reshape(-1, 2) - np.asarray(deck.midpoint)
    along_world: np.ndarray = offsets @ np.asarray(deck.direction)
    across_world: np.ndarray = offsets[:, 0] * -deck.direction[1] + offsets[:, 1] * deck.direction[0]
    outside_along_world: np.ndarray = np.maximum(0.0, np.abs(along_world) - deck.span_world * HALF_RATIO)
    outside_across_world: np.ndarray = np.maximum(0.0, np.abs(across_world) - deck.width_world * HALF_RATIO)
    return np.hypot(outside_along_world, outside_across_world)


def record_bridge_deck(document: MapDocument, object_id: int, type_crc: int, shape: DeckShape,
                       approaches: DeckApproaches, causeway_bed: CausewayBed, graded_ground: GradedGround) -> None:
    """Store the deck shape, approaches, causeway bed and graded ground of a bridge place_bridge just placed, in the
    same edit step (undo removes it too)."""
    records: dict[str, dict[str, object]] = _read_records(document)
    records[str(object_id)] = {"type_crc": type_crc, **asdict(shape), APPROACHES_KEY: asdict(approaches),
                               CAUSEWAY_BED_KEY: causeway_bed, GRADED_GROUND_KEY: graded_ground}
    _write_records(document, records, BRIDGE_DECKS_UNDO_LABEL)


def allocate_natural_crossing_id(document: MapDocument) -> int:
    """A new natural crossing's id: one below the lowest recorded id and below 0, so it never names an object."""
    recorded_ids: list[int] = [int(object_id) for object_id in _read_records(document)]
    return min([0, *recorded_ids]) - 1


def record_natural_crossing(document: MapDocument, deck: BridgeDeck, kind: str, approaches: DeckApproaches,
                            causeway_bed: CausewayBed, graded_ground: GradedGround,
                            dressing_ids: tuple[int, ...]) -> None:
    """Store a natural crossing place_bridge just graded under its deck's id (allocate_natural_crossing_id), in the
    same edit step (undo removes it too)."""
    records: dict[str, dict[str, object]] = _read_records(document)
    records[str(deck.object_id)] = {CROSSING_KIND_KEY: kind, NATURAL_DECK_KEY: asdict(deck),
                                    APPROACHES_KEY: asdict(approaches), CAUSEWAY_BED_KEY: causeway_bed,
                                    GRADED_GROUND_KEY: graded_ground, DRESSING_IDS_KEY: list(dressing_ids)}
    _write_records(document, records, BRIDGE_DECKS_UNDO_LABEL)


def measure_causeway_bed(heights_before: np.ndarray, passability_before: np.ndarray, document: MapDocument,
                         region: np.ndarray) -> CausewayBed:
    """The vertices of ``region`` (a vertex mask) whose height or passability differs from the planes before."""
    changed: np.ndarray = region & ((heights_before != document.heights) | (passability_before != document.passability))
    indices: np.ndarray = np.flatnonzero(changed)
    return CausewayBed(shape=list(heights_before.shape), indices=indices.tolist(),
                       heights_before=heights_before.flat[indices].tolist(),
                       heights_after=document.heights.flat[indices].tolist(),
                       passability_before=passability_before.flat[indices].tolist(),
                       passability_after=document.passability.flat[indices].tolist())


def measure_graded_ground(heights_before: np.ndarray, passability_before: np.ndarray, layers_before: np.ndarray,
                          document: MapDocument) -> GradedGround:
    """The vertices anywhere on the map whose height, passability or paint differs from the planes before."""
    changed: np.ndarray = ((heights_before != document.heights) | (passability_before != document.passability)
                           | (layers_before != document.layers))
    indices: np.ndarray = np.flatnonzero(changed)
    return GradedGround(shape=list(heights_before.shape), indices=indices.tolist(),
                        heights_before=heights_before.flat[indices].tolist(),
                        heights_after=document.heights.flat[indices].tolist(),
                        passability_before=passability_before.flat[indices].tolist(),
                        passability_after=document.passability.flat[indices].tolist(),
                        layers_before=layers_before.flat[indices].tolist(),
                        layers_after=document.layers.flat[indices].tolist())


def find_recorded_crossings(document: MapDocument) -> list[RecordedCrossing]:
    """The recorded natural crossings, and the recorded bridges still on the map as the same type; a deleted or
    replaced bridge's record is ignored, since its id no longer names that bridge."""
    shape_keys: set[str] = {field.name for field in fields(DeckShape)}
    alive: dict[int, Any] = {placed.objectid: placed for placed in document.objects}
    crossings: list[RecordedCrossing] = []
    for object_id_text, record in _read_records(document).items():
        approaches: DeckApproaches | None = _read_approaches(record)
        # Records written before natural crossings carry no kind: they are all bridges.
        kind: str = record.get(CROSSING_KIND_KEY, BRIDGE_CROSSING)
        if kind != BRIDGE_CROSSING:
            deck_record: dict[str, Any] = record[NATURAL_DECK_KEY]
            deck: BridgeDeck = BridgeDeck(**{**deck_record, "midpoint": tuple(deck_record["midpoint"]),
                                             "direction": tuple(deck_record["direction"])})
            crossings.append(RecordedCrossing(deck, approaches, record[CAUSEWAY_BED_KEY], record[GRADED_GROUND_KEY],
                                              kind, tuple(record[DRESSING_IDS_KEY])))
            continue
        placed: Any = alive.get(int(object_id_text))
        if placed is None or placed.type_crc != record["type_crc"]:
            continue
        shape: DeckShape = DeckShape(**{key: value for key, value in record.items() if key in shape_keys})
        crossings.append(RecordedCrossing(locate_deck(placed.objectid, placed.position, placed.rotation[2], shape),
                                          approaches, record.get(CAUSEWAY_BED_KEY), record.get(GRADED_GROUND_KEY)))
    return crossings


def _read_approaches(record: dict[str, Any]) -> DeckApproaches | None:
    approaches_record: dict[str, Any] | None = record.get(APPROACHES_KEY)
    if approaches_record is None:
        return None
    return DeckApproaches(approaches_record["width_world"], approaches_record["pad_length_world"],
                          tuple(approaches_record["ramp_lengths_world"]))


def find_recorded_decks(document: MapDocument) -> list[BridgeDeck]:
    """The decks of find_recorded_crossings."""
    return [crossing.deck for crossing in find_recorded_crossings(document)]


def restore_graded_ground(document: MapDocument, crossings: list[RecordedCrossing]) -> list[int]:
    """Put back the ground each crossing's bridge graded (causeway, pads, both ramps and their paint), for bridges
    just deleted, and drop their records; returns the ids whose ground was restored. A record from before graded
    ground was kept restores only the bed under its causeway. A vertex an edit changed since the bridge keeps that
    edit, plane by plane (as compositions.remove_compositions keeps later paint). Deleting a bridge used to leave its
    causeway, then its ramps (a terrace whose 21-degree
    edges cut a base's south arc off the map)."""
    if not crossings:
        return []
    assert document.passability is not None, "place_bridge graded Clear passability under every recorded deck"
    assert document.layers is not None, "place_bridge recorded the paint plane of every map it graded"
    restored_ids: list[int] = []
    heights: np.ndarray = document.heights.copy()
    passability: np.ndarray = document.passability.copy()
    layers: np.ndarray = document.layers.copy()
    for crossing in crossings:
        ground: CausewayBed | None = crossing.graded_ground or crossing.causeway_bed
        # A record written before beds were kept, or on a map resized since, has nothing this grid can take back.
        if ground is None or list(heights.shape) != ground["shape"]:
            continue
        indices: np.ndarray = np.asarray(ground["indices"], dtype=np.intp)
        restore_unedited_vertices(heights, indices, ground["heights_before"], ground["heights_after"])
        restore_unedited_vertices(passability, indices, ground["passability_before"], ground["passability_after"])
        # Only a graded-ground record kept paint; ``ground`` is that record whenever it exists.
        if crossing.graded_ground is not None:
            restore_unedited_vertices(layers, indices, crossing.graded_ground["layers_before"],
                                      crossing.graded_ground["layers_after"])
        restored_ids.append(crossing.deck.object_id)
    if restored_ids:
        full: tuple[slice, slice] = (slice(0, heights.shape[0]), slice(0, heights.shape[1]))
        document.apply_shape(*full, heights, label=BRIDGE_GROUND_RESTORE_LABEL, passability=passability,
                             offsets=document.ground_offsets())
        document._apply_plane("layers", *full, layers, label=BRIDGE_GROUND_RESTORE_LABEL)
    records: dict[str, dict[str, object]] = _read_records(document)
    for crossing in crossings:
        records.pop(str(crossing.deck.object_id), None)
    _write_records(document, records, BRIDGE_GROUND_RESTORE_LABEL)
    return restored_ids


def restore_unedited_vertices(plane: np.ndarray, indices: np.ndarray, before: list[int], after: list[int]) -> None:
    """Set each vertex of ``indices`` in ``plane`` (flat) back to ``before`` where it still holds ``after``."""
    unedited: np.ndarray = plane.flat[indices] == np.asarray(after)
    plane.flat[indices[unedited]] = np.asarray(before)[unedited]


def _read_records(document: MapDocument) -> dict[str, dict[str, Any]]:
    return json.loads(dict(document.sidecar.extra).get(BRIDGE_DECKS_KEY, "{}"))


def _write_records(document: MapDocument, records: dict[str, dict[str, Any]], label: str) -> None:
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[BRIDGE_DECKS_KEY] = json.dumps(records, sort_keys=True)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label=label)


def list_recorded_bridge_ids(document: MapDocument) -> frozenset[int]:
    return frozenset(int(object_id) for object_id in
                     json.loads(dict(document.sidecar.extra).get(BRIDGE_DECKS_KEY, "{}")))
