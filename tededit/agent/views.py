"""Qt-free review cameras and projected overlays; no device or window ownership."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from itertools import product
from typing import Literal, TypedDict, cast

import numpy as np

from tededit import camera_math, gameplay, slope_rule
from tededit.agent.authoring import sites
from tededit.d3d.camera import EditorCamera, editor_view_basis, for_document
from tededit.d3d.objects import ObjectAssets, editor_marker_ids
from tededit.d3d.prim_scene import with_display_flags
from tededit.model import MapModel
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.agent.authoring.paint_profile import PaintProfile
from tededit.terrain import sample_height
from .registry import AgentContext
from . import census, compositions, reference, regularity
from .tools_environment import read_current_environment_name

OVERVIEW_PITCH_DEGREES = 45.0
OVERVIEW_MARGIN_RATIO = 1.15
HALF_RATIO = 0.5
DEFAULT_PITCH_DEGREES = 55.0
TOP_PITCH_DEGREES = 80.0
ROCK_TEXTURE_NAME_PARTS = ("rock", "cliff")
# W8-terrain's find_regular_shapes kind for a placed model that hangs past the terrain edge.
EDGE_OVERHANG_FINDING_KIND = "edge_overhang"
DEFAULT_DISTANCE_WORLD_UNITS = 500.0
PIXEL_CENTRE_RATIO = 0.5
POINT_RADIUS_PX = 3
GRID_DIVISIONS = 8
ZONE_CELL_WORLD_UNITS = 20
TRACK_RIBBON_DISPLAY_FLAG = 4
AUTHORED_LANDMARKS_KEY = "agent_landmarks_v1"
OVERLAY_COLOURS = {
    "zones": (255, 160, 40, 255),
    "start_positions": (40, 255, 80, 255),
    "markers": (255, 80, 220, 255),
    "objects": (240, 240, 240, 255),
    "grid": (80, 160, 220, 255),
}


class AuthoredLandmark(TypedDict):
    kind: str
    object_ids: list[int]
    radius_world_units: float


def record_landmark(document: MapDocument, kind: str, object_ids: list[int], radius_world: float) -> None:
    if not object_ids:
        return
    # Object IDs follow moves and transforms; deleted compositions must not leave a camera behind.
    extra: dict[str, str] = dict(document.sidecar.extra)
    recorded: list[AuthoredLandmark] = json.loads(extra.get(AUTHORED_LANDMARKS_KEY, "[]"))
    recorded.append(AuthoredLandmark(kind=kind, object_ids=object_ids, radius_world_units=radius_world))
    extra[AUTHORED_LANDMARKS_KEY] = json.dumps(recorded)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Record landmark")


def find_district_centre(document: MapDocument) -> tuple[float, float] | None:
    """Bounding-box centre of the largest recorded build_district area; None when the map has no district."""
    areas: list[np.ndarray] = [np.asarray(record["area"], dtype=float) for record in compositions.read_compositions(document)
                               if record["kind"] == "district"]
    if not areas:
        return None
    largest: np.ndarray = max(areas, key=lambda points: float(np.prod(np.ptp(points, axis=0))))
    return tuple(((largest.min(axis=0) + largest.max(axis=0)) * HALF_RATIO).tolist())


def review_bounds(document: MapDocument) -> tuple[float, float, float, float]:
    placement: tuple[float, float, float, float] = document.placement_bounds()
    playable: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
    if playable is None:
        return placement
    low, high = playable
    clipped: tuple[float, float, float, float] = (
        max(placement[0], low[0]), min(placement[1], high[0]),
        max(placement[2], low[1]), min(placement[3], high[1]))
    return clipped if clipped[0] < clipped[1] and clipped[2] < clipped[3] else placement


@dataclass(frozen=True)
class CarvedCorridorDepth:
    """Median shoulder-minus-bed depth of one stored River, Cliff or canyon path."""
    path_name: str
    width_world_units: float
    depth_world_units: float
    is_wet_river: bool = False
    water_depth_world_units: float | None = None  # a wet River's table minus its median bed; None on other paths


@dataclass(frozen=True)
class OverviewMetrics:
    mean_slope_degrees: float | None
    steep_share: float | None
    rock_texture_share: float | None
    open_regularity_count: int
    straight_band_slope_count: int | None
    straight_band_slope_count_hook: str = "regularity.find_regular_shapes.metrics.straight_band_slope_count"
    base_plates: tuple[sites.BasePlateFacts, ...] = ()
    edge_overhang_count: int | None = None
    fine_relief_rms_world_units: float | None = None
    environment_name: str | None = None
    texture_edge_contrast: float | None = None
    relief_blob_kurtosis: float | None = None
    carved_corridor_depth_world_units: tuple[CarvedCorridorDepth, ...] = ()


def measure_carved_corridor_depths(document: MapDocument) -> tuple[CarvedCorridorDepth, ...]:
    # Imported here because tools_terrain pulls in the paint and object tool stack, which views must not load.
    from .tools_terrain import measure_carved_corridor_depths as measure_terrain_corridors

    return tuple(CarvedCorridorDepth(depth.path_name, depth.width_world_units, depth.depth_world_units,
                                     depth.is_wet_river, depth.water_depth_world_units)
                 for depth in measure_terrain_corridors(document))


def find_model_extent_lookup(context: AgentContext | None) -> regularity.ModelExtentLookup | None:
    """The edge_overhang model-extent lookup; None without a context or game data, leaving overhangs unmeasured."""
    return regularity.build_model_extent_lookup(context) if context is not None else None


def find_rock_slots(document: MapDocument, context: AgentContext | None) -> list[int]:
    """The slots painted in the rock carrier role (census.measure_rock_texture_share's rule); by texture name only
    without game data to read the paint layer or when no slot colour reads."""
    paint: PaintProfile | None = (census.measure_paint_layer(document, context.game.data, context.provider)
                                  if context is not None and context.game is not None else None)
    if paint is None:
        return [slot for slot, name in enumerate(document.layer_names)
                if any(part in name.casefold() for part in ROCK_TEXTURE_NAME_PARTS)]
    rock_textures: set[str] = census.list_rock_carrier_textures(paint)
    return [slot for slot, name in enumerate(document.layer_names) if name in rock_textures]


def measure_overview(document: MapDocument, team_base_positions: np.ndarray | None = None,
                     context: AgentContext | None = None) -> OverviewMetrics:
    """``context`` (the document's own) adds base plate facts and the model-extent lookup."""
    look_up_model_extent: regularity.ModelExtentLookup | None = find_model_extent_lookup(context)
    result: regularity.RegularityResult = regularity.find_regular_shapes(
        document, team_base_positions=team_base_positions, look_up_model_extent=look_up_model_extent)
    slope_count: int | None = result["metrics"].get("straight_band_slope_count")
    # One edge_overhang finding lists every overhanging object; without the extent lookup the count is
    # unmeasured, not zero.
    overhang_count: int | None = sum(len(finding["object_ids"]) for finding in result["findings"]
                                     if finding["kind"] == EDGE_OVERHANG_FINDING_KIND) if look_up_model_extent else None
    if document.kind != "land":
        return OverviewMetrics(None, None, None, len(result["findings"]), slope_count, edge_overhang_count=overhang_count)
    plates: tuple[sites.BasePlateFacts, ...] = (
        sites.measure_base_plate_facts(document, context.provider) if context is not None else ())
    xmin, xmax, ymin, ymax = review_bounds(document)
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(document.heights.shape)
    cell_world: float = reference.GRID_SPACING_WORLD_UNITS
    playable: np.ndarray = ((columns * cell_world >= xmin) & (columns * cell_world <= xmax)
        & (rows * cell_world >= ymin) & (rows * cell_world <= ymax))
    slopes: np.ndarray = slope_rule.slope_plane(document.heights)[playable]
    rock_slots: list[int] = find_rock_slots(document, context)
    edge_contrast: float | None = (census.measure_texture_edge_contrast(document, context.game.data)
                                   if context is not None and context.game is not None else None)
    return OverviewMetrics(float(slopes.mean()) if slopes.size else None,
        float(np.mean(slopes >= reference.STEEP_SLOPE_MIN_DEGREES)) if slopes.size else None,
        float(np.mean(np.isin(document.layers[playable], rock_slots))) if slopes.size else None,
        len(result["findings"]), slope_count, base_plates=plates, edge_overhang_count=overhang_count,
        fine_relief_rms_world_units=census.measure_fine_relief_rms_world_units(document),
        environment_name=read_current_environment_name(document), texture_edge_contrast=edge_contrast,
        relief_blob_kurtosis=census.measure_relief_blob_kurtosis(document),
        carved_corridor_depth_world_units=measure_carved_corridor_depths(document))


@dataclass(frozen=True)
class CameraSpec:
    kind: Literal["top", "game", "perspective"]
    # Target coordinates and distance are in world units.
    target: tuple[float, float]
    distance: float | None = None
    yaw_degrees: float = 0.0
    pitch_degrees: float | None = None
    target_height_world_units: float | None = None

    whole_playable_area: bool = False

    def resolve(self, document: MapDocument, game: GameData | None) -> EditorCamera:
        height_world: float = (sample_height(document.to_model().heights, *self.target)
                               if self.target_height_world_units is None else self.target_height_world_units)
        camera: EditorCamera = for_document(EditorCamera(
            (*self.target, height_world),
            self.pitch_degrees if self.pitch_degrees is not None else DEFAULT_PITCH_DEGREES,
            self.yaw_degrees, self.distance or DEFAULT_DISTANCE_WORLD_UNITS), document)
        if self.kind == "game":
            camera = camera_math.game_pose(camera, camera_math.game_table(game, document.kind == "space"))
            if self.whole_playable_area:
                # Comparisons freeze the session pose before drawing the reference's different bounds.
                if self.target_height_world_units is not None:
                    return replace(camera, pitch_deg=OVERVIEW_PITCH_DEGREES,
                                   distance=self.distance or camera.distance)
                return frame_playable_area(replace(camera, pitch_deg=OVERVIEW_PITCH_DEGREES), document)
            return camera
        if self.kind == "top":
            if self.whole_playable_area:
                camera = replace(camera, pitch_deg=TOP_PITCH_DEGREES)
                return camera if self.target_height_world_units is not None else frame_playable_area(camera, document)
            overhead: EditorCamera = camera_math.overhead(document)
            return replace(camera, pitch_deg=TOP_PITCH_DEGREES,
                           distance=self.distance or overhead.distance)
        return camera


def frame_playable_area(camera: EditorCamera, document: MapDocument) -> EditorCamera:
    bounds: tuple[float, float, float, float] = review_bounds(document)
    heights: np.ndarray | None = document.to_model().heights
    low_world: float = float(heights.min()) if heights is not None else 0.0
    high_world: float = float(heights.max()) if heights is not None else 0.0
    corners: np.ndarray = np.array(list(product(bounds[:2], bounds[2:], (low_world, high_world))))
    basis: np.ndarray = np.column_stack(editor_view_basis(camera.pitch_deg, camera.yaw_deg))
    offsets: np.ndarray = (corners - camera.target) @ basis
    half_fov_tangent: float = math.tan(math.radians(camera.fov_deg) * HALF_RATIO)
    # Fit the furthest projected corner, including terrain relief, with context at every edge.
    distance_world: float = float(np.max(offsets[:, 2] + np.max(np.abs(offsets[:, :2]), axis=1)
                                          * OVERVIEW_MARGIN_RATIO / half_fov_tangent))
    return replace(camera, distance=max(distance_world, camera.distance))


def model_for_view(model: MapModel, assets: ObjectAssets, kind: str) -> MapModel:
    if kind != "game":
        return model
    markers: frozenset[int] = editor_marker_ids(model, assets) if model.objects else frozenset()
    # Game captures keep only each track's ribbon display bit, so editor marker and spline guides are hidden.
    return replace(model, objects=tuple(placed for placed in model.objects
                                       if placed.objectid not in markers),
                   tracks=tuple(with_display_flags(track, int(dict(track.properties).get(
                       "display_flags", TRACK_RIBBON_DISPLAY_FLAG)) & TRACK_RIBBON_DISPLAY_FLAG)
                                for track in model.tracks or ()))


def camera_from_arguments(document: MapDocument, arguments: dict[str, object]) -> CameraSpec:
    bounds_world: tuple[float, float, float, float] = document.placement_bounds()
    target: tuple[float, float] = cast(tuple[float, float], tuple(arguments.get("target", (
        (bounds_world[0] + bounds_world[1]) * PIXEL_CENTRE_RATIO,
        (bounds_world[2] + bounds_world[3]) * PIXEL_CENTRE_RATIO))))
    return CameraSpec(cast(Literal["top", "game", "perspective"], arguments.get("view", "top")),
                      target, cast(float | None, arguments.get("distance")),
                      float(cast(float, arguments.get("yaw", 0.0))),
                      cast(float | None, arguments.get("pitch")),
                      whole_playable_area=bool(arguments.get("whole_playable_area", False)))


def project_point(camera: EditorCamera, point: tuple[float, float, float], size_px: int) -> tuple[int, int] | None:
    world: np.ndarray
    view: np.ndarray
    projection: np.ndarray
    world, view, projection = camera.matrices(size_px, size_px)
    clip: np.ndarray = np.array((*point, 1.0)) @ world @ view @ projection
    if clip[-1] <= 0:
        return None
    normalized: np.ndarray = clip[:3] / clip[-1]
    if not 0 <= normalized[2] <= 1 or np.any(np.abs(normalized[:2]) > 1):
        return None
    return (round((normalized[0] + 1) * PIXEL_CENTRE_RATIO * (size_px - 1)),
            round((1 - normalized[1]) * PIXEL_CENTRE_RATIO * (size_px - 1)))


def _draw_overlays(
    context: AgentContext, image: np.ndarray, overlays: list[str], camera: EditorCamera | None = None
) -> None:
    size_px: int = image.shape[0]
    bounds_world: tuple[float, float, float, float] = context.document.placement_bounds()
    min_x_world: float = bounds_world[0]
    max_x_world: float = bounds_world[1]
    min_y_world: float = bounds_world[2]
    max_y_world: float = bounds_world[3]

    heights: np.ndarray | None = context.document.to_model().heights if camera is not None else None

    def draw_point(x_world: float, y_world: float, overlay: str, z_world: float | None = None) -> None:
        column_px: int = round((x_world - min_x_world) / (max_x_world - min_x_world) * (size_px - 1))
        row_px: int = size_px - 1 - round(
            (y_world - min_y_world) / (max_y_world - min_y_world) * (size_px - 1)
        )
        if camera is not None:
            height_world: float = sample_height(heights, x_world, y_world) if z_world is None else z_world
            pixel: tuple[int, int] | None = project_point(camera, (x_world, y_world, height_world), size_px)
            if pixel is None:
                return
            column_px, row_px = pixel
        if not (0 <= column_px < size_px and 0 <= row_px < size_px):
            return
        image[
            max(0, row_px - POINT_RADIUS_PX) : row_px + POINT_RADIUS_PX + 1,
            max(0, column_px - POINT_RADIUS_PX) : column_px + POINT_RADIUS_PX + 1,
        ] = OVERLAY_COLOURS[overlay]

    if "grid" in overlays and camera is None:
        step_px: int = max(1, size_px // GRID_DIVISIONS)
        image[::step_px, :] = OVERLAY_COLOURS["grid"]
        image[:, ::step_px] = OVERLAY_COLOURS["grid"]
    if "grid" in overlays and camera is not None:
        for x_world in np.linspace(min_x_world, max_x_world, GRID_DIVISIONS + 1):
            for y_world in np.linspace(min_y_world, max_y_world, size_px):
                draw_point(float(x_world), float(y_world), "grid")
        for y_world in np.linspace(min_y_world, max_y_world, GRID_DIVISIONS + 1):
            for x_world in np.linspace(min_x_world, max_x_world, size_px):
                draw_point(float(x_world), float(y_world), "grid")
    if "zones" in overlays:
        for zone in context.document.zones or ():
            for cell_grid in zone.cells:
                x_world: float = cell_grid[0] * ZONE_CELL_WORLD_UNITS
                y_world: float = cell_grid[1] * ZONE_CELL_WORLD_UNITS
                draw_point(x_world, y_world, "zones")
            if zone.centre is not None:
                draw_point(*zone.centre[:2], "zones", zone.centre[2])
    if "objects" in overlays:
        for placed in context.document.objects:
            draw_point(*placed.position[:2], "objects", placed.position[2])
    if not {"markers", "start_positions"}.intersection(overlays):
        return
    report: gameplay.MarkerReport = gameplay.marker_report(
        context.document, context.provider
    )
    for marker in report.rows:
        overlay: str = (
            "start_positions" if marker.kind == gameplay.Kind.START else "markers"
        )
        if overlay in overlays:
            draw_point(*marker.position[:2], overlay, marker.position[2])
