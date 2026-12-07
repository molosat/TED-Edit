"""Agent review renders and read-only comparisons; windows belong to the host or editor."""

from __future__ import annotations

import struct
import json
import math
import zlib
from dataclasses import asdict, dataclass, replace
from collections.abc import Callable
from pathlib import Path
from time import monotonic
from typing import Literal, TypedDict, cast

import numpy as np

from tededit import gameplay, headless, preview, shaping  # noqa: F401 - gameplay remains an overlay compatibility export.
from tededit.agent.authoring import sites
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from tededit.model import ObjectInfo
from tededit.templates import TemplateChoice
from tededit.gamedata import GameData

from .reference import UrbanModules, measure_urban_modules
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .render_host import (
    REQUEST_TIMEOUT_SECONDS,
    REVIEW_PARTICLE_SECONDS,
    DeviceUnavailable,
    render_document,
)
from .results import RenderedImage, ToolResult
from .views import (AUTHORED_LANDMARKS_KEY, OVERLAY_COLOURS, OVERVIEW_PITCH_DEGREES,
                    TOP_PITCH_DEGREES, CarvedCorridorDepth, OverviewMetrics, measure_overview,
                    AuthoredLandmark, CameraSpec, _draw_overlays, camera_from_arguments, find_district_centre,
                    review_bounds)
from .tools_review import ensure_review_state

JPEG_QUALITY_PERCENT = 82
# The a review MCP client turns any tool result over 1 MiB into truncated text, so the agent sees no images
# (rounds 26-27 reviewed blind); leave room under that cap for the summary and JSON text.
MAX_RESULT_IMAGE_BYTES = 900 * 1024
BASE64_GROUP_BYTES = 3
BASE64_GROUP_CHARACTERS = 4
RESIZE_SAFETY_RATIO = 0.9
AREA_TO_LENGTH_EXPONENT = 0.5

DEFAULT_SIZE_PX = 1024
MAX_SIZE_PX = 2048
PNG_BIT_DEPTH = 8
PNG_RGBA_TYPE = 6

PNG_LENGTH_BYTES = 4
PNG_CHUNK_HEADER_BYTES = 8
PNG_CHUNK_OVERHEAD_BYTES = 12
RGBA_CHANNELS = 4
MAX_COMPARISON_VIEWS = 8
TARGET_COORDINATE_COUNT = 2
REVIEW_GRID_DIVISIONS = 4
HALF_RATIO = 0.5
WHOLE_PLAYABLE_AREA_LABEL = "whole playable area"
TOP_OVERVIEW_LABEL = "whole playable area (top)"
# the densest-cluster view showed the forest, so the city was never scored; a recorded district
# gets its own game-camera row that record_review requires.
DISTRICT_VIEW_LABEL = "district"
METRIC_STRIP_LINE_HEIGHT_PX = 18
METRIC_STRIP_PADDING_PX = 6
METRIC_STRIP_FONT_PX = 12
PERCENT_SCALE = 100.0
MAX_PITCH_DEGREES = 80
MAX_DISTANCE_WORLD_UNITS = 60000


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload))
    )


def encode_png(image: np.ndarray) -> bytes:
    height_px: int = image.shape[0]
    width_px: int = image.shape[1]
    header: bytes = struct.pack(
        ">IIBBBBB", width_px, height_px, PNG_BIT_DEPTH, PNG_RGBA_TYPE, 0, 0, 0
    )
    rows: bytes = b"".join(b"\0" + row.tobytes() for row in image)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(rows))
        + _png_chunk(b"IEND", b"")
    )


def decode_png(png: bytes) -> np.ndarray:
    # The host uses our encoder: RGBA rows with PNG filter zero, never asset PNGs.
    offset_bytes: int = len(b"\x89PNG\r\n\x1a\n")
    compressed: bytes = b""
    width_px = height_px = 0
    while offset_bytes < len(png):
        length_bytes: int = struct.unpack_from(">I", png, offset_bytes)[0]
        kind: bytes = png[
            offset_bytes + PNG_LENGTH_BYTES : offset_bytes + PNG_CHUNK_HEADER_BYTES
        ]
        payload: bytes = png[
            offset_bytes + PNG_CHUNK_HEADER_BYTES : offset_bytes
            + PNG_CHUNK_HEADER_BYTES
            + length_bytes
        ]
        if kind == b"IHDR":
            width_px, height_px = struct.unpack_from(">II", payload)
        if kind == b"IDAT":
            compressed += payload
        offset_bytes += length_bytes + PNG_CHUNK_OVERHEAD_BYTES
    rows: np.ndarray = np.frombuffer(
        zlib.decompress(compressed), dtype=np.uint8
    ).reshape(height_px, width_px * RGBA_CHANNELS + 1)
    return rows[:, 1:].reshape(height_px, width_px, RGBA_CHANNELS).copy()


@dataclass(frozen=True)
class RenderMetadata:
    renderer: Literal["game-shader", "terrain-only"]
    view: Literal["top", "game", "perspective"]
    size: int
    overlay: list[str]
    reason: str | None = None
    lighting: str | None = None
    requested_view: str | None = None
    particle_time: Literal[
        "live retained snapshot", "review warm-up", "particles omitted"
    ] = "live retained snapshot"
    particle_seconds: float | None = None
    diagnostics: tuple[str, ...] = ()
    complete: bool = True


def prepare_review(context: AgentContext) -> None:
    if context.check_cancelled is not None:
        context.check_cancelled()
    if context.render_deadline_seconds is None:
        context.render_deadline_seconds = monotonic() + REQUEST_TIMEOUT_SECONDS
    if monotonic() >= context.render_deadline_seconds:
        raise AgentToolError("Render request deadline exceeded")


CaptureResult = tuple[np.ndarray, tuple[str, ...]] | DeviceUnavailable


def _render_camera(
    context: AgentContext, camera: CameraSpec, size_px: int, overlays: list[str],
    captured: CaptureResult | None = None,
) -> tuple[np.ndarray, RenderMetadata]:
    prepare_review(context)
    # Game-camera reviews are clean frames; planning overlays belong to other views.
    overlays = [] if camera.kind == "game" else overlays
    context.render_diagnostics.clear()
    reason: str | None = None
    image: np.ndarray
    diagnostics: tuple[str, ...]
    game: GameData | None = context.game.data if context.game is not None else None
    capture: Callable[..., np.ndarray] | None = context.capture_view
    if camera.kind == "game" and context.capture_game_view is not None:
        capture = context.capture_game_view
    try:
        if isinstance(captured, DeviceUnavailable):
            raise captured
        if captured is not None:
            image, diagnostics = captured
            context.render_diagnostics.extend(diagnostics)
        elif capture is not None:
            resolved: EditorCamera = camera.resolve(context.document, game)
            # The whole-area overview sits beyond the map's gameplay fog, which washes it out.
            image = (capture(resolved, size_px, fog=False) if camera.whole_playable_area
                     else capture(resolved, size_px))
        else:
            image = decode_png(render_document(context, [camera], size_px)[0])
    except DeviceUnavailable as error:
        reason = str(error)
    if reason is None:
        _draw_overlays(context, image, overlays, camera.resolve(context.document, game))
        diagnostics = tuple(context.render_diagnostics)
        is_live: bool = context.capture_view is not None
        return image, RenderMetadata(
            "game-shader",
            camera.kind,
            size_px,
            overlays,
            particle_time="live retained snapshot" if is_live else "review warm-up",
            particle_seconds=None if is_live else REVIEW_PARTICLE_SECONDS,
            diagnostics=diagnostics,
            complete=not diagnostics,
        )
    if context.document.kind != "land":
        raise AgentToolError(
            f"Game-shader renderer unavailable: {reason}; terrain-only fallback requires land"
        )
    image = preview.render_preview(
        context.document, game, size_px, prefer_gl=False, lighting="fallback_unbaked"
    )
    light: np.ndarray | None = context.document.light
    lighting: str = "fallback"
    if light is not None and np.any(light):
        lighting = "mixed" if np.any(light == 0) else "baked"
    _draw_overlays(context, image, overlays)
    return image, RenderMetadata(
        "terrain-only",
        "top",
        size_px,
        overlays,
        reason=reason,
        lighting=lighting,
        requested_view=camera.kind,
        particle_time="particles omitted",
        complete=False,
        diagnostics=(reason,),
    )


class ImageDelivery(TypedDict):
    format: str
    resized: bool
    dimensions_px: list[list[int]]
    base64_bytes: int
    budget_bytes: int


def _compact_images(
    images: list[np.ndarray], captions: list[str], image_format: str,
) -> tuple[tuple[RenderedImage, ...], ImageDelivery]:
    # Qt's bundled JPEG codec needs no application or display, and adds no dependency.
    from PySide6.QtCore import QByteArray, QBuffer, QIODevice, Qt
    from PySide6.QtGui import QImage

    sources: list[QImage] = []
    for pixels in images:
        contiguous: np.ndarray = np.ascontiguousarray(pixels)
        sources.append(QImage(contiguous.data, pixels.shape[1], pixels.shape[0],
                              contiguous.strides[0], QImage.Format.Format_RGBA8888).copy())
    scale_ratio = 1.0
    while True:
        encoded: list[RenderedImage] = []
        dimensions: list[list[int]] = []
        for source, caption in zip(sources, captions, strict=True):
            height_px: int = max(1, int(source.height() * scale_ratio))
            width_px: int = max(1, round(source.width() * height_px / source.height()))
            resized: QImage = source.scaled(width_px, height_px, Qt.AspectRatioMode.IgnoreAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation)
            if image_format == "png":
                # Retain the host's filter-zero PNG encoding for exact pixel consumers.
                pixels: np.ndarray = np.frombuffer(resized.constBits(), np.uint8).reshape(height_px, width_px, RGBA_CHANNELS)
                contents: bytes = encode_png(pixels)
            else:
                buffer_bytes: QByteArray = QByteArray()
                buffer: QBuffer = QBuffer(buffer_bytes)
                buffer.open(QIODevice.OpenModeFlag.WriteOnly)
                if not resized.save(buffer, "JPEG", JPEG_QUALITY_PERCENT):
                    raise AgentToolError("JPEG encoder could not encode the review image")
                contents = bytes(buffer_bytes)
            encoded.append(RenderedImage(contents, caption, "image/" + image_format))
            dimensions.append([width_px, height_px])
        wire_bytes: int = sum(BASE64_GROUP_CHARACTERS * ((len(item.png) + BASE64_GROUP_BYTES - 1)
                             // BASE64_GROUP_BYTES) for item in encoded)
        if wire_bytes <= MAX_RESULT_IMAGE_BYTES:
            return tuple(encoded), {"format": image_format, "resized": scale_ratio < 1.0,
                                    "dimensions_px": dimensions, "base64_bytes": wire_bytes,
                                    "budget_bytes": MAX_RESULT_IMAGE_BYTES}
        scale_ratio *= min(RESIZE_SAFETY_RATIO,
                           (MAX_RESULT_IMAGE_BYTES / wire_bytes) ** AREA_TO_LENGTH_EXPONENT * RESIZE_SAFETY_RATIO)


def _render_result(summary: str, data: dict[str, object], images: list[np.ndarray],
                   captions: list[str], arguments: dict[str, object]) -> ToolResult:
    encoded: tuple[RenderedImage, ...]
    delivery: ImageDelivery
    encoded, delivery = _compact_images(images, captions, str(arguments.get("format", "jpeg")))
    if delivery["resized"]:
        summary += "; images scaled down to fit the result byte budget"
    return ToolResult(summary, {**data, "image_delivery": delivery}, encoded)


@dataclass(frozen=True)
class ReviewTarget:
    label: str
    target: tuple[float, float]
    selection_reason: str


def default_game_targets(context: AgentContext) -> list[ReviewTarget]:
    document: MapDocument = context.document
    report: gameplay.MarkerReport = gameplay.marker_report(document, context.provider)
    bounds: tuple[float, float, float, float] = review_bounds(document)
    minimum: np.ndarray = np.array((bounds[0], bounds[2]))
    extent: np.ndarray = np.array((bounds[1] - bounds[0], bounds[3] - bounds[2]))
    marker_ids: set[int] = {row.objectid for row in report.rows}
    scenery: list[ObjectInfo] = [placed for placed in document.objects
                                 if placed.objectid not in marker_ids and _is_inside(placed.position[:2], minimum, extent)]
    targets: list[ReviewTarget] = _find_base_targets(context, report)
    cluster: ReviewTarget | None = _find_densest_cluster_target(scenery, minimum, extent)
    landmark: ReviewTarget | None = _find_landmark_target(context, scenery, minimum, extent)
    targets += [target for target in (cluster, landmark) if target is not None]
    targets.append(ReviewTarget(WHOLE_PLAYABLE_AREA_LABEL, tuple(minimum + extent * HALF_RATIO),
                                f"{OVERVIEW_PITCH_DEGREES:g} degree oblique of playable bounds for rim, roads and layout"))
    return targets


def _is_inside(position: tuple[float, ...], minimum: np.ndarray, extent: np.ndarray) -> bool:
    return bool(np.all((np.asarray(position) >= minimum) & (np.asarray(position) <= minimum + extent)))


def _find_base_targets(context: AgentContext, report: gameplay.MarkerReport) -> list[ReviewTarget]:
    starts_by_player: dict[tuple[int | None, int | None], gameplay.Row] = {}
    for row in report.rows:
        if row.kind == gameplay.Kind.START:
            starts_by_player.setdefault((row.team, row.owner if row.team is None else None), row)
    starts: list[gameplay.Row] = list(starts_by_player.values())
    if not starts:
        # EaW land uses owned reinforcement points instead of Team_NN base markers.
        starts = [gameplay.Row(start.start.objectid, gameplay.Kind.START, start.label, None,
                    start.start.owner, (start.start.x, start.start.y, 0.0))
                  for start in gameplay.start_markers(context.document)]
    targets: list[ReviewTarget] = []
    for start in starts:
        # Team-numbered structures are Neutral in shipped maps; owner alone loses them.
        members: list[tuple[float, ...]] = [row.position for row in report.rows
            if (row.team == start.team if start.team is not None else row.owner == start.owner)]
        has_unique_owner: bool = start.owner is not None and sum(other.owner == start.owner for other in starts) == 1
        for placed in context.document.objects:
            if not has_unique_owner or placed.owner != start.owner:
                continue
            choice: TemplateChoice = TemplateChoice(context.provider.type_name(placed), "map", placed.type_crc)
            if context.provider.chip(choice) == "Structures":
                members.append(placed.position)
        points: np.ndarray = np.asarray(members or [start.position])[:, :TARGET_COORDINATE_COUNT]
        centre: np.ndarray = (points.min(axis=0) + points.max(axis=0)) * HALF_RATIO
        targets.append(ReviewTarget(f"base {start.team if start.team is not None else start.owner}",
            tuple(centre), "bounding box of team base structures and spawn markers"))
    return targets


def _nearest_to_centre(points: np.ndarray) -> tuple[float, float]:
    return tuple(points[np.linalg.norm(points - points.mean(axis=0), axis=1).argmin()])


def _find_densest_cluster_target(scenery: list[ObjectInfo], minimum: np.ndarray,
                                 extent: np.ndarray) -> ReviewTarget | None:
    if not scenery:
        return None
    points: np.ndarray = np.array([placed.position[:2] for placed in scenery])
    tiles: np.ndarray = np.clip(((points - minimum) / extent * REVIEW_GRID_DIVISIONS).astype(int),
                                0, REVIEW_GRID_DIVISIONS - 1)
    tile_ids: np.ndarray = tiles[:, 1] * REVIEW_GRID_DIVISIONS + tiles[:, 0]
    counts: np.ndarray = np.bincount(tile_ids, minlength=REVIEW_GRID_DIVISIONS ** 2)
    densest: np.ndarray = points[tile_ids == counts.argmax()]
    return ReviewTarget("densest object cluster", _nearest_to_centre(densest),
                        f"most objects in a {REVIEW_GRID_DIVISIONS}x{REVIEW_GRID_DIVISIONS} map tile: {len(densest)}")


def _find_landmark_target(context: AgentContext, scenery: list[ObjectInfo], minimum: np.ndarray,
                          extent: np.ndarray) -> ReviewTarget | None:
    recorded: list[AuthoredLandmark] = json.loads(dict(context.document.sidecar.extra).get(AUTHORED_LANDMARKS_KEY, "[]"))
    surviving: dict[int, ObjectInfo] = {placed.objectid: placed for placed in scenery}
    candidates: list[tuple[float, ReviewTarget]] = []
    for landmark in recorded:
        points: np.ndarray = np.array([surviving[object_id].position[:2]
            for object_id in landmark["object_ids"] if object_id in surviving])
        if points.size:
            candidates.append((landmark["radius_world_units"], ReviewTarget("largest landmark",
                _nearest_to_centre(points), f"placed landmark: {landmark['kind']}, {len(points)} surviving objects")))
    if candidates:
        return max(candidates, key=lambda candidate: candidate[0])[1]
    zone_target: ReviewTarget | None = _find_named_zone_target(context.document, minimum, extent)
    if zone_target is not None:
        return zone_target
    heights: np.ndarray | None = context.document.to_model().heights if context.document.kind == "land" else None
    if heights is not None:
        return _find_relief_target(heights, minimum, extent)
    return _find_widest_object_target(context, scenery)


def _find_named_zone_target(document: MapDocument, minimum: np.ndarray, extent: np.ndarray) -> ReviewTarget | None:
    regions: list[tuple[int, str, np.ndarray]] = []
    for zone in document.zones or ():
        # Automatically numbered navigation zones describe routing, not a visual landmark.
        is_named_landmark: bool = bool(zone.name and zone.cells) and not zone.name.casefold().startswith(("new zone", "zone "))
        if not is_named_landmark:
            continue
        zone_points: np.ndarray = np.array([cell[:2] for cell in zone.cells], dtype=float) * shaping.CELL
        zone_points = zone_points[np.all((zone_points >= minimum) & (zone_points <= minimum + extent), axis=1)]
        if zone_points.size:
            regions.append((len(zone_points), zone.name, zone_points))
    if not regions:
        return None
    count: int
    zone_name: str
    largest_points: np.ndarray
    count, zone_name, largest_points = max(regions, key=lambda region: region[0])
    return ReviewTarget("largest landmark", _nearest_to_centre(largest_points),
                        f"largest named zone: {zone_name}, {count} cells")


def _find_relief_target(heights: np.ndarray, minimum: np.ndarray, extent: np.ndarray) -> ReviewTarget:
    ranked: list[tuple[float, int, int]] = []
    for tile_row in range(REVIEW_GRID_DIVISIONS):
        for tile_column in range(REVIEW_GRID_DIVISIONS):
            low: np.ndarray = np.maximum(0, np.ceil((minimum + extent * np.array((tile_column, tile_row))
                                           / REVIEW_GRID_DIVISIONS) / shaping.CELL).astype(int))
            high: np.ndarray = np.floor((minimum + extent * np.array((tile_column + 1, tile_row + 1))
                                         / REVIEW_GRID_DIVISIONS) / shaping.CELL).astype(int) + 1
            tile: np.ndarray = heights[low[1]:high[1], low[0]:high[0]]
            if not tile.size:
                continue
            peak_row: int
            peak_column: int
            peak_row, peak_column = np.unravel_index(np.abs(tile - np.median(tile)).argmax(), tile.shape)
            ranked.append((float(np.ptp(tile)), int(low[1] + peak_row), int(low[0] + peak_column)))
    if not ranked:
        return ReviewTarget("largest landmark", tuple(minimum + extent * HALF_RATIO),
                            "playable bounds contain no terrain vertices; using their centre")
    relief: float
    vertex_row: int
    vertex_column: int
    relief, vertex_row, vertex_column = max(ranked)
    position: np.ndarray = np.clip(np.array((vertex_column, vertex_row)) * shaping.CELL, minimum, minimum + extent)
    return ReviewTarget("largest landmark", tuple(position), f"highest-relief map tile: {relief:g} world units")


def _find_widest_object_target(context: AgentContext, scenery: list[ObjectInfo]) -> ReviewTarget | None:
    if not scenery:
        return None
    positions_by_type: dict[str, list[tuple[float, float]]] = {}
    for placed in scenery:
        positions_by_type.setdefault(context.provider.type_name(placed), []).append(tuple(placed.position[:2]))
    widest_type: str = max(positions_by_type,
                           key=lambda type_name: float(np.prod(np.ptp(np.array(positions_by_type[type_name]), axis=0))))
    return ReviewTarget("largest landmark", _nearest_to_centre(np.array(positions_by_type[widest_type])),
                        f"largest named object region by XY bounding area: {widest_type}")


def _review_arguments(context: AgentContext, arguments: dict[str, object]) -> list[tuple[ReviewTarget, dict[str, object]]]:
    if arguments.get("view") == "game" and "target" not in arguments:
        return [(target, {**arguments, "target": list(target.target),
                          "whole_playable_area": target.label == WHOLE_PLAYABLE_AREA_LABEL})
                for target in default_game_targets(context)]
    camera: CameraSpec = camera_from_arguments(context.document, arguments)
    return [(ReviewTarget("explicit view", camera.target, "requested camera"), arguments)]


def render_view(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    context = replace(context)
    size_px: int = int(cast(int, arguments.get("size", DEFAULT_SIZE_PX)))
    overlays: list[str] = cast(list[str], arguments.get("overlay", []))
    reviews: list[tuple[ReviewTarget, dict[str, object]]] = _review_arguments(context, arguments)
    cameras: list[CameraSpec] = [camera_from_arguments(context.document, request) for _, request in reviews]
    captures: dict[int, CaptureResult] = _capture_comparison_views(context, cameras, [size_px] * len(cameras))
    images: list[np.ndarray] = []
    captions: list[str] = []
    metadata: list[dict[str, object]] = []
    for index, (target, _) in enumerate(reviews):
        image: np.ndarray
        details: RenderMetadata
        image, details = _render_camera(context, cameras[index], size_px, overlays, captures.get(index))
        caption: str = f"{target.label}: {details.view} view ({details.renderer})"
        if details.renderer == "terrain-only":
            caption += f"; lighting: {details.lighting}; {details.reason}"
        if not details.complete:
            caption += "; incomplete: " + "; ".join(details.diagnostics)
        images.append(image)
        captions.append(caption)
        metadata.append({**asdict(details), **asdict(target)})
    return _render_result("; ".join(captions),
                          {**metadata[0], "views": metadata, "complete": all(item["complete"] for item in metadata)},
                          images, captions, arguments)


def _capture_comparison_views(
    context: AgentContext, cameras: list[CameraSpec], sizes_px: list[int],
) -> dict[int, CaptureResult]:
    has_live_capture: bool = context.capture_view is not None or context.capture_game_view is not None
    if has_live_capture or context.game is None:
        return {}
    captures: dict[int, CaptureResult] = {}
    for size_px in dict.fromkeys(sizes_px):
        prepare_review(context)
        indices: list[int] = [index for index, size in enumerate(sizes_px) if size == size_px]
        context.render_diagnostics.clear()
        try:
            # Load each map's assets once per resolution, rather than once per image.
            pngs: list[bytes] = render_document(context, [cameras[index] for index in indices], size_px)
        except DeviceUnavailable as error:
            captures.update((index, error) for index in indices)
            continue
        diagnostics: tuple[str, ...] = tuple(context.render_diagnostics)
        captures.update((index, (decode_png(png), diagnostics)) for index, png in zip(indices, pngs, strict=True))
    return captures


def _rescale_overview(image: np.ndarray, document: MapDocument, camera: CameraSpec,
                       world_units_per_pixel: float) -> np.ndarray:
    """Resample terrain-only previews into the same world window instead of stretching each map to fit."""
    xmin, xmax, ymin, ymax = document.placement_bounds()
    size_px: int = image.shape[0]
    offsets_world: np.ndarray = (np.arange(size_px) + HALF_RATIO - size_px * HALF_RATIO) * world_units_per_pixel
    columns_world: np.ndarray = camera.target[0] + offsets_world
    rows_world: np.ndarray = camera.target[1] - offsets_world
    columns: np.ndarray = np.rint((columns_world - xmin) / (xmax - xmin) * size_px - HALF_RATIO).astype(int)
    rows: np.ndarray = np.rint((ymax - rows_world) / (ymax - ymin) * size_px - HALF_RATIO).astype(int)
    inside: np.ndarray = ((rows_world >= ymin) & (rows_world <= ymax))[:, None] & (
        (columns_world >= xmin) & (columns_world <= xmax))[None, :]
    aligned: np.ndarray = image[np.ix_(np.clip(rows, 0, size_px - 1), np.clip(columns, 0, size_px - 1))].copy()
    aligned[~inside, :3] = 0
    return aligned


def _render_paired_terrain_overview(context: AgentContext, image: np.ndarray,
                         details: RenderMetadata) -> tuple[np.ndarray, RenderMetadata]:
    if details.renderer == "terrain-only":
        return image, details
    # A live device may work while the reference device fails. Both halves must then
    # use the same projection, rather than claiming scale equality across projections.
    image = preview.render_preview(context.document, context.game.data if context.game else None,
                                   details.size, prefer_gl=False, lighting="fallback_unbaked")
    _draw_overlays(context, image, details.overlay)
    return image, replace(details, renderer="terrain-only", view="top", requested_view=details.view,
        reason="Paired terrain overview because the other comparison capture fell back",
        particle_time="particles omitted", particle_seconds=None, complete=False)


def describe_base_plates(plates: tuple[sites.BasePlateFacts, ...]) -> str:
    """One strip entry per team plate: pad texture, the family verdict and the outline's straight-edge share."""
    if not plates:
        return "none measured"
    entries: list[str] = []
    for plate in plates:
        verdict: str = f"pavement on {plate.family} planet" if plate.is_foreign_pavement else "fits family"
        straight: str = (f"straight {plate.outline_straight_share_ratio:.2f}{' square' if plate.is_square else ''}"
                         if plate.outline_straight_share_ratio is not None else "outline unrecorded")
        entries.append(f"{plate.team_key} {plate.pad_texture} ({verdict}, {straight})")
    return "; ".join(entries)


def describe_look(metrics: OverviewMetrics) -> str:
    """One strip entry: environment, texture tone, relief shape and each carved corridor's depth."""
    contrast: str = f"{metrics.texture_edge_contrast:.4f}" if metrics.texture_edge_contrast is not None else "n/a"
    kurtosis: str = f"{metrics.relief_blob_kurtosis:.1f}" if metrics.relief_blob_kurtosis is not None else "n/a"
    corridors: tuple[CarvedCorridorDepth, ...] = metrics.carved_corridor_depth_world_units
    depths: str = ("none" if not corridors else ", ".join(
        f"{item.path_name} {item.depth_world_units:.0f} deep x {item.width_world_units:.0f} wide" for item in corridors))
    return (f"environment {metrics.environment_name or 'n/a'} | texture edge contrast {contrast} | "
            f"relief blob kurtosis {kurtosis} | carved corridor depth {depths}")


def _append_overview_strip(image: np.ndarray, session: OverviewMetrics, reference: OverviewMetrics) -> np.ndarray:
    from PySide6.QtGui import QImage, QPainter, QFont, QFontMetrics, QColor
    from PySide6.QtWidgets import QApplication

    # Background callers may have no GUI application; keep it alive through painting.
    application: QApplication = QApplication.instance() or QApplication([])
    lines: list[str] = []
    for label, metrics in (("session", session), ("reference", reference)):
        slope: str = f"{metrics.mean_slope_degrees:.2f} deg" if metrics.mean_slope_degrees is not None else "n/a"
        steep: str = f"{metrics.steep_share * PERCENT_SCALE:.1f}%" if metrics.steep_share is not None else "n/a"
        rock: str = f"{metrics.rock_texture_share * PERCENT_SCALE:.1f}%" if metrics.rock_texture_share is not None else "n/a"
        bands: str = str(metrics.straight_band_slope_count) if metrics.straight_band_slope_count is not None else "hook pending"
        fine: str = (f"{metrics.fine_relief_rms_world_units:.1f}" if metrics.fine_relief_rms_world_units is not None
                     else "n/a")
        lines.append(f"{label}: slope {slope} | steep {steep} | fine relief {fine} | rock {rock} | open findings "
                     f"{metrics.open_regularity_count} | slope bands {bands}")
        overhangs: str = str(metrics.edge_overhang_count) if metrics.edge_overhang_count is not None else "unmeasured"
        lines.append(f"{label} plates: {describe_base_plates(metrics.base_plates)} | edge overhangs {overhangs}")
        lines.append(f"{label} look: {describe_look(metrics)}")
    font: QFont = QFont(application.font())
    font.setPixelSize(METRIC_STRIP_FONT_PX)
    font_metrics: QFontMetrics = QFontMetrics(font)
    width_px: int = max(image.shape[1], max(font_metrics.horizontalAdvance(line) for line in lines)
                        + METRIC_STRIP_PADDING_PX * len(lines))
    height_px: int = image.shape[0] + METRIC_STRIP_LINE_HEIGHT_PX * len(lines) + METRIC_STRIP_PADDING_PX
    pixels: np.ndarray = np.full((height_px, width_px, RGBA_CHANNELS), 255, np.uint8)
    pixels[:image.shape[0], :image.shape[1]] = image
    canvas: QImage = QImage(pixels.data, width_px, height_px, pixels.strides[0], QImage.Format.Format_RGBA8888)
    painter: QPainter = QPainter(canvas)
    painter.setFont(font)
    painter.setPen(QColor("black"))
    for index, line in enumerate(lines):
        painter.drawText(METRIC_STRIP_PADDING_PX,
            image.shape[0] + METRIC_STRIP_LINE_HEIGHT_PX * (index + 1), line)
    painter.end()
    return pixels


def _aim_reference_district_views(reference_context: AgentContext, cameras: list[CameraSpec],
                                  expanded: list[tuple[ReviewTarget, dict[str, object]]]) -> list[CameraSpec]:
    """Reference cameras: the district pair looks at the reference's own city (its urban-module centroid), since the
    session's district centre can be open ground on the reference (u31: grass beside the agent's yard)."""
    if not any(target.label == DISTRICT_VIEW_LABEL for target, _ in expanded):
        return list(cameras)
    xmin, xmax, ymin, ymax = reference_context.document.placement_bounds()
    city: UrbanModules | None = measure_urban_modules(
        reference_context.document, reference_context.provider, str(reference_context.document.path or ""), (xmax - xmin, ymax - ymin))
    if city is None:
        return list(cameras)
    # The session pose froze the target height; the reference's own terrain sets it at its city.
    return [replace(camera, target=city.module_centroid_world, target_height_world_units=None)
            if target.label == DISTRICT_VIEW_LABEL else camera
            for camera, (target, _) in zip(cameras, expanded, strict=True)]


def compare_views(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    context = replace(context)
    prepare_review(context)
    reference_map: str = str(arguments["reference_map"])
    path: Path = Path(reference_map)
    if path.suffix.lower() != ".ted":
        raise AgentToolError("Reference maps must be .ted files")
    # Virtual DATA/ART/MAPS paths resolve directly through GameData, including MEGs.
    virtual_path: str = reference_map.replace("\\", "/")
    if virtual_path.upper().startswith("DATA/"):
        if context.game is None:
            raise AgentToolError("Shipped reference maps need a configured game folder")
        contents: bytes = context.game.data.read(virtual_path)
    else:
        contents = path.read_bytes()
    reference: MapDocument = MapDocument.from_bytes(contents, persist_cache=False)
    reference_context: AgentContext = replace(
        context,
        document=reference,
        provider=headless.provider_for(reference, context.game),
        capture_view=None,
        capture_game_view=None,
    )
    images: list[np.ndarray] = []
    captions: list[str] = []
    pairs: list[dict[str, object]] = []
    complete = True
    views: list[dict[str, object]] = cast(list[dict[str, object]], arguments["views"])
    expanded: list[tuple[ReviewTarget, dict[str, object]]] = [
        review for request in views for review in _review_arguments(context, request)]
    # Keep render_view's existing camera list; the extra pairs belong to comparison review only.
    district_centre: tuple[float, float] | None = find_district_centre(context.document)
    for target, request in tuple(expanded):
        if target.label != WHOLE_PLAYABLE_AREA_LABEL:
            continue
        expanded.append((replace(target, label=TOP_OVERVIEW_LABEL,
            selection_reason=f"{TOP_PITCH_DEGREES:g} degree top view of playable bounds for terrain bands"),
            {**request, "view": "top", "distance": None}))
        if district_centre is not None:
            expanded.append((ReviewTarget(DISTRICT_VIEW_LABEL, district_centre, "recorded district centre, game camera"),
                             {**request, "target": list(district_centre), "whole_playable_area": False}))
    views = [request for _, request in expanded]
    session_metrics: OverviewMetrics | None = None
    reference_metrics: OverviewMetrics | None = None
    if any(request.get("whole_playable_area") for request in views):
        from .tools_reference import read_team_base_positions

        session_metrics = measure_overview(context.document, read_team_base_positions(context), context)
        reference_metrics = measure_overview(reference, read_team_base_positions(reference_context), reference_context)
    cameras: list[CameraSpec] = []
    sizes_px: list[int] = []
    for view_arguments in views:
        prepare_review(context)
        camera: CameraSpec = camera_from_arguments(context.document, view_arguments)
        sizes_px.append(int(cast(int, view_arguments.get("size", DEFAULT_SIZE_PX))))
        # Freeze elevation and overview zoom from the session: a reference's
        # heights and extent must not move the comparison camera.
        pose: EditorCamera = camera.resolve(
            context.document, context.game.data if context.game else None
        )
        camera = replace(
            camera,
            distance=pose.distance,
            target_height_world_units=float(pose.target[2]),
        )
        cameras.append(camera)
    reference_cameras: list[CameraSpec] = _aim_reference_district_views(reference_context, cameras, expanded)
    current_captures: dict[int, CaptureResult] = _capture_comparison_views(context, cameras, sizes_px)
    reference_captures: dict[int, CaptureResult] = _capture_comparison_views(reference_context, reference_cameras, sizes_px)
    for index, (camera, view_arguments) in enumerate(zip(cameras, views, strict=True)):
        reference_camera: CameraSpec = reference_cameras[index]
        prepare_review(context)
        size_px: int = sizes_px[index]
        overlays: list[str] = cast(list[str], view_arguments.get("overlay", []))
        current_image: np.ndarray
        current_details: RenderMetadata
        reference_image: np.ndarray
        reference_details: RenderMetadata
        current_image, current_details = (
            _render_camera(context, camera, size_px, overlays, current_captures[index])
            if index in current_captures else _render_camera(context, camera, size_px, overlays)
        )
        reference_image, reference_details = (
            _render_camera(reference_context, reference_camera, size_px, overlays, reference_captures[index])
            if index in reference_captures else _render_camera(reference_context, reference_camera, size_px, overlays)
        )
        pose: EditorCamera = camera.resolve(context.document, context.game.data if context.game else None)
        scale_world_per_pixel: float = pose.distance * math.tan(math.radians(pose.fov_deg) * HALF_RATIO) / (size_px * HALF_RATIO)
        scale_basis: str = "horizontal at camera target plane"
        if current_details.renderer == "terrain-only" or reference_details.renderer == "terrain-only":
            current_image, current_details = _render_paired_terrain_overview(context, current_image, current_details)
            reference_image, reference_details = _render_paired_terrain_overview(reference_context, reference_image, reference_details)
            xmin, xmax, ymin, ymax = context.document.placement_bounds()
            scale_world_per_pixel = max(xmax - xmin, ymax - ymin) / size_px
            scale_basis = "terrain-only top overview"
            current_image = _rescale_overview(current_image, context.document, camera, scale_world_per_pixel)
            reference_image = _rescale_overview(reference_image, reference, reference_camera, scale_world_per_pixel)
        side_by_side: np.ndarray = np.concatenate(
            (current_image, reference_image), axis=1
        )
        caption: str = f"{expanded[index][0].label}: {camera.kind}: session (left, {current_details.renderer}), reference (right, {reference_details.renderer})"
        session_timing: str = current_details.particle_time
        reference_timing: str = reference_details.particle_time
        if current_details.particle_seconds is not None:
            session_timing += f" ({current_details.particle_seconds}s)"
        if reference_details.particle_seconds is not None:
            reference_timing += f" ({reference_details.particle_seconds}s)"
        caption += f"; session: {session_timing}; reference: {reference_timing}"
        caption += f"; source scale {scale_world_per_pixel:.3f} world units/pixel ({scale_basis}, before delivery resizing)"
        if reference_camera.target != camera.target:
            caption += (f"; reference aimed at its own city centre ({reference_camera.target[0]:.0f}, "
                        f"{reference_camera.target[1]:.0f})")
        if not current_details.complete or not reference_details.complete:
            complete = False
            caption += "; incomplete capture (see diagnostics)"
        overview_numbers: dict[str, object] = {}
        if camera.whole_playable_area:
            assert session_metrics is not None and reference_metrics is not None
            side_by_side = _append_overview_strip(side_by_side, session_metrics, reference_metrics)
            overview_numbers = {"session": asdict(session_metrics), "reference": asdict(reference_metrics)}
            if session_metrics.environment_name != reference_metrics.environment_name:
                caption += (f"; rendered under different environments (session {session_metrics.environment_name}, "
                            f"reference {reference_metrics.environment_name}): copy_environment from the reference")
            caption += f"; overview numbers: {json.dumps(overview_numbers)}"
        images.append(side_by_side)
        captions.append(caption)
        pairs.append(
            {"session": asdict(current_details), "reference": asdict(reference_details),
             "world_units_per_pixel": scale_world_per_pixel, "scale_basis": scale_basis,
             "scale_pixel_basis": "source capture before image_delivery resizing",
             "overview_numbers": overview_numbers, "reference_target": list(reference_camera.target),
             **asdict(expanded[index][0])}
        )
    required_labels: tuple[str, ...] = tuple(label for label in (TOP_OVERVIEW_LABEL, DISTRICT_VIEW_LABEL)
                                             if any(target.label == label for target, _ in expanded))
    result: ToolResult = _render_result(
        "Session left; read-only reference right"
        + ("; incomplete captures" if not complete else ""),
        {"reference_map": reference_map, "views": pairs, "complete": complete,
         "required_review_labels": list(required_labels)},
        images, captions, arguments,
    )
    if required_labels:
        ensure_review_state(context.document).required_view_labels = required_labels
    return result


@dataclass(frozen=True)
class ReviewInputs:
    context: AgentContext
    arguments: dict[str, object]


def capture_review(context: AgentContext, arguments: dict[str, object]) -> ReviewInputs:
    context = replace(context)
    prepare_review(context)
    snapshot: MapDocument = MapDocument.from_bytes(
        context.document.preview_bytes, path=context.document.path, persist_cache=False
    )
    snapshot.sidecar = context.document.sidecar
    for name in ("heights", "layers", "passability", "light"):
        plane: np.ndarray | None = getattr(context.document, name)
        setattr(snapshot, name, context.document._readonly(plane))
    snapshot_context: AgentContext = replace(
        context,
        document=snapshot,
        provider=headless.provider_for(snapshot, context.game),
        capture_view=None,
    )
    snapshot_context.capture_view = context.capture_view
    return ReviewInputs(snapshot_context, arguments)


def compute_review(inputs: object) -> ToolResult:
    review: ReviewInputs = cast(ReviewInputs, inputs)
    if "reference_map" in review.arguments:
        return compare_views(review.context, review.arguments)
    return render_view(review.context, review.arguments)


def commit_review(context: AgentContext, result: object) -> ToolResult:
    rendered: ToolResult = cast(ToolResult, result)
    required_labels: tuple[str, ...] = tuple(rendered.data.get("required_review_labels", ()))
    if required_labels:
        ensure_review_state(context.document).required_view_labels = required_labels
    return rendered


def register_render_tools() -> None:
    camera_schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "format": {"type": "string", "enum": ["jpeg", "png"], "description": "JPEG by default; PNG for exact pixels. Images may be resized to fit the shared result budget."},
            "view": {"type": "string", "enum": ["top", "game", "perspective"]},
            "target": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": TARGET_COORDINATE_COUNT,
                "maxItems": TARGET_COORDINATE_COUNT,
            },
            "yaw": {"type": "number"},
            "pitch": {"type": "number", "minimum": 0, "maximum": MAX_PITCH_DEGREES},
            "distance": {
                "type": "number",
                "exclusiveMinimum": 0,
                "maximum": MAX_DISTANCE_WORLD_UNITS,
            },
            "size": {"type": "integer", "minimum": 1, "maximum": MAX_SIZE_PX},
            "overlay": {
                "type": "array",
                "items": {"type": "string", "enum": list(OVERLAY_COLOURS)},
            },
        },
        "additionalProperties": False,
    }
    register(
        ToolSpec(
            "render_view",
            "Render view",
            "See the map through game shaders. Untargeted game views review every base, densest object tile, largest landmark and a 45 degree whole-playable-area view; labels explain selection. Device failures report a terrain-only top fallback.",
            camera_schema,
            False,
            render_view,
            compute=compute_review,
            commit=commit_review,
            capture=capture_review,
        )
    )
    register(
        ToolSpec(
            "compare_views",
            "Compare views",
            f"Render session left and read-only reference right at equal world units per pixel with identical cameras; reports the scale used. Untargeted game comparisons add a {TOP_PITCH_DEGREES:g}-degree whole playable area (top) pair required by record_review, and a game-camera '{DISTRICT_VIEW_LABEL}' pair at the recorded district centre (the reference side at its own urban-module centroid when it has a city), also required, whenever build_district recorded one. Both overview pairs show playable slope, steep and rock shares, open regularity findings and the slope-band metric when available. Terrain-only overviews share one world window. Only the session side needs a session id; shipped maps use DATA/ART/MAPS paths.",
            {
                "type": "object",
                "properties": {
                    "reference_map": {"type": "string"},
                    "format": {"type": "string", "enum": ["jpeg", "png"]},
                    "views": {
                        "type": "array",
                        "items": {**camera_schema, "properties": {
                            key: value for key, value in camera_schema["properties"].items() if key != "format"}},
                        "minItems": 1,
                        "maxItems": MAX_COMPARISON_VIEWS,
                    },
                },
                "required": ["reference_map", "views"],
                "additionalProperties": False,
            },
            False,
            compare_views,
            compute=compute_review,
            commit=commit_review,
            capture=capture_review,
        )
    )
