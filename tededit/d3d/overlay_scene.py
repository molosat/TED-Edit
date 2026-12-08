"""Editor overlays drawn by the native renderer, shared by the view and capture.

pass48 records the evidence. Four groups of draws, each placed in the frame
where the editor draws it:

- terrain_draws: View > Passability or View > Wireframe replace the terrain
  passes with every chunk through TerrainPassability's pass 0 (solid, lit,
  vertex colour, emissive 0.3), then every chunk through its pass 1 (black
  wireframe);
- brush_draws: the brush blob after the prims;
- selection_draws: the highlight of each selected object, twice, after the
  transparent objects;
- boundary_draws: the playable-area lines after the post-processing tail,
  then View > Show Object Ranges' rings (pass51) in the same state.

Overlays that follow the cursor (the blob) or the selection rebuild only
their own small meshes; the terrain overlay re-uploads only chunks whose
vertices (heights, normals or colours) changed.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from .. import reference_image, terrain_surface, tint_drape
from ..brushes import Brush
from ..controllers.cinematic_tools import CinematicOverlays
from ..overlay_shapes import (
    CinematicGuideCache,
    EMPTY_GAMEPLAY_GUIDES,
    GameplayGuideCache,
    Marker,
    PointWorld,
    Polyline,
    WorldBounds,
    boundary_shapes,
    brush_overlay_shapes,
    feature_tool_guide_key,
    feature_tool_shapes,
    ground_screen_triangles,
    has_object_tool_guides,
    object_tool_shapes,
    ordered_bounds,
    placement_ghost_shapes,
    selection_gesture_screen_triangles,
    selection_shapes,
    spline_screen_triangles,
    spline_shapes,
    without_feature_tool_lines,
    without_object_tool_lines,
)
from ..overlay_style import (
    ALPHA_MAX,
    MODERN_STYLE,
    OverlayStyleName,
    validate_overlay_style,
)
from ..symmetry import MirrorOverlay
from . import overlays
from .camera import EditorCamera, LookThroughCamera, TopDownCamera, prim_projection
from .prim_scene import PRIM_PROJECTION, PRIM_PROJECTION_STATE, water_level
from .prims import (
    FVF_LINE,
    FVF_PRIM,
    LINE_VERTEX,
    MODE_EFFECTS,
    TerrainSampler,
    d3d_material,
    prim_lights,
)
from .renderer import (
    TOPOLOGY_LINES,
    TOPOLOGY_SCREEN,
    TOPOLOGY_TRIANGLES,
    RendererError,
    UnknownParameterError,
)
from .scene import WHOLE_CHUNK, solid_texture
from .terrain_lighting import terrain_lighting
from .terrain_passes import editor_normals

if TYPE_CHECKING:
    from ..terrain import HeightfieldGeometry
    from ..ui.viewport_input import FeatureOverlays, ObjectOverlays
    from ..footprints import FootprintMap
    from ..generators import ErosionPreview
    from ..model import MapModel, ObjectInfo
    from ..slope_map import SlopeMap
    from .objects import ObjectType
    from .terrain_lighting import TerrainLighting

# Phase 8 X6, X8 and X10 (the auto-paint preview), drawn after the slope and the footprints.
TINT_KEYS = ("openness", "symmetry", "checkpoint", "autopaint")
GRID_COLOUR = 0x46FFFFFF                 # Phase 8 X8: the grid lines, white at 70/255
TINT_LABELS = {"openness": "Openness", "symmetry": "Symmetry differences", "checkpoint": "Checkpoint differences",
               "autopaint": "Auto-paint preview"}

# Preset ids 24..30 lie between the other scenes' fixed ids (0..18: terrain,
# prims, water, objects, sky, darken and the heat presets) and the track
# presets (32 and up).
PRESET_PASS_SOLID, PRESET_PASS_WIRE = 24, 25
PRESET_BOUNDARY, PRESET_BOUNDARY_AFTER = 26, 27
PRESET_BLOB, PRESET_BLOB_AFTER, PRESET_SELECTION = 28, 29, 30
PRESET_SHAPE_XRAY_AFTER = 31   # Phase 7: the predicted shape surface, depth test off
PRESET_REFERENCE = 20          # Phase 8 X8: the reference image, the blob's states with LINEAR mips
PRESET_TINT = 21               # the analysis tints on their drape: the selection's states, POINT filters
PRESET_TINT_AFTER = 22         # and the blob's after-BeginPass states with no depth write
OPAQUE_EFFECT, ALPHA_EFFECT = MODE_EFFECTS[0], MODE_EFFECTS[2]   # PrimOpaque, PrimAlpha
BRUSH_TEXTURE_KEY, HIGHLIGHT_TEXTURE_KEY = "editor_select_overlay", "select_overlay"
_TEXTURES = {BRUSH_TEXTURE_KEY: overlays.BRUSH_TEXTURE, HIGHLIGHT_TEXTURE_KEY: overlays.HIGHLIGHT_TEXTURE}
_NOT_READY = -4
LINE_VERTICES = 2
TRIANGLE_VERTICES = 3
OUTSIDE_DIM_TEXTURE_SIDE = 4
OUTSIDE_DIM_CLEAR_TEXEL = 1
RGBA_CHANNELS = 4


def _recoverable(exc) -> bool:
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


def object_rings(objects: tuple, types: dict) -> tuple[tuple[tuple, float], ...]:
    """(position, radius) per View > Show Object Ranges ring, in the editor's
    draw order: its object list holds the map's objects last first (OBSERVED
    trace_c_ranges2). ``types``: type CRC -> ObjectType or None."""
    from ..range_rings import rings
    return rings(objects, {crc: otype.range_radius for crc, otype in types.items() if otype is not None})


def select_boxes(objects: Sequence[ObjectInfo] | None, types: dict[int, ObjectType | None],
                 ids: Iterable[int]) -> dict[int, float]:
    """{objectid: the type's Scale_Factor x Select_Box_Scale} for ``ids``."""
    wanted = set(ids)
    out = {}
    for obj in objects or ():
        if obj.objectid in wanted:
            otype = types.get(int(obj.type_crc))
            out[obj.objectid] = otype.select_box if otype is not None else 0.
    return out


def is_overlay_texture_key(key: int | str) -> bool:
    return key in _TEXTURES


def overlay_texture_names() -> dict[str, str]:
    return dict(_TEXTURES)


def _bounds_revision(document) -> tuple[tuple[tuple, tuple] | None, bytes] | None:
    """The parts of the document's settings revision that the bounds and the
    water level follow: its settings signature and opened bytes. A live
    colour preview's overrides (a new tuple on every access) are left out."""
    revision = getattr(document, "settings_revision", None)
    return None if revision is None else tuple(revision[:2])


def _same_revision(built: tuple[tuple[tuple, tuple] | None, bytes] | None, document) -> bool:
    """Whether the document's bounds revision is the one ``built`` holds
    (its parts compared by identity, as MapDocument._cached_read does)."""
    current = _bounds_revision(document)
    if built is None or current is None:
        return built is current
    return len(built) == len(current) and all(a is b for a, b in zip(built, current))


@dataclass
class _ScreenPart:
    shapes: tuple[Polyline | Marker, ...] = ()
    key: tuple[object, ...] | None = None
    meshes: list[tuple[int, int, int]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


class OverlayScene:
    def __init__(self, renderer, effects) -> None:
        self.renderer, self.effects = renderer, effects
        self._model = self._document = None
        self.lighting = terrain_lighting(None)
        self._passability = self._wireframe = False
        self._obstacles = frozenset()
        self._shields = {}
        self._boundary_visible = True
        self._outside_dim_visible = False
        self._outside_dim_meshes: list[tuple[int, int]] = []
        self._outside_dim_key: tuple[object, ...] | None = None
        self._outside_dim_texture: int | None = None
        self._outside_dim_failures: list[str] = []
        self._modern_brush: tuple[
            PointWorld | None, Brush | None, MirrorOverlay | None
        ] = (None, None, None)
        self._ground_screen_mesh: tuple[int, int] | None = None
        self._ground_screen_key: tuple[object, ...] | None = None
        self._ground_screen_failures: list[str] = []
        self._static_ground_screen: tuple[tuple[object, ...], np.ndarray] | None = None
        self._brush = None             # (x, y, radius) or None
        self._selection = ()           # ((centre, extents, select box), ...)
        self._ranges = ()              # ((centre, radius), ...) in draw order
        self._ranges_source = None     # the caller's rings object they came from
        self._texture_bytes = {}       # key -> bytes
        # Resources.
        self._effects, self._failed_effects = {}, {}
        self._chunks = {}              # (cx, cy) -> (mesh, vertex bytes)
        self._heights_key = self._normals = None
        self._terrain_failures = []
        self._terrain_dirty = True
        self._boundary = []            # [(mesh, vertex count)]
        self._boundary_failures, self._boundary_dirty = [], True
        self._boundary_revision = None  # the document's bounds revision it was built for
        self._boundary_inputs = None    # (bounds, water) it was built from
        self._rings = self._rings_key = None   # (mesh, vertex count), build key
        self._rings_for = None                 # (model, document) the rings were built for
        self._ring_failures = []
        self._blob = self._blob_key = None
        self._blob_heights_changed: bool = False   # set_model replaced the heights the blob drapes
        self._blob_failures = []
        self._selection_mesh = self._selection_key = None
        self._selection_failures = []
        self._textures = {}            # key -> renderer texture
        self._texture_failures = {}    # key -> message
        self._texture_dirty = True
        self._presets_for = None
        self._needed = []
        self._object_state: ObjectOverlays | None = None
        self._focus_rings: overlays.FocusRings | None = None
        self._object_ratio = 1.
        self._object_meshes = []
        self._object_key = None
        self._object_failures = []
        self._selection_gesture_meshes: list[tuple[int, int, int]] = []
        self._selection_gesture_key: tuple[object, ...] | None = None
        self._selection_gesture_failures: list[str] = []
        self._object_white = None
        self._object_geometry = None
        self._ghost_marker = False
        self._overlay_style: OverlayStyleName = "legacy"
        # Phase 4: AI zone tint and the decal, track and zone gesture lines.
        self._feature_state = None
        self._feature_line_state: FeatureOverlays | None = None
        self._cinematic_state = None   # Phase 5: the cinematic paths and markers
        self._cinematic_guides = CinematicGuideCache(terrain_surface.D3D)
        self._gameplay_guides = GameplayGuideCache(terrain_surface.D3D)
        self._feature_screen = _ScreenPart()
        self._gameplay_screen: tuple[_ScreenPart, ...] = tuple(_ScreenPart() for _ in EMPTY_GAMEPLAY_GUIDES)
        self._cinematic_paths = _ScreenPart()
        self._cinematic_lines = _ScreenPart()
        self._cinematic_keys = _ScreenPart()
        self._cinematic_markers = _ScreenPart()
        self._zones, self._zone_selected, self._zones_visible = (), None, False
        self._feature_meshes, self._feature_key = [], None
        self._marker_meshes, self._marker_key = [], None   # the per-frame cinematic markers
        self._zone_tint = self._zone_key = None    # (mesh, triangle count), build key
        # The analysis tints' drape (tint_drape), shared by every tint:
        # (heights key, the heights it holds, [(mesh, first, last vertex row)]
        # per band). Each tint below is (texture, first, stop cell row).
        self._drape = None
        # A failed build is not retried until its heights, model or tints change.
        self._drape_failures, self._drape_failed_for = [], None
        self._slope = self._slope_for = None       # Phase 8 X2: its SlopeMap
        self._slope_source = None
        self._slope_failures = []
        self._footprints = self._footprints_for = None   # Phase 8 X3: its FootprintMap
        self._footprints_source = None
        self._footprint_failures = []
        # Phase 8 X6: the Openness and Symmetry differences tints, by key:
        # the part, the result each was built for, its source, failures.
        self._tints, self._tints_for, self._tint_sources, self._tint_failures = {}, {}, {}, {}
        self._shape_surface = self._shape_surface_for = None   # Phase 7 W1: (mesh, triangles), its source
        # Phase 8 X10: the erosion preview's surface, (mesh, triangles), the
        # preview it was uploaded for, the preview set, failures.
        self._generator = self._generator_for = self._generator_source = None
        self._generator_failures = []
        # Phase 8 X8: the grid lines (built once per segments array) and the
        # compass (a few lines, rebuilt when the frame's matrices or size change).
        self._grid_source = self._grid_for = self._grid = None
        self._grid_failures = []
        self._compass_visible, self._compass, self._compass_for = False, None, None
        # Phase 8 X8: the reference image, (rgba, vertices, quads, opacity)
        # as set, and its (texture, mesh, triangles), built once per source.
        self._reference_source = self._reference_for = self._reference = None
        # The uploaded picture, kept across drapes of the same RGBA: (rgba, texture, uv transform).
        self._reference_texture = None
        self._reference_failures = []
        self._zone_failures, self._line_failures = [], []

    # --- inputs -------------------------------------------------------------

    def set_object_overlays(
        self, state: ObjectOverlays | None, ratio: float = 1.0, *, ghost_marker: bool = False,
        focus_rings: overlays.FocusRings | None = None,
    ) -> None:
        self._object_state, self._object_ratio = state, ratio
        self._ghost_marker = ghost_marker
        self._focus_rings = focus_rings

    def set_overlay_style(self, name: str) -> None:
        style: OverlayStyleName = validate_overlay_style(name)
        if style != self._overlay_style:
            self._overlay_style = style
            self.set_feature_overlays(self._feature_state)
            self._boundary_dirty = True

    def set_outside_dim_visible(self, visible: bool) -> None:
        self._outside_dim_visible = visible

    def set_feature_overlays(self, state: "FeatureOverlays | None") -> None:
        self._feature_state = state
        self._feature_line_state = (
            without_feature_tool_lines(state) if state is not None and self._overlay_style == "modern" else state
        )

    def set_cinematic_overlays(self, state: CinematicOverlays) -> None:
        self._cinematic_state = state

    def set_zones(self, zones: tuple, selected: int | None = None, visible: bool = False) -> None:
        """The map's AI zones, the selected zone index and whether the tint,
        centres and connections show (the zones layer or the AI Zones tool)."""
        self._zones = tuple(zones or ())
        self._zone_selected = selected if selected is not None and selected >= 0 else None
        self._zones_visible = bool(visible)

    def _heights(self) -> np.ndarray | None:
        return None if self._model is None else self._model.heights

    def set_slope(self, overlay: SlopeMap | None) -> None:
        """The slope heat map (X2): a ``slope_map.SlopeMap`` or None."""
        self._slope_source = overlay

    def set_footprints(self, overlay: FootprintMap | None) -> None:
        """The footprints (X3): a ``footprints.FootprintMap`` or None."""
        self._footprints_source = overlay

    def set_tint(self, key: str, overlay) -> None:
        """A tint of TINT_KEYS: its result (its ``tint``) or None."""
        self._tint_sources[key] = overlay

    def set_generator_surface(self, preview: ErosionPreview | None) -> None:
        """The erosion preview (X10): a ``generators.ErosionPreview`` whose
        vertices and indices were built on the worker, or None."""
        self._generator_source = preview

    def set_grid_lines(self, segments: np.ndarray | None) -> None:
        """View > Grid (X8): float32 (n, 2, 3) world segments, or None."""
        self._grid_source = segments

    def set_compass(self, visible: bool) -> None:
        """View > Compass (X8): the +x and +y arrows in the bottom-left corner."""
        self._compass_visible = bool(visible)

    def set_reference(self, source: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None) -> None:
        """The reference image (X8): (rgba, vertices, quads, opacity) as
        reference_image.drape gives them, or None."""
        self._reference_source = source

    def _release_reference(self, *, texture: bool = True) -> None:
        """Release the drape's prim, and the uploaded picture unless
        ``texture`` is False (a new drape of the same RGBA keeps it)."""
        if self._reference is not None:
            self.renderer.release_mesh(self._reference[1])
        self._reference = None
        if texture and self._reference_texture is not None:
            self.renderer.release_texture(self._reference_texture[1])
            self._reference_texture = None

    def _sync_reference(self) -> None:
        """The RGBA uploaded once per picture, on a clear power-of-two canvas
        as top-origin BGRA TGA bytes (CLAMP then samples clear texels
        outside the image); the drape rebuilt as an alpha prim per source,
        so a height edit's new drape never uploads the picture again."""
        source = self._reference_source
        if source is self._reference_for:
            return
        rgba = source[0] if source is not None else None
        kept = self._reference_texture is not None and self._reference_texture[0] is rgba
        self._release_reference(texture=not kept)
        self._reference_for, self._reference_failures = source, []
        if source is None:
            return
        rgba, vertices, quads, opacity = source
        if rgba is None or not len(quads):
            return
        from .. import reference_image
        try:
            if self._reference_texture is None:
                canvas, transform = reference_image.padded(rgba)
                self._reference_texture = (rgba, self.renderer.load_texture(reference_image.tga_bytes(canvas)),
                                           transform)
            _, texture, (su, ou, sv, ov) = self._reference_texture
            prim = np.zeros(len(vertices), LINE_VERTEX)
            prim["position"] = vertices[:, :3]
            alpha = min(255, max(0, round(float(opacity) * 255)))
            prim["colour"] = (alpha << 24) | 0xFFFFFF
            prim["uv"] = np.stack((ou + su * vertices[:, 3], ov + sv * vertices[:, 4]), axis=1)
            # Split along the terrain chunks' own diagonal: the drape is their surface plus DRAPE_LIFT.
            indices = terrain_surface.D3D.triangles(quads)
            mesh = self.renderer.set_prim_mesh(prim, FVF_LINE, indices)
            self._reference = (texture, mesh, len(indices) // 3)
        except Exception as exc:
            self._release_reference()
            if not _recoverable(exc): raise
            self._reference_failures = [f"Reference image not drawn: {exc}"]

    @property
    def reference_draws(self) -> list:
        """The reference image after the terrain and its prims, depth-tested."""
        effect = self._effects.get((ALPHA_EFFECT, -1))
        if effect is None or self._reference is None:
            return []
        texture, mesh, count = self._reference
        return [(effect, mesh, 0, count, -1, PRESET_REFERENCE, PRESET_BLOB_AFTER, texture, TOPOLOGY_TRIANGLES, -1)]

    @staticmethod
    def _line_vertices(segments: np.ndarray, colours: np.ndarray) -> np.ndarray:
        vertices = np.zeros(len(segments) * 2, LINE_VERTEX)
        vertices["position"] = np.asarray(segments, np.float32).reshape(-1, 3)
        vertices["colour"] = np.repeat(np.asarray(colours, np.uint32), 2)
        return vertices

    def _sync_grid(self) -> None:
        source = self._grid_source
        if source is self._grid_for:
            return
        if self._grid is not None:
            self.renderer.release_mesh(self._grid[0])
        self._grid, self._grid_for, self._grid_failures = None, source, []
        if source is None or not len(source):
            return
        try:
            vertices = self._line_vertices(source, np.full(len(source), GRID_COLOUR, np.uint32))
            self._grid = (self.renderer.set_prim_mesh(vertices, FVF_LINE, None), len(source))
        except Exception as exc:
            if not _recoverable(exc): raise
            self._grid_failures = [f"Grid not drawn: {exc}"]

    def _sync_compass(self, camera: EditorCamera, width: int, height: int) -> None:
        """The compass for this frame's matrices; the mesh built for the same
        matrices and size is kept, so a still camera builds nothing."""
        key = None
        if self._compass_visible:
            from .. import compass
            _, view, projection = camera.matrices(width, height)
            key = compass.key(view, projection, width, height)
            if self._compass is not None and self._compass_for == key:
                return
        if self._compass is not None:
            self.renderer.release_mesh(self._compass[0])
        self._compass, self._compass_for = None, None
        if key is None:
            return
        segments, colours = compass.segments(view, projection, width, height)
        try:
            self._compass = (self.renderer.set_prim_mesh(self._line_vertices(segments, colours), FVF_LINE, None),
                             len(segments))
            self._compass_for = key
        except Exception as exc:
            if not _recoverable(exc): raise

    @property
    def grid_draws(self) -> list:
        """The grid lines, depth-tested, after the terrain tints."""
        effect = self._effects.get((ALPHA_EFFECT, -1))
        if effect is None or self._object_white is None or self._grid is None:
            return []
        mesh, count = self._grid
        return [(effect, mesh, 0, count, -1, PRESET_SELECTION, PRESET_BLOB_AFTER, self._object_white,
                 TOPOLOGY_LINES, -1)]

    @property
    def compass_draws(self) -> list:
        """The compass, last, with no depth test (the shape x-ray's states)."""
        effect = self._effects.get((ALPHA_EFFECT, -1))
        if effect is None or self._object_white is None or self._compass is None:
            return []
        mesh, count = self._compass
        return [(effect, mesh, 0, count, -1, PRESET_SELECTION, PRESET_SHAPE_XRAY_AFTER, self._object_white,
                 TOPOLOGY_LINES, -1)]

    def _sync_tints(self) -> None:
        for key in TINT_KEYS:
            part, built_for, failures = self._sync_block_tint(
                self._tint_sources.get(key), self._tints.get(key), self._tints_for.get(key),
                self._tint_failures.get(key, []), TINT_LABELS[key])
            self._tints[key], self._tints_for[key], self._tint_failures[key] = part, built_for, failures

    def _sync_generator_surface(self) -> None:
        # Uploaded once per preview (identity), never rebuilt here: the
        # worker built the mesh with overlays.shape_surface_mesh.
        self._generator, self._generator_for, self._generator_failures = self._sync_tint(
            self._generator_source, self._generator, self._generator_for, self._generator_failures,
            "Erosion preview")

    def _sync_slope(self) -> None:
        self._slope, self._slope_for, self._slope_failures = self._sync_block_tint(
            self._slope_source, self._slope, self._slope_for, self._slope_failures, "Slope heat map")

    def _sync_footprints(self) -> None:
        self._footprints, self._footprints_for, self._footprint_failures = self._sync_block_tint(
            self._footprints_source, self._footprints, self._footprints_for, self._footprint_failures, "Footprints")

    def _sync_block_tint(self, overlay, part: tuple[int, int, int] | None, built_for, failures: list, label: str):
        """An analysis tint (tint_drape): its block colours uploaded as a
        texture once per overlay (identity), never per frame, and the cell
        rows of the drape it covers. Returns the (texture, first, stop) part,
        the overlay it was built for and the failures."""
        if overlay is built_for:
            return part, built_for, failures
        if part is not None:
            self.renderer.release_texture(part[0])
            part = None
        span = None if overlay is None else overlay.tint.span()
        if span is None:
            return None, overlay, []
        try:
            texture = self.renderer.load_texture(reference_image.tga_bytes(tint_drape.canvas(overlay.tint)))
        except Exception as exc:
            if not _recoverable(exc): raise
            return None, overlay, [f"{label} not drawn: {exc}"]
        return (texture, *span), overlay, []

    def _sync_drape(self) -> None:
        """The tints' drape on the heights the terrain chunks draw, split along
        their diagonal, in bands of tint_drape.BAND cell rows: built when a
        tint is shown; new heights rebuild only the bands whose rows changed
        (a stroke's move touches one or two)."""
        heights = self._heights()
        parts = (self._slope, self._footprints, *self._tints.values())
        shown = heights is not None and min(heights.shape) >= 2 and any(part is not None for part in parts)
        key = self._heights_key if shown else None
        old = self._drape
        attempt = (key, self._model, self._slope_for, self._footprints_for, *self._tints_for.values())
        failed = self._drape_failed_for
        if key is None:
            self._drape_failures, self._drape_failed_for = [], None
        if (None if old is None else old[0]) == key or (
                old is None and failed is not None and len(failed) == len(attempt)
                and failed[0] == key and all(a is b for a, b in zip(failed[1:], attempt[1:]))):
            return
        kept = {}
        if old is not None:
            changed = ((old[1] != heights).any(axis=1) if key is not None and old[1].shape == heights.shape
                       else None)
            for band in old[2]:
                if changed is not None and not changed[band[1]:band[2] + 1].any():
                    kept[band[1]] = band
                else:
                    self.renderer.release_mesh(band[0])
        self._drape, self._drape_failures = None, []
        if key is None:
            return
        built = []
        try:
            for first, last in tint_drape.bands(heights.shape):
                band = kept.pop(first, None)
                if band is None:
                    vertices = tint_drape.drape(heights, (first, last)).view(LINE_VERTEX).reshape(-1)
                    indices = tint_drape.triangles((last - first + 1, heights.shape[1]), terrain_surface.D3D)
                    band = (self.renderer.set_prim_mesh(vertices, FVF_LINE, indices), first, last)
                built.append(band)
        except Exception as exc:
            for band in (*built, *kept.values()):
                self.renderer.release_mesh(band[0])
            if not _recoverable(exc): raise
            self._drape_failures, self._drape_failed_for = [f"Analysis tints not drawn: {exc}"], attempt
            return
        self._drape, self._drape_failed_for = (key, np.array(heights, copy=True), built), None

    def _sync_tint(self, overlay: ErosionPreview | None, part: tuple[int, int] | None, built_for: ErosionPreview | None,
                   failures: list, label: str) -> tuple[tuple[int, int] | None, ErosionPreview | None, list]:
        """A translucent mesh built on the worker (the erosion preview's
        surface): rebuilt only for a new overlay (identity), never per frame.
        Returns the (mesh, triangles) part, the overlay it was built for and
        the failures."""
        if overlay is built_for:
            return part, built_for, failures
        if part is not None:
            self.renderer.release_mesh(part[0])
            part = None
        if overlay is None or not len(overlay.indices):
            return None, overlay, []
        try:
            vertices = np.ascontiguousarray(overlay.vertices, np.float32).view(LINE_VERTEX).reshape(-1)
            return (self.renderer.set_prim_mesh(vertices, FVF_LINE, overlay.indices),
                    len(overlay.indices) // 3), overlay, []
        except Exception as exc:
            if not _recoverable(exc): raise
            return None, overlay, [f"{label} not drawn: {exc}"]

    def _sync_zone_tint(self) -> None:
        # Rebuilt on zone edits, a selection change or new heights, never per frame.
        key = (tuple(id(z) for z in self._zones), self._zone_selected, self._heights_key) if (
            self._zones_visible and self._zones) else None
        if key == self._zone_key:
            return
        if self._zone_tint is not None:
            self.renderer.release_mesh(self._zone_tint[0])
            self._zone_tint = None
        self._zone_key, self._zone_failures = key, []
        if key is None:
            return
        vertices, indices = overlays.zone_tint_mesh(self._zones, self._zone_selected, self._heights())
        if not len(indices):
            return
        try:
            vertices = np.ascontiguousarray(vertices, np.float32).view(LINE_VERTEX).reshape(-1)
            self._zone_tint = (self.renderer.set_prim_mesh(vertices, FVF_LINE, indices), len(indices) // 3)
        except Exception as exc:
            if not _recoverable(exc): raise
            self._zone_failures = [f"AI zones not drawn: {exc}"]

    def _sync_shape_surface(self) -> None:
        # The pending Ramp or Plateau's predicted terrain: rebuilt only for a
        # new PredictedSurface (identity), never per frame or hover.
        shape = getattr(self._feature_state, "shape", None)
        surface = getattr(shape, "surface", None)
        if surface is self._shape_surface_for:
            return
        if self._shape_surface is not None:
            self.renderer.release_mesh(self._shape_surface[0])
            self._shape_surface = None
        self._shape_surface_for = surface
        vertices, indices = overlays.shape_surface_mesh(surface)
        if not len(indices):
            return
        try:
            vertices = np.ascontiguousarray(vertices, np.float32).view(LINE_VERTEX).reshape(-1)
            self._shape_surface = (self.renderer.set_prim_mesh(vertices, FVF_LINE, indices), len(indices) // 3)
        except Exception as exc:
            if not _recoverable(exc): raise
            self._line_failures = [f"Shape preview not drawn: {exc}"]

    def _sync_feature_lines(self) -> None:
        state = self._feature_line_state
        cinematic: CinematicOverlays | None = self._cinematic_state if self._overlay_style == "legacy" else None
        zones = tuple(id(z) for z in self._zones) if self._zones_visible else ()
        # The cinematic paths and keys follow the document; the per-frame
        # markers are a second mesh so playback never rebuilds the paths.
        paths = overlays.cinematic_path_part(cinematic) if cinematic is not None else None
        key = (state, paths, zones, id(self._object_geometry))
        if key != self._feature_key:
            for mesh, _ in self._feature_meshes: self.renderer.release_mesh(mesh)
            self._feature_meshes, self._feature_key, self._line_failures = [], key, []
            parts = [overlays.feature_overlay_lines(state, self._object_geometry)] if state is not None else []
            if cinematic is not None:
                parts.append(overlays.cinematic_path_lines(cinematic, self._object_geometry))
            if zones:
                parts.append(overlays.zone_centre_lines(self._zones, self._heights()))
            self._add_line_mesh(np.concatenate(parts) if parts else np.zeros((0, 6), np.float32), self._feature_meshes)
        markers = overlays.cinematic_marker_part(cinematic) if cinematic is not None else None
        key = (markers, id(self._object_geometry))
        if key != self._marker_key:
            for mesh, _ in self._marker_meshes: self.renderer.release_mesh(mesh)
            self._marker_meshes, self._marker_key = [], key
            if cinematic is not None:
                self._add_line_mesh(overlays.cinematic_marker_lines(cinematic, self._object_geometry), self._marker_meshes)

    def _add_line_mesh(self, lines: np.ndarray, meshes: list) -> None:
        if not len(lines):
            return
        try:
            vertices = np.ascontiguousarray(lines, np.float32).view(LINE_VERTEX).reshape(-1)
            meshes.append((self.renderer.set_prim_mesh(vertices, FVF_LINE, None), len(vertices) // 2))
        except Exception as exc:
            if not _recoverable(exc): raise
            self._line_failures = [f"Feature overlays not drawn: {exc}"]

    @property
    def zone_draws(self) -> list:
        """The terrain tints, the AI zone tint, the pending shape's predicted
        surface and the erosion preview's, after the terrain and prims and
        before the objects."""
        effect = self._effects.get((ALPHA_EFFECT, -1))
        if effect is None or self._object_white is None:
            return []
        # The analysis tints, each its texture over the rows of the drape it
        # covers; the zone tint, depth-tested, then the pending shape's
        # predicted surface (W1) and the erosion preview's (X10) as x-rays:
        # their after-BeginPass states turn the depth test and write off for
        # that draw alone (the renderer resets both before every draw).
        draws = []
        if self._drape is not None:
            _, heights, bands = self._drape
            cells = heights.shape[1] - 1             # a band's cells are row-major, two triangles each
            tints = ((self._slope, self._slope_for), (self._tints.get("openness"), self._tints_for.get("openness")),
                     (self._footprints, self._footprints_for),
                     *((self._tints.get(key), self._tints_for.get(key))
                       for key in ("symmetry", "checkpoint", "autopaint")))
            for part, source in tints:
                if part is None or not source.tint.fits(heights.shape):
                    continue
                texture, first, stop = part
                for mesh, low, high in bands:
                    start, end = max(first, low), min(stop, high)
                    if start < end:
                        draws.append((effect, mesh, 6 * (start - low) * cells, 2 * (end - start) * cells, -1,
                                      PRESET_TINT, PRESET_TINT_AFTER, texture, TOPOLOGY_TRIANGLES, -1))
        return draws + [
            (effect, mesh, 0, count, -1, PRESET_SELECTION, after, self._object_white, TOPOLOGY_TRIANGLES, -1)
            for part, after in ((self._zone_tint, PRESET_BLOB_AFTER), (self._shape_surface, PRESET_SHAPE_XRAY_AFTER),
                                (self._generator, PRESET_SHAPE_XRAY_AFTER)) if part is not None
            for mesh, count in (part,)]

    @property
    def feature_draws(self) -> list:
        effect = self._effects.get((ALPHA_EFFECT, -1))
        if effect is None or self._object_white is None:
            return []
        return [(effect, mesh, 0, count, -1, PRESET_SELECTION, PRESET_BLOB_AFTER, self._object_white,
                 TOPOLOGY_LINES, -1) for mesh, count in (*self._feature_meshes, *self._marker_meshes)]

    def _sync_object_overlays(
        self, camera: EditorCamera | LookThroughCamera | TopDownCamera, width: int, height: int
    ) -> None:
        state: ObjectOverlays | None = self._object_state
        is_modern: bool = self._overlay_style == "modern"
        self._sync_selection_gesture(state if is_modern else None, width, height)
        if is_modern and state is not None and (state.marquee or state.lasso):
            state = replace(state, marquee=None, lasso=())
        _, view, projection = camera.matrices(width, height)
        screen_key: tuple[object, ...] = (width, height, self._object_ratio, view.tobytes(), projection.tobytes())
        self._sync_cinematic_screen(view, projection, width, height, screen_key)
        self._sync_feature_screen(view, projection, width, height, screen_key)
        key: tuple[object, ...] = (state, self._overlay_style, self._ghost_marker, id(self._object_geometry),
                                   screen_key, self._focus_rings)
        if key == self._object_key:
            return
        for mesh, _, _ in self._object_meshes: self.renderer.release_mesh(mesh)
        self._object_meshes = []
        arrays: list[tuple[np.ndarray, np.ndarray | None, int]] = []
        if self._focus_rings is not None:
            lines = self._focus_rings.lines(camera.eye)
            if len(lines):
                arrays.append((lines, None, TOPOLOGY_LINES))
        if state is not None:
            line_state = without_object_tool_lines(state) if is_modern else state
            lines = overlays.object_overlay_lines(line_state, self._object_geometry, ghost_marker=self._ghost_marker)
            if len(lines): arrays.append((lines, None, TOPOLOGY_LINES))
            if not is_modern and state.marquee is not None:
                quad, indices = overlays.marquee_quad(tuple(v*self._object_ratio for v in state.marquee))
                # Convert near-plane pixels back to world positions. This uses
                # the same camera transforms as the frame, including DPI.
                clip = np.c_[quad[:, 0]*2/width-1, 1-quad[:, 1]*2/height, np.full(4, .001), np.ones(4)]
                world = clip @ np.linalg.inv(view @ projection)
                quad[:, :3] = world[:, :3]/world[:, 3, None]
                arrays.append((quad, indices, TOPOLOGY_TRIANGLES))
                border = quad[[0, 1, 1, 2, 2, 3, 3, 0]].copy()
                border[:, 3] = np.array([0xFFFF00FF], np.uint32).view(np.float32)[0]
                arrays.append((border, None, TOPOLOGY_LINES))
            if not is_modern and getattr(state, "lasso", ()):
                # The object lasso (X3): its outline on the near plane, as the
                # marquee border is drawn.
                outline = overlays.lasso_lines([(x*self._object_ratio, y*self._object_ratio) for x, y in state.lasso])
                if len(outline):
                    clip = np.c_[outline[:, 0]*2/width-1, 1-outline[:, 1]*2/height,
                                 np.full(len(outline), .001), np.ones(len(outline))]
                    world = clip @ np.linalg.inv(view @ projection)
                    outline[:, :3] = world[:, :3]/world[:, 3, None]
                    arrays.append((outline, None, TOPOLOGY_LINES))
            if is_modern and has_object_tool_guides(state):
                shapes: tuple[Polyline | Marker, ...] = (
                    *spline_shapes(state, self._object_geometry, terrain_surface.D3D),
                    *placement_ghost_shapes(state),
                )
                screen = spline_screen_triangles(shapes, view, projection, width, height, self._object_ratio,
                                                 ghost_headings=self._ghost_marker)
                if len(screen):
                    arrays.append((screen, None, TOPOLOGY_SCREEN))
                geometry: HeightfieldGeometry | None = self._object_geometry
                ground: np.ndarray = ground_screen_triangles(
                    object_tool_shapes(state, geometry if geometry is not None and geometry.valid else None,
                                       terrain_surface.D3D),
                    view, projection, width, height, self._object_ratio,
                )
                if len(ground):
                    arrays.append((ground, None, TOPOLOGY_SCREEN))
        self._object_failures = self._upload_object_overlays(arrays, self._object_meshes)
        self._object_key = key

    def _sync_selection_gesture(self, state: "ObjectOverlays | None", width_px: int, height_px: int) -> None:
        key: tuple[object, ...] | None = None
        if state is not None and (state.marquee or state.lasso):
            key = (state.marquee, state.lasso, width_px, height_px, self._object_ratio)
        if key == self._selection_gesture_key:
            return
        for mesh, _, _ in self._selection_gesture_meshes:
            self.renderer.release_mesh(mesh)
        self._selection_gesture_meshes.clear()
        self._selection_gesture_failures = []
        if key is not None and state is not None:
            rows: np.ndarray = selection_gesture_screen_triangles(state, width_px, height_px, self._object_ratio)
            if len(rows):
                self._selection_gesture_failures = self._upload_object_overlays(
                    [(rows, None, TOPOLOGY_SCREEN)], self._selection_gesture_meshes,
                )
        self._selection_gesture_key = key

    def _sync_feature_screen(
        self, view: np.ndarray, projection: np.ndarray, width_px: int, height_px: int, screen_key: tuple[object, ...],
    ) -> None:
        is_modern: bool = self._overlay_style == "modern"
        state: FeatureOverlays | None = self._feature_state if is_modern else None
        geometry: HeightfieldGeometry | None = self._object_geometry
        if not is_modern or (geometry is not None and not geometry.valid):
            geometry = None
        heights: np.ndarray | None = geometry.heights if geometry is not None else None
        feature_key: tuple[object, ...] = feature_tool_guide_key(state)
        has_track: bool = state is not None and state.selected_track is not None
        track_water: float | None = water_level(self._document) if has_track else None
        key: tuple[object, ...] | None = (screen_key, geometry, feature_key, track_water) if any(feature_key) else None
        if key != self._feature_screen.key:
            sampler: TerrainSampler | None = (
                TerrainSampler(heights, water=track_water, sample_normals=False)
                if heights is not None and has_track else None
            )
            shapes: tuple[Polyline | Marker, ...] = feature_tool_shapes(
                state, heights, terrain_surface.D3D, track_sampler=sampler,
            ) if key is not None else ()
            self._upload_screen_part(self._feature_screen, shapes, key, view, projection, width_px, height_px)

        rings = self._ranges if is_modern and self._boundary_visible and self._model is not None else ()
        gameplay: tuple[tuple[Polyline | Marker, ...], ...] = self._gameplay_guides.parts(
            state, geometry, rings, self._water() if rings and heights is not None else 0.0,
        )
        self._sync_screen_parts(gameplay, self._gameplay_screen, view, projection, width_px, height_px, screen_key)

    def _sync_cinematic_screen(
        self, view: np.ndarray, projection: np.ndarray, width_px: int, height_px: int, screen_key: tuple[object, ...],
    ) -> None:
        state: CinematicOverlays | None = self._cinematic_state if self._overlay_style == "modern" else None
        shapes: tuple[tuple[Polyline | Marker, ...], ...] = ((), (), (), ())
        if state is not None and state.has_guides():
            geometry: HeightfieldGeometry | None = self._object_geometry
            shapes = self._cinematic_guides.shapes(state, geometry if geometry is not None and geometry.valid else None)
        self._sync_screen_parts(
            shapes, (self._cinematic_paths, self._cinematic_lines, self._cinematic_keys, self._cinematic_markers),
            view, projection, width_px, height_px, screen_key,
        )

    def _sync_screen_parts(
        self, shapes: tuple[tuple[Polyline | Marker, ...], ...], parts: tuple[_ScreenPart, ...],
        view: np.ndarray, projection: np.ndarray, width_px: int, height_px: int, screen_key: tuple[object, ...],
    ) -> None:
        for part, cached in zip(shapes, parts):
            key: tuple[object, ...] | None = screen_key if part else None
            if key != cached.key or part is not cached.shapes:
                self._upload_screen_part(cached, part, key, view, projection, width_px, height_px)

    def _upload_screen_part(
        self, cached: _ScreenPart, shapes: tuple[Polyline | Marker, ...], key: tuple[object, ...] | None,
        view: np.ndarray, projection: np.ndarray, width_px: int, height_px: int,
    ) -> None:
        for mesh, _, _ in cached.meshes:
            self.renderer.release_mesh(mesh)
        cached.meshes.clear()
        cached.failures = []
        if shapes:
            rows: np.ndarray = ground_screen_triangles(shapes, view, projection, width_px, height_px, self._object_ratio)
            if len(rows):
                cached.failures = self._upload_object_overlays([(rows, None, TOPOLOGY_SCREEN)], cached.meshes)
        cached.shapes, cached.key = shapes, key

    def _upload_object_overlays(
        self, arrays: list[tuple[np.ndarray, np.ndarray | None, int]], meshes: list[tuple[int, int, int]],
    ) -> list[str]:
        try:
            for vertices, indices, topology in arrays:
                vertices_per_primitive: int = LINE_VERTICES if topology == TOPOLOGY_LINES else TRIANGLE_VERTICES
                count: int = (len(indices) if indices is not None else len(vertices)) // vertices_per_primitive
                mesh_rows: np.ndarray = np.ascontiguousarray(vertices, np.float32).view(LINE_VERTEX).reshape(-1)
                mesh: int = self.renderer.set_prim_mesh(mesh_rows, FVF_LINE, indices)
                meshes.append((mesh, count, topology))
        except Exception as error:
            if not _recoverable(error):
                raise
            return [f"Object overlays not drawn: {error}"]
        return []

    @property
    def object_draws(self) -> list:
        effect = self._effects.get((ALPHA_EFFECT, -1))
        texture = self._object_white
        if effect is None or texture is None:
            return []
        return [(effect, mesh, 0, count, -1, PRESET_SELECTION,
                 PRESET_SHAPE_XRAY_AFTER if topology == TOPOLOGY_SCREEN else PRESET_BLOB_AFTER, texture, topology, -1)
                for mesh, count, topology in (*self._object_meshes, *self._feature_screen.meshes,
                                              *(mesh for part in self._gameplay_screen for mesh in part.meshes),
                                              *self._selection_gesture_meshes,
                                              *self._cinematic_paths.meshes, *self._cinematic_lines.meshes,
                                              *self._cinematic_keys.meshes, *self._cinematic_markers.meshes)]

    def set_model(self, model: MapModel | None) -> None:
        heights = None if model is None else model.heights
        key = None if heights is None else (heights.shape, hash(np.ascontiguousarray(heights).tobytes()))
        if heights is None:
            self._object_geometry = None
        elif (self._object_geometry is None or self._object_geometry.heights is not heights
              or key != self._heights_key):   # a new array, or the same one edited in place
            from ..terrain import HeightfieldGeometry
            self._object_geometry = HeightfieldGeometry(heights)
        if key != self._heights_key:
            # Chunks stay: the next build re-uploads only those whose vertices changed.
            self._heights_key, self._normals = key, None
            self._blob_heights_changed = True
            self._terrain_dirty = True
        if model is not self._model:
            self._model = model
            self._terrain_dirty = self._boundary_dirty = True

    def set_document(self, document) -> None:
        if document is not self._document:
            self._document = document
            self._boundary_dirty = True

    def set_lighting(self, lighting: TerrainLighting | None) -> None:
        if lighting is not None and lighting is not self.lighting:
            self.lighting = lighting
            self._presets_for = None

    def set_terrain_overlay(self, passability: bool = False, wireframe: bool = False) -> None:
        state = bool(passability), bool(wireframe)
        if state != (self._passability, self._wireframe):
            self._passability, self._wireframe = state
            self._terrain_dirty = True
            self._presets_for = None  # fog follows the mode

    def set_obstacles(self, cells: frozenset | set[tuple[int, int]] | tuple, shields: dict | None = None) -> None:
        """Object-occupied cells (x, y) and base-shield ring cells {(x, y): bits}."""
        cells = frozenset(cells or ())
        shields = dict(shields or {})
        if cells != self._obstacles or shields != self._shields:
            self._obstacles, self._shields = cells, shields
            self._terrain_dirty = True

    def set_boundary_visible(self, visible: bool) -> None:
        self._boundary_visible = bool(visible)

    def set_brush(self, centre: tuple[float, ...] | None = None, radius: float | None = None) -> None:
        """The blob at the cursor's terrain point, or None to hide it."""
        self._brush = None if centre is None or not radius else (float(centre[0]), float(centre[1]), float(radius))

    def set_brush_outline(self, paths: list[np.ndarray] | tuple) -> None:
        self._outline = tuple(paths)
        self._brush = ("outline", tuple(path.tobytes() for path in paths)) if paths else None

    def set_modern_brush(
        self,
        centre: PointWorld | None,
        brush: Brush | None,
        mirror: MirrorOverlay | None,
    ) -> None:
        self._modern_brush = centre, brush, mirror

    def set_selection(self, boxes: list | tuple) -> None:
        """(centre, extents[, select box]) per selected object, in selection
        order; the select box is the type's Scale_Factor x Select_Box_Scale
        (0 when the type has none, see overlays.selection_size)."""
        self._selection = tuple((tuple(map(float, b[0])), tuple(map(float, b[1])), float(b[2]) if len(b) > 2 else 0.)
                                for b in boxes or ())

    def set_ranges(self, rings: list[tuple[tuple, float]] | tuple) -> None:
        """View > Show Object Ranges: (object position, radius) per ring in
        the editor's draw order, or () with the toggle off. The view passes
        the same tuple every frame until the model changes."""
        if isinstance(rings, tuple) and rings is self._ranges_source:
            return
        self._ranges_source = rings
        self._ranges = tuple((tuple(map(float, c)), float(r)) for c, r in rings or ())

    def set_texture_bytes(self, textures: dict) -> None:
        data = {key: value for key, value in dict(textures).items() if key in _TEXTURES}
        if data.keys() != self._texture_bytes.keys() or any(data[k] is not self._texture_bytes[k] for k in data):
            self._texture_bytes = data
            self._texture_dirty = True

    @property
    def effect_names(self) -> tuple[str, str, str]:
        return (overlays.PASSABILITY_EFFECT, OPAQUE_EFFECT, ALPHA_EFFECT)

    @property
    def failures(self) -> list:
        """Every current failure, reported on each sync until it clears."""
        out = list(self._terrain_failures) + list(self._boundary_failures)
        if self._ranges:
            out += self._ring_failures
        if self._brush is not None:
            out += self._blob_failures
            if self._blob is not None and BRUSH_TEXTURE_KEY in self._texture_failures:
                out.append(self._texture_failures[BRUSH_TEXTURE_KEY])
        if self._selection:
            out += self._selection_failures
            if self._selection_mesh is not None and HIGHLIGHT_TEXTURE_KEY in self._texture_failures:
                out.append(self._texture_failures[HIGHLIGHT_TEXTURE_KEY])
        return (out + self._object_failures + self._selection_gesture_failures
                + self._feature_screen.failures + [failure for part in self._gameplay_screen for failure in part.failures]
                + self._cinematic_paths.failures + self._cinematic_lines.failures
                + self._cinematic_keys.failures + self._cinematic_markers.failures
                + self._zone_failures + self._slope_failures
                + self._footprint_failures + [f for key in TINT_KEYS for f in self._tint_failures.get(key, ())]
                + self._drape_failures
                + self._generator_failures + self._line_failures
                + (self._grid_failures if self._grid_source is not None else [])
                + self._reference_failures + self._outside_dim_failures + self._ground_screen_failures
                + self._effect_failures(self._needed))

    # --- effects ------------------------------------------------------------

    def _effect(self, key: tuple[str, int]) -> int | None:
        """Overlay effect instances: (name, pass) -> renderer id, or None."""
        if key in self._effects:
            return self._effects[key]
        if key in self._failed_effects:
            return None
        name, pass_index = key
        effect = None
        try:
            effect = self.renderer.load_effect(self.effects.resolve(name).data)
            if pass_index >= 0:
                self.renderer.set_effect_pass(effect, pass_index)
            if name == overlays.PASSABILITY_EFFECT:
                for parameter, value in (("materialDiffuse", overlays.PASSABILITY_DIFFUSE),
                                         ("materialSpecular", overlays.PASSABILITY_SPECULAR)):
                    try:
                        self.renderer.set_vector(effect, parameter, value)
                    except UnknownParameterError:
                        pass  # a mod may drop the parameter; its default stays
        except Exception as exc:
            if effect is not None:
                self.renderer.release_effect(effect)
            if not _recoverable(exc):
                raise
            self._failed_effects[key] = f"{name}: {exc}"
            return None
        self._effects[key] = effect
        return effect

    def reload_effect(self, name: str) -> None:
        """Drop every instance of the effect; the next sync loads the new file."""
        for key in [k for k in self._effects if k[0] == name]:
            self.renderer.release_effect(self._effects.pop(key))
        for key in [k for k in self._failed_effects if k[0] == name]:
            del self._failed_effects[key]

    def _effect_failures(self, keys: list) -> list:
        return [f"Overlay effect unavailable: {self._failed_effects[k]}" for k in keys if k in self._failed_effects]

    # --- building -----------------------------------------------------------

    def _release_chunks(self) -> None:
        for mesh, _ in self._chunks.values():
            self.renderer.release_mesh(mesh)
        self._chunks = {}

    def _terrain_on(self) -> bool:
        model = self._model
        return ((self._passability or self._wireframe) and model is not None and model.heights is not None
                and min(model.heights.shape) >= 2)

    def _colours(self) -> np.ndarray:
        model = self._model
        mask = overlays.obstacle_mask(model.heights.shape, self._obstacles)
        if self._passability and model.passability is not None:
            return overlays.passability_colours(overlays.overlay_flags(
                model.passability, mask, overlays.shield_mask(model.heights.shape, self._shields)))
        return overlays.wireframe_colours(mask)

    def _build_terrain(self) -> None:
        if not self._terrain_on():
            self._release_chunks()
            self._terrain_failures, self._terrain_dirty = [], False
            return
        model = self._model
        failures = []
        if self._passability and model.passability is None:
            failures.append("Passability overlay: the map has no passability; drawing the wireframe colours")
        if self._normals is None:
            self._normals = editor_normals(model.heights)
        colours = self._colours()
        keys = overlays.chunk_keys(model.heights.shape)
        chunks = {}
        try:
            for key in keys:
                vertices = overlays.chunk_vertices(model.heights, self._normals, colours, *key)
                data = vertices.tobytes()
                old = self._chunks.get(key)
                if old is not None and old[1] == data:
                    chunks[key] = old
                    continue
                try:
                    mesh = self.renderer.set_prim_mesh(vertices, FVF_PRIM, WHOLE_CHUNK)
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    failures.append(f"Overlay chunk {key} not drawn: {exc}")
                    continue
                chunks[key] = (mesh, data)
        except Exception:
            for key, entry in chunks.items():
                if self._chunks.get(key) is not entry:
                    self.renderer.release_mesh(entry[0])
            raise
        for key, entry in self._chunks.items():
            if chunks.get(key) is not entry:
                self.renderer.release_mesh(entry[0])
        self._chunks = chunks
        self._terrain_failures, self._terrain_dirty = failures, False

    def _water(self) -> float:
        from .terrain_lighting import _read
        return float(_read(self._document, "terrain.water_table_height", None, 0.)) if self._document else 0.

    def _boundary_changed(self) -> bool:
        """After a settings change (a bounds or water edit, its Undo or Redo,
        Save, or another setting): whether the outline's inputs moved. Only
        real changes release and recreate its meshes."""
        self._boundary_revision = _bounds_revision(self._document)
        if self._boundary_inputs is None:
            return True
        try:
            return (overlays.map_bounds(self._document), self._water()) != self._boundary_inputs
        except Exception as exc:
            if not _recoverable(exc):
                raise
            return True   # the rebuild reports it

    def _build_boundary(self) -> None:
        for mesh, _ in self._boundary:
            self.renderer.release_mesh(mesh)
        self._boundary, failures = [], []
        model, document = self._model, self._document
        self._boundary_revision, self._boundary_inputs = _bounds_revision(document), None
        if model is not None and document is not None:
            try:
                kind = "space" if model.heights is None else "land"
                self._boundary_inputs = bounds, water = overlays.map_bounds(document), self._water()
                if self._overlay_style == "modern":
                    extent = bounds.get("extent") if bounds else None
                    lines = (
                        [overlays.space_rectangle(extent, overlays.EXTENT_COLOUR)]
                        if extent is not None
                        else []
                    )
                else:
                    lines = overlays.boundary_lines(kind, bounds, model.heights, water)
                for array in lines:
                    self._boundary.append((self.renderer.set_prim_mesh(array, FVF_LINE), len(array)))
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                failures.append(f"Map boundary not drawn: {exc}")
        self._boundary_failures, self._boundary_dirty = failures, False

    def _playable_bounds(self) -> WorldBounds | None:
        bounds = self._boundary_inputs[0] if self._boundary_inputs is not None else None
        return bounds.get("playable") if bounds else None

    def _sync_outside_dim(self) -> None:
        if self._overlay_style != "modern" or not self._outside_dim_visible:
            if self._outside_dim_key is not None:
                self._release_outside_dim()
            return
        heights: np.ndarray | None = self._heights()
        bounds: WorldBounds | None = self._playable_bounds()
        if heights is None or bounds is None or self._model.kind == "space":
            self._release_outside_dim()
            return
        key: tuple[object, ...] = (self._heights_key, bounds)
        if key == self._outside_dim_key:
            return
        self._release_outside_dim()
        lower, upper = (np.asarray(corner) for corner in ordered_bounds(bounds))
        extent: np.ndarray = upper - lower
        if (extent <= 0).any():
            self._outside_dim_key = key
            return
        try:
            texture: np.ndarray = np.zeros(
                (OUTSIDE_DIM_TEXTURE_SIDE, OUTSIDE_DIM_TEXTURE_SIDE, RGBA_CHANNELS),
                dtype=np.uint8,
            )
            texture[..., -1] = round(ALPHA_MAX * MODERN_STYLE.outside_dim_ratio)
            texture[OUTSIDE_DIM_CLEAR_TEXEL, OUTSIDE_DIM_CLEAR_TEXEL, -1] = 0
            self._outside_dim_texture = self.renderer.load_texture(
                reference_image.tga_bytes(texture)
            )
            self._upload_outside_dim_bands(heights, lower, extent)
        except RendererError as exc:
            self._release_outside_dim()
            if not _recoverable(exc):
                raise
            self._outside_dim_failures = [f"Outside-bounds dimming unavailable: {exc}"]
        self._outside_dim_key = key

    def _upload_outside_dim_bands(
        self, heights: np.ndarray, lower: np.ndarray, extent: np.ndarray
    ) -> None:
        # Point sampling the centre texel makes the tint stop at the playable edge.
        # Matching the terrain triangles without a height offset keeps the sky clear.
        for first, last in tint_drape.bands(heights.shape):
            vertices: np.ndarray = (
                tint_drape.drape(heights, (first, last), lift=0.0)
                .view(LINE_VERTEX)
                .reshape(-1)
            )
            vertices["uv"] = (
                (vertices["position"][:, :2] - lower) / extent + OUTSIDE_DIM_CLEAR_TEXEL
            ) / OUTSIDE_DIM_TEXTURE_SIDE
            indices: np.ndarray = tint_drape.triangles(
                (last - first + 1, heights.shape[1]), terrain_surface.D3D
            )
            mesh: int = self.renderer.set_prim_mesh(vertices, FVF_LINE, indices)
            self._outside_dim_meshes.append((mesh, len(indices) // TRIANGLE_VERTICES))

    def _release_outside_dim(self) -> None:
        for mesh, _count in self._outside_dim_meshes:
            self.renderer.release_mesh(mesh)
        self._outside_dim_meshes.clear()
        if self._outside_dim_texture is not None:
            self.renderer.release_texture(self._outside_dim_texture)
            self._outside_dim_texture = None
        self._outside_dim_key = None
        self._outside_dim_failures = []

    @property
    def outside_dim_draws(self) -> list[tuple[int, ...]]:
        effect: int | None = self._effects.get((ALPHA_EFFECT, -1))
        if effect is None or self._outside_dim_texture is None:
            return []
        return [
            (
                effect,
                mesh,
                0,
                count,
                -1,
                PRESET_TINT,
                PRESET_TINT_AFTER,
                self._outside_dim_texture,
                TOPOLOGY_TRIANGLES,
                -1,
            )
            for mesh, count in self._outside_dim_meshes
        ]

    def _release_textures(self) -> None:
        for texture in self._textures.values():
            self.renderer.release_texture(texture)
        self._textures, self._texture_failures = {}, {}

    def _sync_texture(self) -> None:
        has_overlays: bool = self._brush is not None or bool(
            self._selection or self._object_meshes or self._selection_gesture_meshes
        )
        if not self._texture_dirty or not has_overlays:
            return
        self._release_textures()
        for key, name in _TEXTURES.items():
            data = self._texture_bytes.get(key)
            try:
                if data is None:
                    raise ValueError("not loaded")
                self._textures[key] = self.renderer.load_texture(data)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                self._texture_failures[key] = f"Missing overlay texture {name} ({exc}); using white"
                self._textures[key] = self.renderer.load_texture(solid_texture(255, 255, 255))
        self._texture_dirty = False

    def _sync_blob(self) -> None:
        model = self._model
        key = None
        has_terrain_brush: bool = (
            self._brush is not None and model is not None and model.heights is not None
        )
        if has_terrain_brush and self._overlay_style == "legacy":
            key = self._brush
        # New heights rebuild the blob under an unchanged brush, and release it when the
        # brush went away: kept, an outline's lines mesh drew as a blob (brush_draws).
        if key == self._blob_key and not self._blob_heights_changed:
            return
        if self._blob is not None:
            self.renderer.release_mesh(self._blob[0])
        # The key is recorded only once the blob is settled, so a pending
        # device reset retries the upload on the next sync.
        self._blob, self._blob_key, self._blob_failures = None, None, []
        if key is not None and key[0] == "outline":
            points = np.concatenate([np.stack((path[:-1], path[1:]), axis=1).reshape(-1, 3)
                                     for path in self._outline])
            vertices = np.zeros(len(points), LINE_VERTEX)
            vertices["position"] = points
            vertices["colour"] = 0xFFFFFF00
            try:
                self._blob = (self.renderer.set_prim_mesh(vertices, FVF_LINE), len(points)//2)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                self._blob_failures = [f"Brush outline not drawn: {exc}"]
        elif key is not None:
            vertices, indices = overlays.brush_blob(model.heights, key[:2], key[2])
            if len(indices):
                try:
                    self._blob = (self.renderer.set_prim_mesh(vertices, FVF_LINE, indices), len(indices) // 3)
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    self._blob_failures = [f"Brush outline not drawn: {exc}"]
        self._blob_key, self._blob_heights_changed = key, False

    def _sync_selection(self) -> None:
        selection = self._selection if self._overlay_style == "legacy" else ()
        if selection == self._selection_key:
            return
        if self._selection_mesh is not None:
            self.renderer.release_mesh(self._selection_mesh)
        self._selection_mesh, self._selection_key, self._selection_failures = None, None, []
        if selection:
            quads = [overlays.selection_quad(*entry) for entry in selection]
            vertices = np.concatenate([q[0] for q in quads])
            indices = np.concatenate([q[1] + 4 * i for i, q in enumerate(quads)]).astype(np.uint32)
            try:
                self._selection_mesh = self.renderer.set_prim_mesh(vertices, FVF_LINE, indices)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                self._selection_failures = [f"Selection highlight not drawn: {exc}"]
        self._selection_key = selection

    def _sync_ground_screen(
        self,
        camera: EditorCamera | LookThroughCamera | TopDownCamera,
        width_px: int,
        height_px: int,
    ) -> None:
        centre, brush, mirror = self._modern_brush
        has_brush: bool = centre is not None and brush is not None
        bounds: WorldBounds | None = (
            self._playable_bounds() if self._boundary_visible else None
        )
        if self._overlay_style != "modern" or not (
            has_brush or self._selection or bounds is not None
        ):
            if self._ground_screen_key is not None:
                self._release_ground_screen()
                self._static_ground_screen = None
            return
        heights: np.ndarray | None = (
            self._model.heights if self._model is not None else None
        )
        _world, view, projection = camera.matrices(width_px, height_px)
        static_key: tuple[object, ...] = (
            self._selection,
            id(heights),
            width_px,
            height_px,
            self._object_ratio,
            view.tobytes(),
            projection.tobytes(),
            self._heights_key,
            bounds,
            self._boundary_inputs,
        )
        key: tuple[object, ...] = (*static_key, self._modern_brush)
        if key == self._ground_screen_key:
            return
        self._release_ground_screen()
        surface: terrain_surface.Surface = terrain_surface.D3D
        # Pointer motion rebuilds the brush, while the boundary and selection
        # only change with the camera, terrain or their own inputs.
        if (
            self._static_ground_screen is None
            or self._static_ground_screen[0] != static_key
        ):
            water_world: float | None = (
                self._boundary_inputs[1] if self._boundary_inputs is not None else None
            )
            boundary = boundary_shapes(bounds, heights, surface, water_world)
            rings = selection_shapes(self._selection, heights, surface)
            static_rows: np.ndarray = ground_screen_triangles(
                (*boundary, *rings),
                view,
                projection,
                width_px,
                height_px,
                self._object_ratio,
            )
            self._static_ground_screen = static_key, static_rows
        brush_shapes = brush_overlay_shapes(centre, brush, mirror, heights, surface)
        brush_rows: np.ndarray = ground_screen_triangles(
            brush_shapes, view, projection, width_px, height_px, self._object_ratio
        )
        rows: np.ndarray = np.concatenate((self._static_ground_screen[1], brush_rows))
        if len(rows):
            mesh_rows: np.ndarray = rows.view(LINE_VERTEX).reshape(-1)
            try:
                mesh: int = self.renderer.set_prim_mesh(mesh_rows, FVF_LINE)
                self._ground_screen_mesh = mesh, len(rows) // TRIANGLE_VERTICES
            except RendererError as exc:
                if not _recoverable(exc):
                    raise
                self._ground_screen_failures = [f"Ground guides unavailable: {exc}"]
        self._ground_screen_key = key

    def _release_ground_screen(self) -> None:
        if self._ground_screen_mesh is not None:
            self.renderer.release_mesh(self._ground_screen_mesh[0])
        self._ground_screen_mesh = None
        self._ground_screen_key = None
        self._ground_screen_failures = []

    @property
    def ground_screen_draws(self) -> list[tuple[int, ...]]:
        effect: int | None = self._effects.get((ALPHA_EFFECT, -1))
        if self._ground_screen_mesh is None or effect is None:
            return []
        assert self._object_white is not None, (
            "Modern ground guides require a white texture"
        )
        mesh, count = self._ground_screen_mesh
        return [
            (
                effect,
                mesh,
                0,
                count,
                -1,
                PRESET_SELECTION,
                PRESET_SHAPE_XRAY_AFTER,
                self._object_white,
                TOPOLOGY_SCREEN,
                -1,
            )
        ]

    def _sync_presets(self) -> None:
        if self._presets_for is self.lighting:
            return
        lighting = self.lighting
        # Wireframe wins: with both overlays on, every chunk draws unfogged in
        # passability colours (OBSERVED trace_c_passwire, pass51).
        fog = self._passability and not self._wireframe
        self.renderer.set_state_preset(PRESET_PASS_SOLID, overlays.passability_states(lighting, fog=fog))
        self.renderer.set_state_preset(PRESET_PASS_WIRE, overlays.passability_states(lighting, wire=True, fog=fog))
        before, after = overlays.boundary_states(lighting)
        self.renderer.set_state_preset(PRESET_BOUNDARY, before)
        self.renderer.set_state_preset(PRESET_BOUNDARY_AFTER, after)
        before, after = overlays.blob_states(lighting)
        # The blob is a prim: it draws with the depth-biased projection (pass48).
        self.renderer.set_state_preset(PRESET_BLOB, before + [PRIM_PROJECTION_STATE])
        self.renderer.set_state_preset(PRESET_BLOB_AFTER, after)
        self.renderer.set_state_preset(PRESET_SELECTION, overlays.blob_states(lighting, selection=True)[0])
        self.renderer.set_state_preset(PRESET_SHAPE_XRAY_AFTER, overlays.shape_xray_states(lighting))
        self.renderer.set_state_preset(PRESET_REFERENCE, overlays.reference_states(lighting))
        before, after = overlays.tint_states(lighting)
        self.renderer.set_state_preset(PRESET_TINT, before)
        self.renderer.set_state_preset(PRESET_TINT_AFTER, after)
        self._presets_for = lighting

    def _sync_rings(self) -> None:
        model = self._model
        heights = None if model is None else model.heights
        key = self._ranges if self._overlay_style == "legacy" and self._ranges and model is not None else None
        # The model and document by identity, not value: the water level is a
        # document read (milliseconds), and an edit replaces the model.
        built = self._rings_for
        same_inputs = built is None if key is None else (
            built is not None and built[0] is model and built[1] is self._document)
        if key == self._rings_key and same_inputs:
            return
        if self._rings is not None:
            self.renderer.release_mesh(self._rings[0])
        # As the blob: the key is recorded once settled, so a pending reset retries.
        self._rings, self._rings_key, self._ring_failures = None, None, []
        self._rings_for = None
        if key is not None:
            water = self._water() if heights is not None else 0.
            vertices = overlays.range_rings(self._ranges, heights, water)
            if len(vertices):
                try:
                    self._rings = (self.renderer.set_prim_mesh(vertices, FVF_LINE), len(vertices))
                except Exception as exc:
                    if not _recoverable(exc):
                        raise
                    self._ring_failures = [f"Object ranges not drawn: {exc}"]
        self._rings_key = key
        self._rings_for = (model, self._document) if key is not None else None

    def sync(self, camera: EditorCamera, width: int, height: int) -> None:
        self._sync_presets()
        if self._terrain_dirty:
            self._build_terrain()
        if not self._boundary_dirty and not _same_revision(self._boundary_revision, self._document):
            self._boundary_dirty = self._boundary_changed()
        if self._boundary_dirty:
            self._build_boundary()
        self._sync_outside_dim()
        self._sync_rings()
        self._sync_blob()
        self._sync_selection()
        self._sync_ground_screen(camera, width, height)
        self._sync_object_overlays(camera, width, height)
        self._sync_slope()
        self._sync_footprints()
        self._sync_tints()
        self._sync_drape()
        self._sync_zone_tint()
        self._sync_shape_surface()
        self._sync_generator_surface()
        self._sync_feature_lines()
        self._sync_grid()
        self._sync_compass(camera, width, height)
        self._sync_reference()
        features = (bool(self._feature_meshes or self._marker_meshes) or self._zone_tint is not None
                    or self._grid is not None or self._compass is not None or self._reference is not None
                    or self._shape_surface is not None or self._generator is not None
                    or self._slope is not None or self._footprints is not None
                    or any(part is not None for part in self._tints.values()))
        needs_alpha: bool = bool(self._object_meshes or self._selection_gesture_meshes
                                 or self._feature_screen.meshes or any(part.meshes for part in self._gameplay_screen)
                                 or self._cinematic_paths.meshes or self._cinematic_lines.meshes
                                 or self._cinematic_keys.meshes
                                 or self._cinematic_markers.meshes
                                 or features or self._ground_screen_mesh is not None)
        if needs_alpha and self._object_white is None:
            self._object_white = self.renderer.load_texture(solid_texture(255, 255, 255))
        self._sync_texture()
        needed = []
        if self._chunks and self._terrain_on():
            needed += [(overlays.PASSABILITY_EFFECT, 0), (overlays.PASSABILITY_EFFECT, 1)]
        if self._boundary or self._rings is not None or (self._brush and self._brush[0] == "outline"):
            needed.append((OPAQUE_EFFECT, -1))
        if (
            self._blob is not None
            or self._selection_mesh is not None
            or needs_alpha
            or self._outside_dim_meshes
        ):
            needed.append((ALPHA_EFFECT, -1))
        for key in needed:
            self._effect(key)
        self._needed = needed
        if (self._chunks or self._boundary or self._rings or self._blob or self._selection_mesh
                or needs_alpha or self._outside_dim_meshes):
            world, view, projection = camera.matrices(width, height)
            # The same per-frame inputs PrimScene sets (pass41 D4).
            self.renderer.set_fixed_function(world, view, projection, prim_lights(self.lighting), d3d_material())
            if self._blob is not None:
                self.renderer.set_texture_transform(PRIM_PROJECTION, prim_projection(camera, width, height))

    # --- draws --------------------------------------------------------------

    @property
    def replaces_terrain(self) -> bool:
        return bool(self.terrain_draws)

    @property
    def terrain_draws(self) -> list:
        if not self._chunks or not self._terrain_on():
            return []
        solid = self._effects.get((overlays.PASSABILITY_EFFECT, 0))
        wire = self._effects.get((overlays.PASSABILITY_EFFECT, 1))
        if solid is None or wire is None:
            return []
        chunks = [self._chunks[key][0] for key in sorted(self._chunks, key=lambda k: (k[1], k[0]))]
        count = WHOLE_CHUNK.size // 3
        return ([(solid, mesh, 0, count, -1, PRESET_PASS_SOLID, -1, -1, TOPOLOGY_TRIANGLES, -1) for mesh in chunks]
                + [(wire, mesh, 0, count, -1, PRESET_PASS_WIRE, -1, -1, TOPOLOGY_TRIANGLES, -1) for mesh in chunks])

    @property
    def brush_draws(self) -> list:
        # The key the blob was built for, not the brush set since: its mesh is lines or triangles.
        if self._blob_key is not None and self._blob_key[0] == "outline":
            effect = self._effects.get((OPAQUE_EFFECT, -1)) if self._blob is not None else None
            if effect is None:
                return []
            mesh, count = self._blob
            return [(effect, mesh, 0, count, -1, PRESET_BOUNDARY, PRESET_BOUNDARY_AFTER, -1, TOPOLOGY_LINES, -1)]
        effect = self._effects.get((ALPHA_EFFECT, -1)) if self._blob is not None else None
        texture = self._textures.get(BRUSH_TEXTURE_KEY)
        if effect is None or texture is None:
            return []
        mesh, count = self._blob
        return [(effect, mesh, 0, count, -1, PRESET_BLOB, PRESET_BLOB_AFTER, texture, TOPOLOGY_TRIANGLES, -1)]

    @property
    def selection_draws(self) -> list:
        """Each highlight twice in a row (OBSERVED trace_o_select4)."""
        effect = self._effects.get((ALPHA_EFFECT, -1)) if self._selection_mesh is not None else None
        texture = self._textures.get(HIGHLIGHT_TEXTURE_KEY)
        if effect is None or texture is None:
            return []
        draw = [(effect, self._selection_mesh, 6 * i, 2, -1, PRESET_SELECTION, PRESET_BLOB_AFTER, texture,
                 TOPOLOGY_TRIANGLES, -1) for i in range(len(self._selection_key))]
        return [d for d in draw for _ in range(2)]

    @property
    def boundary_draws(self) -> list:
        """The boundary lines, then the range rings in one draw with the same
        states (OBSERVED trace_c_ranges2); FUN_140074b00 skips both, with the
        ruler, in the Tracks tool (doc+0x180 == 10, DECOMPILED)."""
        if not self._boundary_visible:
            return []
        meshes = list(self._boundary) + ([self._rings] if self._rings is not None else [])
        effect = self._effects.get((OPAQUE_EFFECT, -1)) if meshes else None
        if effect is None:
            return []
        return [(effect, mesh, 0, count // 2, -1, PRESET_BOUNDARY, PRESET_BOUNDARY_AFTER, -1, TOPOLOGY_LINES, -1)
                for mesh, count in meshes]

    def clear(self) -> None:
        self._release_outside_dim()
        self._release_ground_screen()
        self._static_ground_screen = None
        if self._object_white is not None:
            self.renderer.release_texture(self._object_white)
            self._object_white = None
        for mesh, _, _ in (*self._object_meshes, *self._feature_screen.meshes,
                           *(mesh for part in self._gameplay_screen for mesh in part.meshes),
                           *self._selection_gesture_meshes,
                           *self._cinematic_paths.meshes, *self._cinematic_lines.meshes,
                           *self._cinematic_keys.meshes, *self._cinematic_markers.meshes):
            self.renderer.release_mesh(mesh)
        self._feature_screen = _ScreenPart()
        self._gameplay_screen = tuple(_ScreenPart() for _ in EMPTY_GAMEPLAY_GUIDES)
        self._cinematic_paths = _ScreenPart()
        self._cinematic_lines = _ScreenPart()
        self._cinematic_keys = _ScreenPart()
        self._cinematic_markers = _ScreenPart()
        self._object_meshes, self._object_key = [], None
        self._selection_gesture_meshes, self._selection_gesture_key = [], None
        self._selection_gesture_failures = []
        for mesh, _ in (*self._feature_meshes, *self._marker_meshes): self.renderer.release_mesh(mesh)
        self._feature_meshes, self._feature_key = [], None
        self._marker_meshes, self._marker_key = [], None
        if self._zone_tint is not None:
            self.renderer.release_mesh(self._zone_tint[0])
        self._zone_tint = self._zone_key = None
        for part in (self._slope, self._footprints, *self._tints.values()):
            if part is not None:
                self.renderer.release_texture(part[0])
        self._slope = self._slope_for = self._footprints = self._footprints_for = None
        self._tints, self._tints_for = {}, {}
        for band in () if self._drape is None else self._drape[2]:
            self.renderer.release_mesh(band[0])
        self._drape, self._drape_failures, self._drape_failed_for = None, [], None
        if self._shape_surface is not None:
            self.renderer.release_mesh(self._shape_surface[0])
        self._shape_surface = self._shape_surface_for = None
        if self._generator is not None:
            self.renderer.release_mesh(self._generator[0])
        self._generator = self._generator_for = None
        for part in (self._grid, self._compass):
            if part is not None:
                self.renderer.release_mesh(part[0])
        self._grid = self._grid_for = self._compass = self._compass_for = None
        self._release_reference()
        self._reference_for = None
        self._release_chunks()
        for mesh, _ in self._boundary:
            self.renderer.release_mesh(mesh)
        for entry in (self._blob, self._rings,
                      (self._selection_mesh,) if self._selection_mesh is not None else None):
            if entry is not None:
                self.renderer.release_mesh(entry[0])
        self._release_textures()
        for effect in self._effects.values():
            self.renderer.release_effect(effect)
        self._effects, self._failed_effects = {}, {}
        self._boundary, self._blob, self._selection_mesh, self._rings = [], None, None, None
        self._terrain_dirty = self._boundary_dirty = self._texture_dirty = True
        self._blob_key = self._selection_key = self._presets_for = self._rings_key = self._rings_for = None
        self._needed = []
