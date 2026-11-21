"""Erosion's and auto-paint's snapshot, inputs and jobs (Phase 8 X10, M10
Decision 4), Qt-free.

The GUI thread takes a read-only ``Snapshot`` of the map; the worker reads
only that. ``editable_mask`` is the one owner of which vertices a generator
may change: the scope polygon, the family's mask and the protect regions.
Each job returns a whole preview (the planes Apply commits, the 2D tint and
the 3D mesh, built on the worker) or raises: there is no partial result, and
a cancelled job builds no preview."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import erosion, masking, paint_rules, raster, shaping, slope_rule, symmetry_check, tint_drape
from .d3d import overlays
from .progress import Cancelled, Progress
from .scatter import Filters

if TYPE_CHECKING:
    from .document import MapDocument

CUT_RGB = (220, 60, 40)         # erosion lowered the vertex
FILL_RGB = (40, 110, 230)       # erosion raised it
PREVIEW_VERTICES = 65_536       # the erosion surface's sample budget


@dataclass(frozen=True, eq=False)
class Snapshot:
    """The map planes a job reads, copied on the GUI thread and read-only."""
    heights: np.ndarray                 # int16
    layers: np.ndarray | None           # uint8
    passability: np.ndarray | None      # uint16
    zones: tuple | None                 # the document's tuple
    height_scale: float
    protected: np.ndarray | None        # bool
    layer_names: tuple
    locked_slots: frozenset


def _frozen(plane):
    if plane is None:
        return None
    copy = np.array(plane, copy=True)
    copy.flags.writeable = False
    return copy


def take_snapshot(document, locked_slots) -> Snapshot:
    """Copy ``document``'s planes (each copy read-only) for a worker."""
    return Snapshot(_frozen(document.heights), _frozen(document.layers), _frozen(document.passability),
                    document.zones, float(document.height_scale), _frozen(document.protected),
                    tuple(document.layer_names or ()), frozenset(locked_slots))


@dataclass(frozen=True)
class JobInputs:
    """Exactly what a job reads besides the snapshot: a preview is current
    while these equal the controller's current inputs."""
    kind: str                           # "erosion" or "autopaint"
    document: weakref.ref               # a later map at the same address never matches
    revision: int
    scope: str
    polygon: tuple | None               # the scope polygon's corners, None for the whole map
    filters: object                     # the family's scatter.Filters
    params: object                      # ErosionParams, or (rules, seed) for auto-paint


def make_job_inputs(document: MapDocument, kind: str, scope: str,
                    polygon: tuple[tuple[float, float], ...] | None,
                    filters: Filters, params: object) -> JobInputs:
    return JobInputs(kind, weakref.ref(document), document.revision, scope, polygon, filters, params)


def editable_mask(snapshot: Snapshot, polygon, filters) -> np.ndarray:
    """bool per vertex: inside ``polygon`` (even-odd; every vertex without
    one, none under three distinct corners), passing the family's mask, and
    not protected."""
    rows, cols = (slice(0, n) for n in snapshot.heights.shape)
    if polygon is None:
        mask = np.ones(snapshot.heights.shape, dtype=bool)
    else:
        points = shaping._distinct(polygon)
        if len(set(points)) < 3:
            return np.zeros(snapshot.heights.shape, dtype=bool)
        x, y = shaping._grid(rows, cols)
        mask = np.array(shaping.inside_polygon(points, x, y), dtype=bool)
    mask &= masking.window_mask(snapshot, rows, cols, filters)
    if snapshot.protected is not None:
        mask &= ~snapshot.protected
    return mask


@dataclass(frozen=True, eq=False)
class ErosionPreview:
    inputs: JobInputs
    heights: np.ndarray                 # int16, the whole grid
    passability: np.ndarray | None      # uint16, or None when not updated
    changed: int
    clamps: int
    lowest: float                       # the largest cut (world units, <= 0)
    highest: float                      # the largest fill (world units, >= 0)
    rgba: np.ndarray                    # the 2D tint
    surface: shaping.PredictedSurface
    vertices: np.ndarray
    indices: np.ndarray
    summary: str


@dataclass(frozen=True, eq=False)
class PaintPreview:
    inputs: JobInputs
    layers: np.ndarray                  # uint8, the whole grid
    changed: int
    counts: tuple
    rgba: np.ndarray
    tint: tint_drape.BlockTint          # the 3D tint, as symmetry_check.symmetry_tint builds it
    summary: str


def _read_only(*planes):
    """A preview's planes are what Apply commits: nothing writes them after
    the job (an in-place write would change the commit behind its summary)."""
    for plane in planes:
        if plane is not None:
            plane.flags.writeable = False


def _grown(mask):
    """``mask`` dilated by one vertex (the 8-neighbourhood: their normals change)."""
    padded = np.pad(mask, 1)
    n, m = mask.shape
    out = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            out |= padded[dy:dy + n, dx:dx + m]
    return out


def _surface_colour(rgb):
    return overlays.argb(tuple(v / 255 for v in rgb), overlays.SHAPE_SURFACE_ALPHA)


def erosion_job(snapshot: Snapshot, inputs: JobInputs, progress: Progress) -> ErosionPreview:
    """Run ``inputs.params``' pass over the editable vertices and return the
    whole preview, or raise (``Cancelled`` when cancelled)."""
    params = inputs.params
    old = snapshot.heights
    scale = snapshot.height_scale
    editable = editable_mask(snapshot, inputs.polygon, inputs.filters)
    world = old.astype(np.float64) * scale
    if params.kind == erosion.THERMAL:
        new_world = erosion.thermal(world, editable, params.talus, params.iterations, progress)
    else:
        new_world = erosion.hydraulic(world, editable, params.rain, params.solubility, params.iterations, progress)
    quantised, clamps = erosion.to_heights(new_world, scale)
    heights = np.where(new_world != world, quantised, old).astype(np.int16)
    delta = heights.astype(np.int32) - old
    differ = delta != 0
    passability = None
    if params.update_passability and snapshot.passability is not None:
        touched = _grown(differ) & editable
        passability = np.where(touched, slope_rule.reset_slope_codes(snapshot.passability, heights),
                               snapshot.passability).astype(np.uint16)
    rgba = np.zeros(old.shape + (4,), np.uint8)
    rgba[delta < 0] = (*CUT_RGB, 255)
    rgba[delta > 0] = (*FILL_RGB, 255)
    whole = shaping.Window(slice(0, old.shape[0]), slice(0, old.shape[1]), differ.astype(np.float32),
                           np.zeros(old.shape, np.float64))
    surface = shaping.predicted_surface(whole, heights, scale, max_vertices=PREVIEW_VERTICES)
    iy = np.rint(surface.y / shaping.CELL).astype(np.int64)
    ix = np.rint(surface.x / shaping.CELL).astype(np.int64)
    sign = np.sign(delta[np.ix_(iy, ix)])
    colours = np.full(sign.shape, overlays.SHAPE_SURFACE_COLOUR, np.uint32)
    colours[sign < 0] = _surface_colour(CUT_RGB)
    colours[sign > 0] = _surface_colour(FILL_RGB)
    vertices, indices = overlays.shape_surface_mesh(surface, argb=colours)
    changed = int(np.count_nonzero(differ))
    lowest = float(min(delta.min(), 0) * scale)
    highest = float(max(delta.max(), 0) * scale)
    if changed:
        # Cut and fill as magnitudes ("cut up to 12.3"): a signed cut would read as a double negative.
        summary = (f"Erosion preview: {changed:,} vertices change (cut up to {abs(lowest):.1f}, "
                   f"fill up to {highest:.1f} world units)")
        if clamps:
            summary += f"; {clamps:,} vertices clamped at the height limits"
    else:
        summary = ("Erosion changes nothing here (the scope, the mask and the protect regions keep every "
                   "vertex, or the terrain is already stable)")
    if progress.cancelled():
        raise Cancelled()
    _read_only(heights, passability)
    return ErosionPreview(inputs, heights, passability, changed, clamps, lowest, highest, rgba, surface,
                          vertices, indices, summary)


def paint_job(snapshot: Snapshot, inputs: JobInputs, progress: Progress) -> PaintPreview:
    """Run the rules (``inputs.params`` is ``(rules, seed)``) through
    ``paint_rules.plan`` over the editable vertices and return the whole
    preview, or raise (``RuleRefusal`` for a rule the map cannot paint,
    ``Cancelled`` when cancelled)."""
    rules, seed = inputs.params
    if snapshot.layers is None:
        raise ValueError("This map has no texture layers")
    heights = snapshot.heights
    world = heights.astype(np.float64) * snapshot.height_scale
    editable = editable_mask(snapshot, inputs.polygon, inputs.filters)
    slots = paint_rules.resolve(rules, snapshot.layer_names, snapshot.locked_slots)
    layers, counts = paint_rules.plan(world, slope_rule.slope_plane(heights), snapshot.passability, snapshot.layers,
                                      rules, slots, paint_rules.slots_by_name(snapshot.layer_names),
                                      snapshot.locked_slots, seed, editable, progress)
    layers = layers.astype(np.uint8)
    differ = layers != snapshot.layers
    rgba = np.zeros(heights.shape + (4,), np.uint8)
    rgba[differ] = raster.slot_palette()[layers[differ]]
    tint = symmetry_check.symmetry_tint(rgba)
    changed = int(np.count_nonzero(differ))
    if changed:
        per_rule = ", ".join(f"rule {i}: {count:,}" for i, count in enumerate(counts, 1))
        summary = f"Auto-paint preview: {changed:,} vertices change texture; {per_rule}"
    else:
        summary = "Auto-paint changes nothing here"
    if progress.cancelled():
        raise Cancelled()
    _read_only(layers)
    return PaintPreview(inputs, layers, changed, tuple(counts), rgba, tint, summary)


def preview_mismatch(kind: str, preview: object, doc: MapDocument) -> str:
    """Why ``preview``'s arrays cannot be shown or committed on ``doc``
    ("" when each has the map's shape and dtype)."""
    if kind == "erosion":
        if not isinstance(preview, ErosionPreview):
            return "the job returned no erosion preview"
        planes: list[tuple[str, np.ndarray, np.ndarray | None, type[np.generic]]] = [
            ("heights", preview.heights, doc.heights, np.int16)]
        if preview.passability is not None:
            planes.append(("passability", preview.passability, doc.passability, np.uint16))
    else:
        if not isinstance(preview, PaintPreview):
            return "the job returned no auto-paint preview"
        planes = [("layers", preview.layers, doc.layers, np.uint8)]
    for name, value, current, dtype in planes:
        if current is None:
            return f"the map has no {name}"
        if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != current.shape:
            got: str = (f"{value.dtype} {value.shape}" if isinstance(value, np.ndarray) else type(value).__name__)
            return f"the {name} do not match the map ({got}, expected {np.dtype(dtype)} {current.shape})"
    return ""



def apply_preview(document: MapDocument, preview: ErosionPreview | PaintPreview, *, label: str) -> int:
    """Commit the exact preview planes; the caller owns any outer transaction."""
    kind: str = "erosion" if isinstance(preview, ErosionPreview) else "autopaint"
    reason: str = preview_mismatch(kind, preview, document)
    if reason:
        raise ValueError(reason)
    rows: slice = slice(0, document.heights.shape[0])
    cols: slice = slice(0, document.heights.shape[1])
    if isinstance(preview, ErosionPreview):
        return document.apply_shape(rows, cols, preview.heights, label=label,
                                    passability=preview.passability, offsets=document.ground_offsets(),
                                    clamps=preview.clamps)
    return document._apply_plane("layers", rows, cols, preview.layers, label=label)
