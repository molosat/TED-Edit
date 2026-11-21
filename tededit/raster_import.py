"""Image imports and exports for the terrain planes (Phase 8 X7), Qt-free.

- Height maps: the file's own sample range ``[low, high]`` maps linearly to
  the typed Min and Max in world units, then encodes as
  ``rint(world / height_scale)``; a value that is not finite or falls
  outside int16 refuses the import (nothing is clamped).
- Height export: the raw heights stretched from their own range to
  0-65535, with the Min and Max (``MapDocument.height_range``) that restore
  them on import.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import grey_images, masking, shaping

if TYPE_CHECKING:
    from .document import MapDocument
    from .scatter import Filters
from .grey_images import GreyImage, ImageRefused

HEIGHT_LABEL = "Import height map"
TARGETS = ("Whole map", "Plateau polygon")
NO_POLYGON = "Draw a Plateau with at least three corners first"
TOO_SMALL = "The polygon is too small for an image: it must span at least 2 vertices each way"
DOES_NOT_FIT = "The mapped heights do not fit this map's range: lower Max or raise Min"
INT16 = (-32768, 32767)


@dataclass(frozen=True)
class HeightImportOptions:
    hmin: float
    hmax: float
    target: str = "Whole map"
    r16_width: int = 0


@dataclass(frozen=True)
class HeightImportInfo:
    """What the options dialog shows about a read file and the map."""
    name: str
    kind: str              # "png" or "r16"
    width: int             # 0 for an R16 whose shape needs a typed width
    height: int
    bits: int
    low: int
    high: int
    count: int
    map_min: float
    map_max: float
    polygon: tuple | None


@dataclass(frozen=True, eq=False)
class HeightPlan:
    """The int16 heights for the window ``rows`` × ``cols`` (grid order),
    written where ``inside``; ``low`` and ``high`` are the file's range."""
    rows: slice
    cols: slice
    values: np.ndarray
    inside: np.ndarray
    low: int
    high: int


def sample_range(values) -> tuple[int, int]:
    values = np.asarray(values)
    return int(values.min()), int(values.max())


def map_samples(samples, low, high, hmin, hmax) -> np.ndarray:
    """``hmin + (s - low) / (high - low) * (hmax - hmin)`` as float64 (in the
    units of ``hmin`` and ``hmax``); a constant image maps to ``hmin``."""
    samples = np.asarray(samples, dtype=np.float64)
    if high == low:
        return np.full(samples.shape, float(hmin))
    return float(hmin) + (samples - float(low)) / (float(high) - float(low)) * (float(hmax) - float(hmin))


def _usable_scale(scale) -> float:
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ImageRefused("This map's height scale is not usable")
    return scale


def _raw_int16(raw) -> np.ndarray:
    """``rint(raw)`` as int16, refused (never clamped) when a value is not
    finite or falls outside int16."""
    with np.errstate(invalid="ignore", over="ignore"):
        raw = np.rint(np.asarray(raw, dtype=np.float64))
    if not np.all(np.isfinite(raw)) or raw.min() < INT16[0] or raw.max() > INT16[1]:
        raise ImageRefused(DOES_NOT_FIT)
    return raw.astype(np.int16)


def encode_heights(world, scale) -> np.ndarray:
    """``rint(world / scale)`` as int16, refused (never clamped) when a value
    is not finite or falls outside int16."""
    scale = _usable_scale(scale)
    with np.errstate(invalid="ignore", over="ignore"):
        return _raw_int16(np.asarray(world, dtype=np.float64) / scale)


def raw_endpoint(value, scale) -> float:
    """A Min or Max in raw height units. Min and Max are binary32 world
    heights (as ``MapDocument.height_range`` and the export report them):
    one that is exactly a raw height's binary32 world value names that raw
    height, so an exported range restores the raw heights exactly; any
    other value is ``value / scale``. Refused when it is not finite."""
    scale32 = np.float32(_usable_scale(scale))
    with np.errstate(over="ignore", invalid="ignore"):
        world = np.float32(value)
    if not np.isfinite(world):
        raise ImageRefused("Min and Max must be finite numbers")
    raw = float(np.rint(np.float64(world) / np.float64(scale32)))
    if INT16[0] <= raw <= INT16[1] and np.float32(np.float32(raw) * scale32) == world:
        return raw
    return float(world) / float(scale32)


def height_plan(image: GreyImage, shape, *, hmin, hmax, scale, polygon=None) -> HeightPlan:
    """The heights ``image`` gives on a grid of ``shape`` (rows, cols): the
    whole map, or stretched over ``polygon``'s vertex box and written inside
    it (even-odd)."""
    rlo, rhi = raw_endpoint(hmin, scale), raw_endpoint(hmax, scale)
    rows_n, cols_n = shape
    if polygon is None:
        rows, cols = slice(0, rows_n), slice(0, cols_n)
        inside = np.ones((rows_n, cols_n), dtype=bool)
    else:
        window = shaping.polygon_window(polygon, shape)
        if window is None:
            raise ImageRefused(TOO_SMALL)
        rows, cols = window.rows, window.cols
        inside = window.weight > 0
    low, high = sample_range(image.values)
    samples = grey_images.resample(image.values, *inside.shape)[::-1]
    values = _raw_int16(map_samples(samples, low, high, rlo, rhi))     # mapped in raw units
    return HeightPlan(rows, cols, values, inside, low, high)


def export_samples(heights, scale) -> tuple[np.ndarray, float, float]:
    """(uint16 samples top first, Min, Max): the raw heights stretched from
    their own range to 0-65535 (a flat map gives zeros); Min and Max are the
    world heights that restore them, as ``MapDocument.height_range`` reads."""
    raw = np.asarray(heights)
    rmin, rmax = sample_range(raw)
    if rmax == rmin:
        samples = np.zeros(raw.shape, dtype=np.uint16)
    else:
        stretched = np.rint((raw.astype(np.float64) - rmin) * 65535.0 / (rmax - rmin))
        samples = stretched.astype(np.uint16)
    f32 = np.float32(scale)
    low = float(np.float32(np.float32(rmin) * f32))
    high = float(np.float32(np.float32(rmax) * f32))
    return np.ascontiguousarray(samples[::-1]), low, high


def world_bounds(scale) -> tuple[float, float]:
    """The world heights of raw -32768 and 32767 as the export reports them
    (binary32 products): the range a Min or Max can take."""
    f32 = np.float32(scale)
    return (float(np.float32(np.float32(INT16[0]) * f32)), float(np.float32(np.float32(INT16[1]) * f32)))


def world_text(value) -> str:
    """A world height as the shortest text that reads back as the same
    binary32 value (the status Min and Max are typed back on import)."""
    return np.format_float_positional(np.float32(value), trim="-")


# -- masks --------------------------------------------------------------------

TEXTURE_MASK_LABEL = "Import texture mask"
PASSABILITY_MASK_LABEL = "Import passability mask"
MASK_PLANES = {"texture": ("layers", TEXTURE_MASK_LABEL), "passability": ("passability", PASSABILITY_MASK_LABEL)}


@dataclass(frozen=True)
class MaskImportOptions:
    plane: str             # "texture" or "passability"
    value: int             # the slot or the code
    threshold: float = 50.0


def mask_plan(image: GreyImage, shape, threshold) -> np.ndarray:
    """The vertices (grid order) where ``image``, stretched over the whole
    map, reaches ``threshold`` percent of its maximum."""
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 100.0:
        raise ImageRefused("The threshold must be from 0 to 100 percent")
    samples = grey_images.resample(image.values, *shape)[::-1]
    return np.ascontiguousarray(samples >= threshold / 100.0 * image.maximum)


# -- the brush image ------------------------------------------------------------

TIP_MAX_SIDE = 256


def tip_from(image: GreyImage, max_side=TIP_MAX_SIDE):
    """The brush image (``brushes.BrushTip``): the image area-averaged down to
    at most ``max_side`` per side and divided by its bit depth's maximum, so
    white is 1 and black 0 (decoded and normalised off the GUI thread)."""
    from .brushes import BrushTip
    values = grey_images.area_downscale(image.values, max_side) / np.float32(image.maximum)
    return BrushTip(np.ascontiguousarray(np.clip(values, 0.0, 1.0), dtype=np.float32), image.name)


def height_write(document: MapDocument, plan: HeightPlan, filters: Filters | None) -> tuple[np.ndarray, int]:
    """Prepare the import under the height mask; document writes keep protection.

    Counting before the commit preserves the editor's no-change refusal.
    """
    window: shaping.Window = shaping.Window(plan.rows, plan.cols, plan.inside.astype(np.float32),
                                            np.zeros(plan.inside.shape))
    weight: np.ndarray = masking.apply_to_window(document, window, filters).weight
    old: np.ndarray = document.heights[plan.rows, plan.cols]
    values: np.ndarray = np.where(weight > 0, plan.values, old).astype(np.int16)
    return values, int(np.count_nonzero(values != old))
