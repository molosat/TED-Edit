"""Per-region comparison of a step's still with its baseline, and grouping of identical changes.

Owns the region names, the tolerances from the M0 spikes (docs/testing/journeys-spikes.md,
"Recipe, regions and tolerances") and the difference signature. The per-pixel test is
tededit.tools.golden's ``compare``. It does not compute region rectangles (the runner
measures them from the widgets at each still) and does not write reports.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRect
from PySide6.QtGui import QImage

from tededit.tools.golden import compare, rgba_pixels

# Modern's regions; a still is compared region by region so a change is reported where it is.
REGION_NAMES: tuple[str, ...] = (
    "menu_bar",
    "context_bar",
    "left_rail",
    "viewport",
    "right_panel",
    "bottom_panel",
    "status",
)
# A pixel differs when any channel (alpha included) moves by more than this.
CHANNEL_TOLERANCE = 8
# Tighter than golden's 0.005: one changed word is about 0.4% of the 26 px menu bar.
MAX_CHANGED_FRACTION = 0.0005
# Side of the square blocks a difference mask is reduced to before hashing.
SIGNATURE_BLOCK_PX = 8
# A region whose whole still changed size compares as entirely changed.
WHOLE_REGION_CHANGED_FRACTION = 1.0


@dataclass
class ChangeGroup:
    region: str
    signature: str
    step_indices: list[int] = field(default_factory=list)


def compare_step_regions(actual: Path, baseline: Path, regions: dict[str, QRect]) -> dict[str, float]:
    """Changed-pixel fraction per region; flag it with ``find_changed_regions``."""
    unknown_names: set[str] = set(regions) - set(REGION_NAMES)
    if unknown_names:
        raise ValueError(f"Unknown regions {sorted(unknown_names)}; expected names from {REGION_NAMES}")
    actual_image: QImage = _load_still(actual)
    baseline_image: QImage = _load_still(baseline)
    # A different window size moves every region's content, so no region is comparable.
    if actual_image.size() != baseline_image.size():
        return {name: WHOLE_REGION_CHANGED_FRACTION for name in regions}
    fractions: dict[str, float] = {}
    for name, rect in regions.items():
        _passed, fraction = compare(
            actual_image.copy(rect),
            baseline_image.copy(rect),
            channel_tolerance=CHANNEL_TOLERANCE,
            max_fraction=MAX_CHANGED_FRACTION,
        )
        fractions[name] = fraction
    return fractions


def find_changed_regions(fractions: dict[str, float]) -> list[str]:
    """Region names whose changed fraction is over ``MAX_CHANGED_FRACTION``, in input order."""
    return [name for name, fraction in fractions.items() if fraction > MAX_CHANGED_FRACTION]


def difference_mask(actual_region: QImage, baseline_region: QImage) -> np.ndarray:
    """Boolean height x width mask of the pixels ``compare`` counts as changed."""
    if actual_region.size() != baseline_region.size():
        raise ValueError("Cannot mask regions of different sizes")
    difference = np.abs(rgba_pixels(actual_region).astype(np.int16) - rgba_pixels(baseline_region).astype(np.int16))
    return np.any(difference > CHANNEL_TOLERANCE, axis=2)


def group_changes(changes: list[tuple[int, str, np.ndarray]]) -> list[ChangeGroup]:
    """Group (step index, region name, difference mask) by region and difference signature.

    Groups keep the order of their first step, and steps keep input order.
    """
    groups: dict[tuple[str, str], ChangeGroup] = {}
    for step_index, region, mask in changes:
        signature = _difference_signature(mask)
        group = groups.setdefault((region, signature), ChangeGroup(region, signature))
        group.step_indices.append(step_index)
    return list(groups.values())


def _difference_signature(mask: np.ndarray) -> str:
    """Two changes match when their masks, reduced to SIGNATURE_BLOCK_PX blocks that are set
    when any pixel in them changed, are equal in shape and content. Blocks rather than pixels, so
    antialiasing noise inside the blocks a change already covers does not split its group."""
    block: int = SIGNATURE_BLOCK_PX
    height, width = mask.shape
    padded_height: int = math.ceil(height / block) * block
    padded_width: int = math.ceil(width / block) * block
    padded: np.ndarray = np.zeros((padded_height, padded_width), dtype=bool)
    padded[:height, :width] = mask
    blocks: np.ndarray = padded.reshape(padded_height // block, block, padded_width // block, block).any(axis=(1, 3))
    shape_prefix: bytes = f"{height}x{width}:".encode("ascii")
    return hashlib.sha256(shape_prefix + np.packbits(blocks).tobytes()).hexdigest()


def _load_still(path: Path) -> QImage:
    image = QImage(str(path))
    if image.isNull():
        raise FileNotFoundError(f"Cannot read still {path}")
    return image
