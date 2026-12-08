"""Immutable camera bookmarks and their sidecar JSON format, independent of the view widgets."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, TypeGuard

if TYPE_CHECKING:
    from .sidecar import Sidecar

BOOKMARK_SLOTS: range = range(1, 10)
BOOKMARKS_FORMAT = 1
CENTRE_AXES = 2
TARGET_AXES = 3
MIN_2D_WHEEL_SCALE_FACTOR = 0.02
MAX_2D_WHEEL_SCALE_FACTOR = 256.0
# Fit can zoom past the wheel limits for very large or small maps.
FIT_SCALE_HEADROOM_FACTOR = 8.0
MIN_2D_BOOKMARK_SCALE_FACTOR = 1e-6
MAX_2D_BOOKMARK_SCALE_FACTOR = MAX_2D_WHEEL_SCALE_FACTOR * FIT_SCALE_HEADROOM_FACTOR


@dataclass(frozen=True)
class Pose3D:
    target: tuple[float, float, float]
    pitch_deg: float
    yaw_deg: float
    distance: float  # world units from the target, as EditorCamera.distance


@dataclass(frozen=True)
class Bookmark:
    slot: int
    centre_2d: tuple[float, float] | None
    scale_2d: float | None  # the 2D view transform scale (zoom ratio)
    pose_3d: Pose3D | None

    def __post_init__(self) -> None:
        if type(self.slot) is not int or self.slot not in BOOKMARK_SLOTS:
            raise ValueError(f"Bookmark slot must be an integer from {BOOKMARK_SLOTS.start} to {BOOKMARK_SLOTS[-1]}")


def with_bookmark(sidecar: Sidecar, bookmark: Bookmark) -> Sidecar:
    items: dict[int, Bookmark] = {item.slot: item for item in sidecar.bookmarks}
    items[bookmark.slot] = bookmark
    return replace(sidecar, bookmarks=tuple(items[slot] for slot in sorted(items)))


def without_bookmark(sidecar: Sidecar, slot: int) -> Sidecar:
    return replace(sidecar, bookmarks=tuple(item for item in sidecar.bookmarks if item.slot != slot))


def bookmark_in(sidecar: Sidecar, slot: int) -> Bookmark | None:
    return next((item for item in sidecar.bookmarks if item.slot == slot), None)


def bookmarks_to_json(items: tuple[Bookmark, ...]) -> dict[str, object]:
    return {"format": BOOKMARKS_FORMAT, "items": [asdict(item) for item in items]}


def is_valid_bookmark(bookmark: Bookmark) -> bool:
    return _bookmark_from_json(asdict(bookmark)) is not None


def bookmarks_from_json(value: object) -> tuple[Bookmark, ...] | None:
    # Unknown fields or conflicting slots hold the whole section so a save cannot erase them.
    if not isinstance(value, dict) or value.keys() != {"format", "items"}:
        return None
    version: object = value["format"]
    entries: object = value["items"]
    is_supported: bool = type(version) is int and version == BOOKMARKS_FORMAT
    if not is_supported or not isinstance(entries, list):
        return None
    items: dict[int, Bookmark] = {}
    entry: object
    for entry in entries:
        item: Bookmark | None = _bookmark_from_json(entry)
        if item is None or item.slot in items:
            return None
        items[item.slot] = item
    return tuple(items[slot] for slot in sorted(items))


def _bookmark_from_json(value: object) -> Bookmark | None:
    if not isinstance(value, dict) or value.keys() != {"slot", "centre_2d", "scale_2d", "pose_3d"}:
        return None
    slot: object = value["slot"]
    if type(slot) is not int or slot not in BOOKMARK_SLOTS:
        return None
    centre: object = value["centre_2d"]
    scale: object = value["scale_2d"]
    if centre is not None or scale is not None:
        is_valid_scale: bool = (_is_finite_number(scale)
                                and MIN_2D_BOOKMARK_SCALE_FACTOR <= scale <= MAX_2D_BOOKMARK_SCALE_FACTOR)
        if not _is_finite_vector(centre, CENTRE_AXES) or not is_valid_scale:
            return None
        centre = tuple(centre)
    pose: Pose3D | None = _pose_from_json(value["pose_3d"])
    if pose is None and value["pose_3d"] is not None:
        return None
    return Bookmark(slot, centre, scale, pose)


def _pose_from_json(value: object) -> Pose3D | None:
    if not isinstance(value, dict) or value.keys() != {"target", "pitch_deg", "yaw_deg", "distance"}:
        return None
    target: object = value["target"]
    pitch_deg: object = value["pitch_deg"]
    yaw_deg: object = value["yaw_deg"]
    distance: object = value["distance"]
    if not _is_finite_vector(target, TARGET_AXES):
        return None
    # A full 3D wheel zoom-in parks the camera at distance 0, a pose worth keeping.
    if not all(map(_is_finite_number, (pitch_deg, yaw_deg, distance))) or distance < 0:
        return None
    return Pose3D(tuple(target), pitch_deg, yaw_deg, distance)


def _is_finite_vector(value: object, axes: int) -> TypeGuard[list[float] | tuple[float, ...]]:
    has_expected_length: bool = isinstance(value, (list, tuple)) and len(value) == axes
    return has_expected_length and all(map(_is_finite_number, value))


def _is_finite_number(value: object) -> TypeGuard[float]:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # JSON integers can exceed the float range the camera supports.
        return False
