"""Transient feature gestures the Decals, Tracks and AI Zones controllers own.

Nothing here is document state: a drag or stroke writes once, at its end,
through the controller, and cancelling one discards it (the recorded test results).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DecalDrag:
    """Moving the decal selection by the hit-point delta (H5)."""
    start: tuple[float, float]
    origins: dict[int, tuple[float, float]]
    delta: tuple[float, float] = (0.0, 0.0)

    def positions(self) -> dict[int, tuple[float, float]]:
        dx, dy = self.delta
        return {index: (x + dx, y + dy) for index, (x, y) in self.origins.items()}


@dataclass
class PointDrag:
    """Moving one track control point (H8)."""
    track: int
    point: int
    origin: tuple[float, float, float]
    position: tuple[float, float, float]


@dataclass
class ZoneStroke:
    """Cells gathered by one paint or erase stroke, written on release (H15)."""
    mode: str
    zone: int
    cells: set[tuple[int, int]] = field(default_factory=set)
    last: tuple[float, float] | None = None
    own: frozenset = frozenset()   # the zone's cells when the stroke began (erase targets)
