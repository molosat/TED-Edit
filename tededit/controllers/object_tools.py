"""Transient object tool state. No document or Qt ownership."""
from dataclasses import dataclass, field
from ..spline_groups import WorldPoint
from ..templates import TemplateChoice

SplineGhost = tuple[int, tuple[float, float, float], float]


@dataclass
class PlacementState:
    choice: TemplateChoice | None = None
    ghost: tuple[float, float, float] | None = None
    heading: float = 0.
    pressed: tuple | None = None
    line: bool = False
    points: tuple = ()


@dataclass
class ScatterStroke:
    centre: tuple
    radius: float
    rate: float
    rng: object
    _next: float | None = field(default=None, init=False, repr=False)

    def tick(self, now: float) -> list[tuple[float, float]]:
        import math
        if self._next is None: self._next = now
        points = []
        while now + 1e-9 >= self._next:
            angle = self.rng.uniform(0, math.tau)
            radius = self.radius * math.sqrt(self.rng.random())
            points.append((self.centre[0]+radius*math.cos(angle), self.centre[1]+radius*math.sin(angle)))
            self._next += 1/self.rate
        return points


@dataclass
class RulerState:
    start: tuple | None = None
    end: tuple | None = None
    fixed: bool = False


@dataclass(frozen=True)
class SplineOverlay:
    """The pending spline the views draw (W3): control points and the curve
    as world (x, y, z) ``lift`` above the ground, and one ghost per object
    to be placed, (type crc, (x, y, z), heading) as the scatter ghosts. The
    3D views drape the curve on their own triangles at ``lift``."""
    points: tuple[tuple[float, float, float], ...] = ()
    curve: tuple[tuple[float, float, float], ...] = ()
    ghosts: tuple[SplineGhost, ...] = ()
    lift: float = 0.0
    active_index: int | None = None


@dataclass(frozen=True)
class PlacedSplineOverlay:
    group_id: int
    curve: tuple[WorldPoint, ...]
    lift: float


@dataclass(frozen=True)
class FieldOverlay:
    """World XY outlines, shape handles and insertion handles for the viewport."""

    outlines: tuple[tuple[tuple[float, float], ...], ...] = ()
    handles: tuple[tuple[float, float], ...] = ()
    midpoints: tuple[tuple[float, float], ...] = ()
    active_index: int | None = None
