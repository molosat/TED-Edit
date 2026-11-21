"""Opt-in numeric edit compatibility. Deserializers never call this policy.
Bounds follow audit bands 2-8 and cinematic passes 19-28; loaded values remain lossless.
"""
from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .document import MapDocument
    from .cinematic import CinematicDocument

FULL_TURN_DEGREES = 360.0
TILT_LIMIT_DEGREES = 90.0
KEY_POSITION_LIMIT_WORLD_UNITS = 10000.0
MAX_EASE_RATIO = 0.5
SHAKE_DURATION_LIMIT_FRAMES = 600
FOV_BOUNDS_DEGREES = (10.0, 90.0)
ROLL_BOUNDS_DEGREES = (-90.0, 90.0)
SCALAR_BOUNDS = (0.0, 100.0)
HEIGHT_TABLE_LIMIT_WORLD_UNITS = 1000.0
# The Height page allows +/-1000; the Water page retains its narrower -200..500 range.
HEIGHT_PAGE_WATER_TABLE_BOUNDS = (-HEIGHT_TABLE_LIMIT_WORLD_UNITS, HEIGHT_TABLE_LIMIT_WORLD_UNITS)
OBJECT_HEALTH_BOUNDS = (0.0, 10000.0)
OBJECT_ENABLE_LEVEL_BOUNDS = (0, 5)
DEFAULT_CINEMATIC_FRAME_LIMIT = 600
CINEMATIC_FOV_SLOT = 2
CINEMATIC_ROLL_SLOT = 3
CINEMATIC_FOG_SLOT = 8
FIELD_BOUNDS: dict[str, tuple[float, float]] = {
    "env.sun_intensity": (0.0, 0.75), "env.fill1_intensity": (0.0, 0.5), "env.fill2_intensity": (0.0, 0.5),
    "env.fog_start": (0.0, 10000.0), "env.fog_end": (0.0, 50000.0),
    "env.wind_speed": (0.0, 10.0), "env.wind_size": (100.0, 1000.0), "env.wind_speed2": (0.0, 100.0),
    "env.weather_cutoff": (0.0, 1.0), "env.bloom_strength": (0.0, 1.0), "env.bloom_size": (0.1, 1.0),
    "terrain.layer_texture_scale": (10.0, 1000.0), "terrain.layer_tilt_angle": (-90.0, 90.0),
    "terrain.water_table_height": (-200.0, 500.0),
    "terrain.water_edge_fade_depth": (0.0, 100.0), "terrain.water_edge_fade_opacity": (0.001, 1.0),
    **{f"terrain.{name}": (0.0, 1.0) for name in ("water_opacity", "water_fallback_opacity", "water_reflection_distortion", "water_refraction_distortion")},
    **{f"env.{name}": (-TILT_LIMIT_DEGREES, TILT_LIMIT_DEGREES) for name in ("sun_tilt", "fill1_tilt", "fill2_tilt", "dome1_tilt", "dome2_tilt")},
    **{f"terrain.{bank}_scroll_size": (10.0, 1000.0) for bank in ("bump", "water")},
    **{f"terrain.{bank}_scroll_velocity": (0.0, 0.1) for bank in ("bump", "water")},
}
ANGLE_FIELDS = frozenset(("terrain.layer_z_angle", *(f"env.{name}" for name in (
    "sun_z", "fill1_z", "fill2_z", "dome1_z", "dome2_z", "wind_heading")),
    *(f"terrain.{bank}_scroll_{angle}" for bank in ("bump", "water") for angle in ("tilt", "direction"))))
TOOL_BOUNDS: dict[str, tuple[float, float]] = {
    **{f"{family}.radius": (10.0, 200.0) for family in ("height", "texture", "passability")},
    "height.strength": (0.1, 10.0), "height.target": (-1000.0, 1000.0),
    "height.smooth_weight": (0.0, 1.0), "height.height_min": (-1000.0, 1000.0), "height.height_max": (-1000.0, 1000.0),
    "objects.scatter_radius": (1.0, 200.0), "objects.scatter_rate": (1.0, 100.0), "objects.spacing": (0.0, 100.0),
    "decals.scale_x": (1.0, 100.0), "decals.scale_y": (1.0, 100.0), "decals.intensity": (0.1, 1.0),
    "cinematics.total_frames": (100, 3600), "cinematics.capture_width": (320, 1600), "cinematics.capture_height": (200, 1200),
}


def clamp(value: float, bounds: tuple[float, float]) -> float:
    return min(bounds[1], max(bounds[0], value))


def wrap_angle_once(value: float) -> float:
    # PGSpeedSpin shifts by one turn, even if the result is still outside 0..360.
    if value < 0:
        return value + FULL_TURN_DEGREES
    if value > FULL_TURN_DEGREES:
        return value - FULL_TURN_DEGREES
    return value


def constrain_tool(key: str, value: Any) -> Any:
    if not isinstance(value, Real) or isinstance(value, bool):
        return value
    if key == "decals.angle":
        return wrap_angle_once(float(value))
    return clamp(value, TOOL_BOUNDS[key]) if key in TOOL_BOUNDS else value


def constrain_field(document: MapDocument, name: str, target: dict[str, int] | None, value: Any,
                    bounds_override: tuple[float, float] | None = None) -> Any:
    if not isinstance(value, Real) or isinstance(value, bool):
        return value
    if name in ANGLE_FIELDS:
        return wrap_angle_once(float(value))
    bounds: tuple[float, float] | None = bounds_override or FIELD_BOUNDS.get(name)
    value = clamp(value, bounds) if bounds is not None else value
    if name in ("env.fog_start", "env.fog_end"):
        from .fields import read_value
        partner: str = "env.fog_end" if name == "env.fog_start" else "env.fog_start"
        neighbour: float | None = read_value(document, partner, target)
        if neighbour is not None:
            value = min(value, neighbour) if name == "env.fog_start" else max(value, neighbour)
    return value


def constrain_key(document: CinematicDocument, slot: int, index: int, field: str, value: Any) -> Any:
    if field == "frame":
        records = document.slot(slot).records
        if records[index].frame <= 0:
            return records[index].frame
        lower: int = records[index-1].frame + 1 if index else 0
        upper: int = records[index+1].frame - 1 if index+1 < len(records) else document.numeric_frame_limit
        return int(clamp(int(value), (lower, upper)))
    if field in ("ease_in", "ease_out", "tension"):
        return clamp(float(value), (0.0, 1.0 if field == "tension" else MAX_EASE_RATIO))
    if field == "duration":
        return int(clamp(int(value), (0, SHAKE_DURATION_LIMIT_FRAMES)))
    if field == "value":
        bounds: tuple[float, float] = FOV_BOUNDS_DEGREES if slot == CINEMATIC_FOV_SLOT else ROLL_BOUNDS_DEGREES if slot == CINEMATIC_ROLL_SLOT else SCALAR_BOUNDS
        return clamp(float(value), bounds)
    if field in ("position", "vector2", "vector3"):
        bounds = (0.0, KEY_POSITION_LIMIT_WORLD_UNITS) if slot == CINEMATIC_FOG_SLOT else (-KEY_POSITION_LIMIT_WORLD_UNITS, KEY_POSITION_LIMIT_WORLD_UNITS)
        previous: tuple[float, ...] = getattr(document.key(slot, index), field)
        return tuple(clamp(float(number), bounds) if number != previous[axis] else previous[axis]
                     for axis, number in enumerate(value))
    if field in ("frequency", "up_down", "left_right"):
        return clamp(float(value), SCALAR_BOUNDS)
    return value
