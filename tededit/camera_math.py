"""Pure editor camera operations; angles in degrees and positions in world units."""
import math
from dataclasses import dataclass, replace

import numpy as np

from . import tactical
from .d3d.camera import EditorCamera, for_document, normalize_yaw

WHEEL_STEP = 50.0
ORBIT_DEG_PER_PX = 0.132
ARROW_PAN_FRACTION = 0.01
ARROW_ORBIT_DEG = 1.5
ARROW_RATE_HZ = 30.0


def pan(cam, dx_px, dy_px, view_width):
    yaw = math.radians(cam.yaw_deg)
    right = np.array((math.cos(yaw), -math.sin(yaw), 0.))
    forward = np.array((math.sin(yaw), math.cos(yaw), 0.))
    return replace(cam, target=cam.target + (-dx_px*right + dy_px*forward) *
                   (2*cam.distance/max(1, view_width)))


def orbit(cam, dx_px, dy_px):
    if abs(dx_px) >= abs(dy_px):
        return replace(cam, yaw_deg=normalize_yaw(cam.yaw_deg + dx_px*ORBIT_DEG_PER_PX))
    return replace(cam, pitch_deg=float(np.clip(cam.pitch_deg-dy_px*ORBIT_DEG_PER_PX, 0, 80)))


def zoom(cam, notches):
    return replace(cam, distance=float(np.clip(cam.distance-notches*WHEEL_STEP, 0, 60000)))


def arrow(cam, key, ctrl, elapsed_s):
    steps = max(0, elapsed_s)*ARROW_RATE_HZ
    dx, dy = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1), "Down": (0, 1)}[key]
    if ctrl:
        return replace(cam, yaw_deg=normalize_yaw(cam.yaw_deg+dx*steps*ARROW_ORBIT_DEG),
                       pitch_deg=float(np.clip(cam.pitch_deg-dy*steps*ARROW_ORBIT_DEG, 0, 80)))
    return pan(cam, -dx*steps*ARROW_PAN_FRACTION, -dy*steps*ARROW_PAN_FRACTION, 2)


def overhead(document):
    heights = document.to_model().heights
    if heights is not None:
        width, height = (heights.shape[1]-1)*20, (heights.shape[0]-1)*20
        target = (width/2, height/2, float(np.mean(heights)))
    elif document.kind == "space":
        from .d3d.overlays import map_bounds
        bounds = (map_bounds(document) or {}).get("extent")
        if bounds is None:
            width, height = document.space_extent
            target = (0., 0., 0.)
        else:
            low, high = np.asarray(bounds, dtype=float)
            width, height = high-low
            target = (*((low+high)/2), 0.)
    else:
        width, height = document.width, document.height
        target = (width/2, height/2, 0.)
    return for_document(EditorCamera(target, 80, 0,
        (max(width, height)/2)/math.tan(math.radians(27.5))), document)


@dataclass(frozen=True)
class GameCameraTable:
    pitch: float
    fov: float
    distance: float


def game_table(gamedata, space=False):
    """The game camera's opening pose (E8, E9): the pitch at full zoom-out,
    the FOV and Distance_Max, from tactical.table (its single owner)."""
    table = tactical.table(gamedata, space)
    return GameCameraTable(tactical.pitch_at(table, 1.), table.fov, table.distance_max)


def game_pose(cam, table):
    return replace(cam, pitch_deg=table.pitch, fov_deg=table.fov, distance=table.distance)


def same_pose(a, b):
    """Value equality for cameras containing numpy vectors."""
    return (type(a) is type(b) and all(np.array_equal(getattr(a, key), getattr(b, key))
            for key in a.__dataclass_fields__))
