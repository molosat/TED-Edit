"""D3DX row-vector matrices for a right-handed, Z-up world (angles in radians)."""

import math

import numpy as np


def _xyz(value, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite xyz vector")
    return result


def look_at_rh(eye, target, up=(0, 0, 1)) -> np.ndarray:
    """Exactly D3DXMatrixLookAtRH: transform points as [x,y,z,1] @ matrix."""
    eye, target, up = _xyz(eye, "eye"), _xyz(target, "target"), _xyz(up, "up")
    z = eye - target
    length = np.linalg.norm(z)
    if length <= 1e-12:
        raise ValueError("eye and target must differ")
    z /= length
    x = np.cross(up, z)
    length = np.linalg.norm(x)
    if length <= 1e-12:
        raise ValueError("up must not be parallel to the viewing direction")
    x /= length
    y = np.cross(z, x)
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = np.column_stack((x, y, z))
    result[3, :3] = (-np.dot(x, eye), -np.dot(y, eye), -np.dot(z, eye))
    return np.ascontiguousarray(result, dtype=np.float32)


def perspective_fov_rh(fovy, aspect, near, far) -> np.ndarray:
    """D3DXMatrixPerspectiveFovRH, with D3D depth 0..1 after the w divide."""
    if not all(math.isfinite(v) for v in (fovy, aspect, near, far)):
        raise ValueError("Projection arguments must be finite")
    if not 0 < fovy < math.pi or aspect <= 0 or not 0 < near < far:
        raise ValueError("Require 0 < fovy < pi, aspect > 0, and 0 < near < far")
    y = 1.0 / math.tan(fovy / 2.0)
    return np.array(((y / aspect, 0, 0, 0), (0, y, 0, 0),
                     (0, 0, far / (near - far), -1),
                     (0, 0, near * far / (near - far), 0)), dtype=np.float32)


def orbit_eye(target, yaw, pitch, distance) -> np.ndarray:
    """Eye offset: yaw 0 looks from +X, positive pitch lifts toward +Z."""
    target = _xyz(target, "target")
    if not all(math.isfinite(v) for v in (yaw, pitch, distance)) or distance <= 0:
        raise ValueError("Orbit arguments must be finite and distance positive")
    direction = (math.cos(pitch) * math.cos(yaw),
                 math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    return np.ascontiguousarray(target + distance * np.asarray(direction), dtype=np.float32)
