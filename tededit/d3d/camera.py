"""D3DX row-vector matrices for a right-handed, Z-up world (angles in radians)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .water import ortho_off_center_rh


def _xyz(value: np.ndarray | tuple[float, float, float], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite xyz vector")
    return result


def look_at_rh(eye: np.ndarray | tuple[float, float, float], target: np.ndarray | tuple[float, float, float],
               up: tuple[float, float, float] = (0, 0, 1)) -> np.ndarray:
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


def perspective_fov_rh(fovy: float, aspect: float, near: float, far: float) -> np.ndarray:
    """D3DXMatrixPerspectiveFovRH, with D3D depth 0..1 after the w divide."""
    if not all(math.isfinite(v) for v in (fovy, aspect, near, far)):
        raise ValueError("Projection arguments must be finite")
    if not 0 < fovy < math.pi or aspect <= 0 or not 0 < near < far:
        raise ValueError("Require 0 < fovy < pi, aspect > 0, and 0 < near < far")
    y = 1.0 / math.tan(fovy / 2.0)
    return np.array(((y / aspect, 0, 0, 0), (0, y, 0, 0),
                     (0, 0, far / (near - far), -1),
                     (0, 0, near * far / (near - far), 0)), dtype=np.float32)


def orbit_eye(target: np.ndarray | tuple[float, float, float], yaw: float, pitch: float, distance: float) -> np.ndarray:
    """Eye offset: yaw 0 looks from +X, positive pitch lifts toward +Z."""
    target = _xyz(target, "target")
    if not all(math.isfinite(v) for v in (yaw, pitch, distance)) or distance <= 0:
        raise ValueError("Orbit arguments must be finite and distance positive")
    direction = (math.cos(pitch) * math.cos(yaw),
                 math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    return np.ascontiguousarray(target + distance * np.asarray(direction), dtype=np.float32)


# DECOMPILED (FUN_140282fe0, defaults block DAT_140f0d220 read live): the
# editor clamps pitch to 0..80, yaw to -360..360 and distance to 0..60000; FOV
# is fixed at 55. Its zoom-dependent pitch blend is disabled (threshold -1).
EDITOR_PITCH_RANGE = (0., 80.)
EDITOR_DISTANCE_RANGE = (0., 60000.)
# OBSERVED (live projection matrix, 2026-10-13): x scale cot(27.5 deg), y scale
# x * 4/3, near 1, far 60000, whatever the pane's shape. The 4:3 image is
# stretched to the pane, so FOV is horizontal and the aspect is fixed.
# TED-Edit keeps the horizontal FOV but uses the pane's aspect, so nothing is
# distorted; pass aspect=EDITOR_ASPECT only to reproduce editor captures.
EDITOR_ASPECT = 4 / 3
# OBSERVED (pass43, trace_space): on a space map the editor's projection has
# near 10 and far ~100000 instead (P[2][2] -1.0001, P[3][2] -10.001).
SPACE_NEAR, SPACE_FAR = 10., 100000.


def for_document(camera: EditorCamera | LookThroughCamera | None, document) -> EditorCamera | LookThroughCamera | None:
    """The camera with the near/far planes the editor uses for the map's kind."""
    if camera is not None and getattr(document, "kind", None) == "space":
        from dataclasses import replace
        return replace(camera, near=SPACE_NEAR, far=SPACE_FAR)
    return camera


# The engine draws its prims (decals, tracks, the brush blob) with the camera's
# near and far planes both moved out by 0.3 world units (DECOMPILED pass51: the
# prim draw functions FUN_1400ff510, FUN_1400ff9f0, FUN_1400ffdd0,
# FUN_140100290, FUN_140100b30 and FUN_140102c50 add DAT_140bde2dc = 0.3 to the
# camera's +0x30 near and +0x34 far before the projection is rebuilt, on land
# and space maps alike; OBSERVED near 1.3 on every prim draw of the pass48
# captures, against 1.0 for terrain, objects and the boundary). It pulls them
# in front of the terrain they lie on. (The camera's +0x38 factor that
# FUN_1400eb760 multiplies the near plane by is the shadow phase's 0.001.)
PRIM_PLANE_OFFSET = 0.3


# OBSERVED (M11 research, E8): the game keeps a fixed vertical angle, the
# 55-degree horizontal FOV of a 4:3 frame (42.65 degrees), and widens the
# view horizontally with the window aspect (Hor+). The editor keeps the
# horizontal angle instead; EditorCamera.hor_plus picks the game's rule.
HOR_PLUS_ASPECT = 4 / 3


def hor_plus_vertical_deg(fov_deg: float) -> float:
    """The game's fixed vertical angle for a horizontal FOV at 4:3."""
    return 2 * math.degrees(math.atan(math.tan(math.radians(fov_deg) / 2) / HOR_PLUS_ASPECT))


def prim_projection(camera: EditorCamera | LookThroughCamera, width: int, height: int) -> np.ndarray:
    """The camera's projection with the engine's prim depth bias."""
    return camera.projection(width, height, camera.near + PRIM_PLANE_OFFSET, camera.far + PRIM_PLANE_OFFSET)


def editor_projection(fov_deg: float = 55., near: float = 1., far: float = 60000.,
                      aspect: float = EDITOR_ASPECT) -> np.ndarray:
    """Horizontal-FOV projection at the given aspect, D3D depth 0..1."""
    vertical = 2 * math.atan(math.tan(math.radians(fov_deg) / 2) / aspect)
    return perspective_fov_rh(vertical, aspect, near, far)


def editor_camera_eye(target: np.ndarray | tuple[float, float, float], pitch_deg: float, yaw_deg: float,
                      distance: float) -> np.ndarray:
    """DECOMPILED FUN_140282fe0: T(target) Rx(90) Ry(-yaw) Rx(-pitch), eye on local +Z.

    eye = target + distance * (-sin(y)*cos(p), -cos(y)*cos(p), sin(p)), after
    the editor's clamps. Pitch is elevation; yaw 0 looks north from the south.
    """
    pitch = math.radians(min(max(pitch_deg, EDITOR_PITCH_RANGE[0]), EDITOR_PITCH_RANGE[1]))
    yaw = math.radians(normalize_yaw(yaw_deg))
    distance = min(max(distance, EDITOR_DISTANCE_RANGE[0]), EDITOR_DISTANCE_RANGE[1])
    direction = np.array((-math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch),
                          math.sin(pitch)))
    return np.asarray(target, dtype=float) + distance * direction


def normalize_yaw(yaw_deg: float) -> float:
    value = math.fmod(yaw_deg, 360.0)
    return value if value else 0.0


def editor_view_basis(pitch_deg: float, yaw_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pitch, yaw = math.radians(pitch_deg), math.radians(normalize_yaw(yaw_deg))
    back = np.array((-math.sin(yaw)*math.cos(pitch), -math.cos(yaw)*math.cos(pitch), math.sin(pitch)))
    up = (0, 1, 0) if abs(math.cos(pitch)) < 1e-6 else (0, 0, 1)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    return right, np.cross(back, right), back


# The last poses' eyes and matrices (EditorCamera.eye / matrices), bounded.
_EYES, _MATRICES, _CACHE_SIZE = {}, {}, 64


def _remember(cache: dict, key: tuple[bytes | float, ...],
              value: np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray],
              ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(cache) >= _CACHE_SIZE:
        cache.clear()
    cache[key] = value
    return value


@dataclass
class EditorCamera:
    """RH, Z-up, horizontal 55-degree FOV; D3DX row-vector matrices.

    The aspect follows the pane unless editor_aspect is set, which reproduces
    Petroglyph's fixed 4:3 frame stretched to the pane (for capture diffs).
    hor_plus keeps the game's fixed vertical angle instead (E8): the FOV is
    then the horizontal angle at 4:3 and the width follows the aspect.
    OBSERVED: with editor_aspect, projected map objects land on the editor's
    capture of the same pose.

    Saved pitch/yaw are decoded through fields.read_field, in degrees.
    Point transforms are [x,y,z,1] @ world @ view @ projection; depth is 0..1.
    """

    target: object
    pitch_deg: float
    yaw_deg: float
    distance: float
    fov_deg: float = 55.0
    near: float = 1.0
    far: float = 60000.0
    editor_aspect: bool = False
    hor_plus: bool = False

    def __post_init__(self) -> None:
        self.target = _xyz(self.target, "target").copy()
        if not all(math.isfinite(v) for v in (self.pitch_deg, self.yaw_deg, self.distance)):
            raise ValueError("Camera pose must be finite")
        self.pitch_deg = float(np.clip(self.pitch_deg, *EDITOR_PITCH_RANGE))
        self.yaw_deg = normalize_yaw(self.yaw_deg)
        self.distance = float(np.clip(self.distance, *EDITOR_DISTANCE_RANGE))
        self.matrices(1, 1)  # Validate the pose and projection before native use.

    def _pose(self) -> tuple[bytes, float, float, float]:
        """The fields the eye and the view depend on (the instance is mutable)."""
        return (self.target.tobytes(), self.pitch_deg, self.yaw_deg, self.distance)

    @property
    def eye(self) -> np.ndarray:
        pose = self._pose()
        cached = _EYES.get(pose)
        if cached is None:
            cached = _remember(_EYES, pose, editor_camera_eye(self.target, self.pitch_deg, self.yaw_deg,
                                                               self.distance))
        return cached.copy()

    def projection(self, width: int, height: int, near: float | None = None, far: float | None = None) -> np.ndarray:
        aspect = EDITOR_ASPECT if self.editor_aspect else width / height
        if self.hor_plus:
            return perspective_fov_rh(math.radians(hor_plus_vertical_deg(self.fov_deg)), aspect,
                                      self.near if near is None else near, self.far if far is None else far)
        return editor_projection(self.fov_deg, self.near if near is None else near,
                                 self.far if far is None else far, aspect)

    def matrices(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(world, view, projection); the same pose and size answer from a
        small cache (the frame asks a dozen times), as fresh copies."""
        key = (*self._pose(), self.fov_deg, self.near, self.far, self.editor_aspect, self.hor_plus,
               width, height)
        cached = _MATRICES.get(key)
        if cached is None:
            if not all(math.isfinite(v) and v > 0 for v in (width, height)):
                raise ValueError("Camera dimensions must be finite and positive")
            basis = editor_view_basis(self.pitch_deg, self.yaw_deg)
            view = np.eye(4, dtype=np.float64)
            view[:3, :3] = np.column_stack(basis)
            view[3, :3] = -self.eye @ view[:3, :3]
            cached = _remember(_MATRICES, key, (np.eye(4, dtype=np.float32),
                                                np.ascontiguousarray(view, dtype=np.float32),
                                                self.projection(width, height)))
        return tuple(m.copy() for m in cached)


@dataclass(frozen=True)
class LookThroughCamera:
    """A cinematic camera sample shown in the view (TED-Edit's look-through,
    as the OpenGL view has it): eye, target, roll and a vertical FOV, as the
    OpenGL view reads the sample. Not an editor parity item."""

    eye: tuple
    target: tuple
    fov_deg: float = 55.0
    roll_deg: float = 0.0
    near: float = 1.0
    far: float = 60000.0
    editor_aspect: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "eye", _xyz(self.eye, "eye").copy())
        object.__setattr__(self, "target", _xyz(self.target, "target").copy())
        object.__setattr__(self, "fov_deg", float(np.clip(self.fov_deg, 0.01, 179.)))
        self.matrices(1, 1)

    def projection(self, width: int, height: int, near: float | None = None, far: float | None = None) -> np.ndarray:
        return perspective_fov_rh(math.radians(self.fov_deg), width / height, self.near if near is None else near,
                                  self.far if far is None else far)

    def matrices(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not all(math.isfinite(v) and v > 0 for v in (width, height)):
            raise ValueError("Camera dimensions must be finite and positive")
        from ..cinematic_eval import camera_basis
        _, _, up = camera_basis(tuple(self.eye), tuple(self.target), self.roll_deg)
        return np.eye(4, dtype=np.float32), look_at_rh(self.eye, self.target, up), self.projection(width, height)


# The water bake's values (water.bake_camera, DECOMPILED FUN_14012ebc0): the
# eye sits this far above the highest point, and the near plane is this close.
# Both are world units; the highest point is terrain only, so an object reaching
# more than TOP_DOWN_CLEARANCE above the highest terrain would clip.
TOP_DOWN_CLEARANCE = 1000.0
TOP_DOWN_NEAR = 10.0


@dataclass(frozen=True)
class TopDownCamera:
    """An orthographic camera looking straight down at a world rectangle.

    The rectangle always fills the frame, whatever the frame's shape, and the
    image is north-up: the top row is the largest world y, the left column the
    smallest world x. Point transforms are [x,y,z,1] @ world @ view @
    projection; depth is 0..1 and covers lowest_z..highest_z with margin.
    """

    left: float
    right: float
    bottom: float
    top: float
    lowest_z: float
    highest_z: float

    def __post_init__(self) -> None:
        values: tuple[float, ...] = (self.left, self.right, self.bottom, self.top, self.lowest_z, self.highest_z)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Top-down camera bounds must be finite")
        if self.right <= self.left or self.top <= self.bottom:
            raise ValueError("Top-down camera rectangle must have a positive width and height")
        if self.highest_z < self.lowest_z:
            raise ValueError("Top-down camera highest_z must not be below lowest_z")

    @property
    def _centre(self) -> np.ndarray:
        return np.array(((self.left + self.right) / 2, (self.bottom + self.top) / 2,
                         (self.lowest_z + self.highest_z) / 2), dtype=np.float64)

    @property
    def eye(self) -> np.ndarray:
        centre: np.ndarray = self._centre
        return np.array((centre[0], centre[1], self.highest_z + TOP_DOWN_CLEARANCE), dtype=np.float64)

    @property
    def near(self) -> float:
        return TOP_DOWN_NEAR

    @property
    def far(self) -> float:
        # The far plane sits as far below the lowest point as the eye sits above the highest.
        return self.highest_z - self.lowest_z + 2 * TOP_DOWN_CLEARANCE

    def projection(self, width: float, height: float, near: float | None = None,
                   far: float | None = None) -> np.ndarray:
        """The rectangle in view space; width and height are only validated."""
        if not all(math.isfinite(value) and value > 0 for value in (width, height)):
            raise ValueError("Camera dimensions must be finite and positive")
        half_width: float = (self.right - self.left) / 2
        half_height: float = (self.top - self.bottom) / 2
        return ortho_off_center_rh(-half_width, half_width, -half_height, half_height,
                                   self.near if near is None else near, self.far if far is None else far)

    def matrices(self, width: float, height: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(world, view, projection) as fresh float32 arrays."""
        projection: np.ndarray = self.projection(width, height)
        # Up is world +y so the image is north-up.
        view: np.ndarray = look_at_rh(self.eye, self._centre, up=(0, 1, 0))
        return np.eye(4, dtype=np.float32), view, projection


def map_camera(document) -> EditorCamera | None:
    """Read the saved kernel camera, returning None when its pose is absent."""
    if document is None:
        return None
    from ..fields import read_field
    values = [read_field(document, "camera." + name).value
              for name in ("target", "pitch", "yaw", "distance")]
    if any(value is None for value in values):
        return None
    try:
        return for_document(EditorCamera(*values), document)
    except (TypeError, ValueError):
        return None
