"""Cinematic sampling from pass25 §§1–2 and pass26 §2, without Qt.

No sampler mutates the keys (including the derived tangent vector2).
Resolvers return (world position, heading degrees[, absolute attachment point]).
Missing links retain the stored world position for a usable editor preview.
"""

from dataclasses import dataclass
import math

from .cinematic import codec, rotate_z
from .kernel import import_kernel_module


def ease(t, ease_out, ease_in):
    """FUN_14034CB00: integrate an accelerate/cruise/decelerate ramp.

    a is the starting ramp length; b is the ending ramp length. The speed
    is 2/(2-a-b); the ramps are quadratic, not smoothstep.
    """
    t = min(1., max(0., t))
    a, b = ease_out, ease_in
    speed = 2/(2-a-b)
    if a and t < a:
        return speed*t*t/(2*a)
    if b and t >= 1-b:
        return 1-speed*(1-t)**2/(2*b)
    return speed*(t-a/2)


def _tec(source):
    return getattr(source, "tec", source)


def track_keys(source, slot, cls=None):
    expected = cls or ({0: codec().PositionKey, 1: codec().PositionKey, 8: codec().PositionKey,
                        2: codec().ScalarKey, 3: codec().ScalarKey, 6: codec().ShakeKey}.get(slot))
    return sorted((key for track in _tec(source).slots if track.slot_id == slot
                   for key in track.records if expected is not None and isinstance(key, expected)),
                  key=lambda key: key.frame)


def resolve_position(key, resolver=None):
    if key.index == -1 or resolver is None:
        return key.position
    try:
        result = resolver(key.index)
    except (KeyError, LookupError):
        result = None
    if result is None:
        return key.position
    position, heading = result[:2]
    if len(result) >= 3 and result[2] is not None:
        return tuple(a+b for a, b in zip(result[2], key.vector3))
    return tuple(a+b for a, b in zip(position, rotate_z(key.vector3, heading)))


def _mix(a, b, t):
    return tuple(x+(y-x)*t for x, y in zip(a, b))


def _hermite(a, b, ma, mb, t):
    return tuple((2*t**3-3*t*t+1)*x + (t**3-2*t*t+t)*u
                 + (-2*t**3+3*t*t)*y + (t**3-t*t)*v
                 for x, y, u, v in zip(a, b, ma, mb))


def _tangent(values, keys, index):
    before, after = values[max(0, index-1)], values[min(len(keys)-1, index+1)]
    tension = getattr(keys[index], "tension", .5)
    return tuple((b-a)*tension for a, b in zip(before, after))


def _orbit(a, b, center, t, reverse):
    if a == b:
        return a
    ax, ay, az = (x-c for x, c in zip(a, center))
    bx, by, bz = (x-c for x, c in zip(b, center))
    ra, rb = math.hypot(ax, ay), math.hypot(bx, by)
    start = math.atan2(ay, ax)
    # The engine uses acos + cross-product sign: CCW, or its CW complement.
    angle = (math.atan2(by, bx)-start) % math.tau
    if reverse:
        angle -= math.tau
    radius = ra+(rb-ra)*t
    return (center[0]+radius*math.cos(start+angle*t),
            center[1]+radius*math.sin(start+angle*t), center[2]+az+(bz-az)*t)


def evaluate_position(source, slot, frame, resolver=None, *, orbit_center=None):
    keys = track_keys(source, slot, codec().PositionKey)
    if not keys:
        return None
    values = [resolve_position(key, resolver) for key in keys]
    for key, value in zip(keys, values):
        if frame == key.frame:
            return value
    if frame < keys[0].frame:
        return values[0]
    if frame > keys[-1].frame:
        key, position = keys[-1], values[-1]
        if key.transition != 3 or key.duration <= 0:
            return position
        center = orbit_center
        if center is None:
            center = evaluate_position(source, 1, frame, resolver, orbit_center=(0., 0., 0.)) if slot == 0 else (0., 0., 0.)
        center = center or (0., 0., 0.)
        phase = ease(((frame-key.frame) % key.duration)/key.duration, key.ease_out, key.ease_in)
        angle = math.tau * (-phase if key.flag else phase)
        return tuple(c+d for c, d in zip(center, rotate_z(tuple(p-c for p, c in zip(position, center)), math.degrees(angle))))
    i = next(i for i in range(len(keys)-1) if keys[i].frame <= frame < keys[i+1].frame)
    a, b = keys[i:i+2]
    t = ease((frame-a.frame)/(b.frame-a.frame), a.ease_out, b.ease_in)
    if a.transition == 2:
        return values[i]
    if a.transition == 0 and a.index == b.index == -1:
        return _hermite(values[i], values[i+1], _tangent(values, keys, i), _tangent(values, keys, i+1), t)
    if a.transition == 3:
        center = orbit_center
        if center is None:
            center = evaluate_position(source, 1, frame, resolver, orbit_center=(0., 0., 0.)) if slot == 0 else (0., 0., 0.)
        return _orbit(values[i], values[i+1], center or (0., 0., 0.), t, a.flag)
    return _mix(values[i], values[i+1], t)


def path_polylines(source, slot, frame=None, resolver=None, samples=160):
    """The sampled flight path of a position track as continuous polylines:
    every key frame plus ``samples`` even steps from the first key to the last
    (one orbit period further for an orbiting end key), broken at Cut keys so
    no fictitious flight is drawn across a discontinuity. The path depends on
    the document alone, never on the current frame (``frame`` is accepted for
    callers that pass it and ignored: a held end key adds no flight)."""
    keys = track_keys(source, slot, codec().PositionKey)
    if not keys:
        return ()
    end = keys[-1].frame
    if keys[-1].transition == 3:
        end += max(0, keys[-1].duration)
    frames = sorted(set([key.frame for key in keys]
                        + [keys[0].frame + (end - keys[0].frame) * i / samples for i in range(samples + 1)]))
    cuts = [n.frame for k, n in zip(keys, keys[1:]) if k.transition == 2]
    lines, current, previous = [], [], None
    for f in frames:
        position = tuple(float(v) for v in evaluate_position(source, slot, f, resolver))
        if previous is not None and any(previous < cut <= f for cut in cuts):
            lines.append(tuple(current))
            current = []
        current.append(position)
        previous = f
    lines.append(tuple(current))
    return tuple(line for line in lines if line)


def evaluate_scalar(source, slot, frame, default=None):
    """FUN_14034df90/FUN_14034ef80: eased linear scalars, or Cut holds.

    FOV defaults to 55 degrees and roll to zero before activation. Spline and
    Rotate also lerp. Engine quirk: roll Cut skips degree-to-radian conversion,
    so the held value in degrees is degrees(a.value), not a.value.
    """
    if default is None:
        default = 55. if slot == 2 else 0.
    keys = track_keys(source, slot, codec().ScalarKey)
    if not keys or frame < keys[0].frame:
        return default
    if frame >= keys[-1].frame:
        return keys[-1].value
    i = next(i for i in range(len(keys)-1) if keys[i].frame <= frame < keys[i+1].frame)
    a, b = keys[i:i+2]
    if a.transition == 2:
        return math.degrees(a.value) if slot == 3 else a.value
    t = ease((frame-a.frame)/(b.frame-a.frame), a.ease_out, b.ease_in)
    return a.value+(b.value-a.value)*t


@dataclass(frozen=True)
class FogSample:
    near: float
    far: float
    colour: tuple


def evaluate_fog(source, frame):
    """FUN_14034f830: eased fog lerps; Cut and Rotate hold the outgoing key.

    Colour is position (mini 0x01). A single key activates at its frame.
    Before several keys, TED-Edit clamps to the first values; the engine
    extrapolates unclamped there and can divide by zero.
    """
    keys = track_keys(source, 8)
    if not keys or (len(keys) == 1 and frame < keys[0].frame):
        return None

    def sample(key):
        return FogSample(key.vector3[0], key.vector3[1], tuple(key.position))

    if frame < keys[0].frame:
        return sample(keys[0])
    if frame >= keys[-1].frame:
        return sample(keys[-1])
    i = next(i for i in range(len(keys)-1) if keys[i].frame <= frame < keys[i+1].frame)
    a, b = keys[i:i+2]
    if a.transition in (2, 3):
        return sample(a)
    t = ease((frame-a.frame)/(b.frame-a.frame), a.ease_out, b.ease_in)
    near, far = _mix(a.vector3[:2], b.vector3[:2], t)
    return FogSample(near, far, _mix(a.position, b.position, t))


def camera_basis(camera, target, roll=0.):
    forward = tuple(t-c for c, t in zip(camera, target))
    length = math.sqrt(sum(v*v for v in forward))
    forward = tuple(v/length for v in forward) if length else (0., 1., 0.)
    x, y, z = forward
    horizontal = math.hypot(x, y)
    right = (y/horizontal, -x/horizontal, 0.) if horizontal > 1e-9 else (1., 0., 0.)
    rx, ry, rz = right
    up = (ry*z-rz*y, rz*x-rx*z, rx*y-ry*x)
    c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    return forward, tuple(c*r+s*u for r, u in zip(right, up)), tuple(c*u-s*r for r, u in zip(right, up))


@dataclass(frozen=True)
class CinematicSample:
    camera: tuple | None
    target: tuple | None
    fov: float
    roll: float
    fog: FogSample | None = None


def evaluate(source, frame, resolver=None, *, shake=True):
    """Sample tracks; empty camera/target positions use the world origin."""
    camera = evaluate_position(source, 0, frame, resolver) or (0., 0., 0.)
    target = evaluate_position(source, 1, frame, resolver) or (0., 0., 0.)
    fov, roll = evaluate_scalar(source, 2, frame, 55.), evaluate_scalar(source, 3, frame)
    fog = evaluate_fog(source, frame)
    if camera is not None and target is not None and shake:
        offset = import_kernel_module("tec_shake").shake_offset(track_keys(source, 6), frame)
        forward, right, up = camera_basis(camera, target, roll)
        delta = tuple(offset.right*r+offset.up*u for r, u in zip(right, up))
        # Pass26: the perturbed look-at is 1000 units ahead, not the target key.
        if any(delta):
            target = tuple(c+1000*f+d for c, f, d in zip(camera, forward, delta))
            camera = tuple(c+.1*d for c, d in zip(camera, delta))
    return CinematicSample(camera, target, fov, roll, fog)
