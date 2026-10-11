"""Bit-exact float32 Petroglyph camera-shake math for .tec shake keys.

Source: the design notes and editor functions
FUN_140B715D0 (noise), FUN_140B71A90 (fractal), FUN_140B78A80 (envelope),
FUN_140B77D30 (effect evaluate), and FUN_140352830 (keys to effects).
The port was verified bit-exact by emulating both EAW Terrain Editor.exe
and StarWarsG.exe.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Iterable

from .tec_format import ShakeKey


# Ken Perlin's reference Improved Noise permutation, doubled for indexing.
PERM = bytes((
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225,
    140, 36, 103, 30, 69, 142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148,
    247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219, 203, 117, 35, 11, 32,
    57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175,
    74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122,
    60, 211, 133, 230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54,
    65, 25, 63, 161, 1, 216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169,
    200, 196, 135, 130, 116, 188, 159, 86, 164, 100, 109, 198, 173, 186, 3, 64,
    52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212,
    207, 206, 59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213,
    119, 248, 152, 2, 44, 154, 163, 70, 221, 153, 101, 155, 167, 43, 172, 9,
    129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232, 178, 185, 112, 104,
    218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162, 241,
    81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157,
    184, 84, 204, 176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93,
    222, 114, 67, 29, 24, 72, 243, 141, 128, 195, 78, 66, 215, 61, 156, 180,
)) * 2


def f32(x: float) -> float:
    """Round one arithmetic result to IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fade(t: float) -> float:
    if not (0 < t):
        return 0.0
    if not (t < 1):
        return 1.0
    return f32(f32(3 - f32(t * 2)) * f32(t * t))


def grad(h: int, x: float, y: float, z: float) -> float:
    h &= 15
    u = x if h < 8 else y
    v = y if h < 4 else (x if h in (12, 14) else z)
    if h & 1:
        u = -u
    return f32(u - v) if h & 2 else f32(u + v)


def lerp(t: float, a: float, b: float) -> float:
    return f32(f32(f32(b - a) * t) + a)


def noise3(x: float, y: float, z: float) -> float:
    fx, fy, fz = float(math.floor(x)), float(math.floor(y)), float(math.floor(z))
    X, Y, Z = int(fx) & 255, int(fy) & 255, int(fz) & 255
    x, y, z = f32(x - fx), f32(y - fy), f32(z - fz)
    u, v, w = fade(x), fade(y), fade(z)
    x1, y1, z1 = f32(x - 1), f32(y - 1), f32(z - 1)
    A, B = PERM[X] + Y, PERM[X + 1] + Y
    AA, AB = PERM[A] + Z, PERM[A + 1] + Z
    BA, BB = PERM[B] + Z, PERM[B + 1] + Z
    return lerp(w,
                lerp(v,
                     lerp(u, grad(PERM[AA], x, y, z),
                          grad(PERM[BA], x1, y, z)),
                     lerp(u, grad(PERM[AB], x, y1, z),
                          grad(PERM[BB], x1, y1, z))),
                lerp(v,
                     lerp(u, grad(PERM[AA + 1], x, y, z1),
                          grad(PERM[BA + 1], x1, y, z1)),
                     lerp(u, grad(PERM[AB + 1], x, y1, z1),
                          grad(PERM[BB + 1], x1, y1, z1))))


def fractal3(x: float, y: float, z: float, octaves: int = 3) -> float:
    total = 0.0
    freq = 1.0
    lacunarity = f32(1.9)
    for _ in range(octaves):
        # The engine rescales coordinates cumulatively, rather than from originals.
        x, y, z = f32(x * freq), f32(y * freq), f32(z * freq)
        total = f32(total + f32(noise3(x, y, z) / freq))
        freq = f32(freq * lacunarity)
    return total


def envelope(t: float, ease_in: float, ease_out: float) -> float:
    ease_out = min(ease_out, 1.0) if ease_out >= 0 else 0.0
    ease_in = min(ease_in, 1.0) if ease_in >= 0 else 0.0
    b = f32(1 - ease_out)
    hi = ease_in if b <= ease_in else b
    lo = b if b <= ease_in else ease_in
    if lo <= t:
        if hi < t:
            if 1 <= t:
                return 0.0
            s = f32(f32(t - hi) / f32(1 - hi))
            return f32(1 - f32(f32(3 - f32(s + s)) * f32(s * s)))
        return 1.0
    if 0 < t:
        s = f32(t / lo)
        return f32(f32(3 - f32(s + s)) * f32(s * s))
    return 0.0


@dataclass(frozen=True)
class ShakeSample:
    right: float
    up: float
    roll: float  # Always zero: .tec keys cannot set the effect's RollAmplitude.


def shake_key_offset(key: ShakeKey, frame: float) -> ShakeSample:
    """Evaluate one shake key in camera-local coordinates."""
    if key.duration <= 0:
        return ShakeSample(0.0, 0.0, 0.0)
    t = f32(f32(frame - key.frame) / f32(key.duration))
    if t < 0 or t > 1:
        return ShakeSample(0.0, 0.0, 0.0)
    freq = f32(f32(f32(key.frequency) / 1000) * f32(key.duration))
    p = f32(freq * t)
    e = envelope(t, key.ease_in, key.ease_out)
    right = f32(f32(fractal3(p, 0.0, 0.0) * f32(key.left_right)) * e)
    up = f32(f32(fractal3(p, 0.0, 100.0) * f32(key.up_down)) * e)
    return ShakeSample(right, up, 0.0)


def shake_offset(keys: Iterable[ShakeKey], frame: float) -> ShakeSample:
    """Sum overlapping keys in order along the camera right and up axes.

    The engine moves the eye by 0.1 times the offset and the look-at point
    (1000 units ahead) by 1 times the offset; overlapping keys add. World-space
    accumulation in the engine may differ from this camera-local sum by float
    rounding.
    """
    right = up = 0.0
    for key in keys:
        sample = shake_key_offset(key, frame)
        right = f32(right + sample.right)
        up = f32(up + sample.up)
    return ShakeSample(right, up, 0.0)
