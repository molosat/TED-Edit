"""Uncompressed 32-bit TGA files for cinematic capture (Phase 5 Decision 8).

The editor's Capture writes one TGA per frame; this writer stores the same
layout (type 2 true-colour, 32 bits per pixel, 8 alpha bits, bottom-left
origin) from a top-down RGBA array. Reading goes through the DDS/TGA decoder.
"""

import struct
from pathlib import Path

import numpy as np

from .dds import decode_tga

HEADER = struct.Struct("<BBBHHBHHHHBB")   # id length, colour map, type, map spec (3), x0, y0, w, h, bpp, descriptor


def write_tga(path, rgba):
    """Write ``rgba`` (height, width, 4 uint8, top-down) as an uncompressed
    32-bit TGA, bottom-up as the format stores it, BGRA in the file."""
    rgba = np.asarray(rgba)
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.shape[0] == 0 or rgba.shape[1] == 0:
        raise ValueError("A TGA frame needs an RGBA array of shape (height, width, 4)")
    if rgba.dtype != np.uint8:
        raise ValueError("A TGA frame needs uint8 pixels")
    height, width = rgba.shape[:2]
    if width > 0xFFFF or height > 0xFFFF:
        raise ValueError("TGA dimensions exceed 65535")
    header = HEADER.pack(0, 0, 2, 0, 0, 0, 0, 0, width, height, 32, 8)
    pixels = np.ascontiguousarray(rgba[::-1, :, [2, 1, 0, 3]])
    Path(path).write_bytes(header + pixels.tobytes())


def read_tga(path):
    """A top-down RGBA uint8 array from a 24/32-bit true-colour TGA."""
    return decode_tga(Path(path).read_bytes())
