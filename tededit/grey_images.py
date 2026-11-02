"""Greyscale images for import and export (Phase 8 X7), Qt-free except
inside ``read_png``.

- ``read_png`` checks the PNG header itself, then lets Qt (libpng) decode
  and requires the decoded format the header promises, so a file Qt would
  convert (16-bit to 8-bit, a tRNS chunk to ARGB) is refused, never read
  approximately.
- ``read_r16`` reads little-endian unsigned 16-bit samples, top row first.
- ``encode_png16`` and ``encode_r16`` write grey 16-bit files with the
  standard library only.
- ``resample`` is corner-aligned bilinear: pixel (0, 0) lands on the
  target's first vertex and the last pixel on its last. Rows stay top
  first; callers flip into grid order.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIGNATURE = b"\x89PNG\r\n\x1a\n"
HEADER_BYTES = 33            # signature, IHDR length and type, 13 data bytes, CRC
MAX_SIDE = 16384
MAX_PIXELS = 8192 * 8192
MIN_SIDE = 2
R16_SUFFIXES = (".r16", ".raw")
PNG_SUFFIXES = (".png",)


class ImageRefused(ValueError):
    """The image cannot be read exactly; the text names the reason."""


@dataclass(frozen=True)
class PngHeader:
    width: int
    height: int
    bit_depth: int
    colour_type: int
    interlace: int


@dataclass(frozen=True, eq=False)
class GreyImage:
    """Grey samples, top row first: uint8 (bits 8) or uint16 (bits 16)."""
    values: np.ndarray
    bits: int
    name: str

    @property
    def maximum(self) -> int:
        return (1 << self.bits) - 1


@dataclass(frozen=True, eq=False)
class R16Samples:
    """R16 samples before their shape is known (one dimension)."""
    samples: np.ndarray
    name: str

    @property
    def count(self) -> int:
        return int(self.samples.size)

    def square_side(self) -> int | None:
        side = math.isqrt(self.count)
        return side if side * side == self.count and side >= MIN_SIDE else None


def _check_size(width, height):
    if width < MIN_SIDE or height < MIN_SIDE:
        raise ImageRefused(f"The image size {width} × {height} is too small: at least 2 × 2")
    if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
        raise ImageRefused(f"The image is too large ({width} × {height}): at most {MAX_SIDE} per side "
                           f"and {MAX_PIXELS} pixels")


def png_header(head: bytes) -> PngHeader:
    """The IHDR of a PNG's first 33 bytes, checked: grey 8 or 16, or 8-bit
    RGB or RGBA (judged per pixel after decoding)."""
    if head[:8] != SIGNATURE[:len(head)]:
        raise ImageRefused("The file is not a PNG")
    if len(head) < HEADER_BYTES:
        raise ImageRefused("The PNG is truncated")
    length, kind = struct.unpack(">I4s", head[8:16])
    if kind != b"IHDR" or length != 13:
        raise ImageRefused("The PNG's first chunk is not IHDR")
    if zlib.crc32(head[12:29]) & 0xFFFFFFFF != struct.unpack(">I", head[29:33])[0]:
        raise ImageRefused("The PNG's IHDR is damaged (CRC mismatch)")
    width, height, depth, colour, compression, filtering, interlace = struct.unpack(">IIBBBBB", head[16:29])
    if width == 0 or height == 0:
        raise ImageRefused(f"The PNG's size {width} × {height} is not valid")
    if compression != 0 or filtering != 0 or interlace not in (0, 1):
        raise ImageRefused("The PNG's header uses an unknown compression, filter or interlace method")
    if colour == 3:
        raise ImageRefused("The PNG is a palette image: save it as greyscale")
    if colour == 4:
        raise ImageRefused("The PNG is grey with alpha: save it as greyscale without alpha")
    if colour in (2, 6):
        if depth != 8:
            raise ImageRefused(f"The PNG is {depth}-bit colour: save it as 16-bit greyscale")
    elif colour == 0:
        if depth not in (8, 16):
            raise ImageRefused(f"The PNG's bit depth {depth} is not supported: use 8 or 16")
    else:
        raise ImageRefused(f"The PNG's colour type {colour} is not valid")
    _check_size(width, height)
    return PngHeader(width, height, depth, colour, interlace)


def _plane(image, dtype, channels):
    """The decoded image's samples, (h, w) or (h, w, channels), copied."""
    height, width = image.height(), image.width()
    item = np.dtype(dtype).itemsize
    line = image.bytesPerLine()
    flat = np.frombuffer(image.constBits(), dtype=np.uint8, count=line * height)
    rows = flat.reshape(height, line)[:, :width * channels * item]
    values = np.ascontiguousarray(rows).view(dtype).reshape(height, width, channels)
    return values[:, :, 0].copy() if channels == 1 else values.copy()


def read_png(path) -> GreyImage:
    path = Path(path)
    try:
        with path.open("rb") as source:
            head = source.read(HEADER_BYTES)
    except OSError as error:
        raise ImageRefused(f"The file could not be read: {error.strerror or error}") from None
    header = png_header(head)
    from PySide6.QtGui import QImage
    image = QImage(str(path))
    if image.isNull():
        raise ImageRefused("The PNG could not be decoded (damaged or truncated data)")
    if (image.width(), image.height()) != (header.width, header.height):
        raise ImageRefused("The PNG was decoded as another format (its size changed)")
    fmt = QImage.Format
    expected = {(0, 16): fmt.Format_Grayscale16, (0, 8): fmt.Format_Grayscale8,
                (2, 8): fmt.Format_RGB32, (6, 8): fmt.Format_ARGB32}[(header.colour_type, header.bit_depth)]
    if image.format() != expected:
        raise ImageRefused(f"The PNG was decoded as another format ({image.format().name}), "
                           "so its samples cannot be read exactly")
    if header.colour_type == 0:
        dtype = np.uint16 if header.bit_depth == 16 else np.uint8
        return GreyImage(_plane(image, dtype, 1), header.bit_depth, path.name)
    rgba = image.convertToFormat(fmt.Format_RGBA8888)
    pixels = _plane(rgba, np.uint8, 4)
    red = pixels[:, :, 0]
    if not (np.array_equal(red, pixels[:, :, 1]) and np.array_equal(red, pixels[:, :, 2])):
        raise ImageRefused("The PNG is not greyscale: its red, green and blue differ")
    if not np.all(pixels[:, :, 3] == 255):
        raise ImageRefused("The PNG is not opaque: some pixels have alpha below 255")
    return GreyImage(red.copy(), 8, path.name)


def _check_r16_size(size):
    if not size:
        raise ImageRefused("The R16 file is empty")
    if size % 2:
        raise ImageRefused(f"The R16 file has an odd byte count ({size}): it is not 16-bit samples")
    if size // 2 > MAX_PIXELS:
        raise ImageRefused(f"The R16 file is too large: at most {MAX_PIXELS} samples")


def read_r16(path) -> R16Samples:
    path = Path(path)
    try:
        _check_r16_size(path.stat().st_size)      # before the read: a huge file is never loaded
        data = path.read_bytes()
    except OSError as error:
        raise ImageRefused(f"The file could not be read: {error.strerror or error}") from None
    _check_r16_size(len(data))                    # what was read, should the file have changed
    return R16Samples(np.frombuffer(data, dtype="<u2").astype(np.uint16), path.name)


def shape_r16(samples: R16Samples, width: int = 0) -> GreyImage:
    """The samples as rows of ``width`` (top first), or as a square when the
    width is 0."""
    count = samples.count
    if width <= 0:
        side = samples.square_side()
        if side is None:
            raise ImageRefused(f"{count} samples are not a square: type the width")
        width = side
    if count % width:
        raise ImageRefused(f"The width {width} does not divide the {count} samples")
    height = count // width
    if width < MIN_SIDE or height < MIN_SIDE:
        raise ImageRefused(f"The shape {width} × {height} is too small: each side must be at least 2")
    _check_size(width, height)
    return GreyImage(samples.samples.reshape(height, width), 16, samples.name)


def read_heightfile(path):
    suffix = Path(path).suffix.lower()
    if suffix in PNG_SUFFIXES:
        return read_png(path)
    if suffix in R16_SUFFIXES:
        return read_r16(path)
    raise ImageRefused(f"Unknown height map type {suffix or '(no suffix)'}: use .png, .r16 or .raw")


def _uint16(values) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ImageRefused("The samples must be a non-empty 2-D array")
    if values.dtype == np.uint16:
        return values
    as_float = values.astype(np.float64)
    if (not np.all(np.isfinite(as_float)) or np.any(as_float != np.rint(as_float))
            or as_float.min() < 0 or as_float.max() > 65535):
        raise ImageRefused("The samples must be whole numbers from 0 to 65535")
    return as_float.astype(np.uint16)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode_png16(values) -> bytes:
    """A grey 16-bit PNG (filter 0 on every row, one IDAT), rows top first."""
    samples = _uint16(values)
    height, width = samples.shape
    rows = np.zeros((height, 1 + 2 * width), dtype=np.uint8)
    rows[:, 1:] = samples.astype(">u2").view(np.uint8).reshape(height, 2 * width)
    header = struct.pack(">IIBBBBB", width, height, 16, 0, 0, 0, 0)
    return (SIGNATURE + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
            + _chunk(b"IEND", b""))


def encode_r16(values) -> bytes:
    return _uint16(values).astype("<u2").tobytes()


def _axis(values, size, axis):
    length = values.shape[axis]
    if length == 1:
        return np.repeat(values, size, axis=axis)
    position = np.linspace(0.0, length - 1, size)
    low = np.minimum(np.floor(position).astype(np.intp), length - 1)
    high = np.minimum(low + 1, length - 1)
    frac = position - low
    shape = [1, 1]
    shape[axis] = size
    frac = frac.reshape(shape)
    first = np.take(values, low, axis=axis)
    second = np.take(values, high, axis=axis)
    return first + (second - first) * frac


def resample(values, rows: int, cols: int) -> np.ndarray:
    """Corner-aligned bilinear resample of ``values`` (top first) to
    ``rows`` × ``cols``, float64."""
    if rows < MIN_SIDE or cols < MIN_SIDE:
        raise ImageRefused("The polygon is too small for an image: it must span at least 2 vertices each way")
    data = np.asarray(values, dtype=np.float64)
    return _axis(_axis(data, rows, 0), cols, 1)


def area_downscale(values, max_side: int) -> np.ndarray:
    """``values`` area-averaged by the smallest whole factor that brings both
    sides to at most ``max_side`` (partial edge blocks average what they
    hold), float32."""
    data = np.asarray(values, dtype=np.float64)
    factor = math.ceil(max(data.shape) / max_side)
    if factor <= 1:
        return data.astype(np.float32)
    height, width = data.shape
    row_starts = np.arange(0, height, factor)
    col_starts = np.arange(0, width, factor)
    sums = np.add.reduceat(np.add.reduceat(data, row_starts, axis=0), col_starts, axis=1)
    row_counts = np.diff(np.append(row_starts, height))
    col_counts = np.diff(np.append(col_starts, width))
    return (sums / np.outer(row_counts, col_counts)).astype(np.float32)
