"""Small, kernel-independent DDS/TGA readers returning top-origin uint8 RGBA.

Only the top DDS mip of a single 2D image is read. BC blocks are decoded in
NumPy batches; TGA RLE iterates packets, never individual pixels.
"""

import struct

import numpy as np


class DdsError(ValueError):
    """Unsupported or malformed texture (also used by the companion TGA reader)."""


def _need(data: bytes, end: int, description: str) -> None:
    if len(data) < end:
        raise DdsError(f"Truncated {description}: need {end} bytes, got {len(data)}")


def _rgb565(values: np.ndarray) -> np.ndarray:
    r, g, b = (values >> 11) & 31, (values >> 5) & 63, values & 31
    return np.stack(((r << 3) | (r >> 2), (g << 2) | (g >> 4),
                     (b << 3) | (b >> 2)), axis=-1).astype(np.uint16)


def _decode_blocks(data: bytes, offset: int, w: int, h: int, kind: str) -> np.ndarray:
    bw, bh = (w + 3) // 4, (h + 3) // 4
    size = 8 if kind == "DXT1" else 16
    _need(data, offset + bw * bh * size, f"{kind} top mip")
    blocks = np.frombuffer(data, np.uint8, count=bw * bh * size, offset=offset).reshape(-1, size)
    colours = np.ascontiguousarray(blocks[:, -8:])
    endpoints = colours[:, :4].copy().view("<u2").reshape(-1, 2)
    c0, c1 = _rgb565(endpoints[:, 0]), _rgb565(endpoints[:, 1])
    palette = np.full((len(blocks), 4, 4), 255, dtype=np.uint16)
    palette[:, 0, :3], palette[:, 1, :3] = c0, c1
    palette[:, 2, :3] = (2 * c0 + c1) // 3
    palette[:, 3, :3] = (c0 + 2 * c1) // 3
    if kind == "DXT1":
        punch = endpoints[:, 0] <= endpoints[:, 1]
        palette[punch, 2, :3] = (c0[punch] + c1[punch]) // 2
        palette[punch, 3] = 0
    bits = colours[:, 4:].copy().view("<u4").reshape(-1)
    selectors = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    pixels = palette[np.arange(len(blocks))[:, None], selectors].astype(np.uint8)
    if kind == "DXT3":
        alpha = blocks[:, :8].copy().view("<u8").reshape(-1)
        pixels[..., 3] = ((alpha[:, None] >> (4 * np.arange(16, dtype=np.uint64))) & 15) * 17
    elif kind == "DXT5":
        a0, a1 = blocks[:, 0].astype(np.uint16), blocks[:, 1].astype(np.uint16)
        ap = np.empty((len(blocks), 8), dtype=np.uint16)
        ap[:, 0], ap[:, 1] = a0, a1
        eight = a0 > a1
        weights = np.arange(1, 7, dtype=np.uint16)
        ap[eight, 2:] = ((7 - weights) * a0[eight, None] + weights * a1[eight, None]) // 7
        weights = np.arange(1, 5, dtype=np.uint16)
        ap[~eight, 2:6] = ((5 - weights) * a0[~eight, None] + weights * a1[~eight, None]) // 5
        ap[~eight, 6], ap[~eight, 7] = 0, 255
        alpha_bits = np.sum(blocks[:, 2:8].astype(np.uint64)
                            << (8 * np.arange(6, dtype=np.uint64)), axis=1, dtype=np.uint64)
        ai = (alpha_bits[:, None] >> (3 * np.arange(16, dtype=np.uint64))) & 7
        pixels[..., 3] = ap[np.arange(len(blocks))[:, None], ai]
    return np.ascontiguousarray(pixels.reshape(bh, bw, 4, 4, 4)
                               .transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)[:h, :w])


def decode_dds(data: bytes) -> np.ndarray:
    """Decode BC1/2/3 or masked 24/32-bit RGB DDS, rejecting other resources."""
    _need(data, 128, "DDS header")
    if data[:4] != b"DDS ":
        raise DdsError("Invalid DDS magic")
    header = struct.unpack_from("<31I", data, 4)
    if header[0] != 124 or header[18] != 32:
        raise DdsError("Invalid DDS header or pixel-format size")
    flags, h, w, pitch, depth = header[1:6]
    if not w or not h:
        raise DdsError("DDS dimensions must be positive")
    if depth > 1 or header[27] & (0xFE00 | 0x200000):
        raise DdsError("DDS cubemaps and volume textures are unsupported")
    pf_flags, fourcc, bpp, *masks = header[19:26]
    offset = 128
    if pf_flags & 4:
        kind = struct.pack("<I", fourcc).decode("ascii", errors="replace")
        if kind == "DX10":
            _need(data, 148, "DDS DX10 header")
            fmt, dimension, misc, array_size, alpha_mode = struct.unpack_from("<5I", data, 128)
            if dimension != 3 or array_size != 1 or misc & 4:
                raise DdsError("DX10 DDS must be a single non-cubemap 2D texture")
            if alpha_mode & 7 not in (0, 1, 3):
                raise DdsError("DX10 premultiplied/custom alpha is unsupported")
            kind = {71: "DXT1", 74: "DXT3", 77: "DXT5"}.get(fmt)
            if kind is None:
                raise DdsError(f"Unsupported DX10 DDS format {fmt}; expected BC1/BC2/BC3 UNORM")
            offset = 148
        if kind not in ("DXT1", "DXT3", "DXT5"):
            raise DdsError(f"Unsupported DDS FourCC {kind!r}")
        return _decode_blocks(data, offset, w, h, kind)
    if not pf_flags & 0x40 or bpp not in (24, 32):
        raise DdsError("Unsupported DDS pixel format; expected 24/32-bit masked RGB")
    if pf_flags & ~(0x40 | 1):
        raise DdsError("Unsupported DDS pixel-format flags")
    rmask, gmask, bmask, amask = masks
    # Byte-aligned channel masks cover BGR(A/X), and RGB layouts described by masks.
    channels = [rmask, gmask, bmask] + ([amask] if pf_flags & 1 else [])
    allowed = {0xFF << (8 * i) for i in range(bpp // 8)}
    if any(m not in allowed for m in channels) or len(set(channels)) != len(channels):
        raise DdsError("Unsupported DDS channel masks; expected distinct 8-bit channels")
    row_bytes = w * (bpp // 8)
    stride = pitch if flags & 8 else row_bytes
    if stride < row_bytes:
        raise DdsError("DDS row pitch is smaller than the pixel row")
    _need(data, offset + stride * h, "DDS RGB top mip")
    rows = np.frombuffer(data, np.uint8, count=stride * h, offset=offset).reshape(h, stride)
    raw = rows[:, :row_bytes].reshape(h, w, bpp // 8)
    out = np.full((h, w, 4), 255, dtype=np.uint8)
    for c, mask in enumerate(channels):
        out[..., c] = raw[..., (mask.bit_length() - 8) // 8]
    return out


def decode_tga(data: bytes) -> np.ndarray:
    """Decode uncompressed/RLE 24/32-bit true-colour TGA, respecting both origins."""
    _need(data, 18, "TGA header")
    id_length, colour_map, kind = data[:3]
    w, h, depth, descriptor = struct.unpack_from("<HHBB", data, 12)
    if colour_map or kind not in (2, 10) or depth not in (24, 32):
        raise DdsError("Unsupported TGA; expected type 2/10 true-colour 24/32-bit without colour map")
    if not w or not h or descriptor & 0xC0:
        raise DdsError("Invalid TGA dimensions or unsupported interleaving")
    if descriptor & 15 not in ((0, 8) if depth == 32 else (0,)):
        raise DdsError("Unsupported TGA alpha depth")
    offset, count, size = 18 + id_length, w * h, depth // 8
    _need(data, offset, "TGA image ID")
    if kind == 2:
        _need(data, offset + count * size, "TGA pixels")
        pixels = np.frombuffer(data, np.uint8, count=count * size, offset=offset).reshape(count, size)
    else:
        # Each packet expands via slice assignment, including packets crossing rows.
        pixels = np.empty((count, size), dtype=np.uint8)
        cursor = 0
        while cursor < count:
            _need(data, offset + 1, "TGA RLE packet")
            packet = data[offset]
            offset += 1
            run = (packet & 127) + 1
            if cursor + run > count:
                raise DdsError("TGA RLE packet exceeds image dimensions")
            length = size if packet & 128 else run * size
            _need(data, offset + length, "TGA RLE payload")
            pixels[cursor:cursor + run] = np.frombuffer(data, np.uint8, count=length, offset=offset).reshape(-1, size)
            offset += length
            cursor += run
    out = np.full((count, 4), 255, dtype=np.uint8)
    out[:, :3] = pixels[:, 2::-1]
    if size == 4:
        out[:, 3] = pixels[:, 3]
    out = out.reshape(h, w, 4)
    if not descriptor & 0x20:
        out = out[::-1]
    if descriptor & 0x10:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)
