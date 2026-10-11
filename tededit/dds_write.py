"""NumPy BC3/DXT5 compressor and legacy DDS writer, independent of the kernel."""

from pathlib import Path
import struct

import numpy as np


def _rgba(image):
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4 or 0 in image.shape:
        raise ValueError("Expected a nonempty uint8 (h, w, 4) RGBA image")
    return image


def _pack565(rgb):
    quantized = np.rint(rgb * np.array([31, 63, 31]) / 255).astype(np.uint16)
    return (quantized[..., 0] << 11) | (quantized[..., 1] << 5) | quantized[..., 2]


def _unpack565(values):
    r, g, b = (values >> 11) & 31, (values >> 5) & 63, values & 31
    return np.stack(((r << 3) | (r >> 2), (g << 2) | (g >> 4),
                     (b << 3) | (b >> 2)), axis=-1).astype(np.float32)


def encode_dxt5(rgba: np.ndarray) -> bytes:
    """Compress all 4x4 blocks in a batch using principal-axis RGB endpoints.

    BC3 stores RGB565 endpoints, so arbitrary flat RGB values are quantized;
    flat colours representable in RGB565 and flat alpha values are exact.
    """
    rgba = _rgba(rgba)
    h, w = rgba.shape[:2]
    if h % 4 or w % 4:
        raise ValueError("DXT5 block dimensions must be multiples of 4")
    blocks = rgba.reshape(h // 4, 4, w // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)
    rgb = blocks[..., :3].astype(np.float32)
    centred = rgb - rgb.mean(axis=1, keepdims=True)
    covariance = np.einsum("npi,npj->nij", centred, centred)
    _, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, :, -1]
    projection = np.einsum("npi,ni->np", centred, axis)
    rows = np.arange(len(blocks))
    a = _pack565(rgb[rows, projection.argmax(axis=1)])
    b = _pack565(rgb[rows, projection.argmin(axis=1)])
    c0, c1 = np.maximum(a, b), np.minimum(a, b)
    p0, p1 = _unpack565(c0), _unpack565(c1)
    palette = np.stack((p0, p1, np.floor((2 * p0 + p1) / 3),
                        np.floor((p0 + 2 * p1) / 3)), axis=1)
    error = ((rgb[:, :, None] - palette[:, None]) ** 2).sum(axis=-1)
    selectors = error.argmin(axis=2).astype(np.uint32)
    colour_bits = np.sum(selectors << (2 * np.arange(16, dtype=np.uint32)),
                         axis=1, dtype=np.uint32)

    alpha = blocks[..., 3].astype(np.int32)
    a0, a1 = alpha.max(axis=1), alpha.min(axis=1)
    ap = np.empty((len(blocks), 8), dtype=np.int32)
    ap[:, 0], ap[:, 1] = a0, a1
    weights = np.arange(1, 7)
    ap[:, 2:] = ((7 - weights) * a0[:, None] + weights * a1[:, None]) // 7
    # Equal endpoints use the six-value BC3 mode; selector zero is still exact.
    equal = a0 == a1
    ap[equal, 6], ap[equal, 7] = 0, 255
    ai = np.abs(alpha[:, :, None] - ap[:, None]).argmin(axis=2).astype(np.uint64)
    alpha_bits = np.sum(ai << (3 * np.arange(16, dtype=np.uint64)), axis=1, dtype=np.uint64)

    out = np.empty((len(blocks), 16), dtype=np.uint8)
    out[:, 0], out[:, 1] = a0, a1
    out[:, 2:8] = ((alpha_bits[:, None] >> (8 * np.arange(6, dtype=np.uint64))) & 255)
    out[:, 8:10] = c0.astype("<u2").view(np.uint8).reshape(-1, 2)
    out[:, 10:12] = c1.astype("<u2").view(np.uint8).reshape(-1, 2)
    out[:, 12:16] = colour_bits.astype("<u4").view(np.uint8).reshape(-1, 4)
    return out.tobytes()


def build_mips(rgba: np.ndarray) -> list[np.ndarray]:
    """Box-average each mip down to 1x1, including odd trailing rows/columns."""
    image = _rgba(rgba).copy()
    levels = [image]
    while image.shape[:2] != (1, 1):
        h, w = image.shape[:2]
        nh, nw = max(1, h // 2), max(1, w // 2)
        ys = np.linspace(0, h, nh + 1, dtype=int)
        xs = np.linspace(0, w, nw + 1, dtype=int)
        total = np.add.reduceat(image.astype(np.float32), ys[:-1], axis=0)
        total = np.add.reduceat(total, xs[:-1], axis=1)
        count = np.diff(ys)[:, None, None] * np.diff(xs)[None, :, None]
        image = np.ascontiguousarray(np.rint(total / count), dtype=np.uint8)
        levels.append(image)
    return levels


def write_dds(path, levels, fmt: str = "DXT5") -> bytes:
    """Write RGBA mip levels to path, or return DDS bytes when path is None.

    Small/non-block-aligned mips are edge-padded for BC3 storage; their header
    dimensions remain unchanged. Partial mip chains are allowed.
    """
    if fmt != "DXT5":
        raise ValueError("Only DXT5 output is supported")
    levels = [_rgba(level) for level in levels]
    if not levels:
        raise ValueError("At least one mip level is required")
    h, w = levels[0].shape[:2]
    expected = (h, w)
    payload = []
    for i, level in enumerate(levels):
        if level.shape[:2] != expected or (i and levels[i - 1].shape[:2] == (1, 1)):
            raise ValueError("Invalid mip dimensions or too many mip levels")
        lh, lw = expected
        padded = np.pad(level, ((0, (-lh) % 4), (0, (-lw) % 4), (0, 0)), mode="edge")
        payload.append(encode_dxt5(padded))
        expected = (max(1, lh // 2), max(1, lw // 2))
    header = [0] * 31
    header[:7] = [124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000,
                  h, w, len(payload[0]), 0, len(levels)]
    header[18:21] = [32, 4, struct.unpack("<I", b"DXT5")[0]]
    header[26] = 0x1000 | (0x8 | 0x400000 if len(levels) > 1 else 0)
    data = b"DDS " + struct.pack("<31I", *header) + b"".join(payload)
    if path is not None:
        Path(path).write_bytes(data)
    return data
