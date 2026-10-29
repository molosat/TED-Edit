"""Hand-built PNG files for the greyscale readers' refusal cases (Phase 8 M7):
zlib, filter 0 on every row, one IDAT. Qt's writer cannot produce most of
these (palette, grey with alpha, 16-bit colour, a tRNS chunk)."""

import struct
import zlib

import numpy as np

SIGNATURE = b"\x89PNG\r\n\x1a\n"
CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def ihdr(width, height, depth, colour_type, interlace=0) -> bytes:
    return chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, colour_type, 0, 0, interlace))


def png_bytes(rows, *, colour_type=0, depth=8, extra_chunks=()) -> bytes:
    """``rows`` is (h, w) or (h, w, channels) of sample values; depth 8 or 16
    (or 1-4 for grey, packed by hand)."""
    rows = np.asarray(rows)
    height, width = rows.shape[:2]
    channels = CHANNELS[colour_type]
    samples = rows.reshape(height, width * channels)
    lines = []
    for row in samples:
        if depth == 16:
            data = row.astype(">u2").tobytes()
        elif depth == 8:
            data = row.astype("u1").tobytes()
        else:
            bits = "".join(format(int(v), f"0{depth}b") for v in row)
            bits += "0" * (-len(bits) % 8)
            data = int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""
        lines.append(b"\0" + data)
    body = b"".join(chunk(kind, data) for kind, data in extra_chunks)
    return (SIGNATURE + ihdr(width, height, depth, colour_type) + body
            + chunk(b"IDAT", zlib.compress(b"".join(lines))) + chunk(b"IEND", b""))
