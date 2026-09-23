"""Reader for DATA\\ART\\TEXTURES\\*.MTD ("Mega Texture Directory") atlas
directories.

An .mtd file is the directory for a packed texture ATLAS (e.g. the
MT_CommandBar mega-texture): for every source icon/texture baked into the
atlas it records the icon's name and its rectangle within the atlas image.

Format (verified against shipped MT_CommandBar.mtd files; a community spec
citing an 85-byte record is wrong -- the real stride is 81 bytes):
    offset 0x00: count (uint32 LE) -- number of records
    then `count` fixed 81-byte records:
        +0x00: name   64 bytes, zero-padded, INCLUDING the file extension
               (e.g. "ADVANCE_BUILD_BUTTON.TGA"); names may contain spaces
        +0x40: x      uint32 LE
        +0x44: y      uint32 LE
        +0x48: width  uint32 LE
        +0x4C: height uint32 LE
        +0x50: alpha  uint8

Packed members conventionally carry a 1-pixel border in the atlas image
(the rectangle is placed 1px inset from its neighbors) so bilinear filtering
at the atlas's mip levels does not bleed one icon's edge into the next; this
reader does not need to know that to decode the directory, but it explains
why `w`/`h` are usually a couple of pixels smaller than the source art.

Name decoding tries ASCII first (the overwhelmingly common case), then
UTF-8, then latin-1 (which always succeeds) -- a name is data recovered from
the file, not something to raise on and lose. Unlike an earlier reference
implementation, this reader does NOT force names to uppercase: it returns
the bytes on disk, verbatim after NUL-trimming and stripping, so a caller
that needs case-insensitive matching does its own `.upper()`/`.lower()` at
the comparison site instead of losing the original spelling here.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

_HEADER = struct.Struct("<I")
_RECORD = struct.Struct("<IIIIB")  # x, y, w, h, alpha
_RECORD_SIZE = 81
_NAME_SIZE = 64


class MtdError(Exception):
    """Raised on malformed/truncated/unrecognized .mtd data."""


@dataclass(frozen=True)
class MtdMember:
    name: str
    x: int
    y: int
    w: int
    h: int
    alpha: int


def _decode_name(raw: bytes) -> str:
    head = raw.split(b"\x00", 1)[0]
    for encoding in ("ascii", "utf-8", "latin-1"):
        try:
            return head.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    raise AssertionError("unreachable: latin-1 decodes any byte string")  # pragma: no cover


def parse(data: bytes) -> list[MtdMember]:
    """Parse the bytes of a .mtd atlas directory into its member records.

    Raises `MtdError` if the file is too short to hold the count field, or
    if the body is not exactly `count` whole 81-byte records -- either a
    truncated/corrupt file or a different (non-command-bar) .mtd dialect
    this reader does not know how to decode; it deliberately refuses rather
    than decoding a misaligned layout into garbage members.
    """
    if len(data) < _HEADER.size:
        raise MtdError(f"too small to hold the record count ({len(data)} byte(s))")
    (count,) = _HEADER.unpack_from(data, 0)
    body = len(data) - _HEADER.size
    if body != _RECORD_SIZE * count:
        raise MtdError(
            f"size mismatch: header count {count} implies {_RECORD_SIZE * count} body "
            f"byte(s), got {body} (truncated file, or a non-81-byte-record .mtd dialect)"
        )
    out = []
    for i in range(count):
        off = _HEADER.size + _RECORD_SIZE * i
        name = _decode_name(data[off:off + _NAME_SIZE])
        x, y, w, h, alpha = _RECORD.unpack_from(data, off + _NAME_SIZE)
        out.append(MtdMember(name, x, y, w, h, alpha))
    return out
