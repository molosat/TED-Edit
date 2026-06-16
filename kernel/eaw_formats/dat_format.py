"""MasterTextFile .dat reader (single-language string table).

Verified vs string-editor stringlist.cpp:
  header:  u32 count
  desc:    count x 12 bytes: u32 crc(ANSI key), u32 lenValue(chars), u32 lenName(bytes)
  data:    all VALUES (UTF-16LE) concatenated, then all NAMES (cp1252 ANSI)
Keys are ANSI, NOT uppercased before CRC; values are UTF-16LE. One file = one language.
"""
from __future__ import annotations
import struct
from dataclasses import dataclass

_U32 = struct.Struct("<I")
_DESC = struct.Struct("<III")  # crc, lenValue(chars), lenName(bytes)


class DatError(Exception):
    """Raised on malformed/truncated .dat data."""


@dataclass(frozen=True)
class DatEntry:
    key: str
    value: str
    crc: int


def parse(data: bytes) -> list[DatEntry]:
    if len(data) < 4:
        raise DatError("too small to be a MasterTextFile .dat")
    (count,) = _U32.unpack_from(data, 0)
    pos = 4
    descs = []
    for _ in range(count):
        if pos + 12 > len(data):
            raise DatError(f"truncated DESC table at 0x{pos:X}")
        descs.append(_DESC.unpack_from(data, pos))
        pos += 12
    vpos = pos
    values = []
    for _crc, lv, _ln in descs:
        nbytes = lv * 2
        if vpos + nbytes > len(data):
            raise DatError(f"truncated value data at 0x{vpos:X}")
        values.append(data[vpos : vpos + nbytes].decode("utf-16-le"))
        vpos += nbytes
    npos = vpos
    out: list[DatEntry] = []
    for (crc, _lv, ln), val in zip(descs, values):
        if npos + ln > len(data):
            raise DatError(f"truncated name data at 0x{npos:X}")
        key = data[npos : npos + ln].decode("cp1252")
        npos += ln
        out.append(DatEntry(key, val, crc))
    return out
