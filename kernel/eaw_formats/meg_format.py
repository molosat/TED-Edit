"""MEG V1 archive reader/writer (Empire at War / Forces of Corruption).

Format #1 (verified from shipped bytes + meg-editor MegaFile.cs):
  header:   u32 FilenameCount, u32 FileInfoCount (equal)
  names:    FilenameCount x [u16 length, ASCII bytes]   (no terminator)
  fileinfo: FileInfoCount  x 20 bytes: u32 crc, u32 recordIndex, u32 size,
            u32 offset, u32 nameIndex
  data:     file contents, sequential, at the recorded offsets
FileInfo is sorted by crc ascending (engine binary-searches it).
first u32 0x8FFFFFFF => encrypted v3 (refused); 0xFFFFFFFF => v2/v3 (unsupported).
"""
from __future__ import annotations
import struct
from dataclasses import dataclass, field
from .crc import eaw_crc32

_U32 = struct.Struct("<I")
_U16 = struct.Struct("<H")
_REC = struct.Struct("<IIIII")  # crc, recordIndex, size, offset, nameIndex
_ENC_V3 = 0x8FFFFFFF
_V23 = 0xFFFFFFFF


class MegError(Exception):
    """Raised on malformed/truncated/unsupported MEG data."""


@dataclass(frozen=True)
class MegEntry:
    name: str
    crc: int
    size: int
    offset: int
    name_index: int


@dataclass
class MegArchive:
    entries: list[MegEntry]
    _data: bytes = field(repr=False)

    def read(self, entry: MegEntry) -> bytes:
        end = entry.offset + entry.size
        if end > len(self._data):
            raise MegError(
                f"entry '{entry.name}' claims bytes {entry.offset}-{end} "
                f"but archive is only {len(self._data)} bytes"
            )
        return self._data[entry.offset:end]

    def names(self) -> list[str]:
        return [e.name for e in self.entries]


def parse(data: bytes) -> MegArchive:
    if len(data) < 8:
        raise MegError(f"too small to be a MEG ({len(data)} bytes)")
    first = _U32.unpack_from(data, 0)[0]
    if first == _ENC_V3:
        raise MegError("encrypted v3 MEG is not supported (refused)")
    if first == _V23:
        raise MegError("v2/v3 MEG read not supported (EaW/FoC ship V1)")
    num_names = first
    num_files = _U32.unpack_from(data, 4)[0]
    pos = 8
    names: list[str] = []
    for _ in range(num_names):
        if pos + 2 > len(data):
            raise MegError(f"truncated filename table at 0x{pos:X}")
        (ln,) = _U16.unpack_from(data, pos)
        pos += 2
        if pos + ln > len(data):
            raise MegError(f"truncated filename body at 0x{pos:X}")
        try:
            names.append(data[pos : pos + ln].decode("ascii"))
        except UnicodeDecodeError as e:
            raise MegError(f"non-ASCII filename at 0x{pos:X}") from e
        pos += ln
    entries: list[MegEntry] = []
    for _ in range(num_files):
        if pos + 20 > len(data):
            raise MegError(f"truncated fileinfo table at 0x{pos:X}")
        crc, _ridx, size, off, nidx = _REC.unpack_from(data, pos)
        pos += 20
        if nidx >= len(names):
            raise MegError(f"nameIndex {nidx} out of range")
        entries.append(MegEntry(names[nidx], crc, size, off, nidx))
    return MegArchive(entries, data)


def build(files: list[tuple[str, bytes]]) -> bytes:
    """Serialize files=[(internal_name, data)] into a V1 MEG (bytes).

    Entries are sorted by CRC ascending (tie-break by name) for a stable,
    engine-valid layout; the filename table is written in that same order and
    nameIndex == recordIndex == position.
    """
    items = []
    for name, data in files:
        try:
            crc = eaw_crc32(name)
        except UnicodeEncodeError as e:
            raise MegError(f"non-ASCII filename {name!r} cannot be packed") from e
        items.append((crc, name, data))
    items.sort(key=lambda t: (t[0], t[1]))
    n = len(items)
    name_tab = bytearray()
    for _crc, name, _data in items:
        nb = name.encode("ascii")
        name_tab += _U16.pack(len(nb)) + nb
    data_start = 8 + len(name_tab) + 20 * n
    fileinfo = bytearray()
    blob = bytearray()
    offset = data_start
    for i, (crc, _name, data) in enumerate(items):
        fileinfo += _REC.pack(crc, i, len(data), offset, i)
        blob += data
        offset += len(data)
    return _U32.pack(n) + _U32.pack(n) + bytes(name_tab) + bytes(fileinfo) + bytes(blob)
