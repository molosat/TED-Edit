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
        names.append(data[pos : pos + ln].decode("ascii"))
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
