"""EaW/FoC path CRC32 — standard CRC-32 over the UPPERCASED path.

Verified vs meg-editor MegaFile.cs: poly 0xEDB88320, init/xorout 0xFFFFFFFF
(== zlib's CRC-32). The engine uppercases the path before hashing and does
NOT normalize backslashes. Confirmed against shipped CRCs in test_real_files.
"""
import zlib


def eaw_crc32(path: str) -> int:
    """CRC32 the MEG/.dat tables key on: zlib CRC-32 of the uppercased path."""
    return zlib.crc32(path.upper().encode("ascii")) & 0xFFFFFFFF
