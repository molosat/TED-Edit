"""Smoke tests for the hand-built .ted byte builders."""
import struct

from ted_fixtures import chunk, chunk_with_word, direct_root_map, mini, wrapped_map


def test_chunk_layout():
    b = chunk(0x101, b"\xAA\xBB", container_bit=True)
    type_id, word = struct.unpack_from("<II", b, 0)
    assert type_id == 0x101
    assert word == 0x80000002          # bit 31 set, length 2
    assert b[8:] == b"\xAA\xBB"


def test_chunk_with_word_is_verbatim():
    b = chunk_with_word(0x13, 0x80000001, b"\xAA")
    assert struct.unpack_from("<II", b, 0)[1] == 0x80000001


def test_mini_layout():
    m = mini(12, b"GRASS.TGA\x00")
    assert m[0] == 12 and m[1] == 10 and m[2:] == b"GRASS.TGA\x00"


def test_maps_share_terrain_bytes():
    w, d = wrapped_map(), direct_root_map()
    # the wrapped map is exactly the direct-root map re-wrapped in an 0x01 chunk
    assert w[16:] == d[8:]
