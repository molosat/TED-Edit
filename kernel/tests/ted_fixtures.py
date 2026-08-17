"""Hand-built .ted fixture bytes. No game data, ever.

Deliberately independent of eaw_formats.ted_format: fixtures are assembled
byte-by-byte so their true tree is known by construction, not by parser.
"""
import struct

_CHUNK = struct.Struct("<II")

# Arbitrary terrain-layer type id. The v1 grammar reaches layers through the
# final-position wildcard, so ANY id here must decode.
LAYER_ID = 0x05


def chunk(type_id: int, body: bytes, *, container_bit: bool = False) -> bytes:
    word = len(body) | (0x80000000 if container_bit else 0)
    return _CHUNK.pack(type_id, word) + body


def chunk_with_word(type_id: int, size_word: int, body: bytes) -> bytes:
    """Header with a verbatim size word (for bit-31 / mismatch fixtures)."""
    return _CHUNK.pack(type_id, size_word) + body


def mini(mini_id: int, payload: bytes) -> bytes:
    assert len(payload) <= 255, "mini payload exceeds u8 length field"
    return bytes((mini_id, len(payload))) + payload


def terrain_body(
    *,
    water: bytes = b"WATER0.TGA\x00",
    color: bytes = b"GRASS.TGA\x00",
    normal: bytes = b"GRASSN.TGA\x00",
) -> bytes:
    """terrain-props (0x00, water minis) + layer-list (0x02, one layer)."""
    props = chunk(0x00, mini(29, water))
    layer = chunk(LAYER_ID, mini(12, color) + mini(19, normal))
    return props + chunk(0x02, layer)


def wrapped_map() -> bytes:
    """Terrain wrapped under the 0x01 body wrapper."""
    return chunk(0x01, chunk(0x101, terrain_body()))


def direct_root_map() -> bytes:
    """Terrain chunk 0x101 directly at the root."""
    return chunk(0x101, terrain_body())
