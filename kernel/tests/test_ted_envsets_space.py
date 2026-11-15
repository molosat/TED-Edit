"""Fresh-space environment collections retain fog mirrors without inventing terrain."""
import struct
from collections.abc import Callable

import pytest

from eaw_formats import ted_envsets as env
from eaw_formats.ted_blank import build_new_land, build_new_space
from eaw_formats.ted_format import ChunkNode, MiniNode, RawBody, TedFile, mini_span, parse
from ted_fixtures import chunk, fog_blob
from test_ted_envsets import ENV, LIST, TPROPS, cells, record


CHUNK_HEADER_BYTES = 8
SIZE_WORD_OFFSET_BYTES = 4
SIZE_MASK = 0x7FFFFFFF
CONTAINER_FLAG = 0x80000000
IMPORTED_WEATHER = 3
IMPORTED_MASK = 1 << IMPORTED_WEATHER


def _replace_space_collection(raw: bytes, tee: bytes, fog: bytes, mask: int) -> bytes:
    """Independent source-span splices include all three changed ancestor sizes."""
    ted: TedFile = parse(raw)
    listing: ChunkNode = ted.find_all(LIST)[0]
    fog_node: ChunkNode = ted.find_all(ENV + (("c", 2),))[0]
    mask_node: MiniNode = ted.find_all((("c", 0), ("m", 4)))[0]
    old_list_bytes: int = listing.src_span.length - CHUNK_HEADER_BYTES
    delta: int = len(tee) - old_list_bytes
    edits: list[tuple[int, int, bytes]] = [
        (listing.src_span.offset + CHUNK_HEADER_BYTES,
         listing.src_span.offset + listing.src_span.length, tee),
        (fog_node.src_span.offset + CHUNK_HEADER_BYTES,
         fog_node.src_span.offset + fog_node.src_span.length, fog),
    ]
    header: ChunkNode = ted.find_all((("c", 0),))[0]
    mask_offset: int = mini_span(header, mask_node).offset + 2
    edits.append((mask_offset, mask_offset + len(mask_node.payload), struct.pack("<I", mask)))
    for node in (listing, ted.find_all(ENV)[0], ted.find_all((("c", 1),))[0]):
        offset: int = node.src_span.offset + SIZE_WORD_OFFSET_BYTES
        word: int = struct.unpack_from("<I", raw, offset)[0]
        new_word: int = ((word & SIZE_MASK) + delta) | (word & CONTAINER_FLAG)
        edits.append((offset, offset + SIZE_WORD_OFFSET_BYTES, struct.pack("<I", new_word)))
    expected: bytes = raw
    for start, end, replacement in sorted(edits, reverse=True):
        expected = expected[:start] + replacement + expected[end:]
    return expected


def test_fresh_space_exports_and_reimports_exact_environment() -> None:
    raw: bytes = build_new_space()
    listing: ChunkNode = parse(raw).find_all(LIST)[0]
    expected: bytes = raw[listing.src_span.offset + CHUNK_HEADER_BYTES:
                          listing.src_span.offset + listing.src_span.length]
    assert env.env_count(raw) == 1 and env.current_env(raw) == 0
    assert env.export_tee(raw) == expected
    assert env.load_tee(raw, expected) == raw


def test_space_load_replaces_verbatim_and_refreshes_only_existing_fog_mirrors() -> None:
    raw: bytes = build_new_space()
    imported: bytes = record(IMPORTED_WEATHER)
    tee: bytes = chunk(6, imported) + chunk(5, b"")
    values: dict[int, bytes] = cells(imported)
    fog: bytes = fog_blob(color=struct.unpack("<3f", values[0x0F]),
                          enabled=values[0x10][0],
                          start=struct.unpack("<f", values[0x11])[0],
                          end=struct.unpack("<f", values[0x12])[0])
    expected: bytes = _replace_space_collection(raw, tee, fog, IMPORTED_MASK)
    after: bytes = env.load_tee(raw, tee)
    assert after == expected
    assert env.export_tee(after) == tee
    assert env.current_env(after) == 0 and env.env_count(after) == 1
    assert parse(after).find_all(TPROPS) == []
    assert parse(after).to_bytes(use_cache=False) == after


@pytest.mark.parametrize("kind,builder", [("land", build_new_land), ("space", build_new_space)])
def test_fog_layout_validation_stays_strict(kind: str, builder: Callable[[], bytes]) -> None:
    ted: TedFile = parse(builder())
    fog: ChunkNode = ted.find_all(ENV + (("c", 2),))[0]
    assert isinstance(fog.body, RawBody)
    fog.body.payload = b"bad" + fog.body.payload
    with pytest.raises(env.EnvSetRefusal) as error:
        env.load_tee(ted.to_bytes(use_cache=False), chunk(6, record()))
    assert error.value.error_class == "mirror-refused"


def test_land_missing_terrain_mirrors_is_still_refused() -> None:
    ted: TedFile = parse(build_new_land())
    terrain: ChunkNode = ted.find_all((("c", 1), ("c", 0x101)))[0]
    terrain.body.children = [node for node in terrain.body.children if node.type_id != 0]
    raw: bytes = ted.to_bytes(use_cache=False)
    with pytest.raises(env.EnvSetRefusal) as error:
        env.load_tee(raw, chunk(6, record()))
    assert error.value.error_class == "mirror-refused"
