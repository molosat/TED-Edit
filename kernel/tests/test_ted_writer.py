"""Writer, writer bounds, and oracles 1-2."""
import pytest

from eaw_formats import ted_format
from eaw_formats.ted_format import (
    ChunkBody, Grammar, TedWriteError, parse, _parse,
)
from ted_fixtures import (
    FOREIGN_LAYER_ID,
    chunk,
    direct_root_map,
    foreign_wrapped_map,
    mini,
    terrain_body,
    wrapped_map,
)


def test_roundtrip_worked_example():
    data = bytes.fromhex("13 00 00 00 01 00 00 80 AA FF".replace(" ", ""))
    assert parse(data).to_bytes() == data        # ten bytes in, ten bytes out (s5.3)


def test_roundtrip_degraded_bodies():
    for blob in (
        chunk(0x01, chunk(0x101, b"") + b"\xFF"),                    # trailing byte
        bytes.fromhex("01000000" "08000000" "00000000" "FFFFFF7F"),  # double overrun
        bytes.fromhex("01000000" "0A000000" "01010000" "01000000" "AAFF"),
    ):
        assert parse(blob).to_bytes() == blob


def test_mini_payload_256_raises():
    g = Grammar([((("c", 0x0B),), "minis")])
    ted = _parse(chunk(0x0B, mini(7, b"x" * 255)), g)
    assert ted.to_bytes() == chunk(0x0B, mini(7, b"x" * 255))   # 255 is fine
    ted.roots[0].body.minis[0].payload = b"x" * 256              # grow past u8
    with pytest.raises(TedWriteError) as exc:
        ted.to_bytes()
    assert exc.value.path == (("c", 0x0B), ("m", 7))


def test_use_cache_true_returns_source_verbatim():
    data = wrapped_map()
    assert parse(data).to_bytes(use_cache=True) == data


def test_roundtrip_decoded_body_with_bit31_set():
    data = chunk(0x01, chunk(0x101, terrain_body()), container_bit=True)
    ted = parse(data)
    assert isinstance(ted.roots[0].body, ChunkBody)   # it decoded
    assert ted.roots[0].raw_size_word & 0x80000000    # bit 31 present
    assert ted.to_bytes() == data                     # carried verbatim on re-encode


ALL_FIXTURE_BLOBS = [
    wrapped_map(),
    direct_root_map(),
    chunk(0x01, b""),
    chunk(0x42, b"\x02\x00\x00\x00" * 4),
    chunk(0x01, chunk(0x101, b"") + b"\xFF"),
    bytes.fromhex("13000000" "01000080" "AA" "FF"),
    bytes.fromhex("01000000" "08000000" "00000000" "FFFFFF7F"),
    bytes.fromhex("01000000" "0A000000" "01010000" "01000000" "AAFF"),
    chunk(0x101, chunk(0x00, b"") + b"\xFF"),
    chunk(0x13, b"") + b"\xEE\xEE\xEE",
    chunk(0x01, chunk(0x101, b"\xAA") + chunk(0x101, b"\xBB")),
]


@pytest.mark.parametrize("blob", ALL_FIXTURE_BLOBS, ids=range(len(ALL_FIXTURE_BLOBS)))
def test_oracle1_forced_reencode_identity(blob):
    # caching disabled: the writer must rebuild every byte from the tree (s7.1)
    assert parse(blob).to_bytes(use_cache=False) == blob


def test_oracle2_same_length_mutation_localises():
    data = foreign_wrapped_map()
    ted = parse(data)
    (layer,) = ted.find_all((("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", FOREIGN_LAYER_ID)))
    (color,) = ted.find_all(
        (("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", FOREIGN_LAYER_ID), ("m", 12)))
    assert color.payload == b"GRASS.TGA\x00"
    color.payload = b"SNOWY.TGA\x00"                  # same length
    out = ted.to_bytes()
    assert len(out) == len(data)
    changed = [i for i, (a, b) in enumerate(zip(data, out)) if a != b]
    lo = ted_format.mini_span(layer, color).offset + 2      # skip the 2-byte mini header
    assert all(lo <= i < lo + len(color.payload) for i in changed)
    assert changed                                     # something did change
    # and the result reparses to an otherwise identical tree
    again = parse(out)
    (c2,) = again.find_all(
        (("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", FOREIGN_LAYER_ID), ("m", 12)))
    assert c2.payload == b"SNOWY.TGA\x00"


def test_oracle2_growing_mutation_updates_ancestor_lengths():
    data = foreign_wrapped_map()
    ted = parse(data)
    (layer,) = ted.find_all((("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", FOREIGN_LAYER_ID)))
    (color,) = ted.find_all(
        (("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", FOREIGN_LAYER_ID), ("m", 12)))
    old_len = len(color.payload)          # capture BEFORE mutating
    color.payload = b"MUCH_LONGER_NAME.TGA\x00"
    growth = len(color.payload) - old_len
    out = ted.to_bytes()
    assert growth > 0                     # this fixture must actually grow
    assert len(out) == len(data) + growth
    again = parse(out)
    assert again.degradations == []                    # every ancestor length updated
    (c2,) = again.find_all(
        (("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", FOREIGN_LAYER_ID), ("m", 12)))
    assert c2.payload == b"MUCH_LONGER_NAME.TGA\x00"
