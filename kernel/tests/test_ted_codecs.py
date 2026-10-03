"""Codec property tests."""
import math
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eaw_formats import ted_fields
from eaw_formats.ted_fields import (
    CodecInvalid, CODECS, f32, f32_degrees, f32_radians, vec3_f32,
    vec3_rgb255, u32_enum, u8, asciiz, asciiz_or_unset, raw,
)

WEATHER = {0: "Clear", 1: "Rain", 2: "Snow", 3: "Sandstorm", 4: "Ash"}


def test_f32_payload_roundtrip_bytes():
    p = struct.pack("<f", 1.5)
    assert f32.encode(f32.decode(p)) == p        # encode(decode(p)) == p


def test_f32_rejects_wrong_width_and_nonfinite():
    with pytest.raises(CodecInvalid):
        f32.decode(b"\x00" * 3)
    with pytest.raises(CodecInvalid):
        f32.decode(struct.pack("<f", float("nan")))
    with pytest.raises(CodecInvalid):
        f32.encode(float("inf"))


@pytest.mark.parametrize(("codec", "value"), (
    (f32, 3.5e38),
    (f32_radians, 1e308),
    (vec3_f32, (3.5e38, 0.0, 0.0)),
))
def test_float_encode_overflow_is_codec_invalid(codec, value):
    with pytest.raises(CodecInvalid):
        codec.encode(value)


def test_f32_radians_cli_unit_is_degrees():
    stored = struct.pack("<f", math.pi / 2)
    assert abs(f32_radians.decode(stored) - 90.0) < 1e-4
    assert f32_radians.encode(90.0) == struct.pack("<f", math.radians(90.0))


def test_f32_degrees_is_one_to_one():
    assert f32_degrees.decode(struct.pack("<f", 163.0)) == pytest.approx(163.0)


def test_vec3_rgb255_exact_channels():
    p = struct.pack("<3f", 255 / 255, 128 / 255, 0.0)
    r, g, b = vec3_rgb255.decode(p)
    assert (round(r * 255), round(g * 255), round(b * 255)) == (255, 128, 0)
    assert vec3_rgb255.encode((1.0, 128 / 255, 0.0)) == p


def test_vec3_rgb255_rejects_channels_outside_editor_domain():
    with pytest.raises(CodecInvalid):
        vec3_rgb255.encode((5.0, -3.0, 0.0))


def test_u32_enum_table():
    weather = u32_enum(WEATHER)
    assert weather.decode(b"\x01\x00\x00\x00") == "Rain"
    assert weather.encode("Snow") == b"\x02\x00\x00\x00"
    with pytest.raises(CodecInvalid):
        weather.decode(b"\x09\x00\x00\x00")      # not in table -> Ambiguous


def test_u32_enum_rejects_duplicate_names_at_construction():
    with pytest.raises(CodecInvalid):
        u32_enum({1: "Rain", 2: "Rain"})


def test_u32_enum_unhashable_encode_is_codec_invalid():
    weather = u32_enum(WEATHER)
    with pytest.raises(CodecInvalid):
        weather.encode([])


def test_asciiz_terminator_and_printability():
    assert asciiz.decode(b"DAY_BLUE_SKY\x00") == "DAY_BLUE_SKY"
    assert asciiz.encode("DAY_BLUE_SKY") == b"DAY_BLUE_SKY\x00"
    for bad in (b"NO_TERMINATOR", b"IN\x00TERIOR\x00", b"\x00", b"\x07x\x00"):
        with pytest.raises(CodecInvalid):
            asciiz.decode(bad)
    with pytest.raises(CodecInvalid):
        asciiz.encode("")                        # empty illegal (§5.2)


def test_asciiz_encode_refusals_are_codec_invalid_without_raw_payload():
    with pytest.raises(CodecInvalid) as non_ascii:
        asciiz.encode("café")
    assert non_ascii.value.raw is None
    with pytest.raises(CodecInvalid) as non_printable:
        asciiz.encode("\x07")
    assert non_printable.value.raw is None


def test_asciiz_or_unset_sentinel():
    assert asciiz_or_unset.is_unset(b"\x00") is True
    assert asciiz_or_unset.is_unset(b"URBAN_TRAFFIC00\x00") is False
    assert asciiz_or_unset.decode(b"PLANET_RINGS00\x00") == "PLANET_RINGS00"
    assert asciiz_or_unset.encode(None) == b"\x00"   # Unset is writable
    # Views must call is_unset() before decode; the sentinel is not a value.
    with pytest.raises(CodecInvalid):
        asciiz_or_unset.decode(b"\x00")


def test_u8_rejects_bool():
    with pytest.raises(CodecInvalid):
        u8.encode(True)


class TestU32:
    def test_decode_le(self):
        assert ted_fields.u32.decode(b"\xf9\x00\x00\x00") == 249

    def test_decode_wrong_length(self):
        with pytest.raises(ted_fields.CodecInvalid):
            ted_fields.u32.decode(b"\x01\x02")

    def test_encode_round_trip(self):
        assert ted_fields.u32.encode(62001) == b"\x31\xf2\x00\x00"
        assert ted_fields.u32.decode(ted_fields.u32.encode(0)) == 0
        assert ted_fields.u32.decode(ted_fields.u32.encode(2**32 - 1)) == 2**32 - 1

    def test_encode_refusals(self):
        for bad in (-1, 2**32, 1.5, "9", True, None):
            with pytest.raises(ted_fields.CodecInvalid):
                ted_fields.u32.encode(bad)

    def test_never_unset(self):
        assert ted_fields.u32.is_unset(b"\x00\x00\x00\x00") is False

    def test_in_closed_set(self):
        assert ted_fields.CODECS["u32"] is ted_fields.u32


class TestGridCodecs:
    def _payload(self, values, fmt):
        return b"".join(struct.pack(fmt, v) for v in values)

    def test_grid_u32_decode_flat_storage_order(self):
        payload = self._payload([7, 0, 5, 9, 2, 1], "<I")
        got = ted_fields.grid_u32.decode(payload, {"nx": 3, "ny": 2})
        assert got == {"nx": 3, "ny": 2, "elements": [7, 0, 5, 9, 2, 1]}

    def test_grid_f32_round_trip(self):
        payload = self._payload([0.0, 1.5, -200.0, 500.0], "<f")
        ctx = {"nx": 2, "ny": 2}
        value = ted_fields.grid_f32.decode(payload, ctx)
        assert ted_fields.grid_f32.encode(value, ctx) == payload

    def test_encode_decode_canonical(self):
        ctx = {"nx": 2, "ny": 1}
        value = {"nx": 2, "ny": 1, "elements": [3, 4]}
        assert ted_fields.grid_u32.decode(
            ted_fields.grid_u32.encode(value, ctx), ctx) == value

    def test_decode_length_law_refusal(self):
        with pytest.raises(ted_fields.CodecInvalid):
            ted_fields.grid_u32.decode(b"\x00" * 12, {"nx": 2, "ny": 2})

    def test_grid_f32_nonfinite_element_refused(self):
        nan = struct.pack("<f", 1.0)[:2] + b"\xc0\x7f"   # float32 NaN
        with pytest.raises(ted_fields.CodecInvalid):
            ted_fields.grid_f32.decode(nan + struct.pack("<f", 0.0),
                                       {"nx": 2, "ny": 1})

    def test_encode_refusals(self):
        ctx = {"nx": 2, "ny": 1}
        bad = [
            {"nx": 3, "ny": 1, "elements": [1, 2]},        # dims disagree with ctx
            {"nx": 2, "ny": 1, "elements": [1]},           # wrong element count
            {"nx": 2, "ny": 1, "elements": [1, -5]},       # invalid element (u32)
            {"nx": 2, "ny": 1},                            # missing elements
        ]
        for value in bad:
            with pytest.raises(ted_fields.CodecInvalid):
                ted_fields.grid_u32.encode(value, ctx)

    def test_context_closed_set(self):
        assert set(ted_fields.CONTEXT_CODECS) == {"grid_f32", "grid_u32"}


def test_raw_passthrough_and_no_encode():
    assert raw.decode(b"\x01\x02") == "0102"
    with pytest.raises(CodecInvalid):
        raw.encode("0102")                       # unexposed rows never write


def test_codecs_registry_closed_set():
    assert set(CODECS) == {"f32", "f32_degrees", "f32_radians", "vec3_f32",
                           "vec3_rgb255", "u32", "u32_enum", "u8", "asciiz",
                           "asciiz_or_unset", "asciiz_latin1_or_unset",
                           "vec3_or_scalar_f32", "utf16z", "raw"}


@pytest.mark.parametrize("value,fmt", [
    ((-100.0, -200.0, -5000.0), "<3f"),
    ({"form": "scalar", "value": 35.0}, "<f"),
    ({"form": "scalar", "value": -0.0}, "<f"),
])
def test_vec3_or_scalar_f32_shipped_forms_roundtrip(value, fmt):
    codec = CODECS["vec3_or_scalar_f32"]
    expected = struct.pack(fmt, value["value"]) if isinstance(value, dict) else struct.pack(fmt, *value)
    payload = codec.encode(value)
    assert payload == expected
    assert codec.decode(payload) == value
    assert codec.encode(codec.decode(payload)) == payload
    assert not codec.is_unset(payload)


@pytest.mark.parametrize("payload", [
    b"", b"\x00" * 3, b"\x00" * 8, b"\x00" * 16,
    struct.pack("<f", float("inf")), struct.pack("<3f", 0.0, float("nan"), 1.0),
])
def test_vec3_or_scalar_f32_rejects_bad_payloads(payload):
    with pytest.raises(CodecInvalid) as error:
        CODECS["vec3_or_scalar_f32"].decode(payload)
    assert error.value.raw == payload


@pytest.mark.parametrize("value", [
    35.0, (1.0, 2.0), {"form": "vector", "value": 35.0},
    {"value": 35.0}, {"form": "scalar", "value": 35.0, "extra": 1},
    {"form": "scalar", "value": float("inf")},
    {"form": "scalar", "value": 3.5e38}, (3.5e38, 0.0, 0.0),
])
def test_vec3_or_scalar_f32_rejects_invalid_values(value):
    with pytest.raises(CodecInvalid):
        CODECS["vec3_or_scalar_f32"].encode(value)


@pytest.mark.parametrize("value", ["DAY_BLUE_SKY", "\xf6?\xb1>\xd0\xf3\xce\xbd", "\x01\xff"])
def test_asciiz_latin1_or_unset_lossless_text(value):
    codec = CODECS["asciiz_latin1_or_unset"]
    payload = codec.encode(value)
    assert payload == value.encode("latin-1") + b"\x00"
    assert codec.decode(payload) == value
    assert codec.encode(codec.decode(payload)) == payload
    assert not codec.is_unset(payload)


def test_asciiz_latin1_or_unset_two_phase_sentinel():
    codec = CODECS["asciiz_latin1_or_unset"]
    assert codec.encode(None) == b"\x00"
    assert codec.is_unset(b"\x00")
    with pytest.raises(CodecInvalid):
        codec.decode(b"\x00")


@pytest.mark.parametrize("payload", [b"", b"no terminator", b"in\x00terior\x00"])
def test_asciiz_latin1_or_unset_rejects_bad_framing(payload):
    with pytest.raises(CodecInvalid) as error:
        CODECS["asciiz_latin1_or_unset"].decode(payload)
    assert error.value.raw == payload


@pytest.mark.parametrize("value", ["", "in\x00terior", "\u0100", 123, b"name"])
def test_asciiz_latin1_or_unset_rejects_invalid_values(value):
    with pytest.raises(CodecInvalid) as error:
        CODECS["asciiz_latin1_or_unset"].encode(value)
    assert error.value.raw is None


def test_utf16z_measured_framing():
    from eaw_formats.ted_fields import utf16z
    p = "Rattatak".encode("utf-16-le") + b"\x00\x00"
    assert utf16z.decode(p) == "Rattatak"
    assert utf16z.encode("Rattatak") == p
    with pytest.raises(CodecInvalid):
        utf16z.decode(b"\x41\x00")               # no terminator
    with pytest.raises(CodecInvalid):
        utf16z.decode("A\x00B".encode("utf-16-le") + b"\x00\x00")  # interior NUL


def test_utf16z_encode_rejects_interior_nul_and_unicode_errors():
    from eaw_formats.ted_fields import utf16z
    with pytest.raises(CodecInvalid):
        utf16z.encode("A\x00B")
    with pytest.raises(CodecInvalid):
        utf16z.encode("\ud800")


def test_utf16z_empty_is_legal():
    from eaw_formats.ted_fields import utf16z
    # P3 corpus minimum is 2B (unset/empty names in the 30-file C01 case).
    assert utf16z.encode("") == b"\x00\x00"
    assert utf16z.decode(b"\x00\x00") == ""
