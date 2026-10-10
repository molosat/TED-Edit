"""Which units of a parsed .ted/.tec file are decoded into named fields (format research). The structural kernel
keeps every mini payload and raw body as bytes. A unit counts as decoded when a codec named for its path decodes
it and re-encodes the same bytes: a REGISTRY row placed there, a context binding's scalar mini, or a DECODERS
entry. A codec's unset sentinel counts as decoded (the field is unset), checked with is_unset() before decode()
as the field registry's two-phase read contract requires. A raw row never counts, a blob window names part of a
raw body, not the unit, and a context codec whose bindings cannot be resolved or decoded leaves its unit opaque.
opaque_units() lists every other unit, keyed by its full chunk path. Coverage only: the writer still replays the
kernel's retained bytes, so a decoded unit here is not a unit written from its fields."""
from __future__ import annotations

import struct

from .ted_fields import CODECS, REGISTRY, CodecInvalid, raw
from .ted_format import ChunkBody, MiniBody, TedFile

# (path, mini id or None for a whole body) -> (field name, codec, evidence). Structural decoders for units the
# report has no row for. Each entry's unit test builds the payload from field values; the corpus test proves
# every shipped payload decodes and re-encodes; the evidence note cites the survey count and the reference.
DECODERS: dict[tuple, tuple[str, object, str]] = {}
_ERRORS = (CodecInvalid, ValueError, KeyError, TypeError, IndexError)


class _Pointer:
    """Stored process address, with its serialization width retained as a typed field."""

    def decode(self, payload):
        if len(payload) not in (4, 8):
            raise CodecInvalid("pointer needs 4 or 8 bytes", payload)
        return {"width": len(payload), "address": int.from_bytes(payload, "little")}

    def encode(self, value):
        width, address = value["width"], value["address"]
        if width not in (4, 8) or type(address) is not int or not 0 <= address < 1 << (8 * width):
            raise CodecInvalid("invalid pointer width or address")
        return address.to_bytes(width, "little")


pointer = _Pointer()
_OBJECT = tuple(("c", cid) for cid in (1, 258, 1, 1100))
_XFORM = _OBJECT + (("c", 1113), ("c", 1200))
_POINTER_EVIDENCE = (
    "the recorded test results: object-record framing (2026-08-26) and v-series (2026-09-01); "
    "snapshot: pointer minis have 319381 4-byte and 9201 8-byte witnesses per 1108 slot"
)
for _mid in (0, 1):
    DECODERS[(_OBJECT + (("c", 1108),), _mid)] = (
        f"object.heap_pointer_{_mid}", pointer, _POINTER_EVIDENCE)
DECODERS[(_XFORM, 6)] = ("object.transform_pointer", pointer, _POINTER_EVIDENCE)


class _ScatterWord:
    """Versioned scatter slot: measured as one-byte or four-byte unsigned scalar."""

    def decode(self, payload):
        if len(payload) not in (1, 4):
            raise CodecInvalid("scatter word needs 1 or 4 bytes", payload)
        return {"width": len(payload), "value": int.from_bytes(payload, "little")}

    def encode(self, value):
        width, number = value["width"], value["value"]
        if width not in (1, 4) or type(number) is not int or not 0 <= number < 1 << (8 * width):
            raise CodecInvalid("invalid scatter word")
        return number.to_bytes(width, "little")


scatter_word = _ScatterWord()
_SCALAR_EVIDENCE = (
    "the recorded test results: full-corpus object census (2026-08-29); snapshot mini-id/size "
    "distribution over 328582 objects; unknown slots retain structural names"
)
# Minis 2, 3, 11, 40, 41 and 52 are owned by the typed object.owner / health /
# enable_level / ai_usable / spawns_garrisons / render_flags registry rows
# (TED-Edit pass16, 2026-10-09), so they are no longer structural decoders.
for _mid, _name, _codec_name in (
    (18, "rotation_display", "vec3_f32"), (21, "secondary_position", "vec3_f32"),
    (12, "polymorphic_word", "u32"), (15, "mask_15", "u32"),
    (20, "flag_20", "u8"),
    (9, "word_9", "u32"), (42, "flag_42", "u8"), (43, "word_43", "u32"),
    (50, "flag_50", "u8"), (51, "word_51", "u32"),
    (53, "flag_53", "u8"), (54, "word_54", "u32"), (55, "word_55", "u32"),
    (59, "word_59", "u32"),
):
    DECODERS[(_XFORM, _mid)] = (f"object.{_name}", CODECS[_codec_name], _SCALAR_EVIDENCE)
DECODERS[(_XFORM, 34)] = ("object.scatter_word", scatter_word, _SCALAR_EVIDENCE)


class _EmptyRecord:
    def decode(self, payload):
        if payload:
            raise CodecInvalid("empty record has a payload", payload)
        return {}

    def encode(self, value):
        if value != {}:
            raise CodecInvalid("empty record needs an empty struct")
        return b""


class _MiniRecord:
    """An ordered sequence of named, typed TLV fields; no raw terminal values."""

    def __init__(self, schema):
        self.schema = schema
        self.by_name = {name: (mid, codec) for mid, (name, codec) in schema.items()}

    def decode(self, payload):
        fields = []
        offset = 0
        while offset < len(payload):
            if offset + 2 > len(payload):
                raise CodecInvalid("truncated mini header", payload)
            mid, size = payload[offset:offset + 2]
            offset += 2
            if mid not in self.schema or offset + size > len(payload):
                raise CodecInvalid(f"unknown or truncated mini field {mid} size {size} at {offset}", payload)
            name, codec = self.schema[mid]
            raw_value = payload[offset:offset + size]
            if getattr(codec, "is_unset", lambda _: False)(raw_value):
                value = None
            else:
                value = codec.decode(raw_value)
            fields.append({"field": name, "value": value})
            offset += size
        return fields

    def encode(self, value):
        out = bytearray()
        for field in value:
            mid, codec = self.by_name[field["field"]]
            payload = codec.encode(field["value"])
            if len(payload) > 255:
                raise CodecInvalid("mini field exceeds u8 length")
            out += bytes((mid, len(payload))) + payload
        return bytes(out)


class _ChunkRecords:
    """Known record types with named contents, retaining each independent header flag."""

    def __init__(self, schema):
        self.schema = schema
        self.by_name = {name: (cid, codec) for cid, (name, codec) in schema.items()}

    def decode(self, payload):
        records = []
        offset = 0
        while offset < len(payload):
            if offset + 8 > len(payload):
                raise CodecInvalid("truncated record header", payload)
            cid, size_word = struct.unpack_from("<II", payload, offset)
            size = size_word & ((1 << 31) - 1)
            offset += 8
            if cid not in self.schema or offset + size > len(payload):
                raise CodecInvalid(f"unknown or truncated record {cid} size {size} at {offset}", payload)
            name, codec = self.schema[cid]
            fields = codec.decode(payload[offset:offset + size])
            records.append({"record": name, "container": bool(size_word >> 31), "fields": fields})
            offset += size
        return records

    def encode(self, value):
        out = bytearray()
        for record in value:
            cid, codec = self.by_name[record["record"]]
            payload = codec.encode(record["fields"])
            flag = record["container"]
            if type(flag) is not bool or len(payload) >= 1 << 31:
                raise CodecInvalid("invalid chunk flag or size")
            out += struct.pack("<II", cid, len(payload) | (int(flag) << 31)) + payload
        return bytes(out)


empty_record = _EmptyRecord()
ability_sheet = _ChunkRecords({0: ("ability", _MiniRecord({
    1: ("ability_type", CODECS["asciiz"]),
    0: ("parameter_0", CODECS["u8"]), 2: ("parameter_2", CODECS["u8"]),
}))})
DECODERS[(_OBJECT + (("c", 1113), ("c", 1209)), None)] = (
    "object.empty_behavior_record", empty_record,
    "the recorded test results: full-corpus object census; snapshot 247898 empty 1209 bodies")
DECODERS[(_OBJECT + (("c", 1113), ("c", 1210)), None)] = (
    "object.ability_overrides", ability_sheet,
    "the recorded test results: 4BA DECODED (2026-08-29), record and tag grammar; snapshot 247898 sheets")


_AUXILIARY_EVIDENCE = (
    "the recorded test results: Independent cross-audit (format comparison); "
    "snapshot: chunk headers tile each body, followed by named scalar/string TLVs; "
    "1134 and 1154 contain tag-1 names, 1142 tags 0-6, 1207 has a 1208 pointer record"
)


class _U32OrPointer:
    """A legacy u32 word or an extended eight-byte word, without claiming semantics."""

    def decode(self, payload):
        return CODECS["u32"].decode(payload) if len(payload) == 4 else pointer.decode(payload)

    def encode(self, value):
        if type(value) is int:
            return CODECS["u32"].encode(value)
        if value["width"] != 8:
            raise CodecInvalid("extended word must have width 8")
        return pointer.encode(value)


for _cid, _record_name, _field_name in (
    (1134, "marker", "marker_name"), (1154, "trigger", "trigger_name"),
):
    DECODERS[(_OBJECT + (("c", _cid),), None)] = (
        f"object.{_record_name}", _ChunkRecords({0: (_record_name, _MiniRecord({
            1: (_field_name, CODECS["asciiz_or_unset"]),
        }))}), _AUXILIARY_EVIDENCE)
DECODERS[(_OBJECT + (("c", 1142),), None)] = (
    "object.marker_state", _ChunkRecords({1: ("marker_state", _MiniRecord({
        **{i: (f"word_{i}", CODECS["u32"]) for i in (2, 3, 5, 6)},
        **{i: (f"word_{i}", _U32OrPointer()) for i in (0, 1)},
        4: ("enabled", CODECS["u8"]),
    }))}), _AUXILIARY_EVIDENCE)


for _mid, _name, _codec_name in (
    (12, "object_id", "u32"), (13, "type_crc", "u32"),
    (14, "normalized_x", "f32"), (15, "normalized_y", "f32"),
):
    DECODERS[((("c", 2), ("c", 11)), _mid)] = (
        f"team_index.{_name}", CODECS[_codec_name],
        "the recorded test results: object-index table (2026-08-29), E3 and S0 (2026-09-02); "
        "snapshot 3400 entries with four 4-byte minis")
DECODERS[(_OBJECT + (("c", 1113), ("c", 1207)), None)] = (
    "object.marker_pointer", _ChunkRecords({1208: ("marker_pointer", _MiniRecord({
        0: ("type_crc", CODECS["u32"]), 1: ("word_1", CODECS["u32"]),
        2: ("word_2", CODECS["u32"]), 3: ("heap_pointer", pointer),
    }))}), _AUXILIARY_EVIDENCE)


for _mid, _name, _codec_name in (
    (0, "version", "u32"), (1, "sub_game_mode", "u32"),
    (4, "supported_weather_mask", "u32"), (7, "word_7", "u32"),
    (18, "new_mp_marker_system", "u8"),
):
    DECODERS[((("c", 0),), _mid)] = (
        f"map_header.{_name}", CODECS[_codec_name],
        "the recorded test results: small-sites decode (2026-08-29), j-series weather mask "
        "(2026-08-31), decode tail and NewMPMarkerSystem (2026-09-22); "
        "snapshot: 445 four-byte header words, 210 one-byte mini-18 flags")
DECODERS[((("c", 1), ("c", 256), ("c", 2)), None)] = (
    "environment.fog_record", _ChunkRecords({0: ("fog", _MiniRecord({
        0: ("color", CODECS["vec3_f32"]), 1: ("enabled", CODECS["u8"]),
        2: ("start", CODECS["f32"]), 3: ("end", CODECS["f32"]),
    }))}), "the recorded test results: fog state stored TWICE (2026-09-01); snapshot 445 37-byte records")
for _path, _name in (
    ((1, 256, 4, 5), "environment.list_sentinel"), ((1, 258, 8), "object.list_sentinel"),
):
    DECODERS[(tuple(("c", i) for i in _path), None)] = (
        _name, empty_record,
        "the recorded test results: Environment record and Independent cross-audit; snapshot 445 empty bodies per route")
DECODERS[((("c", 1), ("c", 256), ("c", 8)), None)] = (
    "environment.global_words", _MiniRecord({
        37: ("word_37", CODECS["u32"]), 42: ("word_42", CODECS["u32"]),
    }), "OBSERVED snapshot: 443 tag-37 u32s, 385 optional tag-42 u32s; semantics UNVERIFIED")
DECODERS[((("c", 1), ("c", 258), ("c", 0)), None)] = (
    "object.metadata", _MiniRecord({
        **{i: (f"word_{i}", CODECS["u32"]) for i in (0, 1, 5, 7)},
        3: ("flag_3", CODECS["u8"]), 4: ("flag_4", CODECS["u8"]),
        6: ("saved_path", CODECS["asciiz_or_unset"]),
    }), "OBSERVED snapshot: 389 empty bodies, 56 TLV records; tag 6 ASCIIZ saved path or unset; other slots UNVERIFIED")


class _WordTriple:
    """Three stored words in an uninitialized vector slot; no finite-float assumption."""

    def decode(self, payload):
        if len(payload) != 12:
            raise CodecInvalid("word triple needs 12 bytes", payload)
        return dict(zip(("x_word", "y_word", "z_word"), struct.unpack("<III", payload)))

    def encode(self, value):
        return b"".join(CODECS["u32"].encode(value[k]) for k in ("x_word", "y_word", "z_word"))


_CAMERA_SCHEMA = {i: (f"scalar_{i}", CODECS["f32"]) for i in range(42)}
_CAMERA_SCHEMA.update({
    0: ("pitch", CODECS["f32"]), 1: ("yaw", CODECS["f32"]),
    2: ("target", CODECS["vec3_f32"]), 3: ("distance", CODECS["f32"]),
    4: ("distance_copy", CODECS["f32"]), 18: ("stale_pitch", CODECS["f32"]),
    20: ("stale_distance", CODECS["f32"]), 22: ("target_copy", CODECS["vec3_f32"]),
    23: ("flag_23", CODECS["u8"]), 28: ("flag_28", CODECS["u8"]),
    39: ("uninitialized_vector_words", _WordTriple()),
    **{i: (f"word_{i}", CODECS["u32"]) for i in (5, 31, 40, 41)},
})
_CAMERA_EVIDENCE = (
    "the recorded test results: camera drive (2026-08-29), q/r-series (2026-09-01), "
    "Two chunks the census identified (2026-09-22); snapshot 188 land 42-mini "
    "records and 197 space 270-byte records, 32 legacy 267-byte cloud records; "
    "uninitialized mini 39 is three named words, remaining unknown scalars UNVERIFIED"
)
for _mid in range(4, 42):
    _name, _codec = _CAMERA_SCHEMA[_mid]
    DECODERS[((("c", 1), ("c", 268)), _mid)] = (f"camera.{_name}", _codec, _CAMERA_EVIDENCE)


class _CameraOrClouds:
    """Camera TLVs or the legacy mixed u8 marker/u32-length cloud-group grammar."""

    _markers = {6: "header_marker", 7: "layer_marker", 8: "trailer_marker"}
    _groups = {
        6: ("header", _MiniRecord({0: ("enabled_layers", CODECS["u32"])})),
        7: ("layer", _MiniRecord({
            1: ("direction", CODECS["f32"]), 2: ("unknown", CODECS["f32"]),
            3: ("height", CODECS["f32"]), 4: ("speed", CODECS["f32"]),
            5: ("texture", CODECS["asciiz_or_unset"]),
        })),
        8: ("trailer", empty_record),
    }

    def decode(self, payload):
        if payload[:1] == b"\0":
            return {"kind": "camera", "fields": _MiniRecord(_CAMERA_SCHEMA).decode(payload)}
        fields = []
        offset = 0
        marker = None
        while offset < len(payload):
            mid = payload[offset]
            if mid in self._markers:
                if offset + 3 > len(payload) or payload[offset + 1] != 1:
                    raise CodecInvalid("invalid cloud marker", payload)
                marker = mid
                fields.append({"field": self._markers[mid], "value": payload[offset + 2]})
                offset += 3
            elif mid == 0 and marker is not None:
                if offset + 5 > len(payload):
                    raise CodecInvalid("truncated cloud group header", payload)
                size = struct.unpack_from("<I", payload, offset + 1)[0]
                offset += 5
                if offset + size > len(payload):
                    raise CodecInvalid("truncated cloud group", payload)
                name, codec = self._groups[marker]
                fields.append({"field": name, "value": codec.decode(payload[offset:offset + size])})
                offset += size
            else:
                raise CodecInvalid("unknown cloud group or marker", payload)
        if not fields or fields[0]["field"] != "header_marker":
            raise CodecInvalid("cloud record lacks header marker", payload)
        return {"kind": "clouds", "fields": fields}

    def encode(self, value):
        if value["kind"] == "camera":
            if not value["fields"] or value["fields"][0]["field"] != "pitch":
                raise CodecInvalid("camera starts with pitch")
            return _MiniRecord(_CAMERA_SCHEMA).encode(value["fields"])
        if value["kind"] != "clouds":
            raise CodecInvalid("unknown camera/cloud record kind")
        out = bytearray()
        marker = None
        by_marker = {name: mid for mid, name in self._markers.items()}
        for field in value["fields"]:
            name = field["field"]
            if name in by_marker:
                marker = by_marker[name]
                out += bytes((marker, 1)) + CODECS["u8"].encode(field["value"])
            elif marker is not None and name == self._groups[marker][0]:
                payload = self._groups[marker][1].encode(field["value"])
                out += b"\0" + struct.pack("<I", len(payload)) + payload
            else:
                raise CodecInvalid("cloud field does not follow its marker")
        return bytes(out)


camera_or_clouds = _CameraOrClouds()
DECODERS[((("c", 1), ("c", 261)), None)] = (
    "camera_or_legacy_cloud_layers", camera_or_clouds,
    _CAMERA_EVIDENCE + "; the recorded test results: x-series mixed cloud-group framing (2026-09-01)")


for _mid, _name, _codec_name in (
    (4, "vertex_count", "u32"), (5, "layer_count", "u32"),
    (15, "wind_size_mirror", "f32"), (16, "baked_wind_vector", "vec3_f32"),
    (17, "flag_17", "u8"),
):
    DECODERS[((("c", 1), ("c", 257), ("c", 0)), _mid)] = (
        f"terrain.{_name}", CODECS[_codec_name],
        "the recorded test results: Terrain grid decode and wind state baked into terrain props; "
        "snapshot 220 instances per mini, 4/4/4/12/1 bytes respectively; flag-17 semantics UNVERIFIED")
for _cid in (7, 8):
    DECODERS[((("c", 1), ("c", 257), ("c", _cid)), None)] = (
        f"terrain.scroll_bank_{_cid}", _ChunkRecords({
            int.from_bytes(bytes((205, 91, 164, 10)), "little"): ("scroll_bank", _MiniRecord({
                0: ("size", CODECS["f32"]), 1: ("tilt_radians", CODECS["f32"]),
                2: ("velocity", CODECS["f32"]), 3: ("direction_radians", CODECS["f32"]),
            })),
        }), "the recorded test results: water scrolling banks and p-series (2026-08-31); snapshot 220 fixed 32-byte banks per route")
tracks = _ChunkRecords({256: ("track", _ChunkRecords({
    257: ("info", _MiniRecord({
        **{i: (f"scalar_{i}", CODECS["f32"]) for i in (0, 3, 4, 5, 10, 11, 12, 13)},
        **{i: (f"word_{i}", CODECS["u32"]) for i in (1, 2, 6, 16)},
        **{i: (f"flag_{i}", CODECS["u8"]) for i in (14, 15)},
    })),
    258: ("control_points", _MiniRecord({7: ("position", CODECS["vec3_f32"])})),
    259: ("texture", CODECS["asciiz"]),
    260: ("widths", _MiniRecord({8: ("width", CODECS["f32"])})),
    261: ("opacities", _MiniRecord({9: ("opacity", CODECS["f32"])})),
}))})
DECODERS[((("c", 1), ("c", 257), ("c", 9)), None)] = (
    "terrain.tracks", tracks,
    "the recorded test results: Independent cross-audit, format comparison; snapshot 583 track groups, "
    "3269 vec3 points/widths, 1749 opacities, 187 empty collections; info semantics UNVERIFIED")


class _F32Pair:
    def decode(self, payload):
        if len(payload) != 8:
            raise CodecInvalid("extent needs two f32s", payload)
        return {"width": CODECS["f32"].decode(payload[:4]), "height": CODECS["f32"].decode(payload[4:])}

    def encode(self, value):
        return CODECS["f32"].encode(value["width"]) + CODECS["f32"].encode(value["height"])


decals = _ChunkRecords({16: ("decal", _MiniRecord({
    **{i: (f"word_{i}", CODECS["u32"]) for i in (0, 2, 8, 10, 11)},
    1: ("enabled", CODECS["u8"]), 3: ("position", CODECS["vec3_f32"]),
    4: ("angle", CODECS["f32"]), 5: ("extent", _F32Pair()),
    6: ("opacity", CODECS["f32"]), 7: ("scalar_7", CODECS["f32"]),
}))})
DECODERS[((("c", 1), ("c", 257), ("c", 6)), None)] = (
    "terrain.decals", decals,
    "the recorded test results: Independent cross-audit, format comparison; OBSERVED snapshot "
    "219 empty collections and one 5395-byte collection of 65 type-16 records, "
    "tag 3 vec3 and tag 5 two f32 extents; semantic names THEORY beyond the cited decal route")


class _FourF32:
    def decode(self, payload):
        if len(payload) != 16:
            raise CodecInvalid("four-component value needs 16 bytes", payload)
        return {name: CODECS["f32"].decode(payload[i * 4:i * 4 + 4])
                for i, name in enumerate(("x", "y", "z", "w"))}

    def encode(self, value):
        return b"".join(CODECS["f32"].encode(value[name]) for name in ("x", "y", "z", "w"))


class _VertexAddress:
    def decode(self, payload):
        if len(payload) != 4:
            raise CodecInvalid("vertex address needs two u16s", payload)
        return dict(zip(("x", "y"), struct.unpack("<HH", payload)))

    def encode(self, value):
        x, y = value["x"], value["y"]
        if any(type(n) is not int or not 0 <= n <= 65535 for n in (x, y)):
            raise CodecInvalid("vertex component outside u16 range")
        return struct.pack("<HH", x, y)


vertex_address = _VertexAddress()
ai_zones = _ChunkRecords({0: ("zone", _ChunkRecords({
    0: ("properties", _MiniRecord({
        1: ("name", CODECS["asciiz"]), 2: ("heap_word", _U32OrPointer()),
        3: ("cell_count", CODECS["u32"]), 4: ("word_4", CODECS["u32"]),
        5: ("center", CODECS["vec3_f32"]), 6: ("weights", _FourF32()),
        8: ("hint_type", CODECS["asciiz"]), 9: ("scalar_9", CODECS["f32"]),
        13: ("word_13", CODECS["u32"]),
    })),
    7: ("cells", _ChunkRecords({0: ("cell", _MiniRecord({
        1: ("vertex", vertex_address), 2: ("enabled", CODECS["u8"]),
    }))})),
    14: ("connections", _ChunkRecords({0: ("connection", _MiniRecord({
        1: ("target_word", _U32OrPointer()), 2: ("passability", CODECS["u32"]),
    }))})),
    15: ("sentinel", empty_record),
}))})
DECODERS[((("c", 1), ("c", 267)), None)] = (
    "terrain.ai_hint_zones", ai_zones,
    "the recorded test results: Two chunks the census identified (2026-09-22), AI hint-zone name/center/connections; "
    "OBSERVED snapshot: exact chunk/TLV tiling, tag-1 ASCIIZ names, tag-5 vec3 centers, "
    "tag-6 four f32s, cell tag-1 two u16s, connection tag-2 u32; three maps per profile "
    "also carry tag-8 ASCIIZ hint types and tag-9 f32; other semantic names THEORY")


waypoints = _ChunkRecords({
    1: ("properties", _MiniRecord({
        **{i: (f"position_{i}", CODECS["vec3_f32"]) for i in (0, 7, 9, 10, 12, 13)},
        **{i: (f"word_{i}", CODECS["u32"]) for i in (1, 5, 6, 17)},
        **{i: (f"flag_{i}", CODECS["u8"]) for i in (3, 4, 16, 18)},
        **{i: (f"scalar_{i}", CODECS["f32"]) for i in (11, 14, 19)},
    })),
    0: ("path", _ChunkRecords({
        15: ("pointers", _MiniRecord({4: ("pointer", pointer)})),
        8: ("positions", _MiniRecord({4: ("position", CODECS["vec3_f32"])})),
    })),
})
DECODERS[(_OBJECT + (("c", 1146),), None)] = (
    "object.legacy_waypoint_path", waypoints,
    "the recorded test results: y-series (2026-09-01), legacy 47A waypoint/path-shaped records THEORY; "
    "OBSERVED snapshot: 194 bodies, size 230/270/290/350, properties record and nested "
    "type-15 u32 pointer/type-8 vec3 lists, 1178 points; semantic names THEORY")


class _SpawnPoints:
    """Optional counted list of two-dimensional binary32 coordinate pairs."""

    def decode(self, payload):
        if not payload:
            return {"counted": False, "positions": []}
        if len(payload) < 4:
            raise CodecInvalid("truncated point count", payload)
        count = CODECS["u32"].decode(payload[:4])
        if len(payload) != 4 + count * 8:
            raise CodecInvalid("point count does not match payload", payload)
        return {"counted": True, "positions": [
            {"x": CODECS["f32"].decode(payload[i:i + 4]),
             "y": CODECS["f32"].decode(payload[i + 4:i + 8])}
            for i in range(4, len(payload), 8)]}

    def encode(self, value):
        if type(value["counted"]) is not bool:
            raise CodecInvalid("counted flag must be boolean")
        points = value["positions"]
        if not value["counted"]:
            if points:
                raise CodecInvalid("uncounted form is empty")
            return b""
        return CODECS["u32"].encode(len(points)) + b"".join(
            CODECS["f32"].encode(p[axis]) for p in points for axis in ("x", "y"))


spawn_points = _SpawnPoints()
DECODERS[((("c", 3),), None)] = (
    "map.coordinate_pairs", spawn_points,
    "OBSERVED snapshot: 48 TED bodies, empty or u32 count followed by count two-f32 pairs "
    "(20/28/76 bytes); coordinate names structural, spawn-point interpretation THEORY")
for _mid, _name, _codec_name in (
    (0, "pitch", "f32"), (1, "yaw", "f32"), (2, "distance", "f32"), (3, "target", "vec3_f32"),
):
    DECODERS[((("c", 1), ("c", 259)), _mid)] = (
        f"legacy_view.{_name}", CODECS[_codec_name],
        "OBSERVED snapshot: 60 legacy view records, minis 0/1/2/3 have 4/4/4/12 bytes; "
        "camera-like values and semantic names THEORY; minis 4/6 are decoded by "
        "the corrected registry rows map.space_outer_min/map.playable_max")
DECODERS[((("c", 1), ("c", 258), ("c", 1), ("c", 1120)), None)] = (
    "legacy_object.pointer_table", _ChunkRecords({1131: ("pointer_table", _MiniRecord({
        10: ("pointer", pointer), 27: ("word_27", CODECS["u32"]),
    }))}), "OBSERVED snapshot: 61 bodies, two empty; type-1131 records with tag-10 four-byte pointers; "
    "five benchmark/demo bodies also have a four-byte tag-27 word (semantics UNVERIFIED)")


class _ObjectSlots:
    def decode(self, payload):
        if len(payload) != 40:
            raise CodecInvalid("object slot list needs ten u32 words", payload)
        return {"slots": list(struct.unpack("<10I", payload))}

    def encode(self, value):
        if len(value["slots"]) != 10:
            raise CodecInvalid("object slot list needs ten slots")
        return b"".join(CODECS["u32"].encode(n) for n in value["slots"])


DECODERS[((("c", 1), ("c", 258), ("c", 1), ("c", 11)), None)] = (
    "legacy_object.teams", _ChunkRecords({12: ("team", _MiniRecord({
        13: ("owner", CODECS["u32"]), 14: ("pointer", pointer),
        15: ("object_slots", _ObjectSlots()), 16: ("mask", CODECS["u32"]), 17: ("flag", CODECS["u8"]),
        29: ("word_29", CODECS["u32"]),
    }))}), "OBSERVED snapshot: 37 bodies, type-12 records with tag 13 u32, tag 14 pointer, "
    "tag 15 ten u32 slots, tag 16 u32 and tag 17 u8; FRONT_END_DEMO_ATTRACT also has "
    "tag 29 u32; team/owner/mask semantic names THEORY")
for _mid, _codec_name in ((22, "u8"), (24, "f32")):
    DECODERS[((("c", 1), ("c", 256), ("c", 4), ("c", 6)), _mid)] = (
        f"environment.optional_scalar_{_mid}", CODECS[_codec_name],
        "OBSERVED snapshot: SPACE_UNIT_TESTBED in each profile, tag 22 one-byte zero, tag 24 f32 1.0; semantics UNVERIFIED")


class _PreviewTga:
    """Measured uncompressed, unpaletted, 32-bit BGRA TGA previews."""

    _header = struct.Struct("<BBBHHBHHHHBB")
    _keys = ("color_map_type", "image_type", "color_map_first", "color_map_length",
             "color_map_depth", "x_origin", "y_origin", "width", "height", "pixel_depth")
    _channels = ("blue", "green", "red", "alpha")

    def decode(self, payload):
        if len(payload) < self._header.size:
            raise CodecInvalid("truncated TGA header", payload)
        values = self._header.unpack_from(payload)
        id_length, descriptor = values[0], values[-1]
        header = dict(zip(self._keys, values[1:-1]))
        if header["color_map_type"] != 0 or header["image_type"] != 2 or header["pixel_depth"] != 32:
            raise CodecInvalid("unsupported preview TGA image type", payload)
        start = self._header.size + id_length
        count = header["width"] * header["height"]
        if not count or len(payload) != start + count * 4:
            raise CodecInvalid("TGA dimensions or identifier length do not match payload", payload)
        header.update(alpha_bits=descriptor & 15, origin_right_to_left=bool(descriptor & 16),
                      origin_top_to_bottom=bool(descriptor & 32), reserved_bits=descriptor >> 6)
        try:
            image_id = payload[self._header.size:start].decode("ascii")
        except UnicodeDecodeError:
            raise CodecInvalid("non-ASCII TGA identifier", payload) from None
        pixels = [dict(zip(self._channels, payload[i:i + 4])) for i in range(start, len(payload), 4)]
        return {"header": header, "image_id": image_id, "pixels": pixels}

    def encode(self, value):
        header = value["header"]
        if header["color_map_type"] != 0 or header["image_type"] != 2 or header["pixel_depth"] != 32:
            raise CodecInvalid("unsupported preview TGA image type")
        for key in self._keys:
            maximum = 255 if key in ("color_map_type", "image_type", "color_map_depth", "pixel_depth") else 65535
            if type(header[key]) is not int or not 0 <= header[key] <= maximum:
                raise CodecInvalid(f"TGA header field {key} out of range")
        for key in ("origin_right_to_left", "origin_top_to_bottom"):
            if type(header[key]) is not bool:
                raise CodecInvalid("TGA origin flag must be boolean")
        if (type(header["alpha_bits"]) is not int or not 0 <= header["alpha_bits"] <= 15
                or type(header["reserved_bits"]) is not int or not 0 <= header["reserved_bits"] <= 3):
            raise CodecInvalid("TGA descriptor field out of range")
        count = header["width"] * header["height"]
        if not count or len(value["pixels"]) != count:
            raise CodecInvalid("TGA dimensions do not match pixel count")
        try:
            identifier = value["image_id"].encode("ascii")
        except (AttributeError, UnicodeEncodeError):
            raise CodecInvalid("TGA identifier must be ASCII text") from None
        if len(identifier) > 255:
            raise CodecInvalid("TGA identifier exceeds u8 length")
        descriptor = (header["alpha_bits"] | (int(header["origin_right_to_left"]) << 4)
                      | (int(header["origin_top_to_bottom"]) << 5) | (header["reserved_bits"] << 6))
        prefix = self._header.pack(len(identifier), *(header[key] for key in self._keys), descriptor)
        pixels = b"".join(CODECS["u8"].encode(pixel[key]) for pixel in value["pixels"] for key in self._channels)
        return prefix + identifier + pixels


preview_tga = _PreviewTga()
DECODERS[((("c", 19),), None)] = (
    "map.preview_tga", preview_tga,
    "the recorded test results: Preview chunk, format comparison; OBSERVED snapshot "
    "three 262175-byte type-2 uncompressed TGA images, 256x256 32-bit BGRA pixels, "
    "13-character D3DX identifier, exact header + identifier + width*height*4 layout")


def mini_placements() -> dict[tuple, list[tuple[str, object, object]]]:
    """(path, mini id or None) -> [(field name, codec, spec whose context the codec needs, or None)]."""
    out: dict[tuple, list] = {}
    for spec in REGISTRY.values():
        if spec.codec is raw or spec.codec_name == "raw":
            continue
        for placement in spec.paths:
            if placement.blob_window is not None:
                continue
            path = tuple(placement.path)
            out.setdefault((path, spec.mini_id), []).append((spec.name, spec.codec, spec if spec.context else None))
            for b in spec.context:
                key = (path[:b["anchor_depth"]] + tuple(b["rel_path"]), b["mini_id"])
                out.setdefault(key, []).append((f"{spec.name}.{b['name']}", CODECS[b["codec_name"]], None))
    for key, (name, codec, _evidence) in DECODERS.items():
        out.setdefault(key, []).append((name, codec, None))
    return out


def _context(spec, roots: list, ancestors: list) -> dict | None:
    """The decoded values of a context codec's bindings, or None when any binding is absent, unset or
    undecodable (the unit then stays opaque; a malformed binding is a finding, never a crash)."""
    ctx = {}
    try:
        for b in spec.context:
            if b["anchor_depth"] == 0:
                level = roots
            else:
                anchor = ancestors[b["anchor_depth"] - 1]
                if not isinstance(anchor.body, ChunkBody):   # an anchor on a raw or mini body has no children
                    return None
                level = anchor.body.children
            target = None
            for _kind, ident in b["rel_path"]:
                target = next((n for n in level if n.type_id == ident), None)
                if target is None:
                    return None
                level = target.body.children if isinstance(target.body, ChunkBody) else []
            if target is None or not isinstance(target.body, MiniBody):
                return None
            mini = next((m for m in target.body.minis if m.mini_id == b["mini_id"]), None)
            codec = CODECS[b["codec_name"]]
            unset = getattr(codec, "is_unset", None)
            if mini is None or (unset is not None and unset(mini.payload)):
                return None
            ctx[b["name"]] = codec.decode(mini.payload)
    except _ERRORS:
        return None
    return ctx


def _decodes(codec, payload: bytes, ctx: dict | None) -> bool:
    try:
        if ctx is not None:
            return codec.encode(codec.decode(payload, ctx), ctx) == payload
        if getattr(codec, "is_unset", None) is not None and codec.is_unset(payload):
            return codec.encode(None) == payload
        return codec.encode(codec.decode(payload)) == payload
    except _ERRORS:
        return False


def opaque_units(tf: TedFile) -> list[str]:
    table = mini_placements()
    out: list[str] = []

    def walk(nodes, path, ancestors):
        for node in nodes:
            p = path + (("c", node.type_id),)
            label = "/".join(str(i) for _k, i in p)
            here = ancestors + [node]
            if isinstance(node.body, ChunkBody):
                walk(node.body.children, p, here)
            elif isinstance(node.body, MiniBody):
                for m in node.body.minis:
                    if not any(_decodes(codec, m.payload, None) for _n, codec, spec in table.get((p, m.mini_id), [])
                               if spec is None):
                        out.append(f"mini-payload {label} mini {m.mini_id}")
            else:
                ok = False
                for _n, codec, spec in table.get((p, None), []):
                    ctx = _context(spec, tf.roots, here) if spec is not None else None
                    if (spec is None or ctx is not None) and _decodes(codec, node.body.payload, ctx):
                        ok = True
                        break
                if not ok:
                    out.append(f"raw-body {label}")

    walk(tf.roots, (), [])
    if tf.tail:
        out.append("tail")
    return out


def units(tf: TedFile):
    """Every byte-kept unit as (label, payload), labelled as opaque_units labels them, for the survey's dump."""
    out: list[tuple[str, bytes]] = []

    def walk(nodes, path):
        for node in nodes:
            p = path + (str(node.type_id),)
            label = "/".join(p)
            if isinstance(node.body, ChunkBody):
                walk(node.body.children, p)
            elif isinstance(node.body, MiniBody):
                out.extend((f"mini-payload {label} mini {m.mini_id}", m.payload) for m in node.body.minis)
            else:
                out.append((f"raw-body {label}", node.body.payload))

    walk(tf.roots, ())
    if tf.tail:
        out.append(("tail", tf.tail))
    return out
