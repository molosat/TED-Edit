"""ted_fields.py -- codecs + the field registry-as-report (typed-views spec
#2, §5). Stdlib-only, no tree knowledge in codecs (§5.2): pure
decode/encode pairs; decode raises CodecInvalid on constraint violation
(callers map it to the Ambiguous(codec-invalid) read state, never coerce);
encode refuses out-of-range/non-finite values BEFORE any tree mutation.
All integers/floats little-endian; floats IEEE-754 binary32. Non-finite
floats are codec-invalid in every float codec (§5.2)."""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field


class CodecInvalid(ValueError):
    """Payload/value violates the codec. Carries the offending raw bytes
    (or None for value-side refusals) so Ambiguous reads can report them."""

    def __init__(self, message: str, raw: bytes | None = None) -> None:
        super().__init__(message)
        self.raw = raw


def _f32_from(payload: bytes) -> float:
    if len(payload) != 4:
        raise CodecInvalid(f"f32 needs 4 bytes, got {len(payload)}", payload)
    v = struct.unpack("<f", payload)[0]
    if not math.isfinite(v):
        raise CodecInvalid("non-finite f32 payload", payload)
    return v


def _f32_to(value: object) -> bytes:
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise CodecInvalid(f"not a number: {value!r}") from None
    if not math.isfinite(v):
        raise CodecInvalid(f"non-finite value: {v!r}")
    try:
        return struct.pack("<f", v)
    except OverflowError:
        raise CodecInvalid(f"value outside f32 range: {v!r}") from None


class _F32:
    def decode(self, payload: bytes) -> float: return _f32_from(payload)
    def encode(self, value: object) -> bytes: return _f32_to(value)
    def is_unset(self, payload: bytes) -> bool: return False


class _F32Degrees(_F32):
    """Stored value IS degrees (dome angles) -- 1:1 with the editor panel."""


class _F32Radians(_F32):
    """Stored radians; the CLI/API value is DEGREES (the editor's unit)."""

    def decode(self, payload: bytes) -> float:
        return math.degrees(_f32_from(payload))

    def encode(self, value: object) -> bytes:
        try:
            deg = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise CodecInvalid(f"not a number: {value!r}") from None
        if not math.isfinite(deg):
            raise CodecInvalid(f"non-finite value: {deg!r}")
        return _f32_to(math.radians(deg))


class _Vec3F32:
    def decode(self, payload: bytes) -> tuple[float, float, float]:
        if len(payload) != 12:
            raise CodecInvalid(f"vec3 needs 12 bytes, got {len(payload)}", payload)
        vals = struct.unpack("<3f", payload)
        if not all(math.isfinite(v) for v in vals):
            raise CodecInvalid("non-finite vec3 component", payload)
        return vals

    def encode(self, value: object) -> bytes:
        try:
            a, b, c = value  # type: ignore[misc]
        except (TypeError, ValueError):
            raise CodecInvalid(f"not a 3-tuple: {value!r}") from None
        return b"".join(_f32_to(x) for x in (a, b, c))

    def is_unset(self, payload: bytes) -> bool: return False


class _Vec3Rgb255(_Vec3F32):
    """Stored floats are channel/255 exactly (an earlier PR). Canonical value is
    the float triple. verification criteria's views layer owns round(v*255) display and the
    ``exact`` flag; both remain presentation, not codec behavior."""

    def encode(self, value: object) -> bytes:
        try:
            a, b, c = value  # type: ignore[misc]
            channels = tuple(float(v) for v in (a, b, c))
        except (TypeError, ValueError):
            raise CodecInvalid(f"not a numeric RGB triple: {value!r}") from None
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in channels):
            raise CodecInvalid(f"RGB channel outside [0.0, 1.0]: {value!r}")
        return b"".join(_f32_to(v) for v in channels)


class _U32Enum:
    def __init__(self, table: dict[int, str]) -> None:
        self.table = dict(table)
        self._rev = {name: num for num, name in self.table.items()}
        if len(self._rev) != len(self.table):
            raise CodecInvalid("enum table contains duplicate names")

    def decode(self, payload: bytes) -> str:
        if len(payload) != 4:
            raise CodecInvalid(f"u32 needs 4 bytes, got {len(payload)}", payload)
        num = struct.unpack("<I", payload)[0]
        if num not in self.table:
            raise CodecInvalid(f"enum value {num} not in table", payload)
        return self.table[num]

    def encode(self, value: object) -> bytes:
        try:
            num = self._rev[value]  # type: ignore[index]
        except (KeyError, TypeError):
            raise CodecInvalid(f"enum name {value!r} not in table") from None
        return struct.pack("<I", num)

    def is_unset(self, payload: bytes) -> bool: return False


class _U8:
    def decode(self, payload: bytes) -> int:
        if len(payload) != 1:
            raise CodecInvalid(f"u8 needs 1 byte, got {len(payload)}", payload)
        return payload[0]

    def encode(self, value: object) -> bytes:
        if (isinstance(value, bool) or not isinstance(value, int)
                or not 0 <= value <= 255):
            raise CodecInvalid(f"u8 out of range: {value!r}")
        return bytes((value,))

    def is_unset(self, payload: bytes) -> bool: return False


def _check_ascii(body: bytes, raw_payload: bytes | None = None) -> str:
    if not body or any(b < 0x20 or b > 0x7E for b in body):
        raise CodecInvalid("not printable ASCII (or empty)", raw_payload)
    return body.decode("ascii")


class _Asciiz:
    unset_sentinel: bytes | None = None

    def decode(self, payload: bytes) -> str:
        if len(payload) < 2 or payload[-1] != 0 or b"\x00" in payload[:-1]:
            raise CodecInvalid("asciiz framing violation", payload)
        return _check_ascii(payload[:-1], payload)

    def encode(self, value: object) -> bytes:
        if value is None and self.unset_sentinel is not None:
            return self.unset_sentinel
        if not isinstance(value, str) or not value:
            raise CodecInvalid(f"asciiz needs a non-empty str: {value!r}")
        try:
            body = value.encode("ascii", errors="strict")
        except UnicodeEncodeError:
            raise CodecInvalid(f"asciiz needs printable ASCII: {value!r}") from None
        _check_ascii(body)
        return body + b"\x00"

    def is_unset(self, payload: bytes) -> bool:
        return self.unset_sentinel is not None and payload == self.unset_sentinel


class _AsciizOrUnset(_Asciiz):
    """The sentinel is not a decoded value: the typed-views two-phase read
    contract requires callers to invoke is_unset() before decode()."""

    unset_sentinel = b"\x00"


class _Utf16z:
    """Framing per the P3 survey (engine-notes 2026-08-26): UTF-16LE code
    units, single trailing 0x0000 terminator, no interior NULs."""

    def decode(self, payload: bytes) -> str:
        if (len(payload) < 2 or len(payload) % 2
                or payload[-2:] != b"\x00\x00"):
            raise CodecInvalid("utf16z framing violation", payload)
        body = payload[:-2]
        units = [body[i:i + 2] for i in range(0, len(body), 2)]
        if b"\x00\x00" in units:
            raise CodecInvalid("interior NUL code unit", payload)
        try:
            return body.decode("utf-16-le")
        except UnicodeDecodeError:
            raise CodecInvalid("undecodable UTF-16LE", payload) from None

    def encode(self, value: object) -> bytes:
        if not isinstance(value, str):
            raise CodecInvalid(f"utf16z needs a str: {value!r}")
        if "\x00" in value:
            raise CodecInvalid("utf16z value contains interior NUL")
        try:
            return value.encode("utf-16-le") + b"\x00\x00"
        except UnicodeEncodeError:
            raise CodecInvalid(f"undecodable UTF-16 value: {value!r}") from None

    def is_unset(self, payload: bytes) -> bool: return False


class _Raw:
    """Read-only hex passthrough for unexposed rows (§5.2)."""

    def decode(self, payload: bytes) -> str: return payload.hex()

    def encode(self, value: object) -> bytes:
        raise CodecInvalid("raw fields are never writable")

    def is_unset(self, payload: bytes) -> bool: return False


f32 = _F32()
f32_degrees = _F32Degrees()
f32_radians = _F32Radians()
vec3_f32 = _Vec3F32()
vec3_rgb255 = _Vec3Rgb255()
u8 = _U8()
asciiz = _Asciiz()
asciiz_or_unset = _AsciizOrUnset()
utf16z = _Utf16z()
raw = _Raw()


def u32_enum(table: dict[int, str]) -> _U32Enum:
    return _U32Enum(table)


CODECS = {
    "f32": f32, "f32_degrees": f32_degrees, "f32_radians": f32_radians,
    "vec3_f32": vec3_f32, "vec3_rgb255": vec3_rgb255, "u32_enum": u32_enum,
    "u8": u8, "asciiz": asciiz, "asciiz_or_unset": asciiz_or_unset,
    "utf16z": utf16z, "raw": raw,
}


# --- part 2: the registry-as-report --------------------------

MUTATION_KINDS = {"editor-control-cycle", "campaign-attempt"}
EXPERIMENT_KINDS = MUTATION_KINDS | {
    "editor-value-correlation", "corpus-survey", "editor-oracle"}
ACCESS_VALUES = {
    "read-write", "read-write-oracle", "read-only", "blocked", "unexposed"}


@dataclass(frozen=True)
class FixingExperiment:
    kind: str
    identifier: str


@dataclass(frozen=True)
class PlacementSpec:
    path: tuple                      # kernel (kind, id) chunk path
    writable: bool
    grammar_evidence: str            # citation: "<filekey>:<needle>"
    grammar_grade: str               # transcribed: OBSERVED / cited / THEORY
    fixing_experiment_ref: FixingExperiment | None = None
    placement_citation: str | None = None


@dataclass(frozen=True)
class FieldSpec:
    name: str
    paths: tuple
    mini_id: int
    codec: object
    codec_name: str
    constraints: dict
    payload_lengths: object          # int (enforced) or (min,max) descriptive
    candidate_codecs: tuple          # (("codec", "why rejected"),...) or ()
    distribution: str
    fixing_experiment: tuple
    applicability: str
    access: str
    concomitants: tuple              # ({"path":..., "mini_id":..., "encoding": "decoded"|"undecoded", "note":...},)
    grade: str
    evidence: tuple


from .ted_format import ANY  # noqa: E402  (keeps codec section tree-agnostic)

_ENV_PATH = (("c", 0x01), ("c", 0x100), ("c", 0x4), ("c", 0x6))
_OBJ_XFORM_PATH = ((
    ("c", 0x01), ("c", 0x102), ("c", 0x01), ("c", 0x44C),
    ("c", 0x459), ("c", 0x4B0),
),)
_PROPS_PATH = (("c", 0x00),)
# Direct-root terrain placements (former records 6-9) RETIRED to raw 2026-08-26;
# only the wrapped 0x01->0x101 placements remain grammar-legal.
_TPROPS_WRAPPED = (("c", 0x01), ("c", 0x101), ("c", 0x00))
_LAYER_WRAPPED = (("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", ANY))
_ENV_GRAMMAR = "grammar:Canonical path `c:1:0/c:256:0/c:4:0/c:6:0`"
_OBJ_GRAMMAR = "grammar:object 0x44C/0x459/0x4B0 (spec #3 §2)"
_PROPS_GRAMMAR = "grammar:`(('c',0x00),)`"
_MAP_SITE = "grammar:relation=payload-length-change path=c:0:0"
_ENV_SCHEMA = "chunks:## Environment record (0x100 → 0x4 → 0x6) field schema"
_ENV_STRINGS = "chunks:**String axes:**"
_ENV_NUMERIC = "chunks:**Numeric / color fields**"
_ENV_ANGLES = "chunks:The **sun/fill light** angles"
_ENV_COLORS = "chunks:**Colors** store as vec3 f32"
_WRAPPED_TERRAIN_GRAMMAR = "chunks:body wrapper (0x01)"

_FINITE = {"finite": True}
_RGB = {"components": 3, "range": (0.0, 1.0), "finite": True}
_ASCII = {"encoding": "printable-ascii", "terminator": "nul", "max_payload": 255}
_ASCII_OR_UNSET = {**_ASCII, "unset_sentinel": "00"}
_RAW = {"writable": False}
_WEATHER_TABLE = {0: "Clear", 1: "Rain", 2: "Snow", 3: "Sandstorm", 4: "Ash"}
_WEATHER_CODEC = u32_enum(_WEATHER_TABLE)


def _fx(kind: str, identifier: str) -> FixingExperiment:
    return FixingExperiment(kind, identifier)


def _env_placement(fixing: FixingExperiment, writable: bool) -> PlacementSpec:
    return PlacementSpec(
        _ENV_PATH,
        writable,
        _ENV_GRAMMAR,
        "OBSERVED",
        fixing if writable else None,
        _ENV_GRAMMAR if writable else None,
    )


def _field(
    name: str,
    paths: tuple,
    mini_id: int,
    codec: object,
    codec_name: str,
    constraints: dict,
    payload_lengths: object,
    candidate_codecs: tuple,
    distribution: str,
    fixing_experiment: tuple,
    applicability: str,
    access: str,
    concomitants: tuple,
    grade: str,
    evidence: tuple,
) -> FieldSpec:
    return FieldSpec(
        name, paths, mini_id, codec, codec_name, constraints, payload_lengths,
        candidate_codecs, distribution, fixing_experiment, applicability,
        access, concomitants, grade, evidence,
    )


REGISTRY: dict[str, FieldSpec] = {}


# Controlled color mutations: every writable placement is the canonical,
# wrapped environment record proven by P1 and cited by the an earlier PR cycles.
for _name, _mini, _experiment in (
    ("env.sun_diffuse", 0x00, "PR#58-swatch-1075"),
    ("env.fill1_diffuse", 0x01, "PR#58-swatch-1077"),
    ("env.fill2_diffuse", 0x02, "PR#58-swatch-1078"),
    ("env.sun_specular", 0x03, "PR#58-swatch-1076"),
    ("env.sun_ambient", 0x04, "PR#58-swatch-1074"),
    ("env.fog_color", 0x0F, "PR#58-swatch-1057"),
    ("env.shadow_color", 0x17, "PR#58-swatch-1079"),
):
    _fixing = _fx("editor-control-cycle", _experiment)
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, True),), _mini,
        vec3_rgb255, "vec3_rgb255", _RGB, 12, (),
        "229 records / 101 land maps; controlled an earlier PR sentinel cycle",
        (_fixing,), "land", "read-write", (), "cited",
        (_ENV_SCHEMA, _ENV_COLORS),
    )


# OCR/value-correlated scalars are typed reads, but lack a mutation-kind
# fixing experiment and therefore stay read-only under the §5.3 gate.
for _name, _mini in (
    ("env.sun_intensity", 0x05),
    ("env.fill1_intensity", 0x06),
    ("env.fill2_intensity", 0x07),
):
    _fixing = _fx("editor-value-correlation", "PR#56-ocr")
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, False),), _mini,
        f32, "f32", _FINITE, 4, (),
        "229 records / 101 land maps; editor-value correlation",
        (_fixing,), "land", "read-only", (), "cited", (_ENV_NUMERIC,),
    )

for _name, _mini in (
    ("env.sun_z", 0x08),
    ("env.fill1_z", 0x09),
    ("env.fill2_z", 0x0A),
    ("env.sun_tilt", 0x0B),
    ("env.fill1_tilt", 0x0C),
    ("env.fill2_tilt", 0x0D),
):
    _fixing = _fx("editor-value-correlation", "PR#56-ocr")
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, False),), _mini,
        f32_radians, "f32_radians", _FINITE, 4, (),
        "229 records / 101 land maps; radians in TED, degrees in editor",
        (_fixing,), "land", "read-only", (), "cited", (_ENV_ANGLES,),
    )

_fixing = _fx("editor-value-correlation", "PR#54-panel")
REGISTRY["env.fog_enabled"] = _field(
    "env.fog_enabled", (_env_placement(_fixing, False),), 0x10,
    u8, "u8", {"values": (0, 1)}, 1, (),
    "229 records / 101 land maps: 213 on / 16 off",
    (_fixing,), "land", "read-only", (), "cited",
    ("chunks:| `0x10` u8 | Fog Enabled (213 on / 16 off) | cited |",),
)

for _name, _mini in (("env.fog_start", 0x11), ("env.fog_end", 0x12)):
    _fixing = _fx("editor-value-correlation", "PR#53-correlation")
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, False),), _mini,
        f32, "f32", _FINITE, 4, (),
        "229 records / 101 land maps; fog start <= end in 229/229",
        (_fixing,), "land", "read-only", (), "cited",
        ("chunks:| `0x11`/`0x12` f32 | Fog Start / Fog End",),
    )

_fixing = _fx("editor-control-cycle", "PR#58-combo-1103")
REGISTRY["env.weather"] = _field(
    "env.weather", (_env_placement(_fixing, False),), 0x13,
    _WEATHER_CODEC, "u32_enum", {"values": _WEATHER_TABLE}, 4, (),
    "editor list ordering plus PR#58 combo-1103 cycle: Clear=0, Rain=1, "
    "Snow=2, Sandstorm=3, Ash=4; corpus counts not asserted",
    (_fixing,), "land", "read-only",
    ({"path": _PROPS_PATH, "mini_id": 0x04, "encoding": "undecoded",
      "note": "editor-maintained weather companion; index-vs-bitmask unresolved"},),
    "cited", ("chunks:| `0x13` u32 | Weather enum, list-ordered:",),
)

_fixing = _fx("corpus-survey", "env-0x100-101map")
REGISTRY["env.name"] = _field(
    "env.name", (_env_placement(_fixing, False),), 0x14,
    asciiz, "asciiz", _ASCII, (2, 255), (),
    "present in 229/229 records across 101 land maps",
    (_fixing,), "land", "read-only", (), "cited", (_ENV_STRINGS,),
)


# Skydome strings and rotations have mutation-kind evidence. The secondary
# string and all four rotations share an earlier PR's one-control-at-a-time cycles.
_fixing = _fx("campaign-attempt", "E04-attempt-003")
REGISTRY["env.skydome_primary"] = _field(
    "env.skydome_primary", (_env_placement(_fixing, True),), 0x19,
    asciiz, "asciiz", _ASCII, (2, 255), (),
    "present in 229/229 records across 101 land maps",
    (_fixing,), "land", "read-write", (), "cited",
    (_ENV_STRINGS, "notes:E04-attempt-003"),
)

_fixing = _fx("editor-control-cycle", "PR#57-combo-1106")
REGISTRY["env.skydome_secondary"] = _field(
    "env.skydome_secondary", (_env_placement(_fixing, True),), 0x1A,
    asciiz_or_unset, "asciiz_or_unset", _ASCII_OR_UNSET, (1, 255), (),
    "229 records / 101 land maps: set 23, unset 206",
    (_fixing,), "land", "read-write", (), "cited", (_ENV_STRINGS,),
)

for _name, _mini in (
    ("env.dome1_tilt", 0x1D),
    ("env.dome2_tilt", 0x1E),
    ("env.dome1_z", 0x1F),
    ("env.dome2_z", 0x20),
):
    _fixing = _fx("editor-control-cycle", "PR#57-dome-spinners")
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, True),), _mini,
        f32_degrees, "f32_degrees", _FINITE, 4,
        (("f32_radians", "dome angles store 1:1 degrees — PR#57 measured"),),
        "229 records / 101 land maps; an earlier PR one-spinner mutation",
        (_fixing,), "land", "read-write", (), "cited", (_ENV_ANGLES,),
    )


for _name, _mini in (
    ("env.bloom_strength", 0x23),
    ("env.bloom_size", 0x28),
    ("env.weather_cutoff", 0x24),
    ("env.wind_heading", 0x2B),
    ("env.wind_speed", 0x2C),
    ("env.wind_size", 0x2D),
    ("env.wind_speed2", 0x2E),
):
    _fixing = _fx("editor-value-correlation", "PR#56-ocr")
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, False),), _mini,
        f32, "f32", _FINITE, 4, (),
        "229 records / 101 land maps; editor-value correlation",
        (_fixing,), "land", "read-only", (), "cited", (_ENV_NUMERIC,),
    )

_fixing = _fx("corpus-survey", "env-0x100-101map")
REGISTRY["env.weather_scenario"] = _field(
    "env.weather_scenario", (_env_placement(_fixing, False),), 0x29,
    asciiz_or_unset, "asciiz_or_unset", _ASCII_OR_UNSET, (1, 255), (),
    "229 records / 101 land maps: set 117, unset 112; combo 1097 not driven",
    (_fixing,), "land", "read-only", (), "cited", (_ENV_STRINGS,),
)
REGISTRY["env.cloud_texture"] = _field(
    "env.cloud_texture", (_env_placement(_fixing, False),), 0x2F,
    asciiz, "asciiz", _ASCII, (2, 255), (),
    "229 records / 101 land maps: W_Clouds00.tga in every sampled record",
    (_fixing,), "land", "read-only", (), "cited", (_ENV_STRINGS,),
)


# Unknown/constant env minis remain visible in the report without exposing a
# typed read. Their placements are grammar-proven, but semantics are not.
for _name, _mini, _distribution in (
    ("env.unknown_0x15", 0x15, "229 records / 101 land maps; semantics unknown"),
    ("env.unknown_0x21", 0x21, "229 records / 101 land maps: 0 in vanilla survey"),
    ("env.const_0x1b", 0x1B, "229 records / 101 land maps: constant 1.0"),
    ("env.const_0x1c", 0x1C, "229 records / 101 land maps: constant 1.0"),
):
    _fixing = _fx("corpus-survey", "env-0x100-101map")
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, False),), _mini,
        raw, "raw", _RAW, 4 if _mini in (0x21, 0x1B, 0x1C) else 12, (),
        _distribution, (_fixing,), "land", "unexposed", (),
        "working-theory", (_ENV_NUMERIC,),
    )


_fixing = _fx("campaign-attempt", "E02-attempt-001")
REGISTRY["map.name"] = _field(
    "map.name",
    (PlacementSpec(_PROPS_PATH, True, _PROPS_GRAMMAR, "OBSERVED", _fixing, _MAP_SITE),),
    0x08, utf16z, "utf16z",
    {"encoding": "utf-16-le", "terminator": "0000", "interior_nul": False},
    (2, 80), (("asciiz", "409 shipped witnesses use UTF-16LE framing"),),
    "439 shipped maps: present 409, absent 30; present payloads 2–80 bytes",
    (_fixing,), "both", "read-write", (), "cited",
    ("chunks:**Properties mini `0x08` (map name):**",
     "notes:## 2026-08-26 — map-properties mini 0x08 framing (P3 survey)"),
)


for _slot, _mini, _attempt, _site_terminal, _journal_hash in (
    (0, 29, "E09a-attempt-001",
     "m:21:0",
     "ca47103ab9c78c7391775d8a87a18b8c4056392d4a3ea2f5e08d2ae72d143d4a"),
    (1, 30, "E09b-attempt-001",
     "m:23:0",
     "f0363ce299666d95cdef1e72f0058d21750ca3fd397c0468c430c7953ca5ae9b"),
    (2, 31, "E09c-attempt-001",
     "m:24:0",
     "ad99bcde7f6fdc5e44ef89b8a6957e56a7b8838a4ffbd75cb8b63dfb8b58e001"),
):
    _name = f"terrain.water_texture_{_slot}"
    _fixing = _fx("campaign-attempt", _attempt)
    _read_fixing = _fx("corpus-survey", "ted.py-parsers")
    REGISTRY[_name] = _field(
        _name,
        (
            PlacementSpec(_TPROPS_WRAPPED, False, _WRAPPED_TERRAIN_GRAMMAR,
                          "cited"),
        ),
        _mini, asciiz_or_unset, "asciiz_or_unset",
        {
            **_ASCII_OR_UNSET,
            "unset_sentinel_observation": (
                "C01-attempt-013: mini 31 payload is one-byte 00 while minis 29/30 "
                "are W_WaterBump00.tga; see the recorded test results 2026-08-26 "
                "E09 real-pair re-diff invalidates water texture write evidence"
            ),
            "write_evidence_reassignment": (
                f"E09 mutation {_attempt} landed at terrain-props float mini "
                f"{int(_site_terminal.split(':')[1])} ({_site_terminal}), not texture-name "
                f"mini {_mini}; real-pair re-diff 2026-08-26; texture-name write "
                "evidence does not exist; see the recorded test results 2026-08-26 "
                "E09 real-pair re-diff invalidates water texture write evidence"
            ),
        },
        (1, 255), (),
        "land-map terrain-props corpus; read interpretation from auditor parser; "
        "no texture-name mutation evidence",
        (_read_fixing, _fixing), "land", "read-only", (), "cited",
        (f"chunks:| {_mini} | terrain-props", f"notes:{_journal_hash}",
         "notes:mini 31 carries the one-byte unset sentinel"),
    )


for _name, _mini, _evidence in (
    ("terrain.layer_color", 12,
     "chunks:| 12 | layer chunk (under layer-list `0x02`) | color/diffuse terrain texture |"),
    ("terrain.layer_normal", 19,
     "chunks:| 19 | layer chunk (under layer-list `0x02`) | normal map texture |"),
):
    _fixing = _fx("corpus-survey", "ted.py-parsers")
    REGISTRY[_name] = _field(
        _name,
        (
            PlacementSpec(_LAYER_WRAPPED, False, _WRAPPED_TERRAIN_GRAMMAR, "cited"),
        ),
        _mini, asciiz, "asciiz", _ASCII, (2, 255), (),
        "land maps: median approximately 33 terrain textures per map",
        (_fixing,), "land", "read-only", (), "cited", (_evidence,),
    )


for _name, _attempt, _evidence in (
    ("terrain.height", "E06", "spec:- E06 raise one height vertex (B0)."),
    ("terrain.passability", "E07", "spec:- E07 toggle one passability cell (B0)."),
):
    _fixing = _fx("campaign-attempt", _attempt)
    REGISTRY[_name] = _field(
        _name, (), -1, raw, "raw", _RAW, None, (), "unsampled",
        (_fixing,), "land", "unexposed", (), "working-theory", (_evidence,),
    )


for _name, _mini, _codec, _codec_name, _candidates, _evidence in (
    ("object.position", 0x04, vec3_f32, "vec3_f32", (),
     "chunks:exactly one pair, positionally:"),
    ("object.rotation", 0x05, vec3_f32, "vec3_f32",
     (("f32_radians", "E08c stores three float32 degrees 1:1"),),
     "chunks:**Angle encoding: degrees, 1:1 — not radians.**"),
):
    REGISTRY[_name] = _field(
        _name, (
            PlacementSpec(
                _OBJ_XFORM_PATH[0], True, _OBJ_GRAMMAR, "OBSERVED",
                _fx("editor-oracle", "P2"), _OBJ_GRAMMAR,
            ),
        ), _mini, _codec, _codec_name,
        {"components": 3, "finite": True, "unit": "degrees" if _mini == 0x05 else "world"},
        12, _candidates,
        "one E08c editor-save treatment; vanilla object framing inconclusive",
        (_fx("editor-oracle", "P2"),), "land", "read-write-oracle", (), "OBSERVED",
        (_evidence, _OBJ_GRAMMAR),
    )
