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


class _Vec3OrScalarF32(_Vec3F32):
    """Keep existing vec3 tuples; tag the shipped four-byte scalar variant.

    The scalar's meaning is unverified; it is never expanded into a vector.
    """

    def decode(self, payload: bytes) -> tuple[float, float, float] | dict:
        if len(payload) == 4:
            return {"form": "scalar", "value": _f32_from(payload)}
        return super().decode(payload)

    def encode(self, value: object) -> bytes:
        if isinstance(value, dict):
            if set(value) != {"form", "value"} or value["form"] != "scalar":
                raise CodecInvalid(f"invalid scalar form: {value!r}")
            return _f32_to(value["value"])
        return super().encode(value)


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


class _U32:
    def decode(self, payload: bytes) -> int:
        if len(payload) != 4:
            raise CodecInvalid(f"u32 needs 4 bytes, got {len(payload)}", payload)
        return struct.unpack("<I", payload)[0]

    def encode(self, value: object) -> bytes:
        if (isinstance(value, bool) or not isinstance(value, int)
                or not 0 <= value <= 0xFFFFFFFF):
            raise CodecInvalid(f"u32 out of range: {value!r}")
        return struct.pack("<I", value)

    def is_unset(self, payload: bytes) -> bool: return False


class _ScalarRange:
    """Bound a scalar codec without changing its storage type or other rows."""

    def __init__(self, codec, minimum, maximum) -> None:
        self.codec = codec
        self.minimum = minimum
        self.maximum = maximum

    def _check(self, value, raw=None) -> None:
        if not self.minimum <= value <= self.maximum:
            raise CodecInvalid(
                f"value outside [{self.minimum}, {self.maximum}]: {value!r}",
                raw)

    def decode(self, payload: bytes):
        value = self.codec.decode(payload)
        self._check(value, payload)
        return value

    def encode(self, value: object) -> bytes:
        payload = self.codec.encode(value)
        # Check before f32 rounding can make an out-of-range input valid.
        # The underlying codec validates the type first.
        self._check(float(value) if isinstance(self.codec, _F32) else value)
        return payload

    def is_unset(self, payload: bytes) -> bool:
        return self.codec.is_unset(payload)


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


class _AsciizLatin1OrUnset(_AsciizOrUnset):
    """NUL-framed names, with lossless latin-1 text for non-ASCII bytes.

    Only the layer-color row has shipped evidence for this broader text
    domain. The single NUL remains unset through the two-phase contract.
    """

    def decode(self, payload: bytes) -> str:
        if len(payload) < 2 or payload[-1] != 0 or b"\x00" in payload[:-1]:
            raise CodecInvalid("asciiz framing violation", payload)
        return payload[:-1].decode("latin-1")

    def encode(self, value: object) -> bytes:
        if value is None:
            return self.unset_sentinel
        if not isinstance(value, str) or not value or "\x00" in value:
            raise CodecInvalid(f"name needs a non-empty NUL-free str: {value!r}")
        try:
            return value.encode("latin-1") + b"\x00"
        except UnicodeEncodeError:
            raise CodecInvalid(f"name needs latin-1 text: {value!r}") from None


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
vec3_or_scalar_f32 = _Vec3OrScalarF32()
vec3_rgb255 = _Vec3Rgb255()
u8 = _U8()
u32 = _U32()
asciiz = _Asciiz()
asciiz_or_unset = _AsciizOrUnset()
asciiz_latin1_or_unset = _AsciizLatin1OrUnset()
utf16z = _Utf16z()
raw = _Raw()


class _Grid:
    """Context codec: flat storage-order elements; the codec
    never reshapes into rows and needs no layout knowledge."""

    def _check_ctx(self, ctx: dict) -> tuple[int, int]:
        try:
            nx, ny = ctx["nx"], ctx["ny"]
        except (TypeError, KeyError):
            raise CodecInvalid(f"grid ctx needs nx and ny: {ctx!r}") from None
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0
               for v in (nx, ny)):
            raise CodecInvalid(f"grid ctx dims invalid: {ctx!r}")
        return nx, ny

    def decode(self, payload: bytes, ctx: dict) -> dict:
        nx, ny = self._check_ctx(ctx)
        if len(payload) != nx * ny * 4:
            raise CodecInvalid(
                f"grid length law violated: {len(payload)} != {nx}*{ny}*4",
                payload)
        return {"nx": nx, "ny": ny,
                "elements": [self._element_from(payload[i:i + 4])
                             for i in range(0, len(payload), 4)]}

    def encode(self, value: object, ctx: dict) -> bytes:
        nx, ny = self._check_ctx(ctx)
        if (not isinstance(value, dict)
                or value.get("nx") != nx or value.get("ny") != ny
                or not isinstance(value.get("elements"), list)):
            raise CodecInvalid(f"grid value shape invalid: {value!r}")
        elements = value["elements"]
        if len(elements) != nx * ny:
            raise CodecInvalid(
                f"grid needs {nx * ny} elements, got {len(elements)}")
        return b"".join(self._element_to(v) for v in elements)


class _GridF32(_Grid):
    def _element_from(self, chunk: bytes) -> float: return _f32_from(chunk)
    def _element_to(self, value: object) -> bytes: return _f32_to(value)


class _GridU32(_Grid):
    def _element_from(self, chunk: bytes) -> int: return u32.decode(chunk)
    def _element_to(self, value: object) -> bytes: return u32.encode(value)


grid_f32 = _GridF32()
grid_u32 = _GridU32()
CONTEXT_CODECS = {"grid_f32": grid_f32, "grid_u32": grid_u32}


def u32_enum(table: dict[int, str]) -> _U32Enum:
    return _U32Enum(table)


CODECS = {
    "f32": f32, "f32_degrees": f32_degrees, "f32_radians": f32_radians,
    "vec3_f32": vec3_f32, "vec3_rgb255": vec3_rgb255, "u32_enum": u32_enum,
    "vec3_or_scalar_f32": vec3_or_scalar_f32,
    "u8": u8, "u32": u32, "asciiz": asciiz, "asciiz_or_unset": asciiz_or_unset,
    "asciiz_latin1_or_unset": asciiz_latin1_or_unset,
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
    # t-series (2026-09-01): the blob window moved from FieldSpec to the
    # placement so one row can pair a mini placement with a guarded-cell
    # placement in a raw leaf (land c:10C mini vs space c:105 cell).
    blob_window: "dict | None" = None


@dataclass(frozen=True)
class FieldSpec:
    name: str
    paths: tuple
    mini_id: int | None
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
    context: tuple = ()              # ({"name","anchor_depth","rel_path","mini_id","codec_name"},)
    layout: "dict | None" = None     # the design notes layout schema; every token nullable


_LAYOUT_KEYS = {"fast_axis_mini", "x_axis_storage", "y_axis_storage",
                "x_reversed", "y_reversed"}
_BLOB_WINDOW_KEYS = {"byte_offset", "byte_length", "guard_prefix",
                     "blob_length"}


def blob_window_is_valid(window: "dict | None") -> bool:
    """Schema gate for PlacementSpec.blob_window (p-series scrolling banks;
    per-placement since the t-series): a scalar addressed at a fixed byte
    offset inside a raw-leaf chunk payload. ``guard_prefix`` pins the bytes
    immediately before the offset (the record's id+len header);
    ``blob_length`` pins the whole payload length. Both guards are nullable
    but recommended."""
    if window is None:
        return True
    if not isinstance(window, dict) or set(window) != _BLOB_WINDOW_KEYS:
        return False
    off, length = window["byte_offset"], window["byte_length"]
    if type(off) is not int or off < 0:
        return False
    if type(length) is not int or length <= 0:
        return False
    guard = window["guard_prefix"]
    if guard is not None:
        if not isinstance(guard, bytes) or not guard or len(guard) > off:
            return False
    blob_length = window["blob_length"]
    if blob_length is not None and (
            type(blob_length) is not int or off + length > blob_length):
        return False
    return True


def layout_is_valid(layout: "dict | None") -> bool:
    if layout is None:
        return True
    if set(layout) != _LAYOUT_KEYS:
        return False
    fast_axis_mini = layout["fast_axis_mini"]
    if (fast_axis_mini is not None
            and (type(fast_axis_mini) is not int
                 or fast_axis_mini not in (0, 1))):
        return False
    if layout["x_axis_storage"] not in ("fast", "slow", None):
        return False
    if layout["y_axis_storage"] not in ("fast", "slow", None):
        return False
    if not all(layout[k] is None or type(layout[k]) is bool
               for k in ("x_reversed", "y_reversed")):
        return False
    xs, ys = layout["x_axis_storage"], layout["y_axis_storage"]
    if xs is not None and ys is not None and {xs, ys} != {"fast", "slow"}:
        return False                 # complement invariant
    return True


def grid_constraints_valid(constraints: dict) -> bool:
    has_values = "known_values" in constraints
    has_flags = "known_flags" in constraints
    if has_values and has_flags:
        return False                 # XOR
    if not has_values and not has_flags:
        return True
    table = (constraints["known_values"] if has_values
             else constraints["known_flags"])
    return (isinstance(table, dict)
            and all(isinstance(k, int) and not isinstance(k, bool)
                    and isinstance(v, str) for k, v in table.items()))


_CONTEXT_KEYS = {"name", "anchor_depth", "rel_path", "mini_id", "codec_name"}


def context_bindings_are_valid(context: tuple) -> bool:
    """Schema gate for FieldSpec.context: every binding is a
    dict with exactly the five keys, typed as the resolver assumes, naming
    a scalar mini codec; binding names are unique."""
    if type(context) is not tuple:
        return False
    names = []
    for binding in context:
        if not isinstance(binding, dict) or set(binding) != _CONTEXT_KEYS:
            return False
        if not (isinstance(binding["name"], str) and binding["name"]):
            return False
        if type(binding["anchor_depth"]) is not int \
                or binding["anchor_depth"] < 0:
            return False
        rel = binding["rel_path"]
        if type(rel) is not tuple or not all(
                type(seg) is tuple and len(seg) == 2 and seg[0] == "c"
                and type(seg[1]) is int for seg in rel):
            return False
        if type(binding["mini_id"]) is not int:
            return False
        if binding["codec_name"] not in CODECS:
            return False
        names.append(binding["name"])
    return len(names) == len(set(names))


_ENV_PATH = (("c", 0x01), ("c", 0x100), ("c", 0x4), ("c", 0x6))
_OBJ_XFORM_PATH = ((
    ("c", 0x01), ("c", 0x102), ("c", 0x01), ("c", 0x44C),
    ("c", 0x459), ("c", 0x4B0),
),)
_PROPS_PATH = (("c", 0x00),)
# Direct-root terrain placements (former records 6-9) RETIRED to raw 2026-08-26;
# only the wrapped 0x01->0x101 placements remain grammar-legal.
_TPROPS_WRAPPED = (("c", 0x01), ("c", 0x101), ("c", 0x00))
# Concrete layer child type. Census: 13,440/13,440 layer-list children are
# 0x03 across all 439 shipped files (a local evidence script).
# V1_GRAMMAR deliberately keeps its wildcard child entry: the grammar names
# the tiling rule, the registry names the observed type. Typed layer
# semantics bind to 0x03; a foreign child is
# structural content typed views make no claims about.
_LAYER_WRAPPED = (("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", 0x03))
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
    mini_id: int | None,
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
    *,
    context: tuple = (),
    layout: "dict | None" = None,
) -> FieldSpec:
    return FieldSpec(
        name, paths, mini_id, codec, codec_name, constraints, payload_lengths,
        candidate_codecs, distribution, fixing_experiment, applicability,
        access, concomitants, grade, evidence, context, layout,
    )


REGISTRY: dict[str, FieldSpec] = {}


# Controlled color mutations: every writable placement is the canonical,
# wrapped environment record proven by P1 and cited by the an earlier PR cycles.
# Applicability "both" since the q-series (2026-09-01): every swatch was
# re-driven on the space work map (q2) and landed on the same mini, single
# site. The fog-color swatch is the exception in shape: on BOTH kinds it
# dual-writes the c:100/c:2 fog-record TLV tag0 color cell in lockstep
# (space q2 + land q3 micro-drive), so env.fog_color carries the same
# raw-offset concomitant as the fog scalars below (value at offset 10,
# guarded by its 00 0C tag+length prefix).
for _name, _mini, _experiment, _conc in (
    ("env.sun_diffuse", 0x00, "PR#58-swatch-1075", ()),
    ("env.fill1_diffuse", 0x01, "PR#58-swatch-1077", ()),
    ("env.fill2_diffuse", 0x02, "PR#58-swatch-1078", ()),
    ("env.sun_specular", 0x03, "PR#58-swatch-1076", ()),
    ("env.sun_ambient", 0x04, "PR#58-swatch-1074", ()),
    ("env.fog_color", 0x0F, "PR#58-swatch-1057",
     ({"path": (("c", 0x1), ("c", 0x100), ("c", 0x2)),
       "encoding": "raw-offset", "byte_offset": 10, "byte_length": 12,
       "guard_prefix": (0x00, 0x0C),
       "note": "c:100/c:2 fog-record TLV tag0 color cell; the swatch "
               "writes mini and blob in lockstep on both kinds (q2 space "
               "+ q3 land drives 2026-09-01; vanilla drift is one-way, "
               "blob stale vs env)"},)),
    ("env.shadow_color", 0x17, "PR#58-swatch-1079", ()),
):
    _fixing = _fx("editor-control-cycle", _experiment)
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, True),), _mini,
        vec3_rgb255, "vec3_rgb255", _RGB, 12, (),
        "229 records / 101 land maps + 179/179 space records (q-series "
        "census); controlled an earlier PR sentinel cycle; space swatch re-drive "
        "q2 2026-09-01",
        (_fixing, _fx("editor-control-cycle", "writemap-q2")),
        "both", "read-write", _conc, "cited",
        (_ENV_SCHEMA, _ENV_COLORS),
    )


# Scene-panel light scalars. The 2026-08-31 h-series drove each control in
# isolation (Force Fill Light Alignment OFF, scenario NONE) against _PILOT_B0
# (the design notes; captures pc_drive_h). The
# fill intensities' earlier "editor-derived; no isolated site" reading was
# REFUTED by the n-series clamp discovery (pc_drive_n): the
# intensity spins accept typed commits but silently CLAMP to UI maxima
# (fills [0, 0.5]; sun [0, 0.75]) — every prior fill sentinel was above
# 0.5 and collapsed to the unchanged current value, producing zero byte
# change. Below-clamp sentinels land as isolated single-site writes. The
# clamps are UI-only: one vanilla record carries fill intensity 1.0, and
# kernel writes are not range-restricted (finite only).
for _name, _mini, _hid, _note in (
    ("env.sun_intensity", 0x05, "writemap-h1",
     "isolated h-series Sun Intensity spin cycle -> single site m:5:0 "
     "(editor UI clamps to [0, 0.75]; corpus max exactly 0.75 in 624 "
     "records)"),
    ("env.fill1_intensity", 0x06, "writemap-n1",
     "isolated n-series spin commit (0.2) -> single site m:6:0; editor UI "
     "clamps to [0, 0.5], corpus max 1.0 (one record)"),
    ("env.fill2_intensity", 0x07, "writemap-n2",
     "isolated n-series spin commit (0.35) -> single site m:7:0; editor UI "
     "clamps to [0, 0.5], corpus max 1.0 (one record)"),
):
    _fixing = _fx("editor-control-cycle", _hid)
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, True),), _mini,
        f32, "f32", _FINITE, 4, (),
        "229 records / 101 land maps + 179/179 space records; " + _note,
        (_fixing, _fx("editor-control-cycle", "writemap-q1")),
        "both", "read-write",
        (), "cited", (_ENV_NUMERIC,),
    )

# Sun/fill light angles: all six earned a clean single-site landing in the
# h-series with alignment OFF (writemap h2-h7). With alignment ON the sun
# angles rewrite the fill angles too, so isolation requires the checkbox off.
# Applicability "both": the q1/q2 space drives re-landed every angle on the
# same mini with the same degree->radian conversion, single site.
for _name, _mini, _hid in (
    ("env.sun_z", 0x08, "writemap-h2"),
    ("env.fill1_z", 0x09, "writemap-h4"),
    ("env.fill2_z", 0x0A, "writemap-h6"),
    ("env.sun_tilt", 0x0B, "writemap-h3"),
    ("env.fill1_tilt", 0x0C, "writemap-h5"),
    ("env.fill2_tilt", 0x0D, "writemap-h7"),
):
    _fixing = _fx("editor-control-cycle", _hid)
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, True),), _mini,
        f32_radians, "f32_radians", _FINITE, 4, (),
        "229 records / 101 land maps + 179/179 space records; radians in "
        "TED, degrees in editor; isolated h-series spin cycle (alignment "
        "OFF) -> single site; space re-drive q1/q2 identical",
        (_fixing, _fx("editor-control-cycle", "writemap-q2")),
        "both", "read-write", (), "cited", (_ENV_ANGLES,),
    )

# Fog fields (h-series drives writemap-h11/h12/h13, promoted 2026-09-01):
# each editor fog control writes the env mini AND the c:1/c:100/c:2 blob in
# lockstep (exactly 2 sites per isolated drive). The blob decoded as the
# canonical fog TLV — [u32 0][u32 29] then tag0=color vec3, tag1=enabled u8,
# tag2=start f32, tag3=end f32 — with the SAME 37-byte shape in 381/381
# corpus maps (2026-09-01 census), so the value cells sit at fixed byte
# offsets (24/27/33) guarded by their tag+length prefixes. A CLI fog write
# dual-writes mini + blob cell (raw-offset concomitant), repairing the
# one-way drift 74 vanilla maps carry (blob stale vs env; never the reverse).
# Applicability "both": the c:2 record exists on 177/177 space maps with the
# same 37-byte shape, and the q1/q2 space drives reproduced the exact 2-site
# mini+blob lockstep for enabled, start, and end.
_FOG_BLOB_PATH = (("c", 0x1), ("c", 0x100), ("c", 0x2))

for _name, _mini, _codec, _codec_name, _constraints, _len, _off, _guard, \
        _hid, _dist, _ev in (
    ("env.fog_enabled", 0x10, u8, "u8", {"values": (0, 1)}, 1,
     24, (0x01, 0x01), "writemap-h11",
     "229 records / 101 land maps: 213 on / 16 off; isolated h-series "
     "toggle (ctrl 1098) -> env mini + blob tag1 in lockstep",
     "chunks:| `0x10` u8 | Fog Enabled (213 on / 16 off)"),
    ("env.fog_start", 0x11, f32, "f32", _FINITE, 4,
     27, (0x02, 0x04), "writemap-h12",
     "229 records / 101 land maps; fog start <= end in 229/229; isolated "
     "h-series spin (ctrl 1017) -> env mini + blob tag2 in lockstep",
     "chunks:| `0x11`/`0x12` f32 | Fog Start / Fog End"),
    ("env.fog_end", 0x12, f32, "f32", _FINITE, 4,
     33, (0x03, 0x04), "writemap-h13",
     "229 records / 101 land maps; fog start <= end in 229/229; isolated "
     "h-series spin (ctrl 1018) -> env mini + blob tag3 in lockstep",
     "chunks:| `0x11`/`0x12` f32 | Fog Start / Fog End"),
):
    _fixing = _fx("editor-control-cycle", _hid)
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, True),), _mini,
        _codec, _codec_name, _constraints, _len, (),
        _dist, (_fixing, _fx("editor-control-cycle", "writemap-q1")),
        "both", "read-write",
        ({"path": _FOG_BLOB_PATH, "encoding": "raw-offset",
          "byte_offset": _off, "byte_length": _len, "guard_prefix": _guard,
          "note": "c:100/c:2 fog-record TLV value cell; the editor writes "
                  "mini and blob in lockstep (h-series 2-site drives; "
                  "381/381 corpus shape census 2026-09-01)"},),
        "cited", (_ev,),
    )

# Weather (promoted 2026-08-31, j-series writemap-j1): the full combo-1103
# cycle Clear->Rain->Snow->Sandstorm->Ash->Clear wrote exactly 2 sites per
# step — env m:0x13 = index AND map-props c:0/m:0x04 = 1 << index (1, 2, 4,
# 8, 16), settling the companion as a BITMASK and refuting the +1-index
# theory. m:0x04 is a genuine supported-weather mask in vanilla data (63/381
# maps carry multi-bit masks, e.g. Alderaan Clear|Rain), but the editor
# rewrites it to the current weather's single bit on every combo change —
# the derived concomitant replicates that exactly. The Map Context
# Information dialog's "Map Supports Weather Types" checkboxes are inert in
# this build (toggle + OK = 0 sites, state does not persist).
# Applicability stays "land": the q2 space drive showed the space editor
# writes ONLY m:0x13 on a combo change (single site; the c:0/m:0x04 mask
# kept its stale value 1 while weather went to Rain), so the mask
# concomitant models land-only behavior and a "both" flip would diverge
# from the space editor. Revisit if concomitants ever grow kind gates.
_fixing = _fx("editor-control-cycle", "writemap-j1")
REGISTRY["env.weather"] = _field(
    "env.weather", (_env_placement(_fixing, True),), 0x13,
    _WEATHER_CODEC, "u32_enum", {"values": _WEATHER_TABLE}, 4, (),
    "editor list ordering plus PR#58/j-series combo-1103 cycles: Clear=0, "
    "Rain=1, Snow=2, Sandstorm=3, Ash=4; every j-series step 2-site "
    "(mini + mask)",
    (_fixing, _fx("editor-control-cycle", "PR#58-combo-1103")),
    "land", "read-write",
    ({"path": _PROPS_PATH, "mini_id": 0x04, "encoding": "derived",
      "derive": "weather-mask", "sources": ("env.weather",),
      "note": "supported-weather bitmask; the editor rewrites it to "
              "1 << weather on every combo change (j-series 2-site cycle; "
              "multi-bit vanilla masks are rewritten, matching the editor)"},),
    "cited", ("chunks:| `0x13` u32 | Weather enum, list-ordered:",),
)

_fixing = _fx("corpus-survey", "env-0x100-101map")
REGISTRY["env.name"] = _field(
    "env.name", (_env_placement(_fixing, False),), 0x14,
    asciiz, "asciiz", _ASCII, (2, 255), (),
    "present in 229/229 records across 101 land maps and 179/179 space "
    "records (q-series census); read-only, so \"both\" rests on presence",
    (_fixing,), "both", "read-only", (), "cited", (_ENV_STRINGS,),
)


# Skydome strings and rotations have mutation-kind evidence. The secondary
# string and all four rotations share an earlier PR's one-control-at-a-time cycles.
_fixing = _fx("campaign-attempt", "E04-attempt-003")
REGISTRY["env.skydome_primary"] = _field(
    "env.skydome_primary", (_env_placement(_fixing, True),), 0x19,
    asciiz_or_unset, "asciiz_or_unset", _ASCII_OR_UNSET, (1, 255), (),
    "present in 229/229 records across 101 land maps + 179/179 space "
    "records; q1 space combo drive -> same single-site m:0x19 write",
    (_fixing, _fx("editor-control-cycle", "writemap-q1")),
    "both", "read-write", (), "cited",
    (_ENV_STRINGS, "notes:E04-attempt-003",
     "grammar:| env.skydome_primary | 711 |"),
)

_fixing = _fx("editor-control-cycle", "PR#57-combo-1106")
REGISTRY["env.skydome_secondary"] = _field(
    "env.skydome_secondary", (_env_placement(_fixing, True),), 0x1A,
    asciiz_or_unset, "asciiz_or_unset", _ASCII_OR_UNSET, (1, 255), (),
    "229 records / 101 land maps: set 23, unset 206; q2 space combo drive "
    "-> same single-site m:0x1A write (space lists star backdrops)",
    (_fixing, _fx("editor-control-cycle", "writemap-q2")),
    "both", "read-write", (), "cited", (_ENV_STRINGS,),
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
        "229 records / 101 land maps + 179/179 space records; an earlier PR "
        "one-spinner mutation; q2 space spins landed 1:1 degrees, same mini",
        (_fixing, _fx("editor-control-cycle", "writemap-q2")),
        "both", "read-write", (), "cited", (_ENV_ANGLES,),
    )


# Bloom/cutoff scalars earned clean h-series landings (writemap h8-h10;
# bloom_strength/weather_cutoff editor-clamp to 1.0, bloom_size to [0,1]).
for _name, _mini, _hid, _note in (
    ("env.bloom_strength", 0x23, "writemap-h8",
     "isolated h-series Bloom Strength cycle -> single site m:23:0 "
     "(editor spin clamps [0, 1]; UI census 2026-09-22)"),
    ("env.bloom_size", 0x28, "writemap-h9",
     "isolated h-series Bloom Size cycle -> single site m:28:0 (editor spin "
     "clamps [0.1, 1] -- the minimum is 0.1, not 0; UI census 2026-09-22)"),
    ("env.weather_cutoff", 0x24, "writemap-h10",
     "isolated h-series Cutoff cycle -> single site m:24:0 (editor spin "
     "clamps [0, 1]; UI census 2026-09-22)"),
):
    _fixing = _fx("editor-control-cycle", _hid)
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, True),), _mini,
        f32, "f32", _FINITE, 4, (),
        "229 records / 101 land maps + 179/179 space records; " + _note,
        (_fixing, _fx("editor-control-cycle", "writemap-q1")),
        "both", "read-write",
        (), "cited", (_ENV_NUMERIC,),
    )

# Wind/cloud spins (i-series drives writemap-i1..i4, promoted 2026-08-31).
# Applicability stays "land": space maps carry no c:101 terrain props, so
# the tprops wind-vector/mirror concomitants cannot resolve there, and the
# space Scene panel hides every wind/cloud control (q0 inventory) — there
# is no space editor write path to model. (r-series correction: all
# 179/179 true space env records DO carry minis 0x2B-0x2F; the 29
# mini-less records the q census attributed to space belong to 16
# EaW-era land planet maps a c:105-first classifier had misgrouped.)
# Per-control isolation (pc_drive_i):
#   heading (0x2B, stored in DEGREES, unlike the radian sun/fill angles) and
#   speed2 (0x2E, the Cloud Speed spin) each dual-write the tprops
#   c:1/c:101/c:0/m:0x10 wind vector = speed2*(cos,sin)(radians(heading)),
#   z=0, every arithmetic step rounded to f32 — bit-exact against live
#   editor saves at 90deg and 45deg; 26 vanilla nonzero-heading maps carry
#   <=3 ULP trig noise from the original toolchain. Magnitude tracks speed2,
#   NOT wind_speed (corrected attribution: 0/172 corpus magnitude matches
#   for wind_speed; the h-series 137deg/200deg vectors had magnitude 30 =
#   speed2 while wind_speed was 2.0).
#   wind_size (0x2D, Cloud Size; editor UI clamps to [100, 1000]) dual-writes a
#   same-value mirror at tprops m:0xF (172/172 corpus lockstep).
#   wind_speed (0x2C) is an isolated single-site write.
_TPROPS_PATH = (("c", 0x1), ("c", 0x101), ("c", 0x0))
_WIND_VECTOR_CONCOMITANT = {
    "path": _TPROPS_PATH, "mini_id": 0x10, "encoding": "derived",
    "derive": "wind-vector",
    "sources": ("env.wind_heading", "env.wind_speed2"),
    "note": "tprops wind vector; the editor recomputes it from heading + "
            "speed2 on every wind-control edit (i-series 2-site drives, "
            "pc_drive_i; f32-chain arithmetic bit-exact live)"}

for _name, _mini, _hid, _dist, _conc in (
    ("env.wind_heading", 0x2B, "writemap-i1",
     "229 records / 101 land maps; stored in degrees (raw 90.0 after typing "
     "90); isolated i-series spin -> env mini + tprops m:0x10 vector",
     (_WIND_VECTOR_CONCOMITANT,)),
    ("env.wind_speed", 0x2C, "writemap-i2",
     "229 records / 101 land maps; isolated i-series spin -> single site "
     "(does NOT feed the tprops wind vector: 0/172 corpus magnitude "
     "matches); editor spin clamps [0, 10] (UI census 2026-09-22)",
     ()),
    ("env.wind_size", 0x2D, "writemap-i3",
     "229 records / 101 land maps; editor UI clamps to [100, 1000] -- a "
     "below-range typed value clamps UP to 100 (UI census 2026-09-22); "
     "isolated i-series spin -> env mini + byte-identical tprops m:0xF mirror",
     ({"path": _TPROPS_PATH, "mini_id": 0x0F, "encoding": "decoded",
       "ignore_target": True,
       "note": "same-value cloud-size mirror in terrain props (i-series "
               "byte-identical dual site; 172/172 corpus lockstep)"},)),
    ("env.wind_speed2", 0x2E, "writemap-i4",
     "229 records / 101 land maps; the Cloud Speed spin (editor spin "
     "clamps [0, 100]; UI census 2026-09-22); isolated i-series "
     "spin -> env mini + tprops m:0x10 vector (magnitude source)",
     (_WIND_VECTOR_CONCOMITANT,)),
):
    _fixing = _fx("editor-control-cycle", _hid)
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, True),), _mini,
        f32, "f32", _FINITE, 4, (),
        _dist, (_fixing,), "land", "read-write",
        _conc, "cited", (_ENV_NUMERIC,),
    )

# Weather scenario (promoted 2026-08-31, k-series writemap-k1): driving
# combo 1097 through RAIN_CONSTANT -> BLIZZARD_CONSTANT -> ASH_CONSTANT ->
# NONE wrote ONLY env m:0x29 each step (asciiz payload + normal ancestor
# size-word cascades; weather enum, props mask, fog minis, and fog blob all
# untouched; NONE = the 1-byte 00 unset sentinel; warm-pair determinism 0
# sites). Same single-site asciiz-or-unset shape as skydome_secondary.
# The editor's 14-item list: NONE, {RAIN, SNOW, ASH, SANDSTORM, BLIZZARD}
# x {_CONSTANT, _RANDOM}-ish, RAIN_JABIIM, DEFAULT_ALWAYS_CLEAR,
# SANDSTORM_TUTORIAL — values are XML scenario names, not enum-restricted.
_fixing = _fx("editor-control-cycle", "writemap-k1")
REGISTRY["env.weather_scenario"] = _field(
    "env.weather_scenario", (_env_placement(_fixing, True),), 0x29,
    asciiz_or_unset, "asciiz_or_unset", _ASCII_OR_UNSET, (1, 255), (),
    "229 records / 101 land maps: set 117, unset 112; isolated k-series "
    "combo-1097 cycle -> single asciiz site per step; q1 space combo drive "
    "-> same single-site m:0x29 write",
    (_fixing, _fx("corpus-survey", "env-0x100-101map"),
     _fx("editor-control-cycle", "writemap-q1")),
    "both", "read-write", (), "cited", (_ENV_STRINGS,),
)
# Cloud texture (promoted 2026-08-31, l-series writemap-l1): the Cloud
# Texture picker (button 1045 -> Available Resources ListBox) is the only
# editor write path, and an isolated pick writes exactly 2 sites — env
# m:0x2F AND a byte-identical terrain-props m:0x0E mirror (172/172 corpus
# lockstep where env 0x2F exists; 16 older maps lack the env mini and keep
# only the tprops copy). Picker-written names are lowercase and
# extensionless (w_clouds01); vanilla payloads carry W_Clouds00.tga — both
# load. terrain.cloud_texture itself stays read-only: it has no
# independent editor control.
# Applicability stays "land": no c:101 on space maps means the tprops
# m:0x0E mirror cannot resolve, and the space editor exposes no cloud
# picker (q0 inventory) — same reasoning as the wind spins above.
_fixing = _fx("editor-control-cycle", "writemap-l1")
REGISTRY["env.cloud_texture"] = _field(
    "env.cloud_texture", (_env_placement(_fixing, True),), 0x2F,
    asciiz, "asciiz", _ASCII, (2, 255), (),
    "229 records / 101 land maps: W_Clouds00.tga in every sampled record; "
    "isolated l-series picker cycle -> env mini + byte-identical tprops "
    "m:0x0E mirror",
    (_fixing, _fx("corpus-survey", "env-0x100-101map")), "land", "read-write",
    ({"path": _TPROPS_PATH, "mini_id": 0x0E, "encoding": "decoded",
      "ignore_target": True,
      "note": "same-value cloud-texture mirror in terrain props; the picker "
              "writes both (l-series 2-site pick; 172/172 corpus lockstep)"},),
    "cited", (_ENV_STRINGS,),
)


# The Water panel's Sky Color swatch (1160) writes env m:0x15 — the o-series
# isolated drive settled the long-standing env.unknown_0x15 as the water sky
# color ((70,80,90) -> vec3 RGB/255, single site, no couplings; corpus
# 188/188 present, all components in [0, 1], vanilla default (0.3, 0.3, 0.7)).
# Applicability stays "land": the mini exists on space records too, but the
# space build has no Water panel (the water toolbar mode shows the Objects
# panel, q0), so there is no space editor write path to certify against.
_fixing = _fx("editor-control-cycle", "writemap-o5")
REGISTRY["env.water_sky_color"] = _field(
    "env.water_sky_color", (_env_placement(_fixing, True),), 0x15,
    vec3_rgb255, "vec3_rgb255", _RGB, 12, (),
    "188/188 land maps; 28 distinct colors, all in [0, 1]; isolated o-series "
    "Water-panel swatch cycle (formerly env.unknown_0x15)",
    (_fixing, _fx("corpus-survey", "env-0x100-101map")), "land", "read-write",
    (), "cited", (_ENV_SCHEMA, _ENV_COLORS),
)


# Unknown/constant env minis remain unexposed by policy. Their placements
# and f32 payloads are observed, but semantics are not. format research adds
# structural decoding without granting editor-write authority.
# (env.unknown_0x15 left this list 2026-08-31: o-series identified it as
# env.water_sky_color, promoted above.)
for _name, _mini, _distribution in (
    ("env.unknown_0x21", 0x21,
     "229 records / 101 land maps: 0 in vanilla survey; 179/179 space"),
    ("env.const_0x1b", 0x1B,
     "229 records / 101 land maps: constant 1.0; 179/179 space"),
    ("env.const_0x1c", 0x1C,
     "229 records / 101 land maps: constant 1.0; 179/179 space"),
):
    _fixing = _fx("corpus-survey", "env-0x100-101map")
    REGISTRY[_name] = _field(
        _name, (_env_placement(_fixing, False),), _mini,
        f32, "f32", _FINITE, 4, (),
        _distribution, (_fixing,), "both", "unexposed", (),
        "working-theory", (_ENV_NUMERIC,
                           f"grammar:| {_name} | 711 |"),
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


# The E09-era terrain.water_texture_0/1 rows (minis 29/30) were duplicate
# names for the same byte sites as terrain.water_bump_high/low — the o-series
# Water-panel drive settled the semantics (High/Low LOD texture buttons
# 1159/1033) and the duplicates were removed 2026-08-31; the third slot
# (mini 31 = 0x1F) keeps its terrain.water_texture_2 name and is promoted in
# the water loop below (its button 1034 enables only under Render Mode =
# Lava, and vanilla payloads are lava base-color textures).


_LAYER_SITE = "grammar:Layer-material writes land per-slot at"

# layer_normal is read-write since the 2026-08-31 e-series: the Bump Texture
# picker mutated exactly m:19:0 (writemap e3->e4).
_LAYER_NORMAL_FX = _fx("editor-control-cycle", "writemap-e4")
REGISTRY["terrain.layer_normal"] = _field(
    "terrain.layer_normal",
    (PlacementSpec(_LAYER_WRAPPED, True, _WRAPPED_TERRAIN_GRAMMAR, "cited",
                   _LAYER_NORMAL_FX, _LAYER_SITE),),
    19, asciiz_or_unset, "asciiz_or_unset", _ASCII_OR_UNSET, (1, 255), (),
    "land maps: median approximately 33 terrain textures per map; isolated "
    "e-series Bump Texture pick -> single site m:19:0 (writemap e3->e4); "
    "picker-stored names omit the .tga extension",
    (_LAYER_NORMAL_FX,), "land", "read-write", (), "cited",
    ("chunks:| 19 | layer chunk (under layer-list `0x02`) | normal map texture |",
     "grammar:| terrain.layer_normal | 14080 |"),
)

# 2026-10-12 editor analysis, EAW Terrain Editor.exe: FUN_140054ae0
# selects the first bump candidate in alphabetical listing order;
# FUN_1400aad40 writes property 11 only on a match (property 10 is color).
# The 269-map census confirms _b (181), _bc (22), _bump (8), with _b
# winning when both _b and _bc exist. No match preserves mini 0x13.
_LAYER_COLOR_FX = _fx("editor-control-cycle", "writemap-e3")
REGISTRY["terrain.layer_color"] = _field(
    "terrain.layer_color",
    (PlacementSpec(_LAYER_WRAPPED, True, _WRAPPED_TERRAIN_GRAMMAR, "cited",
                   _LAYER_COLOR_FX, _LAYER_SITE),),
    12, asciiz_latin1_or_unset, "asciiz_latin1_or_unset",
    {**_ASCII_OR_UNSET, "encoding": "latin-1"}, (1, 255), (),
    "land maps: median approximately 33 terrain textures per map; Color "
    "Texture picker lowercases extensionless stems; catalog selects _b, _bc, "
    "then _bump, otherwise preserves bump (2026-10-12 editor analysis, "
    "FUN_140054ae0/FUN_1400aad40; 269-map census: 181/22/8). "
    "Without catalog, color plus _b is the pre-catalog approximation",
    (_LAYER_COLOR_FX,), "land", "read-write",
    ({"path": _LAYER_WRAPPED, "mini_id": 19, "encoding": "decoded",
      "value_transform": ("bump_companion", ("_b", "_bc", "_bump")),
      "note": "Catalog: first lowercase stem companion in _b/_bc/_bump order; "
              "no match or unset color preserves 0x13. No catalog: legacy +_b. "
              "2026-10-12 editor analysis FUN_140054ae0/FUN_1400aad40; "
              "269-map census: _b 181, _bc 22, _bump 8; _b wins ties"},),
    "cited",
    ("chunks:| 12 | layer chunk (under layer-list `0x02`) | color/diffuse terrain texture |",
     "grammar:| terrain.layer_color | 14080 |"),
)


# Terrain grids (terrain-depth spec Stage 3 promotion, 2026-08-28).
# Chunk-payload placements: the payload IS the grid; dims come from the
# terrain-props minis via context bindings. Both grids decode as uninterpreted u32
# words: f32 was refuted corpus-wide (0.29% sane magnitudes), and the
# s16.16 single-value mechanism was later REFUTED for the editor
# renderer too. The height element decodes as [low s16 | b2 u8 | b3 u8]:
# low s16 x 25/512 = rendered world height (OBSERVED, editor + in-game);
# b2 = baked per-vertex texture-layer index into c:1/c:101/c:2, always
# < 64 (OBSERVED: corpus invariant on 106/106 land maps + in-game
# texture-swap; out-of-range b2 crashes the game loader); b3 = baked
# per-vertex terrain lighting, unsigned brightness (OBSERVED: map-wide
# 0x00 renders near-black, 0xFF full daylight ~ retail 0xFE baseline;
# the recorded test results 2026-08-29 entries). The honest
# registry codec stays grid_u32 with this decode recorded, per §5.2's
# narrowed-u32 outcome. Layouts are the Stage 2 measured laws — the two
# grids are TRANSPOSED (opposite fast axes); y_reversed=True is relative
# to the spec's visible frame (top-down view, y increasing downward;
# world Y increases up-screen). Passability is an enum-like single-slot
# code set: authoring REPLACES the whole code (two recorded composition
# placements; never a bitwise OR), hence known_values, not known_flags.
_HEIGHT_GRID_WRAPPED = (("c", 0x01), ("c", 0x101), ("c", 0x05))
_PASSABILITY_WRAPPED = (("c", 0x01), ("c", 0x10A))
_GRID_DISTRIBUTION = (
    "210/439 base maps carry BOTH grids, 229 neither, zero one-only; "
    "single occurrence each; len == m0*m1*4 on 210/210 (corpus census "
    "2026-08-28, manifest identity binding 439/439)"
)

for _name, _placement, _anchor_depth, _rel, _codec, _codec_name, \
        _constraints, _candidates, _layout, _evidence in (
    ("terrain.height", _HEIGHT_GRID_WRAPPED, 2, (("c", 0x00),),
     grid_u32, "grid_u32", {},
     (("s16_16_fixed", "corpus round values -200.0/-256.0/-512.0 at 2^16; "
       "monotonic raises + 0xffff plateau (Stage 2 family 3, THEORY)"),),
     {"fast_axis_mini": 0, "x_axis_storage": "fast",
      "y_axis_storage": "slow", "x_reversed": False, "y_reversed": True},
     "notes:height index = round(y/20)·125 + round(x/20)"),
    ("terrain.passability", _PASSABILITY_WRAPPED, 1,
     (("c", 0x101), ("c", 0x00)),
     grid_u32, "grid_u32",
     {"known_values": {
         0x1: "Clear", 0x2: "Steep", 0x20: "Water",
         0x80: "InfantryOnly", 0x100: "Impassable",
         0x4: "Obstacle (name OBSERVED 2026-09-22, editor-binary enum); "
              "corpus-observed in EaW archives only, absent from the FoC "
              "editor's paint palette (its AI-zone Connection Type combo "
              "does list it)"}},
     (),
     {"fast_axis_mini": 1, "x_axis_storage": "slow",
      "y_axis_storage": "fast", "x_reversed": False, "y_reversed": True},
     "notes:passability index = round(x/20)·94 + round(y/20)"),
):
    REGISTRY[_name] = _field(
        _name,
        (PlacementSpec(_placement, False, _WRAPPED_TERRAIN_GRAMMAR,
                       "OBSERVED"),),
        None, _codec, _codec_name, _constraints, 4, _candidates,
        _GRID_DISTRIBUTION,
        (_fx("editor-oracle", "terrain-depth-stage2"),
         _fx("campaign-attempt", "E06" if _name == "terrain.height"
             else "E07")),
        "land", "read-only", (), "OBSERVED",
        (_evidence,
         "grammar:210 maps carry BOTH grids",
         "notes:m:0x0 = width vertices, m:0x1 = height vertices",
         *(("notes:enum-like single-slot codes with",
            "grammar:observed value is a single-bit power of two")
           if _name == "terrain.passability" else ())),
        context=(
            {"name": "nx", "anchor_depth": _anchor_depth, "rel_path": _rel,
             "mini_id": 0x0, "codec_name": "u32"},
            {"name": "ny", "anchor_depth": _anchor_depth, "rel_path": _rel,
             "mini_id": 0x1, "codec_name": "u32"},
        ),
        layout=_layout,
    )


# object.position: display position is m:0x04 (editor-render A/B 2026-09-01:
# a CLI move of m:0x04 alone visibly relocated the model, 21.5k px). m:0x15 is
# NOT a byte-mirror in evolved maps — baseline records hold m:0x15 != m:0x04
# (e.g. obj 1508 delta (-135.8, +3.5, +21.4)); equality holds only at placement
# time (g-series). Semantics of 0x15 unknown; a position write leaves it alone.
# Applicability "both": s-move wave (2026-10-11), shipped space Ryloth
# moves survived editor warm saves; FoC rendered the moved Hutt asteroid base.
REGISTRY["object.position"] = _field(
    "object.position", (
        PlacementSpec(
            _OBJ_XFORM_PATH[0], True, _OBJ_GRAMMAR, "OBSERVED",
            _fx("editor-oracle", "P2"), _OBJ_GRAMMAR,
        ),
    ), 0x04, vec3_f32, "vec3_f32",
    {"components": 3, "finite": True, "unit": "world"},
    12, (),
    "one E08c editor-save treatment; vanilla object framing inconclusive; "
    "editor renders position from m:0x04 (render A/B 2026-09-01); m:0x15 is "
    "NOT a mirror in evolved maps (baseline holds 0x15 != 0x04)",
    (_fx("editor-oracle", "P2"),), "both", "read-write-oracle", (), "OBSERVED",
    ("chunks:exactly one pair, positionally:", _OBJ_GRAMMAR),
)

# object.rotation: the editor RENDERS rotation from the byte-mirror m:0x12,
# not m:0x05 (editor-render A/B 2026-09-01: a CLI write of m:0x05 alone was
# visually inert — 17 px noise — while every baseline record holds
# 0x12 == 0x05 byte-equal). A rotation write must therefore dual-write the
# mirror, or the editor displays the stale value while the roster reads the
# new one (mixed state). Same-value concomitant, the camera.distance pattern.
# Applicability "both": s-move wave (2026-10-11), space station heading
# 0 -> 90 with m:0x12 coupled to m:0x05 survived editor warm saves.
REGISTRY["object.rotation"] = _field(
    "object.rotation", (
        PlacementSpec(
            _OBJ_XFORM_PATH[0], True, _OBJ_GRAMMAR, "OBSERVED",
            _fx("editor-oracle", "P2"), _OBJ_GRAMMAR,
        ),
    ), 0x05, vec3_f32, "vec3_f32",
    {"components": 3, "finite": True, "unit": "degrees"},
    12, (("f32_radians", "E08c stores three float32 degrees 1:1"),),
    "one E08c editor-save treatment; vanilla object framing inconclusive; "
    "editor renders rotation from the m:0x12 mirror (render A/B 2026-09-01: "
    "m:0x05-only write visually inert; corpus 0x12 == 0x05 byte-equal)",
    (_fx("editor-oracle", "P2"),), "both", "read-write-oracle",
    ({"path": _OBJ_XFORM_PATH[0], "mini_id": 0x12, "encoding": "decoded",
      "note": "rotation display mirror; the editor renders from 0x12 and "
              "keeps 0x12 == 0x05 on every save, so a write must update both "
              "(editor-render A/B 2026-09-01)"},),
    "OBSERVED",
    ("chunks:**Angle encoding: degrees, 1:1 — not radians.**", _OBJ_GRAMMAR),
)


# OBSERVED in the editor (2026-10-09): Object panel
# dialog 139, per-control cycles. The editor's checkbox switch falls
# through to later controls; typed writes intentionally have NO
# concomitants and update only the requested mini.
_OBJ_PANEL_EVIDENCE = "chunks:**Object panel fields (pass16, 2026-10-09).**"
for _name, _mini, _codec, _codec_name, _constraints, _lengths, _note in (
    ("object.owner", 0x02, _ScalarRange(u32, 0, 11), "u32",
     {"range": (0, 11)}, 4,
     "Player Owner combo 139/1084 has 12 entries (indices 0..11); "
     "Neutral=3, Rebellion=0"),
    ("object.health", 0x03, _ScalarRange(f32, 0.0, 1.0), "f32",
     {"finite": True, "range": (0.0, 1.0)}, 4,
     "Initial Health 139/1012 is a fraction of the type maximum, not "
     "percent: typing 10 then 1 stored 0.1 then 0.01; corpus default 1.0"),
    ("object.enable_level", 0x0B, u8, "u8", {"range": (0, 255)}, 1,
     "Enable Level 139/1013: 1->2 observed; corpus default 0"),
    ("object.ai_usable", 0x28, u8, "u8", {"values": (0, 1)}, 1,
     "AI Usable 139/1254 boolean; corpus default 1; editor fall-through "
     "also rewrites 0x29 and 0x34, but typed writes touch only 0x28 "
     "(no concomitants)"),
    ("object.spawns_garrisons", 0x29, u8, "u8", {"values": (0, 1)}, 1,
     "Spawns Garrisons 139/1096 boolean; corpus default 0; editor "
     "fall-through also rewrites 0x34, but typed writes touch only 0x29 "
     "(no concomitants)"),
    ("object.render_flags", 0x34, u8, "u8", {"values": (0, 1, 2, 3)}, 1,
     "bit 0=Reflection (139/1258), bit 1=Refraction (139/1259); corpus "
     "0 and 3, freshly placed objects 3; typed writes touch only 0x34 "
     "(no concomitants)"),
):
    _fixing = _fx("editor-control-cycle", "ted-edit-pass16")
    REGISTRY[_name] = _field(
        _name,
        (PlacementSpec(_OBJ_XFORM_PATH[0], True, _OBJ_GRAMMAR, "OBSERVED",
                       _fixing, _OBJ_GRAMMAR),),
        _mini, _codec, _codec_name, _constraints, _lengths, (),
        "All 1,136 objects carry this mini at the stated size; " + _note
        + "; typed writes update only this mini (no concomitants)",
        (_fixing,), "land", "read-write", (), "cited",
        (_OBJ_PANEL_EVIDENCE, _OBJ_GRAMMAR),
    )


# --- 2026-08-29 decode-tail promotion (engine-notes 2026-08-29 entries) ----
# Typed rows for the fields named by the decode-tail editor differential
# session, the small-sites corpus wave (an earlier PR), and the object-record
# census (an earlier PR). All placements are grammar-legal mini routes (the
# c:103/c:10C routes since grammar g3). The write-promotion pass
# (2026-08-29) flipped rows with an isolated mutation cycle and a
# projectable placement to read-write; partial enums, wildcard-path layer
# rows, and value-matched or un-mutated fields stay read-only.

_TAIL_CHUNKS = "chunks:**UPDATE (2026-08-29, decode tail closed"
_TAIL_NOTES = ("notes:## 2026-08-29 — Decode tail closed: c:0 header named, "
               "c:103 playable bounds, all layer minis, all tprops water fields")
_CENSUS_CHUNKS = ("chunks:resolves against game XML `Name` values at "
                  "**100.0%**")

# Root c:0 map header (Map Context Information dialog). Rows with a clean
# isolated mutation cycle and a fully-known value domain are read-write
# (2026-08-29 write-promotion pass; the two enum rows joined 2026-08-31
# once the write-map f-series enumerated their combo tables and confirmed
# identity index->value mapping with a two-point A/B: f14 Desert/Empire,
# f15 Volcanic/Underworld, each landing on exactly c:0 m:5/m:6).
_FACTION_OWNER_TABLE = {
    0: "Rebel", 1: "Empire", 2: "Pirate", 3: "Branched",
    4: "Underworld", 5: "Hutts",
}
_FACTION_OWNER_CODEC = u32_enum(_FACTION_OWNER_TABLE)
_MAP_TYPE_TABLE = {
    0: "Temperate", 1: "Arctic", 2: "Desert", 3: "Forest", 4: "Swamp",
    5: "Volcanic", 6: "Urban", 7: "Space",
}
_MAP_TYPE_CODEC = u32_enum(_MAP_TYPE_TABLE)

for _name, _mini, _codec, _codec_name, _constraints, _lengths, _fx_id, \
        _writable, _distribution in (
    ("map.num_players", 0x02, u32, "u32", {}, 4, "tail-drive-ta3", True,
     "212/212 maps; isolated dialog edit 3->7 (ta2->ta3)"),
    ("map.levels", 0x03, u32, "u32", {}, 4, "tail-drive-ta1", True,
     "212 maps: 5 on 200, 0 on 12; dialog edit 5->3 (ta0->ta1)"),
    ("map.faction_owner", 0x05, _FACTION_OWNER_CODEC, "u32_enum",
     {"values": _FACTION_OWNER_TABLE}, 4, "writemap-f14", True,
     "212 maps, 5 distinct; Map Properties combo dump = full 6-entry table, "
     "identity index->value (writemap f14 Rebel->Empire = m:5 0->1, f15 "
     "Empire->Underworld = 1->4; the design notes)"),
    ("map.type", 0x06, _MAP_TYPE_CODEC, "u32_enum",
     {"values": _MAP_TYPE_TABLE}, 4, "writemap-f14", True,
     "212 maps, 8 distinct; Map Properties combo dump = full 8-entry table, "
     "identity index->value (writemap f14 Temperate->Desert = m:6 0->2, f15 "
     "Desert->Volcanic = 2->5; the design notes)"),
    ("map.planet_name", 0x09, utf16z, "utf16z",
     {"encoding": "utf-16-le", "terminator": "0000", "interior_nul": False},
     (2, 80), "tail-drive-ta1", True,
     "210/212 maps present; dialog Planet Name typed ZZPLANET (ta0->ta1)"),
    ("map.game_types", 0x0A, utf16z, "utf16z",
     {"encoding": "utf-16-le", "terminator": "0000", "interior_nul": False},
     (2, 80), "tail-drive-ta1", True,
     "210/212 maps present (2 or 16 B); dialog MP Game Types typed "
     "ZZGAMETYPE (ta0->ta1)"),
    ("map.custom", 0x0B, u8, "u8", {"values": (0, 1)}, 1, "tail-drive-ta2",
     True,
     "205/212 maps present, all 0 (retail = not custom); checkbox uncheck "
     "moved 1->0 (ta1->ta2)"),
):
    _fixing = _fx("editor-control-cycle", _fx_id)
    REGISTRY[_name] = _field(
        _name,
        (PlacementSpec(_PROPS_PATH, _writable, _PROPS_GRAMMAR, "OBSERVED",
                       _fixing if _writable else None,
                       _MAP_SITE if _writable else None),),
        _mini, _codec, _codec_name, _constraints, _lengths, (),
        _distribution, (_fixing,), "both",
        "read-write" if _writable else "read-only", (),
        "cited" if _writable else "OBSERVED",
        (_TAIL_CHUNKS, _TAIL_NOTES),
    )


# Texture-layer material fields (Texture-mode Material Settings panel).
_SURFACE_TYPE_TABLE = {
    0: "Default", 1: "Grass", 2: "Dirt", 3: "Snow", 4: "Water",
    5: "Concrete", 6: "Mud", 7: "Ice", 8: "Lava", 9: "Forest Floor",
    10: "Shrubbery", 11: "Tall Grass", 12: "Good_Ground", 13: "High_Ground",
    14: "Slow_Ground", 15: "Damage_Ground", 16: "Infantry_Ground",
}
_SURFACE_TYPE_CODEC = u32_enum(_SURFACE_TYPE_TABLE)

_E05A_FX = _fx("campaign-attempt", "E05a-attempt-001")

for _name, _mini, _codec, _codec_name, _constraints, _lengths, _fx_id, \
        _writable, _distribution in (
    ("terrain.layer_shininess", 0x06, _ScalarRange(f32, 1.0, 256.0), "f32",
     {"finite": True, "range": (1.0, 256.0)}, 4,
     "ted-edit-pass24", True,
     "6,784 slots / 106 land maps; byte-exact 64.0 / 64.24 / 123.4; "
     "Material Shininess (dialog 143/control 1063) is disabled by the pane "
     "enable routine; pass24 force-enabled it externally and isolated "
     "12.5 and 100.0 each changed only layer-0 m:0x06 f32; initializer "
     "range 1.0..256.0, 2 decimals, step 0.01"),
    ("terrain.layer_texture_scale", 0x07, f32, "f32", _FINITE, 4,
     "tail-drive-tb1", True,
     "6,784 slots; modes 215.0 and 100.0; sentinel-identified within the "
     "3-control tb1 batch save (215->333, ta5->tb1); single-site campaign "
     "proof E05a-attempt-001 (VALID)"),
    ("terrain.layer_z_angle", 0x08, f32_radians, "f32_radians", _FINITE, 4,
     "tail-drive-tb1",
     True, "panel Z Angle 45 deg stored 0.785398 rad (tb1); per-control "
     "d-series pair d0->d1b single-site m:8 (60 deg)"),
    ("terrain.layer_tilt_angle", 0x09, f32_radians, "f32_radians", _FINITE,
     4, "tail-drive-tb1", True,
     "panel Tilt Angle 30 deg stored 0.523599 rad (tb1); per-control "
     "d-series pair d1b->d2 single-site m:9 (15 deg)"),
    ("terrain.layer_diffuse", 0x0A, vec3_f32, "vec3_f32",
     {"components": 3, "finite": True}, 12, "writemap-e1", True,
     "panel Material Diffuse Color swatch; corpus commonly (1,1,1); "
     "isolated e-series Color-dialog cycle RGB 255,0,0 -> single site "
     "m:10:0 vec3 (1,0,0), exact value/255 (writemap e0->e1)"),
    ("terrain.layer_specular", 0x0B, vec3_f32, "vec3_f32",
     {"components": 3, "finite": True}, 12, "writemap-e2", True,
     "panel Material Specular Color swatch; corpus commonly ~0.326 grey; "
     "isolated e-series cycle RGB 0,0,255 -> single site m:11:0 vec3 "
     "(0,0,1) (writemap e1->e2)"),
    ("terrain.layer_lock", 0x0D, u8, "u8", {"values": (0, 1)}, 1,
     "tail-drive-tb4", True,
     "38/6,784 slots nonzero (Mnt00/Mnt03 textures); isolated checkbox "
     "0->1 (tb3->tb4)"),
    ("terrain.layer_hard_edge", 0x12, u8, "u8", {"values": (0, 1)}, 1,
     "tail-drive-tb2", True,
     "413/6,784 slots nonzero (urban/paved set); checkbox 0->1 (tb1->tb2); "
     "per-control d-series pair d2->d3 single-site m:18"),
    ("terrain.layer_surface_type", 0x14, _SURFACE_TYPE_CODEC, "u32_enum",
     {"values": _SURFACE_TYPE_TABLE}, 4, "tail-drive-tb2", True,
     "6,784 slots; combo index = stored value (headless CB_GETLBTEXT dump); "
     "corpus clusters match (Snow=3 snow/ice, Lava=8, Concrete=5); dropdown "
     "Dirt->Snow moved 2->3 (tb1->tb2); per-control d-series pair d3->d4 "
     "single-site m:20"),
    ("terrain.layer_hole", 0x23, u8, "u8", {"values": (0, 1)}, 1,
     "tail-drive-tb3", True,
     "29/6,784 slots nonzero, positional (slots 56/63, mostly empty); "
     "isolated checkbox 0->1 (tb2->tb3)"),
):
    _fixing = _fx("editor-control-cycle", _fx_id)
    if _name == "terrain.layer_texture_scale":
        # E05a's single-site campaign diff is this row's strongest isolation
        # evidence; the tb1 batch stays as supporting sentinel evidence.
        _experiments = (_E05A_FX, _fixing)
        _write_ref = _E05A_FX
    else:
        _experiments = (_fixing,)
        _write_ref = _fixing
    _evidence = (_TAIL_CHUNKS, _TAIL_NOTES)
    if _name == "terrain.layer_shininess":
        _evidence += ("chunks:TED-Edit pass24",)
    REGISTRY[_name] = _field(
        _name,
        (PlacementSpec(_LAYER_WRAPPED, _writable, _WRAPPED_TERRAIN_GRAMMAR,
                       "cited",
                       _write_ref if _writable else None,
                       _LAYER_SITE if _writable else None),),
        _mini, _codec, _codec_name, _constraints, _lengths, (),
        _distribution, _experiments, "land",
        "read-write" if _writable else "read-only", (),
        "cited" if _writable else "OBSERVED",
        _evidence,
    )


# Terrain-props water rendering fields (Height + Water mode panels).
# Sentinel-cycled f32 scalars are read-write (2026-08-29 write-promotion
# pass); the 2026-08-31 o-series Water-panel drive (toolbar mode 32831)
# promoted the rest with isolated single-attribution cycles: render mode
# (combo 1147, index == stored u32), the two water colors (swatches
# 1158/1078, vec3 RGB/255), and the three texture buttons (1159 High LOD ->
# 0x1D, 1033 Low LOD -> 0x1E, 1034 -> 0x1F, lava-gated). Only the cloud
# texture stays read-only here (its write path is the env-side concomitant).
_WATER_RENDER_MODE_TABLE = {0: "None", 1: "Water", 2: "Lava", 3: "Ice"}
_WATER_RENDER_MODE_CODEC = u32_enum(_WATER_RENDER_MODE_TABLE)
_WATER_SITE = "grammar:Water-parameter writes land at"
for _name, _mini, _codec, _codec_name, _constraints, _lengths, _fx_id, \
        _writable, _distribution in (
    ("terrain.water_table_height", 0x15, f32, "f32", _FINITE, 4,
     "tail-drive-tc1", True,
     "106 land maps, 44 distinct; isolated panel edit -200 -> -123 "
     "(tb4->tc1); TWO editor clamps for one locus (UI census "
     "2026-09-22): Height panel [-1000, 1000], Water panel [-200, 500]"),
    ("terrain.water_opacity", 0x17, f32, "f32", _FINITE, 4,
     "tail-drive-tc2", True, "sentinel 0.11 landed (tc1->tc2)"),
    ("terrain.water_reflection_distortion", 0x18, f32, "f32", _FINITE, 4,
     "tail-drive-tc2", True, "sentinel 0.33 landed (tc1->tc2)"),
    ("terrain.water_refraction_distortion", 0x19, f32, "f32", _FINITE, 4,
     "tail-drive-tc2", True, "sentinel 0.44 landed (tc1->tc2)"),
    ("terrain.water_fallback_opacity", 0x20, f32, "f32", _FINITE, 4,
     "tail-drive-tc2", True, "sentinel 0.22 landed (tc1->tc2)"),
    ("terrain.water_edge_fade_depth", 0x21, f32, "f32", _FINITE, 4,
     "writemap-g4", True,
     "10.0 = Water panel Edge Fade Depth; direct isolated mutation 10->15 "
     "landed on m:21 in the 2026-08-31 g-series Water-panel drive "
     "(writemap g3->g4; the design notes)"),
    ("terrain.water_edge_fade_opacity", 0x22, f32, "f32", _FINITE, 4,
     "tail-drive-tc2", True, "sentinel 0.66 landed (tc1->tc2)"),
    ("terrain.cloud_texture", 0x0E, asciiz, "asciiz", _ASCII, (2, 255),
     "tail-drive-panel", False,
     "106 land maps; W_Clouds00.tga on the probe substrate; Height/Water "
     "panel cloud texture"),
    ("terrain.water_render_mode", 0x16, _WATER_RENDER_MODE_CODEC, "u32_enum",
     {"values": _WATER_RENDER_MODE_TABLE}, 4, "writemap-o1", True,
     "188/188 land maps: {None: 41, Water: 127, Lava: 11, Ice: 9}; isolated "
     "o-series combo-1147 cycle (Water -> Lava -> Water), combo index == "
     "stored value"),
    ("terrain.water_color_1", 0x1A, vec3_rgb255, "vec3_rgb255", _RGB, 12,
     "writemap-o3", True,
     "188/188 land maps, 34 distinct colors (white 125); isolated o-series "
     "swatch-1158 cycle (10,20,30) -> single site"),
    ("terrain.water_color_2", 0x1B, vec3_rgb255, "vec3_rgb255", _RGB, 12,
     "writemap-o4", True,
     "188/188 land maps: constant white in every vanilla record; isolated "
     "o-series swatch-1078 cycle (40,50,60) -> single site"),
    ("terrain.water_bump_high", 0x1D, asciiz, "asciiz", _ASCII, (2, 255),
     "writemap-o6", True,
     "188/188 land maps, 11 distinct names (W_WaterBump00.tga 152); "
     "isolated o-series High-LOD picker cycle (button 1159) -> m:0x1D only; "
     "replaces the removed duplicate terrain.water_texture_0 row"),
    ("terrain.water_bump_low", 0x1E, asciiz_or_unset, "asciiz_or_unset",
     _ASCII_OR_UNSET, (1, 255),
     "writemap-o7", True,
     "188/188 land maps, 12 distinct names (fallback textures dominate); "
     "isolated o-series Low-LOD picker cycle (button 1033) -> m:0x1E only; "
     "replaces the removed duplicate terrain.water_texture_1 row"),
    ("terrain.water_texture_2", 0x1F, asciiz_or_unset, "asciiz_or_unset",
     {**_ASCII_OR_UNSET,
      "enable_rule_observation": (
          "button 1034 enables ONLY under Render Mode = Lava (o-series "
          "probe: tex1/tex2 enabled under Water/Lava/Ice, all disabled "
          "under None); vanilla payloads are lava base-color textures")},
     (1, 255), "writemap-o8", True,
     "188/188 land maps: empty sentinel on 171, lava base-color names "
     "(w_lava00_bc) on the lava maps; isolated o-series lava-mode picker "
     "cycle (button 1034) -> m:0x1F only"),
):
    _fixing = _fx("editor-control-cycle", _fx_id)
    REGISTRY[_name] = _field(
        _name,
        (PlacementSpec(_TPROPS_WRAPPED, _writable,
                       _WRAPPED_TERRAIN_GRAMMAR, "cited",
                       _fixing if _writable else None,
                       _WATER_SITE if _writable else None),),
        _mini, _codec, _codec_name, _constraints, _lengths, (),
        _distribution, (_fixing,), "land",
        "read-write" if _writable else "read-only", (),
        "cited" if _writable else "OBSERVED",
        (_TAIL_CHUNKS, _TAIL_NOTES) + (
            ("grammar:| terrain.water_bump_low | 220 |",)
            if _name == "terrain.water_bump_low" else ()),
    )


# Water scrolling banks (p-series 2026-08-31): the two 32-byte raw leaves
# under the body wrapper are fixed TLV mini-streams (header cd5ba40a, u32
# length 0x18, then 4x [id u8, len u8=4, f32]): id 0 Size (raw), 1 Tilt
# (radians), 2 Velocity (raw; the spin UI clamps to [0, 0.1] and the
# corpus max is exactly 0.1 -- engine tolerance above that unverified),
# 3 Direction (radians). Spins 1016-1019 = "Bump scrolling" -> c:7;
# 1020-1023 = "Water Texture scrolling" -> c:8 (label-adjacency probe).
# Layout holds 188/188 corpus maps in both banks, so each field is a
# blob-window primary: a fixed guarded offset inside the raw leaf,
# refusing cleanly on layout drift.
_BANK_SITE = "grammar:Scrolling-bank writes land at"
_BANK_GRAMMAR = {
    0x7: "chunks:**`c:1/c:101/c:7`** = water scrolling",
    0x8: "chunks:**`c:1/c:101/c:7`** = water scrolling",
}
_BANK_CHUNKS = "chunks:**`c:1/c:101/c:7`** = water scrolling"
_BANK_EVIDENCE = "grammar:## Water scrolling-bank decode + promotion"
for _bank, _chunk_id, _bank_label in (
    ("bump", 0x7, "Bump scrolling (spins 1016-1019)"),
    ("water", 0x8, "Water Texture scrolling (spins 1020-1023)"),
):
    for _idx, (_fld, _codec, _codec_name, _range_note) in enumerate((
        ("size", f32, "f32", "corpus 31-1000 across banks; default 150"),
        ("tilt", f32_radians, "f32_radians",
         "stored radians, surfaced degrees like the sun/fill angles"),
        ("velocity", f32, "f32",
         "editor spin clamps commits to [0, 0.1]; corpus max exactly 0.1 "
         "on both banks -- engine tolerance above 0.1 unverified; the CLI "
         "does not clamp"),
        ("direction", f32_radians, "f32_radians",
         "stored radians, surfaced degrees"),
    )):
        _name = f"terrain.{_bank}_scroll_{_fld}"
        _fixing = _fx("editor-control-cycle",
                      f"writemap-p{_idx + 1 + (4 if _bank == 'water' else 0)}")
        REGISTRY[_name] = _field(
            _name,
            (PlacementSpec(
                (("c", 0x01), ("c", 0x101), ("c", _chunk_id)), True,
                _BANK_GRAMMAR[_chunk_id], "cited", _fixing, _BANK_SITE,
                blob_window={
                    "byte_offset": 10 + _idx * 6,
                    "byte_length": 4,
                    "guard_prefix": bytes((_idx, 4)),
                    "blob_length": 32,
                }),),
            None, _codec, _codec_name, _FINITE, 4, (),
            f"188/188 land maps carry the fixed TLV layout; {_range_note}; "
            f"isolated p-series spin cycle ({_bank_label})",
            (_fixing, _fx("corpus-survey", "bank-tlv-census-2026-08-31")),
            "land", "read-write", (), "cited",
            (_BANK_EVIDENCE, _BANK_CHUNKS),
        )


# Object identity minis (census an earlier PR: id unique per map; type CRC =
# zlib CRC-32 of the UPPERCASED GameObject Name, 100.0% resolution).
for _name, _mini, _distribution in (
    ("object.id", 0x00,
     "128,977 records / 211 maps; per-map unique OBJECTID (zero duplicate "
     "ids corpus-wide)"),
    ("object.type_crc", 0x01,
     "128,977 records / 211 maps; eaw_crc32(upper(type name)); resolves "
     "against game XML Name values at 100.0%"),
):
    _fixing = _fx("corpus-survey", "object-census-2026-08-29")
    REGISTRY[_name] = _field(
        _name,
        (PlacementSpec(_OBJ_XFORM_PATH[0], False, _OBJ_GRAMMAR, "OBSERVED"),),
        _mini, u32, "u32", {}, 4, (),
        _distribution, (_fixing,), "land", "read-only", (), "OBSERVED",
        (_CENSUS_CHUNKS, _OBJ_GRAMMAR),
    )


# --- g3 grammar promotion rows (2026-08-29): playable area + camera --------
# The c:103 and c:10C mini routes became grammar-legal at revision g3
# (the design notes "g3 — playable-area (0x103) and camera
# (0x10C) mini routes"; zero-degradation census over all six shipped
# archives). Every row below carries a gesture-isolated
# editor-control-cycle mutation, so all promote to read-write; the
# camera distance field dual-writes its byte-duplicate mini 0x04.

_BOUNDS_PATH = (("c", 0x01), ("c", 0x103))
_CAMERA_PATH = (("c", 0x01), ("c", 0x10C))
_G3_GRAMMAR = "grammar:## g3 — playable-area (0x103) and camera (0x10C) mini routes"
_G3_SITE = "grammar:camera reads sit at c:1:0/c:268:0 and bounds at c:1:0/c:259:0"
_CAMERA_CHUNKS = "chunks:**UPDATE (2026-08-29, camera drive + layer cross-tab):**"

# Applicability corrected "both" -> "land" (q-series 2026-09-01): space
# c:103 records use a DIFFERENT mini layout — m:0x04/m:0x05 are the outer
# bounds pair (+-5000-shaped) and m:0x07/m:0x08 the playable pair
# (+-4600-shaped); m:0x06 is absent. A "both" write of map.playable_min on
# a space map would silently overwrite an outer-bound corner. The space
# quartet stays unpromoted until a space bounds-dialog drive certifies it.
for _name, _mini, _distribution in (
    ("map.playable_min", 0x05,
     "212/212 land maps; (LeftBounds, BottomBounds, 0) — sentinel bounds "
     "400/430 landed exactly (decode-tail ta1); on SPACE c:103 m:0x05 is "
     "an outer-bounds corner, hence land-only"),
    ("map.playable_max", 0x06,
     "212/212 land maps; (20*m0 - RightBounds, 20*m1 - TopBounds, 0) — "
     "sentinels 410/420 landed as 4570/4560 on the 249-vertex substrate; "
     "absent from space c:103 records"),
):
    _fixing = _fx("editor-control-cycle", "tail-drive-ta1")
    _scalar_variant = _name == "map.playable_max"
    REGISTRY[_name] = _field(
        _name,
        (PlacementSpec(_BOUNDS_PATH, True, _G3_GRAMMAR, "OBSERVED",
                       _fixing, _G3_SITE),),
        _mini, vec3_or_scalar_f32 if _scalar_variant else vec3_f32,
        "vec3_or_scalar_f32" if _scalar_variant else "vec3_f32",
        {"components": (1, 3) if _scalar_variant else 3, "finite": True},
        (4, 12) if _scalar_variant else 12, (), _distribution,
        (_fixing,), "land", "read-write", (),
        "cited", (_G3_GRAMMAR, _TAIL_CHUNKS, _TAIL_NOTES) + (
            ("grammar:| map.playable_max | 244 |",) if _scalar_variant else ()),
    )

# --- s-series space bounds + world dims (2026-09-01) ----------------------
# Space c:103 layout (s1 dialog drives, captures pc_drive_q):
# m:0x04/m:0x05 = the outer-bounds pair (= -+world dim / 2, z fixed
# -+5000; outer.x == width/2 on 103/103 dim-carrying space maps) and
# m:0x07/m:0x08 = the playable pair (outer inset by the Map Context
# Information dialog's Left/Right/Top/Bottom Bounds Size spins). Each
# bounds spin writes ONLY its playable corner component — four isolated
# single-site drives: Left->m:7.x, Bottom->m:7.y, Right->m:8.x,
# Top->m:8.y. The Space Width/Height spins instead bake a 5-site rescale
# (c:0 m:0x10/0x11 world dims + all four c:103 minis, insets preserved),
# so the outer pair promotes read-only: its only editor write path is
# that bake, and an isolated outer write has no editor precedent.
_S1_FX = _fx("editor-control-cycle", "writemap-s1")
_S_BOUNDS_EVIDENCE = "grammar:## Space bounds decode + promotion (2026-09-01 s-series)"
for _name, _mini, _writable, _distribution in (
    ("map.space_outer_min", 0x04, False,
     "177/177 space maps; (-width/2, -height/2, -5000); rewritten only by "
     "the Space Width/Height 5-site bake (s1)"),
    ("map.space_outer_max", 0x05, False,
     "177/177 space maps; (width/2, height/2, 5000); rewritten only by "
     "the Space Width/Height 5-site bake (s1)"),
    ("map.space_playable_min", 0x07, True,
     "177/177 space maps; outer_min + (LeftBounds, BottomBounds, 0); s1 "
     "isolated dialog drives (Left 430 -> x -3070, Bottom 370 -> y -3130) "
     "each a single m:0x07 site"),
    ("map.space_playable_max", 0x08, True,
     "177/177 space maps; outer_max - (RightBounds, TopBounds, 0); s1 "
     "isolated dialog drives (Right 410 -> x 3090, Top 390 -> y 3110) "
     "each a single m:0x08 site"),
):
    _scalar_variant = _name == "map.space_outer_min"
    REGISTRY[_name] = _field(
        _name,
        (PlacementSpec(_BOUNDS_PATH, _writable, _G3_GRAMMAR, "OBSERVED",
                       _S1_FX if _writable else None,
                       _G3_SITE if _writable else None),),
        _mini, vec3_or_scalar_f32 if _scalar_variant else vec3_f32,
        "vec3_or_scalar_f32" if _scalar_variant else "vec3_f32",
        {"components": (1, 3) if _scalar_variant else 3, "finite": True},
        (4, 12) if _scalar_variant else 12, (), _distribution, (_S1_FX,), "space",
        "read-write" if _writable else "read-only", (),
        "cited" if _writable else "OBSERVED",
        (_S_BOUNDS_EVIDENCE, _G3_GRAMMAR) + (
            ("grammar:| map.space_outer_min | 257 |",) if _scalar_variant else ()),
    )

# c:0 header minis 0x10/0x11 decoded by the same s1 drives: the map's
# world WIDTH and HEIGHT in world units, on BOTH kinds (present on the
# FoC-era subset). Land values equal 20 * the grid VERTEX count (20*n,
# one cell beyond the 20*(n-1) heightfield extent; E1 census 2026-09-02,
# 104/104 carriers — the s-series note said 20*(n-1)); space values are
# the Space Dimensions dialog entries. Read-only: the only
# editor write is the space 5-site bake, and land derives them from the
# grid — an isolated CLI dim write would desync the baked bounds.
for _name, _mini, _distribution in (
    ("map.world_width", 0x10,
     "present 106/188 land / 103/177 space (FoC-era subset); land = 20*nx "
     "(vertex count; E1 census 104/104); space = Space Width dialog value "
     "(10000 dominant)"),
    ("map.world_height", 0x11,
     "present 106/188 land / 103/177 space (FoC-era subset); land = 20*ny "
     "(vertex count; E1 census 104/104); space = Space Height dialog value"),
):
    REGISTRY[_name] = _field(
        _name,
        (PlacementSpec(_PROPS_PATH, False, _PROPS_GRAMMAR, "OBSERVED",
                       None, None),),
        _mini, f32, "f32", _FINITE, 4, (),
        _distribution, (_S1_FX,), "both", "read-only", (),
        "OBSERVED", (_S_BOUNDS_EVIDENCE, _TAIL_CHUNKS),
    )


# r/t-series (2026-09-01): space maps store the SAME 42-entry camera
# record under chunk id c:105 (identical id/len sequence 177/177; reset
# defaults pitch 50 both kinds, distance 460 land / 1900 space; a
# headless Reset Camera on a space map wrote exactly c:105 —
# writemap-r1). c:105 cannot be a grammar mini route (16 EaW-era LAND
# planet maps carry a different 267-byte c:105 — the legacy cloud-layers
# record, decoded by the x-series — that would degrade under mini
# tiling), so the space placement is a per-placement blob window:
# each camera field's cell sits at a fixed offset in the 270-byte record,
# guarded by its id+len header. Exactly one of c:10C / c:105 exists per
# map, so multi-placement resolution stays unique; the 16 land 267-byte
# variants refuse via the blob_length guard. The distance byte-duplicate
# concomitant is placement-gated ("when_path"): the mini 0x04 mirror
# applies on c:10C maps, the offset-34 cell on c:105 maps.
_SPACE_CAMERA_PATH = (("c", 0x01), ("c", 0x105))
_SPACE_CAMERA_EVIDENCE = ("grammar:## Space camera record c:105 + "
                          "kind-census correction (2026-09-01 r-series)")
_SPACE_CAMERA_SITE = ("grammar:32791) on `_PILOT_S0` wrote exactly ONE "
                      "site, `c:1:0/c:261:0`")
_CAMERA_NOTES = ("notes:## 2026-08-29 — c:1/c:10C decoded: the editor "
                 "camera/view-state record")


def _c105_window(offset, length, guard_id):
    return {"byte_offset": offset, "byte_length": length,
            "guard_prefix": bytes((guard_id, length)), "blob_length": 270}


for _name, _mini, _codec, _codec_name, _lengths, _fx_id, _c105_off, \
        _concom, _distribution in (
    ("camera.pitch", 0x00, f32, "f32", 4, "camera-drive-cap5", 2, (),
     "106/106 land maps; Ctrl+UP probe 50 -> 24.5 isolated; reset default "
     "50 = constants 0x12/0x22; corpus 32.3-80; space cell proven by the "
     "r1 reset drive (34 -> 50)"),
    ("camera.yaw", 0x01, f32, "f32", 4, "camera-drive-cap4", 8, (),
     "rotate probe 0 -> 28.5 isolated; reset default 0; corpus -26.6-89"),
    ("camera.target", 0x02, vec3_f32, "vec3_f32", 12, "camera-drive-cap3",
     14, (),
     "arrow-pan moved it isolated; RESTORED from file on load; world "
     "(x, y, 0)"),
    ("camera.distance", 0x03, f32, "f32", 4, "camera-drive-cap2", 28,
     ({"path": _CAMERA_PATH, "mini_id": 0x04, "encoding": "decoded",
       "when_path": _CAMERA_PATH,
       "note": "byte-duplicate distance pair; every capture holds "
               "0x03 == 0x04, so a write must update both"},
      {"path": _SPACE_CAMERA_PATH, "encoding": "raw-offset",
       "byte_offset": 34, "byte_length": 4, "guard_prefix": (0x04, 0x04),
       "when_path": _SPACE_CAMERA_PATH,
       "note": "the same byte-duplicate pair inside the space c:105 "
               "record (r1 reset drive moved both cells 900 -> 1900)"},),
     "wheel exactly +-50/notch (460 -> 710); reset default 460 = mini "
     "0x14 (1900 on space); mini 0x04 is a byte-duplicate of this field"),
):
    _fixing = _fx("editor-control-cycle", _fx_id)
    _r1_fixing = _fx("editor-control-cycle", "writemap-r1")
    REGISTRY[_name] = _field(
        _name,
        (PlacementSpec(_CAMERA_PATH, True, _G3_GRAMMAR, "OBSERVED",
                       _fixing, _G3_SITE),
         PlacementSpec(_SPACE_CAMERA_PATH, True, _SPACE_CAMERA_EVIDENCE,
                       "OBSERVED", _r1_fixing, _SPACE_CAMERA_SITE,
                       blob_window=_c105_window(
                           _c105_off, _lengths, _mini))),
        _mini, _codec, _codec_name,
        {"components": 3, "finite": True} if _codec_name == "vec3_f32"
        else _FINITE,
        _lengths, (), _distribution, (_fixing, _r1_fixing), "both",
        "read-write",
        _concom, "cited",
        (_G3_GRAMMAR, _CAMERA_CHUNKS, _CAMERA_NOTES,
         _SPACE_CAMERA_EVIDENCE),
    )
