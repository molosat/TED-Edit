"""The parametric canvas (phase 2B slice 6): the kernel CLI `canvas` verb.

An offline replay of the two editor operations that produce a map of chosen
dimensions -- `File > New Land` at p x q patches (``--mode new``) and the
Map Context Information resize that GROWS an existing map (``--mode
grow``) -- with the editor's own products as the byte-level oracle
(design: the design notes
the recorded test results, r5).

The write is parse -> replace the closed site set (design section 3.5) ->
``TedFile.to_bytes(use_cache=False)``. The canvas differential gate then
proves, by byte-splicing the TEMPLATE bytes without calling ``to_bytes``,
that nothing outside that set moved.

Storage laws (the recorded test results): heightfield index ``iy * m0 + ix``, one u32
``[low s16 | b2 layer | b3 light]`` per vertex; passability index
``ix * m1 + iy`` (``ted_passability.transpose_index``); world = 20 x vertex.
"""
from __future__ import annotations

import copy
import hashlib
import math
import struct
from dataclasses import dataclass, field
from typing import NamedTuple

from . import ted_populate
from .ted_format import (
    ChunkBody, ChunkNode, MiniBody, MiniNode, RawBody, RelSpan, SrcSpan, TedFile, mini_span,
    TedParseError, parse)
from .ted_passability import (
    PRESERVED_CODES, read_passability_grid)
from .ted_terrain import CELL_WORLD_UNITS, TerrainRefusal, read_height_grid

__all__ = [
    "RESIZE_FILL_HEIGHT", "RESIZE_FILL_CODE", "RESIZE_ANCHOR", "FRESH_FILL",
    "FreshFill", "CanvasRefusal", "EXIT2_CLASSES", "TemplateFacts",
    "PlaneFacts", "Site", "MintResult", "CAMERA_STREAM", "CAMERA_STREAM_IDS", "CAMERA_STREAM_BYTES", "VIEW_STATE_MINI",
    "PATCH_VERTICES", "PATCH_CAP",
    "parse_pair", "validate_template", "plan_land_dims", "plan_space_extent",
    "transform_planes", "bake_sites", "mint_canvas", "resize_land", "resize_space",
    "oracle_identity_gate", "canvas_differential_gate", "readback_gate",
    "template_invariants_gate", "canvas_survival_check", "pack_team_table",
]

# --- constants (design sections 2, 3.3) -----------------------------------

# The editor's resize (Map Context Information, spins 1103/1104) measured
# from bytes on 2026-09-17 (the editor-resized nonsquare_saleucami_218x249:
# every never-touched vertex is exactly u32 0xFF000000 -- low 0, layer 0,
# light 0xFF -- with passability 0x1; the old 156x156 region sits untouched
# at the origin; test record entry 2026-09-17). C1-0 re-measures these on its
# own products; a mismatch REFUTES the constant (it changes in its own PR).
RESIZE_FILL_HEIGHT = 0xFF000000
RESIZE_FILL_CODE = 0x1
RESIZE_ANCHOR = (0, 0)


class FreshFill(NamedTuple):
    """The File > New Land fill law at p x q as C1-0 (a) measured it
    (2026-09-17, thirteen editor products): File > New at p x q IS the
    editor's default 5 x 5 product put through the Map Context resize --
    the template block stays anchored at the origin (cropped when an axis
    shrinks), every vertex outside it carries ``height_u32`` with
    passability ``code``. There is no fresh rim law of its own: the only
    rim is the template block's."""

    height_u32: int
    code: int


# OBSERVED 2026-09-17 (C1-0 (a)): F_6x5 (New Land at 6 x 5) is byte-identical
# to G_6x5 (New Land 5 x 5 then Map Context resize to 6 x 5); F_5x6, F_12x12
# and the shrink F_4x3 (125 x 94: the template's left/top rim rings survive,
# the right/bottom ones are cropped) follow the same law. A mismatch on a
# later product REFUTES this (it changes in its own PR).
FRESH_FILL: FreshFill | None = FreshFill(RESIZE_FILL_HEIGHT, RESIZE_FILL_CODE)

PATCH_VERTICES = 31          # a dimension is 31 * p + 1 per axis
# OBSERVED 2026-09-22: Map Context accepts 1-20 patches (the recorded test results).
PATCH_CAP = 20               # larger grids remain an explicit --allow-large probe

HEADER_PATH = (("c", 0x00),)
TERRAIN_PATH = (("c", 0x01), ("c", 0x101))
TERRAIN_DIMS_PATH = TERRAIN_PATH + (("c", 0x00),)
CELLS_PATH = TERRAIN_PATH + (("c", 0x05),)
LAYERS_PATH = TERRAIN_PATH + (("c", 0x02),)
PASSABILITY_PATH = (("c", 0x01), ("c", 0x10A))
OBJECT_LIST_PATH = ted_populate.OBJECT_LIST_PATH
ZONES_PATH = (("c", 0x01), ("c", 0x10B))
BOUNDS_PATH = (("c", 0x01), ("c", 0x103))
CAMERA_PATH = (("c", 0x01), ("c", 0x10C))
SPACE_CAMERA_PATH = (("c", 0x01), ("c", 0x105))
TEAM_ROOT = 0x02

# The editor camera/view-state record: a 42-mini stream of ids 0x00-0x29,
# 0x02/0x16/0x27 12 B, 0x17/0x1C 1 B, the rest 4 B = 270 B (engine-notes
# 2026-08-29; the space c:105 is the same stream as a raw blob). The editor
# writes the ids in THIS order -- 0x28 after 0x17 and 0x29 after 0x1B --
# on 60/60 corpus maps and every C1-0 product (2026-09-17); a sequential
# 0x00-0x29 stream is not the editor's and refuses template-invalid.
CAMERA_STREAM_IDS = (
    tuple(range(0x00, 0x18)) + (0x28,) + tuple(range(0x18, 0x1C)) + (0x29,)
    + tuple(range(0x1C, 0x28)))
assert sorted(CAMERA_STREAM_IDS) == list(range(0x2A))
CAMERA_STREAM = tuple(
    (mini_id, 12 if mini_id in (0x02, 0x16, 0x27)
     else 1 if mini_id in (0x17, 0x1C) else 4)
    for mini_id in CAMERA_STREAM_IDS)
CAMERA_STREAM_BYTES = sum(2 + length for _, length in CAMERA_STREAM)
assert CAMERA_STREAM_BYTES == 270
# Raw offsets inside the space c:105 blob (ted_fields camera rows): the
# 2-byte mini headers interleave, so payload k starts at the running sum.
_C105_TARGET_OFFSET = 14
_C105_PITCH_OFFSET = 2
_C105_YAW_OFFSET = 8
_C105_DISTANCE_OFFSETS = (28, 34)
# 0x27, the stale/uninitialized vec3 (engine-notes 2026-08-29): the last
# mini of the stream, the one cell that varies between editor processes on
# an otherwise identical product (C1-0 (c), 2026-09-17: S_a vs S_b differ
# only at 258..270; 0x1F was 0 on every product).
_C105_VIEW_OFFSET = 258
VIEW_STATE_MINI = 0x27

HEADER_TRIPLE = (0x02, 0x03, 0x0A)   # num_players / levels / game_types
SKIRMISH_FLAG_MINI = 0x12
DEFAULT_NUM_PLAYERS = 2
DEFAULT_LEVELS = 5

# Refusal classes that exit 2 at the CLI (before a receipt exists).
EXIT2_CLASSES = frozenset({
    "invalid-arguments", "invalid-report-path", "output-exists",
    "kind-mismatch", "template-invalid", "dims-not-editor-law",
    "dims-out-of-range", "dims-not-grow", "extent-invalid",
})

_BIT31 = 0x80000000
_SIZE_MASK = 0x7FFFFFFF
_SPACE_DIM_MINIS = (0x10, 0x11)
_SPACE_BOUND_MINIS = (0x04, 0x05, 0x07, 0x08)
_SPACE_HALF_RATIO = 0.5
_CHUNK_HEADER = struct.Struct("<II")


class CanvasRefusal(Exception):
    """Named-class canvas refusal; the runner reads ``error_class``."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _path_label(path, mini_id=None) -> str:
    text = "/".join(f"c:{type_id:X}" for _, type_id in path)
    if mini_id is not None:
        text += f"/m:{mini_id:#04x}"
    return text


def _sole(nodes, what, error_class="template-invalid"):
    if len(nodes) != 1:
        raise CanvasRefusal(
            error_class, f"expected exactly one {what}, found {len(nodes)}")
    return nodes[0]


def _optional(nodes, what):
    if len(nodes) > 1:
        raise CanvasRefusal(
            "template-invalid", f"expected at most one {what}, found {len(nodes)}")
    return nodes[0] if nodes else None


def _minis_by_id(node, what):
    if not isinstance(node.body, MiniBody):
        raise CanvasRefusal("template-invalid", f"{what} did not decode as minis")
    table = {}
    for m in node.body.minis:
        if m.mini_id in table:
            raise CanvasRefusal(
                "template-invalid", f"{what} carries mini {m.mini_id:#04x} twice")
        table[m.mini_id] = m
    return table


def _u32_mini(table, mini_id, what):
    m = table.get(mini_id)
    if m is None or len(m.payload) != 4:
        raise CanvasRefusal(
            "template-invalid", f"{what} needs one 4-byte mini {mini_id:#04x}")
    return struct.unpack("<I", m.payload)[0]


def _f32_mini(table, mini_id, what):
    m = table.get(mini_id)
    if m is None or len(m.payload) != 4:
        raise CanvasRefusal(
            "template-invalid", f"{what} needs one 4-byte mini {mini_id:#04x}")
    value = struct.unpack("<f", m.payload)[0]
    if not math.isfinite(value):
        raise CanvasRefusal(
            "template-invalid", f"{what} mini {mini_id:#04x} is not finite")
    return value


def _vec3_mini(table, mini_id, what):
    m = table.get(mini_id)
    if m is None or len(m.payload) != 12:
        raise CanvasRefusal(
            "template-invalid", f"{what} needs one 12-byte mini {mini_id:#04x}")
    values = struct.unpack("<fff", m.payload)
    if not all(math.isfinite(v) for v in values):
        raise CanvasRefusal(
            "template-invalid", f"{what} mini {mini_id:#04x} is not finite")
    return values


def _is_camera_stream(node) -> bool:
    if not isinstance(node.body, MiniBody):
        return False
    return (tuple((m.mini_id, len(m.payload)) for m in node.body.minis)
            == CAMERA_STREAM)


# --- template facts (design section 3.1) -----------------------------------

@dataclass(frozen=True)
class PlaneFacts:
    """What the template's planes look like, as the receipt records them."""

    height_flat: bool
    height_low: int | None            # the one s16 when flat
    layer: int | None                 # the one b2 when flat
    light_values: tuple               # sorted distinct b3 values
    passability_histogram: dict       # code -> count
    rim_width: int                    # complete border rings of one value
    rim_value: int | None
    interior_value: int | None        # the most common value inside the rim


@dataclass(frozen=True)
class TemplateFacts:
    kind: str
    mode: str
    sha256: str
    length: int
    dims: tuple | None                # land (m0, m1)
    extent: tuple | None              # space (w, h)
    planes: PlaneFacts | None
    header_minis: tuple               # ids present on c:0, in order
    has_team_table: bool
    object_records: int
    materialize: tuple                # header mini ids the mint will append
    passability_codes: frozenset      # the measured code set (land)


def _plane_facts(m0, m1, cells_u32, codes_storage) -> PlaneFacts:
    lows = {c & 0xFFFF for c in cells_u32}
    layers = {(c >> 16) & 0xFF for c in cells_u32}
    lights = tuple(sorted({(c >> 24) & 0xFF for c in cells_u32}))
    flat = len(lows) == 1 and len(layers) == 1
    low = next(iter(lows)) if flat else None
    if low is not None and low & 0x8000:
        low -= 0x10000
    histogram = {}
    for code in codes_storage:
        histogram[code] = histogram.get(code, 0) + 1

    def code_at(ix, iy):
        return codes_storage[ix * m1 + iy]

    rim_value = code_at(0, 0)
    depth_max = (min(m0, m1) + 1) // 2
    rim_width = 0
    for depth in range(depth_max):
        ring = []
        for ix in range(depth, m0 - depth):
            ring.append(code_at(ix, depth))
            ring.append(code_at(ix, m1 - 1 - depth))
        for iy in range(depth, m1 - depth):
            ring.append(code_at(depth, iy))
            ring.append(code_at(m0 - 1 - depth, iy))
        if all(v == rim_value for v in ring):
            rim_width = depth + 1
        else:
            break
    interior = {}
    for ix in range(rim_width, m0 - rim_width):
        for iy in range(rim_width, m1 - rim_width):
            v = code_at(ix, iy)
            interior[v] = interior.get(v, 0) + 1
    if not interior:
        # The rim swallowed the plane: it is uniform.
        return PlaneFacts(flat, low, next(iter(layers)) if flat else None,
                          lights, histogram, 0, None, rim_value)
    interior_value = max(interior.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return PlaneFacts(flat, low, next(iter(layers)) if flat else None,
                      lights, histogram, rim_width, rim_value, interior_value)


def _header_facts(ted):
    header = _sole(ted.find_all(HEADER_PATH), "c:0 header chunk")
    table = _minis_by_id(header, "c:0 header")
    ids = tuple(m.mini_id for m in header.body.minis)
    return header, table, ids


def validate_template(ted: TedFile, kind: str, mode: str,
                      *, raw: bytes | None = None) -> TemplateFacts:
    """Design section 3.1: every fact recorded, ``template-invalid`` on a
    template that is not the editor's product shape, ``kind-mismatch``
    when ``--kind`` disagrees with the header."""
    return _validate_template(ted, kind, mode, raw=raw)


def _validate_template(ted: TedFile, kind: str, mode: str,
                       *, raw: bytes | None = None,
                       allow_ai_zones: bool = False) -> TemplateFacts:
    if kind not in ("land", "space"):
        raise CanvasRefusal("invalid-arguments", "--kind must be land or space")
    if mode not in ("new", "grow"):
        raise CanvasRefusal("invalid-arguments", "--mode must be new or grow")
    if kind == "space" and mode == "grow":
        raise CanvasRefusal(
            "invalid-arguments", "--mode grow applies to land templates only")
    sha = hashlib.sha256(raw).hexdigest() if raw is not None else None
    length = len(raw) if raw is not None else None
    try:
        header_kind = ted_populate.header_kind(ted)
    except ted_populate.PopulateRefusal as exc:
        raise CanvasRefusal("template-invalid", str(exc)) from exc
    if header_kind != kind:
        raise CanvasRefusal(
            "kind-mismatch",
            f"--kind {kind} but the template header says {header_kind or 'unknown'}")
    header, table, ids = _header_facts(ted)
    wx = _f32_mini(table, 0x10, "c:0 header")
    wy = _f32_mini(table, 0x11, "c:0 header")
    obj_list = _sole(ted.find_all(OBJECT_LIST_PATH), "object list (c:1/c:102/c:1)")
    if not isinstance(obj_list.body, ChunkBody):
        raise CanvasRefusal("template-invalid", "the object list is not chunk-framed")
    records = len(obj_list.body.children)
    team_roots = [r for r in ted.roots if r.type_id == TEAM_ROOT]

    if kind == "space":
        for path, what in ((TERRAIN_PATH, "c:101"), (PASSABILITY_PATH, "c:10A"),
                           (ZONES_PATH, "c:10B"), (CAMERA_PATH, "c:10C")):
            if ted.find_all(path):
                raise CanvasRefusal(
                    "template-invalid", f"a space template carries no {what}")
        if records:
            raise CanvasRefusal(
                "template-invalid", "a space template's object list must be empty")
        camera = _sole(ted.find_all(SPACE_CAMERA_PATH), "space camera (c:1/c:105)")
        if (not isinstance(camera.body, RawBody)
                or len(camera.body.payload) != CAMERA_STREAM_BYTES
                or camera.body.payload[12:14] != bytes((0x02, 12))):
            raise CanvasRefusal(
                "template-invalid",
                f"c:1/c:105 must be exactly {CAMERA_STREAM_BYTES} raw bytes "
                "carrying the camera stream")
        bounds = _minis_by_id(_sole(ted.find_all(BOUNDS_PATH), "bounds (c:1/c:103)"),
                              "c:1/c:103")
        for mini_id in (0x04, 0x05, 0x07, 0x08):
            _vec3_mini(bounds, mini_id, "c:1/c:103")
        return TemplateFacts(
            kind, mode, sha, length, None, (wx, wy), None, ids,
            bool(team_roots), records, (), frozenset())

    # Land.
    dims_node = _sole(ted.find_all(TERRAIN_DIMS_PATH), "terrain properties (c:101/c:0)")
    dims = _minis_by_id(dims_node, "c:101/c:0")
    m0 = _u32_mini(dims, 0x00, "c:101/c:0")
    m1 = _u32_mini(dims, 0x01, "c:101/c:0")
    if m0 < 2 or m1 < 2:
        raise CanvasRefusal("template-invalid", f"degenerate grid {m0}x{m1}")
    if _u32_mini(dims, 0x04, "c:101/c:0") != m0 * m1:
        raise CanvasRefusal(
            "template-invalid", "c:101/c:0 m:0x04 is not the vertex count m0*m1")
    slots = _u32_mini(dims, 0x05, "c:101/c:0")
    layers = _sole(ted.find_all(LAYERS_PATH), "layer list (c:101/c:2)")
    if (not isinstance(layers.body, ChunkBody) or slots != 64
            or len(layers.body.children) != 64):
        raise CanvasRefusal(
            "template-invalid",
            "the layer list must carry 64 slots with c:101/c:0 m:0x05 = 64")
    for path, what in ((CELLS_PATH, "heightfield (c:101/c:5)"),
                       (PASSABILITY_PATH, "passability (c:1/c:10A)")):
        node = _sole(ted.find_all(path), what)
        if not isinstance(node.body, RawBody) or len(node.body.payload) != m0 * m1 * 4:
            raise CanvasRefusal(
                "template-invalid", f"the {what} payload is not {m0}x{m1}x4 bytes")
    try:
        grid = read_height_grid(ted)
        pgrid = read_passability_grid(ted, grid)
    except TerrainRefusal as exc:
        raise CanvasRefusal("template-invalid", str(exc)) from exc
    if abs(wx - CELL_WORLD_UNITS * m0) > 1e-3 or abs(wy - CELL_WORLD_UNITS * m1) > 1e-3:
        raise CanvasRefusal(
            "template-invalid",
            f"header world dims {wx}x{wy} are not 20 x {m0}x{m1}")
    planes = _plane_facts(m0, m1, grid.cells_u32, pgrid.codes)
    zones = _optional(ted.find_all(ZONES_PATH), "AI zone list (c:1/c:10B)")
    zone_bytes = 0
    if zones is not None:
        zone_bytes = (len(zones.body.payload) if isinstance(zones.body, RawBody)
                      else zones.src_span.length - 8)
    camera = _sole(ted.find_all(CAMERA_PATH), "camera record (c:1/c:10C)")
    if not _is_camera_stream(camera):
        raise CanvasRefusal(
            "template-invalid",
            "c:1/c:10C is not the 42-mini camera stream (ids 0x00-0x29 in the editor's order)")
    bounds = _minis_by_id(_sole(ted.find_all(BOUNDS_PATH), "bounds (c:1/c:103)"),
                          "c:1/c:103")
    for mini_id in (0x05, 0x06):
        _vec3_mini(bounds, mini_id, "c:1/c:103")
    flag = table.get(SKIRMISH_FLAG_MINI)
    if flag is not None and len(flag.payload) != 1:
        raise CanvasRefusal(
            "template-invalid", "c:0 m:0x12 must be a single byte when present")

    if mode == "new":
        if records:
            raise CanvasRefusal(
                "template-invalid", "a File > New template's object list must be empty")
        if zone_bytes:
            raise CanvasRefusal(
                "template-invalid", "a File > New template's c:10B must be empty")
        if team_roots:
            raise CanvasRefusal(
                "template-invalid", "a File > New template carries no root c:2")
        if not planes.height_flat:
            raise CanvasRefusal(
                "template-invalid", "a File > New template's height plane is flat")
    else:
        if zone_bytes and not allow_ai_zones:
            raise CanvasRefusal(
                "zone-list-present",
                "the AI zone list (c:1/c:10B) is not empty; grow refuses; "
                "use resize_land for the editor's resize with preserved AI zones")
        if len(team_roots) > 1:
            raise CanvasRefusal(
                "template-invalid", f"{len(team_roots)} root c:2 chunks, expected at most one")

    present = [mini_id for mini_id in HEADER_TRIPLE if mini_id in table]
    if present and len(present) != len(HEADER_TRIPLE):
        raise CanvasRefusal(
            "header-fields-partial",
            "c:0 carries only some of m:0x02/0x03/0x0A; the mint materializes "
            "the triple only when all three are absent")
    materialize = []
    if not present:
        materialize.extend(HEADER_TRIPLE)
    if flag is None:
        materialize.append(SKIRMISH_FLAG_MINI)
    return TemplateFacts(
        kind, mode, sha, length, (m0, m1), None, planes, ids,
        bool(team_roots), records, tuple(materialize), frozenset(pgrid.codes))


# --- dimension rule (design section 3.2) -----------------------------------

def parse_pair(text: str, what: str, error_class: str = "invalid-arguments"):
    """``WxH`` -> (W, H) as the parsed number strings' values."""
    parts = str(text).lower().split("x")
    if len(parts) != 2 or not all(p.strip() for p in parts):
        raise CanvasRefusal(error_class, f"{what} expects WxH, got {text!r}")
    return parts[0].strip(), parts[1].strip()


def _int_axis(text, what):
    try:
        value = int(text)
    except ValueError:
        raise CanvasRefusal("invalid-arguments", f"{what} axis {text!r} is not an integer")
    if value < 1:
        raise CanvasRefusal("invalid-arguments", f"{what} axis must be positive")
    return value


def plan_land_dims(patches, dims, mode, facts: TemplateFacts, allow_large=False):
    """``--patches WxH`` or ``--dims WxH`` (exactly one) -> (m0', m1')."""
    if (patches is None) == (dims is None):
        raise CanvasRefusal(
            "invalid-arguments", "exactly one of --patches or --dims is required")
    if patches is not None:
        pw, ph = (_int_axis(v, "--patches") for v in parse_pair(patches, "--patches"))
        target = (PATCH_VERTICES * pw + 1, PATCH_VERTICES * ph + 1)
    else:
        target = tuple(_int_axis(v, "--dims") for v in parse_pair(dims, "--dims"))
    patch_counts = []
    for n in target:
        if n < PATCH_VERTICES + 1 or (n - 1) % PATCH_VERTICES:
            raise CanvasRefusal(
                "dims-not-editor-law",
                f"{n} vertices is not 31 * p + 1 for an integer p >= 1")
        patch_counts.append((n - 1) // PATCH_VERTICES)
    if max(patch_counts) > PATCH_CAP and not allow_large:
        raise CanvasRefusal(
            "dims-out-of-range",
            f"{max(patch_counts)} patches per axis exceeds the editor maximum "
            f"{PATCH_CAP}; pass --allow-large to probe beyond it")
    if mode == "grow":
        m0, m1 = facts.dims
        if target[0] < m0 or target[1] < m1:
            raise CanvasRefusal(
                "dims-not-grow",
                f"grow needs each axis >= the template's {m0}x{m1}, got "
                f"{target[0]}x{target[1]}")
    return target, tuple(patch_counts)


def plan_space_extent(extent):
    """``--extent WxH``: finite, positive, binary32-exact with an exact half."""
    if extent is None:
        raise CanvasRefusal("invalid-arguments", "--extent WxH is required for space")
    out = []
    for text in parse_pair(extent, "--extent", "extent-invalid"):
        try:
            value = float(text)
        except ValueError:
            raise CanvasRefusal("extent-invalid", f"extent axis {text!r} is not a number")
        if not math.isfinite(value) or value <= 0:
            raise CanvasRefusal("extent-invalid", "extent axes must be finite and positive")
        if value > ted_populate.F32_MAX:
            raise CanvasRefusal("extent-invalid", "extent axis overflows binary32")
        if _f32(value) != value or _f32(value / 2) != value / 2:
            raise CanvasRefusal(
                "extent-invalid",
                f"{value} is not exactly representable in binary32 with an exact half")
        if value / 2 < ted_populate._F32_MIN_NORMAL:
            raise CanvasRefusal("extent-invalid", f"{value} / 2 is subnormal in binary32")
        out.append(value)
    return tuple(out)


# --- plane transform (design sections 3.3, 3.4) ----------------------------

@dataclass(frozen=True)
class Planes:
    cells_u32: tuple        # iy * m0' + ix
    codes_storage: tuple    # ix * m1' + iy
    cells_in: int
    cells_out: int
    cells_filled: int
    fill_height_u32: int | None
    fill_code: int | None
    fill_codes: frozenset = frozenset()   # every code the fill law may write
    rim_policy: str = "keep"
    rim_cells_cleared: int = 0
    rim_from_code: int | None = None
    rim_to_code: int | None = None


def transform_planes(ted: TedFile, facts: TemplateFacts, dims, mode, light,
                     rim: str = "clear") -> Planes:
    """One law for both modes (C1-0 (a), 2026-09-17): the template block is
    copied anchored at ``RESIZE_ANCHOR`` (cropped on an axis that shrinks --
    only ``new`` may shrink, the dims rule keeps ``grow`` monotone) and every
    other vertex carries the fill constants.

    ``rim``: the editor keeps the template's passability rim IN PLACE, so on
    an axis that grows it ends up inside the map -- an interior ring no
    ground unit crosses (OBSERVED 2026-09-18, C2 residuals: on 373 x 373 a
    squad halts at the old 156-cell boundary and reaches the far corner once
    the ring is Clear). ``clear`` (the default, a documented deviation from
    the editor's bytes) rewrites every copied rim-band cell that is no
    longer within ``rim_width`` of the OUTPUT border to the template's
    interior code; ``keep`` is the editor law (C0 replay)."""
    if light not in ("ff", "replay"):
        raise CanvasRefusal("invalid-arguments", "--light must be ff or replay")
    if rim not in ("clear", "keep"):
        raise CanvasRefusal("invalid-arguments", "--rim must be clear or keep")
    m0, m1 = facts.dims
    n0, n1 = dims
    grid = read_height_grid(ted)
    pgrid = read_passability_grid(ted, grid)
    cells_in = m0 * m1
    cells_out = n0 * n1
    if (n0, n1) == (m0, m1):
        cells = list(grid.cells_u32)
        codes = list(pgrid.codes)
        filled, fill_h, fill_c = 0, None, None
    else:
        if mode == "new":
            if FRESH_FILL is None:
                raise CanvasRefusal(
                    "fresh-fill-unmeasured",
                    f"File > New at {n0}x{n1} is unmeasured; C1-0 (a) pins FRESH_FILL")
            fill_h, fill_c = FRESH_FILL.height_u32 & 0xFFFFFFFF, FRESH_FILL.code
        else:
            fill_h, fill_c = RESIZE_FILL_HEIGHT, RESIZE_FILL_CODE
        cells = [fill_h] * cells_out
        codes = [fill_c] * cells_out
        ax, ay = RESIZE_ANCHOR
        w, h = min(m0, n0 - ax), min(m1, n1 - ay)
        for iy in range(h):
            src = iy * m0
            dst = (iy + ay) * n0 + ax
            cells[dst:dst + w] = grid.cells_u32[src:src + w]
        for ix in range(w):
            for iy in range(h):
                codes[(ix + ax) * n1 + (iy + ay)] = pgrid.codes[ix * m1 + iy]
        filled = cells_out - w * h
    cleared, rim_from, rim_to = 0, None, None
    pf = facts.planes
    if (rim == "clear" and (n0, n1) != (m0, m1) and pf is not None and pf.rim_width
            and pf.rim_value is not None and pf.interior_value is not None
            and pf.rim_value != pf.interior_value):
        rw, rim_from, rim_to = pf.rim_width, pf.rim_value, pf.interior_value
        ax, ay = RESIZE_ANCHOR
        for ix in range(min(m0, n0 - ax)):
            for iy in range(min(m1, n1 - ay)):
                if min(ix, iy, m0 - 1 - ix, m1 - 1 - iy) >= rw:
                    continue                      # not in the template's rim band
                ox, oy = ix + ax, iy + ay
                if min(ox, oy, n0 - 1 - ox, n1 - 1 - oy) < rw:
                    continue                      # still on the output border
                at = ox * n1 + oy
                if codes[at] == rim_from:
                    codes[at] = rim_to
                    cleared += 1
    if light == "ff":
        cells = [(c & 0x00FFFFFF) | 0xFF000000 for c in cells]
    fill_codes = frozenset() if fill_c is None else frozenset({fill_c})
    return Planes(tuple(cells), tuple(codes), cells_in, cells_out, filled, fill_h, fill_c,
                  fill_codes, rim, cleared, rim_from, rim_to)


# --- bakes (design section 3.5) ---------------------------------------------

@dataclass(frozen=True)
class Site:
    """One member of the closed write-site set, as the gate splices it.

    ``kind``: ``chunk`` (whole payload replaced), ``mini`` (same-length
    payload replaced), ``append`` (a mini appended at the end of the chunk's
    body), ``team_table`` (root c:2 payload hand-packed from ``entries``)."""

    kind: str
    path: tuple
    mini_id: int | None
    payload: bytes
    before_len: int
    entries: tuple = ()

    @property
    def label(self) -> str:
        return _path_label(self.path, self.mini_id)


def bake_sites(ted: TedFile, facts: TemplateFacts, dims=None, extent=None,
               planes: Planes | None = None) -> tuple[list, dict]:
    """The bakes in the design's order, returned as ``Site`` records (the
    gate's edit list) plus the ``baked`` receipt block. Nothing is written."""
    header, table, _ids = _header_facts(ted)
    sites = []
    baked = {"f32_bits": {}}

    def mini_site(path, node_table, mini_id, payload):
        m = node_table[mini_id]
        sites.append(Site("mini", path, mini_id, payload, len(m.payload)))
        baked["f32_bits"][_path_label(path, mini_id)] = payload.hex()

    if facts.kind == "space":
        w, h = extent
        mini_site(HEADER_PATH, table, 0x10, struct.pack("<f", w))
        mini_site(HEADER_PATH, table, 0x11, struct.pack("<f", h))
        bounds_node = ted.find_all(BOUNDS_PATH)[0]
        bounds = _minis_by_id(bounds_node, "c:1/c:103")
        omin = _vec3_mini(bounds, 0x04, "c:1/c:103")
        omax = _vec3_mini(bounds, 0x05, "c:1/c:103")
        pmin = _vec3_mini(bounds, 0x07, "c:1/c:103")
        pmax = _vec3_mini(bounds, 0x08, "c:1/c:103")
        inset_min = (_f32(pmin[0] - omin[0]), _f32(pmin[1] - omin[1]))
        inset_max = (_f32(omax[0] - pmax[0]), _f32(omax[1] - pmax[1]))
        new_omin = (-w / 2, -h / 2, omin[2])
        new_omax = (w / 2, h / 2, omax[2])
        new_pmin = (_f32(new_omin[0] + inset_min[0]), _f32(new_omin[1] + inset_min[1]), pmin[2])
        new_pmax = (_f32(new_omax[0] - inset_max[0]), _f32(new_omax[1] - inset_max[1]), pmax[2])
        for mini_id, vec in ((0x04, new_omin), (0x05, new_omax),
                             (0x07, new_pmin), (0x08, new_pmax)):
            mini_site(BOUNDS_PATH, bounds, mini_id, struct.pack("<fff", *vec))
        camera = ted.find_all(SPACE_CAMERA_PATH)[0]
        blob = camera.body.payload
        # The camera target is NOT rescaled (C1-0 (a), 2026-09-17: the land
        # target 0x02 is the same f32 triple at every dims the editor
        # produced; the space rule follows the land rule -- design 3.5).
        new_target = struct.unpack_from("<fff", blob, _C105_TARGET_OFFSET)
        baked.update({
            "world_dims": [w, h],
            "outer_min": list(new_omin), "outer_max": list(new_omax),
            "playable_min": list(new_pmin), "playable_max": list(new_pmax),
            "camera_target": list(new_target), "inserted_minis": []})
        return sites, baked

    m0, m1 = facts.dims
    n0, n1 = dims
    dims_node = ted.find_all(TERRAIN_DIMS_PATH)[0]
    dims_table = _minis_by_id(dims_node, "c:101/c:0")
    mini_site(TERRAIN_DIMS_PATH, dims_table, 0x00, struct.pack("<I", n0))
    mini_site(TERRAIN_DIMS_PATH, dims_table, 0x01, struct.pack("<I", n1))
    mini_site(TERRAIN_DIMS_PATH, dims_table, 0x04, struct.pack("<I", n0 * n1))
    cells_node = ted.find_all(CELLS_PATH)[0]
    sites.append(Site("chunk", CELLS_PATH, None,
                      struct.pack(f"<{len(planes.cells_u32)}I", *planes.cells_u32),
                      len(cells_node.body.payload)))
    pass_node = ted.find_all(PASSABILITY_PATH)[0]
    sites.append(Site("chunk", PASSABILITY_PATH, None,
                      struct.pack(f"<{len(planes.codes_storage)}I", *planes.codes_storage),
                      len(pass_node.body.payload)))
    wx, wy = _f32(CELL_WORLD_UNITS * n0), _f32(CELL_WORLD_UNITS * n1)
    mini_site(HEADER_PATH, table, 0x10, struct.pack("<f", wx))
    mini_site(HEADER_PATH, table, 0x11, struct.pack("<f", wy))
    bounds_node = ted.find_all(BOUNDS_PATH)[0]
    bounds = _minis_by_id(bounds_node, "c:1/c:103")
    pmin = _vec3_mini(bounds, 0x05, "c:1/c:103")
    pmax = _vec3_mini(bounds, 0x06, "c:1/c:103")
    left, bottom = pmin[0], pmin[1]
    right = _f32(_f32(CELL_WORLD_UNITS * m0) - pmax[0])
    top = _f32(_f32(CELL_WORLD_UNITS * m1) - pmax[1])
    new_pmin = (left, bottom, pmin[2])
    new_pmax = (_f32(wx - right), _f32(wy - top), pmax[2])
    mini_site(BOUNDS_PATH, bounds, 0x05, struct.pack("<fff", *new_pmin))
    mini_site(BOUNDS_PATH, bounds, 0x06, struct.pack("<fff", *new_pmax))
    camera_node = ted.find_all(CAMERA_PATH)[0]
    camera = _minis_by_id(camera_node, "c:1/c:10C")
    # Not rescaled: the editor keeps 0x02 at every dims (C1-0 (a),
    # 2026-09-17, (448.125, 489.456, 0) on all thirteen products); 0x16 := 0x02.
    new_target = _vec3_mini(camera, 0x02, "c:1/c:10C")
    packed_target = struct.pack("<fff", *new_target)
    mini_site(CAMERA_PATH, camera, 0x02, packed_target)
    mini_site(CAMERA_PATH, camera, 0x16, packed_target)
    inserted = []
    for mini_id in facts.materialize:
        if mini_id == 0x02:
            payload = struct.pack("<I", DEFAULT_NUM_PLAYERS)
        elif mini_id == 0x03:
            payload = struct.pack("<I", DEFAULT_LEVELS)
        elif mini_id == 0x0A:
            payload = b"\x00\x00"
        else:
            payload = b"\x00"
        sites.append(Site("append", HEADER_PATH, mini_id, payload, 0))
        inserted.append(f"{mini_id:#04x}")
    baked.update({
        "world_dims": [wx, wy],
        "margins": {"left": left, "bottom": bottom, "right": right, "top": top},
        "playable_min": list(new_pmin), "playable_max": list(new_pmax),
        "camera_target": list(new_target), "inserted_minis": inserted})
    return sites, baked


def _apply_sites(ted: TedFile, sites) -> None:
    """Write the sites into the parsed tree (the kernel's own write path)."""
    for site in sites:
        node = ted.find_all(site.path)[0]
        if site.kind == "chunk":
            node.body = RawBody(site.payload)
        elif site.kind == "mini":
            for m in node.body.minis:
                if m.mini_id == site.mini_id:
                    m.payload = site.payload
        elif site.kind == "append":
            node.body.minis.append(
                MiniNode(mini_id=site.mini_id, payload=site.payload,
                         rel_span=RelSpan(0, 0)))


# --- the mint (design section 3) --------------------------------------------

def resize_land(raw: bytes, patches: tuple[int, int], *, update_bounds: bool = True) -> bytes:
    """Replay Map Context Information resize at (width, height) patches.

    Each axis is 31*p+1 vertices, with 1 <= p <= PATCH_CAP. Both growth
    and shrink keep the overlap anchored at (0, 0), including lighting
    and passability rims. AI zones, objects (even outside the new bounds),
    camera and unrelated metadata stay byte-identical; the team table is
    rebuilt for the new width and header minis are not materialized
    (OBSERVED 2026-10-12, three editor captures).
    With update_bounds=False, preserve playable-bounds mini m:6 as Height
    Map Load does; the differential gate excludes that site from the write.
    """
    if (not isinstance(patches, tuple) or len(patches) != 2
            or any(type(p) is not int for p in patches)):
        raise CanvasRefusal(
            "invalid-arguments", "patches must be (width_patches, height_patches) integers")
    ted = oracle_identity_gate(raw)
    facts = _validate_template(ted, "land", "grow", raw=raw, allow_ai_zones=True)
    # Validate the input law too; a resize cannot legitimize a non-editor
    # grid. The cap constrains the requested output, not the source map.
    m0, m1 = facts.dims
    plan_land_dims(None, f"{m0}x{m1}", "new", facts, allow_large=True)
    dims, _ = plan_land_dims(f"{patches[0]}x{patches[1]}", None, "new", facts)
    if dims == facts.dims:
        return raw
    planes = transform_planes(ted, facts, dims, "grow", "replay", rim="keep")
    sites, _ = bake_sites(ted, facts, dims=dims, planes=planes)
    # The observed resize changes only the grid, its dimensions and m:6
    # bounds; generic canvas bakes also normalize the camera and header.
    sites = [site for site in sites if
             site.path in (TERRAIN_DIMS_PATH, CELLS_PATH, PASSABILITY_PATH)
             or (site.path == HEADER_PATH and site.mini_id in (0x10, 0x11))
             or (update_bounds and site.path == BOUNDS_PATH and site.mini_id == 0x06)]
    _apply_sites(ted, sites)
    if facts.has_team_table:
        # The editor recomputes team entries' position fractions for the new
        # width (OBSERVED 2026-10-12); rebuild them exactly as mint_canvas does.
        table = [r for r in ted.roots if r.type_id == TEAM_ROOT][0]
        before_len = table.src_span.length - 8
        try:
            owner_crcs = (ted_populate.TEAM_ASSIGNABLE_CRCS
                          | ted_populate._table_crcs(ted_populate._team_table_shape(ted)))
            rebuilt = ted_populate.rebuild_team_table(
                ted, ted_populate.frame_for_kind("land", ted), owner_crcs)
        except ted_populate.PopulateRefusal as exc:
            raise CanvasRefusal(exc.error_class, str(exc)) from exc
        entries = []
        for entry in rebuilt.entries:
            payloads = {m.mini_id: m.payload for m in entry.body.minis}
            entries.append((payloads[0x0C], payloads[0x0D], payloads[0x0E], payloads[0x0F]))
        sites.append(Site("team_table", (("c", TEAM_ROOT),), None,
                          pack_team_table(entries), before_len, tuple(entries)))
    staged = ted.to_bytes(use_cache=False)
    canvas_differential_gate(raw, staged, sites)
    return staged


def _space_resize_sites(ted: TedFile, extent: tuple[float, float]) -> list[Site]:
    """Preserve edge insets using the verified space-canvas bounds layout.

    A shrink that would require the editor's unmeasured inset clamping is
    refused; no guessed repair is written to the file.
    """
    header_table: dict[int, MiniNode] = _header_facts(ted)[1]
    old_extent: tuple[float, float] = tuple(
        _f32_mini(header_table, mini_id, "c:0 header")
        for mini_id in _SPACE_DIM_MINIS)
    plan_space_extent(f"{old_extent[0]}x{old_extent[1]}")
    bounds_node: ChunkNode = _sole(ted.find_all(BOUNDS_PATH), "bounds (c:1/c:103)")
    bounds_table: dict[int, MiniNode] = _minis_by_id(bounds_node, "c:1/c:103")
    corners: list[tuple[float, float, float]] = [
        _vec3_mini(bounds_table, mini_id, "c:1/c:103")
        for mini_id in _SPACE_BOUND_MINIS]
    outer_min, outer_max, playable_min, playable_max = corners
    new_corners: list[list[float]] = [list(corner) for corner in corners]
    for axis, (old_axis, new_axis) in enumerate(zip(old_extent, extent)):
        old_half: float = old_axis * _SPACE_HALF_RATIO
        new_half: float = new_axis * _SPACE_HALF_RATIO
        if outer_min[axis] != -old_half or outer_max[axis] != old_half:
            raise CanvasRefusal(
                "template-invalid", "space header and outer extent must agree exactly")
        is_inside: bool = (
            outer_min[axis] <= playable_min[axis] < playable_max[axis] <= outer_max[axis])
        if not is_inside:
            raise CanvasRefusal(
                "template-invalid", "space playable extent must lie inside the outer extent")
        if new_axis == old_axis:
            continue
        lower_inset: float = _f32(playable_min[axis] - outer_min[axis])
        upper_inset: float = _f32(outer_max[axis] - playable_max[axis])
        new_min: float = _f32(-new_half + lower_inset)
        new_max: float = _f32(new_half - upper_inset)
        if not (-new_half <= new_min < new_max <= new_half):
            raise CanvasRefusal(
                "extent-invalid", "space resize would require unverified playable-inset "
                "clamping; capture a stock-editor shrink with overlapping insets")
        for corner, value in zip(new_corners, (-new_half, new_half, new_min, new_max)):
            corner[axis] = value
    if extent == old_extent:
        return []
    sites: list[Site] = [
        Site("mini", HEADER_PATH, mini_id, struct.pack("<f", value),
             len(header_table[mini_id].payload))
        for mini_id, value in zip(_SPACE_DIM_MINIS, extent)]
    sites.extend(
        Site("mini", BOUNDS_PATH, mini_id, struct.pack("<fff", *corner),
             len(bounds_table[mini_id].payload))
        for mini_id, corner in zip(_SPACE_BOUND_MINIS, new_corners))
    return sites


def resize_space(raw: bytes, extent: tuple[float, float]) -> bytes:
    """Resize a space map to (width, height) in world units, without moving objects.

    Update c:0 m:0x10/0x11 and c:103 outer 0x04/0x05 and playable
    0x07/0x08 only. The verified space-canvas law preserves each playable
    edge inset, z component, camera and every unrelated byte (canvas
    design section 3.5; editor-survival evidence 2026-09-17).
    Existing team tables and shrink cases needing inset clamping refuse
    pending stock-editor before/after resize captures of those carriers.
    """
    if (not isinstance(extent, tuple) or len(extent) != len(_SPACE_DIM_MINIS)
            or any(type(value) not in (int, float) for value in extent)):
        raise CanvasRefusal(
            "invalid-arguments", "extent must be (width_world_units, height_world_units) numbers")
    target: tuple[float, float] = plan_space_extent(f"{extent[0]}x{extent[1]}")
    ted: TedFile = oracle_identity_gate(raw)
    try:
        kind: str | None = ted_populate.header_kind(ted)
    except ted_populate.PopulateRefusal as exc:
        raise CanvasRefusal("template-invalid", str(exc)) from exc
    if kind != "space":
        raise CanvasRefusal("kind-mismatch", "resize_space requires a space map header")
    has_land_chunks: bool = any(ted.find_all(path) for path in (
        TERRAIN_PATH, PASSABILITY_PATH, ZONES_PATH, CAMERA_PATH))
    if has_land_chunks:
        raise CanvasRefusal("template-invalid", "a space map cannot carry land-only chunks")
    if any(root.type_id == TEAM_ROOT for root in ted.roots):
        raise CanvasRefusal(
            "template-invalid", "space resize with a root c:2 team table needs a "
            "stock-editor resize capture to verify normalized team positions")
    sites: list[Site] = _space_resize_sites(ted, target)
    _apply_sites(ted, sites)
    staged: bytes = ted.to_bytes(use_cache=False)
    canvas_differential_gate(raw, staged, sites)
    return raw if staged == raw else staged


@dataclass
class MintResult:
    staged_bytes: bytes
    sites: list
    baked: dict
    transform: dict
    light: dict
    facts: TemplateFacts
    dims: tuple | None
    extent: tuple | None
    codes_allowed: frozenset
    team_table: str


def mint_canvas(template_bytes: bytes, *, mode: str, kind: str, dims=None,
                extent=None, light: str = "ff", facts: TemplateFacts | None = None,
                ted: TedFile | None = None, rim: str = "clear") -> MintResult:
    """Validate, transform, bake, rebuild the team table when a root c:2 is
    present, and re-serialize. ``dims`` is (m0', m1') for land, ``extent``
    (w, h) for space -- already planned by the dims rule."""
    if ted is None:
        ted = parse(template_bytes)
    else:
        ted = copy.deepcopy(ted)
    if facts is None:
        facts = validate_template(ted, kind, mode, raw=template_bytes)
    planes = None
    if kind == "land":
        if dims is None:
            raise CanvasRefusal("invalid-arguments", "land dims are required")
        planes = transform_planes(ted, facts, dims, mode, light, rim)
        sites, baked = bake_sites(ted, facts, dims=dims, planes=planes)
    else:
        if extent is None:
            raise CanvasRefusal("invalid-arguments", "a space extent is required")
        if light != "ff" and light != "replay":
            raise CanvasRefusal("invalid-arguments", "--light must be ff or replay")
        sites, baked = bake_sites(ted, facts, extent=extent)
    _apply_sites(ted, sites)

    team_table = "absent"
    if kind == "land" and facts.has_team_table:
        table = [r for r in ted.roots if r.type_id == TEAM_ROOT][0]
        before_len = table.src_span.length - 8
        try:
            owner_crcs = (ted_populate.TEAM_ASSIGNABLE_CRCS
                          | ted_populate._table_crcs(ted_populate._team_table_shape(ted)))
            rebuilt = ted_populate.rebuild_team_table(
                ted, ted_populate.frame_for_kind("land", ted), owner_crcs)
        except ted_populate.PopulateRefusal as exc:
            raise CanvasRefusal(exc.error_class, str(exc)) from exc
        entries = []
        for entry in rebuilt.entries:
            payloads = {m.mini_id: m.payload for m in entry.body.minis}
            entries.append((payloads[0x0C], payloads[0x0D], payloads[0x0E], payloads[0x0F]))
        sites.append(Site("team_table", (("c", TEAM_ROOT),), None,
                          pack_team_table(entries), before_len, tuple(entries)))
        team_table = "rebuilt"

    staged = ted.to_bytes(use_cache=False)
    if kind == "land":
        output_b3 = sorted({(c >> 24) & 0xFF for c in planes.cells_u32})
        transform = {
            "cells_in": planes.cells_in, "cells_out": planes.cells_out,
            "cells_filled": planes.cells_filled,
            "fill_height_u32": planes.fill_height_u32, "fill_code": planes.fill_code,
            "c2_rebuilt": team_table == "rebuilt",
            "rim": {"policy": planes.rim_policy, "cells_cleared": planes.rim_cells_cleared,
                    "from_code": planes.rim_from_code, "to_code": planes.rim_to_code}}
        codes_allowed = facts.passability_codes | planes.fill_codes
        light_block = {"policy": light, "output_b3_values": output_b3}
    else:
        transform = {"cells_in": 0, "cells_out": 0, "cells_filled": 0,
                     "fill_height_u32": None, "fill_code": None, "c2_rebuilt": False,
                     "rim": {"policy": rim, "cells_cleared": 0, "from_code": None,
                             "to_code": None}}
        codes_allowed = frozenset()
        light_block = {"policy": light, "output_b3_values": []}
    return MintResult(staged, sites, baked, transform, light_block, facts,
                      dims, extent, frozenset(codes_allowed), team_table)


def pack_team_table(entries) -> bytes:
    """The hand-packed root c:2 payload (design section 5): per entry
    ``0B 00 00 00 | 18 00 00 00 | 0C 04 id | 0D 04 crc | 0E 04 u | 0F 04 v``
    (32 bytes, size word 24, bit 31 clear as ``_team_entry_node`` sets
    ``raw_size_word = 0``), concatenated in list order."""
    out = bytearray()
    for objectid, crc, u, v in entries:
        body = (bytes((0x0C, 4)) + objectid + bytes((0x0D, 4)) + crc
                + bytes((0x0E, 4)) + u + bytes((0x0F, 4)) + v)
        assert len(body) == 24
        out += _CHUNK_HEADER.pack(0x0B, 24) + body
    return bytes(out)


# --- gates (design section 5) -----------------------------------------------

def oracle_identity_gate(template_bytes: bytes) -> TedFile:
    """``parse(t).to_bytes(use_cache=False) == t``: the kernel round-trips
    the template before anything is trusted. Refuses ``structure-ambiguous``
    (no receipt at the CLI). Returns the parsed tree."""
    ted = parse(template_bytes)
    if ted.to_bytes(use_cache=False) != template_bytes:
        raise CanvasRefusal(
            "structure-ambiguous",
            "the template does not round-trip through the kernel byte-for-byte")
    return ted


def _locate(ted: TedFile, path, error_class: str):
    nodes = ted.find_all(path)
    if len(nodes) != 1:
        raise CanvasRefusal(
            error_class, f"expected exactly one node at {_path_label(path)}, "
            f"found {len(nodes)}")
    return nodes[0]


def canvas_differential_gate(template_bytes: bytes, staged_bytes: bytes, sites) -> None:
    """The NON-circular gate: assemble the EXPECTED file by splicing the
    TEMPLATE bytes in one forward pass over template ``src_span`` offsets
    -- never through ``to_bytes`` and never by mutating one buffer in place
    -- and require it to equal the staged bytes."""
    try:
        template = parse(template_bytes)
    except TedParseError as exc:
        raise CanvasRefusal("differential-gate", f"template does not parse: {exc}") from exc
    edits = []          # (start, end, order, replacement)
    deltas = {}         # id(ancestor node) -> (node, accumulated length delta)
    order = 0

    def ancestors(path):
        for depth in range(1, len(path)):
            yield _locate(template, path[:depth], "differential-gate")

    def add_delta(node, delta):
        key = id(node)
        current = deltas.get(key, (node, 0))[1]
        deltas[key] = (node, current + delta)

    for site in sites:
        node = _locate(template, site.path, "differential-gate")
        off = node.src_span.offset
        if site.kind in ("chunk", "team_table"):
            if site.kind == "team_table":
                payload = pack_team_table(site.entries)
            else:
                payload = site.payload
            old_len = node.raw_size_word & _SIZE_MASK
            if old_len != node.src_span.length - 8:
                raise CanvasRefusal(
                    "differential-gate",
                    f"{site.label}: template size word disagrees with its span")
            new_word = (node.raw_size_word & _BIT31) | len(payload)
            edits.append((off + 4, off + 8, order, struct.pack("<I", new_word)))
            edits.append((off + 8, off + 8 + old_len, order + 1, payload))
            order += 2
            for anc in ancestors(site.path):
                add_delta(anc, len(payload) - old_len)
        elif site.kind == "mini":
            if not isinstance(node.body, MiniBody):
                raise CanvasRefusal("differential-gate", f"{site.label}: not a mini body")
            matches = [m for m in node.body.minis if m.mini_id == site.mini_id]
            if len(matches) != 1:
                raise CanvasRefusal(
                    "differential-gate", f"{site.label}: mini is not unique on the template")
            m = matches[0]
            if len(m.payload) != len(site.payload):
                raise CanvasRefusal(
                    "differential-gate",
                    f"{site.label}: a mini write must keep its length "
                    f"({len(m.payload)} != {len(site.payload)})")
            start = mini_span(node, m).offset + 2
            edits.append((start, start + len(m.payload), order, site.payload))
            order += 1
        elif site.kind == "append":
            if len(site.payload) > 255:
                raise CanvasRefusal("differential-gate", f"{site.label}: mini payload > 255")
            encoded = bytes((site.mini_id, len(site.payload))) + site.payload
            end = off + node.src_span.length
            edits.append((end, end, order, encoded))
            order += 1
            add_delta(node, len(encoded))
            for anc in ancestors(site.path):
                add_delta(anc, len(encoded))
        else:
            raise CanvasRefusal("differential-gate", f"unknown site kind {site.kind!r}")

    for node, delta in deltas.values():
        off = node.src_span.offset
        old_len = node.raw_size_word & _SIZE_MASK
        new_word = (node.raw_size_word & _BIT31) | (old_len + delta)
        edits.append((off + 4, off + 8, order, struct.pack("<I", new_word)))
        order += 1

    edits.sort(key=lambda e: (e[0], e[1], e[2]))
    out = bytearray()
    cursor = 0
    for start, end, _order, replacement in edits:
        if start < cursor:
            raise CanvasRefusal(
                "differential-gate", f"overlapping edits at template offset {start}")
        out += template_bytes[cursor:start]
        out += replacement
        cursor = end
    out += template_bytes[cursor:]
    if bytes(out) != staged_bytes:
        raise CanvasRefusal(
            "differential-gate",
            "staged bytes differ from the template spliced at the closed site set")


def readback_gate(staged_bytes: bytes, result: MintResult) -> None:
    """Single-file registry readback at the new dims: the typed grid readers
    decode with the closure laws, the passability value set is within the
    measured set, and every baked mini reads back bit-equal."""
    try:
        ted = parse(staged_bytes)
    except TedParseError as exc:
        raise CanvasRefusal("registry-gate", f"staged bytes do not parse: {exc}") from exc
    if result.facts.kind == "land":
        try:
            grid = read_height_grid(ted)
            pgrid = read_passability_grid(ted, grid)
        except TerrainRefusal as exc:
            raise CanvasRefusal("registry-gate", f"staged grids: {exc}") from exc
        if (grid.width, grid.height) != tuple(result.dims):
            raise CanvasRefusal(
                "registry-gate",
                f"staged dims {grid.width}x{grid.height} != planned {result.dims}")
        bad = set(pgrid.codes) - set(result.codes_allowed)
        if bad:
            raise CanvasRefusal(
                "registry-gate",
                f"staged passability codes outside the measured set: {sorted(bad)}")
        if any(code not in PRESERVED_CODES for code in pgrid.codes):
            raise CanvasRefusal(
                "registry-gate", "staged passability code outside the preserved set")
    for site in result.sites:
        node = _locate(ted, site.path, "registry-gate")
        if site.kind in ("chunk", "team_table"):
            if site.kind == "chunk" and (not isinstance(node.body, RawBody)
                                         or node.body.payload != site.payload):
                raise CanvasRefusal(
                    "registry-gate", f"{site.label} did not read back as staged")
            continue
        matches = [m for m in node.body.minis if m.mini_id == site.mini_id]
        if len(matches) != 1 or matches[0].payload != site.payload:
            raise CanvasRefusal(
                "registry-gate", f"{site.label} did not read back bit-equal")


def _slice(raw: bytes, node) -> bytes:
    return raw[node.src_span.offset:node.src_span.offset + node.src_span.length]


def template_invariants_gate(template_bytes: bytes, staged_bytes: bytes,
                             result: MintResult) -> None:
    """Static invariants: the root chunk sequence equals the template's;
    the c:0 mini id sequence equals the template's plus the materialized
    ids; the object list and c:10B byte-equal the template's."""
    template = parse(template_bytes)
    staged = parse(staged_bytes)
    if [r.type_id for r in template.roots] != [r.type_id for r in staged.roots]:
        raise CanvasRefusal(
            "template-invariants", "the root chunk sequence changed")
    t_ids = [m.mini_id for m in template.find_all(HEADER_PATH)[0].body.minis]
    s_ids = [m.mini_id for m in staged.find_all(HEADER_PATH)[0].body.minis]
    if s_ids != t_ids + list(result.facts.materialize):
        raise CanvasRefusal(
            "template-invariants", "the c:0 mini id sequence changed beyond the "
            "materialized minis")
    for path in (OBJECT_LIST_PATH, ZONES_PATH):
        t_nodes = template.find_all(path)
        s_nodes = staged.find_all(path)
        if len(t_nodes) != len(s_nodes):
            raise CanvasRefusal(
                "template-invariants", f"{_path_label(path)} count changed")
        for t_node, s_node in zip(t_nodes, s_nodes):
            if _slice(template_bytes, t_node) != _slice(staged_bytes, s_node):
                raise CanvasRefusal(
                    "template-invariants", f"{_path_label(path)} bytes changed")


# --- editor survival (design section 5) -------------------------------------

_ASSERTED_LAND = (
    (TERRAIN_DIMS_PATH, (0x00, 0x01, 0x04)),
    (HEADER_PATH, (0x10, 0x11)),
    (BOUNDS_PATH, None),
)
# C1 (2026-09-17, eight rows): loading a canvas re-fits the camera -- land
# 0x02/0x16 := (640, 640, 0), 0x12/0x14/0x15 := 50/460/55 (space: the three
# constants, the c:105 target kept) -- independent of dims. c:10C is editor
# view state: every changed mini is RECORDED in camera_sites, none asserted.
_ASSERTED_SPACE = (
    (HEADER_PATH, (0x10, 0x11)),
    (BOUNDS_PATH, None),
)
_HEADER_INSERT_ALLOW = frozenset({0x0B, 0x12})


def _mini_payloads(ted, path, ids, what):
    node = _locate(ted, path, "editor-gate")
    if not isinstance(node.body, MiniBody):
        raise CanvasRefusal("editor-gate", f"{what}: {_path_label(path)} is not a mini body")
    if ids is None:
        return [(m.mini_id, m.payload) for m in node.body.minis]
    table = {}
    for m in node.body.minis:
        if m.mini_id in ids:
            table.setdefault(m.mini_id, []).append(m.payload)
    return sorted(table.items())


def _raw_payload(ted, path, what):
    node = _locate(ted, path, "editor-gate")
    if not isinstance(node.body, RawBody):
        raise CanvasRefusal("editor-gate", f"{what}: {_path_label(path)} is not raw")
    return node.body.payload


def _roster(ted, what):
    """(objectid -> (type crc, position bytes, rotation bytes, mirror ok),
    list order) by the shipped roster decoder's rules."""
    from . import ted_objects, ted_templates
    try:
        roster = ted_objects.objects_roster(ted)
    except ted_objects.ObjectError as exc:
        raise CanvasRefusal("editor-gate", f"{what}: object list unreadable: {exc}")
    lists = ted.find_all(OBJECT_LIST_PATH)
    if len(lists) != 1:
        raise CanvasRefusal("editor-gate", f"{what}: object list is not unique")
    out = {}
    order = []
    records = [c for c in lists[0].body.children if c.type_id == 0x44C]
    for obj, record in zip(roster, records):
        minis = ted_templates.record_minis(record) or []
        rot = [m.payload for m in minis if m.mini_id == 0x05]
        mirror = [m.payload for m in minis if m.mini_id == 0x12]
        pos = [m.payload for m in minis if m.mini_id == 0x04]
        if obj.objectid in out:
            raise CanvasRefusal(
                "editor-gate", f"{what}: objectid {obj.objectid} occurs twice")
        out[obj.objectid] = (obj.type_crc, pos[0] if pos else None,
                             rot[0] if rot else None,
                             len(rot) == 1 and len(mirror) == 1 and mirror[0] == rot[0])
        order.append(obj.objectid)
    return out, order


def canvas_survival_check(staged_bytes: bytes, resaved_bytes: bytes) -> dict:
    """The ``--editor-verify`` / C1 predicate: the baked payloads byte-equal
    after a fresh-process editor resave, the object roster survives
    semantically, c:0 insertions only from the allow-list; root c:2, the
    whole land c:10C (editor view state: the load re-fits the target and
    the 0x12/0x14/0x15 constants, C1 2026-09-17) and the space camera cells
    are ignored and recorded. Returns the ``editor_changes`` block; refuses
    ``editor-gate``."""
    try:
        staged = parse(staged_bytes)
        resaved = parse(resaved_bytes)
    except TedParseError as exc:
        raise CanvasRefusal("editor-gate", f"editor resave is unreadable: {exc}") from exc
    try:
        kind = ted_populate.header_kind(resaved)
    except ted_populate.PopulateRefusal as exc:
        raise CanvasRefusal("editor-gate", str(exc)) from exc
    changes = {"header_minis_inserted": [], "c2_regenerated": False,
               "list_reversed": False, "records_reencoded": 0,
               "camera_sites": [], "masked_sites": []}

    s_header = [m.mini_id for m in staged.find_all(HEADER_PATH)[0].body.minis]
    r_header = [m.mini_id for m in resaved.find_all(HEADER_PATH)[0].body.minis]
    inserted = [mini_id for mini_id in r_header if mini_id not in s_header]
    if set(s_header) - set(r_header):
        raise CanvasRefusal("editor-gate", "the editor dropped a c:0 header mini")
    if any(mini_id not in _HEADER_INSERT_ALLOW for mini_id in inserted):
        raise CanvasRefusal(
            "editor-gate",
            f"the editor inserted c:0 minis outside the allow-list: "
            f"{[hex(i) for i in inserted]}")
    changes["header_minis_inserted"] = [f"{i:#04x}" for i in inserted]

    asserted = _ASSERTED_LAND if kind == "land" else _ASSERTED_SPACE
    for path, ids in asserted:
        if _mini_payloads(staged, path, ids, "staged") != _mini_payloads(resaved, path, ids, "resaved"):
            raise CanvasRefusal(
                "editor-gate", f"{_path_label(path)} changed in the editor resave")
    if kind == "land":
        for path in (CELLS_PATH, PASSABILITY_PATH):
            if _raw_payload(staged, path, "staged") != _raw_payload(resaved, path, "resaved"):
                raise CanvasRefusal(
                    "editor-gate", f"{_path_label(path)} changed in the editor resave")
        s_cam = _mini_payloads(staged, CAMERA_PATH, None, "staged")
        r_cam = _mini_payloads(resaved, CAMERA_PATH, None, "resaved")
        if [i for i, _ in s_cam] != [i for i, _ in r_cam]:
            raise CanvasRefusal("editor-gate", "c:1/c:10C changed shape in the editor resave")
        changes["camera_sites"] = [
            f"c:1/c:10C/m:{i:#04x}" for (i, a), (_, b) in zip(s_cam, r_cam) if a != b]
        changes["masked_sites"] = ["c:2", "c:1/c:10C"]
    else:
        s_blob = _raw_payload(staged, SPACE_CAMERA_PATH, "staged")
        r_blob = _raw_payload(resaved, SPACE_CAMERA_PATH, "resaved")
        if len(s_blob) != len(r_blob):
            raise CanvasRefusal("editor-gate", "the space camera record changed length")
        mask = bytearray(len(s_blob))
        for off, length in ((_C105_PITCH_OFFSET, 4), (_C105_YAW_OFFSET, 4),
                            (_C105_DISTANCE_OFFSETS[0], 4), (_C105_DISTANCE_OFFSETS[1], 4),
                            (_C105_VIEW_OFFSET, 12)):
            mask[off:off + length] = b"\xff" * length
        for off, length in ((_C105_PITCH_OFFSET, 4), (_C105_YAW_OFFSET, 4),
                            (_C105_DISTANCE_OFFSETS[0], 4), (_C105_DISTANCE_OFFSETS[1], 4)):
            if s_blob[off:off + length] != r_blob[off:off + length]:
                changes["camera_sites"].append(f"c:1/c:105+{off}")
        # The view-state cell (0x27 at 258..270, pinned by C1-0 (c)) is
        # masked; every other byte that differs outside the camera cells is
        # recorded, and the target cell (offset 14..26) is asserted.
        if s_blob[_C105_TARGET_OFFSET:_C105_TARGET_OFFSET + 12] != \
                r_blob[_C105_TARGET_OFFSET:_C105_TARGET_OFFSET + 12]:
            raise CanvasRefusal("editor-gate", "the space camera target changed")
        for off in range(0, len(s_blob)):
            if mask[off] or _C105_TARGET_OFFSET <= off < _C105_TARGET_OFFSET + 12:
                continue
            if s_blob[off] != r_blob[off]:
                changes["masked_sites"].append(f"c:1/c:105+{off}")
        changes["masked_sites"] = sorted(set(changes["masked_sites"]))

    s_roster, s_order = _roster(staged, "staged")
    r_roster, r_order = _roster(resaved, "resaved")
    if set(s_roster) != set(r_roster):
        raise CanvasRefusal(
            "editor-gate", "the object id set changed in the editor resave")
    for objectid, (crc, pos, rot, _mirror_ok) in s_roster.items():
        r_crc, r_pos, r_rot, r_mirror_ok = r_roster[objectid]
        if crc != r_crc or pos != r_pos or rot != r_rot:
            raise CanvasRefusal(
                "editor-gate", f"object {objectid} type/position/rotation changed")
        if not r_mirror_ok:
            raise CanvasRefusal(
                "editor-gate", f"object {objectid}: m:0x12 mirror is not byte-equal to m:0x05")
    changes["list_reversed"] = bool(s_order) and s_order == list(reversed(r_order)) \
        and s_order != r_order
    s_lists = staged.find_all(OBJECT_LIST_PATH)
    r_lists = resaved.find_all(OBJECT_LIST_PATH)
    s_records = {oid: _slice(staged_bytes, rec) for oid, rec in zip(
        s_order, [c for c in s_lists[0].body.children if c.type_id == 0x44C])}
    r_records = {oid: _slice(resaved_bytes, rec) for oid, rec in zip(
        r_order, [c for c in r_lists[0].body.children if c.type_id == 0x44C])}
    changes["records_reencoded"] = sum(
        1 for oid in s_records if s_records[oid] != r_records[oid])
    s_table = [r for r in staged.roots if r.type_id == TEAM_ROOT]
    r_table = [r for r in resaved.roots if r.type_id == TEAM_ROOT]
    changes["c2_regenerated"] = bool(s_table or r_table) and (
        len(s_table) != len(r_table)
        or _slice(staged_bytes, s_table[0]) != _slice(resaved_bytes, r_table[0]))
    return changes
