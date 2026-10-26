"""Heightfield sculpt plan grammar, rasterization, and application.

This module validates world-space sculpt plans, rasterizes their regions, and
applies ordered set, raise, and lower operations to a height grid while
returning complete selection, change, clamp, and range accounting.
"""
from __future__ import annotations

import json
import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Sequence

from eaw_formats.ted_format import ChunkNode, RawBody, TedParseError, parse, parse_reusing
from eaw_formats.ted_populate import (
    PlanError,
    PopulateRefusal,
    kernel_gate as population_kernel_gate,
)
from eaw_formats.ted_terrain import (
    HEIGHT_SCALE,
    HeightGrid,
    TerrainRefusal,
    grid_to_world,
    height_grid_dims,
    read_height_grid,
    world_z_to_s16,
)


@dataclass(frozen=True)
class RectRegion:
    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass(frozen=True)
class CircleRegion:
    x: float
    y: float
    radius: float


Region = RectRegion | CircleRegion


@dataclass(frozen=True)
class Operation:
    op: str
    region: Region
    height: float


@dataclass(frozen=True)
class SculptPlan:
    operations: tuple[Operation, ...]


@dataclass(frozen=True)
class OperationResult:
    op: str
    region: Region
    height: float
    cells_selected: int
    cells_changed: int
    clamped: int


@dataclass(frozen=True)
class SculptResult:
    new_s16: tuple[int, ...]
    selected: frozenset[int]
    cells_selected: int
    cells_changed: int
    clamped_cells: int
    before_range: tuple[float, float]
    after_range: tuple[float, float]
    operations: tuple[OperationResult, ...]

    @property
    def height_world_range_before(self) -> tuple[float, float]:
        """Compatibility spelling for the pre-operation world-height range."""
        return self.before_range

    @property
    def height_world_range_after(self) -> tuple[float, float]:
        """Compatibility spelling for the post-operation world-height range."""
        return self.after_range


@dataclass(frozen=True)
class EditorChangeSummary:
    texture_index_changed: int
    light_changed: int
    texture_index_sha256: str
    light_sha256: str


_ROOT_KEYS = frozenset({"operations"})
_OPERATION_KEYS = frozenset({"op", "region", "height"})
_RECT_KEYS = frozenset({"shape", "x_min", "y_min", "x_max", "y_max"})
_CIRCLE_KEYS = frozenset({"shape", "x", "y", "radius"})
_OP_NAMES = frozenset({"set", "raise", "lower"})
_SHAPES = frozenset({"rect", "circle"})
_CELLS_PATH = (("c", 0x01), ("c", 0x101), ("c", 0x05))


def _invalid(message: str) -> PlanError:
    return PlanError("invalid-plan", message)


def _finite_number(value: object, where: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise _invalid(f"{where} must be a finite number")
    try:
        converted = float(value)
    except (OverflowError, ValueError):
        raise _invalid(f"{where} must be a finite number") from None
    if not math.isfinite(converted):
        raise _invalid(f"{where} must be a finite number")
    return converted


def _validate_region(region_doc: object, where: str) -> Region:
    if not isinstance(region_doc, dict):
        raise _invalid(f"{where}.region must be a JSON object")
    shape = region_doc.get("shape")
    if not isinstance(shape, str) or shape not in _SHAPES:
        raise _invalid(f"{where}.region.shape must be 'rect' or 'circle'")
    expected_keys = _RECT_KEYS if shape == "rect" else _CIRCLE_KEYS
    if set(region_doc) != expected_keys:
        raise _invalid(
            f"{where}.region with shape {shape!r} must contain exactly "
            f"the required keys")
    if shape == "rect":
        x_min = _finite_number(region_doc["x_min"], f"{where}.region.x_min")
        y_min = _finite_number(region_doc["y_min"], f"{where}.region.y_min")
        x_max = _finite_number(region_doc["x_max"], f"{where}.region.x_max")
        y_max = _finite_number(region_doc["y_max"], f"{where}.region.y_max")
        if x_min > x_max or y_min > y_max:
            raise _invalid(
                f"{where}.region rectangle requires x_min <= x_max and "
                "y_min <= y_max")
        return RectRegion(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)

    x = _finite_number(region_doc["x"], f"{where}.region.x")
    y = _finite_number(region_doc["y"], f"{where}.region.y")
    radius = _finite_number(region_doc["radius"], f"{where}.region.radius")
    if radius <= 0:
        raise _invalid(f"{where}.region.radius must be strictly positive")
    return CircleRegion(x=x, y=y, radius=radius)


def validate_operation(operation_doc: object, where: str) -> Operation:
    """Validate one sculpt operation document; *where* labels messages."""
    if not isinstance(operation_doc, dict):
        raise _invalid(f"{where} must be a JSON object")
    if set(operation_doc) != _OPERATION_KEYS:
        raise _invalid(f"{where} must contain exactly op, region, and height")
    op = operation_doc["op"]
    if not isinstance(op, str) or op not in _OP_NAMES:
        raise _invalid(f"{where}.op must be 'set', 'raise', or 'lower'")
    region = _validate_region(operation_doc["region"], where)
    height = _finite_number(operation_doc["height"], f"{where}.height")
    return Operation(op=op, region=region, height=height)


def validate_plan(doc: object) -> SculptPlan:
    """Validate a decoded sculpt-plan document and convert numbers to float64."""
    if not isinstance(doc, dict):
        raise _invalid("plan must be a JSON object")
    if set(doc) != _ROOT_KEYS:
        raise _invalid("plan must contain exactly the key 'operations'")
    operations_doc = doc["operations"]
    if not isinstance(operations_doc, list):
        raise _invalid("plan.operations must be a JSON array")
    if not operations_doc:
        raise _invalid("plan.operations must be non-empty")

    operations = [
        validate_operation(operation_doc, f"operations[{index}]")
        for index, operation_doc in enumerate(operations_doc)]
    return SculptPlan(operations=tuple(operations))


def rasterize_region(grid: HeightGrid, region: Region) -> frozenset[int]:
    """Return row-major samples whose world positions are in *region*."""
    selected = set()
    for iy in range(grid.height):
        for ix in range(grid.width):
            x, y = grid_to_world(grid, ix, iy)
            if isinstance(region, RectRegion):
                contains = (region.x_min <= x <= region.x_max
                            and region.y_min <= y <= region.y_max)
            else:
                contains = math.hypot(x - region.x, y - region.y) <= region.radius
            if contains:
                selected.add(iy * grid.width + ix)
    return frozenset(selected)


def apply_operations(grid: HeightGrid, plan: SculptPlan) -> SculptResult:
    """Apply *plan* in order and return the resulting height plane/accounting."""
    working = list(grid.s16_values)
    selected = set()
    final_clamped = {}
    operation_results = []

    for operation in plan.operations:
        selection = rasterize_region(grid, operation.region)
        selected.update(selection)
        operation_changed = 0
        operation_clamped = 0

        for index in selection:
            previous = working[index]
            if operation.op == "set":
                target_world_height = operation.height
            elif operation.op == "raise":
                target_world_height = previous * HEIGHT_SCALE + operation.height
            else:
                target_world_height = previous * HEIGHT_SCALE - operation.height
            target, clamped = world_z_to_s16(target_world_height)
            if target != previous:
                operation_changed += 1
            if clamped:
                operation_clamped += 1
            working[index] = target
            final_clamped[index] = clamped

        operation_results.append(OperationResult(
            op=operation.op,
            region=operation.region,
            height=operation.height,
            cells_selected=len(selection),
            cells_changed=operation_changed,
            clamped=operation_clamped,
        ))

    new_s16 = tuple(working)
    return SculptResult(
        new_s16=new_s16,
        selected=frozenset(selected),
        cells_selected=len(selected),
        cells_changed=sum(
            after != before for before, after in zip(grid.s16_values, new_s16)),
        clamped_cells=sum(final_clamped.values()),
        before_range=(min(grid.heights), max(grid.heights)),
        after_range=(min(new_s16) * HEIGHT_SCALE, max(new_s16) * HEIGHT_SCALE),
        operations=tuple(operation_results),
    )


def _path_label(path) -> str:
    return "/".join(f"{kind}:{ident:X}" for kind, ident in path)


@dataclass(frozen=True)
class Patch:
    """One chunk's masked element overwrites for ``differential_gate_multi``
    (slice 5 design section 5c). ``chunk_path=None`` means the heightfield
    cells chunk; ``expected`` is indexed in that chunk's own element order."""
    selected: frozenset
    expected: Sequence[int]
    byte_mask: int
    chunk_path: tuple | None = None


def differential_gate_multi(
        original_bytes: bytes, staged_bytes: bytes, patches: Sequence[Patch], *,
        original_tree=None) -> None:
    """Prove that staging changed only the masked bytes of each patch's
    selected elements, across every patched chunk, in ONE whole-file
    equality: the expected file is the original with every patch applied at
    its own chunk's payload offset (offsets and lengths come from the
    ORIGINAL parse; every writer replaces payloads in place at the same
    length, so a length change refuses rather than passes).
    ``original_tree`` is a parse of ``original_bytes`` the caller holds;
    it replaces that parse only while it still represents those bytes
    (``ted_format.parse_reusing``), so the proof is always of the bytes."""
    normalised = [(_CELLS_PATH if patch.chunk_path is None else tuple(patch.chunk_path), patch)
                  for patch in patches]
    seen = set()
    for path, _patch in normalised:
        if path in seen:
            raise PopulateRefusal("differential-gate", "duplicate chunk path in patch list")
        seen.add(path)

    original = None
    located = []
    for path, patch in normalised:
        label = "heightfield" if patch.chunk_path is None else f"chunk at {_path_label(path)}"
        try:
            if original is None:
                original = parse_reusing(original_bytes, original_tree)
            cells = original.find_all(path)
            if (len(cells) != 1 or not isinstance(cells[0], ChunkNode)
                    or not isinstance(cells[0].body, RawBody)):
                if patch.chunk_path is None:
                    raise TerrainRefusal(
                        "structure-ambiguous",
                        "expected exactly one raw heightfield chunk (c:101/c:5)")
                raise TerrainRefusal(
                    "structure-ambiguous",
                    f"expected exactly one raw chunk at {_path_label(path)}")
            located.append((cells[0].src_span.offset + 8,
                            len(cells[0].body.payload) // 4, patch))
        except (TedParseError, TerrainRefusal) as exc:
            raise PopulateRefusal(
                "differential-gate",
                f"could not validate original {label}: {exc}") from exc

    expected_file = bytearray(original_bytes)
    np = _numpy()
    for off, count, patch in located:
        if (np is None or not _wide(patch)
                or not _patch_numpy(np, expected_file, original_bytes, off, count, patch)):
            _patch_python(expected_file, original_bytes, off, patch)
    if bytes(expected_file) != staged_bytes:
        raise PopulateRefusal(
            "differential-gate",
            "staged bytes differ outside the selected masked sample bytes")


# Below this many selected elements the reference loop is the cheaper form
# (the vectorised one reads the whole ``expected`` sequence).
_NUMPY_PATCH_MIN = 8192


# The selection containers the vectorised form takes: re-iterable, with a
# len() that matches their iteration. Anything else (a one-shot iterator such
# as a numpy .flat, a custom sequence) stays on the reference loop.
_REPLAYABLE = (frozenset, set, list, tuple, range)


def _wide(patch):
    """Whether ``patch`` selects enough elements for the vectorised form."""
    if type(patch.selected) not in _REPLAYABLE:
        return False
    try:
        return len(patch.selected) >= _NUMPY_PATCH_MIN
    except (TypeError, OverflowError):
        return False


def _numpy():
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def _patch_python(expected_file, original_bytes, off, patch):
    """Write ``patch`` into ``expected_file``: each selected element's
    masked bytes from ``expected``, the rest from ``original_bytes``. The
    reference form (the CLI tools promise standard-library-only use)."""
    for index in patch.selected:
        start = off + 4 * index
        (original_u32,) = struct.unpack("<I", original_bytes[start:start + 4])
        value = ((original_u32 & ~patch.byte_mask & 0xFFFFFFFF)
                 | ((patch.expected[index] & 0xFFFFFFFF) & patch.byte_mask))
        expected_file[start:start + 4] = struct.pack("<I", value)


def _patch_numpy(np, expected_file, original_bytes, off, count, patch):
    """_patch_python for every selected element at once, when numpy
    imports. Takes only the inputs whose result it is proven to compute
    exactly as the reference does: a mask that is a plain int in
    [0, 0xFFFFFFFF], plain-int indices inside the chunk's ``count``
    elements, and ``expected`` a tuple or list of plain ints that fit in
    64 bits (``type(x) is int``: no bool, numpy scalar or array, whose
    arithmetic the reference may refuse or compute otherwise). Returns
    False, having written nothing, for anything else, which the reference
    then writes, with its own errors or its writes outside the chunk.
    test_ted_save_costs pins both forms against each other."""
    mask = patch.byte_mask
    if (type(mask) is not int or not 0 <= mask <= 0xFFFFFFFF
            or off + 4 * count > len(original_bytes)):
        return False
    selected, expected = patch.selected, patch.expected
    if type(expected) not in (tuple, list) or not all(type(value) is int for value in expected):
        return False
    if type(selected) not in _REPLAYABLE or not all(type(index) is int for index in selected):
        return False
    try:
        indices = np.fromiter(selected, dtype=np.int64, count=len(selected))
        values = np.array(expected, dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        return False
    if indices.min() < 0 or indices.max() >= min(count, len(values)):
        return False
    # The reference's ``value & 0xFFFFFFFF`` on a Python int that fits in
    # int64: two's complement for a negative one, the low 32 bits otherwise.
    picked = (values[indices] & np.int64(0xFFFFFFFF)).astype(np.uint32)
    keep, take = np.uint32(~mask & 0xFFFFFFFF), np.uint32(mask)
    original = np.frombuffer(original_bytes, dtype="<u4", count=count, offset=off)
    target = np.frombuffer(expected_file, dtype="<u4", count=count, offset=off)
    target[indices] = (original[indices] & keep) | (picked & take)
    return True


def differential_gate(
        original_bytes: bytes, staged_bytes: bytes, selected: frozenset[int],
        expected: Sequence[int], *, byte_mask: int = 0x0000FFFF,
        chunk_path=None, original_tree=None) -> None:
    """Prove that staging changed only the masked bytes of selected samples.

    Default mask = the low s16 (slice 1 height writes). Slice 2 passes
    ``byte_mask=0x00FF0000`` with ``expected[i] = layer_index << 16``.
    ``chunk_path=None`` means the heightfield chunk; slice 4 passes the
    passability path with ``byte_mask=0xFFFFFFFF`` (whole u32 elements).
    Since slice 5 this is the one-patch form of ``differential_gate_multi``
    (resolved as a module global, so a stub on the multi form intercepts
    every caller of this function too). ``original_tree`` is as there.
    """
    differential_gate_multi(
        original_bytes, staged_bytes,
        (Patch(selected, expected, byte_mask, chunk_path),),
        original_tree=original_tree)


def kernel_gate(original_bytes: bytes, staged_bytes: bytes, *,
                original_tree=None, staged_tree=None) -> None:
    """Run the population kernel gate after chaining parse failures locally.

    Each input is parsed once and that tree is what the population gate
    reads. ``original_tree`` / ``staged_tree`` are parses of those bytes
    the caller holds; each replaces its parse only while it still
    represents its bytes (``ted_format.parse_reusing``)."""
    try:
        original = parse_reusing(original_bytes, original_tree)
        staged = parse_reusing(staged_bytes, staged_tree)
    except (TedParseError, TerrainRefusal) as exc:
        raise PopulateRefusal(
            "kernel-gate", f"kernel input does not parse: {exc}") from exc
    population_kernel_gate(original, staged)


def registry_gate(original_bytes: bytes, staged_bytes: bytes, *,
                  original_tree=None, staged_tree=None) -> None:
    """Read both heightfields back and require matching dimensions.
    The tree keywords are the caller's parses, as for kernel_gate.

    ``height_grid_dims`` refuses exactly as ``read_height_grid`` does (its
    samples always decode once the dimensions and payload length pass), so
    neither grid's samples are decoded."""
    try:
        original_dims = height_grid_dims(parse_reusing(original_bytes, original_tree))
        staged_dims = height_grid_dims(parse_reusing(staged_bytes, staged_tree))
    except (TedParseError, TerrainRefusal) as exc:
        raise PopulateRefusal(
            "registry-gate", f"could not read staged heightfield: {exc}") from exc
    if original_dims != staged_dims:
        raise PopulateRefusal(
            "registry-gate", "staged heightfield dimensions changed")


def editor_survival_check(
        staged_bytes: bytes,
        editor_resaved_bytes: bytes) -> EditorChangeSummary:
    """Verify editor height survival and report high-byte change evidence."""
    try:
        staged = parse(staged_bytes)
        staged_grid = read_height_grid(staged)
        editor_resaved = parse(editor_resaved_bytes)
        editor_grid = read_height_grid(editor_resaved)
        staged_cells = staged.find_all(_CELLS_PATH)
        editor_cells = editor_resaved.find_all(_CELLS_PATH)
        if (len(staged_cells) != 1 or len(editor_cells) != 1
                or not isinstance(staged_cells[0].body, RawBody)
                or not isinstance(editor_cells[0].body, RawBody)):
            raise TerrainRefusal(
                "structure-ambiguous", "expected exactly one raw heightfield chunk")
        staged_payload = staged_cells[0].body.payload
        editor_payload = editor_cells[0].body.payload
    except (TedParseError, TerrainRefusal) as exc:
        raise PopulateRefusal(
            "editor-gate", f"could not read editor-resaved heightfield: {exc}") from exc

    if (staged_grid.width, staged_grid.height) != (
            editor_grid.width, editor_grid.height):
        raise PopulateRefusal("editor-gate", "editor changed heightfield dimensions")
    if staged_grid.s16_values != editor_grid.s16_values:
        raise PopulateRefusal("editor-gate", "editor changed height samples")

    staged_texture_index = staged_payload[2::4]
    staged_light = staged_payload[3::4]
    texture_index = editor_payload[2::4]
    light = editor_payload[3::4]
    return EditorChangeSummary(
        texture_index_changed=sum(
            before != after
            for before, after in zip(staged_texture_index, texture_index)),
        light_changed=sum(
            before != after for before, after in zip(staged_light, light)),
        texture_index_sha256=hashlib.sha256(texture_index).hexdigest(),
        light_sha256=hashlib.sha256(light).hexdigest(),
    )


def reject_constant(value: str) -> None:
    raise _invalid(f"JSON numeric constant {value!r} is not permitted")


def load_plan(path):
    """Read, decode, and validate a UTF-8 sculpt plan."""
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle, parse_constant=reject_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, PlanError) as exc:
        raise _invalid(f"could not load sculpt plan: {exc}") from exc
    return validate_plan(doc)
