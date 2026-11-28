"""Pure placement geometry from the proven Petroglyph editor build."""
from dataclasses import dataclass
import math
import struct
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .gamedata import GameData
    from .templates import XmlCatalogue

MODEL_CENTRE_RATIO = 0.5
LAND_OBSTACLE_BEHAVIOR = "LAND_OBSTACLE"
# Sub-mesh effects that draw a shadow volume (MeshShadowVolume, RSkinShadowVolume), never a surface a unit could meet.
SHADOW_VOLUME_SHADER_TOKEN = "SHADOWVOLUME"
DEGENERATE_TRIANGLE_AREA_SQUARE_WORLD = 1e-9
# Points on a shared triangle edge count as covered by both triangles.
BARYCENTRIC_TOLERANCE = 1e-6
# Point x triangle elements measured at once by measure_highest_surfaces (about 8 MB per float64 array).
SURFACE_CHUNK_ELEMENTS = 1_000_000


class Unresolved:
    """The footprint of a type that failed to resolve (its definition chain,
    its proxy, its sizes or its model could not be read): unknown, unlike
    None, the known absence of one. ``type_name`` and ``reason`` name the
    failure (either may be empty). It is never a footprint: asking whether
    it is one (``if dims:``) raises TypeError, so no consumer can take it as
    empty. Edits read footprints through MapDocument.known_footprint, which
    refuses it; only the analysis layers read it raw (is_unresolved)."""
    __slots__ = ("type_name", "reason")

    def __init__(self, type_name=None, reason=""):
        self.type_name, self.reason = type_name, reason

    def __bool__(self):
        raise TypeError(f"{self!r} is not a footprint: read it through MapDocument.known_footprint "
                        "(edits) or test it with is_unresolved (analysis layers)")

    def __repr__(self):
        return f"Unresolved({self.type_name!r}, {self.reason!r})"


UNRESOLVED = Unresolved()      # a failure with nothing more to say


def is_unresolved(footprint):
    return isinstance(footprint, Unresolved)


def facing_angle(press, cursor):
    dx, dy = cursor[0] - press[0], cursor[1] - press[1]
    distance = math.hypot(dx, dy)
    if not distance:
        return 0.0
    theta = math.acos(max(-1., min(1., dx / distance))) * 57.2957763671875
    if dy < -0.0:
        theta = 360. - theta
    return theta - 90. if theta >= 90. else theta + 270.


def line_positions(press, cursor, step):
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Line step must be positive and finite")
    dx, dy = cursor[0] - press[0], cursor[1] - press[1]
    distance = math.hypot(dx, dy)
    count = math.ceil(distance / step) if distance >= step else 1
    if not distance:
        return [tuple(press[:2])]
    return [(press[0] + k * step * dx / distance,
             press[1] + k * step * dy / distance) for k in range(count)]


def _alo_bounds(data):
    """Read validated mesh x/y bounds from nested ALO chunks: a list, empty
    for a model without mesh bounds; ValueError for a malformed model."""
    bounds = []
    def walk(start, end):
        while start < end:
            if end - start < 8:
                raise ValueError("Truncated ALO chunk")
            tag, size = struct.unpack_from('<II', data, start)
            nested = size & 0x80000000
            size &= 0x7fffffff
            body, stop = start + 8, start + 8 + size
            if stop > end:
                raise ValueError("Truncated ALO body")
            if nested:
                walk(body, stop)
            elif tag == 0x402:
                if size < 28:
                    raise ValueError("Truncated mesh bounds")
                _, xmin, ymin, zmin, xmax, ymax, zmax = struct.unpack_from('<I6f', data, body)
                if not all(math.isfinite(v) for v in (xmin, ymin, zmin, xmax, ymax, zmax)) or any(
                        lo > hi for lo, hi in ((xmin, xmax), (ymin, ymax), (zmin, zmax))):
                    raise ValueError("Invalid mesh bounds")
                bounds.append((xmin, ymin, xmax, ymax))
            start = stop
    try:
        walk(0, len(data))
    except (struct.error, RecursionError) as error:
        raise ValueError(f"Malformed ALO: {error}") from error
    return bounds


def alo_x_extent(data):
    try:
        bounds = _alo_bounds(data)
    except ValueError:
        return None
    return max(b[2] for b in bounds) - min(b[0] for b in bounds) if bounds else None


def alo_obstacle_footprint(data, scale=1.):
    """Fallback dimensions from the union's maximum x/y, with swapped axes:
    None for a model without mesh bounds, UNRESOLVED for a malformed one."""
    try:
        bounds = _alo_bounds(data)
    except ValueError as exc:
        return Unresolved(reason=str(exc))
    if not bounds:
        return None
    mx = abs(max(b[2] for b in bounds)) * scale
    my = abs(max(b[3] for b in bounds)) * scale
    return 2 * my, 2 * mx, -my, -mx


def _footprint_chain(synth, catalogue, names, type_crc):
    """The type chain a LAND_OBSTACLE type's footprint reads, else None:
    its Obstacle_Proxy_Type's when it has one. DECOMPILED FUN_1402e28a0
    (pass52): the sizes, Fine_Tune_Occupied_Passability and the ray-tested
    model all come from type +0xdb8 when set (OBSERVED trace_c_passwire:
    E_Ground_Turbolaser_Tower occupies its build pad's cells). KeyError or
    ValueError when the type's or its proxy's variant chain cannot be
    resolved (a missing base, a cycle) or the proxy is not defined."""
    chain = synth._type_chain(catalogue.definitions, names[type_crc])
    if LAND_OBSTACLE_BEHAVIOR not in _read_behaviors(synth, chain):
        return None
    proxy = synth._nearest(chain, "OBSTACLE_PROXY_TYPE")
    if proxy is not None and (proxy.text or "").strip():
        chain = synth._type_chain(catalogue.definitions, proxy.text.strip())
    return chain


def _read_behaviors(synth: Any, chain: Any) -> set[str]:
    behaviors: set[str] = set()
    for tag in ("BEHAVIOR", "LANDBEHAVIOR"):
        node: Any = synth._nearest(chain, tag)
        if node is not None:
            behaviors.update(synth._tokens(node.text))
    return behaviors


def is_land_obstacle(catalogue: "XmlCatalogue", type_name: str) -> bool:
    """Whether the type's own behaviors make it a LAND_OBSTACLE, whose footprint blocks ground units.
    KeyError or ValueError when its variant chain cannot be resolved."""
    from . import kernel
    synth: Any = kernel.import_kernel_module("ted_object_synth")
    return LAND_OBSTACLE_BEHAVIOR in _read_behaviors(synth, synth._type_chain(catalogue.definitions, type_name))


def _model_name(synth: Any, chain: Any, *, kind: str = "land") -> str:
    tag: str = "SPACE_MODEL_NAME" if kind == "space" else "LAND_MODEL_NAME"
    node: Any = synth._nearest(chain, tag)
    name = node.text.strip() if node is not None and node.text else ""
    if name and not name.lower().endswith(".alo"):
        name += ".alo"
    return name


def occupancy(game_data, catalogue, names, type_crc):
    """(dims, triangles) of the editor's runtime occupancy for a
    LAND_OBSTACLE type, else None. DECOMPILED FUN_1402e28a0 (pass52), on the
    footprint type (_footprint_chain):

    - dims (width, height, x offset, y offset): Obstacle_Width and the
      other sizes when set, else from the model's collision box
      (FUN_14026b9c0 to FUN_14026bb00: 2|half y|, 2|half x|, -|half y|,
      -|half x| times Scale_Factor; a model without collision meshes has
      the unit box);
    - triangles: with Fine_Tune_Occupied_Passability (default true) the
      collision triangles ((N, 3, 3), model space times Scale_Factor) whose
      vertical rays (z -1000 to 1000) keep a sample (FUN_1400c1e20 tests
      the sub-objects with the collision flag, +0x30 bit 7; none keeps no
      sample); None when every sample counts. THEORY: a sub-object's ray
      test is its collision triangles.
    """
    from . import kernel
    from .alo import AloError, collision_box, parse_alo
    try:
        synth = kernel.import_kernel_module("ted_object_synth")
        chain = _footprint_chain(synth, catalogue, names, type_crc)
        if chain is None:
            return None

        def number(tag, default=0.):
            node = synth._nearest(chain, tag)
            return float(node.text.strip()) if node is not None and (node.text or "").strip() else default
        scale = number("SCALE_FACTOR", 1.)
        dims = tuple(number(tag) for tag in ("OBSTACLE_WIDTH", "OBSTACLE_HEIGHT",
                                            "OBSTACLE_X_OFFSET", "OBSTACLE_Y_OFFSET"))
        node = synth._nearest(chain, "FINE_TUNE_OCCUPIED_PASSABILITY")
        fine = node is None or (node.text or "").strip().lower() not in ("no", "false", "0")
        name = _model_name(synth, chain)
        model = parse_alo(game_data.read("DATA/ART/MODELS/" + name)) if name else None
    except (OSError, ValueError, KeyError, AloError):
        return None
    if dims[0] == 0 or dims[1] == 0:
        box = collision_box(model) if model is not None else None
        half = np.ones(3) if box is None else (np.asarray(box[1]) - np.asarray(box[0])) / 2
        hx, hy = abs(float(half[0])) * scale, abs(float(half[1])) * scale
        dims = (2 * hy, 2 * hx, -hy, -hx)
    if not all(math.isfinite(v) for v in dims):
        return None
    if not fine:
        return dims, None
    if model is None:
        return dims, np.zeros((0, 3, 3))
    triangles = []
    for index, mesh in enumerate(model.meshes):
        if not mesh.collision:
            continue
        bone = model.mesh_transform(index)
        for sub in mesh.submeshes:
            p = np.c_[sub.vertices["position"].astype(np.float64), np.ones(len(sub.vertices))] @ bone
            triangles.append(p[np.asarray(sub.indices, dtype=np.int64).reshape(-1, 3), :3])
    if not triangles:
        return dims, np.zeros((0, 3, 3))
    return dims, np.concatenate(triangles) * scale


@dataclass(frozen=True)
class ModelExtent:
    size_x_world: float
    size_y_world: float
    centre_x_world: float
    centre_y_world: float
    top_world: float
    size_z_world: float


def _read_scaled_model(
    game_data: "GameData", catalogue: "XmlCatalogue", type_name: str, *, kind: str = "land",
) -> tuple[str, Any, float]:
    """The type's visual model file name, parsed model and Scale_Factor. ValueError, KeyError, OSError, AloError or
    MegError when any of them cannot be read."""
    from . import kernel
    from .alo import parse_alo

    synth: Any = kernel.import_kernel_module("ted_object_synth")
    chain: Any = synth._type_chain(catalogue.definitions, type_name)
    name: str = _model_name(synth, chain, kind=kind)
    if not name:
        raise ValueError(f"{kind.upper()}_MODEL_NAME is absent")
    scale_node: Any = synth._nearest(chain, "SCALE_FACTOR")
    scale: float = float(scale_node.text.strip()) if scale_node is not None else 1.0
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("SCALE_FACTOR must be finite and positive")
    return name, parse_alo(game_data.read("DATA/ART/MODELS/" + name)), scale


def measure_model_extent(
    game_data: "GameData", catalogue: "XmlCatalogue", type_name: str, *, kind: str = "land",
) -> ModelExtent:
    """Visual bounds relative to the pivot, independent of obstacle behavior or proxy."""
    from . import kernel
    from .alo import AloError, model_box

    meg: Any = kernel.import_kernel_module("meg_format")
    try:
        name: str
        model: Any
        scale: float
        name, model, scale = _read_scaled_model(game_data, catalogue, type_name, kind=kind)
        box: tuple[np.ndarray, np.ndarray] | None = model_box(model)
        if box is None:
            raise ValueError(f"{name}: model bounds are absent")
        low: np.ndarray = np.asarray(box[0], dtype=np.float64) * scale
        high: np.ndarray = np.asarray(box[1], dtype=np.float64) * scale
        size: np.ndarray = high - low
        has_invalid_bounds: bool = not np.all(np.isfinite((low, high))) or np.any(size[:2] <= 0) or size[2] < 0
        if has_invalid_bounds:
            raise ValueError(f"{name}: model bounds must be finite with positive horizontal extents")
        centre: np.ndarray = (low + high) * MODEL_CENTRE_RATIO
        return ModelExtent(float(size[0]), float(size[1]), float(centre[0]), float(centre[1]), float(high[2]), float(size[2]))
    except (OSError, ValueError, KeyError, AloError, meg.MegError) as exc:
        raise ValueError(f"{type_name}: cannot measure visual model ({exc})") from exc


def _read_drawn_triangles(model: Any, scale: float) -> np.ndarray:
    """(n, 3, 3) pivot-relative world corners of every triangle a static render draws, shadow volumes excluded."""
    from .alo import static_meshes

    triangles: list[np.ndarray] = []
    for index in static_meshes(model):
        transform: np.ndarray = model.mesh_transform(index)
        for submesh in model.meshes[index].submeshes:
            if SHADOW_VOLUME_SHADER_TOKEN in submesh.shader.upper():
                continue
            corners: np.ndarray = np.c_[submesh.vertices["position"].astype(np.float64),
                                        np.ones(len(submesh.vertices))] @ transform
            triangles.append(corners[np.asarray(submesh.indices, dtype=np.int64).reshape(-1, 3), :3])
    return np.concatenate(triangles) * scale if triangles else np.zeros((0, 3, 3))


def measure_highest_surfaces(triangles: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    """The highest of ``triangles`` (n, 3, 3) straight above or below each (x, y) of ``points_world``, NaN where none
    covers it. Points are measured in chunks so a large model over many points stays within memory."""
    first: np.ndarray = triangles[:, 0]
    edge_a: np.ndarray = triangles[:, 1, :2] - first[:, :2]
    edge_b: np.ndarray = triangles[:, 2, :2] - first[:, :2]
    determinant: np.ndarray = edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
    # Triangles seen edge-on from above (walls) cover no area to stand on.
    has_area: np.ndarray = np.abs(determinant) > DEGENERATE_TRIANGLE_AREA_SQUARE_WORLD
    safe_determinant: np.ndarray = np.where(has_area, determinant, 1.0)
    rise_a: np.ndarray = triangles[:, 1, 2] - first[:, 2]
    rise_b: np.ndarray = triangles[:, 2, 2] - first[:, 2]
    points: np.ndarray = np.asarray(points_world, dtype=np.float64).reshape(-1, 2)
    heights: np.ndarray = np.full(len(points), math.nan)
    chunk: int = max(1, SURFACE_CHUNK_ELEMENTS // max(1, len(triangles)))
    for start in range(0, len(points), chunk):
        offset: np.ndarray = points[start:start + chunk, None, :] - first[None, :, :2]
        weight_a: np.ndarray = (offset[..., 0] * edge_b[:, 1] - offset[..., 1] * edge_b[:, 0]) / safe_determinant
        weight_b: np.ndarray = (edge_a[:, 0] * offset[..., 1] - edge_a[:, 1] * offset[..., 0]) / safe_determinant
        is_covering: np.ndarray = (has_area & (weight_a >= -BARYCENTRIC_TOLERANCE)
                                   & (weight_b >= -BARYCENTRIC_TOLERANCE)
                                   & (weight_a + weight_b <= 1 + BARYCENTRIC_TOLERANCE))
        surface: np.ndarray = np.where(is_covering, first[:, 2] + weight_a * rise_a + weight_b * rise_b, -np.inf)
        highest: np.ndarray = surface.max(axis=1, initial=-np.inf)
        heights[start:start + chunk] = np.where(np.isfinite(highest), highest, math.nan)
    return heights


def read_drawn_triangles(game_data: "GameData", catalogue: "XmlCatalogue", type_name: str) -> np.ndarray:
    """(n, 3, 3) pivot-relative world corners of every triangle the type's visual model draws, Scale_Factor applied.
    ValueError when the model cannot be read."""
    from . import kernel
    from .alo import AloError

    meg: Any = kernel.import_kernel_module("meg_format")
    try:
        model: Any
        scale: float
        _, model, scale = _read_scaled_model(game_data, catalogue, type_name)
    except (OSError, ValueError, KeyError, AloError, meg.MegError) as exc:
        raise ValueError(f"{type_name}: cannot read visual model ({exc})") from exc
    return _read_drawn_triangles(model, scale)


def measure_top_surface(game_data: "GameData", catalogue: "XmlCatalogue", type_name: str,
                        points_world: np.ndarray) -> np.ndarray:
    """Height of the highest drawn triangle over each pivot-relative (x, y) point of the type's visual model, in world
    units, NaN where none covers it: the surface a unit standing on the model would meet (a bridge deck's walk
    height). ValueError when the model cannot be read."""
    return measure_highest_surfaces(read_drawn_triangles(game_data, catalogue, type_name), points_world)


def obstacle_footprint(game_data, catalogue, names, type_crc):
    """(width, height, x offset, y offset) of a LAND_OBSTACLE type from the
    game XML (``names``: CRC -> type name of ``catalogue``), with the ALO
    fallback when the XML sizes are zero.

    None (known: no footprint) only for a type ``catalogue`` does not define,
    a type that is not a LAND_OBSTACLE, and an obstacle whose sizes are zero
    with no model or a model without mesh bounds. Any failure while resolving
    a defined type is an Unresolved: its or its proxy's variant chain (a
    missing base, a cycle, an undefined proxy), sizes that are not finite
    numbers (checked before the model fallback), or the model's read or
    parse."""
    from . import kernel
    meg = kernel.import_kernel_module("meg_format")
    synth = kernel.import_kernel_module("ted_object_synth")
    type_name = names.get(type_crc)
    if type_name is None or type_name.upper() not in catalogue.definitions:
        return None         # not a type of this catalogue: the game has no such obstacle
    try:
        chain = _footprint_chain(synth, catalogue, names, type_crc)
    except (KeyError, ValueError) as exc:
        return Unresolved(type_name, f"its type chain cannot be resolved ({exc})")
    if chain is None:
        return None
    try:
        def number(tag, default=0.):
            node = synth._nearest(chain, tag)
            return float(node.text.strip()) if node is not None else default
        dims = tuple(number(tag) for tag in ("OBSTACLE_WIDTH", "OBSTACLE_HEIGHT",
                                            "OBSTACLE_X_OFFSET", "OBSTACLE_Y_OFFSET"))
        if not all(math.isfinite(v) for v in dims):
            return Unresolved(type_name, f"its obstacle sizes are not finite {dims}")
        if dims[0] == 0 or dims[1] == 0:
            node = synth._nearest(chain, "LAND_MODEL_NAME")
            name = node.text.strip() if node is not None else ""
            dims = None
            if name:
                if not name.lower().endswith(".alo"):
                    name += ".alo"
                dims = alo_obstacle_footprint(game_data.read("DATA/ART/MODELS/" + name),
                                              number("SCALE_FACTOR", 1.))
                if is_unresolved(dims):
                    return Unresolved(type_name, f"{name}: {dims.reason}")
        if dims is not None and not all(math.isfinite(v) for v in dims):
            return Unresolved(type_name, f"its model's bounds are not finite {dims}")
        return dims
    except (OSError, ValueError, KeyError, meg.MegError) as exc:
        reason = f"{exc} not found" if isinstance(exc, FileNotFoundError) else str(exc) or type(exc).__name__
        return Unresolved(type_name, reason)


# DECOMPILED (pass52): the CellPassabilityType names and bits the type tags
# OverridePassability / SecondaryOccupationPassability take (the enum's
# registration beside 0x140c3fca0).
CELL_PASSABILITY = {"clear": 0x1, "steep": 0x2, "rebelwall": 0x8, "empirewall": 0x10, "water": 0x20,
                    "shield": 0x40, "infantryonly": 0x80, "impassable": 0x100}
CELL_SIZE = 20.


def shield_occupation(catalogue, names, type_crc):
    """(Base_Shield_Radius, SecondaryOccupationPassability bits) of a raised
    base shield type, else None. DECOMPILED FUN_140455460: a BASE_SHIELD
    type whose shield is up (Base_Shield_Always_Off false) adds itself as a
    secondary occupant of the ring of cells at its radius (FUN_140454e80);
    a cell's runtime flags OR every secondary occupant's type +0x1694
    (SecondaryOccupationPassability, FUN_14038c380). THEORY: the tag reads 0
    when absent (the small shields have none and draw no ring)."""
    from . import kernel
    try:
        synth = kernel.import_kernel_module("ted_object_synth")
        chain = synth._type_chain(catalogue.definitions, names[type_crc])
    except (KeyError, ValueError, OSError):
        return None

    def text(tag):
        node = synth._nearest(chain, tag)
        return (node.text or "").strip() if node is not None else ""
    behaviors = set()
    for tag in ("BEHAVIOR", "LANDBEHAVIOR"):
        node = synth._nearest(chain, tag)
        if node is not None:
            behaviors.update(synth._tokens(node.text or ""))
    if "BASE_SHIELD" not in behaviors or text("BASE_SHIELD_ALWAYS_OFF").lower() in ("yes", "true", "1"):
        return None
    try:
        radius = float(text("BASE_SHIELD_RADIUS") or 0.)
    except ValueError:
        return None
    bits = 0
    for name in text("SECONDARYOCCUPATIONPASSABILITY").replace("|", " ").replace(",", " ").split():
        bits |= CELL_PASSABILITY.get(name.lower(), 0)
    return (radius, bits) if math.isfinite(radius) and radius > 0 else None


def shield_ring_cells(x, y, radius):
    """The cells (x, y) FUN_140454e80 marks for a shield of ``radius`` at
    (x, y): a midpoint circle of R = int(radius / 20 + 0.5) cells about the
    object's cell (FUN_140454850 keeps each row's leftmost and rightmost
    point), each row filled from its ends inward to one short of the
    neighbouring rows' ends so that the ring is connected; the first and
    last rows are filled whole. The caller clips to the grid."""
    if not all(math.isfinite(v) for v in (x, y, radius)):
        return set()
    r = int(radius / CELL_SIZE + 0.5)
    rows = [[1 << 30, -(1 << 30)] for _ in range(2 * r + 1)]

    def plot(px, py):
        for col, row in ((r + px, r + py), (r + py, r + px), (r + py, r - px), (r + px, r - py),
                         (r - px, r - py), (r - py, r - px), (r - py, r + px), (r - px, r + py)):
            if 0 <= row < len(rows):
                rows[row][0] = min(rows[row][0], col)
                rows[row][1] = max(rows[row][1], col)
    # The editor's midpoint loop, step for step (y steps on the decision
    # value before its update).
    d, px, py, outer, inner = 1 - r, 0, r, 5 - 2 * r, 3
    plot(0, r)
    while r > 0:
        if d >= 0:
            py -= 1
        px += 1
        plot(px, py)
        step = outer if d >= 0 else inner
        outer += 4 if d >= 0 else 2
        d += step
        inner += 2
        if not px < py:
            break
    cx = int((x + CELL_SIZE / 2) / CELL_SIZE) - r
    cy = int((y + CELL_SIZE / 2) / CELL_SIZE) - r
    cells = set()
    last = len(rows) - 1
    for n, (low, high) in enumerate(rows):
        if low > high:
            continue
        spans = [(low, high)]
        if 0 < n < last:
            left = low
            for neighbour in (rows[n - 1][0], rows[n + 1][0]):
                if low < neighbour:
                    left = max(left, neighbour - 1)
            right = high
            for neighbour in (rows[n - 1][1], rows[n + 1][1]):
                if neighbour < high:
                    right = min(right, neighbour + 1)
            spans = [(low, left), (right, high)]
        for a, b in spans:
            cells.update((cx + c, cy + n) for c in range(a, b + 1))
    return cells


def document_shield_cells(document, root, mods=()):
    """{cell: bits} of the document's raised base shields resolved from the
    game at ``root`` (verifiers and the capture tool)."""
    from . import kernel
    from .ui.background import build_xml_catalogue
    catalogue = build_xml_catalogue(root, mods=list(mods))
    crc = kernel.import_kernel_module("crc").eaw_crc32
    names = {crc(name): name for name in catalogue.definitions}
    document.shield_occupation = lambda type_crc: shield_occupation(catalogue, names, type_crc)
    return document.shield_cells()


def document_obstacle_cells(document, root, mods=(), refined=True):
    """The document's object-occupied cells with the footprints resolved from
    the game at ``root`` as the editor window resolves them (no Qt app):
    the runtime occupancy (Document.occupied_cells), or with ``refined``
    false every footprint sample (Document.obstacle_cells)."""
    from . import kernel
    from .gamedata import GameData
    from .ui.background import build_xml_catalogue
    catalogue = build_xml_catalogue(root, mods=list(mods))
    data = GameData(root, mods=list(mods)) if mods else GameData(root)
    crc = kernel.import_kernel_module("crc").eaw_crc32
    names = {crc(name): name for name in catalogue.definitions}
    cache, meshes = {}, {}

    def footprint(type_crc):
        if type_crc not in cache:
            cache[type_crc] = obstacle_footprint(data, catalogue, names, type_crc)
        return cache[type_crc]

    def runtime(type_crc):
        if type_crc not in meshes:
            meshes[type_crc] = occupancy(data, catalogue, names, type_crc)
        return meshes[type_crc]
    document.obstacle_footprint = footprint
    if not refined:
        # A read-only query: the footprint states, never the edits' refusing
        # known_footprint; a failed one is an error naming it, not empty.
        cells, unknown = set(), []
        for obj in document.objects if document.kind == "land" else ():
            state = footprint(obj.type_crc) if obj.type_crc is not None else None
            if is_unresolved(state):
                unknown.append(state.type_name or f"type {int(obj.type_crc):#010x}")
            elif state:
                cells.update(footprint_cells(*obj.position[:2], obj.rotation[2], *state))
        if unknown:
            raise ValueError(f"obstacle footprints could not be read: {', '.join(sorted(set(unknown)))}")
        return cells
    document.occupancy = runtime
    return document.occupied_cells()


def world_cell(x, y):
    # int matches C truncation toward zero, including negative coordinates.
    return int((x + 10.) / 20.), int((y + 10.) / 20.)


def footprint_cells(x, y, heading_degrees, w, h, xo, yo, triangles=None):
    """Sample an unscaled obstacle rectangle every ten world units.

    ``triangles`` (occupied_triangles: the footprint model's collision
    triangles placed in the world, (N, 3, 2) x/y) keeps only the samples a
    vertical ray through them hits (Fine_Tune_Occupied_Passability,
    DECOMPILED FUN_1402e28a0; an empty array keeps none). Without it every
    sample counts (the superset the 2D placement blocking uses)."""
    if not all(math.isfinite(v) for v in (x, y, heading_degrees, w, h, xo, yo)):
        return set()
    angle = math.radians(heading_degrees)
    c, s = math.cos(angle), math.sin(angle)
    samples = [(x + c * lx - s * ly, y + s * lx + c * ly)
               for u in range(max(0, math.ceil(w / 10.)))
               for v in range(max(0, math.ceil(h / 10.)))
               for lx, ly in [(u * 10. + xo, v * 10. + yo)]]
    if triangles is not None:
        hits = vertical_hits(np.asarray(samples, dtype=np.float64).reshape(-1, 2), triangles)
        samples = [p for p, hit in zip(samples, hits) if hit]
    return {world_cell(px, py) for px, py in samples}


def vertical_hits(points, triangles):
    """Per (x, y) point: whether a vertical line through it crosses any of
    the (N, 3, 2) projected triangles (edges inclusive; edge-on triangles
    never)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    tris = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 2)
    if not len(points) or not len(tris):
        return np.zeros(len(points), dtype=bool)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    keep = np.abs(area) > 1e-9
    a, b, c, area = a[keep], b[keep], c[keep], area[keep]
    out = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), 256):
        p = points[start:start + 256, None, :]

        def edge(u, v):
            return (v[:, 0] - u[:, 0]) * (p[..., 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (p[..., 0] - u[:, 0])
        sign = np.sign(area)
        inside = (edge(a, b) * sign >= 0) & (edge(b, c) * sign >= 0) & (edge(c, a) * sign >= 0)
        out[start:start + 256] = inside.any(axis=1)
    return out


def occupied_triangles(local, position, rotation):
    """The footprint model's collision triangles ((N, 3, 3) model space,
    scaled; occupancy_mesh) placed by the object's rotation at its
    position, as (N, 3, 2) x/y for vertical_hits. The engine casts its rays
    through the placed model (FUN_1402e28a0: the object's own model, or the
    Obstacle_Proxy_Type's model under the object's rotation)."""
    from .d3d.objects import object_matrix
    local = np.asarray(local, dtype=np.float64).reshape(-1, 3)
    m = object_matrix(position, rotation, 1.)
    world = local @ m[:3, :3] + m[3, :3]
    return world[:, :2].reshape(-1, 3, 2)


def resolve_move_positions(objects, positions, *, kind, land_extent, height_at,
                           keep_z=False, cell_snap=False, passability=None,
                           blocked=frozenset(), bounds=None, footprints=None,
                           clamp_space=False):
    """Resolve a move from retained geometry, without document or kernel reads.

    Iterate in the intent's order: each snapped member occupies cells before
    resolving the next. Return the binary32 positions the object writer stores.
    """
    blocked = set(blocked)
    footprints = footprints or {}
    result = {}
    for oid, coordinates in positions.items():
        obj = objects[oid]
        x, y = coordinates[:2]
        z = coordinates[2] if len(coordinates) == 3 else obj.position[2]
        snapped = cell_snap and kind == "land" and not obj.has_team_entry
        if snapped:
            x, y = snap_position(x, y, passability, blocked, bounds)
        if kind == "land":
            x = max(0., min(float(x), land_extent[0]))
            y = max(0., min(float(y), land_extent[1]))
            if snapped or not keep_z:
                z = height_at(x, y)
        elif kind == "space" and clamp_space and bounds is not None:
            # Only the 2D surface opts into per-member space edge clamping.
            lo, hi = bounds
            x = max(lo[0], min(float(x), hi[0]))
            y = max(lo[1], min(float(y), hi[1]))
        position = tuple(float(np.float32(v)) for v in (x, y, z))
        result[oid] = position
        dims = footprints.get(obj.type_crc)
        if cell_snap and dims:
            blocked.update(footprint_cells(*position[:2], obj.rotation[2], *dims))
    return result


def resolve_placement_positions(positions, *, position_at, kind, passability=None,
                                blocked=None, bounds=None, footprint=None,
                                heading=0., headings=None, cell_snap=False, cell_snaps=None):
    """Ordered placement geometry shared by commit and cached scatter previews.

    Extend the caller's occupancy so later ticks see every earlier point,
    including unsnapped points when snap is enabled partway through a hold.
    position_at supplies either commit validation or a cached terrain sampler.
    """
    blocked = set() if blocked is None else blocked
    result = []
    for n, (x, y) in enumerate(positions):
        snap = cell_snap if cell_snaps is None else cell_snaps[n]
        if snap and kind == "land":
            x, y = snap_position(x, y, passability, blocked, bounds)
        position = position_at(x, y)
        result.append(position)
        if kind == "land" and footprint:
            angle = heading if headings is None else float(np.float32(headings[n]))
            occupied = position if headings is None else tuple(float(np.float32(v)) for v in position)
            blocked.update(footprint_cells(*occupied[:2], angle, *footprint))
    return result


def cell_free(ix, iy, passability, blocked=frozenset(), bounds=None):
    """Cell Snap's free-cell test: inside the grid and the playable bounds,
    not blocked, and Clear (1) or unset (0)."""
    height, width = passability.shape
    if not (0 <= ix < width and 0 <= iy < height) or (ix, iy) in blocked:
        return False
    if bounds is not None:
        lo, hi = bounds
        if not (lo[0] < 20 * ix < hi[0] and lo[1] < 20 * iy < hi[1]):
            return False
    code = int(passability[iy, ix])
    return (code & 1) == code


def snap_position(x, y, passability, blocked=frozenset(), bounds=None):
    if passability is None:
        return x, y
    cx, cy = world_cell(x, y)
    def free(ix, iy):
        return cell_free(ix, iy, passability, blocked, bounds)
    if free(cx, cy):
        return cx * 20., cy * 20.
    for r in range(10):
        for ix in range(cx - r, cx + r):
            for iy in (cy - r, cy + r):
                if free(ix, iy):
                    return ix * 20., iy * 20.
        for iy in range(cy - r + 1, cy + r - 1):
            for ix in (cx - r, cx + r):
                if free(ix, iy):
                    return ix * 20., iy * 20.
    return x, y
