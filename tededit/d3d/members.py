"""Company members: the editor spawns each ``Company_Units`` entry of a placed
company as an object around it (pass45 §4 OBSERVED, pass54 §1 DECOMPILED
``FUN_140069f20`` / ``FUN_14022ec40``).

The search: candidates on rings of radius ``k * step`` (``step`` = 1.2 x the
larger of the member's collision-box width and depth, model units) at 22.5
degree steps from 0, the centre first; a candidate is rejected when its cell is
not Clear or when the member's box at the candidate (raw model box, neither
turned nor scaled) overlaps on x and y the world box of an eligible object
(placed objects and members spawned earlier, through their placement matrix:
rotation, ``Scale_Factor`` and the engine's Rz(90) offset of ``object_matrix``).
The member takes the company's heading and owner, the terrain height, its
type's ``Scale_Factor`` and an idle frame of its own (plan Decision 5).
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ..model import ObjectInfo
    from .objects import ObjectAssets, ObjectType

STEP_FACTOR = 1.2          # DAT_140c1d768
ANGLE_STEP = 22.5          # DAT_140c1d76c, degrees
SEARCH_LIMIT = 2500.       # DAT_140bd3b1c, the editor's radius limit
IDLE_SUFFIX = "_IDLE_00.ALA"


@dataclass(frozen=True)
class MemberInstance:
    """One spawned member of a company."""
    company_objectid: int
    type_name: str
    model_file: str      # upper-case model key, as ObjectType.model resolves
    animation: str       # upper-case idle animation file name (ALA)
    position: tuple      # (x, y, z) world
    heading: float       # degrees, the company's
    scale: float         # the member type's Scale_Factor
    frame: int           # idle frame, never advances
    owner: int
    index: int = 0       # the member's place among its company's spawned members


def formation_step(box: tuple[np.ndarray | tuple[float, float, float], np.ndarray | tuple[float, float, float]],
                   ) -> float:
    """1.2 x the larger of the box's x width and y depth (pass54 §1.2)."""
    low, high = (np.asarray(b, dtype=np.float64) for b in box)
    return STEP_FACTOR * float(max(high[0] - low[0], high[1] - low[1]))


def candidates(centre: tuple[float, float], step: float, limit: float = SEARCH_LIMIT):
    """(x, y) candidates in the editor's order: the centre, then ring k at
    radius k * step for angles 0, 22.5, ..., 360 (360 repeats 0, as the
    editor's loop does), while the radius is under ``limit``."""
    cx, cy = float(centre[0]), float(centre[1])
    yield (cx, cy)
    k = 1
    angles = [math.radians(ANGLE_STEP * i) for i in range(int(360 / ANGLE_STEP) + 1)]
    while k * step < limit:
        r = k * step
        for a in angles:
            yield (cx + r * math.cos(a), cy + r * math.sin(a))
        k += 1


def box_xy(box: tuple[np.ndarray | tuple[float, float, float], np.ndarray | tuple[float, float, float]],
           matrix: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(centre, extents) on x and y of a (low, high) box: raw without a matrix,
    else through the row-vector placement (centre through M, extents through
    |M|: FUN_1401cdaf0)."""
    low, high = (np.asarray(b, dtype=np.float64) for b in box)
    centre = (low + high) / 2.
    extents = (high - low) / 2.
    if matrix is None:
        return centre[:2].copy(), extents[:2].copy()
    m = np.asarray(matrix, dtype=np.float64)
    world_centre = centre @ m[:3, :3] + m[3, :3]
    world_extents = extents @ np.abs(m[:3, :3])
    return world_centre[:2], world_extents[:2]


def overlaps(a_centre: tuple[float, float], a_extents: np.ndarray, b_centre: np.ndarray, b_extents: np.ndarray) -> bool:
    """AABB overlap on x and y (the editor's z compare is degenerate)."""
    return (abs(a_centre[0] - b_centre[0]) <= a_extents[0] + b_extents[0]
            and abs(a_centre[1] - b_centre[1]) <= a_extents[1] + b_extents[1])


class Occupancy:
    """World boxes (centre, extents on x and y) that block candidates."""

    def __init__(self) -> None:
        self.boxes = []

    def add(self, centre: np.ndarray, extents: np.ndarray) -> None:
        self.boxes.append((np.asarray(centre, dtype=np.float64), np.asarray(extents, dtype=np.float64)))

    def blocks(self, centre: tuple[float, float], extents: np.ndarray) -> bool:
        return any(overlaps(centre, extents, c, e) for c, e in self.boxes)


def free_position(centre: tuple[float, float],
                  box: tuple[np.ndarray | tuple[float, float, float], np.ndarray | tuple[float, float, float]],
                  blocked: Callable[..., Any], *, limit: float = SEARCH_LIMIT) -> tuple[float, float] | None:
    """The first candidate whose member box (``box`` translated to it) the
    ``blocked(centre_xy, extents_xy, point_xy)`` predicate clears; None
    within ``limit``. ``point_xy`` is the candidate itself (the editor's cell
    test takes the candidate, the box test the translated box)."""
    offset, extents = box_xy(box)
    for x, y in candidates(centre, formation_step(box), limit):
        if not blocked((x + offset[0], y + offset[1]), extents, (x, y)):
            return (x, y)
    return None


def idle_animation(otype) -> str:
    """``<stem>_IDLE_00.ALA`` of the type's Land_Model_Anim_Override_Name,
    else of its land model (pass45 §4: Rebel and Bothan members override to
    RI_INFANTRY, the Stormtrooper to its own EI_TROOPER)."""
    source = getattr(otype, "anim_override", "") or otype.model
    stem = PurePosixPath(source.replace("\\", "/")).stem.upper()
    return stem + IDLE_SUFFIX


def idle_frame(rng: np.random.Generator, frames: int) -> int:
    """The member's idle frame: one integer draw from the company's generator."""
    return int(rng.integers(frames))


def spawn_members(company: ObjectInfo, otype, *, terrain_height: Callable[..., Any], blocked: Callable[..., Any] | None,
                  resolve_type: Callable[..., Any], collision_box: Callable[..., Any], frame_count: Callable[..., Any],
                  seed: int | None = None) -> tuple[tuple, tuple]:
    """(members, report lines) for one company. ``resolve_type(name)`` gives
    the member ObjectType or None; ``collision_box(model_file)`` its (low,
    high) collision box or None when the model is not loaded;
    ``frame_count(animation)`` the idle animation's frame count or None;
    ``blocked(centre_xy, extents_xy, point_xy)`` the external test (cells and placed
    objects), None for none; ``terrain_height(x, y)`` the ground. Members
    spawned earlier block the later ones. The frames come from
    ``numpy.random.default_rng(seed)``, ``seed`` defaulting to the crc32 of
    the company's objectid text (plan Decision 5)."""
    from .objects import model_key, object_matrix

    oid = int(company.objectid)
    rng = np.random.default_rng(zlib.crc32(str(oid).encode()) if seed is None else seed)
    heading = float(company.rotation[2])
    owner = int(company.owner) if company.owner is not None else 0
    centre = (float(company.position[0]), float(company.position[1]))
    occupied = Occupancy()
    members, reports, missing = [], [], set()
    prefix = f"{oid} {otype.name}: "

    def is_blocked(c: tuple[float, float], e: np.ndarray, point: tuple[float, float]) -> bool:
        return occupied.blocks(c, e) or (blocked is not None and bool(blocked(c, e, point)))

    for index, name in enumerate(otype.company_units, 1):
        member_type = resolve_type(name)
        if member_type is None:
            reports.append(f"{prefix}{name} is not a known type; member {index} skipped")
            continue
        model_file = model_key(member_type)
        if not model_file:
            reports.append(f"{prefix}{name} has no land model; member {index} skipped")
            continue
        box = collision_box(model_file)
        if box is None:
            reports.append(f"{prefix}{model_file} is not loaded; member {index} skipped")
            continue
        animation = idle_animation(member_type)
        frames = frame_count(animation)
        if not frames:
            if animation not in missing:
                missing.add(animation)
                reports.append(f"{prefix}{animation} is not loaded; members stand in the rest pose")
            frame = 0
        else:
            frame = idle_frame(rng, int(frames))
        xy = free_position(centre, box, is_blocked)
        if xy is None:
            reports.append(f"{prefix}no free position within {SEARCH_LIMIT:g} for member {index}")
            continue
        position = (xy[0], xy[1], float(terrain_height(xy[0], xy[1])))
        scale = float(member_type.scale)
        members.append(MemberInstance(oid, member_type.name, model_file, animation, position, heading, scale,
                                      frame, owner, len(members)))
        occupied.add(*box_xy(box, object_matrix(position, (0., 0., heading), scale)))
    return tuple(members), tuple(reports)


# --- the scene's companies -------------------------------------------------------

CELL_SIZE = 20.          # the terrain and passability cell (terrain.CELL_SIZE)
RAY_START_ABOVE = 2.     # DAT_140f08e18: the occlusion ray starts this far above the sample
RAY_LENGTH = 256.        # DAT_140f08e1c
RAY_STEP = 4.            # TED-Edit's march step along the ray (THEORY: the editor's collider is not known)
NEIGHBOURS = ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1))


def _clear_cells(passability: np.ndarray | None) -> np.ndarray | None:
    """Cells the formation may use: the code carries no bit but Clear (1)
    (DECOMPILED FUN_1401f85e0, pass54 §1.2 (4)); None accepts every cell."""
    if passability is None:
        return None
    codes = np.asarray(passability).astype(np.uint32)
    return (codes & ~np.uint32(1)) == 0


BUCKET = 64.             # the blockers' lookup grid (world units); exact, only a speed-up


def _buckets(centre: tuple[float, float], extents: tuple[float, float]):
    """The lookup buckets a closed box covers: any two boxes that overlap share one."""
    x0, x1 = math.floor((centre[0] - extents[0]) / BUCKET), math.floor((centre[0] + extents[0]) / BUCKET)
    y0, y1 = math.floor((centre[1] - extents[1]) / BUCKET), math.floor((centre[1] + extents[1]) / BUCKET)
    return ((bx, by) for bx in range(x0, x1 + 1) for by in range(y0, y1 + 1))


class Blockers:
    """The formation's external blockers: the non-Clear passability cells and
    the world boxes (centre, extents on x and y) of the eligible placed
    objects. ``blocked(centre, extents)`` is spawn_members' predicate. Boxes
    sit in a BUCKET grid, so a candidate tests only the boxes near it (the
    editor's spatial query); the answer equals testing every box."""

    def __init__(self, clear: np.ndarray | None = None, boxes: list | tuple = ()) -> None:
        self.clear = clear
        self.boxes = []
        self._grid = {}
        for centre, extents in boxes:
            self.add(centre, extents)

    def add(self, centre: np.ndarray, extents: np.ndarray) -> None:
        box = (float(centre[0]), float(centre[1]), float(extents[0]), float(extents[1]))
        index = len(self.boxes)
        self.boxes.append(box)
        for bucket in _buckets(box[:2], box[2:]):
            self._grid.setdefault(bucket, []).append(index)

    def blocked(self, centre: tuple[float, float], extents: np.ndarray | tuple[float, float],
                point: tuple[float, float] | None = None) -> bool:
        """Whether the member box (``centre``, ``extents``) overlaps a box or
        the candidate ``point`` (the box centre when None) lies in a cell
        that is not Clear: the editor tests the candidate's cell, and the
        box centre is the candidate plus the model box's own offset."""
        if self.clear is not None:
            rows, cols = self.clear.shape
            x, y = centre if point is None else point
            ix, iy = int(math.floor(x / CELL_SIZE)), int(math.floor(y / CELL_SIZE))
            if not (0 <= ix < cols and 0 <= iy < rows) or not self.clear[iy, ix]:
                return True
        if not self.boxes:
            return False
        cx, cy, ex, ey = float(centre[0]), float(centre[1]), float(extents[0]), float(extents[1])
        seen = set()
        for bucket in _buckets((cx, cy), (ex, ey)):
            for index in self._grid.get(bucket, ()):
                if index in seen:
                    continue
                seen.add(index)
                bx, by, bex, bey = self.boxes[index]
                if abs(bx - cx) <= bex + ex and abs(by - cy) <= bey + ey:
                    return True
        return False


BlockerBox = tuple[np.ndarray, np.ndarray]     # a world box's (centre, extents) on x and y


def placed_blocker_boxes(objects: Iterable[ObjectInfo], assets: ObjectAssets | None,
                         hidden: frozenset[int] = frozenset()) -> list[BlockerBox]:
    """The world collision boxes that block every formation (pass54 §1.2 (5)):
    through the placement matrix (rotation, Scale_Factor and the engine's
    Rz(90); the unit box without a collision mesh), of the placed objects that
    are not hidden, not In_Background, not Is_Decoration (DECOMPILED; OBSERVED
    trace_land: the bushes, weeds and ground cover among the companies are
    decorations), not companies and have a model. They depend on the objects
    alone, never on the terrain, so a caller may keep them across height edits."""
    from .objects import UNIT_BOX, model_key, model_shape, object_box, object_matrix

    types = assets.types if assets is not None else {}
    boxes: list[BlockerBox] = []
    for obj in objects:
        otype = types.get(int(obj.type_crc))
        if otype is None or otype.company_units:
            continue
        if obj.objectid in hidden or otype.in_background or otype.decoration:
            continue
        model = assets.models.get(model_key(otype))
        if model is None:
            continue
        shape = model_shape(model, otype.shield_mesh)
        world = object_box(shape.collision if shape.collision is not None else UNIT_BOX,
                           object_matrix(obj.position, obj.rotation, otype.scale))
        boxes.append((world[0][:2], world[1][:2]))
    return boxes


def company_members(objects: Iterable[ObjectInfo], assets: ObjectAssets | None, heights: np.ndarray | None,
                    passability: np.ndarray | None, *, hidden: frozenset[int] = frozenset(),
                    only: set[int] | None = None, placed_boxes: list[BlockerBox] | None = None,
                    ) -> tuple[dict[int, tuple[MemberInstance, ...]], dict[int, tuple[str, ...]]]:
    """({company objectid: members}, {company objectid: report lines}) for
    the placed companies (types with Company_Units) of ``objects`` (the
    ObjectInfos as placed, previews applied), in object order, as the editor
    spawns them (pass54 §1): the blockers are the non-Clear cells, the
    placed objects' boxes (placed_blocker_boxes, or ``placed_boxes`` when the
    caller kept them for the same objects, assets and hidden set) and the
    members spawned before. ``only`` limits the companies rebuilt (the
    others' members still block). The member's z is the bilinear terrain
    height; its type, model, collision box and idle animation come from
    ``assets`` (ObjectAssets with names and animations)."""
    from ..alo import collision_box
    from ..terrain import sample_height
    from .objects import UNIT_BOX, object_matrix

    types = assets.types if assets is not None else {}
    companies: list[tuple[ObjectInfo, ObjectType]] = []
    for obj in objects:
        otype = types.get(int(obj.type_crc))
        if otype is not None and otype.company_units and obj.objectid not in hidden:
            companies.append((obj, otype))
    if placed_boxes is None:
        placed_boxes = placed_blocker_boxes(objects, assets, hidden)
    blockers = Blockers(_clear_cells(passability), placed_boxes)

    def collision(model_file: str) -> tuple[np.ndarray, np.ndarray] | None:
        model = assets.models.get(model_file)
        if model is None:
            return None
        box = collision_box(model)
        return UNIT_BOX if box is None else box

    def frames(animation: str) -> int | None:
        parsed = assets.animations.get(animation)
        return None if parsed is None else int(parsed.frame_count)

    members, reports = {}, {}
    # Companies spawn in ascending objectid order (OBSERVED trace_land, pass54
    # §4: where two formations overlap, the lower objectid's members hold the
    # contested slots; the file lists objects in descending order).
    for obj, otype in sorted(companies, key=lambda pair: int(pair[0].objectid)):
        spawned, lines = spawn_members(
            obj, otype, terrain_height=lambda x, y: sample_height(heights, x, y), blocked=blockers.blocked,
            resolve_type=assets.type_named, collision_box=collision, frame_count=frames)
        if only is None or obj.objectid in only:
            members[obj.objectid], reports[obj.objectid] = spawned, lines
        for member in spawned:
            box = collision(member.model_file)
            blockers.add(*box_xy(box, object_matrix(member.position, (0., 0., member.heading), member.scale)))
    return members, reports


def memberless_team_ids(objects: Iterable[ObjectInfo], assets: ObjectAssets, heights: np.ndarray | None,
                        passability: np.ndarray | None) -> list[int]:
    """The objectids of the placed companies that spawn no member, ascending:
    the team containers the editor's Remove All Teams deletes (button_parity
    32883, DECOMPILED FUN_140072200). Nothing counts as hidden, so the answer
    never depends on what the view shows."""
    members: dict[int, tuple[MemberInstance, ...]] = company_members(objects, assets, heights, passability)[0]
    return [objectid for objectid, spawned in members.items() if not spawned]


def occluded_mask(positions: list[tuple[float, float, float]] | np.ndarray,
                  eye: np.ndarray | tuple[float, float, float], heights: np.ndarray | None,
                  boxes: tuple[list | np.ndarray, list | np.ndarray] | None = None,
                  own: list[int] | np.ndarray | None = None) -> np.ndarray:
    """Which of the ``positions`` (n, 3) are occluded from ``eye``: for each,
    rays from the terrain sample of its cell (floor(x / cell + 0.5)) and of
    the four neighbouring cells, starting RAY_START_ABOVE over the sample,
    toward the eye for RAY_LENGTH; occluded when ANY ray dips under the
    bilinear terrain before reaching the eye (DECOMPILED FUN_1400b8470 /
    FUN_1400b8640, pass54 §2) or enters one of ``boxes`` ((m, 3) centres,
    (m, 3) half extents: the collision boxes of the other units and of the
    placed objects with a collision mesh; THEORY, pass54 §4: on trace_land
    95 of the 100 flagged members' silhouettes follow their mates' boxes,
    the editor's exact collider being unknown). ``own`` (n,) names each
    position's own box in ``boxes`` (-1 none); a unit never occludes itself."""
    from ..terrain import sample_heights
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = len(positions)
    if n == 0 or heights is None:
        return np.zeros(n, dtype=bool)
    rows, cols = heights.shape
    eye = np.asarray(eye, dtype=np.float64)
    cells = np.floor(positions[:, :2] / CELL_SIZE + 0.5).astype(np.int64)
    offsets = np.array(NEIGHBOURS, dtype=np.int64)
    ix = np.clip(cells[:, None, 0] + offsets[None, :, 0], 0, cols - 1)   # (n, 5)
    iy = np.clip(cells[:, None, 1] + offsets[None, :, 1], 0, rows - 1)
    starts = np.stack((ix * CELL_SIZE, iy * CELL_SIZE,
                       np.asarray(heights, dtype=np.float64)[iy, ix] + RAY_START_ABOVE), axis=-1)   # (n, 5, 3)
    to_eye = eye[None, None, :] - starts
    distance = np.linalg.norm(to_eye, axis=-1)
    direction = to_eye / np.where(distance > 0, distance, 1.)[..., None]
    steps = np.arange(RAY_STEP, RAY_LENGTH + RAY_STEP / 2, RAY_STEP)
    points = starts[..., None, :] + direction[..., None, :] * steps[None, None, :, None]   # (n, 5, k, 3)
    # The ray ends at the eye: samples past it do not count.
    inside = steps[None, None, :] < distance[..., None]
    ground = sample_heights(heights, points[..., 0], points[..., 1])
    below = (points[..., 2] < ground) & inside
    occluded = np.any(below, axis=(1, 2))
    if boxes is not None and len(boxes[0]):
        occluded |= _rays_hit_boxes(starts, direction, np.minimum(distance, RAY_LENGTH), boxes, own)
    return occluded


REACH = RAY_LENGTH + 2 * CELL_SIZE    # a ray starts within a cell of its position and runs RAY_LENGTH
WIDE = 64.                            # a box wider than this is paired with every position


def _reachable_pairs(positions: list[tuple[float, float, float]] | np.ndarray, centres: np.ndarray, extents: np.ndarray,
                     own: list[int] | np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(position index, box index) pairs a ray could enter: the boxes in the
    3 x 3 REACH + WIDE buckets around each position (a box's centre lies
    within REACH + its extent of a position it can block), the few boxes
    wider than WIDE (a base shield's dome) paired with every position, and a
    position's ``own`` box never paired. A frame's occluders are every
    object with a collision mesh; the tested rows are the few with a
    silhouette in view, so the slab test stays small (see the test's
    timing: n=150 against m=2000 in a few milliseconds)."""
    xy = np.asarray(positions, dtype=np.float64).reshape(-1, 3)[:, :2]
    n, m = len(xy), len(centres)
    empty = np.zeros(0, dtype=np.int64)
    if n == 0 or m == 0:
        return empty, empty
    size = REACH + WIDE
    widths = np.max(extents[:, :2], axis=1)
    wide = np.flatnonzero(widths > WIDE)
    narrow = np.flatnonzero(widths <= WIDE)
    # The narrow boxes sorted by bucket key; each position's nine buckets are
    # ranges of that order (searchsorted), so no Python loop over the boxes.
    span = np.int64(1) << 21
    keys = _bucket_keys(np.floor(centres[narrow, :2] / size).astype(np.int64), span)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    cells = np.floor(xy / size).astype(np.int64)
    offsets = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], dtype=np.int64)
    wanted = _bucket_keys((cells[:, None, :] + offsets[None, :, :]).reshape(-1, 2), span)   # (n * 9,)
    lo = np.searchsorted(sorted_keys, wanted, "left")
    hi = np.searchsorted(sorted_keys, wanted, "right")
    counts = hi - lo
    total = int(counts.sum())
    pi = np.repeat(np.arange(n * 9) // 9, counts)
    within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    bi = narrow[order[np.repeat(lo, counts) + within]]
    if len(wide):
        pi = np.concatenate([pi, np.repeat(np.arange(n), len(wide))])
        bi = np.concatenate([bi, np.tile(wide, n)])
    # The buckets are square and generous: keep the pairs within reach proper.
    # Per axis, which is exact for an axis-aligned box: a ray point inside it
    # is within its extent of the centre on each axis, and within REACH of
    # the position. A Euclidean cut on the centre dropped a wide box whose
    # corner the ray clips (the centre can be REACH + sqrt(2) x extent away).
    keep = np.all(np.abs(centres[bi, :2] - xy[pi]) <= REACH + extents[bi, :2], axis=1)
    if own is not None:
        keep &= bi != np.asarray(own, dtype=np.int64)[pi]
    return pi[keep], bi[keep]


def _bucket_keys(cells: np.ndarray, span: float) -> np.ndarray:
    """One sortable int64 per (kx, ky) bucket (offset so negatives sort too)."""
    return (cells[:, 0] + span // 2) * span + (cells[:, 1] + span // 2)


def _rays_hit_boxes(starts: np.ndarray, direction: np.ndarray, length: np.ndarray,
                    boxes: tuple[list | np.ndarray, list | np.ndarray],
                    own: list[int] | np.ndarray | None = None, chunk: int = 65536) -> np.ndarray:
    """Whether any of each position's rays (segments of ``length``) enters
    one of the (centre, half extents) ``boxes`` from outside, the position's
    ``own`` box left out. A ray that starts inside a box does not count: a
    base shield's collision box spans its whole dome, and the editor draws
    no silhouette for the units standing under it (pass54 section 4,
    trace_d_units). Slab test over the _reachable_pairs, chunked."""
    centres, extents = (np.asarray(b, dtype=np.float64).reshape(-1, 3) for b in boxes)
    n = len(starts)
    out = np.zeros(n, dtype=bool)
    pi, bi = _reachable_pairs(starts[:, 0, :], centres, extents, own)
    for i0 in range(0, len(pi), chunk):
        p, b = pi[i0:i0 + chunk], bi[i0:i0 + chunk]
        s, d = starts[p], direction[p]                                   # (P, 5, 3)
        d = np.where(np.abs(d) < 1e-12, 1e-12, d)
        c, e = centres[b][:, None, :], extents[b][:, None, :]            # (P, 1, 3)
        t0 = (c - e - s) / d
        t1 = (c + e - s) / d
        near = np.max(np.minimum(t0, t1), axis=-1)
        far = np.min(np.maximum(t0, t1), axis=-1)
        hit = (far >= near) & (near >= 0.) & (near <= length[p])         # (P, 5)
        out[p[hit.any(axis=1)]] = True
    return out
