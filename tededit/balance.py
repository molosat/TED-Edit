"""The balance report (Phase 7 W6): ground paths between the starts, pads
and capture points of a map, by locomotor class. Qt-free.

The graph is the passability grid: a vertex is crossable when its code is in
the class's measured passable set (the kernel's
``ted_movement_evidence.PASSABLE_BY_LOCOMOTOR``, OBSERVED in-game per class)
and no object occupies it (``MapDocument.occupied_cells`` and the raised
shields' ``shield_cells``). Steps go to the 8 neighbours, 20 units straight
and 20·√2 diagonally, a diagonal only when both of its orthogonal neighbours
are crossable: exactly the kernel's ``shortest_path``.

Attachment (design call): a start, pad or capture point never blocks its own
path. Its own occupied cells are open for the searches from it and to it,
and for no other; each end attaches to the nearest crossable vertex within 3
vertices (60 units) of the object, else it is unreachable. In one search per
start, a target's own cells are a region the search may enter and move
within, but never leave, so no other path runs through them.

Every figure is labelled with its class and "by the measured passability
matrix". E1 (in-game sessions 1 and 2, 2026-11-02, FoC land): infantry,
hover tanks (T2-B) and tracked tanks (MPTL) climbed Clear ramps of 20 to 60
degrees and stopped at a Steep 45-degree one, so for the infantry, hover
and tracked classes the code decides (OBSERVED). The tanks kept their flat
horizontal speed (T2-B on a 20-degree lane, MPTL on a 45-degree one);
infantry speed was not timed, and whether walkers (AT-ST) have a stricter
slope limit is THEORY.
"""

from dataclasses import dataclass, field, replace
import heapq
import math

import numpy as np

from . import gameplay

CLASSES = ("ground-infantry", "ground-vehicle", "hover")
DEFAULT_CLASS = "ground-vehicle"
CLASS_NAMES = {"ground-infantry": "Ground infantry", "ground-vehicle": "Ground vehicle", "hover": "Hover"}
MATRIX_NOTE = "by the measured passability matrix"
STEP = 20.
DIAGONAL = 20. * math.sqrt(2.)
ATTACH_VERTICES = 3
ATTACH_RADIUS = ATTACH_VERTICES * STEP
SPREAD_LIMIT = 0.10        # P7-Q3
CONTESTED_LIMIT = 0.10
CHECK_EVERY = 1024         # pops between cancellation checks
COLUMNS = {"nearest_pad": "nearest pad", "three_pads": "three nearest pads", "nearest_enemy": "nearest enemy start"}
_EIGHT = ((1, 0, STEP), (-1, 0, STEP), (0, 1, STEP), (0, -1, STEP),
          (1, 1, DIAGONAL), (1, -1, DIAGONAL), (-1, 1, DIAGONAL), (-1, -1, DIAGONAL))


class Cancelled(Exception):
    """A balance run was cancelled."""


def passable_codes(cls):
    """The codes ``cls`` was measured to cross (the kernel matrix)."""
    if cls not in CLASSES:
        raise ValueError(f"Unknown locomotor class {cls!r}; expected one of {', '.join(CLASSES)}")
    from . import kernel
    return frozenset(kernel.import_kernel_module("ted_movement_evidence").PASSABLE_BY_LOCOMOTOR[cls])


def class_label(cls):
    return f"{CLASS_NAMES[cls]} ({cls}), {MATRIX_NOTE}"


def crossable(passability, cls, blocked=()):
    """bool [iy, ix]: the code is crossable for ``cls`` and the vertex is not
    ``blocked`` (cells (ix, iy), or a bool array of the plane's shape)."""
    codes = np.fromiter(passable_codes(cls), dtype=np.int64)
    mask = np.isin(np.asarray(passability), codes)
    if isinstance(blocked, np.ndarray):
        mask &= ~blocked.astype(bool)
    else:
        height, width = mask.shape
        for ix, iy in blocked:
            if 0 <= ix < width and 0 <= iy < height:
                mask[iy, ix] = False
    return mask


def attach(crossable, x, y, own_cells=()):
    """The nearest crossable vertex (ix, iy) within 3 vertices (60 units)
    of world (x, y), ``own_cells`` counting as crossable; ties go to the
    lower row, then the lower column. None when there is none."""
    height, width = crossable.shape
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    cx, cy = x / STEP, y / STEP
    best = None
    for iy in range(max(0, math.floor(cy - ATTACH_VERTICES)), min(height - 1, math.ceil(cy + ATTACH_VERTICES)) + 1):
        for ix in range(max(0, math.floor(cx - ATTACH_VERTICES)), min(width - 1, math.ceil(cx + ATTACH_VERTICES)) + 1):
            d2 = (ix * STEP - x) ** 2 + (iy * STEP - y) ** 2
            if d2 > ATTACH_RADIUS ** 2 + 1e-6:
                continue
            if crossable[iy, ix] or (ix, iy) in own_cells:
                candidate = (d2, iy, ix)
                if best is None or candidate < best:
                    best = candidate
    return None if best is None else (best[2], best[1])


def flat(mask, cell):
    """The flat index of vertex (ix, iy) in ``mask``'s [iy, ix] layout."""
    return int(cell[1]) * mask.shape[1] + int(cell[0])


class Search:
    """One Dijkstra run: main-state distances over the open vertices, and
    region states inside the regions' cells."""

    def __init__(self, width, height, best, region_best, previous, targets, pops):
        self.width, self.height = width, height
        self.best, self.region_best, self.previous = best, region_best, previous
        self.targets, self.pops = targets, pops

    def _distance(self, state):
        p, region = state
        return self.best[p] if region == 0 else self.region_best.get(state, math.inf)

    def distance(self, key):
        return self._distance(self.targets[key])

    def path(self, key):
        """World points (k, 2) from the source to target ``key``, or None."""
        state = self.targets[key]
        if math.isinf(self._distance(state)):
            return None
        points = []
        while state is not None:
            p = state[0]
            points.append((p % self.width * STEP, p // self.width * STEP))
            state = self.previous.get(state)
        return np.array(points[::-1], dtype=np.float64)


def search(mask, source, *, targets=None, regions=None, cancelled=None):
    """Dijkstra from flat index ``source`` over ``mask`` (bool [iy, ix]).

    ``regions`` maps a key to flat indices that are open only for paths to
    that region's target (an object's own footprint). Each region is its own
    layer of the search: the open vertices plus the region's cells. A path
    enters the layer at its first step into a region cell and keeps it, so
    it may leave the cells, cross open ground and enter them again; other
    regions' cells stay closed to it. ``targets`` maps a key to a flat index,
    or to (flat index, region key) for a vertex in that layer (an open
    vertex is reached by the ordinary graph or the layer, whichever is
    shorter); with targets
    the search stops once every one is settled, and a layer whose target is
    settled is not expanded further. ``cancelled`` is asked every
    CHECK_EVERY pops."""
    height, width = mask.shape
    n = width * height
    open_ = mask.ravel().tolist()
    regions = regions or {}
    region_ids = {key: number for number, key in enumerate(regions, 1)}
    region_cells = {region_ids[key]: frozenset(int(p) for p in cells if not open_[int(p)])
                    for key, cells in regions.items()}
    entry = {}
    for number, cells in region_cells.items():
        for p in cells:
            entry.setdefault(p, []).append(number)
    wanted = {}
    for key, target in (targets or {}).items():
        if isinstance(target, tuple):
            wanted[key] = (int(target[0]), region_ids[target[1]] if target[1] is not None else 0)
        else:
            wanted[key] = (int(target), 0)
    remaining = set(wanted.values())
    layer_targets = {}
    for state in remaining:
        if state[1]:
            layer_targets.setdefault(state[1], set()).add(state)
    # A layer target on an open vertex also settles from the ordinary graph:
    # the first of its two states popped is the shorter route.
    alternatives = {}
    for state in remaining:
        if state[1] and open_[state[0]]:
            alternatives.setdefault(state[0], []).append(state)
    resolved = {}           # target state -> the state that settled it
    finished = set()        # layers whose targets are all settled
    best = [math.inf] * n
    region_best = {}
    previous = {}
    source = int(source)
    best[source] = 0.
    if targets is not None and not remaining:
        return Search(width, height, best, region_best, previous, wanted, 0)
    heap = [(0., source, 0)]
    pops = 0
    done = set()
    while heap:
        distance, p, region = heapq.heappop(heap)
        state = (p, region)
        if region == 0:
            if distance > best[p]:
                continue
        elif distance > region_best.get(state, math.inf) or state in done:
            continue
        if region:
            if region in finished:
                continue
            done.add(state)
        pops += 1
        if cancelled is not None and pops % CHECK_EVERY == 0 and cancelled():
            raise Cancelled()
        settled = [state] if state in remaining else []
        if region == 0 and p in alternatives:
            settled += [s for s in alternatives[p] if s in remaining]
        if settled:
            for s in settled:
                remaining.discard(s)
                resolved[s] = state
            if not remaining:
                break
            for s in settled:
                if s[1] and not (layer_targets[s[1]] & remaining):
                    finished.add(s[1])
            if region and region in finished:
                continue
        ix, iy = p % width, p // width
        cells = region_cells.get(region, ()) if region else ()
        for dx, dy, cost in _EIGHT:
            nx, ny = ix + dx, iy + dy
            if nx < 0 or ny < 0 or nx >= width or ny >= height:
                continue
            q = ny * width + nx
            diagonal = dx and dy
            a, b = (iy * width + nx, ny * width + ix) if diagonal else (q, q)
            if region == 0:
                # Stay on the open vertices, or enter the layer of any region
                # the step touches (its end or, on a diagonal, a corner).
                nexts = (0,) if open_[q] else ()
                for cell in ((q, a, b) if diagonal else (q,)):
                    if cell in entry:
                        nexts += tuple(entry[cell])
                if not nexts:
                    continue
            elif open_[q] or q in cells:
                nexts = (region,)
            else:
                continue
            for nr in set(nexts):
                if nr:
                    inside = region_cells[nr]
                    if not (open_[q] or q in inside):
                        continue
                    if diagonal and not ((open_[a] or a in inside) and (open_[b] or b in inside)):
                        continue
                elif diagonal and not (open_[a] and open_[b]):
                    continue
                candidate = distance + cost
                if nr == 0:
                    if candidate < best[q]:
                        best[q] = candidate
                        previous[(q, 0)] = state
                        heapq.heappush(heap, (candidate, q, 0))
                else:
                    key = (q, nr)
                    if candidate < region_best.get(key, math.inf):
                        region_best[key] = candidate
                        previous[key] = state
                        heapq.heappush(heap, (candidate, q, nr))
    targets_out = {key: resolved.get(state, state) for key, state in wanted.items()}
    return Search(width, height, best, region_best, previous, targets_out, pops)


def distances(crossable, source):
    """float64 [iy, ix]: the shortest ground distance from vertex ``source``
    (ix, iy) to every vertex, inf where unreachable."""
    result = search(crossable, flat(crossable, source))
    return np.array(result.best, dtype=np.float64).reshape(crossable.shape)


@dataclass(frozen=True)
class PlayerRow:
    team: int
    objectid: int
    nearest_pad: float
    nearest_pad_id: int | None
    three_pads: float
    nearest_enemy: float
    nearest_enemy_team: int | None


@dataclass(frozen=True)
class BalanceReport:
    cls: str
    start_pairs: dict
    targets: dict
    table: tuple
    spread: float
    contested: tuple
    unreachable: tuple
    paths: dict
    seconds: bool
    speed: float | None = None
    spreads: dict = field(default_factory=dict)
    warnings: tuple = ()
    labels: tuple = ()
    starts: tuple = ()          # (team, objectid) in team order
    kinds: dict = field(default_factory=dict)   # target objectid -> gameplay Kind

    def seconds_of(self, distance):
        """Seconds at the report's Speed, None without one."""
        if not self.seconds or distance is None or not math.isfinite(distance):
            return None
        return distance / self.speed


@dataclass(frozen=True)
class BalanceInputs:
    """What a run reads, prepared on the GUI thread (copies, never live planes)."""
    cls: str
    speed: float | None
    passability: np.ndarray | None
    block_count: np.ndarray | None
    own: dict
    starts: tuple        # (team, objectid, x, y)
    targets: tuple       # (objectid, Kind, x, y)
    notes: tuple = ()


def prepare(document, provider, cls, speed=None, *, types=None, marker=None):
    """The inputs of a balance run on ``document``: the marker report's
    starts (the first base marker of each team, as save takes it), pads and
    capture points, the passability plane and the occupied cells."""
    passable_codes(cls)
    marker = gameplay.marker_report(document, provider, types=types) if marker is None else marker
    starts, seen = [], set()
    for row in marker.rows:
        # A space starbase is a START row with no team: only Team_NN base markers are starts here.
        if row.kind is gameplay.Kind.START and row.team is not None and row.team not in seen:
            seen.add(row.team)
            starts.append((row.team, row.objectid, *row.position[:2]))
    starts.sort()
    targets = tuple((row.objectid, row.kind, *row.position[:2]) for row in marker.rows
                    if row.kind in (gameplay.Kind.PAD, gameplay.Kind.CAPTURE))
    notes = []
    passability = getattr(document, "passability", None)
    if passability is None or document.kind != "land":
        note = ("This map has no passability grid (space maps have none)" if document.kind == "space"
                else "This map has no readable passability grid")
        return BalanceInputs(cls, speed, None, None, {}, tuple(starts), targets, (note,))
    height, width = passability.shape
    block_count = np.zeros((height, width), dtype=np.int32)
    own = {}
    wanted = {oid for _team, oid, *_ in starts} | {oid for oid, *_ in targets}
    for obj in document.objects:
        try:
            cells = document.object_cells(obj.objectid)
        except Exception:
            continue          # an ambiguous record: no footprint read for it
        if obj.objectid in wanted:
            own[obj.objectid] = cells
        for ix, iy in cells:
            if 0 <= ix < width and 0 <= iy < height:
                block_count[iy, ix] += 1
    for (ix, iy), _bits in document.shield_cells().items():
        if 0 <= ix < width and 0 <= iy < height:
            block_count[iy, ix] += 1
    return BalanceInputs(cls, speed, np.array(passability, copy=True), block_count, own,
                         tuple(starts), targets, tuple(notes))


def _spread(values):
    values = [v for v in values if math.isfinite(v)]
    if len(values) < 2:
        return 0.
    mean = sum(values) / len(values)
    return (max(values) - min(values)) / mean if mean > 0 else 0.


def run(inputs, cancelled=lambda: False):
    """The balance report of prepared ``inputs`` (a worker may run it)."""
    cls = inputs.cls
    speed = inputs.speed if inputs.speed and inputs.speed > 0 else None
    label = class_label(cls)
    kinds = {oid: kind for oid, kind, *_ in inputs.targets}
    starts = tuple((team, oid) for team, oid, *_ in inputs.starts)
    warnings = list(inputs.notes)
    if inputs.passability is None:
        return BalanceReport(cls, {}, {}, (), 0., (), (), {}, speed is not None, speed, {}, tuple(warnings),
                             (f"Distances: {label}",), starts, kinds)
    if not inputs.starts:
        warnings.append("The map has no Team base marker: there are no starts to measure from")
    codes_ok = crossable(inputs.passability, cls)
    blocked = inputs.block_count > 0
    base_open = codes_ok & ~blocked
    height, width = base_open.shape

    def released(oid):
        """The object's own cells only it blocks, on crossable codes."""
        return frozenset((ix, iy) for ix, iy in inputs.own.get(oid, ())
                         if 0 <= ix < width and 0 <= iy < height and codes_ok[iy, ix]
                         and inputs.block_count[iy, ix] == 1)
    start_pairs, distances_to, paths = {}, {}, {}
    unreachable = set()
    everyone = [(oid, x, y) for _team, oid, x, y in inputs.starts] + [(oid, x, y) for oid, _k, x, y in inputs.targets]
    for index, (team, oid, x, y) in enumerate(inputs.starts):
        if cancelled():
            raise Cancelled()
        own_open = released(oid)
        mask = base_open.copy()
        for ix, iy in own_open:
            mask[iy, ix] = True
        source = attach(mask, x, y)
        goals, regions = {}, {}
        for other, ox, oy in everyone:
            if other == oid:
                continue
            cells = released(other)
            vertex = attach(mask, ox, oy, cells)
            if vertex is None:
                goals[other] = None
                continue
            p = flat(mask, vertex)
            closed = [flat(mask, c) for c in cells if not mask[c[1], c[0]]]
            if closed:
                # The path to it may use its own cells anywhere (its layer).
                regions[other] = closed
                goals[other] = (p, other)
            else:
                goals[other] = p
        if source is None:
            result = None
        else:
            result = search(mask, flat(mask, source), targets={k: v for k, v in goals.items() if v is not None},
                            regions=regions, cancelled=cancelled)
        for other, goal in goals.items():
            distance = math.inf if result is None or goal is None else result.distance(other)
            path = None if result is None or goal is None else result.path(other)
            other_team = next((t for t, o, *_ in inputs.starts if o == other), None)
            if other_team is not None:
                if other_team > team:
                    start_pairs[(team, other_team)] = distance
                    if path is not None:
                        paths[("start", team, other_team)] = path
            else:
                distances_to[(team, other)] = distance
                if path is not None:
                    paths[("target", team, other)] = path
            if math.isinf(distance):
                unreachable.add(other)
        if source is None:
            unreachable.add(oid)
    table = []
    pads = [oid for oid, kind, *_ in inputs.targets if kind is gameplay.Kind.PAD]

    def pair(a, b):
        return start_pairs.get((min(a, b), max(a, b)), math.inf)
    for team, oid, *_ in inputs.starts:
        pad_distances = sorted((distances_to.get((team, pad), math.inf), pad) for pad in pads)
        nearest = pad_distances[0] if pad_distances else (math.inf, None)
        three = sum(d for d, _ in pad_distances[:3]) if pad_distances else math.inf
        enemies = sorted((pair(team, other), other) for other, *_ in inputs.starts if other != team)
        enemy = enemies[0] if enemies else (math.inf, None)
        table.append(PlayerRow(team, oid, nearest[0], nearest[1], three, enemy[0], enemy[1]))
    spreads = {column: _spread([getattr(row, column) for row in table]) for column in COLUMNS} if len(table) > 1 else {}
    for column, value in spreads.items():
        if value > SPREAD_LIMIT:
            warnings.append(f"The {COLUMNS[column]} spread is {value * 100:.0f} %, above {SPREAD_LIMIT * 100:.0f} % "
                            f"({label})")
    contested = []
    for oid, *_ in inputs.targets:
        found = sorted(d for (t, other), d in distances_to.items() if other == oid and math.isfinite(d))
        if len(found) >= 2 and found[1] <= found[0] * (1 + CONTESTED_LIMIT):
            contested.append(oid)
    return BalanceReport(cls, start_pairs, distances_to, tuple(table), max(spreads.values(), default=0.),
                         tuple(sorted(contested)), tuple(sorted(unreachable)), paths, speed is not None, speed,
                         spreads, tuple(warnings), _labels(cls, speed), starts, kinds)


def _labels(cls, speed):
    label = class_label(cls)
    labels = (f"Distances in world units: {label}",)
    if speed is not None:
        labels += (f"Seconds at {speed:g} units/s: {label}",)
    return labels


def with_speed(report, speed):
    """``report`` at another Speed (None: distances only): the seconds and
    the labels change, the distances do not."""
    return replace(report, speed=speed, seconds=speed is not None, labels=_labels(report.cls, speed))


def report(document, provider, cls=DEFAULT_CLASS, speed=None, cancelled=lambda: False, *, types=None):
    """The balance report of ``document`` for locomotor class ``cls``
    (Decision 14): prepare then run, on the calling thread."""
    return run(prepare(document, provider, cls, speed, types=types), cancelled)


@dataclass(frozen=True, eq=False)
class BalanceOverlay:
    """The paths the views draw for a report (world (k, 2) arrays): every
    start-to-start path, then each start's path to its nearest pad. Equality
    is identity, so a view rebuilds its lines only for a new overlay."""
    starts: tuple = ()
    pads: tuple = ()


def overlay(report):
    """The BalanceOverlay of ``report`` (None without paths)."""
    if report is None or not report.paths:
        return None
    starts = tuple(path for key, path in sorted(report.paths.items(), key=lambda item: item[0][1:])
                   if key[0] == "start")
    pads = tuple(report.paths[("target", row.team, row.nearest_pad_id)] for row in report.table
                 if row.nearest_pad_id is not None and ("target", row.team, row.nearest_pad_id) in report.paths)
    return BalanceOverlay(starts, pads) if starts or pads else None
