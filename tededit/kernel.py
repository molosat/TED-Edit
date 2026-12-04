"""Lazy adapter to the format kernel (kernel/ in this repo); the sole kernel import seam."""

import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np

from . import collector
from .collector import paused
from .model import MapModel, ObjectInfo

if TYPE_CHECKING:
    from eaw_formats.ted_format import ChunkNode, MiniNode, TedFile

ENVIRONMENT_NAME_MAX_PAYLOAD_BYTES = 255
_ROTATION_DISPLAY_MIRROR_MINI_ID = 0x12


LAND_PATCH_LIMIT = 20
LAND_PATCH_CELLS = 31
TERRAIN_CELL_WORLD_UNITS = 20
SPACE_MIN_EXTENT_WORLD_UNITS = 1000
SPACE_MAX_EXTENT_WORLD_UNITS = 100000


class KernelNotFound(RuntimeError):
    """The kernel folder (kernel/ or TEDEDIT_FORMAT_DIR) does not contain the format kernel."""


def locate_kernel() -> Path:
    """The kernel folder: the frozen bundle's, else TEDEDIT_FORMAT_DIR (an override), else <repo>/kernel."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = Path(sys._MEIPASS) / "kernel"
        if (bundled / "eaw_formats" / "ted_format.py").is_file():
            return bundled.resolve()
    configured: str | None = os.environ.get("TEDEDIT_FORMAT_DIR")
    repo_root: Path = Path(__file__).resolve().parents[1]
    kernel_folder: Path = Path(configured).expanduser() if configured else repo_root / "kernel"
    if not (kernel_folder / "eaw_formats" / "ted_format.py").is_file():
        hint: str = ("Unset TEDEDIT_FORMAT_DIR to use the kernel/ folder in this checkout, or point it at "
                     "another folder that holds eaw_formats." if configured
                     else "The checkout is missing its kernel/ folder.")
        raise KernelNotFound(f"Format kernel not found at {kernel_folder}. {hint}")
    return kernel_folder.resolve()


def import_kernel_module(name):
    """Lazily import an eaw_formats module using the configured tools directory."""
    return _import_module(name, os.environ.get("TEDEDIT_FORMAT_DIR"), getattr(sys, "frozen", False),
                          getattr(sys, "_MEIPASS", None), locate_kernel)


def prepare_editor_modules():
    """Resolve chrome's optional kernel gates before any interface transaction."""
    for name in ("ted_edit", "ted_fields", "ted_views", "ted_envsets", "ted_river_passability"):
        try:
            import_kernel_module(name)
        except (KernelNotFound, ImportError):
            # Availability still reports the missing capability in the UI.
            pass


def prepare_open_modules() -> None:
    """Import the modules opening a map uses, so the first open pays no
    imports (~40-50 ms of the real map's first open, mostly dataclass builds)."""
    try:
        _modules()
    except (KernelNotFound, ImportError):
        pass   # the open itself reports the missing kernel


@lru_cache(maxsize=256)
def _import_module(name, configured, frozen, bundle, locator):
    """Retain module objects, not just discovery, within a configuration."""
    from importlib import import_module

    tools = _import_tools(configured, frozen, bundle, locator)
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return import_module(f"eaw_formats.{name}")


@lru_cache(maxsize=8)
def _import_tools(configured, frozen, bundle, locator):
    """Resolve the tools directory once per kernel configuration, not per gate."""
    return str(locator())


def _configured_tools():
    return _import_tools(os.environ.get("TEDEDIT_FORMAT_DIR"), getattr(sys, "frozen", False),
                         getattr(sys, "_MEIPASS", None), locate_kernel)


def error_message(exc: Exception) -> str:
    category = getattr(exc, "error_class", type(exc).__name__)
    return f"{category}: {exc}"


def document_kind(tree) -> str:
    """Use the header, rather than terrain presence, to decide editability."""
    return import_kernel_module("ted_populate").header_kind(tree)


@dataclass(frozen=True)
class MapInformation:
    """Discovery metadata only; never owns terrain samples or object records."""
    num_players: int | None
    kind: str
    size_world_units: tuple[float, float]
    planet: str | None
    environments: tuple[str, ...]
    skydomes: tuple[str, ...]


_MAP_HEADER_PATH = (("c", 0),)
_MAP_BODY_PATH = (("c", 1),)
_REFERENCE_CHUNK_PATHS = frozenset({
    _MAP_HEADER_PATH,
    _MAP_BODY_PATH + (("c", 0x100),),
    _MAP_BODY_PATH + (("c", 0x101), ("c", 0)),
    _MAP_BODY_PATH + (("c", 0x101), ("c", 5)),
    _MAP_BODY_PATH + (("c", 0x103),),
})
_CHUNK_HEADER_BYTES = 8


def _read_information_chunks(
    raw: bytes, start: int, end: int, parent: tuple[tuple[str, int], ...],
    wanted: frozenset[tuple[tuple[str, int], ...]], fmt: ModuleType,
) -> list[Any]:
    nodes: list[Any] = []
    offset: int = start
    while end - offset >= _CHUNK_HEADER_BYTES:
        type_id: int
        size_word: int
        type_id, size_word = fmt._CHUNK_HEADER.unpack_from(raw, offset)
        chunk_end: int = offset + _CHUNK_HEADER_BYTES + (size_word & fmt._SIZE_MASK)
        path: tuple[tuple[str, int], ...] = parent + (("c", type_id),)
        if chunk_end > end:
            raise fmt.TedParseError("chunk body overruns the data", offset, path)
        if path in wanted:
            nodes.append(fmt.decode_chunk(raw, offset, path))
        elif any(candidate[:len(path)] == path for candidate in wanted):
            # Preserve the kernel's opaque-body fallback when a container does not tile.
            frames: list[tuple[int, int, int, int]] | None = fmt._tile_chunks(
                raw, offset + _CHUNK_HEADER_BYTES, chunk_end)
            if frames is None:
                nodes.append(fmt.decode_chunk(raw, offset, path))
            else:
                children: list[Any] = _read_information_chunks(
                    raw, offset + _CHUNK_HEADER_BYTES, chunk_end, path, wanted, fmt)
                nodes.append(fmt.ChunkNode(type_id, size_word, fmt.ChunkBody(children),
                                           fmt.SrcSpan(offset, chunk_end - offset)))
        offset = chunk_end
    return nodes


def read_map_information(raw: bytes, *, min_players: int = 0) -> MapInformation | None:
    """Read discovery fields through kernel codecs, skipping rosters and terrain decoding."""
    fmt: ModuleType = import_kernel_module("ted_format")
    views: ModuleType = import_kernel_module("ted_views")
    roots: list[Any] = _read_information_chunks(
        raw, 0, len(raw), (), frozenset({_MAP_HEADER_PATH}), fmt)
    tree: Any = fmt.TedFile(roots, b"", [])
    kind: str = document_kind(tree)
    view: Any = views.MapView(tree, kind)
    num_players: int | None = view.get("map.num_players").value
    if (num_players or 0) < min_players:
        return None
    tree = fmt.TedFile(_read_information_chunks(
        raw, 0, len(raw), (), _REFERENCE_CHUNK_PATHS, fmt), b"", [])
    view = views.MapView(tree, kind)
    values: dict[str, list[str]] = {}
    registry: Any = import_kernel_module("ted_fields").REGISTRY
    for name in ("map.planet_name", "env.name", "env.skydome_primary", "env.skydome_secondary"):
        targets: tuple[dict[str, int] | None, ...] = (None,)
        if name.startswith("env."):
            count: int = sum(len(tree.find_all(site.path)) for site in registry[name].paths)
            targets = tuple({"env": index} for index in range(count))
        values[name] = [str(value) for target in targets
                        if (value := view.get(name, target=target).value)]
    if kind == "land":
        terrain: ModuleType = import_kernel_module("ted_terrain")
        width: int
        height: int
        width, height = terrain.height_grid_dims(tree)
        size: tuple[float, float] = ((width - 1) * terrain.CELL_WORLD_UNITS,
                                    (height - 1) * terrain.CELL_WORLD_UNITS)
    else:
        # Extent validation needs bounds and header dimensions, not object preflight.
        populate: ModuleType = import_kernel_module("ted_populate")
        size = tuple(populate.space_extent(tree, tree.find_all(_MAP_BODY_PATH)[0]))
    planets: list[str] = values["map.planet_name"]
    return MapInformation(num_players, kind, size, planets[0] if planets else None,
                          tuple(values["env.name"]),
                          tuple(values["env.skydome_primary"] + values["env.skydome_secondary"]))


def _seals(fmt=None):
    """Whether the kernel seals trees (an earlier kernel change): ``parse(data,
    sealed=True)`` returns a read-only tree that the gates and apply_edits
    trust for its bytes without checking it again. An older kernel parses
    writable trees only, and every read-only tree here is a plain parse."""
    fmt = import_kernel_module("ted_format") if fmt is None else fmt
    return callable(getattr(fmt, "is_sealed", None))


def is_sealed(tree, fmt=None):
    """Whether ``tree`` is a sealed kernel tree (always False on an older kernel)."""
    fmt = import_kernel_module("ted_format") if fmt is None else fmt
    return _seals(fmt) and fmt.is_sealed(tree)


def parse_sealed(raw, fmt=None):
    """A read-only parse of ``raw``: sealed where the kernel seals, so any
    write to it raises SealedTreeError. Nothing is cached."""
    fmt = import_kernel_module("ted_format") if fmt is None else fmt
    return fmt.parse(raw, sealed=True) if _seals(fmt) else fmt.parse(raw)


def _mini_offset(fmt, chunk, mini) -> int:
    """The file offset of the header of ``mini``, one of ``chunk``'s minis.

    Since RT7 a kernel mini's span is relative to its owning chunk
    (``mini.rel_span``; ``ted_format.mini_span(chunk, mini)`` is the
    absolute one, and ``mini.src_span`` raises AttributeError); before it,
    ``mini.src_span`` was absolute. The kernel's own helper is used when it
    has one, so this reads the same byte on either kernel. Every TED-Edit
    read of a mini's position goes through here (tests/test_mini_span_reads.py)."""
    mini_span = getattr(fmt, "mini_span", None)
    if mini_span is not None:
        return mini_span(chunk, mini).offset
    return mini.src_span.offset


def _takes_keywords(function, *names):
    """Whether ``function`` accepts each of ``names`` as a keyword argument
    (keyword-only, or through ``**kwargs``). The RT4 kernel's optional
    keywords (gate trees, ``in_place``, ``checkpoint``) are detected on the
    function actually called, so an older kernel, or a test's stand-in with
    the old signature, gets the plain call."""
    import inspect
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return True
    return all(name in parameters and parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
               for name in names)


def _names_keyword(function, name):
    """Whether ``function`` itself declares ``name`` as a keyword-only
    parameter. Unlike _takes_keywords, a ``**kwargs`` wrapper (a test's spy,
    which passes its keywords to the function it wraps) does not count, and
    neither does a signature a wrapper only borrows (``functools.wraps``
    copies ``__wrapped__`` and any ``__signature__``): the keyword is used
    only where the function called declares it in its own code."""
    import types
    # The code object, not inspect.signature: a wrapper made with
    # functools.wraps also copies an explicit __signature__, which
    # inspect.signature honours even with follow_wrapped=False. Anything that
    # is not a plain function (or a method of one) gets the full encode.
    function = getattr(function, "__func__", function)
    if not isinstance(function, types.FunctionType):
        return False
    code = function.__code__
    return name in code.co_varnames[code.co_argcount:code.co_argcount + code.co_kwonlyargcount]


def _gate(function, *args, trees, **kwargs):
    """Call a kernel gate with the parses the caller holds (``trees``:
    keyword -> tree, None for none held) when it takes them. The kernel
    replaces a parse only with a tree that represents its bytes (a sealed
    tree of them at once, any other tree after a full check), so the gate
    still proves its property of the bytes."""
    held = {name: tree for name, tree in trees.items() if tree is not None}
    if held and _takes_keywords(function, *held):
        kwargs.update(held)
    return function(*args, **kwargs)


_readonly_parse_cache = OrderedDict()
# The autosave worker and the GUI thread both read through this cache.
_readonly_parse_lock = threading.RLock()
_READONLY_PARSE_CACHE_SIZE = 4
# Entries the cache displaced, freed at the editor's next settle
# (release_retired_parses) rather than inside the edit that displaced them:
# dropping a real map's last reference to a tree is ~7 ms of deallocation.
# Nothing reads them; at most _RETIRED_LIMIT wait, older ones go at once.
_retired_parses = []
_RETIRED_LIMIT = 2


@paused
def parse_readonly(raw: bytes):
    """Parse immutable bytes, retaining the four most recently used identities.

    Callers must NEVER mutate the returned tree (including its nodes/bodies).
    The tree is sealed where the kernel seals (any write raises), and the
    kernel's gates and apply_edits take it for its bytes without a check.
    Writers and deliberate fresh-parse validation gates must use parse instead.
    Placement also derives its output from these trees (a kernel copy-on-write
    view), so a mutation would corrupt staged maps, not just a reader.
    Each entry owns a strong reference to raw, preventing reuse of its id while
    cached. Equal bytes with distinct identities intentionally parse separately.
    """
    if type(raw) is not bytes:
        return parse_sealed(raw)
    key = id(raw)
    with _readonly_parse_lock:
        pinned = _pinned_tree(raw)
        if pinned is not None:
            return pinned
        cached = _readonly_parse_cache.get(key)
        if cached is not None and cached[0] is raw:
            _readonly_parse_cache.move_to_end(key)
            return cached[1]
    tree = parse_sealed(raw)
    return _remember_readonly(raw, tree)


def _remember_readonly(raw, tree):
    """Publish an existing immutable source parse to the bounded read cache."""
    key = id(raw)
    with _readonly_parse_lock:
        _readonly_parse_cache[key] = (raw, tree)
        _readonly_parse_cache.move_to_end(key)
        while len(_readonly_parse_cache) > _READONLY_PARSE_CACHE_SIZE:
            _retired_parses.append(_readonly_parse_cache.popitem(last=False)[1])
        overflow = _retired_parses[:-_RETIRED_LIMIT] if len(_retired_parses) > _RETIRED_LIMIT else ()
        del _retired_parses[:len(overflow)]
    del overflow                         # freed here, outside the lock
    # Keep later collections from scanning the long-lived tree.
    collector.retain()
    return tree


def _cached_readonly(raw):
    """The cached read-only parse of exactly ``raw``, or None; caches nothing."""
    with _readonly_parse_lock:
        pinned = _pinned_tree(raw)
        if pinned is not None:
            return pinned
        cached = _readonly_parse_cache.get(id(raw))
    return cached[1] if cached is not None and cached[0] is raw else None


# id(raw) -> (raw, tree, weak reference to its holder): the trees of staged
# bytes whose whole-file verification is still owed. The holder is the
# ``Deferred`` created when apply_edits returned them, kept by the
# document's verify.PreviewCheck. An edit staged from such bytes plans on
# exactly that tree, never on a fresh parse of the unverified bytes. A pin
# lasts while its holder lives (the document and its history snapshots) or
# until the check releases it once verified, whatever the bounded cache
# keeps meanwhile.
_pinned_parses = {}


def _pinned_tree(raw):
    """The pinned tree of exactly ``raw``, or None (caller holds the lock)."""
    entry = _pinned_parses.get(id(raw))
    if entry is not None and entry[0] is raw and entry[2]() is not None:
        return entry[1]
    return None


def pin_readonly(raw, tree, holder):
    """Serve ``tree`` as the read-only parse of ``raw`` while ``holder``
    lives, or until ``unpin_readonly(raw, holder)``."""
    import weakref
    key = id(raw)

    def released(ref, key=key):
        with _readonly_parse_lock:
            entry = _pinned_parses.get(key)
            if entry is not None and entry[2] is ref:
                del _pinned_parses[key]
    with _readonly_parse_lock:
        _pinned_parses[key] = (raw, tree, weakref.ref(holder, released))


def unpin_readonly(raw, holder):
    """Release the pin ``holder`` placed on ``raw``, if it is still its own."""
    with _readonly_parse_lock:
        entry = _pinned_parses.get(id(raw))
        if entry is not None and entry[0] is raw and entry[2]() is holder:
            del _pinned_parses[id(raw)]


class Deferred:
    """One locally staged pair whose whole-file checks the kernel deferred:
    the bytes ``apply_edits(verify="local")`` or
    ``populate.synthesize(verify="local")`` returned, the tree it returned
    for them (the edited copy-on-write tree, re-spanned for a length change),
    and the ``Deferred`` whose pinned tree it was planned on (``planned_on``;
    None when it was planned on any other tree, such as a fresh or full-path
    parse). Created the moment the kernel returns and pinned at once (its
    holder), so nothing between staging and the document's check (roster
    decoding, other parses, cache traffic) can lose the tree."""

    __slots__ = ("data", "tree", "_planned_on", "__weakref__")

    def __init__(self, data, tree, planned_on=None):
        import weakref
        self.data, self.tree = data, tree
        # Weak: a chain of edits must not keep every earlier tree alive.
        self._planned_on = None if planned_on is None else weakref.ref(planned_on)
        pin_readonly(data, tree, self)

    @property
    def planned_on(self):
        return None if self._planned_on is None else self._planned_on()


def _pin_holder(raw, tree):
    """The holder of the pin serving exactly ``tree`` for exactly ``raw``, or None."""
    with _readonly_parse_lock:
        entry = _pinned_parses.get(id(raw))
        if entry is not None and entry[0] is raw and entry[1] is tree:
            return entry[2]()
    return None


_staging = threading.local()


@contextmanager
def deferred_staging():
    """Let the edits this thread stages inside the block take the kernel's
    local path, and collect each one's ``Deferred`` (yielded list, in
    staging order). Outside such a block every edit takes the full gates:
    a deferred check only exists where a caller takes responsibility for it.
    A refusal inside the block drops what it collected, and with it the pins."""
    outer = getattr(_staging, "debts", None)
    collected = []
    _staging.debts = collected
    try:
        yield collected
    finally:
        _staging.debts = outer
    if outer is not None:
        outer.extend(collected)


def staged_with_debts(debts, staged):
    """Whether ``staged`` is accounted for: either no deferred tree is known
    for exactly these bytes, or the last collected debt is theirs. A
    deferred tree for ``staged`` that the caller did not collect means the
    staging bypassed the collector, so its verification state is unknown."""
    if debts and debts[-1].data is staged:
        return True
    return deferred_tree(staged) is None


def deferred_tree(raw):
    """The pinned or cached tree of ``raw`` when its whole-file verification
    was deferred and is still owed, else None. Diagnostic only: a check is
    built from the ``Deferred`` its staging collected, never from this."""
    tree = _cached_readonly(raw)
    return tree if tree is not None and getattr(tree, "deferred_verification", False) else None


@paused
def verify_full(after, after_tree, *, checkpoint=None):
    """The kernel's deferred whole-file gates for a locally staged pair:
    ``after_tree`` re-encodes to exactly ``after`` and ``after`` parses to a
    tree equal to it. Raises the kernel's refusal; only reads its inputs,
    so it may run on a worker thread.

    ``checkpoint`` (a callable) is handed to a kernel that takes it (an earlier kernel change): the kernel calls it about every 0.3 ms of work, and it may
    block (the idle verifier's yield to the GUI thread) or raise, which
    aborts the check with that exception. An older kernel runs the plain
    passes, holding the GIL throughout."""
    function = import_kernel_module("ted_edit").verify_full
    if checkpoint is not None and _takes_keywords(function, "checkpoint"):
        function(after, after_tree, checkpoint=checkpoint)
    else:
        function(after, after_tree)


def forget_readonly_parses(keep=()):
    """Drop the cached trees of every source but ``keep`` (bytes objects).

    A closed map's trees, about 150k objects each on a real land map, would
    otherwise stay cached until four newer parses displace them, and every
    full collection scans them (open 1.1 s -> 2.2 s by the third map)."""
    keep = {id(raw) for raw in keep}
    with _readonly_parse_lock:
        for key in [key for key in _readonly_parse_cache if key not in keep]:
            del _readonly_parse_cache[key]
    release_retired_parses()


def retired_parses_pending():
    """Whether displaced parses wait for release_retired_parses."""
    return bool(_retired_parses)


def release_retired_parses():
    """Free the parses the read-only cache displaced since the last call
    (the editor calls it when edits settle); returns how many went."""
    with _readonly_parse_lock:
        retired = _retired_parses[:]
        _retired_parses.clear()
    count = len(retired)
    del retired
    return count


def document_kind_of(raw: bytes) -> str:
    """Read the header kind using the shared read-only parse."""
    return document_kind(parse_readonly(raw))


def known_passability_codes() -> dict[int, str]:
    """Authorable codes and names; excludes preservation-only legacy codes."""
    return dict(import_kernel_module("ted_passability").KNOWN_CODES)


def _layer_constant(module_name, name, fallback, module=None) -> int:
    try:
        source = module if module is not None else import_kernel_module(module_name)
        return int(getattr(source, name, fallback))
    except (KernelNotFound, ImportError):
        return fallback


def layer_slot_count(paint=None) -> int:
    """Kernel layer-table capacity; the documented TED fallback is 64 slots."""
    return _layer_constant("ted_paint", "LAYER_SLOT_COUNT", 64, paint)


def layer_index_max(terrain=None) -> int:
    """Largest safe heightfield layer byte: 63 (64+ crashes the game loader)."""
    return _layer_constant("ted_terrain", "LAYER_INDEX_MAX", 63, terrain)


def _modules(*, editing=True):
    tools = _configured_tools()
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from eaw_formats import ted_format, ted_objects, ted_paint, ted_passability, ted_terrain
    from types import SimpleNamespace
    modules = SimpleNamespace(
        format=ted_format, objects=ted_objects, paint=ted_paint,
        passability=ted_passability, terrain=ted_terrain,
    )
    if editing:
        from eaw_formats import ted_edit, ted_populate, ted_rotate, ted_sculpt
        modules.edit, modules.populate = ted_edit, ted_populate
        modules.rotate, modules.sculpt = ted_rotate, ted_sculpt
    return modules


def load_map(path: str | Path) -> MapModel:
    modules = _modules(editing=False)
    path = Path(path)
    return _model_from_tree(path, modules.format.parse(path.read_bytes()), modules)


def _model_from_tree(path, ted, modules, *, planes=None, persist_cache=True):
    ted_objects, ted_paint = modules.objects, modules.paint
    ted_passability, ted_terrain = modules.passability, modules.terrain

    path = Path(path)
    errors: dict[str, str] = {}
    width = height = 0
    heights = layers = light = passability = None
    grid = None
    names = [""] * layer_slot_count(ted_paint)
    objects: tuple[ObjectInfo, ...] = ()
    try:
        candidate = ted_terrain.read_height_grid(ted)
        # The first object move after an open or save needs this same grid.
        _remember_height_grid(ted, candidate, ted_terrain)
        shape = (candidate.height, candidate.width)
        heights = np.asarray(candidate.heights, dtype=np.float32).reshape(shape)
        cells = np.asarray(candidate.cells_u32, dtype=np.uint32).reshape(shape)
        layers = ((cells >> 16) & 0xFF).astype(np.uint8)
        light = (cells >> 24).astype(np.uint8)
        grid = candidate
        if planes is not None:
            planes["grid"] = grid
        width, height = candidate.width, candidate.height
    except Exception as exc:
        heights = layers = light = None
        for layer in ("height", "texture", "light"):
            errors[layer] = error_message(exc)
    try:
        table = ted_paint.read_layer_table(ted)
        for slot in table.slots:
            if 0 <= slot.index < len(names):
                names[slot.index] = slot.color_texture
    except Exception as exc:
        errors["texture"] = error_message(exc)
    try:
        if grid is None:
            raise ValueError("Passability requires a readable heightfield")
        plane = ted_passability.read_passability_grid(ted, grid)
        if planes is not None:
            planes["passability"] = plane
        passability = np.asarray(plane.codes, dtype=np.uint16).reshape(width, height).T.copy()
    except Exception as exc:
        errors["passability"] = error_message(exc)
    try:
        roster = ted_objects.objects_roster(ted)
        states = _owner_health(ted_objects, ted)
        converted = []
        decoded = _decoded_object_fields(ted_objects, ted)
        for obj in roster:
            if obj.objectid is None or obj.type_crc is None or obj.position is None or obj.rotation is None:
                raise ValueError("Object record has an incomplete identity or transform")
            converted.append(ObjectInfo(
                obj.objectid, obj.type_crc, tuple(obj.position), tuple(obj.rotation), obj.has_team_entry,
                *states.get(obj.occurrence_index, (None, None)), decoded[obj.occurrence_index]
            ))
        objects = tuple(converted)
    except Exception as exc:
        errors["objects"] = error_message(exc)
    kind = "land" if heights is not None else "space-or-flat"
    extent = None
    try:
        kind = document_kind(ted) or "unknown"
        if kind == "unknown":
            # A header kind the kernel does not support: the frame is
            # unknown, never land or space (every frame reader sees it here).
            raise ValueError("unsupported map kind in the header (c:0 m:0x01)")
        if kind == "space":
            extent = space_extent(ted)
    except Exception as exc:
        errors["frame"] = error_message(exc)
    from .features import read
    features, feature_errors = read(ted) if persist_cache else read(ted, persist_cache=False)
    errors.update(feature_errors)
    return MapModel(
        path, width, height, heights, layers, light, passability,
        tuple(names), objects, errors, kind, extent,
        features["decals"], features["tracks"], features["zones"],
    )


@dataclass(frozen=True)
class EditableMap:
    original_bytes: bytes
    tree: object
    model: MapModel
    heights: np.ndarray | None
    height_scale: float
    known_codes: frozenset[int]


@paused
def open_document(path: str | Path | None, data: bytes | None = None, *,
                  persist_cache: bool = True) -> EditableMap:
    """Read exact signed samples, without quantizing the viewer's float plane.
    ``persist_cache`` false never writes a disk cache (features.read)."""
    modules = _modules(editing=False)
    if path is None and data is None:
        raise ValueError("An untitled document requires map bytes")
    path = Path(path) if path is not None else Path("Untitled.ted")
    original = path.read_bytes() if data is None else bytes(data)
    # Read-only (sealed): the document keeps it as its tree and publishes
    # it to the read cache; nothing writes to it.
    tree = parse_sealed(original, modules.format)
    planes = {}
    model = (_model_from_tree(path, tree, modules, planes=planes) if persist_cache
             else _model_from_tree(path, tree, modules, planes=planes, persist_cache=False))
    heights = None
    if model.heights is not None:
        grid = planes["grid"]
        heights = np.asarray(grid.s16_values, dtype=np.int16).reshape(model.height, model.width)
        # A u32 source must never silently truncate to the editor's u16 plane.
        if model.passability is not None:
            plane = planes["passability"]
            if any(code > 0xFFFF for code in plane.codes):
                model = MapModel(
                    model.path, model.width, model.height, model.heights, model.layers,
                    model.light, None, model.layer_names, model.objects,
                    {**model.errors, "passability": "invalid-passability-code: source exceeds uint16"},
                    model.kind, model.space_extent, model.decals, model.tracks, model.zones,
                )
    return EditableMap(original, tree, model, heights, modules.terrain.HEIGHT_SCALE,
                       frozenset(modules.passability.KNOWN_CODES))


@paused
def terrain_planes(data: bytes) -> dict:
    """The terrain planes open_document(path, data) reads: exact s16
    "heights", "layers", "light" and "passability" (None where it reads none).

    Read from the shared read-only parse and the memoised height grid, so a
    save's baseline comparison neither parses ``data`` again nor decodes its
    object roster and features (about 200 ms on a real land map)."""
    return _tree_planes(parse_readonly(data), _height_grid)


# id(tree) -> (weak reference to the tree, its decoded height grid), for
# sealed trees only (they cannot change): a save reads the grid of one
# tree in several steps (a plane step and the final proof, the bake and the
# lighting copy, a replayed window and its staging), and each decode walks
# every cell in Python (about 15 ms on a real land map).
_SEALED_GRIDS = OrderedDict()
_SEALED_GRIDS_SIZE = 8


def _sealed_grid(tree):
    """The grid _decoded_height_grid kept for ``tree`` (a sealed tree, so
    still its decode), else None. A save's bake decodes the baked bytes'
    parse, which the save then publishes and reads its planes from."""
    entry = _SEALED_GRIDS.get(id(tree))
    if entry is not None and entry[0]() is tree:
        return entry[1]
    return None


def _decoded_height_grid(tree):
    """The kernel's height-grid decode of ``tree``, kept per sealed tree
    (unlike _height_grid, it never displaces the editor's content memo)."""
    import weakref
    m = _modules(editing=False)
    sealed = is_sealed(tree, m.format)
    if sealed:
        entry = _SEALED_GRIDS.get(id(tree))
        if entry is not None and entry[0]() is tree:
            return entry[1]
    grid = m.terrain.read_height_grid(tree)
    if sealed:
        with _readonly_parse_lock:
            _SEALED_GRIDS[id(tree)] = (weakref.ref(tree), grid)
            while len(_SEALED_GRIDS) > _SEALED_GRIDS_SIZE:
                _SEALED_GRIDS.popitem(last=False)
    return grid


def _tree_planes(tree, read_grid):
    """terrain_planes of the parse ``tree``, its grid decoded by ``read_grid``."""
    m = _modules(editing=False)
    planes = dict.fromkeys(("heights", "layers", "light", "passability"))
    try:
        grid = read_grid(tree)
    except Exception:
        return planes
    shape = (grid.height, grid.width)
    cells = np.asarray(grid.cells_u32, dtype=np.uint32).reshape(shape)
    planes["heights"] = np.asarray(grid.s16_values, dtype=np.int16).reshape(shape)
    planes["layers"] = ((cells >> 16) & 0xFF).astype(np.uint8)
    planes["light"] = (cells >> 24).astype(np.uint8)
    try:
        codes = m.passability.read_passability_grid(tree, grid).codes
        # A u32 source must never silently truncate to the editor's u16 plane.
        if not any(code > 0xFFFF for code in codes):
            planes["passability"] = np.asarray(codes, dtype=np.uint16).reshape(grid.width, grid.height).T.copy()
    except Exception:
        pass
    return planes


def layer_names(data: bytes) -> tuple[str, ...]:
    """Layer slot names as open_document reads them, from the read-only parse;
    raises when the layer table does not read."""
    paint = _modules(editing=False).paint
    names = [""] * layer_slot_count(paint)
    for slot in paint.read_layer_table(parse_readonly(data)).slots:
        if 0 <= slot.index < len(names):
            names[slot.index] = slot.color_texture
    return tuple(names)


class WriteRefusal(RuntimeError):
    def __init__(self, error_class: str, message: str):
        super().__init__(message)
        self.error_class = error_class


def plan_space_extent(text):
    """Validate New Space input through the kernel's extent rules."""
    canvas = import_kernel_module("ted_canvas")
    try:
        return canvas.plan_space_extent(text)
    except canvas.CanvasRefusal as exc:
        raise WriteRefusal("new-map-refused", error_message(exc)) from exc


def new_map_bytes(kind, patches=None, extent=None) -> bytes:
    """Generate and mint an editor-faithful File New map without a disk template.

    Patches and extent are WxH strings. Omitted sizes use the editor defaults.
    """
    if kind not in ("land", "space"):
        raise WriteRefusal("new-map-refused", "invalid-arguments: kind must be land or space")
    blank = import_kernel_module("ted_blank")
    canvas = import_kernel_module("ted_canvas")
    parse = import_kernel_module("ted_format").parse
    try:
        if (kind == "land" and extent is not None) or (kind == "space" and patches is not None):
            raise canvas.CanvasRefusal("invalid-arguments", "size does not apply to this map kind")
        raw = blank.build_new_land() if kind == "land" else blank.build_new_space()
        facts = canvas.validate_template(parse(raw), kind, "new", raw=raw)
        if kind == "land":
            dims, counts = canvas.plan_land_dims("5x5" if patches is None else patches, None, "new", facts,
                                               allow_large=True)
            if max(counts) > LAND_PATCH_LIMIT:
                raise canvas.CanvasRefusal("dims-out-of-range", f"Land maps allow 1..{LAND_PATCH_LIMIT} patches per axis")
            size = {"dims": dims}
        else:
            size = {"extent": canvas.plan_space_extent("10000x10000" if extent is None else extent)}
        return canvas.mint_canvas(raw, mode="new", kind=kind, facts=facts,
                                  light="replay", **size).staged_bytes
    except canvas.CanvasRefusal as exc:
        raise WriteRefusal("new-map-refused", error_message(exc)) from exc


def _staging_tree(raw, fmt, *, writes):
    """The parse of ``raw`` a save stages from or reads: the cached
    read-only tree, else a fresh read-only parse (not cached).

    On a sealing kernel only a sealed tree whose whole-file checks are not
    owed is taken (the gates trust it for its bytes at once, and the
    copy-on-write writers leave it as it is); an unsealed one would cost each
    gate a full check against the bytes. An older kernel's writers (``writes``)
    get a fresh parse of their own, as before."""
    tree = _cached_readonly(raw)
    if tree is not None and (getattr(tree, "deferred_verification", False)
                             or (writes or _seals(fmt)) and not is_sealed(tree, fmt)):
        tree = None
    return parse_sealed(raw, fmt) if tree is None else tree


def _round_trip(modules, before, after, before_tree=None, *, proven=None):
    """sculpt.kernel_gate(before, after), then the identity of ``after``'s
    re-encode, over one real parse of ``after``, which it returns (sealed
    where the kernel seals): the tree the next step stages from.
    ``before_tree`` is the caller's parse of ``before``. ``proven`` is a
    parse of exactly these ``after`` bytes whose re-encode an earlier round
    trip compared: the gate reads it and nothing is parsed again."""
    fmt = modules.format
    after_tree = proven
    if after_tree is None:
        try:
            after_tree = parse_sealed(after, fmt)
        except fmt.TedParseError:
            # The gate refuses bytes that do not parse, in its own terms.
            modules.sculpt.kernel_gate(before, after)
            raise
    _gate(modules.sculpt.kernel_gate, before, after,
          trees={"original_tree": before_tree, "staged_tree": after_tree})
    if proven is None and after_tree.to_bytes(use_cache=False) != after:
        raise WriteRefusal("kernel-gate", "staged map does not re-encode identically")
    return after_tree


def _round_trip_unchanged(modules, before, after, tree, *, identity_proven):
    """_round_trip of a step whose staged bytes equal its input (a plane
    written with the values it held): ``tree``, the sealed parse of
    ``before``, is the parse of ``after`` too, so the kernel gate reads it on
    both sides instead of a new parse. The re-encode identity is checked on
    it unless an earlier round trip already proved it (``identity_proven``).
    Every other check of the step runs as before. Returns ``tree``."""
    _round_trip(modules, before, after, tree, proven=tree)
    if not identity_proven and tree.to_bytes(use_cache=False) != after:
        raise WriteRefusal("kernel-gate", "staged map does not re-encode identically")
    return tree


def _written(fmt, write, tree, before, *args, **kwargs):
    """The bytes the kernel writer ``write`` stages from ``tree``, the
    parse of ``before`` (``write(tree, *args, **kwargs)``).

    A kernel whose writer takes ``restage_from`` returns, for a sealed
    ``tree``, a tree that carries its bytes: ``ted_format.restage`` proved
    the writer's copy-on-write edit against ``before`` and spliced the
    after bytes from it, the bytes a full encode of the edit gives, without
    encoding the untouched rest of the file. Otherwise (an older kernel, an
    unsealed tree, an edit restage cannot prove) the writer's tree is
    encoded in full, as before. Only the bytes go on: the step's gates and
    its round trip (the real parse of these bytes and the identity of its
    re-encode) check them as they checked the encoded ones."""
    if is_sealed(tree, fmt) and _names_keyword(write, "restage_from"):
        staged_tree = write(tree, *args, restage_from=before, **kwargs)
        if is_sealed(staged_tree, fmt) and staged_tree.deferred_verification:
            return staged_tree.to_bytes(use_cache=True)
        return staged_tree.to_bytes(use_cache=False)
    return write(tree, *args, **kwargs).to_bytes(use_cache=False)


@paused
def stage_document(original: bytes, planes: dict[str, np.ndarray],
                   *, recompute_lighting: bool = False, publish: bool = False) -> bytes:
    """Stage from the saved source, using CLI writer/gate order for each surface.

    Plane dictionaries contain only changed planes. Selected sets are exact
    differences from the original, in each chunk's own storage order.

    Each set of bytes is parsed once: the source (its cached read-only
    parse serves), then each staged plane and the bake, by the round trip
    that proves it, whose parse is also the next step's input and what
    every gate reads (the kernel's tree keywords, where it takes them).
    ``publish`` serves the staged bytes' parse to the read-only readers
    (a save adopts those bytes); replays and autosave leave the cache alone.
    """
    staged, tree = _stage_document(original, planes, recompute_lighting)
    if publish and tree is not None:
        _remember_readonly(staged, tree)
    return staged


def _stage_document(original, planes, recompute_lighting, source_tree=None):
    """stage_document's bytes and, when a step round-tripped them, their
    proven parse (else None). ``source_tree`` is a parse of ``original`` the
    caller holds that nothing else shares (a proven or fresh one)."""
    m = _modules()
    tree = (_staging_tree(original, m.format, writes=bool(planes))
            if source_tree is None else source_tree)
    kind = m.populate.header_kind(tree)
    if kind == "space":
        if planes or recompute_lighting:
            raise WriteRefusal("terrain-unavailable", "Space maps have no editable terrain or lighting")
        # Object-only checkpoint / unchanged Save As: the object writer's
        # empty-script identity and semantic readback gates permit no changes.
        staged = tree.to_bytes(use_cache=False)
        m.edit.verify_identity(original, staged, ())
        m.edit.verify_readback(original, staged, (), ())
        m.populate.kernel_gate(original, staged)
        return staged, None
    if kind != "land":
        raise WriteRefusal("not-a-land-terrain-map", "editing requires a land map")
    original_tree, proven = tree, None
    before = original
    patches = []
    height_selected = set()
    height_mask = 0
    for name in ("heights", "layers", "passability"):
        if name not in planes:
            continue
        flag = {"heights": "TERRAIN_HEIGHT_WRITE_VERIFIED",
                "layers": "TERRAIN_LAYER_WRITE_VERIFIED",
                "passability": "TERRAIN_PASSABILITY_WRITE_VERIFIED"}[name]
        if not getattr(m.terrain, flag):
            category = flag.removesuffix("_VERIFIED").lower().replace("_", "-") + "-unverified"
            raise WriteRefusal(category, f"{name} writes are not verified")
        grid = _decoded_height_grid(tree)
        plane = planes[name]
        dtype = {"heights": np.int16, "layers": np.uint8, "passability": np.uint16}[name]
        if plane.shape != (grid.height, grid.width) or plane.dtype != dtype:
            raise WriteRefusal("invalid-plane", f"{name} has an invalid shape or dtype")
        path = None
        if name == "heights":
            values = plane.ravel().tolist()
            previous = grid.s16_values
            mask, expected = 0xFFFF, values
            write, args = m.terrain.write_height_grid, (grid, values)
            registry = m.sculpt.registry_gate
        elif name == "layers":
            values = plane.ravel().tolist()
            previous = grid.layer_indices
            table = m.paint.read_layer_table(tree)
            maximum = layer_index_max(m.terrain)
            for i, value in enumerate(values):
                if value != previous[i]:
                    if not 0 <= value <= maximum:
                        raise WriteRefusal("layer-slot-out-of-range", f"authored slots must be in [0, {maximum}]")
                    m.paint.resolve_layer(table, value, "texture brush")
            mask, expected = 0x00FF0000, [v << 16 for v in values]
            write, args = m.terrain.write_layer_indices, (grid, values)
            registry = m.paint.registry_gate
        else:
            pgrid = m.passability.read_passability_grid(tree, grid)
            values = plane.T.ravel().tolist()
            previous = pgrid.codes
            for i, value in enumerate(values):
                if value != previous[i] and value not in m.passability.KNOWN_CODES:
                    raise WriteRefusal("invalid-passability-code", "only KNOWN_CODES are authorable")
            mask, expected = 0xFFFFFFFF, values
            path = m.passability.PASSABILITY_PATH
            write, args = m.passability.write_passability_grid, (pgrid, values)
            registry = m.passability.registry_gate
        staged = _written(m.format, write, tree, before, *args)
        selected = frozenset(i for i, (old, new) in enumerate(zip(previous, values)) if old != new)
        _gate(m.sculpt.differential_gate, before, staged, selected, expected,
              byte_mask=mask, chunk_path=path, trees={"original_tree": tree})
        if staged == before and is_sealed(tree, m.format):
            parsed = _round_trip_unchanged(m, before, staged, tree, identity_proven=proven is tree)
        else:
            parsed = _round_trip(m, before, staged, tree)
        _gate(registry, before, staged, trees={"original_tree": tree, "staged_tree": parsed})
        if path is None:
            height_selected.update(selected)
            height_mask |= mask
        else:
            patches.append(m.sculpt.Patch(selected, expected, mask, path))
        before, tree = staged, parsed
        proven = parsed
    if height_selected:
        final_grid = _decoded_height_grid(tree)
        patches.append(m.sculpt.Patch(frozenset(height_selected), final_grid.cells_u32, height_mask))
    _gate(m.sculpt.differential_gate_multi, original, before, patches,
          trees={"original_tree": original_tree})
    if recompute_lighting:
        before, proven = _bake_lighting(m, before, tree)
    return before, proven


def _bake_lighting(m, before, tree):
    """The kernel's shadow bake of ``before`` (``tree`` is its parse) under
    the lighting gates; returns the baked bytes and their proven parse."""
    grid = _decoded_height_grid(tree)
    props_path = (("c", 1), ("c", 0x101), ("c", 0))
    props = tree.find_all(props_path)
    flags = [mini for mini in props[0].body.minis if mini.mini_id == 0x11]
    if flags and (len(flags) != 1 or len(flags[0].payload) != 1):
        raise WriteRefusal("lighting-gate", "shadow-valid flag is ambiguous")
    bake = m.rotate.compute_terrain_shadows
    if _takes_keywords(bake, "in_place"):
        # A copy-on-write bake: ``tree`` stays the parse of ``before``.
        after = _written(m.format, bake, tree, before, in_place=False)
    else:
        # An older kernel bakes in place, on a parse of its own.
        baked = m.format.parse(before)
        bake(baked)
        after = baked.to_bytes(use_cache=False)
    after_tree = _round_trip(m, before, after, tree)
    # Byte 3 is allowed everywhere; the sole u8 shadow flag must become 1.
    # With that flag byte put back to before's in the gate input, the
    # kernel's whole-file differential proof covers the baked samples, and
    # its input stays ``before``, whose parse the gate is handed.
    gate_after = after
    if flags:
        offset = _mini_offset(m.format, props[0], flags[0]) + 2
        if after[offset] != 1:
            raise WriteRefusal("differential-gate", "the bake did not set the shadow-valid flag")
        gate_after = after[:offset] + before[offset:offset + 1] + after[offset + 1:]
    baked_grid = _decoded_height_grid(after_tree)
    _gate(m.sculpt.differential_gate, before, gate_after,
          frozenset(range(grid.width * grid.height)), baked_grid.cells_u32,
          byte_mask=0xFF000000, trees={"original_tree": tree})
    _gate(m.sculpt.registry_gate, before, after,
          trees={"original_tree": tree, "staged_tree": after_tree})
    return after, after_tree


def retain_baked_lighting(checkpoint, baked):
    """Retain kernel-produced lighting in a replay baseline.

    The document calls it when a replay of a state before a baking save
    needs that save's light in the opened bytes (not in the save itself).
    Copy the kernel's already-encoded grid body, then restore the baseline's
    heights/layers through their masked kernel writers. No settings values
    are encoded here. The bake-owned shadow flag is copied from that bake.
    A final differential proof permits only lighting and its existing flag.
    The copy is made on a copy-on-write view of the baseline's read-only
    parse; the save's published parse of ``baked`` is read while it is cached.
    """
    from copy import deepcopy
    m = _modules()
    tree = _staging_tree(checkpoint, m.format, writes=False)
    source = _staging_tree(baked, m.format, writes=False)
    grid = _decoded_height_grid(tree)
    saved_grid = _decoded_height_grid(source)
    if (grid.width, grid.height) != (saved_grid.width, saved_grid.height):
        # A bake after resize cannot fit the original replay checkpoint.
        # The document retains that light in its preview and copies it onto
        # the matching grid after replay, before staging the next edit/save.
        return checkpoint
    original_heights = np.asarray(grid.s16_values, dtype=np.int16).reshape(grid.height, grid.width)
    original_layers = np.asarray(grid.layer_indices, dtype=np.uint8).reshape(grid.height, grid.width)
    grid_path = (("c", 1), ("c", 0x101), ("c", 5))
    props_path = (("c", 1), ("c", 0x101), ("c", 0))
    view = m.format.CopyOnWrite(tree)
    view.own_all(grid_path)
    view.own_all(props_path)
    copy = view.tree
    # The view's own copies of the grid and settings chunks take the writes.
    copy.find_all(grid_path)[0].body = deepcopy(source.find_all(grid_path)[0].body)
    props, saved_props = copy.find_all(props_path)[0], source.find_all(props_path)[0]
    old_flags = [mini for mini in props.body.minis if mini.mini_id == 0x11]
    saved_flags = [mini for mini in saved_props.body.minis if mini.mini_id == 0x11]
    if old_flags and saved_flags:
        old_flags[0].payload = saved_flags[0].payload
    copied = copy.to_bytes(use_cache=False)
    # Both plane steps run whatever the bake changed: a plane the bake's grid
    # already holds (layers after a height-only edit) stages equal bytes,
    # whose round trip reads the step's own parse (_stage_document).
    retained, retained_tree = _stage_document(
        copied, {"heights": original_heights, "layers": original_layers}, False)
    # The copied flag byte put back to the baseline's in the gate input, as
    # _bake_lighting does, so the proof's input is the baseline itself.
    gate_after = retained
    if old_flags:
        offset = _mini_offset(m.format, props, old_flags[0]) + 2
        if retained[offset] != old_flags[0].payload[0]:
            raise WriteRefusal("differential-gate", "the retained shadow-valid flag is not the bake's")
        gate_after = retained[:offset] + checkpoint[offset:offset + 1] + retained[offset + 1:]
    final_grid = _decoded_height_grid(retained_tree)
    _gate(m.sculpt.differential_gate, checkpoint, gate_after,
          frozenset(range(grid.width * grid.height)), final_grid.cells_u32,
          byte_mask=0xFF000000, trees={"original_tree": tree})
    # Both planes round-tripped ``retained`` already: the gate reads that parse.
    _round_trip(m, checkpoint, retained, tree, proven=retained_tree)
    return retained


def install_document(path: Path, staged: bytes, *, backup: bool) -> Path | None:
    """Reuse the kernel's fsynced same-directory replacement and backup."""
    edit = _modules().edit
    timestamp = edit._utc_timestamp()
    make_backup = backup and path.exists()
    destination = edit._backup_destination(path, timestamp) if make_backup else None
    edit.install(path, staged, backup=make_backup, _utcnow=lambda: timestamp)
    return destination


@dataclass(frozen=True)
class ObjectOperation:
    """UI intent; binary edits remain wholly owned by the format kernel."""
    kind: str
    objectid: int | None = None
    value: tuple | None = None
    index: object = None
    template: object = None
    in_map: bool = False
    batch: int | None = None


def _local_object_operation(op):
    """Known writers confined to objects, team/index data and base markers."""
    return (isinstance(op, ObjectOperation)
            and op.kind in ("move", "rotate", "field", "place", "duplicate", "delete", *_BEHAVIOUR_KINDS)
            and (op.kind != "field" or op.value[0] in (
                "object.position", "object.rotation", "object.owner", "object.health",
                "object.enable_level", "object.ai_usable", "object.spawns_garrisons",
                "object.render_flags")))


def object_capabilities(kind="land"):
    """(move/rotate, delete) as the kernel allows them for this map kind.

    The kernel registry's applicability is authoritative: a field still
    labelled land-only is refused on space maps until its verification round.
    """
    tools = _configured_tools()
    edit = import_kernel_module("ted_edit")
    fields = import_kernel_module("ted_fields").REGISTRY
    # Evidence flags and registry entries can be replaced (notably by tests).
    # Include their relevant values so a cached gate never masks a change.
    return _object_capabilities(tools, kind, bool(edit.OBJECT_WRITES_VERIFIED),
                                bool(edit.OBJECT_DELETE_VERIFIED),
                                fields["object.position"].applicability,
                                fields["object.rotation"].applicability)


@lru_cache(maxsize=64)
def _object_capabilities(tools, kind, writes, deletes, position, rotation):
    return writes and all(value in ("both", kind) for value in (position, rotation)), deletes


def _owner_health(ted_objects, ted, *, records=None):
    """Record index -> (owner, health) from transform minis 0x02 (u32) and
    0x03 (f32); a mini that is absent or malformed reads as None."""
    import struct
    out = {}
    if records is None:
        records = ted_objects._object_records(ted)
    for index, record in enumerate(records):
        minis = ted_objects._transform_minis(record) or ()
        owner = health = None
        for mini in minis:
            if mini.mini_id == 0x02 and len(mini.payload) == 4:
                owner = struct.unpack("<I", bytes(mini.payload))[0]
            elif mini.mini_id == 0x03 and len(mini.payload) == 4:
                health = struct.unpack("<f", bytes(mini.payload))[0]
        out[index] = (owner, health)
    return out


def _decoded_object_fields(
    objects: ModuleType, tree: "TedFile", *, records: Iterable["ChunkNode"] | None = None
) -> list[tuple[tuple[str, object], ...]]:
    registry = import_kernel_module("ted_fields").REGISTRY
    if records is None:
        records = objects._object_records(tree)
    # The registry's object rows, in registry order, chosen once per call.
    rows = [(name, row) for name, row in registry.items()
            if name.startswith("object.") and row.mini_id is not None]
    decoded: list[tuple[tuple[str, object], ...]] = []
    for record in records:
        minis: Sequence["MiniNode"] = objects._transform_minis(record) or ()
        # Keep occurrence counts and exact payloads from this one roster read.
        # Selection-time field gates must never reparse or plan kernel writes.
        minis_by_id: dict[int, list["MiniNode"]] = {}
        raw_minis: list[tuple[int, bytes]] = []
        for mini in minis:
            minis_by_id.setdefault(mini.mini_id, []).append(mini)
            raw_minis.append((mini.mini_id, bytes(mini.payload)))
        values: list[tuple[str, object]] = [("object.transform_minis", tuple(raw_minis))]
        for name, row in rows:
            hits = minis_by_id.get(row.mini_id, ())
            if len(hits) == 1:
                try: values.append((name, row.codec.decode(bytes(hits[0].payload))))
                except Exception: pass
        # A same-value rotation can repair only its display mirror. Retain that
        # decoded metadata so dirty/history comparisons observe the real edit.
        mirrors = minis_by_id.get(_ROTATION_DISPLAY_MIRROR_MINI_ID, ())
        if len(mirrors) == 1:
            try:
                values.append(("object.rotation_display_mirror",
                               registry["object.rotation"].codec.decode(bytes(mirrors[0].payload))))
            except Exception:
                pass
        decoded.append(tuple(values))
    return decoded


def object_roster(data):
    m = _modules(editing=False)
    tree = parse_readonly(data)
    states = _owner_health(m.objects, tree)
    decoded = _decoded_object_fields(m.objects, tree)
    return tuple(ObjectInfo(obj.objectid, obj.type_crc, tuple(obj.position),
                            tuple(obj.rotation), obj.has_team_entry,
                            *states.get(obj.occurrence_index, (None, None)), decoded[obj.occurrence_index])
                 for obj in m.objects.objects_roster(tree))


def incremental_object_roster(data, previous, operations):
    """Decode touched records only; retain occurrence order and held entries.

    The kernel still reads identities/transforms and team membership for every
    record. Unexpected counts/order, ambiguous ids and unknown intents take
    the full read path rather than guessing how a writer changed the layout.
    """
    expected = [obj.objectid for obj in previous]
    touched = set()
    if len(set(expected)) != len(expected):
        return object_roster(data)
    for op in operations:
        if not _local_object_operation(op):
            return object_roster(data)
        touched.add(op.objectid)
        if op.kind in ("place", "duplicate"):
            if op.objectid in expected:
                return object_roster(data)
            expected.append(op.objectid)
        elif op.kind == "delete":
            if op.objectid not in expected:
                return object_roster(data)
            expected.remove(op.objectid)
    m = _modules(editing=False)
    tree = parse_readonly(data)
    roster_fields = getattr(m.objects, "roster_fields", None)
    if roster_fields is not None:
        # objects_roster's reads and refusals, as rows: (objectid, type CRC,
        # position, rotation) per record in list order, and the team keys
        # (has_team_entry is ``objectid in team``), without an ObjectRead
        # per record.
        rows, team = roster_fields(tree)
    else:                            # a kernel before roster_fields
        roster = m.objects.objects_roster(tree)
        rows = [(obj.objectid, obj.type_crc, obj.position, obj.rotation) for obj in roster]
        team = {obj.objectid for obj in roster if obj.has_team_entry}
    if [row[0] for row in rows] != expected:
        return object_roster(data)
    records = m.objects._object_records(tree)
    if len(records) != len(rows):
        return object_roster(data)
    entries = {obj.objectid: obj for obj in previous}
    # Synthesis may regenerate team membership for existing owner types too.
    # These records are collateral changes of the placement, not untouched.
    selected = []
    for index, (objectid, type_crc, position, rotation) in enumerate(rows):
        held = entries.get(objectid)
        if objectid in touched or (held is not None and (
                held.type_crc, held.position, held.rotation, held.has_team_entry) != (
                type_crc, tuple(position), tuple(rotation), objectid in team)):
            touched.add(objectid)
            selected.append(index)
    changed_records = [records[index] for index in selected]
    states = _owner_health(m.objects, tree, records=changed_records)
    decoded = _decoded_object_fields(m.objects, tree, records=changed_records)
    for n, index in enumerate(selected):
        objectid, type_crc, position, rotation = rows[index]
        entries[objectid] = ObjectInfo(
            objectid, type_crc, tuple(position), tuple(rotation),
            objectid in team, *states[n], decoded[n])
    return tuple(entries[row[0]] for row in rows)


def space_extent(tree):
    """Kernel-validated world width/height, centred about (0, 0)."""
    populate = import_kernel_module("ted_populate")
    pre = populate.preflight(tree, kind_assert="space")
    return populate.space_extent(tree, pre.list_root)


# (key, grid): the last decoded height grid and the content it came from.
_HEIGHT_GRID = (None, None)


def _height_grid_key(tree, terrain):
    """What read_height_grid decodes: the grid dimension minis and the
    heightfield payload, as bytes; None when the tree has no single raw
    heightfield or dimension chunk (the decode then runs, and refuses)."""
    cells_path, dims_path = getattr(terrain, "_CELLS_PATH", None), getattr(terrain, "_DIMS_PATH", None)
    if cells_path is None or dims_path is None:
        return None
    cells, dims = tree.find_all(cells_path), tree.find_all(dims_path)
    if len(cells) != 1 or len(dims) != 1:
        return None
    payload = getattr(cells[0].body, "payload", None)
    minis = getattr(dims[0].body, "minis", None)
    if type(payload) is not bytes or minis is None:
        return None
    return tuple((mini.mini_id, bytes(mini.payload)) for mini in minis if mini.mini_id in (0, 1)), payload


def _remember_height_grid(tree, grid, terrain):
    """Keep ``grid``, the decode of ``tree``, for later trees with equal content.

    Only the GUI thread's opens (map open, save) prime it: the autosave
    worker's replays would displace the grid the editor's next move needs."""
    global _HEIGHT_GRID
    if threading.current_thread() is not threading.main_thread():
        return
    key = _height_grid_key(tree, terrain)
    if key is not None:
        _HEIGHT_GRID = (key, grid)


def _height_grid(tree):
    """The kernel's decoded height grid, memoised on the content it decodes.

    The decode walks every cell in Python (about 15 ms on a real land map),
    and a group move or line placement validates each object against it.
    Every save, transform and published parse brings new payload objects
    with, mostly, the same bytes, so the memo compares the bytes (a 250 KB
    compare takes microseconds), not their identity. open_document primes
    it with its own decode. The plane's current heights are applied apart
    (_current_height_grid): brushes edit that plane in place.
    """
    global _HEIGHT_GRID
    terrain = _modules().terrain
    key = _height_grid_key(tree, terrain)
    cached, grid = _HEIGHT_GRID
    if key is not None and cached == key:
        return grid
    grid = _sealed_grid(tree)
    if grid is None:
        grid = terrain.read_height_grid(tree)
    if key is not None:
        _HEIGHT_GRID = (key, grid)
    return grid


_CURRENT_GRID = (None, None, None)


def _current_height_grid(grid, heights, scale):
    """``grid`` with the current terrain plane's world heights, memoised on
    the plane's values (not its identity: brushes edit it in place).

    Building the 62k-float tuple took about 9 ms a call, and a line or
    scatter placement samples every point (14 points: 0.13 s)."""
    from dataclasses import replace
    global _CURRENT_GRID
    key = (heights.dtype.str, heights.shape, heights.tobytes(), scale)
    cached_grid, cached_key, current = _CURRENT_GRID
    if cached_grid is grid and cached_key == key:
        return current
    current = replace(grid, heights=tuple(float(v)*scale for v in heights.ravel()))
    _CURRENT_GRID = (grid, key, current)
    return current


def object_position(tree, heights, x, y, z, *, keep_z=False):
    """Kernel coordinates and bilinear model over the current terrain plane."""
    return object_positions(tree, heights, ((x, y, z),), keep_z=keep_z)[0]


def object_positions(tree, heights, points, *, keep_z=False):
    """object_position of each (x, y, z) in ``points``, in order. The header
    kind, the height grid and the space extent are functions of ``tree``
    alone, so they are read once, at the point where the first per-point
    call would read them: the first refusal is the one those calls raise."""
    import math
    m = _modules()
    frame = None                     # (kind, grid or space extent), read once
    out = []
    for x, y, z in points:
        if not all(math.isfinite(float(v)) for v in (x, y, z)):
            raise WriteRefusal("invalid-position", "Position must be finite")
        if frame is None:
            kind = m.populate.header_kind(tree)
            if kind == "land":
                frame = kind, _height_grid(tree)
            elif kind == "space":
                frame = kind, space_extent(tree)
            else:
                raise WriteRefusal("unsupported-kind", "Unknown map frame")
        kind, held = frame
        if kind == "land":
            grid = held
            # Consult E1 even with Alt: an unverified frame cannot authorize a move.
            m.terrain.world_to_grid(grid, x, y)
            units = m.terrain.CELL_WORLD_UNITS
            x, y = max(0., min(float(x), (grid.width-1)*units)), max(0., min(float(y), (grid.height-1)*units))
            if not keep_z:
                current = _current_height_grid(grid, heights, m.terrain.HEIGHT_SCALE)
                gx, gy = m.terrain.world_to_grid(current, x, y)
                z = m.terrain.sample_height(current, gx, gy)
        else:
            m.populate._check_space_bounds((x, y, z), held)
        out.append((float(x), float(y), float(z)))
    return out


def preflight_object_moves(view, objectids):
    """Use the writer's nonmutating structural, codec and permission checks.

    Absolute land moves have no spatial gate in apply_edits. Their position
    field has no concomitants; resolve_write checks the exact writable payload
    that MoveObject normalizes to. New finite z values are validated at finish.
    No write or whole-file encode/readback is needed before a terrain stamp.
    """
    edit = import_kernel_module("ted_edit")
    for objectid in objectids:
        edit.resolve_write(view, edit.SetField("object.position", {"objectid": objectid}, None), view.kind)


def object_edit(op):
    edit = import_kernel_module("ted_edit")
    if op.kind == "field": return edit.SetField(op.value[0], {"objectid": op.objectid}, op.value[1])
    if op.kind == "delete": return edit.DeleteObject(op.objectid)
    return {"move": edit.MoveObject, "rotate": edit.RotateObject}[op.kind](op.objectid, to=op.value)


_EDIT_KINDS = ("field", "move", "rotate", "delete")
_SYNTHESIS_KINDS = ("place", "duplicate")
# Behaviour leaves outside the 0x4B0 property minis: the Marker Hint (0x482,
# with its first HINT behaviour) and a build pad's Starting Object (0x476
# mini 02), written by the kernel's ted_marker_hints / ted_build_pads. Each
# kind is gated by its own verification flag on the document module until
# the lead's live comparison with the editor (pass54 §5).
_BEHAVIOUR_KINDS = ("marker_hint", "starting_object")
_BEHAVIOUR_GATES = {"marker_hint": ("MARKER_HINT_WRITES_VERIFIED", "marker-hint-unverified",
                                    "Marker hint writes are blocked until verified"),
                    "starting_object": ("STARTING_OBJECT_WRITES_VERIFIED", "starting-object-unverified",
                                        "Starting object writes are blocked until verified")}


def behaviour_gate(kind):
    """Raise the kind's refusal while its live comparison is pending."""
    from . import document
    flag, code, reason = _BEHAVIOUR_GATES[kind]
    if not getattr(document, flag):
        raise WriteRefusal(code, reason)


def _own_object_record(private, objects, objectid):
    """Make the record of ``objectid`` in ``private`` (a kernel CopyOnWrite
    view) wholly private: the object list's path and the record's whole
    subtree, so a writer may change anything inside the record without
    touching the shared read-only parse. Returns False, owning nothing
    more, when the id does not resolve (the writer then refuses it)."""
    from copy import deepcopy
    try:
        index = objects.resolve_objectid(private.tree, objectid)
        record = objects._object_records(private.tree)[index]
    except Exception:
        return False
    private.own_all(objects.OBJECT_LIST_PATH)
    for chunk in private.tree.find_all(objects.OBJECT_LIST_PATH):
        children = getattr(chunk.body, "children", ())
        for position, node in enumerate(children):
            if node is record:
                # A record is a few dozen small nodes; payloads stay shared.
                children[position] = deepcopy(record)
                return True
    return False


def _stage_behaviours(before, group):
    """One encode and one parse for a call's hint or starting-object writes.

    Every op is gated and its value validated by the kernel writer before the
    bytes change; a refusal anywhere in the group leaves ``before`` as it was.
    The writers work on a copy-on-write view of the cached read-only parse
    of ``before`` with each target record made private, instead of a fresh
    parse. The parse of the written bytes is published for the roster, the
    views and the next edit.
    """
    m = _modules(editing=False)
    writers = {"marker_hint": import_kernel_module("ted_marker_hints").set_marker_hint,
               "starting_object": import_kernel_module("ted_build_pads").set_starting_object}
    for op in group:
        behaviour_gate(op.kind)
    private = m.format.CopyOnWrite(parse_readonly(before))
    isolated = all(_own_object_record(private, m.objects, op.objectid) for op in group)
    # An id that does not resolve gets the writer's own refusal, on a fresh
    # parse as before, so the shared parse is never handed to a writer
    # outside a private record.
    tree = private.tree if isolated else m.format.parse(before)
    for op in group:
        try:
            writers[op.kind](tree, op.objectid, op.value[0])
        except ValueError as exc:
            raise WriteRefusal(op.kind.replace("_", "-") + "-invalid", error_message(exc)) from exc
    after = tree.to_bytes()
    if after == before:
        return before
    if isolated:
        _remember_readonly(after, parse_sealed(after, m.format))
    return after


def _object_family(op):
    if isinstance(op, ObjectOperation):
        if op.kind in _EDIT_KINDS: return _EDIT_KINDS
        if op.kind in _SYNTHESIS_KINDS: return _SYNTHESIS_KINDS
        if op.kind in _BEHAVIOUR_KINDS: return _BEHAVIOUR_KINDS
    return None


def _object_groups(operations):
    """Runs of one call's edits, or of one call's placements; else singles."""
    iterator = iter(operations)
    pending = None
    while True:
        op = pending if pending is not None else next(iterator, None)
        pending = None
        if op is None: return
        group = [op]
        family = _object_family(op)
        if family is not None and op.batch is not None:
            for other in iterator:
                if _object_family(other) is not family or other.batch != op.batch:
                    pending = other
                    break
                group.append(other)
        yield group


@lru_cache(maxsize=8)
def _apply_edits_reuses_trees(apply_edits):
    """Whether the kernel's apply_edits takes ``before_tree`` and
    ``return_tree`` (kernel perf/apply-edits-tree-reuse); decided
    once per function object. An older format kernel source lacks them."""
    import inspect
    try:
        parameters = inspect.signature(apply_edits).parameters
    except (TypeError, ValueError):
        return False
    return all(name in parameters and parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
               for name in ("before_tree", "return_tree"))


@lru_cache(maxsize=8)
def _verifies_locally(function, verify_full):
    """Whether the kernel's ``function`` (apply_edits, populate.synthesize)
    takes ``verify`` keyword-only (the local path: length-preserving edits,
    an earlier kernel change; length-changing edits and placement, RT5) and the
    kernel has the ``verify_full`` that completes it; decided once per
    function object."""
    import inspect
    if verify_full is None:
        return False
    try:
        parameter = inspect.signature(function).parameters.get("verify")
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind is inspect.Parameter.KEYWORD_ONLY


_verification = threading.local()


@contextmanager
def full_verification():
    """Stage every edit this thread makes inside the block through the
    kernel's full gates (whole-file re-encode and re-parse), never the local
    path: a replay from a verified checkpoint must produce verified bytes."""
    previous = getattr(_verification, "full", False)
    _verification.full = True
    try:
        yield
    finally:
        _verification.full = previous


def _local_requested(function, edit):
    """Whether ``function`` should take the kernel's local path: only inside
    this thread's ``deferred_staging``, never inside ``full_verification``,
    and only on a kernel whose ``function`` takes ``verify``."""
    return (getattr(_staging, "debts", None) is not None
            and not getattr(_verification, "full", False)
            and _verifies_locally(function, getattr(edit, "verify_full", None)))


def _record_deferred(before, tree, after, after_tree):
    """Record and pin ``after_tree`` (the kernel's tree of ``after``, staged
    from ``before`` and planned on ``tree``) as a ``Deferred`` in this
    thread's collected debts when the kernel deferred its whole-file checks.
    A deferred tree with nobody collecting is refused: only a
    ``deferred_staging`` caller asks for the local path."""
    if not getattr(after_tree, "deferred_verification", False):
        return
    debts = getattr(_staging, "debts", None)
    if debts is None:
        raise WriteRefusal("unverified-edit", "the kernel deferred a whole-file check nobody owns")
    holder = _pin_holder(before, tree)
    debts.append(Deferred(after, after_tree, holder if isinstance(holder, Deferred) else None))


def _apply_edits(before, tree, edits, kind):
    """ted_edit.apply_edits(before, edits, kind) planned on ``tree``, the
    read-only parse of ``before``; returns (after, results, the tree of
    after, or None when there is none to publish).

    The kernel shares ``tree`` read-only instead of parsing ``before`` again
    and returns the tree of the written bytes, which the caller publishes,
    so the next reader does not parse them a third time (about 70 ms each on
    a 5 MB map). Inside ``deferred_staging`` (and outside
    ``full_verification``) every edit asks for the kernel's local path:
    length-preserving edits (moves, rotations, fixed-width fields) are
    spliced into the before bytes (RT3), and length-changing ones (object
    deletes, zone paint and erase, track point adds and deletes, the other
    feature writers) are rebuilt from the edited copy-on-write tree, every
    untouched node a slice of the before bytes (RT5). Every planner refusal
    and semantic postcondition still runs, and the returned tree
    (``deferred_verification`` set) owes the whole-file checks. A script
    the kernel cannot prove locally takes its full path, and then nothing
    is owed. A deferred tree's ``Deferred`` is recorded and pinned before
    this returns; the document builds its verify.PreviewCheck from it and
    runs the checks at idle and before any save. A kernel without those
    parameters gets the plain call: correct, just slower.
    """
    edit = import_kernel_module("ted_edit")
    if not _apply_edits_reuses_trees(edit.apply_edits):
        after, results = edit.apply_edits(before, edits, kind=kind)
        return after, results, None
    options = {"verify": "local"} if _local_requested(edit.apply_edits, edit) else {}
    after, results, after_tree = edit.apply_edits(before, edits, kind=kind, before_tree=tree,
                                                  return_tree=True, **options)
    if after is before:
        return after, results, None
    _record_deferred(before, tree, after, after_tree)
    return after, results, after_tree


def _apply_object_edits(before, tree, edits, kind):
    """_apply_edits without the results: (after, read-back parse or None)."""
    after, _, after_tree = _apply_edits(before, tree, edits, kind)
    return after, after_tree


@paused
def stage_object_operations(before, operations):
    """Apply independent per-call edits together; synthesis stays ordered."""
    m = _modules()
    for group in _object_groups(operations):
        op = group[0]
        tree = parse_readonly(before)
        kind = m.populate.header_kind(tree)
        if op.kind in _EDIT_KINDS:
            if kind == "space":
                for item in group:
                    if item.kind == "move": object_position(tree, None, *item.value)
            before, after_tree = _apply_object_edits(before, tree, [object_edit(item) for item in group], kind)
            if after_tree is not None:
                # The read-back parse of the staged bytes serves the next
                # group, the incremental roster and the views.
                _remember_readonly(before, after_tree)
            continue
        if op.kind in _BEHAVIOUR_KINDS:
            before = _stage_behaviours(before, group)
            continue
        before = _synthesize_objects(before, tree, kind, group)
    return before


def _placement_job(op, validated=None):
    """Validate one place/duplicate op's template and resolve its kernel job.

    ``validated`` (one staging call's dict) holds the templates whose checks
    passed in that call: parse_record and validate_template are functions of
    the template's record bytes, type name and kind and the index's editor
    build, so a later op with the very same template object and build passes
    them as well (a line of 14 placements validated one template 14 times)."""
    m = _modules()
    if op.kind not in _SYNTHESIS_KINDS:
        raise WriteRefusal("unsupported-operation", f"Unknown object operation {op.kind}")
    if op.in_map:
        from .templates import IN_MAP_DUPLICATE_VERIFIED, IN_MAP_NOTICE
        if not IN_MAP_DUPLICATE_VERIFIED:
            raise WriteRefusal("in-map-duplicate-unverified", IN_MAP_NOTICE)
    templates = import_kernel_module("ted_templates")
    if op.index.editor_build != templates.E2_PROVEN_EDITOR_BUILD:
        raise WriteRefusal("editor-build", "Template index differs from the E2-proven build")
    key = (id(op.template), op.index.editor_build)
    if validated is None or validated.get(key) is not op.template:
        parsed, record = templates.parse_record(op.template.record_bytes)
        templates.validate_template(parsed, record, op.template.type_name, op.template.kind,
                                    op.index.editor_build, templates.E2_PROVEN_EDITOR_BUILD)
        if validated is not None:
            validated[key] = op.template
    plan = m.populate.validate_plan({"schema": m.populate.PLAN_SCHEMA_ID,
        "placements": [{"type": op.template.type_name, "at": list(op.value[:2]),
                        "z": op.value[2], "rotate": list(op.value[3:])}]})
    return m.populate.resolve_plan(plan)[0]


def _synthesize_objects(before, tree, kind, ops):
    """Place/duplicate in order, with one kernel call per run of agreeing ops.

    One call places a run exactly as one call per op would when the map's
    team classes all have records (the kernel's table_classes_have_records)
    and the run's template indexes agree on every name they share; any
    other op runs alone. Validation stays per op and in order: a refusal
    surfaces only after the ops before it were staged, as before. Each
    staged tree (the kernel gates' fresh parse, or the local path's
    re-spanned view) is published read-only for the next run and the
    incremental roster.

    Inside ``deferred_staging`` (outside ``full_verification``) a kernel
    whose synthesize takes ``verify`` (RT5) builds the staged bytes from the
    edited copy-on-write view of ``tree`` instead of re-encoding and
    re-parsing the map; both of its gates still run. When it deferred the
    whole-file checks, the staged tree is recorded and pinned as a
    ``Deferred``, exactly as _apply_edits records an edit's. An older kernel
    gets the plain call.
    """
    m = _modules()
    batchable = m.populate.table_classes_have_records(tree)
    run, merged, validated = [], {}, {}
    options = {"verify": "local"} if _local_requested(m.populate.synthesize, m.edit) else {}

    def flush():
        nonlocal before, tree
        if not run: return
        index = run[0][0].index
        if any(op.index is not index for op, _ in run):
            index = type(index)(index.editor_build, dict(merged))
        staged = m.populate.synthesize(before, [job for _, job in run], index,
                                       kind_assert=kind, dry_run=False, tree=tree, **options)
        if [placed.objectid for placed in staged.placed] != [op.objectid for op, _ in run]:
            raise WriteRefusal("object-id-conflict", "Kernel allocation differs from the displayed id")
        _record_deferred(before, tree, staged.staged_bytes, staged.staged_tree)
        before, tree = staged.staged_bytes, _remember_readonly(staged.staged_bytes, staged.staged_tree)
        run.clear()
        merged.clear()

    for op in ops:
        try:
            job = _placement_job(op, validated)
        except Exception:
            flush()
            raise
        templates = op.index.templates
        alone = not batchable or op.template.type_name not in templates
        if alone or (run and op.index is not run[-1][0].index and any(
                merged.get(name, template) != template for name, template in templates.items())):
            flush()
        if not run or op.index is not run[-1][0].index:
            merged.update(templates)
        run.append((op, job))
        if alone:
            flush()
    flush()
    return before


@dataclass(frozen=True)
class MapTransformOperation:
    """Whole-map intent replayed against the current staged terrain."""
    kind: str
    dx: int = 0
    dy: int = 0
    angle: float = 0.
    move_tracks: bool = False
    move_decals: bool = False
    width_patches: int = 1
    height_patches: int = 1
    hmin: float = 0.
    hmax: float = 0.
    red: bytes = b""
    red_width: int = 0
    red_height: int = 0
    extent_world_units: tuple[float, float] | None = None
    reference_range: tuple[float, float] | None = None

    def __post_init__(self):
        # Intent must own its pixels even if a caller supplies a mutable buffer.
        object.__setattr__(self, "red", bytes(self.red))


def height_range(raw):
    """Height Map Min/Max in world units, through the format kernel."""
    module = import_kernel_module("ted_heightmap")
    try:
        return module.height_range(raw)
    except module.HeightmapRefusal as exc:
        raise WriteRefusal("heightmap-refused", error_message(exc)) from exc


def export_heights(raw):
    """Normalized uint8 red rows, with the highest terrain Y row first."""
    module = import_kernel_module("ted_heightmap")
    try:
        return module.export_heights(raw)
    except module.HeightmapRefusal as exc:
        raise WriteRefusal("heightmap-refused", error_message(exc)) from exc


def _recompute_heights_from_range(module: ModuleType, before: bytes,
                                  operation: MapTransformOperation) -> bytes:
    if operation.reference_range is None:
        return module.recompute_heights(before, operation.hmin, operation.hmax)
    # The external public API rescans extrema. Reuse its verified byte writer
    # and object reseating with our retained reference range instead.
    tree: Any
    grid: Any
    tree, grid = module._land(before)
    low: np.float32
    high: np.float32
    low, high = map(np.float32, operation.reference_range)
    span: np.float32 = np.float32(high - low)
    new_low: np.float32 = np.float32(operation.hmin)
    new_span: np.float32 = np.float32(max(operation.hmin, operation.hmax) - new_low)
    samples: list[int] = []
    for sample in grid.s16_values:
        height: np.float32 = np.float32(np.float32(sample) * np.float32(module.ted_terrain.HEIGHT_SCALE))
        fraction: np.float32 = np.float32(0) if span == 0 else np.float32(np.float32(height-low) / span)
        samples.append(module._sample_to_s16(np.float32(np.float32(fraction*new_span) + new_low)))
    return module._write(before, tree, grid, samples)


def stage_map_transform(before, operation):
    if operation.kind in ("reset_passability", "convert_water"):
        module = import_kernel_module("ted_passreset")
        try:
            return getattr(module, operation.kind)(before), []
        except module.PassResetRefusal as exc:
            raise WriteRefusal("passability-refused", error_message(exc)) from exc
    if operation.kind in ("heightmap_load", "heightmap_recompute"):
        module = import_kernel_module("ted_heightmap")
        try:
            if operation.kind == "heightmap_load":
                width, height = operation.red_width, operation.red_height
                if (not isinstance(width, int) or not isinstance(height, int)
                        or width < 2 or height < 2 or len(operation.red) != width * height):
                    raise module.HeightmapRefusal("invalid-image",
                        "Red channel must match its image dimensions, with at least 2 rows and columns")
                rows = np.frombuffer(operation.red, dtype=np.uint8).reshape(height, width)
                staged = module.import_heights(before, rows, operation.hmin, operation.hmax)
            else:
                staged = _recompute_heights_from_range(module, before, operation)
            return staged, []
        except module.HeightmapRefusal as exc:
            raise WriteRefusal("heightmap-refused", error_message(exc)) from exc
    if operation.kind == "resize":
        canvas = import_kernel_module("ted_canvas")
        try:
            if operation.extent_world_units is not None:
                return canvas.resize_space(before, operation.extent_world_units), []
            return canvas.resize_land(before, (operation.width_patches, operation.height_patches)), []
        except canvas.CanvasRefusal as exc:
            raise WriteRefusal("resize-refused", error_message(exc)) from exc
    tree = import_kernel_module("ted_format").parse(before)
    deleted = []
    try:
        if operation.kind == "shift":
            import_kernel_module("ted_shift").shift_map(
                tree, operation.dx, operation.dy,
                with_tracks=operation.move_tracks, with_decals=operation.move_decals)
        elif operation.kind == "rotate":
            report = import_kernel_module("ted_rotate").rotate_map(tree, operation.angle, light="bake")
            deleted = list(report.deleted_object_ids)
        else:
            raise WriteRefusal("unsupported-operation", f"Unknown map transform {operation.kind}")
    except ValueError as exc:
        raise WriteRefusal(f"{operation.kind}-refused", str(exc)) from exc
    return tree.to_bytes(use_cache=False), deleted


@dataclass(frozen=True)
class MaterialSetOperation:
    """Whole layer-list replacement, owning the imported material bytes."""
    tem: bytes

    def __post_init__(self):
        object.__setattr__(self, "tem", bytes(self.tem))


def _material_set_call(name, raw, *args):
    module = import_kernel_module("ted_materialsets")
    try:
        return getattr(module, name)(raw, *args)
    except module.MaterialSetRefusal as exc:
        raise WriteRefusal("material-set-refused", error_message(exc)) from exc


def export_tem(raw) -> bytes:
    """Export the current whole material list through the kernel."""
    return _material_set_call("export_tem", raw)


@dataclass(frozen=True)
class EnvironmentOperation:
    """Environment record intent, owning any imported set bytes."""
    kind: str
    index: int | None = None
    tee: bytes = b""
    name: str = ""

    def __post_init__(self):
        object.__setattr__(self, "tee", bytes(self.tee))


def _environment_call(name, raw, *args):
    module = import_kernel_module("ted_envsets")
    try:
        return getattr(module, name)(raw, *args)
    except module.EnvSetRefusal as exc:
        raise WriteRefusal("environment-refused", error_message(exc)) from exc


def stage_environment_operation(before: bytes, op: EnvironmentOperation) -> bytes:
    """Dry-apply a record operation through the kernel's writer and gates."""
    if op.kind == "rename":
        return _rename_environment(before, op.index, op.name)
    if op.kind == "select":
        return _environment_call("select_env", before, op.index)
    if op.kind in ("load_tee", "merge_tee"):
        return _environment_call(op.kind, before, op.tee)
    name = {"add": "add_env", "remove": "remove_env", "mirror_sun": "mirror_sun"}.get(op.kind)
    if name is None:
        raise WriteRefusal("environment-refused", f"Unknown environment operation {op.kind}")
    return _environment_call(name, before)


def _rename_environment(before: bytes, index: int | None, name: str) -> bytes:
    """Dialog 134 Current edits only env mini 0x14 (inventory section 18).

    Keep this adapter writer until the external registry exposes env.name.
    The kernel still owns string encoding, parsing and serialization.
    """
    fmt: ModuleType = import_kernel_module("ted_format")
    registry: ModuleType = import_kernel_module("ted_fields")
    spec: Any = registry.REGISTRY["env.name"]
    tree: Any = fmt.parse(before)
    if tree.to_bytes(use_cache=False) != before:
        raise WriteRefusal("environment-refused", "Environment rename requires a lossless map")
    records: list[Any] = [record for placement in spec.paths for record in tree.find_all(placement.path)]
    is_valid_environment_index: bool = (isinstance(index, int) and not isinstance(index, bool)
                                        and 0 <= index < len(records))
    if not is_valid_environment_index:
        raise WriteRefusal("environment-refused", "Environment index must be in range")
    payload: bytes = spec.codec.encode(name)
    if len(payload) > ENVIRONMENT_NAME_MAX_PAYLOAD_BYTES:
        raise WriteRefusal("environment-refused", f"Environment name exceeds {ENVIRONMENT_NAME_MAX_PAYLOAD_BYTES} payload bytes")
    names: list[Any] = [mini for mini in records[index].body.minis if mini.mini_id == spec.mini_id]
    if len(names) != 1:
        raise WriteRefusal("environment-refused", "Environment must have exactly one name mini")
    previous_payload: bytes = names[0].payload
    names[0].payload = payload
    result: bytes = tree.to_bytes(use_cache=False)
    checked: Any = fmt.parse(result)
    checked_records: list[Any] = [record for placement in spec.paths for record in checked.find_all(placement.path)]
    checked_names: list[Any] = [mini for mini in checked_records[index].body.minis if mini.mini_id == spec.mini_id]
    if len(checked_names) != 1 or checked_names[0].payload != payload:
        raise WriteRefusal("environment-refused", "Environment name readback failed")
    # Reverting just the fresh name must restore every original byte, including unknown minis.
    checked_names[0].payload = previous_payload
    if checked.to_bytes(use_cache=False) != before:
        raise WriteRefusal("environment-refused", "Environment rename changed unrelated bytes")
    return result


def env_count(raw):
    """Read the available environment record count through the kernel."""
    return _environment_readonly(raw)[0]


def current_env(raw):
    """Read the map's current environment index through the kernel."""
    return _environment_readonly(raw)[1]


def _environment_readonly(raw):
    """Read both values from one immutable parse, using kernel validators.

    ted_envsets._open is a writer gate: it parses and forces a whole-map
    round-trip before validating these same records. Our parsed source is
    unmodified, so display reads only need its structural checks. Writers
    continue to use the kernel's full round-trip and fresh-parse gates.
    """
    module = import_kernel_module("ted_envsets")
    try:
        if not isinstance(raw, (bytes, module.TedFile)):
            raise module.EnvSetRefusal("invalid-arguments", "map must be bytes")
        tree = parse_readonly(raw) if isinstance(raw, bytes) else raw
        cached = getattr(tree, "_tededit_environment", None)
        if cached is not None:
            return cached
        kind = module.ted_populate.header_kind(tree)
        if kind not in ("land", "space"):
            raise module.EnvSetRefusal("unsupported-kind", "Environment Set requires land or space")
        if kind == "space":
            for path, body in ((module._LIST, module.ChunkBody), (module._MARKER, module.RawBody),
                               (module._ENV + (("c", 2),), module.RawBody)):
                try:
                    module._one(tree, path, body)
                except module.EnvSetRefusal as exc:
                    raise module.EnvSetRefusal(
                        "unsupported-kind", "space map lacks the supported environment paths") from exc
        records = module._records(module._one(tree, module._LIST, module.ChunkBody))
        marker = module._one(tree, module._MARKER, module.RawBody)
        offset = module._marker_cell(marker)
        index = module.struct.unpack_from("<I", marker.body.payload, offset)[0]
        if index >= len(records):
            raise module.EnvSetRefusal("structure-ambiguous", "current environment index is out of range")
        tree._tededit_environment = len(records), index
        return tree._tededit_environment
    except module.ted_populate.PopulateRefusal as exc:
        refusal = module.EnvSetRefusal(exc.error_class, str(exc))
        raise WriteRefusal("environment-refused", error_message(refusal)) from exc
    except module.TedParseError as exc:
        refusal = module.EnvSetRefusal("parse-error", str(exc))
        raise WriteRefusal("environment-refused", error_message(refusal)) from exc
    except module.EnvSetRefusal as exc:
        raise WriteRefusal("environment-refused", error_message(exc)) from exc


def export_tee(raw):
    """Export the exact environment record list through the kernel."""
    return _environment_call("export_tee", raw)


@dataclass(frozen=True)
class PlaneOperation:
    """A brush's sample window, for replay in order with settings/objects."""
    name: str
    rows: tuple[int, int]
    columns: tuple[int, int]
    values: bytes


@paused
def stage_operations(before, operations, *, feature_results=None):
    """Replay field, environment, object, feature, plane and map intents in commit order.

    Separate edits allow repeated fields and shared concomitants (e.g. wind)
    without making a single overlapping kernel plan.
    """
    edit = import_kernel_module("ted_edit")
    fmt = import_kernel_module("ted_format")
    from .features import FeatureOperation, stage
    held = None     # (bytes, their proven parse) from the last brush window's staging
    for group in _object_groups(operations):
        op = group[0]
        if isinstance(op, ObjectOperation):
            before = stage_object_operations(before, group)
        elif isinstance(op, MaterialSetOperation):
            before = _material_set_call("load_tem", before, op.tem)
        elif isinstance(op, EnvironmentOperation):
            before = stage_environment_operation(before, op)
        elif isinstance(op, MapTransformOperation):
            before, _ = stage_map_transform(before, op)
        elif isinstance(op, FeatureOperation):
            before = stage(before, [op], results=feature_results)
        elif isinstance(op, PlaneOperation):
            # The plane open_document would read (terrain_planes), from the
            # previous window's proven parse or the bytes' read-only parse:
            # no roster or feature decode, and no parse of bytes already
            # parsed. The grid decode skips the memo: a worker's replay must
            # not displace the grid the editor's next move needs.
            tree = (held[1] if held is not None and held[0] is before
                    else _staging_tree(before, fmt, writes=False))
            plane = _tree_planes(tree, _decoded_height_grid)[op.name].copy()
            rows, columns = slice(*op.rows), slice(*op.columns)
            shape = (op.rows[1] - op.rows[0], op.columns[1] - op.columns[0])
            plane[rows, columns] = np.frombuffer(op.values, dtype=plane.dtype).reshape(shape)
            before, tree = _stage_document(before, {op.name: plane}, False, tree)
            held = None if tree is None else (before, tree)
        elif isinstance(op, edit.SetField):
            before, _ = edit.apply_edits(before, [op], kind=document_kind_of(before))
        else:
            before = stage_object_operations(before, [op])
    return before


@paused
def stage_operations_from(checkpoint, before, operations):
    """stage_operations(before, operations), resuming from an earlier replay.

    checkpoint is the (before, operations, staged) a previous call returned,
    or None. The replay is a left fold over _object_groups, so when these
    operations extend the checkpoint's on a group boundary only the rest is
    staged: the bytes are the same, and a save after one edit no longer
    replays every edit since the map was opened. Returns (staged, checkpoint).
    """
    operations = tuple(operations)
    # A replay starts from verified bytes (an open, a save or an earlier
    # replay) and must end on verified bytes: what it returns is written,
    # kept as the next replay's checkpoint or adopted as a verified preview.
    # So none of its edits takes the local path.
    with full_verification():
        if checkpoint is not None:
            base, prefix, staged = checkpoint
            if (base is before and len(prefix) <= len(operations)
                    and all(a is b for a, b in zip(prefix, operations))
                    and _group_boundary(operations, len(prefix))):
                if len(prefix) < len(operations):
                    staged = stage_operations(staged, operations[len(prefix):])
                return staged, (before, operations, staged)
        staged = stage_operations(before, operations)
    return staged, (before, operations, staged)


def _group_boundary(operations, index):
    end = 0
    for group in _object_groups(operations):
        if end >= index:
            break
        end += len(group)
    return end == index
