"""Read-only access to a mapper's game install; no game assets are bundled.

Virtual paths are returned as uppercase, slash-separated DATA/... paths. Each
install's loose tree wins over its ordered MEGs. A sibling GameData install is
a fallback beneath all of the selected install's files.
"""

from __future__ import annotations

import atexit
import fnmatch
from collections.abc import Iterable
from contextvars import ContextVar
import hashlib
import json
import logging
from math import inf
import os
from pathlib import Path
import re
import struct
import tempfile
import threading
from time import monotonic
from types import MappingProxyType, ModuleType
from typing import Any
import xml.etree.ElementTree as ET
import zlib

from .definitions import parsed_xml
from .kernel import KernelNotFound, import_kernel_module

DEFAULT_STEAM_ROOT = Path("C:/Program Files (x86)/Steam")
_GAME_FOLDER = Path("steamapps/common/Star Wars Empire at War")
_LOG = logging.getLogger(__name__)
_PATCH_MEGS = ("patch.meg", "patch2.meg", "64patch.meg")
background_ready = ContextVar("game_data_background_ready", default=None)
# How long an instance trusts an archive's last size/mtime check.
ARCHIVE_RECHECK_SECONDS = 1.0
# How long after a new content hash its memo file is rewritten.
HASH_MEMO_WRITE_DELAY = 2.0
_HASH_MEMO_LIMIT = 4096

SKYDOME_CHOICE_FIELDS: dict[str, tuple[str, str]] = {
    "landprimaryskydome": ("land", "env.skydome_primary"),
    "landsecondaryskydome": ("land", "env.skydome_secondary"),
    "spaceprimaryskydome": ("space", "env.skydome_primary"),
    "spacesecondaryskydome": ("space", "env.skydome_secondary"),
}


def load_environment_choices(game_data: GameData) -> dict[tuple[str, str], tuple[str, ...]]:
    """Build Nature suggestions on a worker using registered, first-winning game definitions."""
    choices: dict[tuple[str, str], list[str]] = {key: [] for key in SKYDOME_CHOICE_FIELDS.values()}
    name: str
    element: Any
    for name, element in parsed_xml(game_data).definitions.items():
        key: tuple[str, str] | None = SKYDOME_CHOICE_FIELDS.get(element.tag.casefold())
        if key is not None:
            choices[key].append(name)
    scenarios: list[str] = []
    try:
        weather_xml: bytes = game_data.read("DATA/XML/WEATHERSCENARIOS.XML")
    except FileNotFoundError:
        # A partial install may offer skies without a weather scenario table.
        weather_xml = b"<WeatherScenarios/>"
    parser: ModuleType = import_kernel_module("xml_tolerant")
    root: Any
    root, _warnings = parser.parse_bytes(weather_xml)
    for element in root.children:
        if element.tag.casefold() != "weather_scenario":
            continue
        name: str = next((value.strip().upper() for key, value in element.attrib.items()
                          if key.casefold() == "name"), "")
        if name:
            scenarios.append(name)
    choices["land", "env.weather_scenario"] = scenarios
    return {key: tuple(sorted(set(names))) for key, names in choices.items()}


def _wait_for_background():
    gate = background_ready.get()
    if gate is not None:
        gate.wait()


def _packed_key(name: str) -> str:
    """_path() for an archive entry name, skipping the checks a plain name passes."""
    key = name.replace("\\", "/").upper()
    if (key.startswith("DATA/") and not key.endswith("/") and ".." not in key and ":" not in key
            and "//" not in key and "/./" not in key):
        return key
    return _path(name)


def _read_archive_table(path: Path) -> dict:
    """Virtual path -> entry for one MEG, reading only its name and file tables.

    The kernel parser checks the tables against the bytes it is given and does
    not touch the data region, so it accepts a prefix that holds the header. A
    V1 header is 8 + sum(2 + len(name)) + 20 * count bytes; the first guess
    allows 60 bytes per entry and doubles while the parser reports a truncated
    table, until the file ends. Any other refusal (encrypted, v2/v3, bad
    names) is raised at once.
    """
    meg = import_kernel_module("meg_format")
    size = path.stat().st_size
    with open(path, "rb") as stream:
        head = stream.read(8)
        if len(head) < 8:
            raise meg.MegError(f"too small to be a MEG ({len(head)} bytes)")
        count = struct.unpack_from("<I", head, 4)[0]
        wanted = min(size, 8 + 60 * count)
        prefix = head + stream.read(wanted - 8)
        while True:
            try:
                archive = meg.parse(prefix)
                break
            except meg.MegError as exc:
                if len(prefix) >= size or not str(exc).startswith("truncated"):
                    raise
                prefix += stream.read(len(prefix))
    table = {}
    for entry in archive.entries:
        table[_packed_key(entry.name)] = entry
    return table


class ArchiveChanged(OSError):
    """The archive on disk is no longer the version its table was read from."""


class _Archive:
    """The process-wide table of one archive version; readers seek into the file."""

    __slots__ = ("path", "freshness", "_table", "_lock")

    def __init__(self, path: Path, freshness):
        self.path = path
        self.freshness = freshness
        self._table = None
        self._lock = threading.Lock()

    def table(self) -> dict:
        if self._table is None:
            with self._lock:
                if self._table is None:
                    _wait_for_background()
                    self._table = _read_archive_table(self.path)
        return self._table

    def read(self, entry) -> bytes:
        """Entry bytes; ArchiveChanged when the file was rewritten after this table was read."""
        with open(self.path, "rb") as stream:
            stat = os.fstat(stream.fileno())
            if (stat.st_size, stat.st_mtime_ns) != self.freshness:
                raise ArchiveChanged(f"{self.path.name} changed on disk since its table was read")
            stream.seek(entry.offset)
            data = stream.read(entry.size)
        if len(data) != entry.size:
            meg = import_kernel_module("meg_format")
            raise meg.MegError(f"entry '{entry.name}' claims bytes {entry.offset}-{entry.offset + entry.size} "
                               f"but {self.path.name} ends at {entry.offset + len(data)}")
        return data


_ARCHIVES: dict[str, _Archive] = {}
_ARCHIVES_LOCK = threading.Lock()


def _shared_archive(path: Path, freshness) -> _Archive:
    """One table per (archive path, size, mtime) for every GameData in the process."""
    key = os.path.normcase(str(path))
    with _ARCHIVES_LOCK:
        record = _ARCHIVES.get(key)
        if record is None or record.freshness != freshness:
            record = _ARCHIVES[key] = _Archive(path, freshness)
    return record


def forget_archives():
    """Drop every shared archive table (tests; a stale table is never served)."""
    with _ARCHIVES_LOCK:
        _ARCHIVES.clear()


def _read_json_dict(path: Path) -> dict:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


class _HashMemo:
    """One cache dir's content-hash memo, held in memory and written back a while after it grows.

    The file is read once per process; a write merges the file's current
    entries first, so another process's hashes survive, and keeps the newest
    _HASH_MEMO_LIMIT. Losing a racing writer's entries only costs rehashing.
    """

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._entries = None
        self._dirty = False
        self._timer = None

    def _loaded(self) -> dict:
        if self._entries is None:
            self._entries = _read_json_dict(self.path)
        return self._entries

    def get(self, key: str) -> str | None:
        with self._lock:
            return self._loaded().get(key)

    def put(self, key: str, digest: str):
        with self._lock:
            self._loaded()[key] = digest
            self._dirty = True
            if self._timer is None:
                self._timer = threading.Timer(HASH_MEMO_WRITE_DELAY, self.flush)
                self._timer.daemon = True
                self._timer.start()

    def flush(self):
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if not self._dirty:
                return
            merged = _read_json_dict(self.path)
            merged.update(self._entries)
            self._entries = dict(list(merged.items())[-_HASH_MEMO_LIMIT:])
            self._dirty = False
            temporary = None
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                                 suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    json.dump(self._entries, stream)
                temporary.replace(self.path)
            except OSError:
                self._dirty = True
                _LOG.debug("Cannot write content-hash memo", exc_info=True)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)


_HASH_MEMOS: dict[str, _HashMemo] = {}
_HASH_MEMOS_LOCK = threading.Lock()


def _hash_memo(path: Path) -> _HashMemo:
    key = os.path.normcase(str(path))
    with _HASH_MEMOS_LOCK:
        memo = _HASH_MEMOS.get(key)
        if memo is None:
            memo = _HASH_MEMOS[key] = _HashMemo(path)
    return memo


def flush_hash_memos():
    """Write every memo that grew since its last write (exit, tests)."""
    with _HASH_MEMOS_LOCK:
        memos = list(_HASH_MEMOS.values())
    for memo in memos:
        memo.flush()


atexit.register(flush_hash_memos)


def _child(folder: Path, name: str) -> Path | None:
    if folder.is_dir():
        return next((p for p in sorted(folder.iterdir()) if p.name.casefold() == name.casefold()), None)
    return None


def find_game_roots() -> list[Path]:
    """Find existing FoC installs and base-game fallback folders, in priority order."""
    candidates = []
    configured = os.environ.get("TEDEDIT_GAME")
    if configured:
        candidates.append(Path(configured).expanduser())
    libraries = [DEFAULT_STEAM_ROOT]
    vdf = DEFAULT_STEAM_ROOT / "steamapps/libraryfolders.vdf"
    if vdf.is_file():
        text = vdf.read_text(encoding="utf-8", errors="replace")
        # Current VDFs use "path"; older VDFs use numbered string entries.
        for path in re.findall(r'"(?:path|\d+)"\s*"([^"\r\n]+)"', text, re.I):
            libraries.append(Path(path.replace("\\\\", "\\")))
    for library in libraries:
        game = library / _GAME_FOLDER
        candidates.extend((game / "corruption", game / "GameData"))
    roots = []
    seen = set()
    for candidate in candidates:
        data = _child(candidate, "Data")
        key = str(candidate.resolve()).casefold()
        if data is not None and data.is_dir() and key not in seen:
            roots.append(candidate.resolve())
            seen.add(key)
    return roots


def _path(path: str) -> str:
    parts = str(path).replace("\\", "/").split("/")
    if any(part == ".." or ":" in part for part in parts) or parts[0] == "":
        raise ValueError(f"Expected a relative game-data path: {path!r}")
    parts = [part for part in parts if part not in ("", ".")]
    if not parts or parts[0].upper() != "DATA":
        parts.insert(0, "DATA")
    return "/".join(parts).upper()


def _walk_loose_files(data: Path) -> dict[str, Path]:
    paths: list[Path] = []
    for path in data.rglob("*"):
        _wait_for_background()
        paths.append(path)
    loose: dict[str, Path] = {}
    for path in sorted(paths):
        _wait_for_background()
        if path.is_file():
            loose[_path("Data/" + path.relative_to(data).as_posix())] = path
    return loose


class LooseWalks:
    """Share a read-only loose-file listing per Data folder among workers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._folders: dict[Path, MappingProxyType[str, Path]] = {}

    def get_or_walk(self, data: Path) -> MappingProxyType[str, Path]:
        # One lock for every folder: the first job walks, later jobs wait for
        # its listing instead of walking the same tree in parallel.
        with self._lock:
            if data not in self._folders:
                self._folders[data] = MappingProxyType(_walk_loose_files(data))
            return self._folders[data]


class GameData:
    """A lazy virtual filesystem with a fresh loose-file walk by default.

    Missing reads raise FileNotFoundError. A MEG's file table is read when a
    lookup first needs it and shared by every instance in the process, keyed by
    the archive's path, size and mtime; reads seek into the archive, so no
    instance holds an archive's bytes.
    Retail patches mount by default; ``patches=False`` gives the editor's view.
    ``mods`` mount above both game installs in list order (last wins), each
    with its own loose tree and ordered MEGs.
    ``loose_walks`` can share the loose-file listings across related jobs.
    ``collisions`` records (CRC, kept name, other name) from type-name
    indexing: two different names with one CRC.
    """

    def __init__(
        self, root: str | Path, *, patches: bool = True, mods: Iterable[str | Path] | None = None,
        cache_root: str | Path | None = None, loose_walks: LooseWalks | None = None,
    ) -> None:
        _wait_for_background()
        self.root = Path(root).expanduser().resolve()
        self.mods = tuple(Path(mod).expanduser().resolve() for mod in (mods or ()))
        self._patches = patches
        self.cache_root = Path(cache_root) if cache_root is not None else _cache_dir()
        data = _child(self.root, "Data")
        if data is None or not data.is_dir():
            raise FileNotFoundError(f"No Data directory in {self.root}")
        self.collisions: list[tuple[int, str, str]] = []
        # Archive path -> the shared _Archive this instance last resolved, and
        # when its size and mtime were last checked.
        self._archives: dict[Path, _Archive] = {}
        self._archive_checks: dict[Path, float] = {}
        self._layers = []
        # Published by the install worker, never populated by a UI refresh.
        self.cached_paths = frozenset()
        self.texture_catalog = None
        self.track_textures = ()
        fallback = _child(self.root.parent, "GameData")
        roots = [self.root]
        if self.root.name.casefold() == "corruption" and fallback is not None and fallback.resolve() != self.root:
            fallback_data = _child(fallback, "Data")
            if fallback_data is not None and fallback_data.is_dir():
                roots.insert(0, fallback.resolve())
        # Mods are whole layers above both installs; the last mod wins, including
        # its packed files over lower layers' loose files.
        roots.extend(self.mods)
        self.layer_roots = tuple(roots)     # parallel to _layers, lowest first
        for layer in roots:
            data = _child(layer, "Data")
            if data is None or not data.is_dir():
                raise FileNotFoundError(f"No Data directory in {layer}")
            loose = _walk_loose_files(data) if loose_walks is None else loose_walks.get_or_walk(data)
            manifest = loose.get("DATA/MEGAFILES.XML")
            if manifest is not None:
                tree = ET.fromstring(manifest.read_bytes())
                megs = []
                for element in tree.iter():
                    name = (element.text or "").strip()
                    if name.lower().endswith(".meg"):
                        meg = loose.get(_path(name))
                        if meg is not None and meg.name.casefold() not in _PATCH_MEGS:
                            megs.append(meg)
            else:
                megs = sorted((p for p in loose.values()
                               if p.parent == data and p.suffix.lower() == ".meg"
                               and p.name.casefold() not in _PATCH_MEGS),
                              key=lambda p: (p.name.casefold(), p.name))
            # Retail patches mount after every manifest MEG, in this fixed order.
            if self.patches:
                for name in _PATCH_MEGS:
                    meg = loose.get(_path(name))
                    if meg is not None:
                        megs.append(meg)
            self._layers.append((loose, megs))

    @property
    def patches(self) -> bool:
        """Whether retail patch archives are mounted (False for the editor view)."""
        return self._patches

    def _archive_index(self, path: Path) -> dict:
        """Virtual path -> entry for one archive, re-checked on disk every ARCHIVE_RECHECK_SECONDS.

        A lookup walks every archive above its winner, and fingerprinting makes
        thousands of lookups a second, so each instance trusts a stat for a
        short while instead of repeating it per lookup.
        """
        _wait_for_background()
        record = self._archives.get(path)
        now = monotonic()
        if record is None or now - self._archive_checks.get(path, -inf) >= ARCHIVE_RECHECK_SECONDS:
            stat = path.stat()
            freshness = (stat.st_size, stat.st_mtime_ns)
            if record is None or record.freshness != freshness:
                record = self._archives[path] = _shared_archive(path, freshness)
            self._archive_checks[path] = now
        return record.table()

    def identity(self) -> tuple[str, tuple[str, ...]]:
        return str(self.root), tuple(str(mod) for mod in self.mods)

    def source_fingerprint(self, path) -> str | None:
        source = self._source(_path(path))
        if source is None:
            return None
        file, entry = source
        if entry is None:
            stat = file.stat()
            record = ('loose', str(file), stat.st_size, stat.st_mtime_ns)
        else:
            record = ('meg', str(file), entry.offset, entry.size)
        return json.dumps(record, separators=(',', ':'))

    def content_hash(self, path) -> str | None:
        """Hash winning bytes, keyed by the source's current metadata in the memo."""
        record = self.source_fingerprint(path)
        if record is None:
            return None
        source, entry = self._source(_path(path))
        stat = source.stat()
        memo_key = hashlib.sha256(json.dumps(
            (record, str(source), stat.st_size, stat.st_mtime_ns),
            separators=(',', ':')).encode('utf-8')).hexdigest()
        memo = _hash_memo(self.cache_root / 'content-hashes.json')
        digest = memo.get(memo_key)
        if digest is None:
            digest = hashlib.sha256(self.read(path)).hexdigest()
            memo.put(memo_key, digest)
        return digest

    def _source(self, key: str):
        for loose, megs in reversed(self._layers):
            if key in loose:
                return loose[key], None
            for meg in reversed(megs):
                entry = self._archive_index(meg).get(key)
                if entry is not None:
                    return meg, entry
        return None

    def source_layer(self, path: str) -> Path | None:
        """The install or mod folder whose files supply ``path`` (the winning
        layer: a loose file or one of its MEGs), or None when none has it."""
        key = _path(path)
        for root, (loose, megs) in zip(reversed(self.layer_roots), reversed(self._layers)):
            if key in loose or any(key in self._archive_index(meg) for meg in megs):
                return root
        return None

    def exists(self, path: str) -> bool:
        return self._source(_path(path)) is not None

    def cached_exists(self, path: str) -> bool:
        """Availability-only lookup; an unindexed install has no known files."""
        return _path(path) in self.cached_paths

    def cache_ui_catalogs(self):
        """Build immutable UI snapshots on the install worker before delivery."""
        self.cached_paths = frozenset(self.list())
        textures = tuple(path for path in self.cached_paths if path.startswith("DATA/ART/TEXTURES/"))
        self.texture_catalog = frozenset(Path(path).stem.casefold() for path in textures
                                        if Path(path).suffix.casefold() in (".dds", ".tga"))
        self.track_textures = tuple(sorted({Path(path).stem + ".tga" for path in textures
                                           if Path(path).name.casefold().startswith("w_")}))

    def read(self, path: str) -> bytes:
        _wait_for_background()
        key = _path(path)
        for retry in (False, True):
            source = self._source(key)
            if source is None:
                raise FileNotFoundError(path)
            file, entry = source
            if entry is None:
                return file.read_bytes()
            try:
                return self._archives[file].read(entry)
            except ArchiveChanged:
                if retry:
                    raise
                # A rewrite inside the recheck window: stat every archive again and look up afresh.
                self._archive_checks.clear()

    def loose_path(self, path: str) -> Path | None:
        """Physical path if the winning source is loose, otherwise None."""
        source = self._source(_path(path))
        return source[0] if source is not None and source[1] is None else None

    def list(self, glob: str = "DATA/*") -> list[str]:
        """List unique matching virtual paths (wildcards also match subfolders)."""
        _wait_for_background()
        pattern = _path(glob)
        names = set()
        for loose, megs in self._layers:
            names.update(loose)
            for meg in megs:
                names.update(self._archive_index(meg))
        return sorted(name for name in names if fnmatch.fnmatchcase(name, pattern))

    def _cache_key(self) -> str:
        # Check metadata before reading any archive or object XML. Include the
        # manifest because editing archive order changes the winning definitions.
        sources = []
        for loose, megs in self._layers:
            paths = {p for name, p in loose.items()
                     if (name.startswith("DATA/XML/") and name.endswith(".XML"))
                     or name == "DATA/MEGAFILES.XML"}
            paths.update(megs)
            metadata = []
            for path in sorted(paths):
                _wait_for_background()
                stat = path.stat()
                metadata.append((str(path), stat.st_size, stat.st_mtime_ns))
            sources.append(metadata)
        identity = [1, str(self.root), self.patches, sources]
        return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()


def type_crc(name: str) -> int:
    return zlib.crc32(name.upper().encode("latin1"))


def _xml_names(data: bytes) -> list[str]:
    """Return names on direct root children, using the kernel's dialect reader."""
    _wait_for_background()
    try:
        parser = import_kernel_module("xml_tolerant")
    except (KernelNotFound, ModuleNotFoundError):
        try:
            root = ET.fromstring(data)
        except ET.ParseError:
            text = data.decode("utf-8", errors="ignore")
            text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
            root = ET.fromstring(text)
        children = root
    else:
        try:
            root, _warnings = parser.parse_bytes(data)
        except parser.XmlParseError as exc:
            raise ET.ParseError(str(exc)) from exc
        children = root.children
    return [child.attrib["Name"] for child in children if "Name" in child.attrib]


def _name_attribute(element) -> str:
    """The element's Name attribute, any case, as the GameObject registry reads it."""
    return next(value for key, value in element.attrib.items() if key.upper() == "NAME")


def _cache_dir() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "TED-Edit/cache" if local else Path.home() / ".cache/tededit"


# Bumped when the index's rule changes, so an older cache is never reused.
_TYPE_NAMES_VERSION = 2


def type_names(gamedata: GameData) -> dict[int, str]:
    """CRC -> type name for map objects, a CRC's first name kept.

    The names come in the engine's registration order (definitions.py):
    every name the shared registry parse registers, the first registration
    of a name winning, so a CRC two registered names share resolves as the
    engine's registry does. Then the names only unlisted DATA/XML files
    define, in listing order: the engine never registers them, but a map
    object of such a type still shows its name (lint C3 reports the type as
    unknown). ``gamedata.collisions`` records (CRC, kept name, other name)
    for two different names with one CRC.

    Only metadata and derived names are cached, never XML or texture payloads.
    An unavailable/unwritable cache does not prevent reading the install.
    """
    cache = getattr(gamedata, "cache_root", None) or _cache_dir()
    cache = Path(cache) / f"types-{gamedata._cache_key()}-v{_TYPE_NAMES_VERSION}.json"
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        names = {int(crc): name for crc, name in saved["names"].items()}
        collisions = [tuple(item) for item in saved["collisions"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    else:
        gamedata.collisions = collisions
        return names
    names = {}
    gamedata.collisions = []

    def index(name, path):
        try:
            crc = type_crc(name)
        except UnicodeEncodeError:
            _LOG.warning("Non-latin1 game type name in %s: %s", path, name)
            return
        first = names.setdefault(crc, name)
        if first.upper() != name.upper():
            gamedata.collisions.append((crc, first, name))
            _LOG.warning("Type CRC %08X collision: %s / %s", crc, first, name)

    try:
        parsed = parsed_xml(gamedata)
    except Exception:
        # Without the registry parse (no kernel, an unreadable registered
        # file) every file is indexed as an unlisted one.
        _LOG.warning("Cannot read the GameObject registry; indexing every XML file", exc_info=True)
        registered = None
    else:
        registered = set()
        for path in parsed.roots:
            try:
                registered.add(_path(path))     # as the listing spells it
            except ValueError:
                pass                            # no listed file has that path
        for key, element in parsed.definitions.items():
            index(_name_attribute(element), parsed.origins[key])
    for path in gamedata.list("DATA/XML/*.XML"):
        if registered is not None and path in registered:
            continue
        try:
            candidates = _xml_names(gamedata.read(path))
        except (ET.ParseError, ValueError) as exc:
            _LOG.warning("Cannot index %s: %s", path, exc)
            continue
        for name in candidates:
            index(name, path)
    if registered is None:
        # A degraded index is never cached: the next call retries the registry.
        return names
    temporary = None
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache.parent,
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"names": names, "collisions": gamedata.collisions}, stream, ensure_ascii=True)
        temporary.replace(cache)
    except OSError:
        _LOG.debug("Cannot write type-name cache %s", cache, exc_info=True)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return names


def texture_path(gamedata: GameData, name: str) -> str | None:
    """Resolve a terrain texture, preferring DDS, then TGA, then the given path."""
    basename = name.replace("\\", "/").rsplit("/", 1)[-1]
    stem = Path(basename).stem
    candidates = [f"DATA/ART/TEXTURES/{stem}.DDS", f"DATA/ART/TEXTURES/{stem}.TGA",
                  f"DATA/ART/TEXTURES/{basename}", name]
    for candidate in candidates:
        if gamedata.exists(candidate):
            return _path(candidate)
    return None


def texture_stems(gamedata: GameData | None) -> frozenset[str] | None:
    """Lowercase extensionless texture names, as the editor's texture picker lists them."""
    if gamedata is None:
        return None
    stems = set()
    for path in gamedata.list("DATA/ART/TEXTURES/*"):
        name = Path(path.replace("\\", "/")).name
        if Path(name).suffix.casefold() in (".dds", ".tga"):
            stems.add(Path(name).stem.casefold())
    return frozenset(stems)
