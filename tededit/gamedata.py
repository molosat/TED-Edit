"""Read-only access to a mapper's game install; no game assets are bundled.

Virtual paths are returned as uppercase, slash-separated DATA/... paths. Each
install's loose tree wins over its ordered MEGs. A sibling GameData install is
a fallback beneath all of the selected install's files.
"""

from __future__ import annotations

import fnmatch
from contextvars import ContextVar
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET
import zlib

from .kernel import KernelNotFound, import_kernel_module

DEFAULT_STEAM_ROOT = Path("C:/Program Files (x86)/Steam")
_GAME_FOLDER = Path("steamapps/common/Star Wars Empire at War")
_LOG = logging.getLogger(__name__)
_PATCH_MEGS = ("patch.meg", "patch2.meg", "64patch.meg")
background_ready = ContextVar("game_data_background_ready", default=None)


def _wait_for_background():
    gate = background_ready.get()
    if gate is not None:
        gate.wait()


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


class GameData:
    """A lazy virtual filesystem. Construct a new instance to refresh an install.

    Missing reads raise FileNotFoundError. MEG parsing is deferred until a lookup
    needs it; the kernel's bytes-only API requires caching each parsed archive.
    Retail patches mount by default; ``patches=False`` gives the editor's view.
    ``mods`` mount above both game installs in list order (last wins), each
    with its own loose tree and ordered MEGs.
    ``collisions`` records (CRC, first name, other name) from type-name indexing.
    """

    def __init__(self, root: str | Path, *, patches: bool = True, mods=None, cache_root=None):
        _wait_for_background()
        self.root = Path(root).expanduser().resolve()
        self.mods = tuple(Path(mod).expanduser().resolve() for mod in (mods or ()))
        self._patches = patches
        self.cache_root = Path(cache_root) if cache_root is not None else _cache_dir()
        data = _child(self.root, "Data")
        if data is None or not data.is_dir():
            raise FileNotFoundError(f"No Data directory in {self.root}")
        self.collisions: list[tuple[int, str, str]] = []
        self._archives = {}
        self._archive_stats = {}
        self._packed = {}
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
        for layer in roots:
            data = _child(layer, "Data")
            if data is None or not data.is_dir():
                raise FileNotFoundError(f"No Data directory in {layer}")
            paths = []
            for path in data.rglob("*"):
                _wait_for_background()
                paths.append(path)
            loose = {}
            for path in sorted(paths):
                _wait_for_background()
                if path.is_file():
                    loose[_path("Data/" + path.relative_to(data).as_posix())] = path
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

    def _archive_index(self, path: Path):
        _wait_for_background()
        stat = path.stat()
        freshness = (stat.st_size, stat.st_mtime_ns)
        if self._archive_stats.get(path) != freshness:
            self._archives.pop(path, None)
            self._packed.pop(path, None)
        if path not in self._archives:
            meg = import_kernel_module("meg_format")
            raw = path.read_bytes()
            _wait_for_background()
            archive = meg.parse(raw)
            self._archives[path] = archive
            packed = {}
            for entry in archive.entries:
                _wait_for_background()
                packed[_path(entry.name)] = entry
            self._packed[path] = packed
            self._archive_stats[path] = freshness
        return self._packed[path]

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
        """Hash winning bytes, validating the on-disk memo against current metadata."""
        record = self.source_fingerprint(path)
        if record is None:
            return None
        source, entry = self._source(_path(path))
        stat = source.stat()
        memo_key = hashlib.sha256(json.dumps(
            (record, str(source), stat.st_size, stat.st_mtime_ns),
            separators=(',', ':')).encode('utf-8')).hexdigest()
        memo = self.cache_root / 'content-hashes.json'
        try:
            index = json.loads(memo.read_text(encoding='utf-8'))
            if not isinstance(index, dict):
                index = {}
        except (OSError, ValueError):
            index = {}
        if memo_key in index:
            return index[memo_key]
        digest = hashlib.sha256(self.read(path)).hexdigest()
        index[memo_key] = digest
        # Bound the memo; losing a racing writer's entries only costs rehashing.
        index = dict(list(index.items())[-4096:])
        temporary = None
        try:
            memo.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=memo.parent,
                                             suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(index, stream)
            temporary.replace(memo)
        except OSError:
            _LOG.debug('Cannot write content-hash memo', exc_info=True)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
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
        source = self._source(_path(path))
        if source is None:
            raise FileNotFoundError(path)
        file, entry = source
        return file.read_bytes() if entry is None else self._archives[file].read(entry)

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


def _cache_dir() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "TED-Edit/cache" if local else Path.home() / ".cache/tededit"


def type_names(gamedata: GameData) -> dict[int, str]:
    """Index winning XML definitions, retaining the first name for each CRC.

    Only metadata and derived names are cached, never XML or texture payloads.
    An unavailable/unwritable cache does not prevent reading the install.
    """
    cache = getattr(gamedata, "cache_root", None) or _cache_dir()
    cache = Path(cache) / f"types-{gamedata._cache_key()}.json"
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
    for path in gamedata.list("DATA/XML/*.XML"):
        try:
            candidates = _xml_names(gamedata.read(path))
        except (ET.ParseError, ValueError) as exc:
            _LOG.warning("Cannot index %s: %s", path, exc)
            continue
        for name in candidates:
            try:
                crc = type_crc(name)
            except UnicodeEncodeError:
                _LOG.warning("Non-latin1 game type name in %s: %s", path, name)
                continue
            first = names.setdefault(crc, name)
            if first != name:
                gamedata.collisions.append((crc, first, name))
                _LOG.warning("Type CRC %08X collision: %s / %s", crc, first, name)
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
