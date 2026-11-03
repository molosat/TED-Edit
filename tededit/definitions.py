"""Game XML trees parsed once per install view and shared by every consumer.

The Add Object catalogue, the object asset loads and thumbnail fingerprinting
all index the same GameObject XML (the editor's unpatched view, pass38
section 7), and each used to parse it on its own: 4-5 s a time on a real
install, three times per open. ``parsed_xml`` keeps one parse per GameData
identity (root, patches flag, and the sizes and mtimes of its loose XML,
manifest and archives, which is also what the type-name cache is keyed by).
A consumer that arrives while another thread parses waits for that parse.
A reader without that identity (tests' fakes) is parsed on every call.

The index follows the engine's GameObject registry (format reference,
engine-parsing-rules "Duplicates"): only the files DATA/XML/
GAMEOBJECTFILES.XML lists define types, read in ``<File>`` order and each
in node order, and the first registration of a NAME wins (a unique-key
insert, Variant_Of_Existing_Type included). An unlisted file defines
nothing. Every path resolves through the view's layers like any other
read, so a mod's GAMEOBJECTFILES.XML (or a listed file) replaces the
base game's whole. A listed file no layer supplies is skipped and
recorded in ``missing``. Without a GAMEOBJECTFILES.XML (tests' fakes, a
partial Data folder) every DATA/XML/*.XML counts, in listing order, the
first registration still winning.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import logging
import threading

from .kernel import import_kernel_module

_LOG = logging.getLogger(__name__)

GAME_OBJECT_FILES = "DATA/XML/GAMEOBJECTFILES.XML"

# The game and editor views of one install; an older install's trees go.
_RETAINED = 2


@dataclass(frozen=True)
class ParsedXml:
    roots: dict        # GAMEOBJECTFILES.XML then each registered file (virtual path -> root), in <File> order
    definitions: dict  # NAME -> named direct root child, the first registration winning
    origins: dict      # NAME -> the registered file of its winning definition
    missing: tuple = ()  # registered files no layer supplies, in <File> order


class _Entry:
    __slots__ = ("lock", "parsed")

    def __init__(self):
        self.lock = threading.Lock()
        self.parsed = None


_ENTRIES: OrderedDict[str, _Entry] = OrderedDict()
_LOCK = threading.Lock()
# Bumped by forget_parsed_xml: a parse begun under an earlier epoch (a
# stale warm-up task of the previous game) never enters the cache.
_EPOCH = 0


def _registered(gamedata, parser, roots) -> list[str]:
    """The virtual paths GAMEOBJECTFILES.XML registers, in <File> order
    (its root goes into ``roots``), or the listed DATA/XML/*.XML without it."""
    try:
        data = gamedata.read(GAME_OBJECT_FILES)
    except FileNotFoundError:
        listing = getattr(gamedata, "list", None)
        return [path.upper() for path in listing("DATA/XML/*.XML")] if callable(listing) else []
    roots[GAME_OBJECT_FILES], _warnings = parser.parse_bytes(data)
    paths = []
    for entry in roots[GAME_OBJECT_FILES].children:
        name = (entry.text or "").strip()
        if entry.tag.upper() == "FILE" and name:
            paths.append(("DATA/XML/" + name.replace("\\", "/")).upper())
    return paths


def _registrations(gamedata, roots, missing):
    """(NAME, element, path) for every named direct root child of the
    registered files, in registration order, duplicates included; parsed
    roots go into ``roots`` and unsupplied paths into ``missing``. The
    shared parse and ``winner`` both read through this, so they agree."""
    parser = import_kernel_module("xml_tolerant")
    for path in _registered(gamedata, parser, roots):
        if path in roots or path in missing:
            continue        # listed again: its names are registered already
        try:
            data = gamedata.read(path)
        except FileNotFoundError:
            _LOG.warning("GAMEOBJECTFILES.XML lists %s, which no layer supplies", path)
            missing.append(path)
            continue
        root, _warnings = parser.parse_bytes(data)
        roots[path] = root
        for element in root.children:
            name = next((value for key, value in element.attrib.items() if key.upper() == "NAME"), None)
            if name:
                yield name.upper(), element, path


def _parse(gamedata) -> ParsedXml:
    roots, definitions, origins, missing = {}, {}, {}, []
    for name, element, path in _registrations(gamedata, roots, missing):
        if name not in definitions:
            definitions[name] = element
            origins[name] = path
    return ParsedXml(roots, definitions, origins, tuple(missing))


def _retained(gamedata):
    """The cached parse of ``gamedata``, or None when none is finished."""
    identity = getattr(gamedata, "_cache_key", None)
    if identity is None:
        return None
    key = identity()
    with _LOCK:
        entry = _ENTRIES.get(key)
    return entry.parsed if entry is not None else None


def winners(gamedata, names) -> dict:
    """NAME -> the element the shared parse keeps for each of ``names`` (None
    for a name nothing registers): read from a finished parse when there is
    one, else from the registered files in order, stopping once every name
    has its first registration (a lookup that should not wait on the whole
    parse, such as the sky's)."""
    keys = {name.upper() for name in names}
    if not keys:
        return {}
    parsed = _retained(gamedata)
    if parsed is not None:
        return {key: parsed.definitions.get(key) for key in keys}
    found = dict.fromkeys(keys)
    pending = set(keys)
    for name, element, _path in _registrations(gamedata, {}, []):
        if name in pending:
            found[name] = element
            pending.discard(name)
            if not pending:
                break
    return found


def parsed_xml(gamedata) -> ParsedXml:
    """The registered GameObject XML trees of ``gamedata`` and the definitions they index."""
    identity = getattr(gamedata, "_cache_key", None)
    if identity is None:
        return _parse(gamedata)
    with _LOCK:
        epoch = _EPOCH
    key = identity()
    with _LOCK:
        if epoch != _EPOCH:
            # Forgotten since this call began (a game switch): the parse is
            # the caller's alone and never enters the cache.
            entry = None
        else:
            entry = _ENTRIES.get(key)
            if entry is None:
                entry = _ENTRIES[key] = _Entry()
                while len(_ENTRIES) > _RETAINED:
                    _ENTRIES.popitem(last=False)
            else:
                _ENTRIES.move_to_end(key)
    if entry is None:
        return _parse(gamedata)
    with entry.lock:
        if entry.parsed is None:
            entry.parsed = _parse(gamedata)
        return entry.parsed


def definitions(gamedata) -> dict:
    """NAME -> the winning GameObject element of ``gamedata`` (engine registration order)."""
    return parsed_xml(gamedata).definitions


def forget_parsed_xml():
    """Drop every retained parse (tests)."""
    global _EPOCH
    with _LOCK:
        _EPOCH += 1
        _ENTRIES.clear()
