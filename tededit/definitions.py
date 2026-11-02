"""Game XML trees parsed once per install view and shared by every consumer.

The Add Object catalogue, the object asset loads and thumbnail fingerprinting
all index the same DATA/XML/*.XML files (the editor's unpatched view, pass38
section 7), and each used to parse them on its own: 4-5 s a time on a real
install, three times per open. ``parsed_xml`` keeps one parse per GameData
identity (root, patches flag, and the sizes and mtimes of its loose XML,
manifest and archives, which is also what the type-name cache is keyed by).
A consumer that arrives while another thread parses waits for that parse.
A reader without that identity (tests' fakes) is parsed on every call.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading

from .kernel import import_kernel_module

# The game and editor views of one install; an older install's trees go.
_RETAINED = 2


@dataclass(frozen=True)
class ParsedXml:
    roots: dict        # DATA/XML/*.XML virtual path -> root node, in listing order
    definitions: dict  # NAME -> named direct root child, later files winning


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


def _parse(gamedata) -> ParsedXml:
    parser = import_kernel_module("xml_tolerant")
    roots = {}
    for path in gamedata.list("DATA/XML/*.XML"):
        root, _warnings = parser.parse_bytes(gamedata.read(path))
        roots[path] = root
    # The same index ted_object_synth.load_definitions builds, from these trees.
    definitions = {}
    for root in roots.values():
        for element in root.children:
            name = next((value for key, value in element.attrib.items() if key.upper() == "NAME"), None)
            if name:
                definitions[name.upper()] = element
    return ParsedXml(roots, definitions)


def parsed_xml(gamedata) -> ParsedXml:
    """Every DATA/XML/*.XML tree of ``gamedata`` and the definitions they index."""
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
    """NAME -> element over ``gamedata``'s XML, as ted_object_synth.load_definitions."""
    return parsed_xml(gamedata).definitions


def forget_parsed_xml():
    """Drop every retained parse (tests)."""
    global _EPOCH
    with _LOCK:
        _EPOCH += 1
        _ENTRIES.clear()
