"""Template sources.

In-map duplication was verified on 2026-10-11 (the design notes): an
editor-saved Ryloth with a duplicated prop and a placed build pad survived the
Petroglyph editor round trip and loaded and played in game. Legacy records are
upgraded before normalization. Evidence on 2026-10-12: 7,122 records across eight
editor pairs matched (documented exclusions); all 240,488 known shipped records
validated, and mixed legacy/upgraded maps survived editor and game checks.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import re
from types import ModuleType
from typing import TYPE_CHECKING

from . import kernel
# Module level: an import statement inside the per-type calls below costs
# about 2 us each under PySide's import hook (2222 types per catalogue refresh).
from .object_categories import RAW_TYPE_CRC, browser_chip, editor_category

if TYPE_CHECKING:
    # The kernel's XML node type; the kernel is loaded from kernel/ at run time (kernel.import_kernel_module).
    from eaw_formats.xmlsrc import Node


IN_MAP_DUPLICATE_VERIFIED = True
IN_MAP_NOTICE = "In-map duplication is disabled."
BROWSER_SOURCE_PREFERENCE = ("map", "index", "game", "xml")


@dataclass(frozen=True)
class TemplateChoice:
    name: str
    source: str
    type_crc: int | None = None


@dataclass(frozen=True)
class XmlCatalogue:
    definitions: dict
    factions: list[str]
    names: tuple[str, ...]
    offered: dict[str, tuple[str, ...]]
    categories: dict[str, str] = field(default_factory=dict)
    # NAME -> where its winning definition was read from: a mod folder's
    # name, "Expansion" or "Base game" (the source-mod badge, QOL 3.11).
    sources: dict[str, str] = field(default_factory=dict)


def _type_chain(catalogue, type_name):
    synth = kernel.import_kernel_module("ted_object_synth")
    try:
        return synth, synth._type_chain(catalogue.definitions, type_name)
    except (KeyError, ValueError):
        return synth, None


def buildables_for(catalogue, type_name, owner) -> tuple[str, ...] | None:
    """The owner faction's section of the type's buildables list, in order.

    The editor's Starting Object combo lists the entries of the pad type's
    list that belong to the owner's faction (DECOMPILED FUN_1400a9810 and
    FUN_14026b850, pass54 §5): the list is `Tactical_Buildable_Objects_
    Multiplayer` or `_Campaign` by a runtime game-mode flag whose editor
    setting is OPEN; TED-Edit takes Multiplayer and falls back to Campaign
    when it is absent (the two agree on every shipped skirmish pad). The
    sections are headed by faction names. None when the type is unknown.
    """
    synth, chain = _type_chain(catalogue, type_name)
    if chain is None:
        return None
    node = next((found for tag in ("TACTICAL_BUILDABLE_OBJECTS_MULTIPLAYER", "TACTICAL_BUILDABLE_OBJECTS_CAMPAIGN")
                 if (found := synth._nearest(chain, tag)) is not None and (found.text or "").strip()), None)
    if node is None:
        return ()
    factions = [faction.upper() for faction in catalogue.factions]
    if owner is None or not 0 <= owner < len(factions):
        return ()
    wanted = factions[owner]
    section, names = None, []
    for token in synth.token_list(node.text):
        if token in factions:
            section = token
        elif section == wanted:
            names.append(token)
    return tuple(names)


def placement_owner(catalogue, type_name, minted) -> int:
    """The owner a newly placed XML type is given: the faction list's Neutral
    when the type's resolved ``Affiliation`` lists Neutral, else ``minted``
    (the kernel's mint: the first faction in load order the list names).

    The Petroglyph editor mints the load-order owner (ted-object-synth-spec:
    SKIRMISH_BUILD_PAD lists Neutral first but gets Rebel 0), and the shipped
    maps' authors then set these types to Neutral by hand: on the shipped
    skirmish (_MP_) maps 996 of 998 FoC and 584 of 585 EaW objects of a type
    whose Affiliation lists Neutral but whose mint is not Neutral are owned
    by Neutral, and none of those types is a unit (pads, secondary and
    special structures, reinforcement points, EMPIRE_DOCK, the Hutt asteroid
    base and merchant dock). A faction-owned copy of such a structure did not
    appear in a FoC skirmish (session 3, 2026-11-03). Types that do not list
    Neutral keep the mint."""
    synth, chain = _type_chain(catalogue, type_name)
    neutral = next((index for index, name in enumerate(catalogue.factions)
                    if str(name).upper() == "NEUTRAL"), None)
    if chain is None or neutral is None:
        return minted
    affiliation = synth._nearest(chain, "AFFILIATION")
    if affiliation is None or "NEUTRAL" not in synth.token_list(affiliation.text or ""):
        return minted
    return neutral


def fresh_xml_template(catalogue, type_name, kind):
    """The kernel's fresh template for ``type_name`` with its owner from
    ``placement_owner``: the record is minted by the kernel either way, so
    every other byte is the editor mint's."""
    synth = kernel.import_kernel_module("ted_object_synth")
    facts = synth.type_facts(catalogue.definitions, catalogue.factions, type_name, kind)
    owner = placement_owner(catalogue, facts.name, facts.owner)
    if owner == facts.owner:
        return synth.fresh_template(catalogue.definitions, catalogue.factions, type_name, kind)
    templates = kernel.import_kernel_module("ted_templates")
    record = synth.fresh_record(facts.name, owner=owner, abilities=facts.abilities,
                                behaviours=facts.behaviours)
    return templates.Template(facts.name, kind, record, facts.team_entry)


# A plain decimal with an optional exponent (as space_props reads numbers):
# no "1_000", "nan", "inf" or hex.
_PLAIN_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def layer_z_adjust(catalogue, type_name) -> float | None:
    """The type's Layer_Z_Adjust along its variant chain, 0 when unset, None
    when the type is not in the catalogue, the element is empty
    (``<Layer_Z_Adjust/>`` or only spaces: no value is given, so it is
    unknown, never guessed as 0), the text is not a plain decimal number
    (``deep``, ``1_0``: unknown, never guessed as 0 either) or the value is
    not finite (pass54 §3: the editor adds it to every object's z). Every
    reader takes None as unknown: the Vertical Offset field says so, C2
    notes it and the space facts are unknown."""
    synth, chain = _type_chain(catalogue, type_name)
    if chain is None:
        return None
    node = synth._nearest(chain, "LAYER_Z_ADJUST")
    if node is None:
        return 0.
    text = (node.text or "").strip()
    if not text:
        return None
    if not _PLAIN_NUMBER.fullmatch(text):
        return None
    value = float(text)
    return value if math.isfinite(value) else None


# The MovementClass of ambient fliers (shipped BIRD_LIGHT_COLOR): the engine flies them at their Hover_Offset, so
# their stored z is no ground position; shipped Dantooine stores 37 of its 40 birds at ground + 50 and 3 at ground.
FLYING_MOVEMENT_CLASS = "FLYING"


def is_flying_type(catalogue: XmlCatalogue, type_name: str) -> bool:
    """Whether the type's MovementClass along its variant chain is Flying; False for a type not in the catalogue."""
    synth: ModuleType
    chain: list[Node] | None
    synth, chain = _type_chain(catalogue, type_name)
    if chain is None:
        return False
    node: Node | None = synth._nearest(chain, "MOVEMENTCLASS")
    return node is not None and (node.text or "").strip().upper() == FLYING_MOVEMENT_CLASS


class TemplateProvider:
    def __init__(self, document, names=None, index=None):
        self.document = document
        self.names = dict(names or {})
        self.index = index
        self.game = {}
        self.xml = None
        self.category_overrides: dict[str, str] = {}
        self._raw_category_overrides: dict[int, str] = {}
        # (catalogue, overrides, lookup) the last category_lookup resolved; rebuilt when either input changes.
        self._category_lookup: tuple[object, dict[str, str], dict[int, str] | None] | None = None

    def set_category_overrides(self, overrides: Mapping[str, str]) -> bool:
        normalised = {name.upper(): category for name, category in overrides.items()}
        if normalised == self.category_overrides:
            return False
        self.category_overrides = normalised
        self._raw_category_overrides = {int(name, 16): category for name, category in normalised.items()
                                        if RAW_TYPE_CRC.fullmatch(name)}
        # Entries keyed by the old overrides would only fill the shared cache.
        browser_chip.cache_clear()
        self._catalogue_memo()[1].clear()
        return True

    def category_lookup(self) -> dict[int, str] | None:
        """Resolve the loaded types once, including overrides for absent XML types."""
        held = self._category_lookup
        if held is not None and held[0] is self.xml and held[1] is self.category_overrides:
            return held[2]
        resolved: dict[int, str] | None = None
        if self.xml is not None or self.category_overrides:
            crc = kernel.import_kernel_module("crc").eaw_crc32
            names = self.xml.definitions.keys() if self.xml is not None else set()
            # CRC-only overrides still apply when a later catalogue names the type.
            resolved = dict(self._raw_category_overrides)
            for name in names | self.category_overrides.keys():
                if name in names or not RAW_TYPE_CRC.fullmatch(name):
                    type_crc = crc(name)
                    resolved[type_crc] = self.chip(TemplateChoice(name, "xml", type_crc))
        self._category_lookup = (self.xml, self.category_overrides, resolved)
        return resolved

    def load_index(self, path):
        module = kernel.import_kernel_module("ted_templates")
        self.index = module.load_index(path, proven_build=module.E2_PROVEN_EDITOR_BUILD)
        return self.index

    def type_name(self, obj):
        name = self.names.get(obj.type_crc)
        if name:
            return name.upper()
        for index in ([self.index] if self.index is not None else []) + list(self.game.values()):
            crc = kernel.import_kernel_module("crc").eaw_crc32
            for key in index.templates:
                if crc(key) == obj.type_crc:
                    return key
        if self.xml is not None:
            crc = kernel.import_kernel_module("crc").eaw_crc32
            for name in self.xml.names:
                if crc(name) == obj.type_crc:
                    return name
        return f"0x{obj.type_crc:08X}"

    def choices(self):
        choices = []
        seen = set()
        if self.document is not None:
            for obj in getattr(self.document, "objects", ()):
                name = self.type_name(obj)
                if name not in seen:
                    choices.append(TemplateChoice(name, "map", obj.type_crc))
                    seen.add(name)
        if self.index is not None:
            choices.extend(TemplateChoice(name, "index") for name in self.index.templates)
            seen.update(self.index.templates)
        kind = getattr(self.document, "kind", None)
        if self.document is not None and kind is None and getattr(self.document, "tree", None) is not None:
            kind = kernel.document_kind(self.document.tree)
        if self.document is not None and kind in self.game:
            choices.extend(TemplateChoice(name, "game") for name in self.game[kind].templates
                           if name not in seen)
            seen.update(self.game[kind].templates)
        if self.xml is not None and kind in ("land", "space"):
            choices.extend(TemplateChoice(name, "xml") for name in self.xml.offered[kind]
                           if name not in seen)
        return sorted(choices, key=lambda choice: (choice.name, choice.source))

    def definition_source(self, name) -> str:
        """Where the type's XML definition was read from (a mod's folder
        name, "Expansion" or "Base game"); "" when no catalogue knows it."""
        xml = self.xml
        if not xml:
            return ""
        return getattr(xml, "sources", {}).get(name.upper(), "")

    def category(self, choice) -> str:
        """The type's editor category tag. Kept per name for the catalogue
        (an XmlCatalogue is immutable): the Modern asset browser asks for
        every type's category and chip at each map-type change, 2222 types
        on the real map (about 15 ms of a placement and of its undo)."""
        if not self.xml:
            return "Unknown"
        names = self._catalogue_memo()[0]
        category = names.get(choice.name)
        if category is None:
            category = names[choice.name] = editor_category(self.xml.definitions, choice.name)
        return category

    def _catalogue_memo(self):
        """(categories, chips) by type name, for the current catalogue object."""
        cached = getattr(self, "_categories", None)
        if cached is None or cached[0] is not self.xml:
            cached = self._categories = (self.xml, {}, {})
        return cached[1:]

    def chip(self, choice: TemplateChoice) -> str:
        """Resolve the displayed category, memoised with the XML tags."""
        chips = self._catalogue_memo()[1]
        chip = chips.get(choice.name)
        if chip is None:
            override = self.category_override(choice)
            chip = chips[choice.name] = browser_chip(self.category(choice), choice.name, override)
        return chip

    def category_override(self, choice: TemplateChoice) -> str | None:
        category = self.category_overrides.get(choice.name.upper())
        if category is not None or not self._raw_category_overrides:
            return category
        type_crc = choice.type_crc
        if type_crc is None:
            type_crc = kernel.import_kernel_module("crc").eaw_crc32(choice.name)
        return self._raw_category_overrides.get(type_crc)

    def categories_and_chips(self, choices):
        """[(category(c), chip(c)) for c in choices], reading the memo once."""
        if not self.xml:
            return [(self.category(c), self.chip(c)) for c in choices]
        names, chips = self._catalogue_memo()
        out = []
        for c in choices:
            name = c.name
            category, chip = names.get(name), chips.get(name)
            if category is None or chip is None:
                category, chip = self.category(c), self.chip(c)
            out.append((category, chip))
        return out

    def enabled(self, choice):
        if choice.source == "map":
            return bool(IN_MAP_DUPLICATE_VERIFIED and self.document is not None and
                        choice.type_crc in self._map_types())
        return choice.source in ("index", "game", "xml")

    def _map_types(self):
        """The document's object type CRCs, kept with its roster (a tuple
        each edit replaces): the catalogue asks once per map choice, three
        times per refresh, and a scan of a real map's roster each time cost
        about 20 ms per refresh. A roster that is not a tuple is read each time."""
        objects = self.document.objects
        if type(objects) is not tuple:
            return frozenset(o.type_crc for o in objects)     # may change in place
        cached = getattr(self, "_types_of", None)
        if cached is None or cached[0] is not objects:
            cached = self._types_of = (objects, frozenset(o.type_crc for o in objects))
        return cached[1]

    def from_map(self, objectid):
        if not IN_MAP_DUPLICATE_VERIFIED:
            raise kernel.WriteRefusal("in-map-duplicate-unverified", IN_MAP_NOTICE)
        doc = self.document
        m = kernel._modules()
        templates = kernel.import_kernel_module("ted_templates")
        # Read-only: preflight, resolution and spans into these exact bytes.
        tree = kernel.parse_readonly(doc._object_preview_bytes)
        pre = m.populate.preflight(tree)
        row = m.objects.resolve_objectid(tree, objectid)
        obj = next(obj for obj in doc.objects if obj.objectid == objectid)
        name = self.type_name(obj)
        span = pre.object_list.body.children[row].src_span
        normalized = templates.normalize_record(
            templates.upgrade_legacy_record(
                doc._object_preview_bytes[span.offset:span.offset + span.length]))
        parsed, record = templates.parse_record(normalized)
        # This is an in-map source, NOT a claim of editor-mint provenance.
        # The separate TED-Edit flag above gates this adapter. Retain every
        # kernel shape, CRC, normalization and synthesis check unchanged.
        build = templates.E2_PROVEN_EDITOR_BUILD
        templates.validate_template(parsed, record, name, pre.kind, build, build)
        template = templates.Template(name, pre.kind, normalized, obj.has_team_entry)
        return templates.TemplateIndex(build, {name: template}), template

    def resolve(self, choice):
        if choice.source == "map":
            matches = [o.objectid for o in self.document.objects if o.type_crc == choice.type_crc]
            if not matches:
                raise kernel.WriteRefusal("no-template", "The map no longer has this type and no other source offers it")
            return self.from_map(min(matches))
        if choice.source == "xml":
            if self.xml is None or self.document is None:
                raise kernel.WriteRefusal("no-template", "XML catalogue is unavailable")
            kind = getattr(self.document, "kind", None)
            if kind is None and getattr(self.document, "tree", None) is not None:
                kind = kernel.document_kind(self.document.tree)
            templates = kernel.import_kernel_module("ted_templates")
            try:
                template = fresh_xml_template(self.xml, choice.name, kind)
                parsed, record = templates.parse_record(template.record_bytes)
                build = templates.E2_PROVEN_EDITOR_BUILD
                templates.validate_template(parsed, record, template.type_name, kind, build, build)
            except KeyError as exc:
                raise kernel.WriteRefusal("no-template", f"Missing XML type: {exc.args[0]}") from exc
            except ValueError as exc:
                raise kernel.WriteRefusal("no-template", str(exc)) from exc
            return templates.TemplateIndex(build, {template.type_name: template}), template
        if choice.source == "game" and self.document is not None:
            kind = getattr(self.document, "kind", None)
            if kind is None and getattr(self.document, "tree", None) is not None:
                kind = kernel.document_kind(self.document.tree)
            index = self.game.get(kind)
            if index is not None:
                module = kernel.import_kernel_module("ted_templates")
                return index, module.get_template(index, choice.name)
        if choice.source != "index" or self.index is None:
            raise kernel.WriteRefusal("no-template", "Template source is unavailable")
        module = kernel.import_kernel_module("ted_templates")
        return self.index, module.get_template(self.index, choice.name)
