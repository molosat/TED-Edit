"""Template sources.

In-map duplication was verified on 2026-10-11 (the design notes): an
editor-saved Ryloth with a duplicated prop and a placed build pad survived the
Petroglyph editor round trip and loaded and played in game. Legacy records are
upgraded before normalization. Evidence on 2026-10-12: 7,122 records across eight
editor pairs matched (documented exclusions); all 240,488 known shipped records
validated, and mixed legacy/upgraded maps survived editor and game checks.
"""

from dataclasses import dataclass, field

from . import kernel


IN_MAP_DUPLICATE_VERIFIED = True
IN_MAP_NOTICE = "In-map duplication is disabled."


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


class TemplateProvider:
    def __init__(self, document, names=None, index=None):
        self.document = document
        self.names = dict(names or {})
        self.index = index
        self.game = {}
        self.xml = None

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

    def category(self, choice) -> str:
        from .object_categories import editor_category
        return editor_category(self.xml.definitions, choice.name) if self.xml else "Unknown"

    def chip(self, choice) -> str:
        from .object_categories import browser_chip
        return browser_chip(self.category(choice), choice.name)

    def enabled(self, choice):
        if choice.source == "map":
            return bool(IN_MAP_DUPLICATE_VERIFIED and self.document is not None and
                        any(o.type_crc == choice.type_crc for o in self.document.objects))
        return choice.source in ("index", "game", "xml")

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
            synth = kernel.import_kernel_module("ted_object_synth")
            templates = kernel.import_kernel_module("ted_templates")
            try:
                template = synth.fresh_template(
                    self.xml.definitions, self.xml.factions, choice.name, kind)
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
