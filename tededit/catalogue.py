"""The editor's Add Object catalogue from game XML (moved from
ui/background for the headless CLI, M6 Decision 15), Qt-free."""

from .gamedata import GameData


def _mod_options(mods):
    # Preserve the existing empty-mod call contract, including test providers
    # which replace GameData with a minimal root-only reader.
    return {"mods": mods} if mods else {}


def build_xml_catalogue(root, mods=()):
    """Read the editor's Add Object list without constructing any templates."""
    from . import kernel
    from .definitions import parsed_xml
    from .templates import XmlCatalogue

    # Petroglyph's Add Object tree ignores patches: pass38, section 7.
    game = GameData(root, patches=False, **_mod_options(mods))
    synth = kernel.import_kernel_module("ted_object_synth")
    parser = kernel.import_kernel_module("xml_tolerant")
    parsed = parsed_xml(game)
    definitions = parsed.definitions
    factions = synth.load_factions(game.read)

    def tree(path):
        # The shared parse holds every DATA/XML/*.XML; anything else is read as before.
        root = parsed.roots.get(path.upper())
        if root is None:
            root, _warnings = parser.parse_bytes(game.read(path))
        return root

    # NAME -> the registered file whose definition the engine keeps: files
    # in GAMEOBJECTFILES.XML <File> order, nodes in document order, the first
    # registration of a name winning (a unique-key insert; an unlisted file
    # defines no GameObject). The source-mod badge (QOL 3.11) names its layer.
    names = {}
    for entry in tree("DATA/XML/GAMEOBJECTFILES.XML").children:
        if entry.tag.upper() != "FILE":
            continue
        path = "DATA/XML/" + entry.text.strip().replace("\\", "/")
        file_root = tree(path)
        for child in file_root.children:
            name = next((value for key, value in child.attrib.items() if key.upper() == "NAME"), None)
            if name:
                names.setdefault(name.upper(), path)
    offered = {}
    for kind in ("land", "space"):
        kind_names = []
        for name in names:
            try:
                if synth.editor_offers(definitions, name, kind):
                    kind_names.append(name)
            except (KeyError, ValueError):
                # A broken definition chain only excludes this type.
                continue
        offered[kind] = tuple(kind_names)
    from .object_categories import editor_category
    return XmlCatalogue(definitions, factions, tuple(names), offered,
                        {name: editor_category(definitions, name) for name in names},
                        definition_sources(game, names))


def layer_label(game, layer) -> str:
    """A layer of ``game`` as the type browser's badge names it: a mod's
    folder name, "Expansion" (Forces of Corruption over the base game) or
    "Base game"."""
    if layer in game.mods:
        return layer.name
    if layer == game.root and game.root.name.casefold() == "corruption":
        return "Expansion"
    return "Base game"


def definition_sources(game, origins) -> dict:
    """NAME -> layer_label of the layer supplying the registered file that
    holds the name's winning registration (``origins``: NAME -> virtual
    path), one layer lookup per file. Empty for a reader without layers
    (tests' fakes)."""
    if not hasattr(game, "source_layer"):
        return {}
    labels, sources = {}, {}
    for name, path in origins.items():
        if path not in labels:
            layer = game.source_layer(path)
            labels[path] = layer_label(game, layer) if layer is not None else ""
        if labels[path]:
            sources[name] = labels[path]
    return sources
