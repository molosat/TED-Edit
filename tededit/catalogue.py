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
    parsed = parsed_xml(game)
    definitions = parsed.definitions
    factions = synth.load_factions(game.read)

    # NAME -> the registered file whose definition the engine keeps: files
    # in GAMEOBJECTFILES.XML <File> order, nodes in document order, the first
    # registration of a name winning (the shared parse, definitions.py). The
    # source-mod badge (QOL 3.11) names its layer.
    names = parsed.origins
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
