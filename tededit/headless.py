"""Game data for the headless CLI (M6 Decision 15), Qt-free: the install's
type names and XML catalogue, a template provider over them, and the
document hooks MainWindow sets (footprints, Layer_Z_Adjust, shields and
occupancy), resolved synchronously since there is no GUI thread to keep
free."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from . import gamedata, kernel, profiles
from .catalogue import build_xml_catalogue
from .gamedata import GameData
from .templates import TemplateProvider, XmlCatalogue

if TYPE_CHECKING:
    from .document import MapDocument


@dataclass(frozen=True)
class Game:
    data: GameData
    names: dict
    catalogue: XmlCatalogue
    mod: Path | None = None
    category_overrides: dict[str, str] = field(default_factory=dict)


def load_game(game_root: str | Path, mod: str | Path | None = None) -> Game:
    """The install at ``game_root`` (with ``mod`` layered over it): its type
    names and its Add Object catalogue, as the window's background tasks
    read them. Raises what the readers raise for an unreadable install."""
    mods = (Path(mod),) if mod else ()
    data = GameData(game_root, mods=mods) if mods else GameData(game_root)
    names = gamedata.type_names(data)
    catalogue = build_xml_catalogue(game_root, mods)
    library, _ = profiles.load()
    return Game(data, names, catalogue, Path(mod) if mod else None, library.categories_for_mod(mod))


def provider_for(document: MapDocument, game: Game | None) -> TemplateProvider:
    """A template provider for ``document``: the game's names and XML, or
    the map's own types only without a game."""
    provider = TemplateProvider(document, game.names if game is not None else None)
    if game is not None:
        provider.xml = game.catalogue
        provider.set_category_overrides(game.category_overrides)
        document.automatic_layers = provider.category_lookup()
    return provider


def attach_game(document, game: Game) -> None:
    """Set the document hooks MainWindow sets (obstacle footprint,
    Layer_Z_Adjust, shield occupation, occupancy), each cached per type."""
    from . import placement_tools, templates
    catalogue, data = game.catalogue, game.data
    crc = kernel.import_kernel_module("crc").eaw_crc32
    names = {crc(name): name for name in catalogue.definitions}
    footprints, occupancies, shields, offsets = {}, {}, {}, {}

    def obstacle_footprint(type_crc):
        if type_crc not in footprints:
            footprints[type_crc] = placement_tools.obstacle_footprint(data, catalogue, names, type_crc)
        return footprints[type_crc]

    def occupancy(type_crc):
        if type_crc not in occupancies:
            occupancies[type_crc] = placement_tools.occupancy(data, catalogue, names, type_crc)
        return occupancies[type_crc]

    def shield_occupation(type_crc):
        if type_crc not in shields:
            shields[type_crc] = placement_tools.shield_occupation(catalogue, names, type_crc)
        return shields[type_crc]

    def layer_z_adjust(type_crc):
        if type_crc not in offsets:
            name = names.get(type_crc)
            offsets[type_crc] = None if name is None else templates.layer_z_adjust(catalogue, name)
        return offsets[type_crc]

    document.obstacle_footprint = obstacle_footprint
    document.occupancy = occupancy
    document.shield_occupation = shield_occupation
    document.layer_z_adjust = layer_z_adjust
