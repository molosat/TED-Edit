"""Game-backed definitions, animation slots and audition samples for Animation.
Reads the shared game-data view; never modifies game assets.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
import re

from .definitions import parsed_xml
from .gamedata import GameData
from .kernel import import_kernel_module


@dataclass(frozen=True)
class AnimationModel:
    name: str
    category: str
    model: str
    animation_stem: str
    kind: str


def list_animation_models(game: GameData) -> list[AnimationModel]:
    definitions: dict[str, Any] = parsed_xml(game).definitions

    def read_tags(name: str, visiting: frozenset[str] = frozenset()) -> dict[str, str]:
        if name in visiting:
            raise ValueError(f"Cyclic model inheritance: {name}")
        element: Any = definitions.get(name)
        if element is None:
            return {}
        tags: dict[str, str] = {child.tag.casefold(): child.text.strip() for child in element.children}
        base: str = tags.get("variant_of_existing_type", "").upper()
        return read_tags(base, visiting | {name}) | tags if base else tags

    models: list[AnimationModel] = []
    for name, element in sorted(definitions.items()):
        tags: dict[str, str] = read_tags(name)
        for kind in ("land", "space"):
            model: str = tags.get(f"{kind}_model_name", "")
            if not model:
                continue
            stem: str = PurePosixPath(model.replace("\\", "/")).stem.upper()
            override: str = tags.get(f"{kind}_model_anim_override_name", stem)
            animation_stem: str = PurePosixPath(override.replace("\\", "/")).stem.upper()
            models.append(AnimationModel(name, element.tag, stem + ".ALO", animation_stem, kind))
    return models


def list_animation_slots(game: GameData, model: AnimationModel) -> list[str]:
    return game.list(f"DATA/ART/MODELS/{model.animation_stem}_*.ALA")


@dataclass
class AnimationEffects:
    sounds: dict[str, dict[str, str]]
    surfaces: list[str]

    @classmethod
    def load(cls, game: GameData) -> AnimationEffects:
        parser: Any = import_kernel_module("xml_tolerant")
        sounds: dict[str, dict[str, str]] = {}
        surfaces: list[str] = []
        try:
            root, _warnings = parser.parse_bytes(game.read("DATA/XML/SFXEVENTFILES.XML"))
            paths: list[str] = ["DATA/XML/" + child.text.strip() for child in root.children
                                if child.tag.casefold() == "file"]
        except FileNotFoundError:
            paths = game.list("DATA/XML/SFX*.XML")
        for path in [*paths, "DATA/XML/SURFACEFX.XML"]:
            try:
                root, _warnings = parser.parse_bytes(game.read(path))
            except FileNotFoundError:
                continue  # Partial installs may omit files listed by the manifest.
            for element in root.children:
                name: str = next((value for key, value in element.attrib.items() if key.casefold() == "name"), "")
                if name and element.tag.casefold() == "sfxevent":
                    sounds.setdefault(name, {child.tag.casefold(): child.text.strip() for child in element.children})
                if name and element.tag.casefold() == "surfacefx":
                    surfaces.append(name)
        return cls(sounds, sorted(set(surfaces)))

    def read_sample(self, game: GameData, effect: str) -> bytes:
        tags: dict[str, str] = next((tags for name, tags in self.sounds.items()
                                    if name.casefold() == effect.casefold()), {})
        is_preset: bool = tags.get("is_preset", "").casefold() in ("yes", "true", "1")
        if is_preset or effect.casefold().startswith("preset_"):
            raise ValueError("Preset events cannot be auditioned")
        samples: list[str] = re.split(r"[\s,;]+", tags.get("samples", ""))
        for sample in samples:
            if not sample:
                continue
            paths: list[str] = game.list("DATA/AUDIO/*/" + sample.replace("\\", "/"))
            for path in paths:
                return game.read(path)
        raise ValueError(f"No available audio sample for {effect}")
