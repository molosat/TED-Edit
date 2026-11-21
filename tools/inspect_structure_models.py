"""Recheck the facing study against read-only game models and XML replacements.
Run with --study, --game and --output; writes evidence only, never game assets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from tededit.alo import AloModel, model_box, object_meshes, parse_alo
from tededit.definitions import parsed_xml
from tededit.gamedata import GameData

POSITION_DIMENSIONS = 3
LINK_FIELDS = (
    "Marker_For_Specific_Object_Type",
    "Tactical_Buildable_Objects_Multiplayer",
    "Tactical_Buildable_Objects",
    "Final_Object_Type",
)
EVIDENCE_NAME_PARTS = ("spawn", "door", "exit", "muzzle", "barrel", "ramp")


class BoneEvidence(TypedDict):
    name: str
    position: list[float]


class MeshEvidence(TypedDict):
    name: str
    min: list[float]
    max: list[float]


class ModelEvidence(TypedDict):
    bones: list[BoneEvidence]
    meshes: list[MeshEvidence]
    box: list[list[float]]


class TypeEvidence(TypedDict):
    model: str
    scale: float
    links: list[str]
    tag: str


class ModelInspection(TypedDict):
    types: dict[str, TypeEvidence]
    models: dict[str, ModelEvidence]


def read_model_evidence(game: GameData, filename: str) -> ModelEvidence:
    model: AloModel = parse_alo(game.read("DATA/ART/MODELS/" + filename))
    bones: list[BoneEvidence] = [
        {
            "name": bone.name,
            "position": model.bone_world(index)[
                POSITION_DIMENSIONS, :POSITION_DIMENSIONS
            ].tolist(),
        }
        for index, bone in enumerate(model.bones)
        if any(part in bone.name.casefold() for part in EVIDENCE_NAME_PARTS)
    ]
    meshes: list[MeshEvidence] = []
    for index in object_meshes(model):
        mesh: Any = model.meshes[index]
        vertices: np.ndarray = np.concatenate(
            [part.vertices["position"] for part in mesh.submeshes]
        )
        transformed: np.ndarray = np.c_[
            vertices, np.ones(len(vertices))
        ] @ model.mesh_transform(index)
        meshes.append(
            {
                "name": mesh.name,
                "min": transformed[:, :POSITION_DIMENSIONS].min(axis=0).tolist(),
                "max": transformed[:, :POSITION_DIMENSIONS].max(axis=0).tolist(),
            }
        )
    return {
        "bones": bones,
        "meshes": meshes,
        "box": [corner.tolist() for corner in model_box(model)],
    }


def inspect_models(study: Path, game_root: Path, output: Path) -> None:
    game: GameData = GameData(game_root, cache_root=output.parent / "game-cache")
    definitions: Any = parsed_xml(game).definitions
    inherited: dict[str, dict[str, str]] = {}

    def read_values(name: str) -> dict[str, str]:
        if name in inherited:
            return inherited[name]
        own: dict[str, str] = {
            child.tag: child.text or "" for child in definitions[name].children
        }
        parent: str = own.get("Variant_Of_Existing_Type", "").strip().upper()
        inherited[name] = {**(read_values(parent) if parent else {}), **own}
        return inherited[name]

    catalogue: dict[str, Any] = json.loads(
        (study / "catalogue_fronts.json").read_text(encoding="utf-8")
    )
    pending: list[str] = list(catalogue)
    types: dict[str, TypeEvidence] = {}
    models: dict[str, ModelEvidence] = {}
    while pending:
        name: str = pending.pop()
        if name in types or name not in definitions:
            continue
        values: dict[str, str] = read_values(name)
        filename: str = values.get("Land_Model_Name", "").strip().upper()
        links: list[str] = [
            token.strip().upper()
            for field in LINK_FIELDS
            for token in values.get(field, "").replace(",", " ").split()
            if token.strip().upper() in definitions
        ]
        types[name] = {
            "model": filename,
            "scale": float(values.get("Scale_Factor", "1")),
            "links": links,
            "tag": definitions[name].tag,
        }
        pending.extend(links)
        if filename and filename not in models:
            models[filename] = read_model_evidence(game, filename)
    # Galactic structures and completed buildings often share the pad's model without a direct XML link.
    for name in definitions:
        values = read_values(name)
        filename = values.get("Land_Model_Name", "").strip().upper()
        if filename in models and name not in types:
            types[name] = {
                "model": filename,
                "scale": float(values.get("Scale_Factor", "1")),
                "links": [],
                "tag": definitions[name].tag,
            }
    output.write_text(
        json.dumps({"types": types, "models": models}, indent=2), encoding="utf-8"
    )
    print(f"Inspected {len(models)} game models and {len(types)} XML types: {output}")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments: argparse.Namespace = parser.parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    inspect_models(arguments.study, arguments.game, arguments.output)


if __name__ == "__main__":
    main()
