"""Build the checked-in front catalogue from model inspection and a review shipped-map census.
Run with --inspection and --study; no game files or map placements are modified.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import TypedDict

import numpy as np

from tededit.agent.authoring.structure_facing import FrontRecord
from tools.inspect_structure_models import (
    BoneEvidence,
    ModelEvidence,
    ModelInspection,
    TypeEvidence,
)

QUARTER_TURN_DEGREES = 90.0
FULL_TURN_DEGREES = 360.0
HALF_TURN_DEGREES = 180.0
HEADING_BIN_DEGREES = 15.0
BARRACKS_PRESENTATION_DEGREES = 225.0
MIN_FIT_SAMPLES = 10
MAX_WALL_AXIS_ERROR_DEGREES = 15.0
MAX_CARDINAL_ERROR_DEGREES = 15.0
DEFENCE_NAME_PARTS = ("TURRET", "TURBOLASER")
FACTORY_MODELS: frozenset[str] = frozenset(
    (
        "RB_LIGHTVEHICLEFACTORY.ALO",
        "RB_HEAVYVEHICLEFACTORY.ALO",
        "EB_LIGHTFACTORY.ALO",
        "EB_VEHICLEFACTORY.ALO",
        "UB_HEAVYFACTORY.ALO",
        "UB_DROIDWORKS.ALO",
    )
)
STUDY_VISUAL_FRONTS: dict[str, float] = {
    "RB_COMMANDCENTER.ALO": -QUARTER_TURN_DEGREES,
    "RB_INFANTRYBARRACKS.ALO": -QUARTER_TURN_DEGREES,
    "RB_RESEARCHFACILITY.ALO": 0.0,
    "RB_COMCENTER.ALO": -QUARTER_TURN_DEGREES,
    "EB_COMMANDCENTER.ALO": -QUARTER_TURN_DEGREES,
    "UB_PALACE.ALO": -QUARTER_TURN_DEGREES,
    "EB_INFANTRYBARRACKS.ALO": -QUARTER_TURN_DEGREES,
    "UB_BARRACKS.ALO": -QUARTER_TURN_DEGREES,
    "EB_RESEARCHFACILITY.ALO": 0.0,
    "UB_DROIDWORKS.ALO": 0.0,
}


class FacingRow(TypedDict):
    name: str
    map: str
    category: str
    type: str
    heading: float


class FittedRule(TypedDict):
    fit_offset: float


class FacingSummary(TypedDict):
    rules: dict[str, FittedRule]


class WallMeasurement(TypedDict):
    name: str
    error: float


def measure_spawn_direction(bones: list[BoneEvidence]) -> float | None:
    named_positions: dict[str, list[float]] = {
        bone["name"].upper(): bone["position"] for bone in bones
    }
    if "SPAWN_00" not in named_positions or "SPAWN_01" not in named_positions:
        return None
    delta: np.ndarray = np.subtract(
        named_positions["SPAWN_01"], named_positions["SPAWN_00"]
    )
    if not np.any(delta[:2]):
        return None
    bearing: float = math.degrees(math.atan2(delta[1], delta[0]))
    cardinal: float = round(bearing / QUARTER_TURN_DEGREES) * QUARTER_TURN_DEGREES
    return (
        cardinal if abs(bearing - cardinal) <= MAX_CARDINAL_ERROR_DEGREES else bearing
    )


def build_profile(
    name: str,
    definition: TypeEvidence,
    inspection: ModelInspection,
    rows: list[FacingRow],
    summary: dict[str, FacingSummary],
    wall_errors: dict[str, list[float]],
) -> FrontRecord:
    filename: str = definition["model"]
    model: ModelEvidence = inspection["models"][filename]
    measured: list[FacingRow] = [row for row in rows if row["name"] == name]
    histogram: Counter[float] = Counter(
        round(row["heading"] / HEADING_BIN_DEGREES)
        * HEADING_BIN_DEGREES
        % FULL_TURN_DEGREES
        for row in measured
    )
    front_degrees: float = -QUARTER_TURN_DEGREES
    source = "unmeasured facade; target-facing convention (model geometry inspected)"
    confidence = "low"
    if measured:
        source = f"fitted from shipped heading distribution; n={len(measured)}; facade unverified"
    if filename in STUDY_VISUAL_FRONTS:
        front_degrees = STUDY_VISUAL_FRONTS[filename]
        source = "visual check: current game four-view render, 2026-11-14; no directional bone"
        confidence = "medium"
    profile: FrontRecord = {
        "model": filename,
        "local_front_degrees": front_degrees,
        "symmetry": "directed",
        "role": "structure",
        "source": source,
        "confidence": confidence,
        "shipped_headings_degrees": [angle for angle, _ in histogram.most_common()],
    }
    bones: list[BoneEvidence] = model["bones"]
    spawn_direction: float | None = measure_spawn_direction(bones)
    if filename in FACTORY_MODELS:
        profile.update(
            role="factory",
            exit_local_degrees=-QUARTER_TURN_DEGREES,
            local_front_degrees=-QUARTER_TURN_DEGREES,
        )
        if spawn_direction is not None:
            profile.update(
                local_front_degrees=spawn_direction,
                exit_local_degrees=spawn_direction,
                source=f"bone evidence: measured Spawn_00 to Spawn_01 local bearing {spawn_direction:g} degrees; current game inspection",
                confidence="high",
            )
        else:
            profile.update(
                local_front_degrees=0.0,
                exit_local_degrees=0.0,
                source="visual check: Droid Works visible doorway +X; single interior spawn is not an exit vector; differs from Team factory preview -Y",
                confidence="medium",
            )
    elif any(bone["name"].lower().startswith("muzzlea") for bone in bones):
        muzzle_centre: np.ndarray = np.mean(
            [
                bone["position"]
                for bone in bones
                if bone["name"].lower().startswith("muzzlea")
            ],
            axis=0,
        )
        muzzle_bearing: float = math.degrees(
            math.atan2(muzzle_centre[1], muzzle_centre[0])
        )
        is_negative_y: bool = (
            abs(muzzle_bearing + QUARTER_TURN_DEGREES) <= MAX_CARDINAL_ERROR_DEGREES
        )
        profile.update(
            # Repair emitters also have muzzles, but should face their yard rather than an enemy.
            role="turret"
            if any(part in name for part in DEFENCE_NAME_PARTS)
            else "structure",
            local_front_degrees=-QUARTER_TURN_DEGREES
            if is_negative_y
            else muzzle_bearing,
            source=f"bone evidence: muzzle centroid local bearing {muzzle_bearing:.1f} degrees in bind pose; aiming is dynamic",
            confidence="high",
        )
    if "BARRACKS" in filename:
        profile.update(
            preferred_heading_degrees=BARRACKS_PRESENTATION_DEGREES,
            source=profile["source"]
            + "; Team barracks shipped presentation 33/51 within 15 degrees of 225",
        )
    if filename == "RB_SHIELD-GENERATOR.ALO":
        profile.update(
            symmetry="axial",
            source="Visual check: repeated axial form; current game mesh reinspection",
            confidence="medium",
        )
    if any(
        part in filename for part in ("BASEPAD", "PEDISTAL", "BUILDBASE", "BASESHIELD")
    ):
        profile.update(
            symmetry="rotational",
            blocks_access=False,
            source="model platform/shield geometry; no directed entrance requirement",
            confidence="medium",
        )
    if "WALL" in name:
        lower: np.ndarray = np.asarray(model["box"][0])
        upper: np.ndarray = np.asarray(model["box"][1])
        size: np.ndarray = upper - lower
        axis_degrees: float = 0.0 if size[0] >= size[1] else QUARTER_TURN_DEGREES
        errors: list[float] = wall_errors.get(name, [])
        median_error: float | None = float(np.median(errors)) if errors else None
        agrees: bool = (
            median_error is not None and median_error <= MAX_WALL_AXIS_ERROR_DEGREES
        )
        profile.update(
            role="wall",
            symmetry="axial",
            wall_axis_degrees=axis_degrees,
            confidence="medium" if agrees else "low",
            source=f"model long connection axis; shipped nearest-neighbour median axial error={median_error}; "
            + ("agrees" if agrees else "uncertain assembly: bbox axis not certified"),
        )
    is_facade: bool = "BUILDFACADE" in name
    if is_facade:
        size = np.subtract(model["box"][1], model["box"][0])
        profile["local_front_degrees"] = (
            HALF_TURN_DEGREES if size[1] >= size[0] else QUARTER_TURN_DEGREES
        )
        profile["source"] += (
            "; model short-side facade axis; choice of facade side is provisional"
        )
    can_fit_front: bool = (
        profile["confidence"] == "low"
        and profile["role"] == "structure"
        and not is_facade
    )
    if can_fit_front and len(measured) >= MIN_FIT_SAMPLES:
        key: str = measured[0]["category"] + ":" + measured[0]["type"]
        group: FacingSummary | None = summary.get(key)
        fitted: FittedRule | None = (
            group["rules"].get("clearing_proxy") if group else None
        )
        if fitted is not None:
            profile["local_front_degrees"] = (
                round(fitted["fit_offset"] / QUARTER_TURN_DEGREES)
                * QUARTER_TURN_DEGREES
                - QUARTER_TURN_DEGREES
            )
            profile["source"] += (
                "; cardinal local front inferred from clearing fit, not a verified entrance"
            )
    if profile["confidence"] == "low" and histogram and profile["role"] == "structure":
        profile["preferred_heading_degrees"] = histogram.most_common(1)[0][0]
    if "box" in model:
        lower = np.asarray(model["box"][0]) * definition["scale"]
        upper = np.asarray(model["box"][1]) * definition["scale"]
        angle: float = math.radians(profile["local_front_degrees"])
        corners: list[tuple[float, float]] = [
            (x, y) for x in (lower[0], upper[0]) for y in (lower[1], upper[1])
        ]
        profile["front_reach_world"] = max(
            x * math.cos(angle) + y * math.sin(angle) for x, y in corners
        )
        profile["radius_world"] = max(math.hypot(x, y) for x, y in corners)
    return profile


def write_catalogue_notes(profiles: dict[str, FrontRecord]) -> None:
    lines: list[str] = [
        "<!-- Per-type facing evidence and limitations; generated by tools/build_structure_catalogue.py. -->",
        "# Structure facing catalogue",
        "",
        "The resolver uses `world_front = stored_heading + 90 + local_front`. Angles are counterclockwise from +X.",
        "An explicit caller heading wins, including when an automatic pose would be refused. Unknown semantic structures use a shipped heading preference when available, then the target-facing convention with low confidence.",
        "",
        "Evidence: a 24 shipped-map census (`catalogue_fronts.json`, `facing_rows.json`, `facing_summary.json`, `wall_axes.json`, `models.json`, `definitions.json`), independently rechecked against the read-only FoC install on 2026-11-14. `inspect_structure_models.py` parsed 102 models and followed XML replacement/build chains; completed faction models were rendered at four camera headings. No game assets are included.",
        "",
        "Rebel and Imperial research facades are local +X, a +90-degree world-front offset relative to factories at identical stored yaw. Matching their world fronts therefore requires research stored yaw 90 degrees lower. Barracks' 225-degree preference comes from Team markers (33/51 within 15 degrees); applying it to faction replacements is a presentation preference.",
        "",
        "Droid Works differs from its Team light-factory preview: the visible doorway is local +X, while the preview's two spawn anchors run toward -Y. Droid Works has only one interior spawn anchor; its doorway-based apron remains medium-confidence and is not an animation-certified vehicle-exit vector. Team markers retain their preview convention because a marker has no selected runtime faction.",
        "",
        "Wall long axes are provisional connection axes where the shipped nearest-neighbour fit disagrees. Fronts inferred from clearing fits are snapped to cardinal model axes; facade modules retain their measured short-side axis. These are explicitly low-confidence assumptions, not inspected entrances. Rotational pads and shield volumes do not obstruct access in the resolver.",
        "",
        "Automatic access is checked on the supplied terrain grid and conservative structure bounds. It does not move a building, carve an access road, or certify runtime vehicle navigation. If no candidate has an open front and reachable factory apron, placement is refused. Distant buildings use local road or yard targets; base layout can supply its yard boundary without changing its siting algorithm.",
        "",
        "| Type | Local front (degrees) | Symmetry | Preferred stored heading | Wall axis | Confidence | Source |",
        "|---|---:|---|---:|---:|---|---|",
    ]
    for name, profile in profiles.items():
        lines.append(
            f"| `{name}` | {profile['local_front_degrees']:g} | {profile['symmetry']} | "
            f"{profile.get('preferred_heading_degrees', '')} | {profile.get('wall_axis_degrees', '')} | "
            f"{profile['confidence']} | {profile['source']} |"
        )
    Path("docs/structure-facing-catalogue.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspection", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    arguments: argparse.Namespace = parser.parse_args()
    inspection: ModelInspection = json.loads(
        arguments.inspection.read_text(encoding="utf-8")
    )
    rows: list[FacingRow] = json.loads(
        (arguments.study / "facing_rows.json").read_text(encoding="utf-8")
    )
    rows = [row for row in rows if row["map"].startswith("_MP_")]
    summary: dict[str, FacingSummary] = json.loads(
        (arguments.study / "facing_summary.json").read_text(encoding="utf-8")
    )
    walls: list[WallMeasurement] = json.loads(
        (arguments.study / "wall_axes.json").read_text(encoding="utf-8")
    )
    errors: dict[str, list[float]] = {}
    for wall in walls:
        errors.setdefault(wall["name"], []).append(wall["error"])
    profiles: dict[str, FrontRecord] = {
        name: build_profile(name, definition, inspection, rows, summary, errors)
        for name, definition in sorted(inspection["types"].items())
        if definition["model"]
    }
    output: Path = Path("tededit/agent/authoring/structure_fronts.json")
    output.write_text(
        json.dumps(
            {
                "provenance": "24-map study; game ALO/XML inspection 2026-11-14. Bearings from +X, counterclockwise; renderer adds +90 degrees.",
                "types": profiles,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(profiles)} per-type profiles to {output}")
    write_catalogue_notes(profiles)


if __name__ == "__main__":
    main()
