# Measure campaign marker arrangements against the same geometry as the GC skeleton.
"""Build placement samples and cap order from census rows; placing markers is gc_gameplay's job.

The caller chooses the scopes (planet, family, all) and their order; this module honours that order.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest
import math
from statistics import median_low

import numpy as np

from tededit.gameplay import GC_MARKER_TYPES, REINFORCEMENT_CAP_TYPES
from tededit.agent.authoring.sites import Point

from .census import CensusRow
from .gc_skeleton import GcLayoutGeometry, measure_gc_geometry
from .registry import AgentToolError

BETWEEN_SIDES_KINDS = ("bunker", "build_pad", "retreat", "bombing_run")


@dataclass(frozen=True)
class GcKindPlacement:
    counts: tuple[int, ...]                  # one per map of the scope that supplied the kind
    # Base-relative kinds: one aligned (radius, bearing) pair per marker. The radius is divided by
    # that map's base radius; the bearing is measured from the base-to-entry direction.
    radius_ratios: tuple[float, ...]
    bearing_offsets_deg: tuple[float, ...]
    # Between-sides kinds: one aligned (progress, offset) pair per marker along the entry-to-base line.
    progress_ratios: tuple[float, ...]
    offset_ratios: tuple[float, ...]


@dataclass(frozen=True)
class GcArrangementProfile:
    kinds: Mapping[str, GcKindPlacement]
    cap_order: tuple[str, ...]               # cap type at each chain rank, counted from the entry
    pool_label: str
    fallbacks: tuple[str, ...]               # "kind: scope label" for each kind measured on a broader scope


@dataclass(frozen=True)
class _MapArrangement:
    geometry: GcLayoutGeometry
    points_by_type: Mapping[str, list[list[float]]]


def measure_gc_arrangement(rows_by_scope: Sequence[tuple[str, Sequence[CensusRow]]]) -> GcArrangementProfile:
    measured_scopes: list[tuple[str, list[_MapArrangement]]] = [
        (label, _measure_scope(rows)) for label, rows in rows_by_scope
    ]
    scopes: list[tuple[str, list[_MapArrangement]]] = [
        (label, arrangements) for label, arrangements in measured_scopes if arrangements
    ]
    if not scopes:
        raise AgentToolError("The campaign pool has no layouts with an attacker entry and separate base structures")
    pool_label: str = scopes[0][0]
    zero_counts: tuple[int, ...] = (0,) * len(scopes[0][1])
    kinds: dict[str, GcKindPlacement] = {}
    fallbacks: list[str] = []
    for kind, name in GC_MARKER_TYPES.items():
        kinds[kind] = GcKindPlacement(zero_counts, (), (), (), ())
        for label, arrangements in scopes:
            candidate: GcKindPlacement = _measure_kind(arrangements, name.casefold(), kind in BETWEEN_SIDES_KINDS)
            if not any(candidate.counts):
                continue
            kinds[kind] = candidate
            if label != pool_label:
                fallbacks.append(f"{kind}: {label}")
            break

    cap_order: tuple[str, ...] = ()
    for _, arrangements in scopes:
        cap_order = _measure_cap_order(arrangements)
        if cap_order:
            break
    return GcArrangementProfile(kinds, cap_order, pool_label, tuple(fallbacks))


def _measure_scope(rows: Sequence[CensusRow]) -> list[_MapArrangement]:
    arrangements: list[_MapArrangement] = []
    for row in rows:
        geometry: GcLayoutGeometry | None = measure_gc_geometry(row)
        if geometry is None:
            continue
        points_by_type: dict[str, list[list[float]]] = defaultdict(list)
        for point in row["layout_points"]:
            points_by_type[point["type"]].append(point["position_ratio"])
        arrangements.append(_MapArrangement(geometry, points_by_type))
    return arrangements


def _measure_kind(
    arrangements: Sequence[_MapArrangement], type_key: str, is_between_sides: bool,
) -> GcKindPlacement:
    counts: list[int] = []
    polar_samples: list[Point] = []
    axis_samples: list[Point] = []
    for arrangement in arrangements:
        positions: Sequence[list[float]] = arrangement.points_by_type.get(type_key, ())
        # Zero counts keep rare kinds rare even after finding a scope that contains them.
        counts.append(len(positions))
        geometry: GcLayoutGeometry = arrangement.geometry
        if is_between_sides:
            axis_samples.extend(geometry.project_from_entry(position) for position in positions)
        elif geometry.base_radius_ratio > 0:
            # A single structure can supply a centroid but cannot supply a radius scale.
            polar_samples.extend(_measure_base_polar(geometry, position) for position in positions)
    return GcKindPlacement(
        tuple(counts),
        tuple(radius for radius, _ in polar_samples),
        tuple(bearing for _, bearing in polar_samples),
        tuple(progress for progress, _ in axis_samples),
        tuple(offset for _, offset in axis_samples),
    )


def _measure_base_polar(geometry: GcLayoutGeometry, position_ratio: Sequence[float]) -> Point:
    delta: np.ndarray = geometry.to_playable_ratio(position_ratio) - geometry.base_ratio
    radius_ratio: float = float(np.linalg.norm(delta)) / geometry.base_radius_ratio
    if radius_ratio == 0:
        return 0.0, 0.0
    # Use the base-to-entry vector as angle zero, reversing both entry-to-base basis vectors.
    bearing_deg: float = math.degrees(math.atan2(float(delta @ -geometry.normal), float(delta @ -geometry.direction)))
    return radius_ratio, bearing_deg


def _measure_cap_order(arrangements: Sequence[_MapArrangement]) -> tuple[str, ...]:
    chains: list[tuple[int, ...]] = []
    for arrangement in arrangements:
        ranked_caps: list[tuple[float, int]] = [
            (arrangement.geometry.project_from_entry(position)[0], cap_index)
            for cap_index, name in enumerate(REINFORCEMENT_CAP_TYPES)
            for position in arrangement.points_by_type.get(name.casefold(), ())
        ]
        chains.append(tuple(cap_index for _, cap_index in sorted(ranked_caps)))
    # Shorter chains have no vote at later ranks. A lower median keeps the result an observed cap.
    return tuple(
        REINFORCEMENT_CAP_TYPES[median_low(cap_index for cap_index in rank if cap_index is not None)]
        for rank in zip_longest(*chains)
    )
