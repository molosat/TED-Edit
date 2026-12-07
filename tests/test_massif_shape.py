"""Massif shape measures on synthetic masks, and the bent-massif drawing in
relief_generator: chains keep their area, read their bend, and straight references never draw them. No game needed."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from tededit.agent.authoring import massif_shape, relief_generator, relief_profile

GRID_CELLS = 260
CENTRE_CELLS = 130.0
DISC_RADIUS_CELLS = 20.0
BAR_HALF_LENGTH_CELLS = 60
BAR_HALF_WIDTH_CELLS = 8
SMALL_BAR_HALF_LENGTH_CELLS = 10
SMALL_BAR_HALF_WIDTH_CELLS = 3
ARC_RADIUS_CELLS = 60.0
ARC_HALF_WIDTH_CELLS = 8.0
# A 180-degree arc this thick reads 146 (the turn inside a body half-width of either tip is not counted); a straight
# bar reads almost none.
ARC_BEND_DEGREES = 180.0
MIN_ARC_READ_BEND_DEGREES = 120.0
MAX_STRAIGHT_READ_BEND_DEGREES = 10.0
# A disc reads a slenderness of about 4 / pi (1.27); its corner-to-corner spine reads it a little longer.
MAX_DISC_SLENDERNESS = 1.7
MIN_BAR_SLENDERNESS = 5.0
MIN_ARC_SOLIDITY_DROP = 0.3
DRAWN_AREA_HECTARES = 150.0
DRAWN_AREA_TOLERANCE_RATIO = 0.01
DRAWN_ELONGATION = 3.0
DRAWN_BEND_DEGREES = 150.0
# Shipped Hoth's Steep bodies vary their width along the spine by about this CV (ridge_texture).
DRAWN_RIDGE_WIDTH_CV = 0.3
# Shipped Hoth's massif crest medians spread by about this log standard deviation, and its massifs bend this much.
DRAWN_PEAK_LOG_SD = 0.48
BENT_PROFILE_BEND_DEGREES = 123.0
# A massif seated round a base keeps the common peak.
SEATED_LABEL = 2
DRAWN_MASSIF_COUNT = 6
RING_INNER_RADIUS_CELLS = 30.0
RING_OUTER_RADIUS_CELLS = 40.0
CELL_AREA_WORLD = relief_generator.CELL_AREA_WORLD


def _grid() -> tuple[np.ndarray, np.ndarray]:
    return np.indices((GRID_CELLS, GRID_CELLS), dtype=np.float64)


def _draw_arc(bend_degrees: float) -> np.ndarray:
    rows, cols = _grid()
    angles_radians: np.ndarray = np.arctan2(rows - CENTRE_CELLS, cols - CENTRE_CELLS)
    radii_cells: np.ndarray = np.hypot(rows - CENTRE_CELLS, cols - CENTRE_CELLS)
    # Angles measured from straight up the grid, wrapped to (-pi, pi].
    from_top_radians: np.ndarray = (angles_radians + math.pi / 2.0 + math.pi) % (2.0 * math.pi) - math.pi
    return (np.abs(radii_cells - ARC_RADIUS_CELLS) < ARC_HALF_WIDTH_CELLS) & (
        np.abs(from_top_radians) < math.radians(bend_degrees) / 2.0)


def test_spine_reads_a_disc_round_a_bar_slender_and_an_arc_bent() -> None:
    rows, cols = _grid()
    disc: np.ndarray = np.hypot(rows - CENTRE_CELLS, cols - CENTRE_CELLS) < DISC_RADIUS_CELLS
    bar: np.ndarray = ((np.abs(rows - CENTRE_CELLS) < BAR_HALF_WIDTH_CELLS)
                       & (np.abs(cols - CENTRE_CELLS) < BAR_HALF_LENGTH_CELLS))
    disc_shapes: massif_shape.MassifShapes = massif_shape.measure_massif_shapes(disc)
    bar_shapes: massif_shape.MassifShapes = massif_shape.measure_massif_shapes(bar)
    arc_shapes: massif_shape.MassifShapes = massif_shape.measure_massif_shapes(_draw_arc(ARC_BEND_DEGREES))
    assert disc_shapes.slendernesses[0] < MAX_DISC_SLENDERNESS
    assert bar_shapes.slendernesses[0] > MIN_BAR_SLENDERNESS
    assert bar_shapes.net_bends_degrees[0] < MAX_STRAIGHT_READ_BEND_DEGREES
    assert arc_shapes.net_bends_degrees[0] > MIN_ARC_READ_BEND_DEGREES
    assert bar_shapes.solidities[0] - arc_shapes.solidities[0] > MIN_ARC_SOLIDITY_DROP


def test_area_weighted_bend_follows_the_larger_massif() -> None:
    arc: np.ndarray = _draw_arc(ARC_BEND_DEGREES)
    rows, cols = _grid()
    small_bar: np.ndarray = ((np.abs(rows - CENTRE_CELLS) < SMALL_BAR_HALF_WIDTH_CELLS)
                             & (np.abs(cols - CENTRE_CELLS) < SMALL_BAR_HALF_LENGTH_CELLS))
    shapes: massif_shape.MassifShapes = massif_shape.measure_massif_shapes(arc | small_bar)
    assert shapes.count == 2
    larger: int = int(np.argmax(shapes.areas_world2))
    weighted_degrees: float = shapes.measure_area_weighted_bend_degrees()
    assert abs(weighted_degrees - shapes.net_bends_degrees[larger]) < abs(
        weighted_degrees - shapes.net_bends_degrees[1 - larger])


def test_enclosed_open_share_counts_ground_inside_a_ring_only() -> None:
    rows, cols = _grid()
    radii_cells: np.ndarray = np.hypot(rows - CENTRE_CELLS, cols - CENTRE_CELLS)
    ring: np.ndarray = (radii_cells >= RING_INNER_RADIUS_CELLS) & (radii_cells < RING_OUTER_RADIUS_CELLS)
    inside_only: np.ndarray = radii_cells < RING_INNER_RADIUS_CELLS
    region: np.ndarray = np.ones(ring.shape, dtype=bool)
    assert massif_shape.measure_enclosed_open_share(ring, ring | inside_only) == 1.0
    whole_share: float = massif_shape.measure_enclosed_open_share(ring, region)
    open_share_inside: float = float(inside_only.sum() / (region & ~ring).sum())
    assert open_share_inside <= whole_share < 1.0


def test_chain_massif_keeps_its_drawn_area_and_reads_bent() -> None:
    rows, cols = _grid()
    plain: relief_generator._OutlineField = relief_generator._OutlineField(rows, cols, np.zeros(rows.shape))
    region: np.ndarray = np.ones(rows.shape, dtype=bool)
    area_cells: float = DRAWN_AREA_HECTARES * relief_profile.SQUARE_WORLD_PER_HECTARE / CELL_AREA_WORLD
    straight = relief_generator._MassifShape(area_cells, DRAWN_ELONGATION, 0.0)
    profile: relief_profile.ReliefProfile = replace(relief_profile.FAMILY_RELIEF_PROFILES["arid"],
                                                    ridge_width_cv=DRAWN_RIDGE_WIDTH_CV)
    links: tuple[relief_generator._ChainLink, ...] = relief_generator._draw_chain_links(
        profile, DRAWN_ELONGATION, math.radians(DRAWN_BEND_DEGREES), np.random.default_rng(0))
    assert relief_generator.MIN_CHAIN_LINKS <= len(links) <= relief_generator.MAX_CHAIN_LINKS
    bent = replace(straight, bend_radians=math.radians(DRAWN_BEND_DEGREES), links=links)
    centre: np.ndarray = np.array((CENTRE_CELLS, CENTRE_CELLS))
    straight_cells: np.ndarray = relief_generator._draw_massif_cells(region, centre, straight, plain)
    bent_cells: np.ndarray = relief_generator._draw_massif_cells(region, centre, bent, plain)
    assert abs(bent_cells.sum() / area_cells - 1.0) < DRAWN_AREA_TOLERANCE_RATIO
    straight_bend: float = massif_shape.measure_massif_shapes(straight_cells).net_bends_degrees[0]
    bent_bend: float = massif_shape.measure_massif_shapes(bent_cells).net_bends_degrees[0]
    assert straight_bend < MAX_STRAIGHT_READ_BEND_DEGREES < bent_bend


def test_only_references_bending_past_the_straight_generator_draw_arcs() -> None:
    profile: relief_profile.ReliefProfile = relief_profile.FAMILY_RELIEF_PROFILES["arid"]
    threshold_degrees: float = (relief_generator.BENT_MASSIF_MIN_STRAIGHT_RATIO
                                * relief_generator.STRAIGHT_AXIS_NET_BEND_DEGREES)
    assert not relief_generator.is_bent_relief(replace(profile, massif_net_bend_degrees=threshold_degrees))
    assert relief_generator.is_bent_relief(replace(profile, massif_net_bend_degrees=threshold_degrees + 1.0))
    generator: np.random.Generator = np.random.default_rng(0)
    shapes: list[relief_generator._MassifShape] = relief_generator._draw_massif_shapes(profile, DRAWN_MASSIF_COUNT, generator, 0)
    assert all(shape.bend_radians == 0.0 for shape in shapes)


def test_only_bent_references_spread_their_massif_peaks() -> None:
    profile: relief_profile.ReliefProfile = replace(relief_profile.FAMILY_RELIEF_PROFILES["arid"],
                                                    massif_peak_log_sd=DRAWN_PEAK_LOG_SD)
    labels: np.ndarray = np.arange(DRAWN_MASSIF_COUNT + 1).reshape(1, -1)
    layout = relief_generator.MassifLayout(labels, DRAWN_MASSIF_COUNT, np.zeros(labels.shape, dtype=bool),
                                           seated_base_labels=(SEATED_LABEL,))
    assert (relief_generator._draw_peak_ratios(layout, profile, 0) == 1.0).all()
    bent: relief_profile.ReliefProfile = replace(profile, massif_net_bend_degrees=BENT_PROFILE_BEND_DEGREES)
    peaks: np.ndarray = relief_generator._draw_peak_ratios(layout, bent, 0)
    assert peaks[SEATED_LABEL - 1] == 1.0
    assert peaks.min() < 1.0 < peaks.max()
