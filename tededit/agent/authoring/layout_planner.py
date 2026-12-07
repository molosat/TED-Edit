"""Skirmish lane-graph planning on a coarse cost grid: base-to-base lanes, capture branches, chokes and landmark sites,
and, for a reference with a painted trail network, the places its trails serve (plan_destinations) and the trails
that serve them (plan_purpose_routes).

Qt-free and read-only: it returns world-unit polylines, polygons and rule checks. Carving the roads, rendering the
overlay, finding the session's places and reading markers from a document belong to the agent layout tool
(tededit/agent/tools_layout.py).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import heapq
import itertools
import math

import numpy as np

from tededit import balance, shaping, slope_map, terrain_noise
from . import relief_profile, relief_raster
from .route_profile import (BASE_APPROACH_RING_WORLD, BASE_EXIT_GROW_STEPS, BASE_EXIT_MERGE_DEGREES,
                            CLEARING_MIN_OPEN_RADIUS_WORLD, CLEARING_SEARCH_RADIUS_WORLD, DEGREES_PER_TURN,
                            HECTARE_SQUARE_WORLD, JUNCTION_MERGE_WORLD, MARKER_REACH_WORLD,
                            METRES_PER_KILOMETRE, MIN_ENCLOSED_CELL_HECTARES, MIN_TRAIL_BRANCH_WORLD, PLACE_CAPTURE,
                            PLACE_CLEARING, PLACE_OVERLOOK, PLACE_PAD, PLACE_POCKET, PLACE_POND, PLACE_REACH_WORLD,
                            PLACE_REINFORCEMENT, PLACE_RIM_EXIT, RISE_TREND_SCALE_WORLD,
                            SQUARE_KILOMETRE_SQUARE_WORLD, TIER_MAIN, TIER_MINOR, TIER_PAD, TIER_SECONDARY,
                            PurposeProfile, RouteProfile)
from .sites import MIN_TEAM_DROP_FREE_SHARE_RATIO, TEAM_DROP_RADIUS_WORLD

# One planning cell is two vertices: lanes are 80+ world units wide, so finer cells add search time, not shape.
COARSE_STEP_VERTICES = 2
COARSE_STEP_WORLD = COARSE_STEP_VERTICES * shaping.CELL
DIAGONAL_RATIO = math.sqrt(2.0)
# Every road keeps under the climb limit (slope_map.threshold_degrees, CoarseGrid.climb_mask) wherever the ground
# lets the two bases join under it.
# Only where it does not (build_coarse_grid), and for a marker standing on a climb, roads fall back to this hard limit,
# and plan_layout warns naming every stretch over the climb limit.
MAX_ROAD_SLOPE_DEGREES = 30.0
SLOPE_COST_PER_DEGREE = 0.08
HIGH_GROUND_RISE_WORLD = 40.0
HIGH_GROUND_COST_RATIO = 4.0
FRAME_CLEARANCE_WORLD = 280.0
FRAME_EDGE_COST_RATIO = 3.0
# Seeded cost noise bends lanes differently on each side, so the halves never mirror.
NOISE_COST_RATIO = 1.6
NOISE_SCALE_SIDE_RATIO = 0.14
LANE_SEPARATION_SIDE_RATIO = 0.16
# Waypoint fraction along the base axis and offset from it per lane: unequal on purpose (see choose_lane_waypoints).
LANE_WAYPOINT_FRACTION_RANGES: tuple[tuple[float, float], ...] = ((0.25, 0.36), (0.36, 0.46), (0.54, 0.64))
LANE_WAYPOINT_OFFSET_SIDE_RATIOS: tuple[tuple[float, float], ...] = ((0.10, 0.18), (0.20, 0.30), (0.30, 0.38))
LANE_SEPARATION_COST_RATIO = 12.0
BASE_HUB_RADIUS_WORLD = 320.0
MAX_LANE_COUNT = 3
PLAN_ATTEMPTS = 12
SEED_STRIDE_PER_ATTEMPT = 7919
# A mirror image matches when a reflected road cell lands within this distance of a road cell.
MIRROR_MATCH_DISTANCE_WORLD = 80.0
MAX_MIRROR_RATIO = 0.55
# Team travel distances to their n-th nearest capture may differ by at most this share (the balance report's limit).
BALANCE_TOLERANCE_RATIO = balance.SPREAD_LIMIT
# apply_layout refuses a plan whose team spread is not under this share (tools_layout reads it from here).
MAX_APPLY_BALANCE_SPREAD_RATIO = 0.15
SEPARATOR_RISE_WORLD = 40.0
MIN_SEPARATOR_AREA_SQUARE_WORLD = 200.0 * 200.0
SEPARATOR_LANE_CLEARANCE_WORLD = 140.0
SEPARATOR_START_RATIO = 0.25
SEPARATOR_END_RATIO = 0.75
SEPARATOR_AMPLITUDE_WORLD = 90.0
SEPARATOR_FEATURE_SCALE_WORLD = 300.0
MIN_SEPARATOR_WIDTH_WORLD = 120.0
# A wider separator reads as one convex blob between the lanes rather than a ridge.
MAX_SEPARATOR_WIDTH_WORLD = 420.0
CHOKE_RISE_WORLD = 40.0
CHOKE_MAX_HALF_WIDTH_WORLD = 260.0
CHOKE_SAMPLE_STEP_WORLD = 80.0
CHOKE_PROBE_STEP_WORLD = 20.0
MIN_CHOKE_LANE_RATIO = 0.3
MAX_CHOKE_LANE_RATIO = 0.7
CHOKE_GAP_HALF_WIDTH_WORLD = 130.0
CHOKE_FLANK_WIDTH_WORLD = 200.0
CHOKE_FLANK_LENGTH_WORLD = 320.0
CHOKE_FLANK_AMPLITUDE_WORLD = 80.0
CHOKE_MARKER_CLEARANCE_WORLD = 400.0
CHOKE_SPACING_WORLD = 600.0
# A flank hill more than this share on held ground barely rises: shape_landform holds it (a flank 93% on
# a stored corridor moved 3 vertices).
CHOKE_FLANK_MAX_HELD_RATIO = 0.2
# How far along the lane a refused choke position moves to try the next one.
CHOKE_POSITION_STEP_WORLD = 80.0
LANDMARK_SITE_COUNT = 2
LANDMARK_RADIUS_WORLD = 200.0
# A landmark's props reach its recipe radius (landmarks.DEFAULT_LANDMARK_RADIUS_WORLD) plus their own footprints, and
# place_landmark keeps them on the map but not inside the playable bounds: sites keep this far in from the playable
# edge, or a prop lands outside it (check C1).
LANDMARK_EDGE_CLEARANCE_WORLD = 400.0
LANDMARK_MAX_RISE_WORLD = 40.0
# Seeded jitter on the off-axis score, so equally good sites do not always resolve to the same corner.
LANDMARK_SCORE_JITTER_RATIO = 0.5
LANDMARK_LANE_CLEARANCE_WORLD = 260.0
LANDMARK_MAX_LANE_DISTANCE_WORLD = 800.0
LANDMARK_MARKER_CLEARANCE_WORLD = 600.0
LANDMARK_MIN_AXIS_SIDE_RATIO = 0.12
LANDMARK_SPACING_SIDE_RATIO = 0.25
LANDMARK_MIRROR_SPACING_SIDE_RATIO = 0.15
OUTPUT_SMOOTHING_CELLS = 9
MAX_STRAIGHT_ROUTE_WORLD = 250.0
ROUTE_JITTER_MIN_CELLS = 0.2
ROUTE_JITTER_MAX_CELLS = 0.4
OUTPUT_POINT_SPACING_CELLS = 3
DISTANCE_SEARCH_RADIUS_WORLD = 800.0
HALF_RATIO = 0.5
MIN_DIRECTION_LENGTH_WORLD = 1e-9
# Trail mesh fallback share when no planet reference has a measured trail web (a review 6's estimate; the agent
# layout tool learns the reference's own share, shipped Endor 0.20).
TRAIL_SHARE_RATIO = 0.14
DEFAULT_TRAIL_WIDTH_WORLD = 80.0
MAX_TRAIL_COUNT = 48
# Cost added near existing roads, fading over the toll distance, so each trail opens new ground.
TRAIL_ROUTE_TOLL_RATIO = 6.0
TRAIL_TOLL_DISTANCE_WORLD = 300.0
# Purpose routes (a reference with a painted trail network; a review, the design notes
# the recorded test results): every trail leads to a place. Heap ground costs this much more,
# so trails follow the lows between heaps (shipped Endor: 1.5% of its web on heap ground).
TRAIL_HEAP_COST_RATIO = 8.0
# Trails pay this much more on a planning cell that touches ground at or over the rolling slope, so the painted
# network stays gentle. Lanes do not pay it: their detours unbalanced the teams on the Endor test seeds. Touching, not
# sampled: a ledge one vertex wide falls between the planning cells' own vertices.
TRAIL_STEEP_COST_RATIO = 8.0
# Trails pay this toll near other roads (the objective mesh pays TRAIL_ROUTE_TOLL_RATIO): a trail that hugs a road
# reads as a doubled trail.
TRAIL_WEB_TOLL_RATIO = 20.0
# The corridor floor: trails pay up to this much more the farther they run from the middle of the
# passable corridor between heaps, ponds and the playable edge, as a share of the corridor's half width
# (CoarseGrid.corridor_off_ratio). One toll for one reason: shipped trails follow valley floors, which are both the
# lows and the ground farthest from heaps (Endor: 71% of its trail under the trend, 10% beside a heap).
TRAIL_CORRIDOR_OFF_COST_RATIO = 12.0
# Lanes pay this lighter weight: the full trail weight bent both lanes round the heaps and left the teams unfair.
LANE_CORRIDOR_OFF_COST_RATIO = 4.0
# Exit hardness counts rise over the broad trend in units of this many world units.
TREND_RISE_COST_SCALE_WORLD = 20.0
# A place kind the reference reaches at least this share of is required: the routes reach every one (design decision 3:
# bases, captures, reinforcement points, structures, pads, clearings). Below it the plan serves the learned share.
REQUIRED_REACH_MIN_SHARE = 0.8
# The place kinds the planner serves, in serving order, and those served as spur ends in the learned dead-end label
# mix. Prop clusters are labels only.
SERVED_PLACE_KINDS: tuple[str, ...] = (PLACE_CLEARING, PLACE_POND, PLACE_OVERLOOK, PLACE_POCKET, PLACE_RIM_EXIT)
SPUR_END_KINDS: tuple[str, ...] = (PLACE_OVERLOOK, PLACE_POCKET, PLACE_RIM_EXIT)
# A spur-end place a road already passes counts as served only this much inside its reach: the census reads reach on
# the web's pruned skeleton (route_profile.prune_spurs), whose dead ends sit back from the painted tip by up to
# MIN_TRAIL_BRANCH_WORLD (Endor seed 1: a reinforcement trail ending 126 units from a rim exit measured 216).
SPUR_END_SERVED_MARGIN_WORLD = MIN_TRAIL_BRANCH_WORLD
# Places of these kinds on a stored channel's lip (Terrain.channel_lip_mask) are not served: a spur ending there climbs
# the channel wall. A pond is served at a shore point off the lip instead.
LIP_AVOIDING_KINDS: tuple[str, ...] = (PLACE_POCKET, PLACE_RIM_EXIT)
# A painted trail's skeleton dead end lands up to this many vertices either side of its centre line (Endor seed 0: a
# pocket spur painted down x 2880 thinned to a dead end at x 2900), so a pocket trail's paint runs on only while the
# ground this near its centre line reads as the pocket (measure_pocket_overrun_world), and a pocket is served only
# where its planning cell reads as the pocket this far round (tools_layout.read_session_places).
POCKET_TIP_SIDE_TOLERANCE_VERTICES = 1
# Base exits (design decision 2): bearings tried every EXIT_BEARING_STEP_DEGREES round the approach ring, at least
# EXIT_MIN_SEPARATION_DEGREES apart (shipped neighbours are), each scored on the ground along its ray from the base hub
# to EXIT_PROBE_BEYOND_WORLD past the ring, sampled every EXIT_PROBE_STEP_WORLD, heap ground weighing this much, with
# seeded jitter of this share.
EXIT_BEARING_STEP_DEGREES = 5.0
EXIT_MIN_SEPARATION_DEGREES = 30.0
EXIT_PROBE_STEP_WORLD = 40.0
EXIT_PROBE_BEYOND_WORLD = 200.0
EXIT_HEAP_COST_RATIO = 2.0
EXIT_SCORE_JITTER_RATIO = 0.3
# Exits lead somewhere first: each capture or reinforcement point within EXIT_MARKER_AIM_WORLD of a base, and nearer it
# than the other base, claims the easiest open bearing within EXIT_MARKER_AIM_TURN_DEGREES of it, nearest first; the
# rest go where the ground opens. Mirrored markers so get mirrored exits, which keeps the teams' capture runs alike.
EXIT_MARKER_AIM_WORLD = 1600.0
EXIT_MARKER_AIM_TURN_DEGREES = 25.0
# With a learned exit spacing (LayoutRequest.exit_spacing_world) a base's exits go within this turn of its front, the
# bearing toward the other base, first: the backing massif closes the half behind it (base_backing seats it there).
# Only a front too closed for the learned count sends the rest behind.
EXIT_FRONT_HALF_TURN_DEGREES = 90.0
# An exit no lane leaves by runs on to a destination within this turn of its bearing, seen from the base.
EXIT_DESTINATION_MAX_TURN_DEGREES = 60.0
# Two straight-stub exits in different openings stand at least this share of the learned exit spacing apart
# (ExitSpacing); within one opening, or beside a walked exit, the whole spacing.
EXIT_CROSS_OPENING_SPACING_RATIO = 0.5
# The masks a base exit's walk can be closed by, as list_exit_shortfall_warnings names them (find_exit_blocking_mask).
EXIT_BLOCKED_BY_CLIMB = "climb limit"
EXIT_BLOCKED_BY_POND_KEEP_OFF = "pond keep-off"
EXIT_BLOCKED_BY_ROAD_SLOPE = "road slope"
EXIT_BLOCKED_BY_WATER = "water"
EXIT_BLOCKED_BY_PLAYABLE_EDGE = "playable edge"
EXIT_BLOCKED_BY_AVOID = "avoid areas"
EXIT_BLOCKED_BY_SEVERAL = "several masks together"
# A secondary trail forks at a clearing or a junction when that is at most this much longer than joining the nearest
# road (Endor's captures and reinforcement points sit at junctions, which are clearings).
FORK_MAX_DETOUR_RATIO = 1.5
# Shortcuts: a trail end within SHORTCUT_MAX_GAP_WORLD of another road at least SHORTCUT_MIN_DETOUR_RATIO times as far
# along the roads, with a heap between, gets a trail round it (a loop round one heap, as Endor's). A pond never
# does: a pond is served by one touch, and a loop round it serves nothing more.
SHORTCUT_MAX_GAP_WORLD = 400.0
SHORTCUT_MIN_DETOUR_RATIO = 3.0
# Mesh cells: spurs alone grow a tree, and a link from a trail end to the nearest road meets it on
# the near side of whatever lies between, so it encloses nothing (four rounds of connector rules added no cell to the
# an earlier forest test, which held nine islands of 9+ ha that open ground rings). The mesh pass plans the cell first: it rings an
# island of rough ground (heap or ground over the climb limit) with a trail round the island's far side from the web,
# inside its ring band, the island grown by the learned corridor width (plan_mesh_cells).
# An island is ringed from this share of the learned p50 cell (Endor: 9 ha of 36.9)...
MESH_ISLAND_MIN_P50_RATIO = 0.25
# ...up to this many times the learned p90 cell.
MESH_ISLAND_MAX_P90_RATIO = 1.3
# The cut across a ring band that keeps an arc off the side of the island the web already passes: band cells this
# far or nearer from the cut's ray. Two cells thick, so no diagonal step slips through it.
MESH_SEAM_HALF_WIDTH_CELLS = 1.0
# An arc runs round a stretch of the island the web leaves open over at least this turn, seen from the island's
# middle: a narrower gap between two roads closes a sliver beside them.
MESH_MIN_GAP_DEGREES = 45.0
# Rings stop at this multiple of the reference's corridor km per km2: under purpose_gate's corridor factor (1.3), as
# carving spreads the planned web's length a little (Yavin seed 2: 46.6 planned km measured 1.85 km per km2).
MESH_MAX_WEB_LENGTH_RATIO = 1.2
MESH_KIND_ROUGH = "rough"   # an island of heap or climb ground (with any pond or water against it)
MESH_KIND_GROUND = "ground"  # a disc of open ground the size of the learned p50 cell (_list_ground_discs)
MESH_KIND_POND = "pond"     # a pond's keep-off ring alone: its cell holds no rough ground, so it counts as open
# An island's outcome: added, or the first check its ring failed, or the reason the pass stopped before it.
MESH_ADDED = "added"
MESH_NO_ARC = "no_arc"              # no way inside the ring band joins the web round the island's far side
MESH_SHARE = "share"                # the ring paints past the learned trail share
MESH_NO_CELL = "no_cell"            # the ring closes no new counted cell round the island
MESH_OPEN_SHARE = "open_share"      # the ring leaves more cells of open ground than the learned share of them
MESH_LENGTH = "length"              # the ring takes the web's km per playable km2 past the reference's corridor km
MESH_JUNCTIONS = "junctions"        # the ring's junctions take the web's open-junction share under the learned one
MESH_FAIRNESS = "fairness"          # the ring raises the team spread (_is_fair_addition)
MESH_LOOP_RULE = "loop_rule"        # the ring closes a ring round another pond or fails the shipped face rule
MESH_REASONS: tuple[str, ...] = (MESH_NO_ARC, MESH_SHARE, MESH_LENGTH, MESH_NO_CELL, MESH_OPEN_SHARE, MESH_JUNCTIONS,
                                  MESH_FAIRNESS, MESH_LOOP_RULE)
# Dead ends run on: after the rings, a dead end's trail runs on from its tip to the nearest other
# open road, closing a cell, while the web's dead-end share (dead ends over dead ends and junctions) stands above this
# multiple of the reference's (run_on_dead_ends). The forest replay went from 3 cells to 6 this way.
MESH_RUN_ON_DEAD_END_SHARE_RATIO = 1.0
# The dead-end stop waits until the planned web holds this share of the learned enclosed cells per km2, the density
# the rings aim at too (is_mesh_dense). an earlier forest test stopped at 7 cells (0.278 per km2, census gate 0.313) on a
# dead-end share already under Endor's; waiting only for the gate's lower bound (1 / 1.3) planned
# 9 cells that carved to 0.278 before the census counted decks, 0.358 after, while the learned density planned 10
# that carved to 0.318 and 0.397. So the dead-end stop applies only to a reference without a learned cell density.
MESH_RUN_ON_MIN_DENSITY_RATIO = 1.0
# A run on keeps this many planning cells off its own trail (_find_run_on).
RUN_ON_OWN_ROAD_WALL_STEPS = 1
MESH_DENSE = "dense"                # the pass stopped: the web holds the learned density (is_mesh_dense)
MESH_SHARE_REACHED = "share_reached"  # the pass stopped: the web already paints the learned trail share
# Why no trail reached an unserved destination (describe_unserved_wall), beside _describe_blocked_cell's masks.
WALL_APPROACH_RING = "a base's approach ring"
WALL_POND_BAND = "another pond's band (a pond is a leaf)"
UNSERVED_NO_WALL = "no wall: open ground joins it to a road, so the trail share or the pond-ring rule turned it away"
# find_seal_cell finds no wall when no open road lies beyond (every road in an approach ring or a pond band).
UNSERVED_NO_OPEN_ROAD = "no open road to join: every road runs in an approach ring or a pond band"
# A pond is a leaf: its keep-off ring grown by this many planning cells is blocked for every trail but
# its own spur, so no trail passes it on another side and closes a ring round it.
POND_SIDE_STEPS = 3
# Ground the roads close off that is at most this many times its pond ground is a ring round a pond, wider than the
# pond's band: no trail may close one (list_pond_rings).
POND_RING_MAX_AREA_RATIO = 6.0
# Fair markers: captures and reinforcement points stand at clearings and pockets in
# pairs, one on each team's side, whose travel from the two bases matches crosswise within this share. Half the
# balance tolerance, since the roads built later bend away from the least-cost walk the travel is measured on.
MARKER_PAIR_TOLERANCE_RATIO = BALANCE_TOLERANCE_RATIO * HALF_RATIO
# A pair with a marker at a place may miss by up to this share instead, three quarters of the balance tolerance: a
# place gives a marker its reason (f34 2a), and the lanes follow the matched walks (_follow_matched_walks), so the
# roads miss by about what the walks do and stay under tools_layout.MAX_APPLY_BALANCE_SPREAD_RATIO. One place is
# enough: on relief that is not point-symmetric few places have a matching place across the map (Endor seed 0 after
# the evenness redraws, the reference revision: 2 place pairs, none for the lanes), and at open ground's half tolerance a place
# matched open ground only in one cluster of places the marker spacing let stand once, so half the markers stood on
# bare lattice ground.
MARKER_PLACE_PAIR_TOLERANCE_RATIO = BALANCE_TOLERANCE_RATIO * 0.75
# A pair matched on its roads (a lane pair, whose lanes follow its walks, or captures off the lanes on their predicted
# roads) has no road bend left to reserve for, so where too few pairs stand at the tolerances above its rung tries
# again at each of these in turn, while pairs are still wanted (the desert stood 1 of 2 pairs, and 2
# at 0.1). The last stays a tenth under the balance gate for the bends the predicted roads still miss.
ROAD_PAIR_TOLERANCE_RATIO = BALANCE_TOLERANCE_RATIO * 0.9
RELAXED_ROAD_PAIR_TOLERANCE_RATIOS: tuple[float, ...] = (MARKER_PLACE_PAIR_TOLERANCE_RATIO, ROAD_PAIR_TOLERANCE_RATIO)
# Without a trail web plan_layout's branches stray from the predicted roads, so a capture pair off the lanes matched at
# a relaxed tolerance stands only when a trial plan with it stays balanced (_add_standing_pairs); at most this many
# trial plans per relaxed step, a few seconds each.
MAX_TRIAL_PLANS_PER_STEP = 4
# A capture is contested: its own team's travel is at least this share of both teams' together (0.5 is midway). A
# reinforcement point backs its own team, so it may stand nearer home.
CAPTURE_MIN_OWN_TRAVEL_RATIO = 0.42
REINFORCEMENT_MIN_OWN_TRAVEL_RATIO = 0.15
# Where too few contested pairs stand, a capture may stand this near its own team: the crosswise match keeps the pair
# fair wherever it stands. On a river between the bases the contested ground shrinks to the crossings (real an earlier run
# forest map: 0 of 4 pairs); shipped Endor's own two captures stand at 0.28 and 0.35.
CAPTURE_FALLBACK_MIN_OWN_TRAVEL_RATIO = 0.25
# A capture lies between the bases: the walk from one base by way of it to the other is at most this many times the
# walk between the bases.
CAPTURE_MAX_DETOUR_RATIO = 1.6
# Markers stand at least this far apart, and outside the bases' approach clearance by this margin, so a marker's
# trail never runs inside an approach ring.
MARKER_SPACING_WORLD = 600.0
MARKER_APPROACH_MARGIN_WORLD = 200.0
# A reinforcement point may stand as near the other markers as the reference's own nearest capture-to-reinforcement
# spacing, never nearer than this shipped low (Yavin 331; Tatooine 387, Bespin 346, Dathomir 347; 11 of 24 shipped
# maps under 600, a review_marker_spacing) and never farther than MARKER_SPACING_WORLD (all 32
# matched reinforcement pairs were crowded at 600).
REINFORCEMENT_MIN_SPACING_WORLD = 331.0
# Kinds of place a capture or reinforcement point stands at (shipped Endor: markers sit at junctions, and 80% of
# junctions are clearings).
MARKER_PLACE_KINDS: tuple[str, ...] = (PLACE_CLEARING, PLACE_POCKET)
# Where too few clearings and pockets match (flat ground reads as one clearing), a marker may stand on open ground: any
# walkable planning cell on a lattice this far apart. Pairs at places are always tried first.
MARKER_OPEN_GROUND = "open_ground"
OPEN_GROUND_SPACING_WORLD = 200.0
# One finer candidate lattice when the ordinary search misses a required marker kind or stands fewer pairs than asked:
# half its spacing, rounded to whole planning cells. Marker spacing, fairness, climb limits and the drop ring stay
# unchanged; the finer lattice is a separate search, not a superset of the ordinary candidates.
REFINED_OPEN_GROUND_SPACING_WORLD = (round(OPEN_GROUND_SPACING_WORLD * HALF_RATIO / COARSE_STEP_WORLD)
                                      * COARSE_STEP_WORLD)
# A fair pair is one marker per team.
MARKERS_PER_PAIR = 2
# Rim exit candidates: every RIM_EXIT_SPACING_WORLD along a line RIM_EXIT_INSET_WORLD inside the playable edge, on
# open road ground whose strip out to the edge stays under the climb limit (Endor's three rim exits stand on flat
# corridor ends; 27 of the comb's 41 stood on slopes or rim masses). The strip is searched this many insets
# out, so the edge the line was inset from is always found.
RIM_EXIT_SPACING_WORLD = 400.0
RIM_EXIT_INSET_WORLD = 80.0
RIM_EXIT_REACH_WORLD = PLACE_REACH_WORLD
RIM_EXIT_EDGE_SEARCH_INSETS = 2
# The painted share is reported, not targeted: quota spur ends wait while it is over the learned share by more than
# this factor, and optional spur ends are added only while it is under by more.
SHARE_TOLERANCE_RATIO = 1.3
# What a trail's far end is when it is no place: a shortcut ends on another road.
ROUTE_END_ROAD = "road"
DESTINATION_BASE_EXIT = "base_exit"
DESTINATION_LANDMARK = "landmark"
# PlannedDestination roles: a base exit; a place every route plan must reach; a spur end in the learned label mix;
# an optional spur end that serves the painted share when it falls short.
ROLE_EXIT = "exit"
ROLE_REQUIRED = "required"
ROLE_QUOTA = "quota"
ROLE_OPTIONAL = "optional"
# A road cell where at least this many roads meet is a junction.
JUNCTION_MIN_ROADS = 3
# plan_layout's climb warning names at most this many stretches per road, steepest first.
MAX_NAMED_CLIMB_STRETCHES = 3
# Smoothing draws a road up to this far off the bridge strip it was routed along; points that near count as on it.
CROSSING_SNAP_MARGIN_WORLD = 2 * COARSE_STEP_WORLD
# A road's leg over a crossing gets collinear points this far apart at most: the stored spline (paths.curve_of,
# Catmull-Rom) bowed a two-point foot-to-foot leg 99 world units off a deck's axis.
CROSSING_LEG_MAX_SPACING_WORLD = COARSE_STEP_WORLD
NEIGHBOUR_STEPS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, DIAGONAL_RATIO), (1, -1, DIAGONAL_RATIO), (-1, 1, DIAGONAL_RATIO), (-1, -1, DIAGONAL_RATIO))

Point = tuple[float, float]
Cell = tuple[int, int]


@dataclass(frozen=True)
class Place:
    """A place on the session map a trail can serve (tools_layout reads them with reference.find_destinations)."""
    kind: str               # route_profile.PLACE_KINDS, not the marker kinds
    position: Point         # a pond's middle, a clearing's most open cell
    reach_world: float      # a route this near position serves it


@dataclass(frozen=True)
class PlannedDestination:
    """A place the plan serves (plan_destinations), at the point a route ends at or passes."""
    kind: str               # route_profile.PLACE_KINDS, DESTINATION_BASE_EXIT or DESTINATION_LANDMARK
    position: Point         # a pond's shore point, an exit on the approach ring, a marker, a place
    reach_world: float
    role: str               # ROLE_EXIT, ROLE_REQUIRED, ROLE_QUOTA or ROLE_OPTIONAL
    base_index: int = -1    # an exit's base
    bearing_degrees: float = 0.0  # an exit's bearing from its base, as route_profile.measure_exit_bearings_degrees


@dataclass(frozen=True)
class LayoutRequest:
    bases: tuple[Point, Point]
    captures: tuple[Point, ...]
    lane_count: int
    choke_count: int
    seed: int
    avoid: tuple[tuple[Point, ...], ...] = ()
    # Trail mesh mode adds trails: purpose routes for a learned trail network (is_trail_web), else looping trails
    # between captures and pads until the dirt share is reached.
    is_trail_mesh: bool = False
    pads: tuple[Point, ...] = ()
    trail_share_ratio: float = TRAIL_SHARE_RATIO
    # The painted trail width the share is measured at, not the carved width: the busiest tier's width.
    trail_width_world: float = DEFAULT_TRAIL_WIDTH_WORLD
    route_profile: RouteProfile | None = None
    reinforcements: tuple[Point, ...] = ()
    # The session map's own places (clearings, pockets, overlooks, ponds, rim exits) plan_destinations chooses from.
    destinations: tuple[Place, ...] = ()
    # A learned purpose profile with a trail network switches the mesh to purpose routes (plan_purpose_routes).
    purpose_profile: PurposeProfile | None = None
    # Physical vehicle approaches from the reference; corridor skeleton branches can overcount them.
    approach_count_range: tuple[int, int] | None = None
    # Along the approach ring, how far apart a base's neighbouring exits stand at least: a learned opening plus a
    # separator (base_separators.BaseSeparation), so a separator fits between every two exit roads and each exit leads
    # out through its own opening. None keeps EXIT_MIN_SEPARATION_DEGREES alone and lets exits face any way.
    exit_spacing_world: float | None = None
    # The reference's share of enclosed cells that hold no rough ground (tools_layout.read_learned_open_cell_share;
    # Endor 4 of 10): the mesh pass leaves at most this share of open cells. 0 allows none.
    open_cell_share: float = 0.0
    # The reference's nearest capture-to-reinforcement spacing (route_profile.PurposeProfile.capture_reinforcement_
    # spacing_world): how near a reinforcement point may stand to the other markers
    # (measure_marker_spacing_world). None or 0 keeps MARKER_SPACING_WORLD.
    reinforcement_spacing_world: float | None = None


@dataclass(frozen=True, eq=False)
class Terrain:
    """The map as the planner reads it: world heights, editor slope degrees, the playable mask and its median."""
    heights_world: np.ndarray
    slope_degrees: np.ndarray
    play_mask: np.ndarray
    playable_median_world: float
    # Ground every road keeps off (recorded ponds and their clearance); None keeps nothing off.
    keep_off_mask: np.ndarray | None = None
    # Heap (outcrop) ground that purpose trails go around; None when the plan has no trail network.
    heap_mask: np.ndarray | None = None
    # The valley floors shape_reference_relief generated between its massifs (tools_terrain.GENERATED_HEAP_CELLS and
    # GENERATED_VALLEY_SKELETONS): every road reads the skeleton as the corridor floor (measure_valley_off_ratio).
    # None on a map whose relief was not generated as massifs.
    massif_mask: np.ndarray | None = None
    valley_skeleton: np.ndarray | None = None
    # Water no road crosses but on a bridge (Water passability and river ribbons), and every stored river or canyon
    # channel, which says whether the map is split; None for a map without either.
    water_mask: np.ndarray | None = None
    channel_mask: np.ndarray | None = None
    # The bridges and fords a road may cross water or a channel on.
    crossings: tuple[Crossing, ...] = ()
    # Vertices on or beside a stored channel's walls (its reach plus a bank, playability.rasterize_channel_reach) that
    # pocket, pond and rim exit destinations keep off; None keeps nothing off.
    channel_lip_mask: np.ndarray | None = None
    # Vertices the census reads as a pocket (reference.read_pocket_ground), which a pocket trail's paint keeps to;
    # None when the plan has no trail network.
    pocket_ground: np.ndarray | None = None
    # Vertices of woods ground (InfantryOnly forest): a mesh cell holding some holds rough ground, as one holding a
    # heap does; None reads no woods.
    woods_mask: np.ndarray | None = None
    # Vertices close_forest_ground will close (tools_layout.with_planned_woods), read while no forest is closed yet:
    # routes are planned before the forest, so a mesh cell holding them holds woods to come. Ground within
    # planned_woods_shoulder_world of a road stays open (the learned road shoulder); None plans no woods.
    planned_woods_mask: np.ndarray | None = None
    planned_woods_shoulder_world: float = 0.0
    # Vertices relief edits hold (tools_layout.read_choke_held_ground: plates, stored corridors, bridge decks and their
    # approaches, the frame footprint), which a choke flank hill keeps off; None holds nothing.
    held_mask: np.ndarray | None = None


@dataclass(frozen=True)
class Crossing:
    """A bridge or ford the plan may cross on (tools_layout reads the recorded place_bridge decks and the stored Ford
    paths across channels): its centre line from one foot to the other, and its width."""
    deck_id: int | None          # the bridge's object id; None for a ford
    start: Point
    end: Point
    width_world: float
    ford_path: str | None = None  # the stored Ford path's name; None for a bridge

    def describe(self) -> str:
        return f"ford {self.ford_path}" if self.deck_id is None else f"deck {self.deck_id}"


@dataclass(frozen=True)
class RouteCrossing:
    """A planned road that crosses a bridge or ford, by its index in LayoutPlan.routes."""
    route_index: int
    crossing: Crossing


@dataclass(frozen=True)
class Route:
    kind: str                    # "lane" (base to base), "branch" (to a capture, reinforcement point or base exit)
                                 # or "trail" (mesh mode)
    cells: tuple[Cell, ...]
    points: tuple[Point, ...]
    length_world: float
    # "base", "capture", "objective" (an objective mesh trail), or what a purpose route serves at its far end:
    # a route_profile.PLACE_* kind, DESTINATION_* or ROUTE_END_ROAD
    ends_at: str
    # Carved and painted at this share of the road width: the learned width of its tier over the busiest tier's.
    width_ratio: float = 1.0
    tier: str = TIER_MAIN        # route_profile.ROUTE_TIERS
    # A trail into a clearing or onto an overlook (_build_purpose_route): the place, inside whose reach (reach_world
    # round its position) the trail is painted but not carved, and where the paint alone runs on to past the last point.
    uncarved_end: PlannedDestination | None = None
    painted_tip: Point | None = None
    # Each bridge or ford leg the route crosses, foot to foot (snap_routes_to_crossings): carving lays these straight,
    # without the road's meander (terrain_noise.meander_curve straight_spans), so the road keeps the deck axis.
    crossing_spans: tuple[tuple[Point, Point], ...] = ()


@dataclass(frozen=True)
class Separator:
    lanes: tuple[int, int]
    is_landform: bool
    obstacle_area_square_world: float
    # When no landform separates the lanes: a ridge to raise between them with shape_landform.
    suggested_points: tuple[Point, ...] = ()
    suggested_width_world: float = 0.0


@dataclass(frozen=True)
class Choke:
    lane: int
    is_proposed: bool
    centre: Point
    width_world: float
    polygon: tuple[Point, ...]
    flank_polygons: tuple[tuple[Point, ...], ...] = ()
    # The bridge whose deck pinches the lane (list_bridge_chokes); None for a choke on the ground.
    deck_id: int | None = None


@dataclass(frozen=True)
class CaptureBalance:
    capture: Point
    team_distances_world: tuple[float, float]


@dataclass(frozen=True)
class LayoutChecks:
    has_no_closed_loop: bool
    loop_problems: tuple[str, ...]
    has_capture_lane: bool
    has_landform_separators: bool
    is_balanced: bool
    balance_spread_ratio: float
    mirror_ratio: float
    is_mirror_free: bool


@dataclass(frozen=True)
class LayoutPlan:
    routes: tuple[Route, ...]
    separators: tuple[Separator, ...]
    chokes: tuple[Choke, ...]
    landmark_sites: tuple[Point, ...]
    capture_balance: tuple[CaptureBalance, ...]
    checks: LayoutChecks
    attempts: int
    warnings: tuple[str, ...] = field(default_factory=tuple)
    # Share of the playable ground within half a trail width of any planned road.
    trail_share_ratio: float = 0.0
    # The planned trail web's shape (measure_network_shape); None when the plan has no trail web.
    network_shape: NetworkShape | None = None
    # What the purpose routes serve (plan_destinations), and those no route could reach.
    destinations: tuple[PlannedDestination, ...] = ()
    unserved: tuple[PlannedDestination, ...] = ()
    # The roads that cross a bridge, and whether a stored river or canyon alone parts the bases' ground.
    crossings: tuple[RouteCrossing, ...] = ()
    is_split_by_channel: bool = False
    # What the mesh pass ringed and why each other island got no ring; None without a learned trail web.
    mesh: MeshReport | None = None
    # Per unserved destination, in its order, the mask that kept trails from it (describe_unserved_wall).
    unserved_walls: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class CoarseGrid:
    heights_world: np.ndarray
    rise_world: np.ndarray
    play_mask: np.ndarray
    avoid_mask: np.ndarray
    slope_degrees: np.ndarray
    blocked: np.ndarray
    base_cost: np.ndarray
    heap_mask: np.ndarray
    keep_off_mask: np.ndarray
    # Planning cells touching ground at or over the rolling slope (TRAIL_STEEP_COST_RATIO).
    steep_mask: np.ndarray
    # 0 on the corridor floor (the middle of the passable ground between heaps, ponds and the playable edge, or the
    # generated valley skeleton), rising to 1 at its sides (measure_corridor_off_ratio, measure_valley_off_ratio); all
    # 0 without a learned corridor width or a generated valley skeleton.
    corridor_off_ratio: np.ndarray
    # Planning cells touching ground over the climb limit (slope_map.threshold_degrees): roads keep off them, so a
    # stored route stays under the playability report's route_max_slope_degrees.
    climb_mask: np.ndarray
    # Per planning cell, the steepest vertex in the square round it (what climb_mask is read from).
    touching_slope_degrees: np.ndarray
    # blocked without climb_mask: off the playable area, avoided, kept off or over the road limit. A landmark keeps
    # clear of this only, as the climb limit is a road rule and a site on gentle climb ground is still level enough.
    impassable_mask: np.ndarray
    # Whether blocked holds climb_mask: False only where no way between the bases stays under the climb limit.
    is_climb_limited: bool = True
    # Planning cells on a bridge's centre strip (open over water and over the causeway's steep sides), and cells
    # touching a stored river or canyon channel; build_coarse_grid always sets both, all False without them.
    crossing_mask: np.ndarray | None = None
    channel_mask: np.ndarray | None = None
    # Planning cells touching woods ground (Terrain.woods_mask); build_coarse_grid always sets it, all False without.
    woods_mask: np.ndarray | None = None
    # Planning cells on Terrain.planned_woods_mask, and its shoulder; build_coarse_grid always sets the mask, all
    # False without.
    planned_woods_mask: np.ndarray | None = None
    planned_woods_shoulder_world: float = 0.0
    # Planning cells on Terrain.held_mask; build_coarse_grid always sets it, all False without.
    held_mask: np.ndarray | None = None


def to_world(cell: Cell) -> Point:
    return float(cell[1] * COARSE_STEP_WORLD), float(cell[0] * COARSE_STEP_WORLD)


def to_cell(point: Point, shape: tuple[int, int]) -> Cell:
    row: int = min(max(round(point[1] / COARSE_STEP_WORLD), 0), shape[0] - 1)
    col: int = min(max(round(point[0] / COARSE_STEP_WORLD), 0), shape[1] - 1)
    return row, col


def _coarse_world_grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape, dtype=np.float64)
    return cols * COARSE_STEP_WORLD, rows * COARSE_STEP_WORLD


def rasterize_polygons(polygons: tuple[tuple[Point, ...], ...], shape: tuple[int, int]) -> np.ndarray:
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = _coarse_world_grid(shape)
    mask: np.ndarray = np.zeros(shape, dtype=bool)
    for polygon in polygons:
        mask |= shaping.inside_polygon(list(polygon), grid_x, grid_y)
    return mask


def measure_distance_world(obstacles: np.ndarray, radius_world: float = DISTANCE_SEARCH_RADIUS_WORLD) -> np.ndarray:
    """Distance from each coarse cell to the nearest obstacle cell, capped at ``radius_world``."""
    radius_cells: int = math.ceil(radius_world / COARSE_STEP_WORLD)
    distance: np.ndarray = np.full(obstacles.shape, radius_world)
    padded: np.ndarray = np.pad(obstacles, radius_cells, constant_values=False)
    height: int
    width: int
    height, width = obstacles.shape
    for row_offset in range(-radius_cells, radius_cells + 1):
        for col_offset in range(-radius_cells, radius_cells + 1):
            offset_world: float = math.hypot(row_offset, col_offset) * COARSE_STEP_WORLD
            if offset_world >= radius_world:
                continue
            shifted: np.ndarray = padded[radius_cells + row_offset:radius_cells + row_offset + height,
                                         radius_cells + col_offset:radius_cells + col_offset + width]
            distance = np.where(shifted & (offset_world < distance), offset_world, distance)
    return distance


def measure_corridor_off_ratio(blockers: np.ndarray, half_width_world: float) -> np.ndarray:
    """Per planning cell, how far it lies from the corridor floor as a share of the way to the corridor's side: 1 -
    its clearance from blockers over the largest clearance within half_width_world, so 0 on the medial line of the
    passable ground (a valley floor, the middle of a heap gap) and 1 on a blocker."""
    if not blockers.any():
        return np.zeros(blockers.shape)
    clearance_world: np.ndarray = relief_raster.measure_distance_cells(blockers) * COARSE_STEP_WORLD
    radius_cells: int = max(1, round(half_width_world / COARSE_STEP_WORLD))
    floor_clearance_world: np.ndarray = relief_raster.reduce_window(clearance_world, radius_cells, np.maximum)
    return np.clip(1.0 - clearance_world / np.maximum(floor_clearance_world, COARSE_STEP_WORLD), 0.0, 1.0)


def measure_touching_slope_degrees(terrain: Terrain) -> np.ndarray:
    """Per planning cell, the steepest vertex a road through it touches: the square round each cell holds the
    vertices a diagonal step between two cells passes over."""
    return measure_cell_touching_slope_degrees(terrain.slope_degrees)


def measure_cell_touching_slope_degrees(slope_degrees: np.ndarray) -> np.ndarray:
    """measure_touching_slope_degrees on a vertex slope plane."""
    step: int = COARSE_STEP_VERTICES
    return relief_raster.reduce_window(slope_degrees, step - 1, np.maximum)[::step, ::step]


def build_coarse_grid(terrain: Terrain, request: LayoutRequest, noise_seed: int,
                      noise_ratio: float = NOISE_COST_RATIO) -> CoarseGrid:
    """The planning grid; noise_ratio weighs the seeded bend noise (place_fair_markers measures travel without it)."""
    step: int = COARSE_STEP_VERTICES
    heights_world: np.ndarray = terrain.heights_world[::step, ::step]
    shape: tuple[int, int] = heights_world.shape
    slope_degrees: np.ndarray = terrain.slope_degrees[::step, ::step]
    play_mask: np.ndarray = terrain.play_mask[::step, ::step]
    avoid_mask: np.ndarray = rasterize_polygons(request.avoid, shape)
    rise_world: np.ndarray = heights_world - terrain.playable_median_world
    frame_distance_world: np.ndarray = measure_distance_world(~play_mask, FRAME_CLEARANCE_WORLD)
    side_world: float = min(shape) * COARSE_STEP_WORLD
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = _coarse_world_grid(shape)
    noise_scale_world: float = side_world * NOISE_SCALE_SIDE_RATIO
    noise: np.ndarray = (terrain_noise.fbm(grid_x / noise_scale_world, grid_y / noise_scale_world,
                                           noise_seed) + 1.0) * HALF_RATIO
    base_cost: np.ndarray = (1.0 + SLOPE_COST_PER_DEGREE * slope_degrees
                             + HIGH_GROUND_COST_RATIO * np.clip(rise_world / HIGH_GROUND_RISE_WORLD, 0, None)
                             + FRAME_EDGE_COST_RATIO * (1.0 - frame_distance_world / FRAME_CLEARANCE_WORLD)
                             + noise_ratio * noise)
    keep_off_mask: np.ndarray = (terrain.keep_off_mask[::step, ::step] if terrain.keep_off_mask is not None
                                 else np.zeros(shape, dtype=bool))
    heap_mask: np.ndarray = (terrain.heap_mask[::step, ::step] if terrain.heap_mask is not None
                             else np.zeros(shape, dtype=bool))
    is_steep: np.ndarray = terrain.slope_degrees >= relief_profile.ROLLING_SLOPE_MIN_DEGREES
    steep_mask: np.ndarray = relief_raster.grow_mask(is_steep, step - 1)[::step, ::step]
    woods_mask: np.ndarray = (relief_raster.grow_mask(terrain.woods_mask, step - 1)[::step, ::step]
                              if terrain.woods_mask is not None else np.zeros(shape, dtype=bool))
    planned_woods_mask: np.ndarray = (terrain.planned_woods_mask[::step, ::step]
                                      if terrain.planned_woods_mask is not None else np.zeros(shape, dtype=bool))
    touching_slope_degrees: np.ndarray = measure_touching_slope_degrees(terrain)
    crossing_mask: np.ndarray = rasterize_crossings(terrain.crossings, shape)
    # A bridge's causeway falls off steeply into the channel beside it, but its centre strip is graded under the
    # climb limit (place_bridge refuses a closed crossing), so the strip stays open.
    climb_mask: np.ndarray = (touching_slope_degrees > slope_map.threshold_degrees()) & ~crossing_mask
    water_mask: np.ndarray = rasterize_touching(terrain.water_mask, shape) & ~crossing_mask
    channel_mask: np.ndarray = rasterize_touching(terrain.channel_mask, shape)
    # The corridor floor is read across the learned corridor's half width; a plan without a learned purpose profile
    # routes no trail web, so it reads none.
    corridor_width_world: float = (request.purpose_profile.corridor_width_p50_world
                                   if request.purpose_profile is not None else 0.0)
    corridor_off_ratio: np.ndarray = (
        measure_corridor_off_ratio(heap_mask | keep_off_mask | ~play_mask, corridor_width_world * HALF_RATIO)
        if corridor_width_world > 0 else np.zeros(shape))
    if terrain.valley_skeleton is not None and terrain.valley_skeleton.any():
        # Generated valleys are the corridor floor itself: their skeleton replaces the floor read from the heaps. A
        # canyon's skeleton comes without generated massifs (a map with no shape_reference_relief), so they read empty.
        massifs: np.ndarray = (relief_raster.grow_mask(terrain.massif_mask, step - 1)[::step, ::step]
                               if terrain.massif_mask is not None else np.zeros(shape, dtype=bool))
        skeleton: np.ndarray = relief_raster.grow_mask(terrain.valley_skeleton, step - 1)[::step, ::step]
        corridor_off_ratio = measure_valley_off_ratio(skeleton, massifs | keep_off_mask | ~play_mask)
    is_over_road_slope: np.ndarray = (slope_degrees > MAX_ROAD_SLOPE_DEGREES) & ~crossing_mask
    # Ground units cannot cross water, so a road crosses a river only on a bridge's strip. A pond's keep-off ring
    # stays open on a crossing strip too.
    pond_keep_off_mask: np.ndarray = keep_off_mask & ~crossing_mask
    impassable_mask: np.ndarray = ~play_mask | avoid_mask | pond_keep_off_mask | is_over_road_slope | water_mask
    is_climb_limited: bool = can_join_bases(impassable_mask | climb_mask, request)
    blocked: np.ndarray = impassable_mask | climb_mask if is_climb_limited else impassable_mask
    held_mask: np.ndarray = (terrain.held_mask[::step, ::step] if terrain.held_mask is not None
                             else np.zeros(shape, dtype=bool))
    return CoarseGrid(heights_world, rise_world, play_mask, avoid_mask, slope_degrees, blocked, base_cost, heap_mask,
                      keep_off_mask, steep_mask, corridor_off_ratio, climb_mask, touching_slope_degrees,
                      impassable_mask, is_climb_limited, crossing_mask, channel_mask, woods_mask,
                      planned_woods_mask, terrain.planned_woods_shoulder_world, held_mask)


def rasterize_touching(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """Planning cells touching a vertex of ``mask`` (the square a road step through the cell passes over, as
    measure_touching_slope_degrees reads it); all False for None."""
    if mask is None:
        return np.zeros(shape, dtype=bool)
    step: int = COARSE_STEP_VERTICES
    return relief_raster.grow_mask(mask, step - 1)[::step, ::step]


def rasterize_crossings(crossings: tuple[Crossing, ...], shape: tuple[int, int]) -> np.ndarray:
    """Planning cells on each crossing's centre strip, foot to foot and the deck's width across."""
    return rasterize_polygons(tuple(outline_crossing_strip(crossing) for crossing in crossings), shape)


def outline_crossing_strip(crossing: Crossing) -> tuple[Point, ...]:
    """A crossing's centre strip as a polygon, foot to foot and the deck's width across."""
    start: np.ndarray = np.asarray(crossing.start)
    end: np.ndarray = np.asarray(crossing.end)
    along: np.ndarray = end - start
    half_across: np.ndarray = (np.array((-along[1], along[0])) / float(np.linalg.norm(along))
                               * crossing.width_world * HALF_RATIO)
    return tuple(tuple(point.tolist()) for point in (start - half_across, end - half_across,
                                                     end + half_across, start + half_across))


def measure_valley_off_ratio(skeleton: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """Per planning cell, its distance from the valley skeleton as a share of the way across to the nearest side
    (a massif, a pond or the playable edge): 0 on the skeleton, 1 on a side. Valleys of any width read alike."""
    from_skeleton_cells: np.ndarray = relief_raster.measure_distance_cells(skeleton)
    from_side_cells: np.ndarray = relief_raster.measure_distance_cells(sides)
    across_cells: np.ndarray = np.maximum(from_skeleton_cells + from_side_cells, 1.0)
    return np.where(sides, 1.0, np.clip(from_skeleton_cells / across_cells, 0.0, 1.0))


def can_join_bases(blocked: np.ndarray, request: LayoutRequest) -> bool:
    """Whether open ground joins the two bases' hubs (BASE_HUB_RADIUS_WORLD, open whatever lies under them), read
    four-connected: a way only a diagonal step opens counts as none."""
    shape: tuple[int, int] = blocked.shape
    hubs: list[np.ndarray] = [_hub_mask(shape, base, BASE_HUB_RADIUS_WORLD) for base in request.bases]
    labels: np.ndarray
    labels, _ = relief_raster.label_components(~blocked | hubs[0] | hubs[1])
    shared_labels: set[int] = set(labels[hubs[0]].tolist()) & set(labels[hubs[1]].tolist())
    return bool(shared_labels - {0})


def find_least_cost_path(cost: np.ndarray, blocked: np.ndarray, start: Cell, goal: np.ndarray) -> tuple[Cell, ...]:
    """Dijkstra over 8 neighbours from ``start`` to the nearest cell of the ``goal`` mask; empty if unreachable."""
    height: int
    width: int
    height, width = cost.shape
    best: dict[Cell, float] = {start: 0.0}
    previous: dict[Cell, Cell] = {}
    heap: list[tuple[float, Cell]] = [(0.0, start)]
    while heap:
        distance, cell = heapq.heappop(heap)
        if distance > best.get(cell, math.inf):
            continue
        if goal[cell]:
            route: list[Cell] = [cell]
            while route[-1] in previous:
                route.append(previous[route[-1]])
            return tuple(reversed(route))
        for row_step, col_step, length_ratio in NEIGHBOUR_STEPS:
            neighbour: Cell = (cell[0] + row_step, cell[1] + col_step)
            if not (0 <= neighbour[0] < height and 0 <= neighbour[1] < width) or blocked[neighbour]:
                continue
            step_cost: float = (cost[cell] + cost[neighbour]) * HALF_RATIO * length_ratio
            candidate: float = distance + step_cost
            if candidate < best.get(neighbour, math.inf):
                best[neighbour] = candidate
                previous[neighbour] = cell
                heapq.heappush(heap, (candidate, neighbour))
    return ()


def _hub_mask(shape: tuple[int, int], centre: Point, radius_world: float) -> np.ndarray:
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = _coarse_world_grid(shape)
    return np.hypot(grid_x - centre[0], grid_y - centre[1]) <= radius_world


def _route_mask(shape: tuple[int, int], routes: list[tuple[Cell, ...]]) -> np.ndarray:
    mask: np.ndarray = np.zeros(shape, dtype=bool)
    for cells in routes:
        for cell in cells:
            mask[cell] = True
    return mask


def smooth_route_points(cells: tuple[Cell, ...], start: Point, end: Point, seed: int = 0) -> tuple[Point, ...]:
    """World points along a staircase cell route, smoothed and thinned; the end points stay exact."""
    raw: np.ndarray = np.array([to_world(cell) for cell in cells], dtype=np.float64)
    if len(raw) > OUTPUT_SMOOTHING_CELLS:
        kernel: np.ndarray = np.ones(OUTPUT_SMOOTHING_CELLS) / OUTPUT_SMOOTHING_CELLS
        padded: np.ndarray = np.pad(raw, ((OUTPUT_SMOOTHING_CELLS // 2,) * 2, (0, 0)), mode="edge")
        raw = np.column_stack([np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(2)])
    kept: list[Point] = [start]
    kept.extend((float(x), float(y)) for x, y in raw[OUTPUT_POINT_SPACING_CELLS:-1:OUTPUT_POINT_SPACING_CELLS])
    kept.append(end)
    points: np.ndarray = np.asarray(kept)
    distances_world: np.ndarray = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if distances_world[-1] == 0:
        return (start, end)
    # Two samples per maximum run leave room for lateral displacement without a long final segment.
    sample_count: int = math.ceil(distances_world[-1] / (MAX_STRAIGHT_ROUTE_WORLD * HALF_RATIO)) + 1
    samples_world: np.ndarray = np.linspace(0, distances_world[-1], sample_count)
    sampled: np.ndarray = np.column_stack([np.interp(samples_world, distances_world, points[:, axis])
                                           for axis in range(2)])
    headings: np.ndarray = sampled[2:] - sampled[:-2]
    lengths_world: np.ndarray = np.maximum(np.linalg.norm(headings, axis=1), MIN_DIRECTION_LENGTH_WORLD)
    normals: np.ndarray = np.column_stack((-headings[:, 1], headings[:, 0])) / lengths_world[:, None]
    rng: np.random.Generator = np.random.default_rng(seed)
    # Alternating nonzero offsets survive integer reply rounding; unrestricted draws can round back into a line.
    sides: np.ndarray = np.where(np.arange(len(normals)) % 2, -1.0, 1.0)
    jitter_world: np.ndarray = (sides * rng.uniform(ROUTE_JITTER_MIN_CELLS, ROUTE_JITTER_MAX_CELLS, len(normals))
                                * COARSE_STEP_WORLD)
    sampled[1:-1] += normals * jitter_world[:, None]
    return tuple((float(x), float(y)) for x, y in sampled)


def measure_polyline_world(points: tuple[Point, ...]) -> float:
    return float(np.sum(np.hypot(*np.diff(np.asarray(points), axis=0).T))) if len(points) > 1 else 0.0


def choose_lane_waypoints(request: LayoutRequest, rng: np.random.Generator, side_world: float) -> list[Point]:
    """One seeded waypoint per lane, alternating sides of the base axis, at different offsets and fractions along it.

    A least-cost lane between two bases is its own image under the swap of the bases. Fractions that never mirror
    each other about the axis midpoint keep the point and the line reflection from mapping one lane onto another."""
    first: np.ndarray = np.asarray(request.bases[0])
    second: np.ndarray = np.asarray(request.bases[1])
    axis: np.ndarray = second - first
    normal: np.ndarray = np.array((-axis[1], axis[0])) / max(float(np.linalg.norm(axis)), COARSE_STEP_WORLD)
    first_side: float = float(rng.choice((-1.0, 1.0)))
    waypoints: list[Point] = []
    for index in range(request.lane_count):
        fraction: float = float(rng.uniform(*LANE_WAYPOINT_FRACTION_RANGES[index]))
        offset_world: float = side_world * float(rng.uniform(*LANE_WAYPOINT_OFFSET_SIDE_RATIOS[index]))
        side: float = first_side * (1.0 if index % 2 == 0 else -1.0)
        waypoint: np.ndarray = first + axis * fraction + normal * side * offset_world
        waypoints.append((float(waypoint[0]), float(waypoint[1])))
    return waypoints


def _nearest_open_cell(blocked: np.ndarray, cell: Cell) -> Cell | None:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(~blocked)
    if not len(rows):
        return None
    nearest: int = int(np.argmin((rows - cell[0]) ** 2 + (cols - cell[1]) ** 2))
    return int(rows[nearest]), int(cols[nearest])


def _pick_lane_exit(exits: Sequence[PlannedDestination], base_index: int, base: Point, waypoint: Point,
                    used: set[PlannedDestination], travel: BaseTravel | None) -> PlannedDestination | None:
    """The exit of a base a lane leaves by toward waypoint: for a capture, the exit nearest the bearing its walk
    leaves by (travel; choose_base_exits aims an exit there), so the lane leg is the walk place_fair_markers matched;
    otherwise the exit whose bearing turns least from the waypoint's, exits no lane uses yet first."""
    own: list[PlannedDestination] = [item for item in exits if item.base_index == base_index]
    walk_bearing: float | None = travel.find_exit_bearing(base_index, waypoint) if travel is not None else None
    if walk_bearing is not None:
        return min(own, key=lambda item: _measure_turn_degrees(item.bearing_degrees, walk_bearing), default=None)
    toward_degrees: float = math.degrees(math.atan2(waypoint[1] - base[1], waypoint[0] - base[0]))
    return min(own, key=lambda item: (item in used, _measure_turn_degrees(item.bearing_degrees, toward_degrees)),
               default=None)


def plan_lanes(grid: CoarseGrid, request: LayoutRequest, rng: np.random.Generator,
               exits: Sequence[PlannedDestination] = (), travel: BaseTravel | None = None) -> list[tuple[Cell, ...]]:
    """Base-to-base lanes through seeded waypoints, moved onto the captures with the bases' walks in travel
    (route_lanes_by_captures); later lanes also pay a toll near earlier ones. With base exits,
    a lane leaves and enters each base by an exit stub (plan_exit_stub; _pick_lane_exit with the bases' walks in
    travel) and keeps outside the approach rings between them."""
    shape: tuple[int, int] = grid.base_cost.shape
    hubs: np.ndarray = _hub_mask(shape, request.bases[0], BASE_HUB_RADIUS_WORLD) | _hub_mask(
        shape, request.bases[1], BASE_HUB_RADIUS_WORLD)
    blocked: np.ndarray = (grid.blocked | find_approach_discs(shape, request) if exits
                           else grid.blocked & ~hubs)
    side_world: float = min(shape) * COARSE_STEP_WORLD
    separation_world: float = side_world * LANE_SEPARATION_SIDE_RATIO
    lanes: list[tuple[Cell, ...]] = []
    used_exits: set[PlannedDestination] = set()
    # Lanes keep to the corridor floors: a trail web's, where its lanes are its main trails, and generated valleys.
    lane_cost: np.ndarray = measure_lane_cost(grid)
    waypoints: list[Point] = choose_lane_waypoints(request, rng, side_world)
    assert travel is not None or not exits, "lanes leaving by base exits need the bases' walks"
    lane_captures: list[Point] = []
    if travel is not None:
        lane_captures = list_lane_captures(request.captures, travel, request)
        # Walks from a base hub are one tree, so two lanes along them share their first stretch and close a ring:
        # without exits only the lane captures' lanes follow the walks, and later lanes keep their seeded waypoints.
        waypoints = route_lanes_by_captures(waypoints, request.captures if exits else lane_captures, lane_captures)
    # Such a later lane keeps out of every capture's reach and off the earlier lanes outside the hubs: place_fair_markers
    # predicted the other captures' roads along their branches to the lane captures' lanes (plan_branches), and a lane
    # passing a capture or merging into a lane would shortcut them for one team (where none fits, it is left out).
    is_keeping_off_captures: bool = travel is not None and not exits
    # A trail web touches each pond once, so a later lane passes a pond only on an earlier lane's road. Without a
    # trail web there is no such rule: keep-off ground there can be a river, which every lane must cross.
    pond_bands: list[tuple[tuple[PlannedDestination, ...], np.ndarray]] = (
        _build_pond_bands(grid, (), find_approach_discs(shape, request)) if is_trail_web(request) else [])
    crossing_labels: np.ndarray
    crossing_count: int
    crossing_labels, crossing_count = relief_raster.label_components(
        grid.crossing_mask if grid.crossing_mask is not None else np.zeros(shape, dtype=bool))
    used_crossings: set[int] = set()
    for waypoint in waypoints:
        cost: np.ndarray = lane_cost.copy()
        if lanes:
            near_world: np.ndarray = measure_distance_world(_route_mask(shape, lanes), separation_world)
            cost += np.where(hubs, 0.0, LANE_SEPARATION_COST_RATIO * (1.0 - near_world / separation_world))
        is_walk_lane: bool = bool(exits) or waypoint in lane_captures
        lane_blocked: np.ndarray = blocked
        if is_keeping_off_captures and not is_walk_lane:
            lane_blocked = (blocked | _list_capture_reach(shape, request.captures)
                            | (relief_raster.grow_mask(_route_mask(shape, lanes), 1) & ~hubs))
        if _nearest_open_cell(lane_blocked, to_cell(waypoint, shape)) is None:
            break
        stubs: list[tuple[Cell, ...]] = [(to_cell(base, shape),) for base in request.bases]
        if exits:
            lane_exits: list[PlannedDestination | None] = [
                _pick_lane_exit(exits, index, base, waypoint, used_exits, travel)
                for index, base in enumerate(request.bases)]
            if None in lane_exits:
                continue
            stubs = [plan_exit_stub(grid, request, base, lane_exit)
                     for base, lane_exit in zip(request.bases, lane_exits)]
            if not all(stubs):
                continue
            used_exits.update(lane_exit for lane_exit in lane_exits if lane_exit is not None)
        # Capture walks are trees: their shared bridge bypasses the separation toll. Reserve a used strip
        # while another crossing remains, and validate cached walks against that same reservation.
        reserved_crossings: np.ndarray = np.isin(crossing_labels, tuple(used_crossings))
        has_unused_crossing: bool = len(used_crossings) < crossing_count
        original_blocked: np.ndarray = lane_blocked
        if has_unused_crossing:
            lane_blocked = lane_blocked | reserved_crossings
        closed_bands: np.ndarray = _build_closed_band_mask(shape, pond_bands, lanes)
        legs: list[tuple[Cell, ...]] = _follow_matched_walks(travel, waypoint, stubs) if is_walk_lane else []
        forbidden: np.ndarray = closed_bands | (reserved_crossings if has_unused_crossing else False)
        if any(forbidden[cell] for leg in legs for cell in leg):
            legs = []
        if not legs and closed_bands.any():
            legs = _find_lane_legs(cost, lane_blocked | closed_bands, waypoint, stubs)
        if not legs:
            # A lane must exist: where no way passes the pond on the earlier lane, it keeps to the lane rules alone.
            legs = _find_lane_legs(cost, lane_blocked, waypoint, stubs)
        if not legs and has_unused_crossing:
            # A disconnected or avoided spare deck cannot carry a lane. Keep a reachable shared crossing;
            # the finished plan reports the shortage instead of silently dropping the lane.
            legs = _find_lane_legs(cost, original_blocked, waypoint, stubs)
        if not legs:
            continue
        # A leg that doubles back over the other near the waypoint would make the lane revisit a point.
        lanes.append(_drop_doubling_back(stubs[0][:-1] + legs[0] + legs[1][1:] + tuple(reversed(stubs[1]))[1:]))
        used_crossings.update(int(crossing_labels[cell]) for cell in lanes[-1] if crossing_labels[cell])
    return lanes


def _build_closed_band_mask(shape: tuple[int, int],
                            pond_bands: list[tuple[tuple[PlannedDestination, ...], np.ndarray]],
                            lanes: list[tuple[Cell, ...]]) -> np.ndarray:
    """Where a later lane may not run: inside every pond band an earlier lane runs in, except on those lanes' own
    cells. The later lane then passes the pond on the existing road and joins it at the band rim, outside a shore's
    reach, so the lanes do not fork beside the pond."""
    earlier_lanes: np.ndarray = _route_mask(shape, lanes)
    closed: np.ndarray = np.zeros(shape, dtype=bool)
    for _, band in pond_bands:
        if (band & earlier_lanes).any():
            closed |= band
    return closed & ~earlier_lanes


def _find_lane_legs(cost: np.ndarray, blocked: np.ndarray, waypoint: Point,
                    stubs: list[tuple[Cell, ...]]) -> list[tuple[Cell, ...]]:
    """A lane's two least-cost legs off blocked: from the first stub's end to the open cell nearest waypoint, then on
    to the second stub's end. Empty when no cell is open or a leg cannot be found."""
    shape: tuple[int, int] = cost.shape
    via: Cell | None = _nearest_open_cell(blocked, to_cell(waypoint, shape))
    if via is None:
        return []
    leg_blocked: np.ndarray = blocked.copy()
    for stub in stubs:
        leg_blocked[stub[-1]] = False
    legs: list[tuple[Cell, ...]] = []
    for leg_start, leg_end in ((stubs[0][-1], via), (via, stubs[1][-1])):
        goal: np.ndarray = np.zeros(shape, dtype=bool)
        goal[leg_end] = True
        leg: tuple[Cell, ...] = find_least_cost_path(cost, leg_blocked, leg_start, goal)
        if not leg:
            return []
        legs.append(leg)
    return legs


def _list_capture_reach(shape: tuple[int, int], captures: Sequence[Point]) -> np.ndarray:
    """Planning cells within MARKER_REACH_WORLD of a capture, where a road reaches it (measure_balance)."""
    reach: np.ndarray = np.zeros(shape, dtype=bool)
    for capture in captures:
        reach |= _hub_mask(shape, capture, MARKER_REACH_WORLD)
    return reach


def _follow_matched_walks(travel: BaseTravel | None, waypoint: Point,
                          stubs: list[tuple[Cell, ...]]) -> list[tuple[Cell, ...]]:
    """A lane's two legs along the bases' walks to waypoint (BaseTravel.trace_walk), the first from its stub's end to
    waypoint and the second on to the other stub's end: the walks place_fair_markers matched, so each team's road to
    a capture is its matched walk, not a least-cost leg the bend noise may straighten. Empty unless both walks leave
    by the stubs the lane leaves by."""
    if travel is None:
        return []
    walks: list[tuple[Cell, ...]] = [travel.trace_walk(index, waypoint) for index in range(len(stubs))]
    if not all(walks) or any(walk[0] != stub[-1] for walk, stub in zip(walks, stubs)):
        return []
    return [walks[0], tuple(reversed(walks[1]))]


def route_lanes_by_captures(waypoints: list[Point], captures: Sequence[Point],
                            lane_captures: Sequence[Point]) -> list[Point]:
    """A trail web's lanes are its main roads and run by way of the captures (contested points stand on the main
    roads): each seeded waypoint, in turn, moves to the nearest of lane_captures (list_lane_captures) no earlier lane
    took, else to the nearest other capture. A team's road to a capture is then its lane leg, the least-cost walk
    place_fair_markers matched the capture pairs on."""
    free: list[Point] = list(captures)
    routed: list[Point] = []
    for waypoint in waypoints:
        if not free:
            routed.append(waypoint)
            continue
        pool: list[Point] = [capture for capture in free if capture in lane_captures] or free
        nearest: Point = min(pool, key=lambda capture: math.dist(capture, waypoint))
        free.remove(nearest)
        routed.append(nearest)
    return routed


def measure_lane_cost(grid: CoarseGrid) -> np.ndarray:
    """The lane cost: the ground cost and the corridor floor at LANE_CORRIDOR_OFF_COST_RATIO."""
    return grid.base_cost + LANE_CORRIDOR_OFF_COST_RATIO * grid.corridor_off_ratio


def _drop_doubling_back(lane: tuple[Cell, ...]) -> tuple[Cell, ...]:
    """Cut the excursion between a cell's first and last visit, leaving a simple path."""
    last_visit: dict[Cell, int] = {cell: index for index, cell in enumerate(lane)}
    simple: list[Cell] = []
    index: int = 0
    while index < len(lane):
        simple.append(lane[index])
        index = last_visit[lane[index]] + 1
    return tuple(simple)


def plan_branches(grid: CoarseGrid, request: LayoutRequest,
                  lanes: list[tuple[Cell, ...]]) -> tuple[list[tuple[Cell, ...]], list[Point]]:
    """One dead-end branch from each capture the lanes do not pass to the nearest lane, on the rules
    predict_capture_roads predicts its roads by (the trail cost, kept off the approach rings and climbs), so both
    teams' roads to it run to that join; captures no branch can reach are returned apart. Only the lanes by way of the
    lane captures are joined: plan_lanes keeps a lane by a seeded waypoint out of every capture's reach."""
    shape: tuple[int, int] = grid.base_cost.shape
    capture_reach: np.ndarray = _list_capture_reach(shape, request.captures)
    capture_lanes: list[tuple[Cell, ...]] = [lane for lane in lanes if any(capture_reach[cell] for cell in lane)]
    # Captures all off the lanes (a hand-placed set no lane passes) join whichever lane is nearest.
    join_lanes: list[tuple[Cell, ...]] = capture_lanes or lanes
    lane_mask: np.ndarray = _route_mask(shape, join_lanes)
    cost: np.ndarray = measure_trail_cost(grid, join_lanes)
    blocked: np.ndarray = grid.blocked | grid.climb_mask | find_approach_discs(shape, request)
    branches: list[tuple[Cell, ...]] = []
    unreachable: list[Point] = []
    for capture in request.captures:
        if _is_served(lane_mask, PlannedDestination(PLACE_CAPTURE, capture, MARKER_REACH_WORLD, ROLE_REQUIRED)):
            continue
        start: Cell = to_cell(capture, shape)
        branch: tuple[Cell, ...] = _find_join(cost, blocked, start, lane_mask)
        if not branch:
            # A capture on ground over the climb limit is still joined, on the lane rules: it must be reachable.
            branch = _find_join(cost, blocked & ~grid.climb_mask, start, lane_mask)
        if not branch:
            unreachable.append(capture)
            continue
        branches.append(branch)
    return branches, unreachable


def _measure_near_road(routes: list[tuple[Cell, ...]], shape: tuple[int, int], width_world: float) -> np.ndarray:
    half_width_world: float = width_world * HALF_RATIO
    # Search one unit past the half width so cells exactly at it get a measured distance, not the cap.
    return measure_distance_world(_route_mask(shape, routes), half_width_world + 1) <= half_width_world


def measure_trail_share(routes: Sequence[tuple[tuple[Cell, ...], float]], play_mask: np.ndarray,
                        trail_width_world: float) -> float:
    """Share of the playable cells under the painted roads, each (cells, width ratio) route painted at its width ratio
    of trail_width_world (rasterize_route_widths)."""
    if not routes or not play_mask.any():
        return 0.0
    painted: np.ndarray = rasterize_route_widths(routes, play_mask.shape, trail_width_world)
    return float(np.count_nonzero(painted & play_mask)) / float(np.count_nonzero(play_mask))


def plan_trails(grid: CoarseGrid, request: LayoutRequest, routes: list[tuple[Cell, ...]]) -> list[tuple[Cell, ...]]:
    """Secondary trails between objective pairs, nearest pairs first, until the requested dirt share is reached.
    They may close loops: a trail mesh is the reference's own shape."""
    shape: tuple[int, int] = grid.base_cost.shape
    ends: list[Point] = [*request.captures, *request.pads]
    pairs: list[tuple[int, int]] = sorted(itertools.combinations(range(len(ends)), 2),
                                          key=lambda pair: math.dist(ends[pair[0]], ends[pair[1]]))
    trails: list[tuple[Cell, ...]] = []
    # A trail is a shortcut for whichever team is nearer; one that unbalances the network is skipped.
    current_spread_ratio: float
    _, current_spread_ratio = measure_balance(routes, request, shape)
    spread_limit_ratio: float = max(BALANCE_TOLERANCE_RATIO, current_spread_ratio)
    for first, second in pairs:
        is_full: bool = measure_trail_share([(cells, 1.0) for cells in routes + trails], grid.play_mask,
                                            request.trail_width_world) >= request.trail_share_ratio
        if is_full or len(trails) >= MAX_TRAIL_COUNT:
            break
        start: Cell = to_cell(ends[first], shape)
        goal: np.ndarray = np.zeros(shape, dtype=bool)
        goal[to_cell(ends[second], shape)] = True
        near_world: np.ndarray = measure_distance_world(_route_mask(shape, routes + trails), TRAIL_TOLL_DISTANCE_WORLD)
        cost: np.ndarray = grid.base_cost + TRAIL_ROUTE_TOLL_RATIO * (1.0 - near_world / TRAIL_TOLL_DISTANCE_WORLD)
        trail: tuple[Cell, ...] = find_least_cost_path(cost, grid.blocked & ~goal, start, goal)
        if not trail:
            continue
        trail = _drop_doubling_back(trail)
        spread_with_trail_ratio: float
        _, spread_with_trail_ratio = measure_balance(routes + trails + [trail], request, shape)
        if spread_with_trail_ratio <= spread_limit_ratio and not find_route_loop_problems(grid, request, routes + trails + [trail]):
            trails.append(trail)
    return trails


def find_route_loop_problems(grid: CoarseGrid, request: LayoutRequest,
                             routes: list[tuple[Cell, ...]]) -> tuple[str, ...]:
    # Deferred because the agent registers tools importing this planner. Both paths use the same array-only judge.
    from ..regularity import Finding, find_closed_routes

    painted: np.ndarray = rasterize_route_widths([(cells, 1.0) for cells in routes],
                                                 grid.play_mask.shape, request.trail_width_world)
    findings: list[Finding] = find_closed_routes(
        painted, np.asarray((COARSE_STEP_WORLD, COARSE_STEP_WORLD)), heights_world=grid.heights_world,
        playable_mask=grid.play_mask, team_base_positions=np.asarray(request.bases))
    return tuple("a route loop exceeds the shipped forest face rule" for _ in findings)


@dataclass(frozen=True)
class NetworkShape:
    """A planned road network read the way route_profile reads a painted web."""
    length_km: float
    junction_count: int
    dead_end_count: int
    cell_count: int


def _build_adjacency(routes: list[tuple[Cell, ...]]) -> dict[Cell, set[Cell]]:
    neighbours: dict[Cell, set[Cell]] = {}
    for cells in routes:
        for first, second in zip(cells, cells[1:]):
            neighbours.setdefault(first, set()).add(second)
            neighbours.setdefault(second, set()).add(first)
    return neighbours


def _list_network_nodes(adjacency: dict[Cell, set[Cell]], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Masks of the junction cells (three or more roads meet) and the dead-end cells (one road)."""
    junctions: np.ndarray = np.zeros(shape, dtype=bool)
    dead_ends: np.ndarray = np.zeros(shape, dtype=bool)
    for cell, neighbours in adjacency.items():
        junctions[cell] = len(neighbours) >= JUNCTION_MIN_ROADS
        dead_ends[cell] = len(neighbours) == 1
    return junctions, dead_ends


def measure_network_shape(routes: list[tuple[Cell, ...]], painted: np.ndarray, play_mask: np.ndarray) -> NetworkShape:
    """Length, junctions (those within JUNCTION_MERGE_WORLD counted once), dead ends, and the cells of at least
    MIN_ENCLOSED_CELL_HECTARES the painted roads enclose: painted widths close slivers a centreline graph leaves open,
    so cells are counted as route_profile counts them on the painted web."""
    shape: tuple[int, int] = play_mask.shape
    adjacency: dict[Cell, set[Cell]] = _build_adjacency(routes)
    length_world: float = _measure_network_length_world(adjacency)
    junctions: np.ndarray
    dead_ends: np.ndarray
    junctions, dead_ends = _list_network_nodes(adjacency, shape)
    merge_steps: int = max(1, round(JUNCTION_MERGE_WORLD / COARSE_STEP_WORLD * HALF_RATIO))
    labels: np.ndarray
    labels, _ = relief_raster.label_components(relief_raster.grow_mask(junctions, merge_steps))
    min_cells: float = MIN_ENCLOSED_CELL_HECTARES * HECTARE_SQUARE_WORLD / COARSE_STEP_WORLD ** 2
    cell_count: int = sum(bool(cell.sum() >= min_cells) for cell in list_enclosed_cells(play_mask, painted))
    return NetworkShape(length_world / METRES_PER_KILOMETRE, len(np.unique(labels[junctions])),
                        int(dead_ends.sum()), cell_count)


def _measure_network_length_world(adjacency: dict[Cell, set[Cell]]) -> float:
    """The network's length, each edge between neighbouring planning cells counted once."""
    edges: set[frozenset[object]] = {frozenset((cell, neighbour)) for cell, neighbours in adjacency.items()
                                     for neighbour in neighbours}
    return sum(math.dist(*edge) for edge in edges) * COARSE_STEP_WORLD


def list_enclosed_cells(play_mask: np.ndarray, roads: np.ndarray) -> list[np.ndarray]:
    """The playable ground the roads mask closes off from the playable edge, one mask per cell, largest first."""
    ground: np.ndarray = play_mask & ~roads
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(ground)
    open_labels: set[int] = set(np.unique(labels[~relief_raster.shrink_mask(play_mask, 1)]).tolist())
    sizes: np.ndarray = np.bincount(labels.ravel(), minlength=count + 1)
    enclosed: list[int] = [label for label in range(1, count + 1) if label not in open_labels]
    return [labels == label for label in sorted(enclosed, key=lambda label: -sizes[label])]


def _measure_session_km2(play_mask: np.ndarray) -> float:
    return float(np.count_nonzero(play_mask)) * shaping.CELL ** 2 / SQUARE_KILOMETRE_SQUARE_WORLD


def _list_exit_rays(terrain: Terrain, base: Point) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bearings round a base every EXIT_BEARING_STEP_DEGREES, the vertex rows and columns of each bearing's ray from
    the base hub to EXIT_PROBE_BEYOND_WORLD past the approach ring, and whether each ray is open: on the playable
    ground and off the ponds all the way."""
    bearings_degrees: np.ndarray = np.arange(0.0, DEGREES_PER_TURN, EXIT_BEARING_STEP_DEGREES)
    radii_world: np.ndarray = np.arange(BASE_HUB_RADIUS_WORLD,
                                        BASE_APPROACH_RING_WORLD + EXIT_PROBE_BEYOND_WORLD + 1, EXIT_PROBE_STEP_WORLD)
    angles: np.ndarray = np.radians(bearings_degrees)[:, None]
    rows: np.ndarray = np.rint((base[1] + radii_world * np.sin(angles)) / shaping.CELL).astype(int)
    cols: np.ndarray = np.rint((base[0] + radii_world * np.cos(angles)) / shaping.CELL).astype(int)
    shape: tuple[int, int] = terrain.heights_world.shape
    is_inside: np.ndarray = ((rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])).all(axis=1)
    rows = np.clip(rows, 0, shape[0] - 1)
    cols = np.clip(cols, 0, shape[1] - 1)
    keep_off: np.ndarray = (terrain.keep_off_mask if terrain.keep_off_mask is not None
                            else np.zeros(shape, dtype=bool))
    is_open: np.ndarray = is_inside & terrain.play_mask[rows, cols].all(axis=1) & ~keep_off[rows, cols].any(axis=1)
    return bearings_degrees, rows, cols, is_open


def _measure_exit_scores(terrain: Terrain, base: Point, trend_rise_world: np.ndarray,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The exit bearings round a base (_list_exit_rays) and, per bearing, how hard its ray's ground is to leave by:
    slope, heap and rise over the trend, seeded within EXIT_SCORE_JITTER_RATIO; inf where the ray is not open."""
    bearings_degrees: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    is_open: np.ndarray
    bearings_degrees, rows, cols, is_open = _list_exit_rays(terrain, base)
    heap: np.ndarray = (terrain.heap_mask if terrain.heap_mask is not None
                        else np.zeros(terrain.heights_world.shape, dtype=bool))
    hardness: np.ndarray = (terrain.slope_degrees[rows, cols].mean(axis=1) / slope_map.threshold_degrees()
                            + EXIT_HEAP_COST_RATIO * heap[rows, cols].mean(axis=1)
                            + np.clip(trend_rise_world[rows, cols], 0, None).mean(axis=1)
                            / TREND_RISE_COST_SCALE_WORLD)
    jitter: np.ndarray = rng.uniform(1.0, 1.0 + EXIT_SCORE_JITTER_RATIO, len(bearings_degrees))
    return bearings_degrees, np.where(is_open, hardness * jitter, np.inf)


def _measure_turn_degrees(first_degrees: float, second_degrees: float) -> float:
    return abs((first_degrees - second_degrees + DEGREES_PER_TURN / 2) % DEGREES_PER_TURN - DEGREES_PER_TURN / 2)


def _measure_signed_turn_degrees(bearing_degrees: float, from_degrees: float) -> float:
    return (bearing_degrees - from_degrees + DEGREES_PER_TURN / 2) % DEGREES_PER_TURN - DEGREES_PER_TURN / 2


def _measure_exit_separation_degrees(request: LayoutRequest, wanted: int) -> float:
    """How far apart a base's exits stand: EXIT_MIN_SEPARATION_DEGREES, widened to the learned exit spacing along the
    approach ring, but never so wide that wanted exits no longer fit across the front half."""
    if request.exit_spacing_world is None:
        return EXIT_MIN_SEPARATION_DEGREES
    learned_degrees: float = math.degrees(request.exit_spacing_world / BASE_APPROACH_RING_WORLD)
    if wanted > 1:
        learned_degrees = min(learned_degrees, 2 * EXIT_FRONT_HALF_TURN_DEGREES / (wanted - 1))
    return max(EXIT_MIN_SEPARATION_DEGREES, learned_degrees)


@dataclass(frozen=True)
class ExitSpacing:
    """How far apart one base's exits stand: separation_degrees, but EXIT_CROSS_OPENING_SPACING_RATIO of it (at least
    EXIT_MIN_SEPARATION_DEGREES) between two straight-stub exits in different openings (opening_ids, by walk start
    bearing, from measure_base_travel; walked starts have none). The learned spacing leaves room for a separator
    between two exit roads; straight exits in different openings already have closed ground between them (an earlier forest test:
    base 0's openings stood 65-70 degrees apart against a 78-degree spacing, so it kept one exit of 3). A walked exit
    keeps the full spacing: its stub may cross the ring away from its bearing (Endor seed 1: a walked exit at 270
    degrees crossed at 296 and merged with the exit at 305)."""
    separation_degrees: float
    opening_ids: Mapping[float, int]

    def measure_degrees(self, first_degrees: float, second_degrees: float) -> float:
        first_opening: int | None = self.opening_ids.get(first_degrees)
        second_opening: int | None = self.opening_ids.get(second_degrees)
        is_across_openings: bool = (first_opening is not None and second_opening is not None
                                    and first_opening != second_opening)
        if not is_across_openings:
            return self.separation_degrees
        return max(EXIT_MIN_SEPARATION_DEGREES, self.separation_degrees * EXIT_CROSS_OPENING_SPACING_RATIO)


def _is_apart(bearing_degrees: float, chosen: list[float], spacing: ExitSpacing) -> bool:
    return all(_measure_turn_degrees(bearing_degrees, other) >= spacing.measure_degrees(bearing_degrees, other)
               for other in chosen)


def _count_room_for_exits(chosen: list[float], open_bearings_degrees: np.ndarray, front_degrees: float,
                          spacing: ExitSpacing) -> int:
    """How many more exits fit beside chosen among the open front bearings: packed from one end of the front arc to
    the other, the most a line of bearings spacing apart can hold."""
    free_bearings_degrees: list[float] = sorted(
        (float(bearing) for bearing in open_bearings_degrees if _is_apart(float(bearing), chosen, spacing)),
        key=lambda bearing: _measure_signed_turn_degrees(bearing, front_degrees))
    room: int = 0
    last_degrees: float | None = None
    for bearing in free_bearings_degrees:
        is_past_last: bool = last_degrees is None or (
            _measure_signed_turn_degrees(bearing, last_degrees) >= spacing.measure_degrees(bearing, last_degrees))
        if is_past_last:
            room += 1
            last_degrees = bearing
    return room


def _add_spread_exits(chosen: list[float], bearings_degrees: np.ndarray, scores: np.ndarray, wanted: int,
                      front_degrees: float, spacing: ExitSpacing) -> None:
    """Appends to chosen, easiest bearing first, the exits a learned spacing allows: a bearing is taken only when the
    exits still to come fit beside it (_count_room_for_exits), so an easy bearing mid-front never crowds the base down
    to fewer exits than its front can hold."""
    open_bearings_degrees: np.ndarray = bearings_degrees[np.isfinite(scores)]
    reachable: int = min(wanted, len(chosen) + _count_room_for_exits(chosen, open_bearings_degrees, front_degrees,
                                                                      spacing))
    for index in np.argsort(scores):
        if len(chosen) >= reachable or not np.isfinite(scores[index]):
            return
        bearing: float = float(bearings_degrees[index])
        if not _is_apart(bearing, chosen, spacing):
            continue
        trial: list[float] = chosen + [bearing]
        if len(trial) + _count_room_for_exits(trial, open_bearings_degrees, front_degrees, spacing) >= reachable:
            chosen.append(bearing)


def choose_base_exits(terrain: Terrain, request: LayoutRequest, profile: PurposeProfile, rng: np.random.Generator,
                      travel: BaseTravel) -> list[PlannedDestination]:
    """Each base's exits (design decision 2): the learned corridor openings per base (the reference's mean, within its
    fewest and most), aimed at the captures and its own reinforcement points first (_aim_exits_at_markers), the rest
    on the approach ring where the generated ground opens most easily (_measure_exit_scores), at least
    EXIT_MIN_SEPARATION_DEGREES apart. With a learned exit spacing they stand that far apart along the ring and face
    the base's front first (_add_spread_exits): an earlier run exits 314 apart left no room for a separator, so each base read one
    opening. Only bearings a road can leave by are exits: those whose straight stub
    measure_base_travel walked out along (travel.start_bearings_degrees), so a stub into a massif flank over the climb
    limit, or one ending in ground the open map does not reach, is never chosen and then dropped. None without a
    learned range."""
    fewest: int
    most: int
    fewest, most = request.approach_count_range or profile.corridor_base_exit_range
    if most == 0:
        return []
    mean_count: float = (sum(request.approach_count_range) * HALF_RATIO if request.approach_count_range
                         else profile.corridor_base_exit_mean)
    wanted: int = min(max(round(mean_count), fewest, 1), most)
    trend_rise_world: np.ndarray = terrain.heights_world - relief_raster.low_pass_relief(
        terrain.heights_world, RISE_TREND_SCALE_WORLD)
    separation_degrees: float = _measure_exit_separation_degrees(request, wanted)
    exits: list[PlannedDestination] = []
    for base_index, base in enumerate(request.bases):
        bearings_degrees, scores = _measure_exit_scores(terrain, base, trend_rise_world, rng)
        if travel.start_bearings_degrees is not None:
            is_walked: np.ndarray = np.isin(bearings_degrees, travel.start_bearings_degrees[base_index])
            scores = np.where(is_walked, scores, np.inf)
        other_base: Point = request.bases[1 - base_index]
        front_degrees: float = math.degrees(math.atan2(other_base[1] - base[1], other_base[0] - base[0]))
        front_scores: np.ndarray = scores
        spacing: ExitSpacing = ExitSpacing(separation_degrees, travel.read_opening_ids(base_index))
        if request.exit_spacing_world is not None:
            is_front: np.ndarray = np.array([_measure_turn_degrees(float(bearing), front_degrees)
                                             <= EXIT_FRONT_HALF_TURN_DEGREES for bearing in bearings_degrees])
            front_scores = np.where(is_front, scores, np.inf)
        chosen: list[float] = _aim_exits_at_markers(request, base_index, bearings_degrees, front_scores, wanted,
                                                    travel, spacing)
        if request.exit_spacing_world is not None:
            _add_spread_exits(chosen, bearings_degrees, front_scores, wanted, front_degrees, spacing)
        # A front too closed for the learned count takes the rest behind the base, so the base keeps its exit count.
        for index in np.argsort(scores):
            if len(chosen) == wanted or not np.isfinite(scores[index]):
                break
            bearing: float = float(bearings_degrees[index])
            if _is_apart(bearing, chosen, spacing):
                chosen.append(bearing)
        for bearing in sorted(chosen):
            angle: float = math.radians(bearing)
            position: Point = (base[0] + BASE_APPROACH_RING_WORLD * math.cos(angle),
                               base[1] + BASE_APPROACH_RING_WORLD * math.sin(angle))
            exits.append(PlannedDestination(DESTINATION_BASE_EXIT, position, COARSE_STEP_WORLD, ROLE_EXIT,
                                            base_index, bearing))
    return exits


def _aim_exits_at_markers(request: LayoutRequest, base_index: int, bearings_degrees: np.ndarray, scores: np.ndarray,
                          wanted: int, travel: BaseTravel, spacing: ExitSpacing) -> list[float]:
    """Up to wanted exit bearings of bases[base_index], spacing apart. First the bearing each capture's walk
    from this base leaves by (travel): the lanes run by way of the captures and leave by those exits (plan_lanes), so
    a team's road to a capture is the walk place_fair_markers matched. A lane capture (list_lane_captures) comes
    first, so its bearing is never dropped for a nearer capture's: a lane leaving by a neighbouring exit would not
    follow the matched walk. Two lanes whose walks leave closer than spacing share an exit, as two exits
    that close would read as one. Then one per own reinforcement point (EXIT_MARKER_AIM_WORLD), nearest
    first: the lowest-scored open bearing within EXIT_MARKER_AIM_TURN_DEGREES of it."""
    base: Point = request.bases[base_index]
    other_base: Point = request.bases[1 - base_index]
    chosen: list[float] = []
    lane_captures: list[Point] = list_lane_captures(request.captures, travel, request)
    by_distance: list[Point] = sorted(request.captures, key=lambda point: math.dist(point, base))
    for capture in sorted(by_distance, key=lambda point: point not in lane_captures):
        walk_bearing: float | None = travel.find_exit_bearing(base_index, capture)
        if walk_bearing is None:
            continue
        # A learned spacing closes the bearings behind the base (choose_base_exits): a walk leaving that way gets none.
        # Walk bearings are drawn from bearings_degrees (travel.start_bearings_degrees), so the match is exact.
        is_closed: bool = (request.exit_spacing_world is not None
                           and not np.isfinite(scores[bearings_degrees == walk_bearing]).any())
        if not is_closed and _is_apart(walk_bearing, chosen, spacing) and len(chosen) < wanted:
            chosen.append(walk_bearing)
    own_markers: list[Point] = sorted(
        (marker for marker in request.reinforcements
         if math.dist(marker, base) <= min(EXIT_MARKER_AIM_WORLD, math.dist(marker, other_base))),
        key=lambda marker: math.dist(marker, base))
    for marker in own_markers:
        if len(chosen) == wanted:
            break
        toward_degrees: float = math.degrees(math.atan2(marker[1] - base[1], marker[0] - base[0]))
        candidates: list[int] = [
            index for index, bearing in enumerate(bearings_degrees)
            if np.isfinite(scores[index])
            and _measure_turn_degrees(float(bearing), toward_degrees) <= EXIT_MARKER_AIM_TURN_DEGREES
            and _is_apart(float(bearing), chosen, spacing)]
        if candidates:
            chosen.append(float(bearings_degrees[min(candidates, key=lambda index: scores[index])]))
    return chosen


def _find_shore_point(terrain: Terrain, pond: Place) -> Point | None:
    """The dry playable vertex outside the ponds' keep-off ring and off any channel lip nearest the pond's middle: a
    spur ends there, beside the water but on ground a route may cross. None without dry ground."""
    keep_off: np.ndarray = (terrain.keep_off_mask if terrain.keep_off_mask is not None
                            else np.zeros(terrain.play_mask.shape, dtype=bool))
    if terrain.channel_lip_mask is not None:
        keep_off = keep_off | terrain.channel_lip_mask
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(terrain.play_mask & ~keep_off)
    if not len(rows):
        return None
    nearest: int = int(np.argmin(np.hypot(cols * shaping.CELL - pond.position[0],
                                          rows * shaping.CELL - pond.position[1])))
    return float(cols[nearest] * shaping.CELL), float(rows[nearest] * shaping.CELL)


def list_rim_exit_places(terrain: Terrain, request: LayoutRequest) -> list[Place]:
    """Rim exit candidates: vertices RIM_EXIT_INSET_WORLD inside the playable edge, at least RIM_EXIT_SPACING_WORLD
    apart, off ponds, outside the bases' approach rings, on the open road ground (find_open_road_ground) and with
    their strip out to the edge under the climb limit (is_edge_strip_under_climb_limit)."""
    inset_steps: int = max(1, round(RIM_EXIT_INSET_WORLD / shaping.CELL))
    inner: np.ndarray = relief_raster.shrink_mask(terrain.play_mask, inset_steps)
    edge: np.ndarray = inner & ~relief_raster.shrink_mask(inner, 1)
    if terrain.keep_off_mask is not None:
        edge &= ~terrain.keep_off_mask
    road_ground: np.ndarray = find_open_road_ground(terrain.slope_degrees, terrain.play_mask, terrain.keep_off_mask)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(edge)
    places: list[Place] = []
    for row, col in zip(rows, cols):
        point: Point = (float(col * shaping.CELL), float(row * shaping.CELL))
        if not road_ground[to_cell(point, road_ground.shape)] or not is_edge_strip_under_climb_limit(terrain, point):
            continue
        is_clear_of_bases: bool = all(math.dist(point, base) > BASE_APPROACH_RING_WORLD for base in request.bases)
        is_spaced: bool = all(math.dist(point, place.position) >= RIM_EXIT_SPACING_WORLD for place in places)
        if is_clear_of_bases and is_spaced:
            places.append(Place(PLACE_RIM_EXIT, point, RIM_EXIT_REACH_WORLD))
    return places


def is_edge_strip_under_climb_limit(terrain: Terrain, point: Point) -> bool:
    """Whether every playable vertex on the straight strip from point out to the nearest playable edge stays under the
    climb limit: a rim exit's trail leads off the map there, so a slope or a rim mass on the strip closes it."""
    strip: np.ndarray | None = list_edge_strip_vertices(terrain.play_mask, point,
                                                        RIM_EXIT_INSET_WORLD * RIM_EXIT_EDGE_SEARCH_INSETS)
    if strip is None:
        return False
    return bool((terrain.slope_degrees[strip[:, 0], strip[:, 1]] <= slope_map.threshold_degrees()).all())


def list_edge_strip_vertices(play_mask: np.ndarray, point: Point, reach_world: float) -> np.ndarray | None:
    """The playable (row, col) vertices one cell apart on the straight line from point to the nearest vertex off
    play_mask (beyond the grid counts as off), or None when none lies within reach_world."""
    reach_cells: int = math.ceil(reach_world / shaping.CELL)
    row: int = round(point[1] / shaping.CELL)
    col: int = round(point[0] / shaping.CELL)
    # One vertex of padding stands for the ground beyond the grid; padded index p is grid index p - 1.
    padded: np.ndarray = np.pad(play_mask, 1, constant_values=False)
    top: int = max(row + 1 - reach_cells, 0)
    left: int = max(col + 1 - reach_cells, 0)
    window: np.ndarray = ~padded[top:row + reach_cells + 2, left:col + reach_cells + 2]
    off_rows: np.ndarray
    off_cols: np.ndarray
    off_rows, off_cols = np.nonzero(window)
    if not len(off_rows):
        return None
    off_rows = off_rows + top - 1
    off_cols = off_cols + left - 1
    distances_cells: np.ndarray = np.hypot(off_rows - row, off_cols - col)
    nearest: int = int(np.argmin(distances_cells))
    if distances_cells[nearest] > reach_cells:
        return None
    steps: int = max(1, math.ceil(float(distances_cells[nearest])))
    along_ratio: np.ndarray = np.arange(steps + 1) / steps
    line_rows: np.ndarray = np.rint(row + along_ratio * (off_rows[nearest] - row)).astype(int)
    line_cols: np.ndarray = np.rint(col + along_ratio * (off_cols[nearest] - col)).astype(int)
    is_on_grid: np.ndarray = ((line_rows >= 0) & (line_rows < play_mask.shape[0])
                              & (line_cols >= 0) & (line_cols < play_mask.shape[1]))
    line_rows, line_cols = line_rows[is_on_grid], line_cols[is_on_grid]
    is_playable: np.ndarray = play_mask[line_rows, line_cols]
    # A point already off play_mask (a rim exit's tip past the bounds) has no playable strip toward the edge.
    if not is_playable.any():
        return None
    return np.stack((line_rows[is_playable], line_cols[is_playable]), axis=1)


def count_wanted_rim_exits(profile: PurposeProfile, play_mask: np.ndarray) -> int:
    """The reference's rim exit count scaled by this map's playable area over the reference's (shipped Endor: 3 on
    22.1 km2): the rim exits a plan serves from list_rim_exit_places. Unscaled without a measured reference area."""
    reference_count: int = profile.destination_counts.get(PLACE_RIM_EXIT, 0)
    if profile.playable_km2 <= 0:
        return reference_count
    return round(reference_count * _measure_session_km2(play_mask) / profile.playable_km2)


def is_on_channel_lip(terrain: Terrain, point: Point) -> bool:
    if terrain.channel_lip_mask is None:
        return False
    shape: tuple[int, ...] = terrain.channel_lip_mask.shape
    row: int = min(max(round(point[1] / shaping.CELL), 0), shape[0] - 1)
    col: int = min(max(round(point[0] / shaping.CELL), 0), shape[1] - 1)
    return bool(terrain.channel_lip_mask[row, col])


def _count_served(profile: PurposeProfile, kind: str, available: int, expected_dead_ends: float) -> tuple[int, str]:
    """How many places of kind the routes serve, and in which role: every one of a kind the reference reaches at
    least REQUIRED_REACH_MIN_SHARE of (spur-end kinds too: the purpose gate judges such a kind's reach as an
    invariant, tools_layout._is_required_kind), the learned reach share of a shared-reach kind (ponds), and for
    another spur-end kind its share of the learned dead-end label mix scaled to this map."""
    reach_share: float = profile.reach_shares.get(kind, 0.0)
    if reach_share >= REQUIRED_REACH_MIN_SHARE:
        return available, ROLE_REQUIRED
    if kind in SPUR_END_KINDS:
        return min(available, round(profile.dead_end_label_shares.get(kind, 0.0) * expected_dead_ends)), ROLE_QUOTA
    return min(available, round(reach_share * available)), ROLE_REQUIRED


def plan_destinations(terrain: Terrain, request: LayoutRequest, profile: PurposeProfile, rng: np.random.Generator,
                      travel: BaseTravel) -> tuple[PlannedDestination, ...]:
    """The places the routes will serve, all from this map's own relief, water and edge (request.destinations and
    list_rim_exit_places), never the reference's positions: each base's exits (choose_base_exits), every clearing
    when the reference reaches nearly all of its clearings, ponds to the learned reach share at a shore point, and
    overlooks, pockets and rim exits as spur ends in the learned dead-end label mix (_count_served), each kind in a
    seeded order; candidate rim exits (when the session has none) to count_wanted_rim_exits as a quota. The
    clearings and ponds left over follow as optional spur ends, in seeded order. Pockets and rim exits on a channel
    lip are left out (LIP_AVOIDING_KINDS). Prop clusters are labels only."""
    session_places: list[Place] = [place for place in request.destinations
                                   if not _is_lip_place(terrain, place)]
    places: list[Place] = [*session_places, *[place for place in list_rim_exit_places(terrain, request)
                                              if not _is_lip_place(terrain, place)]]
    session_place_count: int = len(session_places)
    expected_dead_ends: float = float(profile.dead_end_count or 0)
    if profile.playable_km2 > 0:
        expected_dead_ends *= _measure_session_km2(terrain.play_mask) / profile.playable_km2
    planned: list[PlannedDestination] = choose_base_exits(terrain, request, profile, rng, travel)
    optional: list[PlannedDestination] = []
    for kind in SERVED_PLACE_KINDS:
        order_indices: np.ndarray = rng.permutation(len(places))
        of_kind: list[Place] = [places[index] for index in order_indices if places[index].kind == kind]
        is_required_spur_end: bool = (kind in SPUR_END_KINDS
                                      and profile.reach_shares.get(kind, 0.0) >= REQUIRED_REACH_MIN_SHARE)
        session_of_kind: list[Place] = [places[index] for index in order_indices
                                        if index < session_place_count and places[index].kind == kind]
        # Every place of a required spur-end kind must be reached, so it serves the session's own places of the kind
        # (the census's), and the planner's rim exits only when the session has none.
        if is_required_spur_end and session_of_kind:
            of_kind = session_of_kind
        served_count: int
        role: str
        if kind == PLACE_RIM_EXIT and not session_of_kind:
            # list_rim_exit_places offers a candidate every RIM_EXIT_SPACING_WORLD, not places the map has, so its
            # candidates are a quota of the reference's density, never all required.
            served_count, role = min(len(of_kind), count_wanted_rim_exits(profile, terrain.play_mask)), ROLE_QUOTA
        else:
            served_count, role = _count_served(profile, kind, len(of_kind), expected_dead_ends)
        for order, place in enumerate(of_kind):
            target: Point | None = _find_shore_point(terrain, place) if kind == PLACE_POND else place.position
            if target is None:
                continue
            if order < served_count:
                planned.append(PlannedDestination(kind, target, place.reach_world, role))
            # Spur-end kinds past their quota would break the learned dead-end label mix, so they are not optional.
            elif kind not in SPUR_END_KINDS:
                optional.append(PlannedDestination(kind, target, place.reach_world, ROLE_OPTIONAL))
    return tuple(planned + optional)


def _is_lip_place(terrain: Terrain, place: Place) -> bool:
    return place.kind in LIP_AVOIDING_KINDS and is_on_channel_lip(terrain, place.position)


@dataclass(frozen=True)
class FairMarker:
    """A capture or reinforcement point place_fair_markers stands at a place."""
    kind: str                           # PLACE_CAPTURE or PLACE_REINFORCEMENT
    position: Point
    place_kind: str                     # the MARKER_PLACE_KINDS place it stands at, or MARKER_OPEN_GROUND
    travel_world: tuple[float, float]   # the least-cost walk from each base (measure_travel_world)
    # A lane capture: plan_layout runs a lane by way of it (list_lane_captures), so each team's road is its walk.
    is_on_lane: bool = False
    # Each team's road predicted for a capture off the lanes (PlannedRoads.measure_roads), which its pair is matched
    # on; None where the walks are matched (lane captures, contested pairs, reinforcement points).
    road_world: tuple[float, float] | None = None


@dataclass(frozen=True)
class MarkerPairRule:
    """What a marker pair must keep to stand (CAPTURE_PAIR_RULES, REINFORCEMENT_PAIR_RULE)."""
    min_own_travel_ratio: float
    needs_walk_through: bool        # both captures _is_walked_through (only with base exits)
    needs_straddle: bool            # the pair straddles the base-to-base axis the lanes' separation apart
    # A fallback rung stands captures off the contested ground, near one team: there the walks differ widely, so its
    # pairs match walk by walk (_measure_pair_mismatch), and it keeps clear of the pond bands, which the river maps
    # it serves leave trails no way into. The contested rung and the reinforcement points keep R3d's rules: a changed
    # pair count reshuffles every later pair (one rng), and the layer replay's landmark site was crowded out.
    is_fallback: bool = False


# Capture pairs are chosen rung by rung, each rung relaxing one rule, until enough pairs stand; pairs a stricter rung
# chose stay. A rung is a preference, not a gate: the crosswise match alone keeps a pair's walks fair, so a connected
# map always yields its pairs.
CAPTURE_PAIR_RULES: tuple[MarkerPairRule, ...] = (
    MarkerPairRule(CAPTURE_MIN_OWN_TRAVEL_RATIO, needs_walk_through=True, needs_straddle=True),
    MarkerPairRule(CAPTURE_FALLBACK_MIN_OWN_TRAVEL_RATIO, needs_walk_through=True, needs_straddle=True,
                   is_fallback=True),
    MarkerPairRule(CAPTURE_FALLBACK_MIN_OWN_TRAVEL_RATIO, needs_walk_through=False, needs_straddle=True,
                   is_fallback=True),
    MarkerPairRule(CAPTURE_FALLBACK_MIN_OWN_TRAVEL_RATIO, needs_walk_through=False, needs_straddle=False,
                   is_fallback=True),
)
REINFORCEMENT_PAIR_RULE = MarkerPairRule(REINFORCEMENT_MIN_OWN_TRAVEL_RATIO, needs_walk_through=False,
                                          needs_straddle=False)
# Why a matched pair may not stand (_find_pair_obstacle), as counted in PairRungTally.
PAIR_CROWDED = "crowded"
PAIR_UNSTRADDLED = "unstraddled"
PAIR_OBSTACLE_REASONS: dict[str, str] = {PAIR_CROWDED: "the marker spacing", PAIR_UNSTRADDLED: "the straddle rule"}


@dataclass
class PairRungTally:
    """What one rung of pair rules saw and lost, for place_fair_markers' shortfall warning ("Only 1 of
    2 capture pairs" gave no reason)."""
    rung: int
    rule: MarkerPairRule
    # A relaxed step's single tolerance (RELAXED_ROAD_PAIR_TOLERANCE_RATIOS); None at the rung's own tolerances.
    relaxed_tolerance_ratio: float | None = None
    candidate_count: int = 0        # after the rung's walk-through, pond-band, drop-ring and off-lane filters
    one_sided_count: int = 0        # candidates under the own-travel share or over the detour limit
    unmatched_pair_count: int = 0   # team pairs whose travels miss crosswise past the tolerance
    pond_band_pair_count: int = 0   # pairs with a marker in a band of a pond the predicted lanes pass
    crowded_pair_count: int = 0     # within spacing_world of a marker or of each other
    unstraddled_pair_count: int = 0  # on one flank of the base axis, or under the lanes' separation apart
    unbalanced_plan_pair_count: int = 0  # whose trial plan's balance spread passed BALANCE_TOLERANCE_RATIO
    stood_count: int = 0
    spacing_world: float = MARKER_SPACING_WORLD  # how far apart the rung's markers keep (_find_pair_obstacle)

    def describe(self) -> str:
        rules: list[str] = [name for name, is_kept in (("walked through", self.rule.needs_walk_through),
                                                       ("straddling", self.rule.needs_straddle),
                                                       ("fallback", self.rule.is_fallback)) if is_kept]
        rules.append(f"own share {self.rule.min_own_travel_ratio:g}")
        if self.relaxed_tolerance_ratio is not None:
            rules.append(f"tolerance {self.relaxed_tolerance_ratio:g}")
        return (f"rung {self.rung} ({', '.join(rules)}): {self.candidate_count} candidates, {self.one_sided_count} "
                f"under the own share or over the detour; pairs {self.unmatched_pair_count} unmatched, "
                f"{self.pond_band_pair_count} by lane pond bands, {self.crowded_pair_count} crowded by spacing "
                f"{self.spacing_world:.0f}, "
                f"{self.unstraddled_pair_count} unstraddled, {self.unbalanced_plan_pair_count} unbalanced in a trial "
                f"plan; {self.stood_count} stood")


@dataclass(frozen=True)
class MatchedPairs:
    """_list_matched_pairs' pairs and what it turned away."""
    pairs: list[tuple[FairMarker, FairMarker]]
    one_sided_count: int
    unmatched_count: int


@dataclass(frozen=True)
class FairMarkerPlan:
    markers: tuple[FairMarker, ...]
    capture_spread_ratio: float         # measure_travel_spread over the captures
    warnings: tuple[str, ...] = ()
    # measure_balance's spread on the predicted roads (FairMarker.road_world, else the walks); inf when a predicted
    # road cannot reach a capture.
    capture_road_spread_ratio: float = 0.0


@dataclass(frozen=True)
class TravelStart:
    """Where a least-cost walk may begin (measure_travel_world), with what it has walked by then."""
    cell: Cell
    cost: float
    length_world: float


@dataclass(frozen=True, eq=False)
class WalkField:
    """The least-cost walks from a set of starts over the planning grid (measure_travel_world)."""
    length_world: np.ndarray        # per cell, the walk's length in world units; inf where no walk reaches
    start_index: np.ndarray         # per cell, the index in the starts its walk began at; -1 where none
    previous_cell: np.ndarray       # per cell, the flat index of the cell its walk came from; -1 at a start or none

    def trace(self, cell: Cell) -> tuple[Cell, ...]:
        """The walk's cells from its start to cell; empty where no walk reaches."""
        if self.start_index[cell] < 0:
            return ()
        cells: list[Cell] = [cell]
        while self.previous_cell[cells[-1]] >= 0:
            row, col = divmod(int(self.previous_cell[cells[-1]]), self.previous_cell.shape[1])
            cells.append((row, col))
        return tuple(reversed(cells))


@dataclass(frozen=True, eq=False)
class BaseTravel:
    """Each base's least-cost walks over the planning grid (measure_base_travel)."""
    walks: tuple[WalkField, WalkField]
    base_to_base_world: float                       # the first base's walk to the second (inf when none)
    # Per base, the bearing of each walk start's exit stub; None when walks leave from the base hub.
    start_bearings_degrees: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    # Per base, the opening (list_exit_openings, by index) each straight-stub walk start leaves by, parallel to the
    # bearings; None for a start walked round a blocked stub.
    start_opening_ids: tuple[tuple[int | None, ...], tuple[int | None, ...]] | None = None

    @property
    def length_world(self) -> tuple[np.ndarray, np.ndarray]:
        return self.walks[0].length_world, self.walks[1].length_world

    def read_opening_ids(self, base_index: int) -> dict[float, int]:
        """The opening each of bases[base_index]'s straight-stub start bearings leaves by; empty without exit stubs."""
        if self.start_bearings_degrees is None or self.start_opening_ids is None:
            return {}
        return {bearing: opening for bearing, opening in zip(self.start_bearings_degrees[base_index],
                                                             self.start_opening_ids[base_index])
                if opening is not None}

    def find_exit_bearing(self, base_index: int, point: Point) -> float | None:
        """The bearing of the exit the walk from bases[base_index] to point leaves by; None without one."""
        if self.start_bearings_degrees is None:
            return None
        start_index: np.ndarray = self.walks[base_index].start_index
        index: int = int(start_index[to_cell(point, start_index.shape)])
        return self.start_bearings_degrees[base_index][index] if index >= 0 else None

    def trace_walk(self, base_index: int, point: Point) -> tuple[Cell, ...]:
        """The cells of the walk from bases[base_index] (from its exit stub's end) to point."""
        walk: WalkField = self.walks[base_index]
        return walk.trace(to_cell(point, walk.length_world.shape))


def measure_travel_world(cost: np.ndarray, blocked: np.ndarray, starts: Sequence[TravelStart]) -> WalkField:
    """The least-cost walks from the cheapest of starts to every planning cell: Dijkstra on cost over 8 neighbours,
    as find_least_cost_path."""
    height: int
    width: int
    height, width = cost.shape
    best_cost: np.ndarray = np.full(cost.shape, np.inf)
    length_world: np.ndarray = np.full(cost.shape, np.inf)
    start_index: np.ndarray = np.full(cost.shape, -1)
    previous_cell: np.ndarray = np.full(cost.shape, -1)
    heap: list[tuple[float, Cell]] = []
    for index, start in enumerate(starts):
        if start.cost < best_cost[start.cell]:
            best_cost[start.cell] = start.cost
            length_world[start.cell] = start.length_world
            start_index[start.cell] = index
            heapq.heappush(heap, (start.cost, start.cell))
    while heap:
        distance, cell = heapq.heappop(heap)
        if distance > best_cost[cell]:
            continue
        for row_step, col_step, length_ratio in NEIGHBOUR_STEPS:
            neighbour: Cell = (cell[0] + row_step, cell[1] + col_step)
            if not (0 <= neighbour[0] < height and 0 <= neighbour[1] < width) or blocked[neighbour]:
                continue
            candidate: float = distance + (cost[cell] + cost[neighbour]) * HALF_RATIO * length_ratio
            if candidate < best_cost[neighbour]:
                best_cost[neighbour] = candidate
                length_world[neighbour] = length_world[cell] + length_ratio * COARSE_STEP_WORLD
                start_index[neighbour] = start_index[cell]
                previous_cell[neighbour] = cell[0] * width + cell[1]
                heapq.heappush(heap, (candidate, neighbour))
    return WalkField(length_world, start_index, previous_cell)


def has_base_exits(request: LayoutRequest) -> bool:
    """Whether the plan leaves each base by planned exits (choose_base_exits): a trail web with a learned exit range
    (the request's approach_count_range overrides the learned range)."""
    if not is_trail_web(request):
        return False
    approach_range: tuple[int, int] = request.approach_count_range or request.purpose_profile.corridor_base_exit_range
    return approach_range[1] > 0


def measure_base_travel(terrain: Terrain, request: LayoutRequest) -> BaseTravel:
    """Each base's least-cost walks over the whole grid on the lane rules (plan_lanes), without the bend noise (the
    noise is reseeded per plan attempt, so it is no property of the ground). With base exits the walks leave by them
    as the roads do (_list_exit_starts) and keep out of both approach clearances; without, they leave from the base,
    blocked ground open within BASE_HUB_RADIUS_WORLD of either base."""
    grid: CoarseGrid = build_coarse_grid(terrain, request, request.seed, noise_ratio=0.0)
    shape: tuple[int, int] = grid.base_cost.shape
    # The lanes pay the bend noise, half its weight on average (its fbm is mapped to 0..1); a walk without it would
    # bend further toward the corridor floors than the lanes do, and so run longer than their roads.
    cost: np.ndarray = measure_lane_cost(grid) + NOISE_COST_RATIO * HALF_RATIO
    if not has_base_exits(request):
        hubs: np.ndarray = _hub_mask(shape, request.bases[0], BASE_HUB_RADIUS_WORLD) | _hub_mask(
            shape, request.bases[1], BASE_HUB_RADIUS_WORLD)
        hub_walks: list[WalkField] = [
            measure_travel_world(cost, grid.blocked & ~hubs, (TravelStart(to_cell(base, shape), 0.0, 0.0),))
            for base in request.bases]
        return BaseTravel((hub_walks[0], hub_walks[1]),
                          float(hub_walks[0].length_world[to_cell(request.bases[1], shape)]))
    walks: list[WalkField] = []
    bearings: list[tuple[float, ...]] = []
    opening_ids: list[tuple[int | None, ...]] = []
    exit_starts: list[list[TravelStart]] = []
    open_map: np.ndarray = _find_open_map(grid, request)
    for base in request.bases:
        starts: list[TravelStart]
        start_bearings_degrees: list[float]
        start_opening_ids: list[int | None]
        starts, start_bearings_degrees, start_opening_ids = _list_exit_starts(terrain, grid, request, base, cost,
                                                                              open_map)
        blocked: np.ndarray = grid.blocked | find_approach_discs(shape, request)
        for start in starts:
            blocked[start.cell] = False
        walks.append(measure_travel_world(cost, blocked, starts))
        bearings.append(tuple(start_bearings_degrees))
        opening_ids.append(tuple(start_opening_ids))
        exit_starts.append(starts)
    # A road from the first base reaches the second at one of its exit stubs, then runs in along it.
    base_to_base_world: float = min(
        (float(walks[0].length_world[start.cell]) + start.length_world for start in exit_starts[1]), default=math.inf)
    return BaseTravel((walks[0], walks[1]), base_to_base_world, (bearings[0], bearings[1]),
                      (opening_ids[0], opening_ids[1]))


def _find_open_map(grid: CoarseGrid, request: LayoutRequest) -> np.ndarray:
    """The open map: the largest connected piece of planning cells neither blocked nor inside an approach clearance."""
    return _keep_largest_piece(~(grid.blocked | find_approach_discs(grid.blocked.shape, request)))


def find_open_road_ground(slope_degrees: np.ndarray, play_mask: np.ndarray,
                          keep_off_mask: np.ndarray | None = None) -> np.ndarray:
    """The open map from the map's own ground (vertex planes in, planning cells out): the largest connected piece of
    playable planning cells touching no ground over the climb limit and off keep_off_mask (the pond keep-off rings,
    sampled as build_coarse_grid samples them): build_coarse_grid's blocked without a request's avoid areas (its
    MAX_ROAD_SLOPE_DEGREES limit lies inside the climb limit)."""
    is_road_ground: np.ndarray = (play_mask[::COARSE_STEP_VERTICES, ::COARSE_STEP_VERTICES]
                                  & (measure_cell_touching_slope_degrees(slope_degrees) <= slope_map.threshold_degrees()))
    # Every road is blocked on keep-off ground, so it goes before the largest piece is kept: ground the rings seal
    # off is no open map either.
    if keep_off_mask is not None:
        is_road_ground &= ~keep_off_mask[::COARSE_STEP_VERTICES, ::COARSE_STEP_VERTICES]
    return _keep_largest_piece(is_road_ground)


def _keep_largest_piece(mask: np.ndarray) -> np.ndarray:
    labels: np.ndarray
    labels, _ = relief_raster.label_components(mask)
    sizes: np.ndarray = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes)) if sizes.any() else np.zeros(labels.shape, dtype=bool)


def _list_exit_starts(terrain: Terrain, grid: CoarseGrid, request: LayoutRequest, base: Point,
                      cost: np.ndarray, open_map: np.ndarray) -> tuple[list[TravelStart], list[float], list[int | None]]:
    """Where a road can leave base, opening by opening (list_exit_openings): the far end of a straight exit stub
    (plan_exit_stub) on every bearing whose stub crosses no blocked ground, having walked the stub; an opening no
    straight stub leaves by gets one start at the end of its walk from the hub (walk_exit_opening), or none. And each
    start's bearing and opening (its index in list_exit_openings; None for a walked start)."""
    shape: tuple[int, int] = grid.base_cost.shape
    starts: list[TravelStart] = []
    start_bearings_degrees: list[float] = []
    start_opening_ids: list[int | None] = []
    for opening_id, opening in enumerate(list_exit_openings(terrain, grid, request, base, open_map)):
        stubs: dict[float, list[Cell]] = {bearing: _list_straight_stub(shape, request, base, bearing)
                                          for bearing in opening}
        straight_bearings: list[float] = [bearing for bearing, stub in stubs.items()
                                          if not any(grid.blocked[cell] for cell in stub[1:])]
        for bearing in straight_bearings:
            starts.append(_measure_stub_start(stubs[bearing], cost))
            start_bearings_degrees.append(bearing)
            start_opening_ids.append(opening_id)
        if straight_bearings:
            continue
        # A blocked stub is no closed opening: plan_exit_stub walks round it inside the clearance, so the opening keeps
        # one exit.
        walked: tuple[float, tuple[Cell, ...]] | None = walk_exit_opening(grid, request, base, opening, grid.blocked)
        if walked is not None:
            walked_bearing, walked_path = walked
            starts.append(_measure_stub_start(walked_path, cost))
            start_bearings_degrees.append(walked_bearing)
            start_opening_ids.append(None)
    # Starts in bearing order, as before openings were read: the walks' start indices follow it.
    order: list[int] = sorted(range(len(starts)), key=lambda index: start_bearings_degrees[index])
    return ([starts[index] for index in order], [start_bearings_degrees[index] for index in order],
            [start_opening_ids[index] for index in order])


def list_exit_openings(terrain: Terrain, grid: CoarseGrid, request: LayoutRequest, base: Point,
                       open_map: np.ndarray) -> list[tuple[float, ...]]:
    """The base's openings as the planner reads them, each the bearings of a run of neighbouring open exit rays
    (_list_exit_rays) whose straight stubs end on unblocked ground beside the open map (_find_open_map), as
    playability counts a run of crossable approach-ring samples leading out as one opening."""
    shape: tuple[int, int] = grid.base_cost.shape
    bearings_degrees: np.ndarray
    is_open: np.ndarray
    bearings_degrees, _, _, is_open = _list_exit_rays(terrain, base)
    leads_out: list[bool] = []
    for bearing, is_ray_open in zip(bearings_degrees, is_open):
        end: Cell = _list_straight_stub(shape, request, base, float(bearing))[-1]
        # A stub ending in ground enclosed by a massif and the map edge is no exit (arid seeds 0 and 2 chose exits
        # into pieces of 89 and 35 planning cells).
        end_rows: slice = slice(max(end[0] - 1, 0), end[0] + 2)
        end_cols: slice = slice(max(end[1] - 1, 0), end[1] + 2)
        leads_out.append(bool(is_ray_open) and not grid.blocked[end] and bool(open_map[end_rows, end_cols].any()))
    if all(leads_out):
        return [tuple(float(bearing) for bearing in bearings_degrees)]
    # Start the runs just after a closed bearing, so a run crossing bearing 0 stays whole.
    first_open: int = leads_out.index(False) + 1
    openings: list[tuple[float, ...]] = []
    run: list[float] = []
    for offset in range(len(leads_out)):
        index: int = (first_open + offset) % len(leads_out)
        if leads_out[index]:
            run.append(float(bearings_degrees[index]))
        elif run:
            openings.append(tuple(run))
            run = []
    if run:
        openings.append(tuple(run))
    return openings


def walk_exit_opening(grid: CoarseGrid, request: LayoutRequest, base: Point, opening: Sequence[float],
                      blocked: np.ndarray) -> tuple[float, tuple[Cell, ...]] | None:
    """The least-cost walk off blocked from the base hub to the end of one of the opening's straight stubs, inside the
    approach clearance as plan_exit_stub's fallback walks it, and the bearing whose stub end it reaches; None when no
    walk exists."""
    shape: tuple[int, int] = grid.base_cost.shape
    ends: dict[Cell, float] = {_list_straight_stub(shape, request, base, bearing)[-1]: bearing for bearing in opening}
    goal: np.ndarray = np.zeros(shape, dtype=bool)
    for end in ends:
        goal[end] = True
    inside_ring: np.ndarray = _hub_mask(shape, base, measure_approach_clearance_world(request) + COARSE_STEP_WORLD)
    path: tuple[Cell, ...] = find_least_cost_path(grid.base_cost, blocked | ~inside_ring, to_cell(base, shape), goal)
    return (ends[path[-1]], path) if path else None


def _measure_stub_start(stub: Sequence[Cell], cost: np.ndarray) -> TravelStart:
    """A walk start at the stub's far end, having paid cost and length along it."""
    stub_cost: float = 0.0
    stub_world: float = 0.0
    for first, second in zip(stub, stub[1:]):
        length_ratio: float = math.hypot(second[0] - first[0], second[1] - first[1])
        stub_cost += (cost[first] + cost[second]) * HALF_RATIO * length_ratio
        stub_world += length_ratio * COARSE_STEP_WORLD
    return TravelStart(stub[-1], stub_cost, stub_world)


def measure_travel_spread(travel: BaseTravel, markers: Sequence[Point]) -> float:
    """measure_balance's spread on the least-cost walks instead of the roads: the worst difference between the teams'
    n-th nearest markers over the farther of the two; inf when a walk cannot reach one."""
    first_walks: np.ndarray
    second_walks: np.ndarray
    first_walks, second_walks = travel.length_world
    shape: tuple[int, int] = first_walks.shape
    first_sorted: list[float] = sorted(float(first_walks[to_cell(marker, shape)]) for marker in markers)
    second_sorted: list[float] = sorted(float(second_walks[to_cell(marker, shape)]) for marker in markers)
    spreads: list[float] = [abs(first - second) / max(first, second, COARSE_STEP_WORLD)
                            for first, second in zip(first_sorted, second_sorted)]
    return max(spreads, default=0.0)


def measure_own_share(travel_world: tuple[float, float]) -> float:
    """The nearer team's walk over both teams' together: 0.5 midway between the bases, lower nearer one."""
    return min(travel_world) / max(sum(travel_world), COARSE_STEP_WORLD)


def _measure_flank(request: LayoutRequest, point: Point) -> float:
    """Which flank of the base-to-base axis point is on: the sign of the cross product with the axis."""
    axis: tuple[float, float] = (request.bases[1][0] - request.bases[0][0], request.bases[1][1] - request.bases[0][1])
    return axis[0] * (point[1] - request.bases[0][1]) - axis[1] * (point[0] - request.bases[0][0])


def _read_walks(travel: BaseTravel, point: Point) -> tuple[float, float]:
    cell: Cell = to_cell(point, travel.length_world[0].shape)
    return float(travel.length_world[0][cell]), float(travel.length_world[1][cell])


def list_lane_captures(captures: Sequence[Point], travel: BaseTravel, request: LayoutRequest) -> list[Point]:
    """The captures the lanes run by (route_lanes_by_captures): on each flank of the base axis, the most contested
    one (the largest measure_own_share), as the lanes run on opposite flanks. place_fair_markers stands its lane pair
    there and every other capture less contested, so it knows before routing which captures the lanes pass."""
    lane_captures: list[Point] = []
    for is_left in (False, True):
        flank: list[Point] = [capture for capture in captures if (_measure_flank(request, capture) > 0) == is_left]
        if flank:
            lane_captures.append(max(flank, key=lambda capture: measure_own_share(_read_walks(travel, capture))))
    return lane_captures


@dataclass(frozen=True, eq=False)
class PlannedRoads:
    """The roads plan_layout is predicted to build before it routes (predict_capture_roads): lanes along both bases'
    walks to each lane capture, and a trail from a capture off the lanes to where it joins them (_plan_secondary
    with a planned join). One trail serves such a capture, so both teams' roads to it run to that join, not along
    their own walks."""
    # Per planning cell, each team's road along the lanes to it; inf off the lanes.
    lane_world: tuple[np.ndarray, np.ndarray]
    # From the open lane cells outward: per cell, the trail's length to the lanes and the lane cell it joins at.
    trails: WalkField
    join_cells: tuple[Cell, ...]

    def measure_roads(self, point: Point) -> tuple[float, float]:
        """Each team's predicted road to point: along the lanes to its trail's join, then the trail; or along a lane
        within MARKER_REACH_WORLD of point and straight on, as measure_balance reaches a capture."""
        shape: tuple[int, int] = self.lane_world[0].shape
        cell: Cell = to_cell(point, shape)
        index: int = int(self.trails.start_index[cell])
        by_trail: list[float] = [math.inf, math.inf]
        if index >= 0:
            trail_world: float = float(self.trails.length_world[cell])
            by_trail = [float(lane[self.join_cells[index]]) + trail_world for lane in self.lane_world]
        near: np.ndarray = _hub_mask(shape, point, MARKER_REACH_WORLD)
        rows: np.ndarray
        cols: np.ndarray
        rows, cols = np.nonzero(near & np.isfinite(self.lane_world[0]))
        offsets_world: np.ndarray = np.hypot(cols * COARSE_STEP_WORLD - point[0], rows * COARSE_STEP_WORLD - point[1])
        roads: list[float] = [min(by_trail[team], float(np.min(self.lane_world[team][rows, cols] + offsets_world,
                                                               initial=math.inf)))
                              for team in range(len(self.lane_world))]
        return roads[0], roads[1]


def predict_capture_roads(terrain: Terrain, request: LayoutRequest, travel: BaseTravel,
                          lane_captures: Sequence[Point]) -> PlannedRoads:
    """PlannedRoads for lanes by way of lane_captures. A lane runs out along one base's walk to its capture and back
    along the other's (_follow_matched_walks), so a team's road to a cell of its own walk is that walk, and to a cell
    of the other team's walk is its walk to the capture and back down the other walk. The trails run on the trail
    cost from the lanes outward (measure_travel_world), keeping off the approach rings as _plan_secondary's do."""
    grid: CoarseGrid = build_coarse_grid(terrain, request, request.seed, noise_ratio=0.0)
    shape: tuple[int, int] = grid.base_cost.shape
    lane_world: list[np.ndarray] = [np.full(shape, np.inf), np.full(shape, np.inf)]
    lanes: list[tuple[Cell, ...]] = []
    for capture in lane_captures:
        walks_world: tuple[float, float] = _read_walks(travel, capture)
        for walk_team in range(len(lane_world)):
            leg: tuple[Cell, ...] = travel.trace_walk(walk_team, capture)
            lanes.append(leg)
            for cell in leg:
                walk_to_cell_world: float = float(travel.length_world[walk_team][cell])
                lane_world[walk_team][cell] = min(lane_world[walk_team][cell], walk_to_cell_world)
                other: int = 1 - walk_team
                back_down_world: float = walks_world[other] + walks_world[walk_team] - walk_to_cell_world
                lane_world[other][cell] = min(lane_world[other][cell], back_down_world)
    approach_discs: np.ndarray = find_approach_discs(shape, request)
    join_cells: tuple[Cell, ...] = tuple(sorted({cell for lane in lanes for cell in lane
                                                 if not approach_discs[cell]}))
    # The plan's trails pay the bend noise too, half its weight on average (as measure_base_travel's walks do).
    cost: np.ndarray = measure_trail_cost(grid, lanes) + NOISE_COST_RATIO * HALF_RATIO
    blocked: np.ndarray = grid.blocked | grid.climb_mask | approach_discs
    trails: WalkField = measure_travel_world(cost, blocked, [TravelStart(cell, 0.0, 0.0) for cell in join_cells])
    return PlannedRoads((lane_world[0], lane_world[1]), trails, join_cells)


def measure_road_spread(markers: Sequence[FairMarker]) -> float:
    """measure_balance's spread on the markers' predicted roads (FairMarker.road_world, else their walks)."""
    roads: list[tuple[float, float]] = [marker.road_world or marker.travel_world for marker in markers]
    first_sorted: list[float] = sorted(road[0] for road in roads)
    second_sorted: list[float] = sorted(road[1] for road in roads)
    spreads: list[float] = [abs(first - second) / max(first, second, COARSE_STEP_WORLD)
                            if math.isfinite(first) and math.isfinite(second) else math.inf
                            for first, second in zip(first_sorted, second_sorted)]
    return max(spreads, default=0.0)


def _measure_pair_mismatch(first: tuple[float, float], second: tuple[float, float], is_per_walk: bool) -> float:
    """How far two markers' travels miss each other crosswise (first's team-0 walk against second's team-1 walk, and
    the other way), over the longest of the four, or with is_per_walk each miss over the longer of its two walks, as
    measure_travel_spread divides: over the longest of all four, a fallback pair standing near its own teams hid a
    near-walk miss twice the tolerance."""
    if not is_per_walk:
        return max(abs(first[0] - second[1]), abs(first[1] - second[0])) / max(*first, *second, COARSE_STEP_WORLD)
    near_miss_ratio: float = abs(first[0] - second[1]) / max(first[0], second[1], COARSE_STEP_WORLD)
    far_miss_ratio: float = abs(first[1] - second[0]) / max(first[1], second[0], COARSE_STEP_WORLD)
    return max(near_miss_ratio, far_miss_ratio)


def _measure_candidate_mismatch(first: FairMarker, second: FairMarker, rule: MarkerPairRule) -> float:
    """_measure_pair_mismatch on the markers' predicted roads where they have them, else their walks."""
    is_per_walk: bool = rule.is_fallback or first.road_world is not None
    return _measure_pair_mismatch(first.road_world or first.travel_world, second.road_world or second.travel_world,
                                  is_per_walk)


def _list_matched_pairs(candidates: list[FairMarker], rule: MarkerPairRule, max_travel_world: float,
                        rng: np.random.Generator, relaxed_tolerance_ratio: float | None = None) -> MatchedPairs:
    """Pairs of candidates, a team-0 one then a team-1 one, each with its own team's travel at least the rule's
    min_own_travel_ratio of both teams' together and both together at most max_travel_world, matched crosswise (on
    their predicted roads where they have them, FairMarker.road_world; walk by walk when rule.is_fallback or they
    have predicted roads, see _measure_pair_mismatch) within MARKER_PLACE_PAIR_TOLERANCE_RATIO when either stands at a
    place, else within MARKER_PAIR_TOLERANCE_RATIO; in seeded order, pairs with more markers at places first, and
    pairs of the same place kind first. With relaxed_tolerance_ratio, every pair within it instead, least mismatch
    first, drawing nothing from rng."""
    sides: list[list[FairMarker]] = [[], []]
    for candidate in candidates:
        team: int = int(candidate.travel_world[1] < candidate.travel_world[0])
        total_world: float = sum(candidate.travel_world)
        if candidate.travel_world[team] >= rule.min_own_travel_ratio * total_world and total_world <= max_travel_world:
            sides[team].append(candidate)
    mismatched_pairs: list[tuple[float, FairMarker, FairMarker]] = []
    for first, second in itertools.product(sides[0], sides[1]):
        has_marker_at_place: bool = (first.place_kind != MARKER_OPEN_GROUND
                                     or second.place_kind != MARKER_OPEN_GROUND)
        tolerance_ratio: float = (MARKER_PLACE_PAIR_TOLERANCE_RATIO if has_marker_at_place
                                  else MARKER_PAIR_TOLERANCE_RATIO)
        if relaxed_tolerance_ratio is not None:
            tolerance_ratio = relaxed_tolerance_ratio
        mismatch_ratio: float = _measure_candidate_mismatch(first, second, rule)
        if mismatch_ratio <= tolerance_ratio:
            mismatched_pairs.append((mismatch_ratio, first, second))
    pairs: list[tuple[FairMarker, FairMarker]] = [(first, second) for _, first, second in mismatched_pairs]
    unmatched_count: int = len(sides[0]) * len(sides[1]) - len(pairs)
    one_sided_count: int = len(candidates) - len(sides[0]) - len(sides[1])
    if relaxed_tolerance_ratio is not None:
        least_first: list[tuple[float, FairMarker, FairMarker]] = sorted(mismatched_pairs, key=lambda item: item[0])
        return MatchedPairs([(first, second) for _, first, second in least_first], one_sided_count, unmatched_count)
    shuffled: list[tuple[FairMarker, FairMarker]] = [pairs[index] for index in rng.permutation(len(pairs))]
    ordered: list[tuple[FairMarker, FairMarker]] = sorted(
        shuffled, key=lambda pair: ([marker.place_kind for marker in pair].count(MARKER_OPEN_GROUND),
                                    pair[0].place_kind != pair[1].place_kind))
    return MatchedPairs(ordered, one_sided_count, unmatched_count)


def _describe_best_unstood_pair(road_matched_rungs: list[tuple[MarkerPairRule, list[FairMarker]]],
                                chosen: list[FairMarker], lane_band_positions: set[Point], max_travel_world: float,
                                request: LayoutRequest, side_world: float, rng: np.random.Generator,
                                spacing_world: float) -> str:
    """For the shortfall warning: of the road-matched pairs that did not stand, the one that missed by least, and
    whether the tolerance (past ROAD_PAIR_TOLERANCE_RATIO) or the spacing or straddle rule (_find_pair_obstacle)
    turned it away; empty when no such pair was left."""
    taken: list[Point] = [marker.position for marker in chosen]
    best: tuple[float, tuple[FairMarker, FairMarker], MarkerPairRule] | None = None
    for rule, rung_candidates in road_matched_rungs:
        free_candidates: list[FairMarker] = [candidate for candidate in rung_candidates
                                             if candidate.position not in taken
                                             and candidate.position not in lane_band_positions]
        pairs: list[tuple[FairMarker, FairMarker]] = _list_matched_pairs(
            free_candidates, rule, max_travel_world, rng, relaxed_tolerance_ratio=math.inf).pairs
        if not pairs:
            continue
        mismatch_ratio: float = _measure_candidate_mismatch(*pairs[0], rule)
        if best is None or mismatch_ratio < best[0]:
            best = (mismatch_ratio, pairs[0], rule)
    if best is None:
        return ""
    mismatch_ratio, pair, rule = best
    obstacle: str | None = _find_pair_obstacle(request, (pair[0].position, pair[1].position), taken, side_world,
                                               rule.needs_straddle, spacing_world)
    reason: str = ("the tolerance" if mismatch_ratio > ROAD_PAIR_TOLERANCE_RATIO
                   else PAIR_OBSTACLE_REASONS.get(obstacle or "", "no rule (it was left over)"))
    at: str = " and ".join(str([round(value) for value in marker.position]) for marker in pair)
    return f". Best pair left: {at}, missing by {mismatch_ratio:.3f}, turned away by {reason}"


def measure_marker_spacing_world(request: LayoutRequest, kind: str) -> float:
    """How far a marker of kind keeps from the other markers: MARKER_SPACING_WORLD for a capture; for a reinforcement
    point the reference's own capture-to-reinforcement spacing within REINFORCEMENT_MIN_SPACING_WORLD and
    MARKER_SPACING_WORLD, MARKER_SPACING_WORLD without one."""
    learned_world: float | None = request.reinforcement_spacing_world
    if kind != PLACE_REINFORCEMENT or not learned_world:
        return MARKER_SPACING_WORLD
    return min(MARKER_SPACING_WORLD, max(REINFORCEMENT_MIN_SPACING_WORLD, learned_world))


def describe_pair_shortfall(tallies: list[PairRungTally], base_to_base_world: float) -> str:
    """What the shortfall warning advises: open a walk when the bases have none; name the rules that turned matched
    pairs away when there were some (32 matched pairs crowded out, yet the warning asked for more open
    ground); else ask for more open ground."""
    if math.isinf(base_to_base_world):
        return ("the bases have no walk between them under the climb limit and off pond clearances; "
                "move ponds or massifs to open a walk between the bases")
    crowded_count: int = sum(tally.crowded_pair_count for tally in tallies)
    unstraddled_count: int = sum(tally.unstraddled_pair_count for tally in tallies)
    pond_band_count: int = sum(tally.pond_band_pair_count for tally in tallies)
    if crowded_count + unstraddled_count + pond_band_count == 0:
        return "shape more open ground between the bases or pass fewer"
    spacing_world: float = max(tally.spacing_world for tally in tallies)
    return (f"matched pairs were found but turned away: {crowded_count} crowded by spacing {spacing_world:.0f}, "
            f"{unstraddled_count} unstraddled, {pond_band_count} in lane pond bands; move or pass fewer markers")


def _find_pair_obstacle(request: LayoutRequest, pair: tuple[Point, Point], taken: list[Point], side_world: float,
                        needs_straddle: bool, spacing_world: float) -> str | None:
    """Why a pair of markers may not stand, or None when it may: PAIR_CROWDED unless both stand spacing_world from
    every marker taken and from each other; with needs_straddle, PAIR_UNSTRADDLED unless the pair also straddles
    the base-to-base axis at least the lanes' separation apart: its two captures stand on two lanes
    (route_lanes_by_captures), which run on opposite flanks as the seeded lane waypoints do."""
    is_spaced: bool = all(min(math.dist(pair[0], point), math.dist(pair[1], point)) >= spacing_world
                          for point in taken)
    if not is_spaced or (not needs_straddle and math.dist(*pair) < spacing_world):
        return PAIR_CROWDED
    if not needs_straddle:
        return None
    flanks: list[float] = [_measure_flank(request, point) for point in pair]
    is_straddling: bool = flanks[0] * flanks[1] < 0
    if not is_straddling or math.dist(*pair) < side_world * LANE_SEPARATION_SIDE_RATIO:
        return PAIR_UNSTRADDLED
    return None


def _add_standing_pairs(chosen: list[FairMarker], pairs: list[tuple[FairMarker, FairMarker]], kind: str,
                        wanted: int, request: LayoutRequest, side_world: float, needs_straddle: bool,
                        tally: PairRungTally, trial_terrain: Terrain | None = None) -> int:
    """Append to chosen, as markers of kind, the first pairs that may stand beside it (_find_pair_obstacle at
    tally.spacing_world), at most wanted, and add to tally's counts each pair turned away and each stood; returns how
    many stood. With trial_terrain, a pair also needs a trial plan_layout on it, with chosen's captures and the pair's,
    whose balance spread stays within BALANCE_TOLERANCE_RATIO, and at most MAX_TRIAL_PLANS_PER_STEP plans are tried."""
    added: int = 0
    trial_count: int = 0
    for first, second in pairs:
        if added == wanted or trial_count == MAX_TRIAL_PLANS_PER_STEP:
            break
        obstacle: str | None = _find_pair_obstacle(request, (first.position, second.position),
                                                   [marker.position for marker in chosen], side_world, needs_straddle,
                                                   tally.spacing_world)
        if obstacle == PAIR_CROWDED:
            tally.crowded_pair_count += 1
            continue
        if obstacle == PAIR_UNSTRADDLED:
            tally.unstraddled_pair_count += 1
            continue
        if trial_terrain is not None:
            trial_count += 1
            if not _is_balanced_in_trial_plan(trial_terrain, request, chosen, (first, second)):
                tally.unbalanced_plan_pair_count += 1
                continue
        chosen.extend((replace(first, kind=kind), replace(second, kind=kind)))
        added += 1
    tally.stood_count += added
    return added


def _is_balanced_in_trial_plan(terrain: Terrain, request: LayoutRequest, chosen: list[FairMarker],
                               pair: tuple[FairMarker, FairMarker]) -> bool:
    """Whether plan_layout on chosen's captures and the pair's (lane captures first, as chosen holds them) keeps its
    balance spread within BALANCE_TOLERANCE_RATIO."""
    captures: tuple[Point, ...] = (*(marker.position for marker in chosen if marker.kind == PLACE_CAPTURE),
                                   pair[0].position, pair[1].position)
    plan: LayoutPlan = plan_layout(terrain, replace(request, captures=captures))
    return plan.checks.balance_spread_ratio <= BALANCE_TOLERANCE_RATIO


def _add_lane_pair(chosen: list[FairMarker], pairs: list[tuple[FairMarker, FairMarker]], is_fallback: bool,
                   request: LayoutRequest, side_world: float, tally: PairRungTally) -> bool:
    """Append to chosen the first straddling pair that may stand as the lane captures (FairMarker.is_on_lane);
    False when none stands. A fallback rung takes its most contested pair: list_lane_captures then reads it as each
    flank's lane capture, and every later capture stays less contested (_list_off_lane_candidates)."""
    ordered: list[tuple[FairMarker, FairMarker]] = (
        sorted(pairs, key=lambda pair: -min(measure_own_share(marker.travel_world) for marker in pair))
        if is_fallback else pairs)
    if not _add_standing_pairs(chosen, ordered, PLACE_CAPTURE, 1, request, side_world, needs_straddle=True,
                               tally=tally):
        return False
    chosen[-2:] = [replace(marker, is_on_lane=True) for marker in chosen[-2:]]
    return True


def _list_off_lane_candidates(candidates: list[FairMarker], planned: PlannedRoads, lane_markers: list[FairMarker],
                              request: LayoutRequest) -> list[FairMarker]:
    """The candidates a capture off the lanes may stand at, each with its predicted roads (FairMarker.road_world):
    less contested than its flank's lane capture, so list_lane_captures never reads it as one, and reachable by its
    predicted trail."""
    lane_shares: dict[bool, float] = {_measure_flank(request, marker.position) > 0: measure_own_share(
        marker.travel_world) for marker in lane_markers}
    planned_candidates: list[FairMarker] = []
    for candidate in candidates:
        lane_share: float = lane_shares.get(_measure_flank(request, candidate.position) > 0, math.inf)
        if measure_own_share(candidate.travel_world) >= lane_share:
            continue
        roads_world: tuple[float, float] = planned.measure_roads(candidate.position)
        if all(map(math.isfinite, roads_world)):
            planned_candidates.append(replace(candidate, road_world=roads_world))
    return planned_candidates


def _is_walked_through(travel: BaseTravel, point: Point) -> bool:
    """Whether the two bases' walks reach point from different sides, sharing at most MARKER_REACH_WORLD of ground on
    the way. A lane by way of a capture runs in along one walk and out along the other and drops the stretch they
    share (_drop_doubling_back), so a capture in a pocket both walks enter the same way would be left off its lane."""
    first: set[Cell] = set(travel.trace_walk(0, point))
    second: set[Cell] = set(travel.trace_walk(1, point))
    return len(first & second) * COARSE_STEP_WORLD <= MARKER_REACH_WORLD


def has_clear_drop_ring(terrain: Terrain, position: Point) -> bool:
    """Whether a reinforcement point here would have the Clear ground its drop ring needs (the blocker
    sites.measure_team_drop_rings applies): vertices under the climb limit, playable and off keep-off ground."""
    row_count, column_count = terrain.slope_degrees.shape
    rows: slice = slice(max(0, math.floor((position[1] - TEAM_DROP_RADIUS_WORLD) / shaping.CELL)),
                        min(row_count, math.ceil((position[1] + TEAM_DROP_RADIUS_WORLD) / shaping.CELL) + 1))
    columns: slice = slice(max(0, math.floor((position[0] - TEAM_DROP_RADIUS_WORLD) / shaping.CELL)),
                           min(column_count, math.ceil((position[0] + TEAM_DROP_RADIUS_WORLD) / shaping.CELL) + 1))
    row_indices: np.ndarray
    column_indices: np.ndarray
    row_indices, column_indices = np.mgrid[rows, columns]
    in_ring: np.ndarray = (np.hypot(column_indices * shaping.CELL - position[0], row_indices * shaping.CELL - position[1])
                           <= TEAM_DROP_RADIUS_WORLD)
    is_clear: np.ndarray = (terrain.slope_degrees[rows, columns] <= slope_map.threshold_degrees()) & terrain.play_mask[rows, columns]
    if terrain.keep_off_mask is not None:
        is_clear &= ~terrain.keep_off_mask[rows, columns]
    ring_count: int = int(np.count_nonzero(in_ring))
    return ring_count > 0 and np.count_nonzero(is_clear & in_ring) / ring_count >= MIN_TEAM_DROP_FREE_SHARE_RATIO


def _list_open_ground_candidates(walks_world: tuple[np.ndarray, np.ndarray], request: LayoutRequest,
                                 clearance_world: float, spacing_world: float) -> list[FairMarker]:
    """Marker candidates on open ground: every walkable planning cell on the supplied spacing_world lattice, clear
    of the bases by clearance_world (kind left empty: place_fair_markers sets it when it pairs them)."""
    stride_cells: int = max(1, round(spacing_world / COARSE_STEP_WORLD))
    is_walkable: np.ndarray = np.isfinite(walks_world[0]) & np.isfinite(walks_world[1])
    candidates: list[FairMarker] = []
    for row, col in zip(*np.nonzero(is_walkable[::stride_cells, ::stride_cells])):
        cell: Cell = (int(row) * stride_cells, int(col) * stride_cells)
        position: Point = to_world(cell)
        if all(math.dist(position, base) > clearance_world for base in request.bases):
            candidates.append(FairMarker("", position, MARKER_OPEN_GROUND,
                                         (float(walks_world[0][cell]), float(walks_world[1][cell]))))
    return candidates


def find_lane_pond_band_positions(candidates: list[FairMarker], terrain: Terrain, request: LayoutRequest,
                                  planned: PlannedRoads) -> set[Point]:
    """The positions of candidates inside the band round a pond (_build_pond_bands) that planned's predicted lanes
    pass, farther than MARKER_REACH_WORLD from them: a lane there is that pond's one touch, so the trail such a marker
    needs would be a second road beside it. A marker within reach of the lane is served as the lane passes, and a
    lane leaving a base through the band beside its approach ring does not count (the bands leave that ground out)."""
    if terrain.keep_off_mask is None:
        return set()
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(
        terrain.keep_off_mask[::COARSE_STEP_VERTICES, ::COARSE_STEP_VERTICES])
    is_lane: np.ndarray = np.isfinite(planned.lane_world[0]) | np.isfinite(planned.lane_world[1])
    exit_ground: np.ndarray = relief_raster.grow_mask(find_approach_discs(labels.shape, request), POND_SIDE_STEPS)
    passed_bands: np.ndarray = np.zeros(labels.shape, dtype=bool)
    for label in range(1, count + 1):
        band: np.ndarray = relief_raster.grow_mask(labels == label, POND_SIDE_STEPS) & ~exit_ground
        if (band & is_lane).any():
            passed_bands |= band
    lane_distance_world: np.ndarray = relief_raster.measure_distance_cells(is_lane) * COARSE_STEP_WORLD
    positions: set[Point] = set()
    for candidate in candidates:
        cell: Cell = to_cell(candidate.position, labels.shape)
        if passed_bands[cell] and lane_distance_world[cell] > MARKER_REACH_WORLD:
            positions.add(candidate.position)
    return positions


def place_fair_markers(terrain: Terrain, request: LayoutRequest, capture_pair_count: int,
                       reinforcement_pair_count: int, rng: np.random.Generator) -> FairMarkerPlan:
    """Try the ordinary candidate lattice, then one finer search if a required marker kind is absent or fewer pairs
    stand than asked.

    Narrow clearings can hold a valid drop ring between sampled positions, and a narrow contested middle a fair
    capture pair. Refinement
    keeps every placement rule and the requested pair counts; the refined result replaces the ordinary one only when
    it holds every required kind and the ordinary one does not, or it stands more markers.
    """
    required_kinds: set[str] = {kind for kind, count in ((PLACE_CAPTURE, capture_pair_count),
                                                        (PLACE_REINFORCEMENT, reinforcement_pair_count)) if count > 0}
    wanted_marker_count: int = MARKERS_PER_PAIR * (capture_pair_count + reinforcement_pair_count)
    placement: FairMarkerPlan = _place_fair_markers_at_spacing(
        terrain, request, capture_pair_count, reinforcement_pair_count, rng, OPEN_GROUND_SPACING_WORLD)
    if len(placement.markers) == wanted_marker_count:
        return placement
    refined: FairMarkerPlan = _place_fair_markers_at_spacing(
        terrain, request, capture_pair_count, reinforcement_pair_count, rng, REFINED_OPEN_GROUND_SPACING_WORLD)
    if not required_kinds <= {marker.kind for marker in refined.markers}:
        return placement
    is_missing_kind: bool = not required_kinds <= {marker.kind for marker in placement.markers}
    return refined if is_missing_kind or len(refined.markers) > len(placement.markers) else placement


def _place_fair_markers_at_spacing(terrain: Terrain, request: LayoutRequest, capture_pair_count: int,
                                   reinforcement_pair_count: int, rng: np.random.Generator,
                                   spacing_world: float) -> FairMarkerPlan:
    """Captures, then reinforcement points, in pairs on matched ground, before any route: each stands
    at one of the session's clearings or pockets (request.destinations, MARKER_PLACE_KINDS), else on open ground
    (_list_open_ground_candidates), clear of the approach
    clearance by MARKER_APPROACH_MARGIN_WORLD and MARKER_SPACING_WORLD from every other marker, and each pair's least-
    cost walks from the two bases match crosswise (_list_matched_pairs), so the roads joining them later are fair by
    construction. Captures relax their rules rung by rung (CAPTURE_PAIR_RULES) until enough pairs stand. The first
    straddling walked-through pair is the lane pair (_add_lane_pair): plan_layout's lanes run by way of it, so its
    roads are its walks. One trail serves a capture off the lanes, so once the lane pair stands those captures are
    matched on their predicted roads (predict_capture_roads), not their walks. Warns when fewer pairs fit than
    asked: no pair is stood whose predicted roads miss."""
    travel: BaseTravel = measure_base_travel(terrain, request)
    walks: tuple[np.ndarray, np.ndarray] = travel.length_world
    shape: tuple[int, int] = walks[0].shape
    clearance_world: float = measure_approach_clearance_world(request) + MARKER_APPROACH_MARGIN_WORLD
    candidates: list[FairMarker] = []
    for place in request.destinations:
        cell: Cell = to_cell(place.position, shape)
        walks_world: tuple[float, float] = (float(walks[0][cell]), float(walks[1][cell]))
        is_clear: bool = all(math.dist(place.position, base) > clearance_world for base in request.bases)
        if place.kind in MARKER_PLACE_KINDS and is_clear and all(map(math.isfinite, walks_world)):
            candidates.append(FairMarker("", place.position, place.kind, walks_world))
    candidates.extend(_list_open_ground_candidates(walks, request, clearance_world, spacing_world))
    # A road arriving at a marker climbs the ground it stands on, and where no way between the bases stays under the
    # climb limit the walks cross steep ground (build_coarse_grid), so markers stand only under the climb limit.
    climb_mask: np.ndarray = measure_touching_slope_degrees(terrain) > slope_map.threshold_degrees()
    candidates = [candidate for candidate in candidates if not climb_mask[to_cell(candidate.position, shape)]]
    # A pond is a leaf (_build_pond_bands): only its own spur enters the band round keep-off ground, so no trail could
    # reach a marker there.
    pond_band_positions: set[Point] = set()
    if terrain.keep_off_mask is not None:
        pond_bands: np.ndarray = relief_raster.grow_mask(
            terrain.keep_off_mask[::COARSE_STEP_VERTICES, ::COARSE_STEP_VERTICES], POND_SIDE_STEPS)
        pond_band_positions = {candidate.position for candidate in candidates
                               if pond_bands[to_cell(candidate.position, shape)]}
    walk_through_candidates: list[FairMarker] = (
        [candidate for candidate in candidates if _is_walked_through(travel, candidate.position)]
        if has_base_exits(request) else candidates)
    side_world: float = min(shape) * COARSE_STEP_WORLD
    chosen: list[FairMarker] = []
    warnings: list[str] = []
    planned: PlannedRoads | None = None
    lane_markers: list[FairMarker] = []
    lane_band_positions: set[Point] = set()
    for kind, wanted, rules, max_travel_world in (
            (PLACE_CAPTURE, capture_pair_count, CAPTURE_PAIR_RULES,
             CAPTURE_MAX_DETOUR_RATIO * travel.base_to_base_world),
            (PLACE_REINFORCEMENT, reinforcement_pair_count, (REINFORCEMENT_PAIR_RULE,), math.inf)):
        placed: int = 0
        tallies: list[PairRungTally] = []
        # Per rung, the rule and the candidates its last road-matched step matched, for the shortfall warning.
        road_matched_rungs: dict[int, tuple[MarkerPairRule, list[FairMarker]]] = {}
        # Each rung runs at its own tolerances, then a lane rung at the road tolerance; once every rung has run, the
        # rungs run again at each relaxed tolerance for captures off the lanes. So a map that fills at the rungs' own
        # tolerances keeps its markers. an earlier run, the river fixture of
        # test_captures_stay_fair_on_a_map_without_a_trail_network: relaxing off-lane pairs inside each rung stood
        # them before a later rung's closer ones (seed 1511: plan 26% unfair), and without a trail web plan_layout's
        # branches strayed far from the predicted roads (seed 1512: a fourth pair within 0.054, plan 19% unfair), so
        # there a relaxed pair stands only when a trial plan with it stays balanced (an earlier Hoth test stood 1 of 2 capture
        # pairs on every seed with no relaxed step at all).
        # Each step: rung, rule, relaxed tolerance (None at the rung's own) and whether it is in the per-rung pass.
        steps: list[tuple[int, MarkerPairRule, float | None, bool]] = [
            (rung, rule, tolerance_ratio, True) for rung, rule in enumerate(rules, start=1)
            for tolerance_ratio in (None, ROAD_PAIR_TOLERANCE_RATIO)]
        steps += [(rung, rule, tolerance_ratio, False) for tolerance_ratio in RELAXED_ROAD_PAIR_TOLERANCE_RATIOS
                  for rung, rule in enumerate(rules, start=1)]
        for rung, rule, relaxed_tolerance_ratio, is_per_rung_step in steps:
            if placed == wanted:
                break
            is_lane_rung: bool = (kind == PLACE_CAPTURE and planned is None
                                  and rule.needs_walk_through and rule.needs_straddle)
            is_off_lane_capture: bool = kind == PLACE_CAPTURE and planned is not None
            # The lane pair's roads are its walks (_follow_matched_walks), so it relaxes straight to the road
            # tolerance: its fallback choice is the most contested pair (_add_lane_pair), and settling it at a step
            # between took a less contested one whose lanes crowded out every capture off them (lane pair
            # at [1000, 1600] at 0.075 stood 2 of 4 captures). Walk-matched pairs keep their rung's own tolerances.
            is_relaxed_step: bool = relaxed_tolerance_ratio is not None
            can_relax_here: bool = is_lane_rung if is_per_rung_step else is_off_lane_capture
            if is_relaxed_step and not can_relax_here:
                continue
            tally: PairRungTally = PairRungTally(rung, rule, relaxed_tolerance_ratio,
                                                 spacing_world=measure_marker_spacing_world(request, kind))
            tallies.append(tally)
            rule_candidates: list[FairMarker] = walk_through_candidates if rule.needs_walk_through else candidates
            if rule.is_fallback:
                rule_candidates = [candidate for candidate in rule_candidates
                                   if candidate.position not in pond_band_positions]
            if kind == PLACE_REINFORCEMENT:
                rule_candidates = [candidate for candidate in rule_candidates
                                   if has_clear_drop_ring(terrain, candidate.position)]
            off_lane_candidates: list[FairMarker] = rule_candidates
            if kind == PLACE_CAPTURE and planned is not None:
                off_lane_candidates = _list_off_lane_candidates(rule_candidates, planned, lane_markers, request)
            matched: MatchedPairs = _list_matched_pairs(off_lane_candidates, rule, max_travel_world, rng,
                                                        relaxed_tolerance_ratio)
            tally.candidate_count = len(off_lane_candidates)
            # _add_lane_pair appends the lane pair to chosen when one stands.
            has_stood_lane_pair: bool = is_lane_rung and _add_lane_pair(chosen, matched.pairs, rule.is_fallback,
                                                                        request, side_world, tally)
            if has_stood_lane_pair:
                placed += 1
                lane_markers = list(chosen)
                planned = predict_capture_roads(terrain, request, travel,
                                                [marker.position for marker in lane_markers])
                lane_band_positions = find_lane_pond_band_positions(candidates, terrain, request, planned)
                # Matching again draws on the seeded order, so only when more pairs are wanted; at the rung's own
                # tolerances, as captures off the lanes relax only in the pass after every rung.
                off_lane_candidates = (_list_off_lane_candidates(rule_candidates, planned, lane_markers, request)
                                       if placed < wanted else [])
                matched = (_list_matched_pairs(off_lane_candidates, rule, max_travel_world, rng)
                           if placed < wanted else MatchedPairs([], 0, 0))
                tally.candidate_count = len(off_lane_candidates)
            if is_lane_rung or is_off_lane_capture:
                road_matched_rungs[rung] = (rule, off_lane_candidates)
            tally.one_sided_count = matched.one_sided_count
            tally.unmatched_pair_count = matched.unmatched_count
            # A marker off the lanes is joined by a trail of its own, so a pair with one in the band of a pond the
            # predicted lanes pass (that pass is the pond's one touch) does not stand. Pairs are dropped after
            # matching, so the seeded matching of every other pair stays as it was.
            pairs: list[tuple[FairMarker, FairMarker]] = [
                pair for pair in matched.pairs if all(marker.position not in lane_band_positions for marker in pair)]
            tally.pond_band_pair_count = len(matched.pairs) - len(pairs)
            needs_trial_plan: bool = is_relaxed_step and is_off_lane_capture and not is_trail_web(request)
            placed += _add_standing_pairs(chosen, pairs, kind, wanted - placed, request, side_world,
                                          rule.needs_straddle, tally, terrain if needs_trial_plan else None)
        if placed < wanted:
            best_left: str = _describe_best_unstood_pair(list(road_matched_rungs.values()), chosen,
                                                         lane_band_positions, max_travel_world, request, side_world,
                                                         rng, measure_marker_spacing_world(request, kind))
            warnings.append(f"Only {placed} of {wanted} {kind.replace('_', ' ')} pairs found matched ground; "
                            f"{describe_pair_shortfall(tallies, travel.base_to_base_world)}. "
                            f"Lost by rung: {'; '.join(tally.describe() for tally in tallies)}{best_left}")
    captures: list[FairMarker] = [marker for marker in chosen if marker.kind == PLACE_CAPTURE]
    return FairMarkerPlan(tuple(chosen), measure_travel_spread(travel, [marker.position for marker in captures]),
                          tuple(warnings), measure_road_spread(captures))


@dataclass(frozen=True)
class PurposeRoute:
    """A planned trail and what it is for. Cells run from where it leaves the network (or a base) to its far end."""
    cells: tuple[Cell, ...]
    tier: str            # route_profile.ROUTE_TIERS: secondary to captures, reinforcement points and base exits
    ends_at: str         # the kind it serves at its far end (PLACE_*, DESTINATION_*), or ROUTE_END_ROAD
    serves: tuple[PlannedDestination, ...] = ()   # what it serves, its far end last when ends_at names a place


@dataclass(frozen=True, eq=False)
class MeshIsland:
    """Ground plan_mesh_cells may ring with a trail: an island of rough ground, or a pond's keep-off piece."""
    kind: str               # MESH_KIND_ROUGH or MESH_KIND_POND
    ground: np.ndarray      # its planning cells
    hectares: float


@dataclass(frozen=True)
class MeshOutcome:
    """One island's ring: MESH_ADDED, the first check it failed, or why the pass stopped before it."""
    centre: Point
    kind: str
    island_hectares: float
    outcome: str


@dataclass(frozen=True)
class MeshReport:
    added_count: int
    open_added_count: int                      # of added_count, rings round a pond (open cells)
    outcomes: tuple[MeshOutcome, ...]          # one per island in the size range, in the order they were tried
    # Islands ringed by open ground but larger than MESH_ISLAND_MAX_P90_RATIO of the learned p90 cell: never tried.
    oversize_island_hectares: tuple[float, ...] = ()
    run_on_count: int = 0                      # dead ends run on to another road after the rings (run_on_dead_ends)


@dataclass(frozen=True)
class PurposePlan:
    routes: tuple[PurposeRoute, ...]
    landmark_sites: tuple[Point, ...]
    unserved: tuple[PlannedDestination, ...]   # required or quota destinations no route could reach
    mesh: MeshReport | None = None
    unserved_walls: tuple[str, ...] = ()       # per unserved destination, describe_unserved_wall


def measure_approach_clearance_world(request: LayoutRequest) -> float:
    return measure_trail_approach_clearance_world(request.trail_width_world)


def measure_trail_approach_clearance_world(trail_width_world: float) -> float:
    """How far round a base trails keep off unless by an exit: the approach ring, half the painted trail width (a
    trail skirting the ring must not paint across it, or the ring reads one more exit), a planning cell's diagonal
    (each cell paints the block beside its corner, rasterize_planned_web) and the census's grown path steps
    (route_profile's BASE_EXIT_GROW_STEPS)."""
    return (BASE_APPROACH_RING_WORLD + trail_width_world * HALF_RATIO + COARSE_STEP_WORLD * DIAGONAL_RATIO
            + BASE_EXIT_GROW_STEPS * shaping.CELL)


def find_approach_discs(shape: tuple[int, int], request: LayoutRequest) -> np.ndarray:
    """Planning cells within either base's approach clearance, which trails enter only by a base exit."""
    clearance_world: float = measure_approach_clearance_world(request)
    return _hub_mask(shape, request.bases[0], clearance_world) | _hub_mask(shape, request.bases[1], clearance_world)


def measure_trail_cost(grid: CoarseGrid, network: list[tuple[Cell, ...]]) -> np.ndarray:
    """The purpose cost: the ground cost, heap ground, rolling slopes, the corridor floor, and a
    toll near other roads so a trail opens new ground rather than doubling one."""
    near_world: np.ndarray = measure_distance_world(_route_mask(grid.base_cost.shape, network),
                                                    TRAIL_TOLL_DISTANCE_WORLD)
    return (grid.base_cost + TRAIL_HEAP_COST_RATIO * grid.heap_mask + TRAIL_STEEP_COST_RATIO * grid.steep_mask
            + TRAIL_CORRIDOR_OFF_COST_RATIO * grid.corridor_off_ratio
            + TRAIL_WEB_TOLL_RATIO * (1.0 - near_world / TRAIL_TOLL_DISTANCE_WORLD))


def _find_join(cost: np.ndarray, blocked: np.ndarray, start: Cell, targets: np.ndarray) -> tuple[Cell, ...]:
    """The least-cost path from start to a cell of targets, ordered from that target cell back to start; empty when
    none. It aims at the targets' one-cell halo so a diagonal step cannot slip across a road unseen, then steps on.
    Blocked halo cells stay blocked: a pond band or a climb beside the road is no way in."""
    unblocked_start: np.ndarray = blocked.copy()
    unblocked_start[start] = False
    halo: np.ndarray = relief_raster.grow_mask(targets, 1) & ~unblocked_start
    path: tuple[Cell, ...] = find_least_cost_path(cost, unblocked_start, start, halo)
    if not path:
        return ()
    joint: Cell = _nearest_road_cell(targets, path[-1])
    joined: tuple[Cell, ...] = path if joint == path[-1] else path + (joint,)
    return _drop_doubling_back(tuple(reversed(joined)))


def _is_served(network: np.ndarray, destination: PlannedDestination) -> bool:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(network)
    if not len(rows):
        return False
    distances_world: np.ndarray = np.hypot(cols * COARSE_STEP_WORLD - destination.position[0],
                                           rows * COARSE_STEP_WORLD - destination.position[1])
    return float(distances_world.min()) <= destination.reach_world


def _is_fair_addition(network: list[tuple[Cell, ...]], route: tuple[Cell, ...], request: LayoutRequest,
                      shape: tuple[int, int]) -> bool:
    """The balance ratchet (T4): a route may not push the team spread past the larger of BALANCE_TOLERANCE_RATIO and
    the spread before it, so once a loop lowers the spread later ones cannot raise it back."""
    current_spread_ratio: float = measure_balance(network, request, shape)[1]
    limit_ratio: float = max(BALANCE_TOLERANCE_RATIO, current_spread_ratio)
    return measure_balance(network + [route], request, shape)[1] <= limit_ratio


@dataclass
class _Router:
    """plan_purpose_routes' working state: the grid, the lanes, the trails so far and the destinations left."""
    grid: CoarseGrid
    request: LayoutRequest
    lanes: list[tuple[Cell, ...]]
    approach_discs: np.ndarray
    junction_ground: np.ndarray        # planning cells inside a clearing's open disk, where a secondary trail forks
    # The band round each keep-off ring (_build_pond_bands), with the planned ponds whose own spur alone may enter it;
    # none means no planned pond owns a spur into it, so the first road through it is its one touch.
    pond_bands: list[tuple[tuple[PlannedDestination, ...], np.ndarray]]
    routes: list[PurposeRoute] = field(default_factory=list)
    unserved: list[PlannedDestination] = field(default_factory=list)

    def list_network(self) -> list[tuple[Cell, ...]]:
        return self.lanes + [route.cells for route in self.routes]

    def build_road_mask(self) -> np.ndarray:
        return _route_mask(self.grid.base_cost.shape, self.list_network())

    def build_trail_blocked_mask(self, own_pond: PlannedDestination | None = None) -> np.ndarray:
        """Where trails may not run: the lane rules' blocked ground, slopes over the climb limit, the bases' approach
        rings (so a trail reaching a base merges onto one of its exits first) and every planned pond's band but
        own_pond's: a pond is a leaf, so only its own spur comes near it. A band no planned pond owns closes once a
        road runs in it: the first trail through it is its one touch."""
        blocked: np.ndarray = self.grid.blocked | self.grid.climb_mask | self.approach_discs
        road: np.ndarray = self.build_road_mask()
        for owners, band in self.pond_bands:
            is_closed: bool = own_pond not in owners if owners else bool((band & road).any())
            if is_closed:
                blocked |= band
        return blocked

    def build_open_road_mask(self) -> np.ndarray:
        """Road cells a trail may join: outside the approach rings and the pond bands (a join there would fork beside
        the pond)."""
        open_road: np.ndarray = self.build_road_mask() & ~self.approach_discs
        for _, band in self.pond_bands:
            open_road &= ~band
        return open_road

    def is_pond_touched(self, pond: PlannedDestination) -> bool:
        """Whether a road already runs inside pond's band (a lane passing it): that is its one touch."""
        road: np.ndarray = self.build_road_mask()
        return any(bool((band & road).any()) for owners, band in self.pond_bands if pond in owners)

    def would_close_pond_ring(self, cells: tuple[Cell, ...]) -> bool:
        """Whether adding cells to the roads closes another ring round a pond (list_pond_rings)."""
        road: np.ndarray = self.build_road_mask()
        before: int = len(list_pond_rings(road, self.grid.keep_off_mask))
        road[tuple(np.array(cells).T)] = True
        return len(list_pond_rings(road, self.grid.keep_off_mask)) > before

    def is_in_other_pond_band(self, cell: Cell, destination: PlannedDestination) -> bool:
        return any(bool(band[cell]) for owners, band in self.pond_bands if destination not in owners)

    def add(self, cells: tuple[Cell, ...], tier: str, ends_at: str, serves: tuple[PlannedDestination, ...]) -> None:
        self.routes.append(PurposeRoute(cells, tier, ends_at, serves))

    def measure_painted_share(self) -> float:
        shape: tuple[int, int] = self.grid.base_cost.shape
        painted: np.ndarray = rasterize_route_widths(self.list_painted_routes(), shape, self.request.trail_width_world)
        return float(np.count_nonzero(painted & self.grid.play_mask)) / float(np.count_nonzero(self.grid.play_mask))

    def list_painted_routes(self) -> list[tuple[tuple[Cell, ...], float]]:
        profile: PurposeProfile | None = self.request.purpose_profile
        main_ratio: float = measure_tier_width_ratio(profile, TIER_MAIN)
        return ([(lane, main_ratio) for lane in self.lanes]
                + [(route.cells, measure_tier_width_ratio(profile, route.tier)) for route in self.routes])


def list_pond_rings(road: np.ndarray, ponds: np.ndarray) -> list[np.ndarray]:
    """Regions road closes off from the grid edge that are rings round a pond: at most POND_RING_MAX_AREA_RATIO times
    the largest piece of ponds they hold. A loop round several ponds, such as the lanes' own, is judged by its
    largest pond, not their sum."""
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(~road)
    pond_labels: np.ndarray
    pond_count: int
    pond_labels, pond_count = relief_raster.label_components(ponds)
    edge_labels: set[int] = {int(label) for side in (labels[0], labels[-1], labels[:, 0], labels[:, -1])
                             for label in np.unique(side)}
    sizes: np.ndarray = np.bincount(labels.ravel(), minlength=count + 1)
    in_region: np.ndarray = ponds & (labels > 0)
    # Cells per (region, pond piece) pair, then each region's largest piece.
    pair_cells: np.ndarray = np.bincount(labels[in_region] * (pond_count + 1) + pond_labels[in_region],
                                         minlength=(count + 1) * (pond_count + 1)).reshape(count + 1, pond_count + 1)
    largest_pond_cells: np.ndarray = pair_cells.max(axis=1)
    return [labels == label for label in range(1, count + 1)
            if label not in edge_labels and 0 < largest_pond_cells[label]
            and sizes[label] <= POND_RING_MAX_AREA_RATIO * largest_pond_cells[label]]


def _build_pond_bands(grid: CoarseGrid, destinations: tuple[PlannedDestination, ...],
                      approach_discs: np.ndarray) -> list[tuple[tuple[PlannedDestination, ...], np.ndarray]]:
    """Each keep-off piece's band: the piece grown POND_SIDE_STEPS, except within POND_SIDE_STEPS of an approach
    ring: the base exits leave there, and a band reaching the ring would turn them along it (which reads as more
    exits than planned); nor within POND_SIDE_STEPS of a crossing strip, its feet and ramps: a pond sunk beside a
    bridge foot walled its trail off. First the pieces beside planned ponds' shore points, each
    with every planned pond beside it (ponds whose keep-off rings merge share one piece, and one band, so none of them
    is shut out of its own shore as another pond's band: Endor seed 2), then the pieces no planned pond owns, so every
    recorded pond is a leaf."""
    labels: np.ndarray
    labels, _ = relief_raster.label_components(grid.keep_off_mask)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(grid.keep_off_mask)
    exit_ground: np.ndarray = relief_raster.grow_mask(approach_discs, POND_SIDE_STEPS)
    if grid.crossing_mask is not None:
        exit_ground |= relief_raster.grow_mask(grid.crossing_mask, POND_SIDE_STEPS)
    # Water below the water level that sink_ponds did not record has no keep-off ring, so there is nothing to block.
    if not len(rows):
        return []
    owners_by_label: dict[int, tuple[PlannedDestination, ...]] = {}
    for pond in (item for item in destinations if item.kind == PLACE_POND):
        nearest: int = int(np.argmin(np.hypot(cols * COARSE_STEP_WORLD - pond.position[0],
                                              rows * COARSE_STEP_WORLD - pond.position[1])))
        label: int = int(labels[rows[nearest], cols[nearest]])
        owners_by_label[label] = (*owners_by_label.get(label, ()), pond)
    unowned_labels: list[int] = [label for label in range(1, int(labels.max()) + 1) if label not in owners_by_label]
    return [(owners_by_label.get(label, ()), relief_raster.grow_mask(labels == label, POND_SIDE_STEPS) & ~exit_ground)
            for label in [*owners_by_label, *unowned_labels]]


def measure_tier_width_ratio(profile: PurposeProfile | None, tier: str) -> float:
    """A tier's painted width over the busiest tier's (route_profile.ROUTE_TIERS), from the learned tier widths; 1
    without them or for a tier the reference does not have."""
    if profile is None or not profile.tier_width_p50_world:
        return 1.0
    widest_world: float = max(profile.tier_width_p50_world.values())
    return profile.tier_width_p50_world.get(tier, widest_world) / widest_world


def rasterize_route_widths(routes: Sequence[tuple[tuple[Cell, ...], float]], shape: tuple[int, int],
                           trail_width_world: float) -> np.ndarray:
    """Planning cells within half a painted width of any route, each route at its width ratio of trail_width_world."""
    painted: np.ndarray = np.zeros(shape, dtype=bool)
    for width_ratio in sorted({ratio for _, ratio in routes}):
        group: list[tuple[Cell, ...]] = [cells for cells, ratio in routes if ratio == width_ratio]
        painted |= _measure_near_road(group, shape, trail_width_world * width_ratio)
    return painted


def _plan_exit_route(router: _Router, exit_destination: PlannedDestination,
                     destinations: list[PlannedDestination], *, defer_balance: bool = False) -> None:
    """A base exit no lane leaves by: a stub from the base out through the exit, then on to the nearest destination
    of destinations within EXIT_DESTINATION_MAX_TURN_DEGREES of the exit's bearing, else to the nearest road
    beyond the ring when the teams stay fair. Left unserved when neither fits."""
    grid: CoarseGrid = router.grid
    shape: tuple[int, int] = grid.base_cost.shape
    base: Point = router.request.bases[exit_destination.base_index]
    stub: tuple[Cell, ...] = plan_exit_stub(grid, router.request, base, exit_destination)
    if not stub:
        router.unserved.append(exit_destination)
        return
    ahead: list[PlannedDestination] = [
        destination for destination in destinations
        if _measure_turn_degrees(math.degrees(math.atan2(destination.position[1] - base[1],
                                                         destination.position[0] - base[0])),
                                 exit_destination.bearing_degrees) <= EXIT_DESTINATION_MAX_TURN_DEGREES
        and not _is_served(router.build_road_mask(), destination)
        # A place inside the approach clearance would draw the trail back across the approach ring.
        and not router.approach_discs[to_cell(destination.position, shape)]
        # _find_join steps onto its target cell even when that is blocked, so a place inside a pond band would put
        # the exit trail's last cell beside the pond (Endor seed 2). _plan_spur serves it later from outside the band.
        and not router.is_in_other_pond_band(to_cell(destination.position, shape), destination)]
    cost: np.ndarray = measure_trail_cost(grid, router.list_network())
    for goal_kind, goal in (("place", ahead), (ROUTE_END_ROAD, ())):
        targets: np.ndarray = (_rasterize_destinations(goal, shape) if goal_kind == "place" else router.build_open_road_mask())
        if not targets.any():
            continue
        onward: tuple[Cell, ...] = _find_join(cost, router.build_trail_blocked_mask(), stub[-1], targets)
        if not onward:
            continue
        # _find_join orders its path from the target back to the start: reverse it to run outward from the exit.
        route: tuple[Cell, ...] = _drop_doubling_back(stub + tuple(reversed(onward))[1:])
        # An exit trail joins the base to more ground, so it can be a shortcut for one team: the ratchet applies.
        if not defer_balance and not _is_fair_addition(router.list_network(), route, router.request, shape):
            continue
        if router.would_close_pond_ring(route):
            continue
        # The places the trail passes, the one at its far end last (PurposeRoute.serves).
        reached: tuple[PlannedDestination, ...] = tuple(sorted(
            (destination for destination in goal if _is_served(_route_mask(shape, [route]), destination)),
            key=lambda destination: -math.dist(destination.position, to_world(route[-1]))))
        ends_at: str = reached[-1].kind if reached else ROUTE_END_ROAD
        router.add(route, TIER_SECONDARY, ends_at, (exit_destination, *reached))
        return
    router.unserved.append(exit_destination)



def append_exit_routes(router: _Router, exits: list[PlannedDestination],
                     destinations: list[PlannedDestination]) -> None:
    """Try both teams' remaining approaches together before applying the fairness ratchet individually.

    A shortcut for only the first team can fail even when the corresponding exit for the other restores balance.
    Failed exits remain in the unserved report, so a smaller road count cannot silently count as success.
    """
    candidate: _Router = replace(router, routes=list(router.routes), unserved=list(router.unserved))
    for destination in exits:
        _plan_exit_route(candidate, destination, destinations, defer_balance=True)
    shape: tuple[int, int] = router.grid.base_cost.shape
    _, current_spread_ratio = measure_balance(router.list_network(), router.request, shape)
    _, candidate_spread_ratio = measure_balance(candidate.list_network(), router.request, shape)
    if candidate_spread_ratio <= max(BALANCE_TOLERANCE_RATIO, current_spread_ratio):
        router.routes = candidate.routes
        router.unserved = candidate.unserved
        return
    for destination in exits:
        _plan_exit_route(router, destination, destinations)


def _rasterize_destinations(destinations: list[PlannedDestination], shape: tuple[int, int]) -> np.ndarray:
    mask: np.ndarray = np.zeros(shape, dtype=bool)
    for destination in destinations:
        mask[to_cell(destination.position, shape)] = True
    return mask


def plan_exit_stub(grid: CoarseGrid, request: LayoutRequest, base: Point,
                   exit_destination: PlannedDestination) -> tuple[Cell, ...]:
    """The cells from base out through its exit on the approach ring to the approach clearance
    (measure_approach_clearance_world), where trails may join it: a straight run where the ground allows, else the
    least-cost way inside the clearance, kept within half BASE_EXIT_MERGE_DEGREES of its bearing where it can be (a
    stub wandering round the base would cross the ring twice and read as two exits); empty when that cannot be
    reached."""
    shape: tuple[int, int] = grid.base_cost.shape
    clearance_world: float = measure_approach_clearance_world(request)
    straight: list[Cell] = _list_straight_stub(shape, request, base, exit_destination.bearing_degrees)
    if not any(grid.blocked[cell] for cell in straight[1:]):
        return tuple(straight)
    start: Cell = straight[0]
    end: Cell = straight[-1]
    inside_ring: np.ndarray = _hub_mask(shape, base, clearance_world + COARSE_STEP_WORLD)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    bearings_degrees: np.ndarray = np.degrees(np.arctan2(rows * COARSE_STEP_WORLD - base[1],
                                                         cols * COARSE_STEP_WORLD - base[0]))
    half_turn_degrees: float = DEGREES_PER_TURN * HALF_RATIO
    turns_degrees: np.ndarray = np.abs((bearings_degrees - exit_destination.bearing_degrees + half_turn_degrees)
                                       % DEGREES_PER_TURN - half_turn_degrees)
    wedge: np.ndarray = ((turns_degrees <= BASE_EXIT_MERGE_DEGREES * HALF_RATIO)
                         | _hub_mask(shape, base, BASE_HUB_RADIUS_WORLD))
    goal: np.ndarray = np.zeros(shape, dtype=bool)
    goal[end] = True
    return (find_least_cost_path(grid.base_cost, grid.blocked | ~(inside_ring & wedge), start, goal)
            or find_least_cost_path(grid.base_cost, grid.blocked | ~inside_ring, start, goal))


def _list_straight_stub(shape: tuple[int, int], request: LayoutRequest, base: Point,
                        bearing_degrees: float) -> list[Cell]:
    """The planning cells on the straight line from base out along bearing_degrees to the approach clearance."""
    clearance_world: float = measure_approach_clearance_world(request)
    angle: float = math.radians(bearing_degrees)
    start: Cell = to_cell(base, shape)
    end: Cell = to_cell((base[0] + clearance_world * math.cos(angle), base[1] + clearance_world * math.sin(angle)),
                        shape)
    steps: int = max(abs(end[0] - start[0]), abs(end[1] - start[1])) + 1
    straight: list[Cell] = []
    for ratio in np.linspace(0.0, 1.0, steps):
        cell: Cell = (round(start[0] + (end[0] - start[0]) * ratio), round(start[1] + (end[1] - start[1]) * ratio))
        if not straight or straight[-1] != cell:
            straight.append(cell)
    return straight


def _plan_secondary(router: _Router, marker: Point, kind: str, tier: str, is_lane_join: bool = False) -> None:
    """A capture, reinforcement point or pad joins the network: at a clearing or a junction when
    that is at most FORK_MAX_DETOUR_RATIO times as long as joining the nearest road (a fork, not a T on a
    straight), else the nearest road. With is_lane_join it joins the nearest lane, the join place_fair_markers
    predicted its roads by (PlannedRoads), never a fork. A marker the network already passes is served as it is."""
    grid: CoarseGrid = router.grid
    shape: tuple[int, int] = grid.base_cost.shape
    destination: PlannedDestination = PlannedDestination(kind, marker, MARKER_REACH_WORLD, ROLE_REQUIRED)
    if _is_served(router.build_road_mask(), destination):
        return
    start: Cell = to_cell(marker, shape)
    blocked: np.ndarray = router.build_trail_blocked_mask()
    open_road: np.ndarray = router.build_open_road_mask()
    if is_lane_join:
        open_road &= _route_mask(shape, router.lanes)
    # A marker inside an approach ring is joined inside it, to its base's own lanes and exits: its trail may not
    # leave the ring, or it would cross the ring where no exit is.
    if router.approach_discs[start]:
        blocked = grid.blocked | grid.climb_mask | ~router.approach_discs
        open_road = router.build_road_mask() & router.approach_discs
    cost: np.ndarray = measure_trail_cost(grid, router.list_network())
    direct: tuple[Cell, ...] = _find_join(cost, blocked, start, open_road)
    if not direct and not router.approach_discs[start]:
        # A marker must be reachable: where a pond fills the one valley to it (sink_ponds sinks them in the valleys
        # between massifs), its trail passes inside that pond's band rather than leave the marker unserved, as that
        # pond's one touch: a band a road already runs in stays closed, so a later marker joins the first trail beyond
        # it. No warning: the trail still keeps off the water and its shore.
        blocked = grid.blocked | grid.climb_mask | router.approach_discs
        road: np.ndarray = router.build_road_mask()
        for _, band in router.pond_bands:
            if (band & road).any():
                blocked |= band
        direct = _find_join(cost, blocked, start, open_road)
    if not direct:
        # A marker on ground over the climb limit is still joined, on the lane rules: it must be reachable.
        blocked = blocked & ~grid.climb_mask
        direct = _find_join(cost, blocked, start, open_road)
    if not direct:
        router.unserved.append(destination)
        return
    if is_lane_join:
        router.add(direct, tier, kind, (destination,))
        return
    junctions: np.ndarray = _list_network_nodes(_build_adjacency(router.list_network()), shape)[0]
    forks: np.ndarray = open_road & (junctions | router.junction_ground)
    other_road: np.ndarray = relief_raster.grow_mask(open_road & ~forks, 1)
    forked: tuple[Cell, ...] = _find_join(cost, blocked | (other_road & ~relief_raster.grow_mask(forks, 1)), start,
                                          forks) if forks.any() else ()
    direct_world: float = measure_polyline_world(tuple(map(to_world, direct)))
    is_fork_close: bool = bool(forked) and (measure_polyline_world(tuple(map(to_world, forked)))
                                            <= FORK_MAX_DETOUR_RATIO * direct_world)
    # A marker must be joined, so its trail closes a ring round a pond only when both ways would.
    if is_fork_close and router.would_close_pond_ring(forked):
        is_fork_close = False
    router.add(forked if is_fork_close else direct, tier, kind, (destination,))


def _plan_spur(router: _Router, destination: PlannedDestination, tier: str) -> bool:
    """A trail from the nearest open road to destination, ending there (a join or a spur end); False when none
    fits. A destination the network already reaches counts as served (a spur-end kind only
    SPUR_END_SERVED_MARGIN_WORLD inside its reach), and so does a pond a lane passes inside its band (its one touch)."""
    is_pond: bool = destination.kind == PLACE_POND
    served_destination: PlannedDestination = (
        replace(destination, reach_world=destination.reach_world - SPUR_END_SERVED_MARGIN_WORLD)
        if destination.kind in SPUR_END_KINDS else destination)
    if _is_served(router.build_road_mask(), served_destination) or (is_pond and router.is_pond_touched(destination)):
        return True
    grid: CoarseGrid = router.grid
    start: Cell = to_cell(destination.position, grid.base_cost.shape)
    if router.approach_discs[start]:
        return False
    cost: np.ndarray = measure_trail_cost(grid, router.list_network())
    blocked: np.ndarray = router.build_trail_blocked_mask(destination if is_pond else None)
    # A place beside another pond is reached from outside that pond's band, within the place's reach: a spur from
    # inside the band would be a second road beside the pond. A spur-end kind is read by its label at the trail's end,
    # so it is served only from its own cell (Yavin seed 0: a pocket reading ring-blocked 0.58 got a spur ending two
    # cells off, on ground reading 0.33).
    is_beside_other_pond: bool = router.is_in_other_pond_band(start, destination)
    if is_beside_other_pond and destination.kind in SPUR_END_KINDS:
        return False
    if is_beside_other_pond:
        outside: Cell | None = _find_open_cell_within(blocked, start, destination.reach_world)
        if outside is None:
            return False
        start = outside
    spur: tuple[Cell, ...] = _find_join(cost, blocked, start, router.build_open_road_mask())
    if not spur or router.would_close_pond_ring(spur):
        return False
    router.add(spur, tier, destination.kind, (destination,))
    return True


def _find_open_cell_within(blocked: np.ndarray, cell: Cell, reach_world: float) -> Cell | None:
    """The open cell of blocked nearest cell, at most reach_world from it; None without one."""
    return _nearest_open_cell(blocked | ~_hub_mask(blocked.shape, to_world(cell), reach_world), cell)


def _crosses_heap(grid: CoarseGrid, first: Cell, second: Cell) -> bool:
    """Whether the straight line between two cells crosses heap ground: a trail round it closes a loop round one
    heap."""
    steps: int = max(abs(second[0] - first[0]), abs(second[1] - first[1])) + 1
    rows: np.ndarray = np.rint(np.linspace(first[0], second[0], steps)).astype(int)
    cols: np.ndarray = np.rint(np.linspace(first[1], second[1], steps)).astype(int)
    return bool(grid.heap_mask[rows, cols].any())


def _plan_shortcut(router: _Router, end: Cell) -> None:
    """Where a trail end lies within SHORTCUT_MAX_GAP_WORLD of another road at least SHORTCUT_MIN_DETOUR_RATIO times
    as far along the roads, with a heap between, a trail round it joins the two. Only the
    longest such detour is tried: one shortcut per trail end, and none when that one is blocked or unfair."""
    targets: list[Cell] = _list_round_heap_targets(router, end, SHORTCUT_MAX_GAP_WORLD)
    if not targets:
        return
    shortcut: tuple[Cell, ...] = _find_round_heap_path(router, end, targets[0])
    if _can_add_loop_trail(router, shortcut):
        router.add(_drop_doubling_back(shortcut), TIER_MINOR, ROUTE_END_ROAD, ())


def _list_round_heap_targets(router: _Router, end: Cell, max_gap_world: float) -> list[Cell]:
    """_list_detour_targets with heap ground on the straight line between (a trail round it closes a loop round that
    heap)."""
    return [target for target in _list_detour_targets(router, end, max_gap_world)
            if _crosses_heap(router.grid, end, target)]


def _list_detour_targets(router: _Router, end: Cell, max_gap_world: float) -> list[Cell]:
    """The open road cells within max_gap_world of end that lie at least SHORTCUT_MIN_DETOUR_RATIO times as far along
    the roads, longest detour first."""
    along_world: dict[Cell, float] = measure_network_distances(router.list_network(), end)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(router.build_open_road_mask())
    gaps_world: np.ndarray = np.hypot(rows - end[0], cols - end[1]) * COARSE_STEP_WORLD
    detours: np.ndarray = np.array([along_world.get((int(row), int(col)), math.inf)
                                    for row, col in zip(rows, cols)]) / np.maximum(gaps_world, COARSE_STEP_WORLD)
    candidates: np.ndarray = (gaps_world <= max_gap_world) & (detours >= SHORTCUT_MIN_DETOUR_RATIO)
    ordered: list[Cell] = [(int(rows[index]), int(cols[index]))
                           for index in np.flatnonzero(candidates)[np.argsort(-detours[candidates])]]
    return ordered


def _find_round_heap_path(router: _Router, end: Cell, target: Cell) -> tuple[Cell, ...]:
    """The least-cost trail from end to the road cell target on the trail cost and blocked ground; empty when none."""
    shape: tuple[int, int] = router.grid.base_cost.shape
    goal: np.ndarray = np.zeros(shape, dtype=bool)
    goal[target] = True
    # Other roads and their halo are walls, except round the trail end the trail leaves from and round the target it
    # arrives at: the target's own road neighbours' halo covers the target, which walled every goal off.
    other_roads: np.ndarray = relief_raster.grow_mask(router.build_road_mask() & ~goal, 1)
    step_reach_world: float = COARSE_STEP_WORLD * DIAGONAL_RATIO + 1
    open_ends: np.ndarray = _hub_mask(shape, to_world(end), step_reach_world) | _hub_mask(shape, to_world(target),
                                                                                         step_reach_world)
    cost: np.ndarray = measure_trail_cost(router.grid, router.list_network())
    return find_least_cost_path(cost, router.build_trail_blocked_mask() | (other_roads & ~open_ends), end, goal)


def _can_add_loop_trail(router: _Router, cells: tuple[Cell, ...]) -> bool:
    """Whether a trail closing a loop may join the network: it exists, closes no ring round a pond, keeps the team
    spread under the balance ratchet (_is_fair_addition) and passes the shipped face rule."""
    shape: tuple[int, int] = router.grid.base_cost.shape
    is_allowed: bool = bool(cells) and not router.would_close_pond_ring(cells) and _is_fair_addition(
        router.list_network(), cells, router.request, shape)
    return is_allowed and not find_route_loop_problems(router.grid, router.request, router.list_network() + [cells])


def plan_mesh_cells(router: _Router, share_limit_ratio: float) -> MeshReport | None:
    """Mesh cells after the spurs: each island list_mesh_islands offers, the reference's typical
    cell size first and ponds last, gets a ring trail round its far side from the web (_ring_island) until the
    planned web reaches the learned junction or enclosed-cell density (is_mesh_dense) or paints share_limit_ratio;
    then runs dead ends on (run_on_dead_ends). None without a learned web: there is no density to work toward."""
    learned: RouteProfile | None = router.request.route_profile
    if learned is None:
        return None
    islands: list[MeshIsland]
    oversize_hectares: tuple[float, ...]
    islands, oversize_hectares = list_mesh_islands(router, learned)
    outcomes: list[MeshOutcome] = []
    stop_reason: str | None = None
    for island in islands:
        stop_reason = stop_reason or _read_mesh_stop(router, learned, share_limit_ratio)
        outcome: str = stop_reason or _ring_island(router, island, share_limit_ratio)
        rows: np.ndarray
        cols: np.ndarray
        rows, cols = np.nonzero(island.ground)
        centre: Point = (float(cols.mean()) * COARSE_STEP_WORLD, float(rows.mean()) * COARSE_STEP_WORLD)
        outcomes.append(MeshOutcome(centre, island.kind, round(island.hectares, 1), outcome))
    added: list[MeshOutcome] = [item for item in outcomes if item.outcome == MESH_ADDED]
    run_on_count: int = run_on_dead_ends(router, learned, share_limit_ratio)
    run_on_count += join_unused_crossings(router, learned, share_limit_ratio)
    return MeshReport(len(added), sum(item.kind == MESH_KIND_POND for item in added), tuple(outcomes),
                      oversize_hectares, run_on_count)


def measure_dead_end_share(junction_count: float, dead_end_count: float) -> float:
    """Dead ends over dead ends and junctions (counts, or rates per km); 0 for a web with neither."""
    node_count: float = junction_count + dead_end_count
    return dead_end_count / node_count if node_count > 0 else 0.0


def run_on_dead_ends(router: _Router, learned: RouteProfile, share_limit_ratio: float) -> int:
    """Run dead ends on (_find_run_on), each kept when _judge_ring passes it as closing a new counted cell, while the
    web's cell density is under the learned one (is_under_learned_cell_range) or its dead-end share stands above
    the reference's, and the mesh pass's stops (_read_mesh_stop) allow; the count run on. Stopping at the reference's
    share keeps its dead ends, but only once the cells reach the learned density: a web with few cells needs them
    more."""
    learned_share: float = (measure_dead_end_share(learned.junctions_per_km, learned.dead_ends_per_km)
                            * MESH_RUN_ON_DEAD_END_SHARE_RATIO)
    anywhere: MeshIsland = MeshIsland(MESH_KIND_GROUND, np.ones(router.grid.base_cost.shape, dtype=bool), 0.0)
    run_on_count: int = 0
    for route in list(router.routes):
        network: NetworkShape = measure_planned_mesh(router)[0]
        is_run_on_done: bool = (not is_under_learned_cell_range(router, network, learned)
                                and measure_dead_end_share(network.junction_count, network.dead_end_count)
                                <= learned_share)
        if is_run_on_done or _read_mesh_stop(router, learned, share_limit_ratio) is not None:
            break
        arc: tuple[Cell, ...] = _find_run_on(router, route)
        if arc and _judge_ring(router, arc, anywhere, share_limit_ratio) == MESH_ADDED:
            router.add(arc, TIER_MINOR, ROUTE_END_ROAD, ())
            run_on_count += 1
    return run_on_count


def _find_run_on(router: _Router, route: PurposeRoute) -> tuple[Cell, ...]:
    """The least-cost trail on from route's tip, when that tip is a dead end, to the nearest open road other than its
    own, from the last of its cells a trail may run on (build_trail_blocked_mask: the climb and road-slope limits,
    approach rings and pond bands, as for every trail); empty when none."""
    shape: tuple[int, int] = router.grid.base_cost.shape
    network: list[tuple[Cell, ...]] = router.list_network()
    if len(_build_adjacency(network).get(route.cells[-1], ())) != 1:
        return ()
    blocked: np.ndarray = router.build_trail_blocked_mask()
    free_cells: list[Cell] = [cell for cell in route.cells if not blocked[cell]]
    if not free_cells:
        return ()
    own: np.ndarray = _route_mask(shape, [route.cells])
    # Its own road and the cells beside it are walls, and no join: a run on that turned back would close nothing. The
    # join must lie a step past those walls, or the way to it would cross them.
    other_roads: np.ndarray = (router.build_open_road_mask()
                               & ~relief_raster.grow_mask(own, RUN_ON_OWN_ROAD_WALL_STEPS + 1))
    walls: np.ndarray = blocked | relief_raster.grow_mask(own, RUN_ON_OWN_ROAD_WALL_STEPS)
    path: tuple[Cell, ...] = _find_join(measure_trail_cost(router.grid, network), walls, free_cells[-1], other_roads)
    return tuple(reversed(path))


def is_under_learned_cell_range(router: _Router, network: NetworkShape, learned: RouteProfile) -> bool:
    """Whether network's enclosed cells per playable km2 stand under MESH_RUN_ON_MIN_DENSITY_RATIO of the learned
    density."""
    play_km2: float = (float(np.count_nonzero(router.grid.play_mask)) * COARSE_STEP_WORLD ** 2
                       / SQUARE_KILOMETRE_SQUARE_WORLD)
    return network.cell_count / play_km2 < learned.enclosed_cells_per_km2 * MESH_RUN_ON_MIN_DENSITY_RATIO


def join_unused_crossings(router: _Router, learned: RouteProfile, share_limit_ratio: float) -> int:
    """Join each recorded crossing no road runs over to the web on both banks (_find_crossing_join), kept when
    _judge_ring passes it without the open-junction check and the mesh pass's stops allow; the count joined. A deck
    with no trail is a bridge to nowhere; its junctions stand at the feet the bridge fixed, not
    at a clearing, so the open-junction share does not judge them."""
    crossing_mask: np.ndarray | None = router.grid.crossing_mask
    if crossing_mask is None:
        return 0
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(crossing_mask)
    anywhere: MeshIsland = MeshIsland(MESH_KIND_GROUND, np.ones(crossing_mask.shape, dtype=bool), 0.0)
    joined_count: int = 0
    for label in range(1, count + 1):
        if _read_mesh_stop(router, learned, share_limit_ratio) is not None:
            break
        arc: tuple[Cell, ...] = _find_crossing_join(router, labels == label)
        is_kept: bool = bool(arc) and _judge_ring(router, arc, anywhere, share_limit_ratio,
                                                  checks_open_junctions=False) == MESH_ADDED
        if is_kept:
            router.add(arc, TIER_MINOR, ROUTE_END_ROAD, ())
            joined_count += 1
    return joined_count


def _find_crossing_join(router: _Router, strip: np.ndarray) -> tuple[Cell, ...]:
    """The trail from the web to one foot of the crossing strip, over its deck and on from the other foot to the web
    (each leg by _find_join, off the trail-blocked ground and the channel); empty when roads already reach both feet
    or a leg finds no way."""
    grid: CoarseGrid = router.grid
    assert grid.channel_mask is not None, "build_coarse_grid sets the channel mask"
    feet: tuple[Cell, Cell] = _find_strip_feet(strip)
    road: np.ndarray = router.build_road_mask()
    foot_masks: list[np.ndarray] = [_route_mask(strip.shape, [(foot,)]) for foot in feet]
    if all((relief_raster.grow_mask(foot_mask, 1) & road).any() for foot_mask in foot_masks):
        return ()
    cost: np.ndarray = measure_trail_cost(grid, router.list_network())
    deck: tuple[Cell, ...] = find_least_cost_path(cost, ~strip, feet[0], foot_masks[1])
    walls: np.ndarray = (router.build_trail_blocked_mask() | grid.channel_mask) & ~strip
    open_road: np.ndarray = router.build_open_road_mask() & ~strip
    # _find_join orders each leg from the web to the foot.
    legs: list[tuple[Cell, ...]] = [_find_join(cost, walls, foot, open_road) for foot in feet]
    if not deck or not all(legs):
        return ()
    return _drop_doubling_back(legs[0] + deck[1:] + tuple(reversed(legs[1]))[1:])


def _find_strip_feet(strip: np.ndarray) -> tuple[Cell, Cell]:
    """The two cells of a crossing strip farthest apart: its feet, one on each bank."""
    cells: np.ndarray = np.argwhere(strip)
    gaps_squared: np.ndarray = ((cells[:, None, :] - cells[None, :, :]) ** 2).sum(axis=-1)
    first: int
    second: int
    first, second = np.unravel_index(int(np.argmax(gaps_squared)), gaps_squared.shape)
    return (int(cells[first][0]), int(cells[first][1])), (int(cells[second][0]), int(cells[second][1]))


def list_mesh_islands(router: _Router, learned: RouteProfile) -> tuple[list[MeshIsland], tuple[float, ...]]:
    """The islands the mesh pass may ring, in the order it tries them, and the hectares of those too large to ring.
    An island is a piece of the ground no road crosses (climb, ponds' keep-off rings, water) or heap, clear of the
    playable edge, from MESH_ISLAND_MIN_P50_RATIO of the learned p50 cell to MESH_ISLAND_MAX_P90_RATIO of the p90
    cell. Rough islands (a hectare of heap or climb) come first, nearest the p50 size first; then discs of open ground
    the p50 size (_list_ground_discs: an earlier run ponds sit in the valleys against the massifs, so few massifs stand
    clear); last, ponds alone, only when the reference has open cells (a pond's ring closes an open cell), with no
    size floor, as a pond's ring closes its band round it too. Nothing without learned cells."""
    p50_hectares: float
    p90_hectares: float
    p50_hectares, p90_hectares = learned.enclosed_cell_hectares
    if p50_hectares <= 0:
        return [], ()
    grid: CoarseGrid = router.grid
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components((grid.impassable_mask | grid.climb_mask | grid.heap_mask)
                                                   & grid.play_mask)
    edge_labels: set[int] = set(np.unique(labels[~relief_raster.shrink_mask(grid.play_mask, 1)]).tolist())
    cell_hectares: float = COARSE_STEP_WORLD ** 2 / HECTARE_SQUARE_WORLD
    sizes_hectares: np.ndarray = np.bincount(labels.ravel(), minlength=count + 1) * cell_hectares
    rough_hectares: np.ndarray = np.bincount(labels[grid.heap_mask | grid.climb_mask],
                                             minlength=count + 1) * cell_hectares
    max_hectares: float = p90_hectares * MESH_ISLAND_MAX_P90_RATIO
    clear: list[int] = [label for label in range(1, count + 1) if label not in edge_labels]
    rough_labels: list[int] = [label for label in clear if rough_hectares[label] >= MIN_ENCLOSED_CELL_HECTARES
                               and sizes_hectares[label] >= p50_hectares * MESH_ISLAND_MIN_P50_RATIO]
    oversize: tuple[float, ...] = tuple(round(float(sizes_hectares[label]), 1) for label in rough_labels
                                        if sizes_hectares[label] > max_hectares)
    rough: list[MeshIsland] = sorted(
        (MeshIsland(MESH_KIND_ROUGH, labels == label, float(sizes_hectares[label])) for label in rough_labels
         if sizes_hectares[label] <= max_hectares),
        key=lambda island: abs(math.log(island.hectares / p50_hectares)))
    # Closed ground joined to the edge, or too large to ring, is no part of a disc's island.
    unringed: np.ndarray = (np.isin(labels, list(edge_labels - {0}))
                            | ((labels > 0) & (sizes_hectares[labels] > max_hectares)))
    discs: list[MeshIsland] = _list_ground_discs(router, p50_hectares, np.where(unringed, 0, labels), unringed)
    if router.request.open_cell_share <= 0:
        return rough + discs, oversize
    pond_cells: np.ndarray = np.bincount(labels[grid.keep_off_mask], minlength=count + 1)
    ponds: list[MeshIsland] = sorted(
        (MeshIsland(MESH_KIND_POND, labels == label, float(sizes_hectares[label])) for label in clear
         if rough_hectares[label] < MIN_ENCLOSED_CELL_HECTARES and pond_cells[label] > 0
         and sizes_hectares[label] <= max_hectares),
        key=lambda island: -island.hectares)
    return rough + discs + ponds, oversize


def _list_ground_discs(router: _Router, p50_hectares: float, clear_labels: np.ndarray,
                       unringed: np.ndarray) -> list[MeshIsland]:
    """Discs of ground a ring may part off, farthest from the roads first: each centred where the ground lies
    farthest from the roads, the approach rings, the playable edge, unringed closed ground (joined to the edge,
    which no cell can hold, or too large to ring) and earlier discs' islands, with the learned p50 cell's area or the largest that keeps a planning cell clear
    of them, down to MESH_ISLAND_MIN_P50_RATIO of that area, and no two overlapping: the ground a web of the
    reference's cell size would part (Endor's lattice cells, most of them woods). A disc's island takes in every
    piece of closed ground clear of the edge it touches (clear_labels, 0 elsewhere): its ring goes round them too."""
    grid: CoarseGrid = router.grid
    full_radius_cells: float = math.sqrt(p50_hectares * HECTARE_SQUARE_WORLD / math.pi) / COARSE_STEP_WORLD
    min_radius_cells: float = full_radius_cells * math.sqrt(MESH_ISLAND_MIN_P50_RATIO)
    walls: np.ndarray = router.build_road_mask() | router.approach_discs | unringed | ~grid.play_mask
    # The ring runs outside the disc, so the disc stops a planning cell short of the walls.
    clearance_cells: np.ndarray = relief_raster.measure_distance_cells(walls) - 1
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(walls.shape)
    discs: list[MeshIsland] = []
    while clearance_cells.max() >= min_radius_cells:
        centre: tuple[int, ...] = np.unravel_index(int(np.argmax(clearance_cells)), walls.shape)
        radius_cells: float = min(full_radius_cells, float(clearance_cells[centre]))
        distance_cells: np.ndarray = np.hypot(rows - centre[0], cols - centre[1])
        disc: np.ndarray = distance_cells <= radius_cells
        touched_labels: list[int] = sorted(set(np.unique(clear_labels[disc]).tolist()) - {0})
        ground: np.ndarray = disc | np.isin(clear_labels, touched_labels)
        discs.append(MeshIsland(MESH_KIND_GROUND, ground,
                                float(np.count_nonzero(ground)) * COARSE_STEP_WORLD ** 2 / HECTARE_SQUARE_WORLD))
        # A later disc keeps off this one's whole island, which its ring goes round.
        clearance_cells = np.minimum(clearance_cells, relief_raster.measure_distance_cells(ground) - 1)
    return discs


def _read_mesh_stop(router: _Router, learned: RouteProfile, share_limit_ratio: float) -> str | None:
    """Why the mesh pass stops: MESH_DENSE or MESH_SHARE_REACHED; None while it goes on."""
    if is_mesh_dense(router, learned):
        return MESH_DENSE
    if router.measure_painted_share() >= share_limit_ratio:
        return MESH_SHARE_REACHED
    return None


def _ring_island(router: _Router, island: MeshIsland, share_limit_ratio: float) -> str:
    """Adds the first of _list_ring_arcs that passes _judge_ring; MESH_ADDED, else MESH_NO_ARC or the furthest check
    (MESH_REASONS order) an arc reached."""
    furthest: str = MESH_NO_ARC
    for arc in _list_ring_arcs(router, island):
        outcome: str = _judge_ring(router, arc, island, share_limit_ratio)
        if outcome == MESH_ADDED:
            router.add(arc, TIER_MINOR, ROUTE_END_ROAD, ())
            return outcome
        furthest = max(furthest, outcome, key=MESH_REASONS.index)
    return furthest


@dataclass(frozen=True, eq=False)
class _RingBand:
    """Where a ring round one island may run: the band's open cells, the walls round them, the trail cost, the
    island, its middle (row, column) and the open road cells beside the band, where a ring meets the web."""
    cells: np.ndarray
    walls: np.ndarray
    cost: np.ndarray
    island: np.ndarray
    centre: tuple[float, float]
    contacts: np.ndarray


def _build_ring_band(router: _Router, island: MeshIsland) -> _RingBand:
    """island's ring band: the island grown by the learned corridor width, less the island and the ground trails
    may not cross (router.build_trail_blocked_mask): a pond stays a leaf, so a ring keeps out of every pond's band
    but a pond island's own, which it may run in and meet the web in."""
    grid: CoarseGrid = router.grid
    assert router.request.purpose_profile is not None, "the mesh pass runs only on a learned trail web"
    ring_steps: int = max(1, round(router.request.purpose_profile.corridor_width_p50_world / COARSE_STEP_WORLD))
    blocked: np.ndarray = router.build_trail_blocked_mask()
    open_road: np.ndarray = router.build_open_road_mask()
    if island.kind == MESH_KIND_POND:
        own_bands: list[np.ndarray] = [band for _, band in router.pond_bands
                                       if (band & relief_raster.grow_mask(island.ground, 1)).any()]
        # A pond's band is empty when it lies wholly in an approach ring's exit ground (_build_pond_bands).
        own_band: np.ndarray = np.logical_or.reduce(own_bands) if own_bands else np.zeros_like(island.ground)
        # Releasing the band also cleared any blocked ground, climbs or approach ring under it; they stay walls.
        blocked = (blocked & ~own_band) | grid.blocked | grid.climb_mask | router.approach_discs
        open_road |= router.build_road_mask() & own_band & ~router.approach_discs
    cells: np.ndarray = relief_raster.grow_mask(island.ground, ring_steps) & ~island.ground & ~blocked
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(island.ground)
    return _RingBand(cells, blocked | island.ground, measure_trail_cost(grid, router.list_network()),
                     island.ground, (float(rows.mean()), float(cols.mean())), open_road & relief_raster.grow_mask(cells, 1))


def _list_ring_arcs(router: _Router, island: MeshIsland) -> list[tuple[Cell, ...]]:
    """The trails that may close a cell round island, cheapest in paint first: for each stretch of the ring band the
    web leaves open over at least MESH_MIN_GAP_DEGREES (_list_contact_gaps), widest first, the way inside the band
    between the two web points that bound it; then a ring of its own, from the web point nearest the band round each
    side of the island back to the web. On an earlier run the roads crossed every band, so a ring must share them, and the
    widest gap alone closed a 206 ha face with two exits that the shipped face rule refuses."""
    band: _RingBand = _build_ring_band(router, island)
    contact_rows: np.ndarray
    contact_cols: np.ndarray
    contact_rows, contact_cols = np.nonzero(band.contacts)
    bearings_degrees: np.ndarray = np.degrees(np.arctan2(contact_rows - band.centre[0],
                                                         contact_cols - band.centre[1])) % DEGREES_PER_TURN
    arcs: list[tuple[Cell, ...]] = []
    for first, second in _list_contact_gaps(bearings_degrees):
        gap_degrees: float = (bearings_degrees[second] - bearings_degrees[first]) % DEGREES_PER_TURN
        # The cut stands opposite the gap's middle, on the side the web already passes.
        seam_degrees: float = bearings_degrees[first] + gap_degrees * HALF_RATIO + DEGREES_PER_TURN * HALF_RATIO
        arcs.append(_walk_band(router, band, (int(contact_rows[first]), int(contact_cols[first])),
                               (int(contact_rows[second]), int(contact_cols[second])), seam_degrees))
    arcs.append(_walk_round_from_web(router, band))
    return [arc for arc in arcs if arc]


def _list_contact_gaps(bearings_degrees: np.ndarray) -> list[tuple[int, int]]:
    """The index pairs of neighbouring bearings (counter-clockwise from the first to the second, no bearing between)
    at least MESH_MIN_GAP_DEGREES apart, widest first; a lone bearing bounds a gap of a whole turn."""
    if not len(bearings_degrees):
        return []
    order: np.ndarray = np.argsort(bearings_degrees)
    ordered_degrees: np.ndarray = bearings_degrees[order]
    gaps_degrees: np.ndarray = np.diff(np.append(ordered_degrees, ordered_degrees[0] + DEGREES_PER_TURN))
    wide: np.ndarray = np.flatnonzero(gaps_degrees >= MESH_MIN_GAP_DEGREES)
    return [(int(order[index]), int(order[(index + 1) % len(order)]))
            for index in wide[np.argsort(-gaps_degrees[wide])]]


def _build_seam_mask(shape: tuple[int, int], centre: tuple[float, float], bearing_degrees: float) -> np.ndarray:
    """Planning cells within MESH_SEAM_HALF_WIDTH_CELLS of the ray from centre (row, column) at bearing_degrees."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    radians: float = math.radians(bearing_degrees)
    along_cells: np.ndarray = (cols - centre[1]) * math.cos(radians) + (rows - centre[0]) * math.sin(radians)
    across_cells: np.ndarray = np.abs((rows - centre[0]) * math.cos(radians) - (cols - centre[1]) * math.sin(radians))
    return (along_cells > 0) & (across_cells <= MESH_SEAM_HALF_WIDTH_CELLS)


def _walk_band(router: _Router, band: _RingBand, start: Cell, end: Cell, seam_degrees: float) -> tuple[Cell, ...]:
    """The least-cost way from the road cell start to the road cell end inside the band, across no seam at
    seam_degrees and beside no road but round its two ends (as _find_round_heap_path); empty when none."""
    shape: tuple[int, int] = band.cells.shape
    goal: np.ndarray = np.zeros(shape, dtype=bool)
    goal[end] = True
    # One world unit past a diagonal step, so the diagonal neighbours fall inside the reach despite rounding.
    step_reach_world: float = COARSE_STEP_WORLD * DIAGONAL_RATIO + 1
    open_ends: np.ndarray = (_hub_mask(shape, to_world(start), step_reach_world)
                             | _hub_mask(shape, to_world(end), step_reach_world))
    road_halo: np.ndarray = relief_raster.grow_mask(router.build_road_mask() & ~goal, 1)
    walls: np.ndarray = (band.walls | _build_seam_mask(shape, band.centre, seam_degrees)
                         | (road_halo & ~open_ends) | ~(band.cells | open_ends))
    return _drop_doubling_back(find_least_cost_path(band.cost, walls, start, goal))


def _walk_round_from_web(router: _Router, band: _RingBand) -> tuple[Cell, ...]:
    """A ring from the open road cell nearest the band (start): out to the band cell across the island from it on
    one side, then on round the other side to the nearest road; empty when either half finds no way."""
    shape: tuple[int, int] = band.cells.shape
    open_road: np.ndarray = router.build_open_road_mask()
    if not open_road.any() or not band.cells.any():
        return ()
    gaps_cells: np.ndarray = np.where(open_road, relief_raster.measure_distance_cells(band.cells), np.inf)
    start: Cell = tuple(int(value) for value in np.unravel_index(int(np.argmin(gaps_cells)), shape))
    # The way in from the web to the band may leave the band, within the start's gap to it.
    lead_in: np.ndarray = _hub_mask(shape, to_world(start), (float(gaps_cells[start]) + DIAGONAL_RATIO)
                                    * COARSE_STEP_WORLD)
    reach: _RingBand = replace(band, cells=band.cells | lead_in)
    start_degrees: float = math.degrees(math.atan2(start[0] - band.centre[0], start[1] - band.centre[1]))
    far_side: np.ndarray = band.cells & _build_seam_mask(shape, band.centre,
                                                         start_degrees + DEGREES_PER_TURN * HALF_RATIO)
    if not far_side.any():
        return ()
    island_distance_cells: np.ndarray = relief_raster.measure_distance_cells(band.island)
    turn: Cell = tuple(int(value) for value in np.unravel_index(
        int(np.argmin(np.where(far_side, island_distance_cells, np.inf))), shape))
    quarter_degrees: float = DEGREES_PER_TURN * HALF_RATIO * HALF_RATIO
    out: tuple[Cell, ...] = _walk_band(router, reach, start, turn, start_degrees + quarter_degrees)
    if not out:
        return ()
    back_walls: np.ndarray = (reach.walls | _build_seam_mask(shape, band.centre, start_degrees - quarter_degrees)
                              | ~reach.cells | _route_mask(shape, [out[:-1]]))
    back: tuple[Cell, ...] = _find_join(band.cost, back_walls, turn, open_road & ~_route_mask(shape, [(start,)]))
    return _drop_doubling_back(out + tuple(reversed(back))[1:]) if back else ()


def measure_planned_mesh(router: _Router) -> tuple[NetworkShape, float]:
    """The planned web's shape (measure_network_shape on its painted widths) and painted share."""
    shape: tuple[int, int] = router.grid.base_cost.shape
    painted_routes: list[tuple[tuple[Cell, ...], float]] = router.list_painted_routes()
    network: list[tuple[Cell, ...]] = router.list_network()
    painted: np.ndarray = rasterize_route_widths(painted_routes, shape, router.request.trail_width_world)
    play_mask: np.ndarray = router.grid.play_mask
    painted_share: float = float(np.count_nonzero(painted & play_mask)) / float(np.count_nonzero(play_mask))
    return measure_network_shape(network, painted, play_mask), painted_share


def is_mesh_dense(router: _Router, learned: RouteProfile) -> bool:
    """Whether the planned web holds the learned junctions per km or the learned enclosed cells per playable km2. A
    ring adds junctions and a cell, so once either density is reached the next would push it past the learned
    one, toward the census's upper bound (census.REFERENCE_DEPARTURE_FACTOR_RATIO)."""
    network: NetworkShape
    network, _ = measure_planned_mesh(router)
    play_km2: float = (float(np.count_nonzero(router.grid.play_mask)) * COARSE_STEP_WORLD ** 2
                       / SQUARE_KILOMETRE_SQUARE_WORLD)
    return (network.junction_count / network.length_km >= learned.junctions_per_km
            or network.cell_count / play_km2 >= learned.enclosed_cells_per_km2)


def _list_counted_cells(play_mask: np.ndarray, painted: np.ndarray) -> list[np.ndarray]:
    """The enclosed cells measure_network_shape counts: at least MIN_ENCLOSED_CELL_HECTARES."""
    min_cells: float = MIN_ENCLOSED_CELL_HECTARES * HECTARE_SQUARE_WORLD / COARSE_STEP_WORLD ** 2
    return [cell for cell in list_enclosed_cells(play_mask, painted) if cell.sum() >= min_cells]


def _key_cell(cell: np.ndarray) -> tuple[int, int]:
    """An enclosed cell's size and first planning cell: the same key before and after a ring means it is
    unchanged."""
    return int(cell.sum()), int(np.argmax(cell))


def _judge_ring(router: _Router, arc: tuple[Cell, ...], island: MeshIsland, share_limit_ratio: float,
                checks_open_junctions: bool = True) -> str:
    """MESH_ADDED when arc may join the web, else the first check it fails: the painted share, the web's length per
    km2 (_keeps_web_length), a new counted cell round the island, the learned share of open cells (_count_open_cells),
    the open-junction share (_keeps_open_junction_share) when checks_open_junctions, the balance ratchet
    (_is_fair_addition), then no ring round another pond and the shipped face rule."""
    grid: CoarseGrid = router.grid
    shape: tuple[int, int] = grid.base_cost.shape
    request: LayoutRequest = router.request
    painted_before: np.ndarray = rasterize_route_widths(router.list_painted_routes(), shape,
                                                        request.trail_width_world)
    cells_before: list[np.ndarray] = _list_counted_cells(grid.play_mask, painted_before)
    minor_ratio: float = measure_tier_width_ratio(request.purpose_profile, TIER_MINOR)
    painted: np.ndarray = painted_before | rasterize_route_widths([(arc, minor_ratio)], shape,
                                                                  request.trail_width_world)
    painted_share: float = float(np.count_nonzero(painted & grid.play_mask)) / float(np.count_nonzero(grid.play_mask))
    if painted_share > share_limit_ratio:
        return MESH_SHARE
    if not _keeps_web_length(router, arc):
        return MESH_LENGTH
    new_cells: list[np.ndarray] = _list_new_counted_cells(grid.play_mask, painted,
                                                          {_key_cell(cell) for cell in cells_before})
    if not any((cell & island.ground).any() for cell in new_cells):
        return MESH_NO_CELL
    cells_after: list[np.ndarray] = _list_counted_cells(grid.play_mask, painted)
    open_after: int = _count_open_cells(grid, painted, cells_after)
    # Rounded up, so a reference with open cells lets the first one in among a web's first few cells.
    allowed_open: int = math.ceil(request.open_cell_share * len(cells_after))
    is_open_share_kept: bool = (open_after <= _count_open_cells(grid, painted_before, cells_before)
                                or open_after <= allowed_open)
    if not is_open_share_kept:
        return MESH_OPEN_SHARE
    network: list[tuple[Cell, ...]] = router.list_network()
    if checks_open_junctions and not _keeps_open_junction_share(router, arc):
        return MESH_JUNCTIONS
    if not _is_fair_addition(network, arc, request, shape):
        return MESH_FAIRNESS
    # A pond's own ring is the point of ringing it; any other pond stays a leaf.
    closes_other_pond_ring: bool = island.kind != MESH_KIND_POND and router.would_close_pond_ring(arc)
    if closes_other_pond_ring or find_route_loop_problems(grid, request, network + [arc]):
        return MESH_LOOP_RULE
    return MESH_ADDED


def _keeps_web_length(router: _Router, arc: tuple[Cell, ...]) -> bool:
    """Whether the planned web with arc stays within MESH_MAX_WEB_LENGTH_RATIO of the reference's corridor km per
    playable km2. Shipped vehicle corridors are passability bands round the trails, so that is the reference web's
    own length per km2, and purpose_gate judges corridor_agreement only within its factor of it (ten
    rings took Yavin seed 2 to 1.37 times it). True without learned corridors."""
    learned: PurposeProfile | None = router.request.purpose_profile
    has_learned_corridors: bool = learned is not None and learned.playable_km2 > 0 and learned.corridor_km > 0
    if not has_learned_corridors:
        return True
    web_km: float = (_measure_network_length_world(_build_adjacency(router.list_network() + [arc]))
                     / METRES_PER_KILOMETRE)
    play_km2: float = (float(np.count_nonzero(router.grid.play_mask)) * COARSE_STEP_WORLD ** 2
                       / SQUARE_KILOMETRE_SQUARE_WORLD)
    return web_km / play_km2 <= MESH_MAX_WEB_LENGTH_RATIO * learned.corridor_km / learned.playable_km2


def _keeps_open_junction_share(router: _Router, arc: tuple[Cell, ...]) -> bool:
    """Whether the web's share of junctions on clearing ground (router.junction_ground) stays at the learned
    junction_open_share after arc, or does not fall: a ring's two junctions stand where its ends meet the web, and
    with the clearing-join rule gone they dropped Yavin's open-junction share under the purpose gate (a review brief
    B keeps that gate). True without a learned share."""
    learned_share: float | None = (router.request.purpose_profile.junction_open_share
                                   if router.request.purpose_profile is not None else None)
    if learned_share is None:
        return True
    before: float = _measure_open_junction_share(router, router.list_network())
    after: float = _measure_open_junction_share(router, router.list_network() + [arc])
    return after >= min(learned_share, before)


def _measure_open_junction_share(router: _Router, network: list[tuple[Cell, ...]]) -> float:
    """The share of network's junctions on clearing ground; 1 without junctions."""
    junctions: np.ndarray = _list_network_nodes(_build_adjacency(network), router.grid.base_cost.shape)[0]
    junction_count: int = int(np.count_nonzero(junctions))
    if junction_count == 0:
        return 1.0
    return float(np.count_nonzero(junctions & router.junction_ground)) / junction_count


def _list_new_counted_cells(play_mask: np.ndarray, painted: np.ndarray,
                            cell_keys_before: set[tuple[int, int]]) -> list[np.ndarray]:
    """The counted cells of painted that are new (or split off an old one), when painted holds more counted cells
    than before; none otherwise (a way that only reshapes a cell closes nothing)."""
    cells: list[np.ndarray] = _list_counted_cells(play_mask, painted)
    if len(cells) <= len(cell_keys_before):
        return []
    return [cell for cell in cells if _key_cell(cell) not in cell_keys_before]


def _build_rough_mask(grid: CoarseGrid, painted: np.ndarray) -> np.ndarray:
    """Heap, steep and climb ground, woods, and planned woods beyond the learned road shoulder from painted (nearer,
    the forest leaves the ground open beside the road)."""
    assert grid.woods_mask is not None and grid.planned_woods_mask is not None, "build_coarse_grid reads both woods"
    shoulder_world: float = grid.planned_woods_shoulder_world
    road_distance_world: np.ndarray = measure_distance_world(painted, shoulder_world + COARSE_STEP_WORLD)
    return (grid.heap_mask | grid.steep_mask | grid.climb_mask | grid.woods_mask
            | (grid.planned_woods_mask & (road_distance_world > shoulder_world)))


def _count_open_cells(grid: CoarseGrid, painted: np.ndarray, cells: list[np.ndarray]) -> int:
    """How many of cells (counted cells of painted) hold no rough ground (_build_rough_mask, holds_rough_ground)."""
    rough: np.ndarray = _build_rough_mask(grid, painted)
    return sum(not holds_rough_ground(cell, rough, COARSE_STEP_WORLD) for cell in cells)


def holds_rough_ground(cell: np.ndarray, rough: np.ndarray, cell_side_world: float) -> bool:
    """Whether an enclosed cell holds at least MIN_ENCLOSED_CELL_HECTARES of rough ground: a speck of steep bank
    beside a road is no heap or wood inside the cell."""
    rough_hectares: float = float(np.count_nonzero(cell & rough)) * cell_side_world ** 2 / HECTARE_SQUARE_WORLD
    return rough_hectares >= MIN_ENCLOSED_CELL_HECTARES


def measure_open_cell_share(play_mask: np.ndarray, web: np.ndarray, rough: np.ndarray,
                            cell_side_world: float) -> float:
    """The share of the cells of at least MIN_ENCLOSED_CELL_HECTARES that web closes off which hold no rough ground
    (holds_rough_ground), on a grid of cell_side_world cells; 0 without such cells."""
    min_cells: float = MIN_ENCLOSED_CELL_HECTARES * HECTARE_SQUARE_WORLD / cell_side_world ** 2
    cells: list[np.ndarray] = [cell for cell in list_enclosed_cells(play_mask, web) if cell.sum() >= min_cells]
    if not cells:
        return 0.0
    return sum(not holds_rough_ground(cell, rough, cell_side_world) for cell in cells) / len(cells)


def describe_unserved_wall(router: _Router, destination: PlannedDestination) -> str:
    """The mask that keeps trails from destination: the one its own cell lies on, else the wall
    between the open ground round it and the open roads where it is thinnest (find_seal_cell); UNSERVED_NO_WALL
    when open ground joins it to a road, UNSERVED_NO_OPEN_ROAD when there is no open road to wall it from."""
    cell: Cell = to_cell(destination.position, router.grid.base_cost.shape)
    blocked: np.ndarray = router.build_trail_blocked_mask()
    if blocked[cell]:
        return _describe_trail_wall(router, cell)
    labels: np.ndarray
    labels, _ = relief_raster.label_components(~blocked)
    reached: np.ndarray = labels == labels[cell]
    open_road: np.ndarray = router.build_open_road_mask()
    if (relief_raster.grow_mask(open_road, 1) & reached).any():
        return UNSERVED_NO_WALL
    seal: Cell | None = find_seal_cell(blocked, reached, open_road)
    return _describe_trail_wall(router, seal) if seal is not None else UNSERVED_NO_OPEN_ROAD


def _describe_trail_wall(router: _Router, cell: Cell) -> str:
    """Why no trail may pass a cell router.build_trail_blocked_mask blocks: a base's approach ring, a lane rule or
    climb (_describe_blocked_cell), else another pond's band."""
    grid: CoarseGrid = router.grid
    if router.approach_discs[cell]:
        return WALL_APPROACH_RING
    if grid.blocked[cell] or grid.climb_mask[cell]:
        return _describe_blocked_cell(grid, cell)
    return WALL_POND_BAND


def plan_purpose_routes(grid: CoarseGrid, request: LayoutRequest, lanes: list[tuple[Cell, ...]],
                        destinations: tuple[PlannedDestination, ...], rng: np.random.Generator) -> PurposePlan:
    """Trails that each lead somewhere, after the lanes: a secondary trail from each capture
    to a lane, an exit trail from every base exit no lane leaves by, a secondary trail to each reinforcement point, a
    pad trail to each build pad, joins to
    the required places, spur ends to the quota places and to landmark sites, a shortcut round a heap where a trail
    end nearly touches another road, then optional spur ends while the painted share is under the learned share by
    more than SHARE_TOLERANCE_RATIO, then rings round islands toward the learned mesh (plan_mesh_cells).
    Quota spur ends wait while it is over by more. Never a trail that serves
    nothing. Paths keep off the approach rings, ponds, other ponds' bands (a pond is a leaf) and slopes over the
    climb limit, and follow the corridor floors (measure_trail_cost)."""
    shape: tuple[int, int] = grid.base_cost.shape
    profile: PurposeProfile | None = request.purpose_profile
    assert profile is not None, "purpose routes need a learned purpose profile"
    approach_discs: np.ndarray = find_approach_discs(shape, request)
    router: _Router = _Router(grid, request, list(lanes), approach_discs,
                              _rasterize_clearing_ground(request.destinations, shape),
                              _build_pond_bands(grid, destinations, approach_discs))
    # A lane uses an exit when it runs along the last step of that exit's stub (plan_lanes leaves by plan_exit_stub);
    # the exit's own point can lie off the lane where the stub bends within its wedge, and a lane skirting the
    # approach clearance can pass another stub's far end without leaving by it.
    lane_mask: np.ndarray = _route_mask(shape, lanes)
    lane_exits: set[PlannedDestination] = set()
    for destination in (item for item in destinations if item.role == ROLE_EXIT):
        stub: tuple[Cell, ...] = plan_exit_stub(grid, request, request.bases[destination.base_index], destination)
        if stub and all(lane_mask[cell] for cell in stub[-2:]):
            lane_exits.add(destination)
    by_role: dict[str, list[PlannedDestination]] = {role: [item for item in destinations if item.role == role]
                                                    for role in (ROLE_EXIT, ROLE_REQUIRED, ROLE_QUOTA, ROLE_OPTIONAL)}
    # A capture's trail is the one place_fair_markers predicted its roads by: it is planned first, and no exit
    # trail serves a capture instead.
    plan_capture_trails(router)
    exit_goals: list[PlannedDestination] = [
        PlannedDestination(PLACE_REINFORCEMENT, marker, MARKER_REACH_WORLD, ROLE_REQUIRED)
        for marker in request.reinforcements] + [item for item in by_role[ROLE_REQUIRED] if item.kind == PLACE_CLEARING]
    remaining_exits: list[PlannedDestination] = [item for item in by_role[ROLE_EXIT] if item not in lane_exits]
    append_exit_routes(router, remaining_exits, exit_goals)
    plan_marker_trails(router)
    for destination in by_role[ROLE_REQUIRED]:
        if not _plan_spur(router, destination, TIER_MINOR):
            router.unserved.append(destination)
    share_limit_ratio: float = (request.route_profile.trail_share if request.route_profile is not None
                                else request.trail_share_ratio)
    for destination in by_role[ROLE_QUOTA]:
        is_over_share: bool = router.measure_painted_share() > share_limit_ratio * SHARE_TOLERANCE_RATIO
        if is_over_share or not _plan_spur(router, destination, TIER_MINOR):
            router.unserved.append(destination)
    # A landmark site is where a trail leads, so a site no spur reaches is dropped.
    sites: tuple[Point, ...] = tuple(
        site for site in find_landmark_sites(grid, request, router.list_network(), rng)
        if _plan_spur(router, PlannedDestination(DESTINATION_LANDMARK, site, MARKER_REACH_WORLD, ROLE_QUOTA),
                      TIER_MINOR))
    for route in list(router.routes):
        if route.ends_at not in (ROUTE_END_ROAD, PLACE_POND):
            _plan_shortcut(router, route.cells[-1])
    for destination in by_role[ROLE_OPTIONAL]:
        if router.measure_painted_share() * SHARE_TOLERANCE_RATIO >= share_limit_ratio:
            break
        _plan_spur(router, destination, TIER_MINOR)
    mesh: MeshReport | None = plan_mesh_cells(router, share_limit_ratio)
    walls: tuple[str, ...] = tuple(describe_unserved_wall(router, destination) for destination in router.unserved)
    return PurposePlan(tuple(router.routes), sites, tuple(router.unserved), mesh, walls)


def plan_capture_trails(router: _Router) -> None:
    """One secondary trail from each capture the lanes do not pass to the nearest lane (_plan_secondary with
    is_lane_join), nearest the lanes first: the join place_fair_markers predicted its pair's roads by."""
    for capture in sorted(router.request.captures, key=lambda point: _measure_road_distance_world(router, point)):
        _plan_secondary(router, capture, PLACE_CAPTURE, TIER_SECONDARY, is_lane_join=True)


def plan_marker_trails(router: _Router) -> None:
    """One secondary trail to each reinforcement point and a pad trail to each build pad, nearest the roads first
    (_plan_secondary). Fairness is the markers' own (place_fair_markers): no second trail to a marker."""
    request: LayoutRequest = router.request
    for markers, kind, tier in ((request.reinforcements, PLACE_REINFORCEMENT, TIER_SECONDARY),
                                (request.pads, PLACE_PAD, TIER_PAD)):
        for marker in sorted(markers, key=lambda point: _measure_road_distance_world(router, point)):
            _plan_secondary(router, marker, kind, tier)


def _measure_road_distance_world(router: _Router, point: Point) -> float:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(router.build_road_mask())
    return float(np.min(np.hypot(cols * COARSE_STEP_WORLD - point[0], rows * COARSE_STEP_WORLD - point[1])))


def _rasterize_clearing_ground(places: tuple[Place, ...], shape: tuple[int, int]) -> np.ndarray:
    ground: np.ndarray = np.zeros(shape, dtype=bool)
    for place in places:
        if place.kind == PLACE_CLEARING:
            ground |= _hub_mask(shape, place.position, place.reach_world)
    return ground


def _nearest_road_cell(road_mask: np.ndarray, cell: Cell) -> Cell:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(road_mask)
    nearest: int = int(np.argmin((rows - cell[0]) ** 2 + (cols - cell[1]) ** 2))
    return int(rows[nearest]), int(cols[nearest])


def check_loops(routes: list[tuple[Cell, ...]], lane_count: int, bases: tuple[Point, Point],
                shape: tuple[int, int]) -> tuple[str, ...]:
    """Every closed route must run through both bases: base-to-base lanes are the only allowed cycles."""
    hubs: tuple[np.ndarray, np.ndarray] = (_hub_mask(shape, bases[0], BASE_HUB_RADIUS_WORLD),
                                           _hub_mask(shape, bases[1], BASE_HUB_RADIUS_WORLD))
    problems: list[str] = []
    for index, cells in enumerate(routes):
        if len(set(cells)) < len(cells):
            problems.append(f"route {index} returns to a point it left")

    def node_of(cell: Cell) -> object:
        for hub_index, hub in enumerate(hubs):
            if hub[cell]:
                return ("base", hub_index)
        return cell

    edges: set[frozenset[object]] = set()
    for cells in routes:
        for first, second in zip(cells, cells[1:]):
            pair: frozenset[object] = frozenset((node_of(first), node_of(second)))
            if len(pair) == 2:
                edges.add(pair)
    nodes: set[object] = set().union(*edges) if edges else set()
    inner_edges: set[frozenset[object]] = {edge for edge in edges
                                           if not any(isinstance(node, tuple) and node[:1] == ("base",) for node in edge)}
    inner_nodes: set[object] = set().union(*inner_edges) if inner_edges else set()
    if count_cycles(inner_nodes, inner_edges):
        problems.append("a loop closes without passing through both bases (a ring road)")
    allowed_cycles: int = max(lane_count - 1, 0)
    if count_cycles(nodes, edges) > allowed_cycles:
        problems.append(f"the network has more loops than its {lane_count} base-to-base lanes make")
    problems.extend(find_crossings(routes, hubs))
    return tuple(problems)


def count_cycles(nodes: set[object], edges: set[frozenset[object]]) -> int:
    """The cyclomatic number E - V + components of an undirected graph."""
    parent: dict[object, object] = {node: node for node in nodes}

    def root(node: object) -> object:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    components: int = len(nodes)
    for edge in edges:
        first, second = tuple(edge)
        first_root: object = root(first)
        second_root: object = root(second)
        if first_root != second_root:
            parent[first_root] = second_root
            components -= 1
    return len(edges) - len(nodes) + components


def find_crossings(routes: list[tuple[Cell, ...]], hubs: tuple[np.ndarray, np.ndarray]) -> list[str]:
    """Routes that cross diagonally without sharing a cell still close a loop on the ground."""
    problems: list[str] = []
    occupied: dict[Cell, int] = {}
    for index, cells in enumerate(routes):
        for cell in cells:
            occupied.setdefault(cell, index)
    for index, cells in enumerate(routes):
        for first, second in zip(cells, cells[1:]):
            is_diagonal: bool = first[0] != second[0] and first[1] != second[1]
            if not is_diagonal:
                continue
            corners: tuple[Cell, Cell] = ((first[0], second[1]), (second[0], first[1]))
            owners: list[int | None] = [occupied.get(corner) for corner in corners]
            is_crossed: bool = owners[0] is not None and owners[0] == owners[1] and owners[0] != index
            in_hub: bool = any(hub[first] for hub in hubs)
            if is_crossed and not in_hub:
                problems.append(f"routes {owners[0]} and {index} cross at {list(map(round, to_world(first)))}")
    return problems


def measure_network_distances(routes: list[tuple[Cell, ...]], start: Cell) -> dict[Cell, float]:
    """Travel distance in world units along the road cells only."""
    neighbours: dict[Cell, set[Cell]] = {}
    for cells in routes:
        for first, second in zip(cells, cells[1:]):
            neighbours.setdefault(first, set()).add(second)
            neighbours.setdefault(second, set()).add(first)
    best: dict[Cell, float] = {start: 0.0}
    heap: list[tuple[float, Cell]] = [(0.0, start)]
    while heap:
        distance, cell = heapq.heappop(heap)
        if distance > best[cell]:
            continue
        for neighbour in neighbours.get(cell, ()):
            candidate: float = distance + math.hypot(neighbour[0] - cell[0], neighbour[1] - cell[1]) * COARSE_STEP_WORLD
            if candidate < best.get(neighbour, math.inf):
                best[neighbour] = candidate
                heapq.heappush(heap, (candidate, neighbour))
    return best


def measure_balance(routes: list[tuple[Cell, ...]], request: LayoutRequest,
                    shape: tuple[int, int]) -> tuple[tuple[CaptureBalance, ...], float]:
    """Per-capture road distance from each base, and the worst spread between the teams' n-th nearest captures.

    Any road cell within MARKER_REACH_WORLD reaches a capture, as the router serves it: a team's distance is its
    shortest run to one of those cells, then straight on to the capture."""
    team_distances: list[dict[Cell, float]] = [
        measure_network_distances(routes, routes[0][0] if index == 0 else routes[0][-1]) for index in range(2)]
    road_cells: list[Cell] = list(set(team_distances[0]) | set(team_distances[1]))
    cells_world: np.ndarray = np.array([to_world(cell) for cell in road_cells]).reshape(-1, 2)
    run_world: np.ndarray = np.array([[distances.get(cell, math.inf) for cell in road_cells]
                                      for distances in team_distances]).reshape(2, -1)
    rows: list[CaptureBalance] = []
    for capture in request.captures:
        offsets_world: np.ndarray = np.hypot(cells_world[:, 0] - capture[0], cells_world[:, 1] - capture[1])
        is_reaching: np.ndarray = offsets_world <= MARKER_REACH_WORLD
        if not is_reaching.any():
            rows.append(CaptureBalance(capture, (math.inf, math.inf)))
            continue
        totals_world: np.ndarray = run_world[:, is_reaching] + offsets_world[is_reaching]
        rows.append(CaptureBalance(capture, (float(totals_world[0].min()), float(totals_world[1].min()))))
    spreads: list[float] = []
    first_sorted: list[float] = sorted(row.team_distances_world[0] for row in rows)
    second_sorted: list[float] = sorted(row.team_distances_world[1] for row in rows)
    for first, second in zip(first_sorted, second_sorted):
        if math.isinf(first) or math.isinf(second):
            spreads.append(math.inf)
            continue
        spreads.append(abs(first - second) / max(first, second, COARSE_STEP_WORLD))
    return tuple(rows), max(spreads, default=0.0)


def measure_mirror_ratio(routes: list[tuple[Cell, ...]], bases: tuple[Point, Point], shape: tuple[int, int]) -> float:
    """The share of road cells whose image under the base-swapping point or line reflection is also road.

    Cells inside the base hubs are left out: every road leaves a base, so they always match."""
    road: np.ndarray = _route_mask(shape, routes)
    near_road: np.ndarray = measure_distance_world(road, MIRROR_MATCH_DISTANCE_WORLD + 1) <= MIRROR_MATCH_DISTANCE_WORLD
    hubs: np.ndarray = _hub_mask(shape, bases[0], BASE_HUB_RADIUS_WORLD) | _hub_mask(shape, bases[1], BASE_HUB_RADIUS_WORLD)
    points: np.ndarray = np.array([to_world(cell) for cell in zip(*np.nonzero(road & ~hubs))])
    if not len(points):
        return 0.0
    first: np.ndarray = np.asarray(bases[0])
    second: np.ndarray = np.asarray(bases[1])
    middle: np.ndarray = (first + second) * HALF_RATIO
    axis: np.ndarray = (second - first) / max(float(np.linalg.norm(second - first)), COARSE_STEP_WORLD)
    point_images: np.ndarray = 2 * middle - points
    along: np.ndarray = (points - middle) @ axis
    line_images: np.ndarray = points - 2 * np.outer(along, axis)
    best_ratio: float = 0.0
    for images in (point_images, line_images):
        rows: np.ndarray = np.clip(np.rint(images[:, 1] / COARSE_STEP_WORLD).astype(int), 0, shape[0] - 1)
        cols: np.ndarray = np.clip(np.rint(images[:, 0] / COARSE_STEP_WORLD).astype(int), 0, shape[1] - 1)
        best_ratio = max(best_ratio, float(np.mean(near_road[rows, cols])))
    return best_ratio


def find_separators(grid: CoarseGrid, lanes: list[tuple[Cell, ...]]) -> tuple[Separator, ...]:
    """For each pair of lanes, the high ground or avoided ground enclosed between them, or a ridge to raise there."""
    shape: tuple[int, int] = grid.base_cost.shape
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = _coarse_world_grid(shape)
    separators: list[Separator] = []
    for first_index in range(len(lanes)):
        for second_index in range(first_index + 1, len(lanes)):
            outline: list[Point] = [to_world(cell) for cell in lanes[first_index] + tuple(reversed(lanes[second_index]))]
            enclosed: np.ndarray = shaping.inside_polygon(outline, grid_x, grid_y)
            lane_distance: np.ndarray = measure_distance_world(
                _route_mask(shape, [lanes[first_index], lanes[second_index]]), SEPARATOR_LANE_CLEARANCE_WORLD)
            obstacle: np.ndarray = enclosed & (lane_distance >= SEPARATOR_LANE_CLEARANCE_WORLD) & (
                (grid.rise_world > SEPARATOR_RISE_WORLD) | grid.avoid_mask | ~grid.play_mask)
            area_square_world: float = float(np.count_nonzero(obstacle)) * COARSE_STEP_WORLD ** 2
            if area_square_world >= MIN_SEPARATOR_AREA_SQUARE_WORLD:
                separators.append(Separator((first_index, second_index), True, area_square_world))
                continue
            points, width_world = _suggest_separator_ridge(lanes[first_index], lanes[second_index])
            separators.append(Separator((first_index, second_index), False, area_square_world, points, width_world))
    return tuple(separators)


def _resample(cells: tuple[Cell, ...], count: int) -> np.ndarray:
    points: np.ndarray = np.array([to_world(cell) for cell in cells], dtype=np.float64)
    arc: np.ndarray = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))))
    targets: np.ndarray = np.linspace(0.0, arc[-1], count)
    return np.column_stack((np.interp(targets, arc, points[:, 0]), np.interp(targets, arc, points[:, 1])))


def _suggest_separator_ridge(first: tuple[Cell, ...], second: tuple[Cell, ...]) -> tuple[tuple[Point, ...], float]:
    sample_count: int = max(len(first), len(second))
    first_points: np.ndarray = _resample(first, sample_count)
    second_points: np.ndarray = _resample(second, sample_count)
    middle: slice = slice(int(sample_count * SEPARATOR_START_RATIO), int(sample_count * SEPARATOR_END_RATIO))
    midpoints: np.ndarray = (first_points[middle] + second_points[middle]) * HALF_RATIO
    gap_world: float = float(np.min(np.hypot(*(first_points[middle] - second_points[middle]).T)))
    width_world: float = min(MAX_SEPARATOR_WIDTH_WORLD,
                             max(MIN_SEPARATOR_WIDTH_WORLD, gap_world - 2 * SEPARATOR_LANE_CLEARANCE_WORLD))
    spaced: np.ndarray = midpoints[::OUTPUT_POINT_SPACING_CELLS]
    return tuple((float(x), float(y)) for x, y in spaced), width_world


def _probe_side_world(grid: CoarseGrid, point: np.ndarray, direction: np.ndarray) -> float | None:
    """Distance to the first high, framed or avoided ground along ``direction``; None when none is close."""
    shape: tuple[int, int] = grid.base_cost.shape
    for distance_world in np.arange(CHOKE_PROBE_STEP_WORLD, CHOKE_MAX_HALF_WIDTH_WORLD + 1, CHOKE_PROBE_STEP_WORLD):
        probe: np.ndarray = point + direction * distance_world
        cell: Cell = to_cell((float(probe[0]), float(probe[1])), shape)
        is_obstacle: bool = bool(grid.rise_world[cell] > CHOKE_RISE_WORLD or grid.avoid_mask[cell]
                                 or not grid.play_mask[cell])
        if is_obstacle:
            return float(distance_world)
    return None


def find_chokes(grid: CoarseGrid, lanes: list[tuple[Cell, ...]]) -> list[Choke]:
    """Stretches of each lane with high ground on both sides within the choke half width."""
    chokes: list[Choke] = []
    for lane_index, cells in enumerate(lanes):
        lane_points: tuple[Point, ...] = tuple(to_world(cell) for cell in cells)
        sample_count: int = max(2, int(measure_polyline_world(lane_points) / CHOKE_SAMPLE_STEP_WORLD))
        samples: np.ndarray = _resample(cells, sample_count)
        tangents: np.ndarray = np.gradient(samples, axis=0)
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1)[:, None], MIN_DIRECTION_LENGTH_WORLD)
        normals: np.ndarray = np.column_stack((-tangents[:, 1], tangents[:, 0]))
        run: list[tuple[np.ndarray, np.ndarray]] = []
        for point, normal in zip(samples, normals):
            left: float | None = _probe_side_world(grid, point, normal)
            right: float | None = _probe_side_world(grid, point, -normal)
            if left is not None and right is not None:
                run.append((point + normal * left, point - normal * right))
                continue
            if run:
                chokes.append(_choke_from_run(lane_index, run))
                run = []
        if run:
            chokes.append(_choke_from_run(lane_index, run))
    return chokes


def _choke_from_run(lane_index: int, run: list[tuple[np.ndarray, np.ndarray]]) -> Choke:
    left: list[Point] = [(float(x), float(y)) for (x, y), _ in run]
    right: list[Point] = [(float(x), float(y)) for _, (x, y) in run]
    widths: list[float] = [float(np.linalg.norm(first - second)) for first, second in run]
    centre_index: int = int(np.argmin(widths))
    centre: np.ndarray = (run[centre_index][0] + run[centre_index][1]) * HALF_RATIO
    return Choke(lane_index, False, (float(centre[0]), float(centre[1])), min(widths), tuple(left + right[::-1]))


def propose_chokes(grid: CoarseGrid, request: LayoutRequest, lanes: list[tuple[Cell, ...]],
                   routes: list[tuple[Cell, ...]], existing: list[Choke], rng: np.random.Generator) -> list[Choke]:
    """Flank hills to raise where lanes should pinch; positions differ per lane so the halves cannot match. A lane over
    a bridge is pinched by its deck already (list_bridge_chokes), so it gets none."""
    wanted: int = request.choke_count - len(existing)
    shape: tuple[int, int] = grid.base_cost.shape
    # Branch joints count as markers: a choke on a junction would pinch two roads at once.
    joints: tuple[Point, ...] = tuple(to_world(route[0]) for route in routes if route not in lanes)
    markers: np.ndarray = np.array(request.bases + request.captures + joints, dtype=np.float64)
    bridged_lanes: set[int] = {choke.lane for choke in existing if choke.deck_id is not None}
    open_lanes: list[int] = [index for index in range(len(lanes)) if index not in bridged_lanes]
    proposals: list[Choke] = []
    tries: int = 0
    while len(proposals) < wanted and tries < wanted * PLAN_ATTEMPTS and open_lanes:
        # Every try moves to the next lane, so proposals spread across lanes.
        lane_index: int = open_lanes[tries % len(open_lanes)]
        tries += 1
        samples: np.ndarray = _resample(lanes[lane_index], len(lanes[lane_index]))
        start: int = int(len(samples) * rng.uniform(MIN_CHOKE_LANE_RATIO, MAX_CHOKE_LANE_RATIO))
        taken: list[Point] = [choke.centre for choke in existing + proposals]
        other_roads: np.ndarray = _route_mask(shape, [route for route in routes if route is not lanes[lane_index]])
        for position in list_choke_positions(samples, start):
            choke: Choke = _build_flank_choke(lane_index, samples, position)
            if _is_flank_choke_clear(grid, choke, markers, taken, other_roads):
                proposals.append(choke)
                break
    return proposals


def list_choke_positions(samples: np.ndarray, start: int) -> list[int]:
    """The lane sample indices a proposed choke tries, CHOKE_POSITION_STEP_WORLD apart: from start on to the end of
    the choke stretch (MIN_CHOKE_LANE_RATIO to MAX_CHOKE_LANE_RATIO of the lane), then from its beginning up to start."""
    sample_count: int = len(samples)
    lane_length_world: float = float(np.sum(np.hypot(*np.diff(samples, axis=0).T)))
    sample_spacing_world: float = lane_length_world / max(sample_count - 1, 1)
    step: int = max(1, round(CHOKE_POSITION_STEP_WORLD / max(sample_spacing_world, MIN_DIRECTION_LENGTH_WORLD)))
    first: int = int(sample_count * MIN_CHOKE_LANE_RATIO)
    last: int = min(int(sample_count * MAX_CHOKE_LANE_RATIO), sample_count - 1)
    return list(range(start, last + 1, step)) + list(range(first, start, step))


def _build_flank_choke(lane_index: int, samples: np.ndarray, position: int) -> Choke:
    """A proposed choke at a lane sample: the gap it leaves and a flank hill to raise on each side."""
    centre: np.ndarray = samples[position]
    tangent: np.ndarray = samples[min(position + 1, len(samples) - 1)] - samples[max(position - 1, 0)]
    tangent /= max(float(np.linalg.norm(tangent)), MIN_DIRECTION_LENGTH_WORLD)
    normal: np.ndarray = np.array((-tangent[1], tangent[0]))
    flanks: tuple[tuple[Point, ...], ...] = tuple(
        _flank_polygon(centre + side * normal * (CHOKE_GAP_HALF_WIDTH_WORLD + CHOKE_FLANK_WIDTH_WORLD * HALF_RATIO),
                       tangent, normal, CHOKE_FLANK_LENGTH_WORLD, CHOKE_FLANK_WIDTH_WORLD)
        for side in (1.0, -1.0))
    outline: tuple[Point, ...] = _flank_polygon(centre, tangent, normal, CHOKE_FLANK_LENGTH_WORLD,
                                                2 * CHOKE_GAP_HALF_WIDTH_WORLD)
    return Choke(lane_index, True, (float(centre[0]), float(centre[1])), 2 * CHOKE_GAP_HALF_WIDTH_WORLD, outline,
                 flanks)


def _is_flank_choke_clear(grid: CoarseGrid, choke: Choke, markers: np.ndarray, taken: list[Point],
                          other_roads: np.ndarray) -> bool:
    """Whether a proposed choke keeps clear of markers and other chokes, and its flanks of other roads and of held
    ground (CHOKE_FLANK_MAX_HELD_RATIO)."""
    if float(np.min(np.hypot(*(markers - np.asarray(choke.centre)).T))) < CHOKE_MARKER_CLEARANCE_WORLD:
        return False
    if any(math.dist(choke_centre, choke.centre) < CHOKE_SPACING_WORLD for choke_centre in taken):
        return False
    shape: tuple[int, int] = grid.base_cost.shape
    flank_cells: list[np.ndarray] = [rasterize_polygons((flank,), shape) for flank in choke.flank_polygons]
    if any(np.any(cells & other_roads) for cells in flank_cells):
        return False
    return all(measure_held_share(grid, cells) <= CHOKE_FLANK_MAX_HELD_RATIO for cells in flank_cells)


def measure_held_share(grid: CoarseGrid, cells: np.ndarray) -> float:
    """The share of a flank's planning cells on held ground; 1 for a flank wholly off the map, which raises nothing."""
    if not cells.any():
        return 1.0
    return float(np.mean(grid.held_mask[cells]))


def list_bridge_chokes(lane_routes: list[Route], route_crossings: list[RouteCrossing],
                       lane_count: int) -> list[Choke]:
    """A choke per bridge deck a lane crosses: the deck is as narrow as the lane gets there, so the lane needs no
    flank hills."""
    chokes: list[Choke] = []
    for route_crossing in route_crossings:
        crossing: Crossing = route_crossing.crossing
        is_bridged_lane: bool = route_crossing.route_index < lane_count and crossing.deck_id is not None
        if not is_bridged_lane:
            continue
        lane: Route = lane_routes[route_crossing.route_index]
        assert lane.kind == "lane", "lanes lead the routes, in chosen.lanes order (_build_routes)"
        centre: np.ndarray = (np.asarray(crossing.start) + np.asarray(crossing.end)) * HALF_RATIO
        chokes.append(Choke(route_crossing.route_index, False, (float(centre[0]), float(centre[1])),
                            crossing.width_world, outline_crossing_strip(crossing), deck_id=crossing.deck_id))
    return chokes


def _flank_polygon(centre: np.ndarray, tangent: np.ndarray, normal: np.ndarray, length_world: float,
                   width_world: float) -> tuple[Point, ...]:
    half_length: np.ndarray = tangent * length_world * HALF_RATIO
    half_width: np.ndarray = normal * width_world * HALF_RATIO
    corners: tuple[np.ndarray, ...] = (centre - half_length - half_width, centre + half_length - half_width,
                                       centre + half_length + half_width, centre - half_length + half_width)
    return tuple((float(x), float(y)) for x, y in corners)


def find_landmark_sites(grid: CoarseGrid, request: LayoutRequest, routes: list[tuple[Cell, ...]],
                        rng: np.random.Generator) -> tuple[Point, ...]:
    """Open ground off the base-to-base axis, near a road but clear of it, never in mirrored pairs."""
    shape: tuple[int, int] = grid.base_cost.shape
    side_world: float = min(shape) * COARSE_STEP_WORLD
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_x, grid_y = _coarse_world_grid(shape)
    first: np.ndarray = np.asarray(request.bases[0])
    second: np.ndarray = np.asarray(request.bases[1])
    axis: np.ndarray = (second - first) / max(float(np.linalg.norm(second - first)), COARSE_STEP_WORLD)
    axis_distance_world: np.ndarray = np.abs((grid_x - first[0]) * axis[1] - (grid_y - first[1]) * axis[0])
    road_distance: np.ndarray = measure_distance_world(_route_mask(shape, routes), LANDMARK_MAX_LANE_DISTANCE_WORLD + 1)
    marker_distance: np.ndarray = np.full(shape, np.inf)
    # Reinforcement points too: the dressing layer refuses a landmark crowding any gameplay marker.
    for marker in request.bases + request.captures + request.reinforcements:
        marker_distance = np.minimum(marker_distance, np.hypot(grid_x - marker[0], grid_y - marker[1]))
    clearance_world: np.ndarray = measure_distance_world(grid.impassable_mask, LANDMARK_RADIUS_WORLD + 1)
    edge_distance_world: np.ndarray = measure_distance_world(~grid.play_mask, LANDMARK_EDGE_CLEARANCE_WORLD + 1)
    is_candidate: np.ndarray = ((clearance_world > LANDMARK_RADIUS_WORLD) & (grid.rise_world < LANDMARK_MAX_RISE_WORLD)
                                & (road_distance >= LANDMARK_LANE_CLEARANCE_WORLD)
                                & (road_distance <= LANDMARK_MAX_LANE_DISTANCE_WORLD)
                                & (marker_distance >= LANDMARK_MARKER_CLEARANCE_WORLD)
                                & (axis_distance_world >= side_world * LANDMARK_MIN_AXIS_SIDE_RATIO)
                                & (edge_distance_world >= LANDMARK_EDGE_CLEARANCE_WORLD))
    score: np.ndarray = np.where(is_candidate, axis_distance_world * rng.uniform(1.0, 1.0 + LANDMARK_SCORE_JITTER_RATIO, shape), -np.inf)
    middle: np.ndarray = (first + second) * HALF_RATIO
    sites: list[np.ndarray] = []
    for flat in np.argsort(score, axis=None)[::-1]:
        if len(sites) == LANDMARK_SITE_COUNT or not np.isfinite(score.flat[flat]):
            break
        cell: Cell = (int(flat // shape[1]), int(flat % shape[1]))
        site: np.ndarray = np.asarray(to_world(cell))
        is_spaced: bool = all(np.linalg.norm(site - other) >= side_world * LANDMARK_SPACING_SIDE_RATIO for other in sites)
        is_unmirrored: bool = all(np.linalg.norm(2 * middle - site - other) >= side_world * LANDMARK_MIRROR_SPACING_SIDE_RATIO
                                  for other in sites)
        if is_spaced and is_unmirrored:
            sites.append(site)
    return tuple((float(site[0]), float(site[1])) for site in sites)


@dataclass(frozen=True, eq=False)
class _Attempt:
    grid: CoarseGrid
    lanes: list[tuple[Cell, ...]]
    branches: list[tuple[Cell, ...]]
    unreachable: list[Point]
    capture_balance: tuple[CaptureBalance, ...]
    spread_ratio: float
    mirror_ratio: float
    loop_problems: tuple[str, ...]
    # Objective-pair mesh trails (a mesh without a learned trail network).
    trails: list[tuple[Cell, ...]] = field(default_factory=list)
    # A learned trail network's purpose routes and the destinations they serve; branches are their capture and
    # reinforcement trails.
    purpose: PurposePlan | None = None
    destinations: tuple[PlannedDestination, ...] = ()

    def is_acceptable(self) -> bool:
        return (not self.loop_problems and self.spread_ratio <= BALANCE_TOLERANCE_RATIO
                and self.mirror_ratio <= MAX_MIRROR_RATIO and not self.unreachable
                and self.count_unserved_exits() == 0)

    def count_unserved_exits(self) -> int:
        return sum(item.role == ROLE_EXIT for item in self.purpose.unserved) if self.purpose is not None else 0

    def count_unserved(self) -> int:
        return len(self.purpose.unserved) if self.purpose is not None else 0

    def rank(self) -> tuple[int, bool, int, int, float, int, float]:
        # A plan apply_layout refuses (an unreached capture or a spread at its limit) ranks below any it accepts, so
        # a fair plan whose lanes share a crossing beats an unfair one without loops.
        is_refused: bool = self.spread_ratio >= MAX_APPLY_BALANCE_SPREAD_RATIO
        return (len(self.unreachable), is_refused, self.count_unserved_exits(), len(self.loop_problems),
                self.spread_ratio, self.count_unserved(),
                self.mirror_ratio)


def _run_attempt(terrain: Terrain, request: LayoutRequest, noise_seed: int, travel: BaseTravel | None) -> _Attempt:
    """One plan on noise_seed's bend noise; with travel the lane captures' lanes (and a trail web's exits) follow the
    bases' walks in it, without it the lanes run through the seeded waypoints."""
    grid: CoarseGrid = build_coarse_grid(terrain, request, noise_seed)
    shape: tuple[int, int] = grid.base_cost.shape
    rng: np.random.Generator = np.random.default_rng(noise_seed)
    destinations: tuple[PlannedDestination, ...] = ()
    if is_trail_web(request):
        assert request.purpose_profile is not None and travel is not None
        destinations = plan_destinations(terrain, request, request.purpose_profile, rng, travel)
    lanes: list[tuple[Cell, ...]] = plan_lanes(grid, request, rng, [item for item in destinations
                                                                    if item.role == ROLE_EXIT], travel)
    if not lanes:
        return _Attempt(grid, [], [], list(request.captures), (), math.inf, 0.0, ("no lane joins the two bases",))
    if is_trail_web(request):
        return _run_purpose_attempt(grid, request, lanes, destinations, rng)
    branches: list[tuple[Cell, ...]]
    unreachable: list[Point]
    branches, unreachable = plan_branches(grid, request, lanes)
    routes: list[tuple[Cell, ...]] = lanes + branches
    trails: list[tuple[Cell, ...]] = plan_trails(grid, request, routes) if request.is_trail_mesh else []
    balance_rows: tuple[CaptureBalance, ...]
    spread_ratio: float
    balance_rows, spread_ratio = measure_balance(routes + trails, request, shape)
    # A forest mesh uses the shipped-face rule across every route, not the acyclic lane-graph rule.
    loop_problems: tuple[str, ...] = (find_route_loop_problems(grid, request, routes + trails)
                                      if request.is_trail_mesh else check_loops(routes, len(lanes), request.bases, shape))
    return _Attempt(grid, lanes, branches, unreachable, balance_rows, spread_ratio,
                    measure_mirror_ratio(routes + trails, request.bases, shape),
                    loop_problems, trails)


def _run_purpose_attempt(grid: CoarseGrid, request: LayoutRequest, lanes: list[tuple[Cell, ...]],
                         destinations: tuple[PlannedDestination, ...], rng: np.random.Generator) -> _Attempt:
    shape: tuple[int, int] = grid.base_cost.shape
    purpose: PurposePlan = plan_purpose_routes(grid, request, lanes, destinations, rng)
    # Published exits describe actual roads; unmet requests stay in purpose.unserved for retries and warnings.
    unused_exits: set[PlannedDestination] = {item for item in purpose.unserved if item.role == ROLE_EXIT}
    destinations = tuple(item for item in destinations if item not in unused_exits)
    branches: list[tuple[Cell, ...]] = []
    linked_markers: set[Point] = set()
    for route in purpose.routes:
        if route.ends_at in (PLACE_CAPTURE, PLACE_REINFORCEMENT) and route.serves[-1].position not in linked_markers:
            branches.append(route.cells)
            linked_markers.add(route.serves[-1].position)
    unreachable: list[Point] = [item.position for item in purpose.unserved if item.kind == PLACE_CAPTURE]
    network: list[tuple[Cell, ...]] = lanes + [route.cells for route in purpose.routes]
    balance_rows: tuple[CaptureBalance, ...]
    spread_ratio: float
    balance_rows, spread_ratio = measure_balance(network, request, shape)
    # Purpose routes may form cells; their geometry and exits are judged with the same rule as review.
    return _Attempt(grid, lanes, branches, unreachable, balance_rows, spread_ratio,
                    measure_mirror_ratio(network, request.bases, shape),
                    find_route_loop_problems(grid, request, network), purpose=purpose,
                    destinations=destinations)


def is_trail_web(request: LayoutRequest) -> bool:
    """A trail mesh whose learned purpose profile has a painted trail network is planned as purpose routes."""
    return (request.is_trail_mesh and request.purpose_profile is not None
            and request.purpose_profile.has_trail_network)


def plan_layout(terrain: Terrain, request: LayoutRequest) -> LayoutPlan:
    """Seeded plan; reseeds the bend noise until loops, balance and mirroring pass, else keeps the best attempt."""
    best: _Attempt | None = None
    # Its spread is the cost list_lane_crossing_warnings names when the chosen plan's lanes share a crossing.
    best_separate_attempt: _Attempt | None = None
    attempts: int = 0
    # The walks are a property of the ground, not of the bend noise, so every attempt shares them.
    travel: BaseTravel = measure_base_travel(terrain, request)
    # Without a trail web each noise seed is tried with lanes by way of the lane captures (the roads plan_markers
    # predicted), then with lanes through the seeded waypoints alone, which suit captures placed by hand.
    walk_choices: tuple[BaseTravel | None, ...] = (travel,) if is_trail_web(request) else (travel, None)
    for seed_number, walks in itertools.product(range(1, PLAN_ATTEMPTS + 1), walk_choices):
        attempts += 1
        attempt: _Attempt = _run_attempt(terrain, request,
                                         request.seed + (seed_number - 1) * SEED_STRIDE_PER_ATTEMPT, walks)
        if terrain.crossings and has_lane_per_crossing(attempt.grid, attempt.lanes):
            if best_separate_attempt is None or attempt.rank() < best_separate_attempt.rank():
                best_separate_attempt = attempt
        if attempt.is_acceptable():
            best = attempt
            break
        if best is None or attempt.rank() < best.rank():
            best = attempt
    assert best is not None, "planning runs at least one attempt"
    separate_spread_ratio: float | None = (best_separate_attempt.spread_ratio if best_separate_attempt is not None
                                           else None)
    return _finish_plan(terrain, request, best, attempts, separate_spread_ratio)


def _build_purpose_route(request: LayoutRequest, route: PurposeRoute, seed: int,
                         climb_mask: np.ndarray, pocket_ground: np.ndarray | None) -> Route:
    """A Route for a purpose trail: secondary trails are branches, the rest trails; a trail to a marker or a landmark
    site ends exactly on it, and one ending at
    another place runs on its painted width past it: a painted trail's round, ragged tip leaves its skeleton's dead end
    up to that far short (a narrow minor trail's ran 80 units short on a small knoll), outside a pocket or overlook the
    trail was led to. Inside a clearing's open disk or an overlook's reach it is painted but not carved, and only its
    paint runs on past the place (Route.uncarved_end, Route.painted_tip; into a clearing only as far as the census
    still reads it, measure_clearing_overrun_world): carving roughens the ground beside the bed,
    which the census reads as heap, so a bed into the clearing ate its open ground round the tip and left an
    unlabelled dead end (Endor seed 0, Yavin seed 2; a carved overrun did the same), and a bed onto an overlook cut
    its top (Yavin seed 0 route 20: rise 11.4 before the road, 6.6 after the carve). Not past a pond's shore point
    onto a bank over the climb limit (climb_mask): the graded end would climb it, and the shore point already lies
    within the census's shore reach of the water. A pocket's overrun stays, since its enclosure lies past the anchor
    and a short tip serves none, but only over ground the census reads as the pocket (pocket_ground,
    measure_pocket_overrun_world)."""
    width_ratio: float = measure_tier_width_ratio(request.purpose_profile, route.tier)
    is_marker_end: bool = route.ends_at in (PLACE_CAPTURE, PLACE_REINFORCEMENT, PLACE_PAD, DESTINATION_LANDMARK)
    end: Point = route.serves[-1].position if is_marker_end and route.serves else to_world(route.cells[-1])
    is_place_end: bool = not is_marker_end and route.ends_at != ROUTE_END_ROAD and len(route.cells) > 1
    uncarved_end: PlannedDestination | None = None
    painted_tip: Point | None = None
    if is_place_end:
        last_step: np.ndarray = np.subtract(to_world(route.cells[-1]), to_world(route.cells[-2]))
        direction: np.ndarray = last_step / float(np.linalg.norm(last_step))
        overrun_world: float = request.trail_width_world * width_ratio
        if route.ends_at == PLACE_CLEARING:
            overrun_world = measure_clearing_overrun_world(end, direction, route.serves[-1], overrun_world)
        if route.ends_at == PLACE_POCKET:
            overrun_world = measure_pocket_overrun_world(end, direction, pocket_ground, overrun_world)
        overrun_end: Point = tuple(np.add(end, direction * overrun_world).tolist())
        is_onto_pond_bank: bool = (route.ends_at == PLACE_POND
                                   and bool(climb_mask[to_cell(overrun_end, climb_mask.shape)]))
        if route.ends_at in (PLACE_CLEARING, PLACE_OVERLOOK):
            uncarved_end = route.serves[-1]
            painted_tip = overrun_end if overrun_world > 0 else None
        elif not is_onto_pond_bank:
            end = overrun_end
    start: Point = (request.bases[route.serves[0].base_index] if route.serves and route.serves[0].role == ROLE_EXIT
                    else to_world(route.cells[0]))
    points: tuple[Point, ...] = smooth_route_points(route.cells, start, end, seed)
    return Route("branch" if route.tier == TIER_SECONDARY else "trail", route.cells, points,
                 measure_polyline_world(points), route.ends_at, width_ratio, route.tier, uncarved_end,
                 painted_tip)


def measure_pocket_overrun_world(end: Point, direction: np.ndarray, pocket_ground: np.ndarray | None,
                                 overrun_world: float) -> float:
    """How far a trail's paint runs on past end along the unit direction into a pocket: overrun_world, cut short at
    the last vertex step whose ground within POCKET_TIP_SIDE_TOLERANCE_VERTICES reads as the pocket (pocket_ground);
    None keeps the full overrun. The census reads a pocket where its ring is mostly blocked, ground that narrows past
    the anchor where the walls part: Endor seed 0's spur ran a full width on, and its dead end, one vertex off the
    centre line, read ring-blocked 0.46."""
    if pocket_ground is None:
        return overrun_world
    reach: int = POCKET_TIP_SIDE_TOLERANCE_VERTICES
    reached_world: float = 0.0
    for along_world in np.arange(shaping.CELL, overrun_world + shaping.CELL, shaping.CELL):
        step_world: float = min(float(along_world), overrun_world)
        x_world, y_world = np.add(end, direction * step_world)
        row: int = round(y_world / shaping.CELL)
        col: int = round(x_world / shaping.CELL)
        nearby: np.ndarray = pocket_ground[max(row - reach, 0):row + reach + 1, max(col - reach, 0):col + reach + 1]
        if not nearby.all():
            return reached_world
        reached_world = step_world
    return reached_world


def measure_clearing_overrun_world(end: Point, direction: np.ndarray, clearing: PlannedDestination,
                                   overrun_world: float) -> float:
    """How far a trail's paint runs on past end along the unit direction into clearing: overrun_world, cut short
    where it would leave the ground the census reads as the clearing (open CLEARING_MIN_OPEN_RADIUS_WORLD within
    CLEARING_SEARCH_RADIUS_WORLD of a trail node). Open radius falls at most a unit per unit away from the middle,
    whose open radius is reach_world, so that ground reaches served_world from the middle at least. A full overrun
    from a planning cell already past a small clearing's middle left an unlabelled dead end (temperate replay:
    open radius 215 at the middle, 80 at the tip)."""
    served_world: float = clearing.reach_world - CLEARING_MIN_OPEN_RADIUS_WORLD + CLEARING_SEARCH_RADIUS_WORLD
    offset: np.ndarray = np.subtract(end, clearing.position)
    along_world: float = float(offset @ direction)
    # The tip end + s * direction stays within served_world of the middle for s up to the far root.
    discriminant: float = along_world ** 2 - (float(offset @ offset) - served_world ** 2)
    if discriminant < 0:
        return 0.0  # The line past end never comes within served_world of the middle: no paint runs on.
    return float(np.clip(-along_world + math.sqrt(discriminant), 0.0, overrun_world))


def smooth_lane_by_captures(request: LayoutRequest, cells: tuple[Cell, ...], seed: int) -> tuple[Point, ...]:
    """A trail web lane's points (smooth_route_points) pinned exactly on each capture it was routed by
    (route_lanes_by_captures): smoothing a lane in one piece cuts the corner at its capture and leaves the capture off
    the painted lane."""
    lane_world: np.ndarray = np.array([to_world(cell) for cell in cells])
    pins: list[tuple[int, Point]] = []
    for capture in request.captures:
        offsets_world: np.ndarray = np.hypot(lane_world[:, 0] - capture[0], lane_world[:, 1] - capture[1])
        nearest: int = int(np.argmin(offsets_world))
        if offsets_world[nearest] <= MARKER_REACH_WORLD and 0 < nearest < len(cells) - 1:
            pins.append((nearest, capture))
    stops: list[tuple[int, Point]] = [(0, request.bases[0]), *sorted(pins), (len(cells) - 1, request.bases[1])]
    points: list[Point] = [request.bases[0]]
    for leg, ((start_index, start), (end_index, end)) in enumerate(zip(stops, stops[1:])):
        points.extend(smooth_route_points(cells[start_index:end_index + 1], start, end, seed + leg)[1:])
    return tuple(points)


def _build_routes(request: LayoutRequest, chosen: _Attempt, pocket_ground: np.ndarray | None) -> list[Route]:
    """The chosen attempt's lanes, then its capture branches, purpose trails or objective mesh trails."""
    lane_ratio: float = measure_tier_width_ratio(request.purpose_profile, TIER_MAIN) if is_trail_web(request) else 1.0
    built: list[Route] = []
    for index, cells in enumerate(chosen.lanes):
        points: tuple[Point, ...] = (smooth_lane_by_captures(request, cells, request.seed + index)
                                     if is_trail_web(request) else
                                     smooth_route_points(cells, request.bases[0], request.bases[1],
                                                         request.seed + index))
        built.append(Route("lane", cells, points, measure_polyline_world(points), "base", lane_ratio))
    if chosen.purpose is not None:
        lane_count: int = len(built)
        built.extend(_build_purpose_route(request, route, request.seed + lane_count + index, chosen.grid.climb_mask,
                                          pocket_ground)
                     for index, route in enumerate(chosen.purpose.routes))
        return built
    for cells in chosen.branches:
        capture: Point = min(request.captures, key=lambda point: math.dist(point, to_world(cells[-1])))
        points = smooth_route_points(cells, to_world(cells[0]), capture, request.seed + len(built))
        built.append(Route("branch", cells, points, measure_polyline_world(points), "capture", tier=TIER_SECONDARY))
    for cells in chosen.trails:
        points = smooth_route_points(cells, to_world(cells[0]), to_world(cells[-1]), request.seed + len(built))
        built.append(Route("trail", cells, points, measure_polyline_world(points), "objective", tier=TIER_MINOR))
    return built


def _list_unserved_warnings(unserved: tuple[PlannedDestination, ...], walls: tuple[str, ...]) -> list[str]:
    """One warning per unserved kind, naming the walls that kept trails from them (describe_unserved_wall)."""
    walls_by_kind: dict[str, Counter[str]] = {}
    for destination, wall in zip(unserved, walls, strict=True):
        walls_by_kind.setdefault(destination.kind, Counter())[wall] += 1
    return [f"No trail could reach {sum(kind_walls.values())} planned {kind.replace('_', ' ')} destination(s) "
            f"(blocked by {'; '.join(f'{wall} x{count}' for wall, count in kind_walls.items())}; see destinations' "
            "blocked_by): open that wall, shape a way in or reseed" for kind, kind_walls in walls_by_kind.items()]


@dataclass(frozen=True)
class ClimbStretch:
    """A run of a planned road over the climb limit: its steepest vertex and its first and last planning cells."""
    max_slope_degrees: float
    start: Point
    end: Point


def list_climb_stretches(grid: CoarseGrid, cells: tuple[Cell, ...]) -> list[ClimbStretch]:
    stretches: list[ClimbStretch] = []
    for is_climb, run in itertools.groupby(cells, key=lambda cell: bool(grid.climb_mask[cell])):
        if not is_climb:
            continue
        run_cells: list[Cell] = list(run)
        steepest_degrees: float = max(float(grid.touching_slope_degrees[cell]) for cell in run_cells)
        stretches.append(ClimbStretch(steepest_degrees, to_world(run_cells[0]), to_world(run_cells[-1])))
    return stretches


def list_climb_warnings(grid: CoarseGrid, routes: Sequence[Route]) -> list[str]:
    """One warning per planned road over the climb limit, naming its steepest stretches: roads keep under the limit
    wherever the ground allows (build_coarse_grid), so each stretch is ground with no gentler way, never a silent
    excess."""
    limit_degrees: float = slope_map.threshold_degrees()
    warnings: list[str] = []
    if not grid.is_climb_limited:
        warnings.append(f"No way between the bases stays under the {limit_degrees:.2f}-degree climb limit, so roads "
                        f"ran on the {MAX_ROAD_SLOPE_DEGREES:g}-degree road limit; open a valley between the bases")
    for index, route in enumerate(routes):
        stretches: list[ClimbStretch] = sorted(list_climb_stretches(grid, route.cells),
                                               key=lambda stretch: -stretch.max_slope_degrees)
        if not stretches:
            continue
        named: str = "; ".join(f"{stretch.max_slope_degrees:.1f} degrees from {list(map(round, stretch.start))} to "
                               f"{list(map(round, stretch.end))}"
                               for stretch in stretches[:MAX_NAMED_CLIMB_STRETCHES])
        warnings.append(f"Road {index} ({route.kind}) climbs over the {limit_degrees:.2f}-degree climb limit where no "
                        f"gentler way exists: {named}; soften that ground or move the marker it serves")
    return warnings


def list_exit_shortfall_warnings(request: LayoutRequest, destinations: tuple[PlannedDestination, ...],
                                 unserved: tuple[PlannedDestination, ...] = (),
                                 closed_openings: Sequence[Sequence[str]] = ()) -> list[str]:
    """A warning per base left by fewer exits than the reference's fewest: exits are only bearings a road can leave
    by under the climb limit (choose_base_exits), so a base hemmed in by massifs gets fewer, said aloud, naming the
    base's openings no walk leaves by (closed_openings, per base, from describe_closed_exit_openings)."""
    if not has_base_exits(request):
        return []
    fewest: int = (request.approach_count_range or request.purpose_profile.corridor_base_exit_range)[0]
    warnings: list[str] = []
    for base_index, base in enumerate(request.bases):
        count: int = sum(item.role == ROLE_EXIT and item.base_index == base_index and item not in unserved
                         for item in destinations)
        if count >= fewest:
            continue
        closed: Sequence[str] = closed_openings[base_index] if base_index < len(closed_openings) else ()
        closed_note: str = (f"; openings no walk from the hub reaches: {', '.join(closed)}" if closed else "")
        warnings.append(f"Base {base_index} at {list(map(round, base))} has {count} exits a road can leave by "
                        f"under the climb limit, under the reference's {fewest}{closed_note}; open the ground round "
                        "it or move it")
    return warnings


def describe_closed_exit_openings(terrain: Terrain, grid: CoarseGrid,
                                  request: LayoutRequest) -> tuple[tuple[str, ...], ...]:
    """Per base, each opening (list_exit_openings) no straight stub leaves by and no walk from the hub reaches, as
    its bearing range and the mask that closes it (find_exit_blocking_mask)."""
    shape: tuple[int, int] = grid.base_cost.shape
    open_map: np.ndarray = _find_open_map(grid, request)
    described: list[tuple[str, ...]] = []
    for base in request.bases:
        closed: list[str] = []
        for opening in list_exit_openings(terrain, grid, request, base, open_map):
            has_straight_stub: bool = any(
                not any(grid.blocked[cell] for cell in _list_straight_stub(shape, request, base, bearing)[1:])
                for bearing in opening)
            if has_straight_stub or walk_exit_opening(grid, request, base, opening, grid.blocked) is not None:
                continue
            closed.append(f"bearings {opening[0]:.0f}-{opening[-1]:.0f} degrees "
                          f"(closed by {find_exit_blocking_mask(grid, request, base, opening)})")
        described.append(tuple(closed))
    return tuple(described)


def find_exit_blocking_mask(grid: CoarseGrid, request: LayoutRequest, base: Point, opening: Sequence[float]) -> str:
    """The first of build_coarse_grid's blocking masks (EXIT_BLOCKED_BY_*) whose removal alone lets a walk from the
    hub reach the opening; EXIT_BLOCKED_BY_SEVERAL when no single one does."""
    crossing: np.ndarray = (grid.crossing_mask if grid.crossing_mask is not None
                            else np.zeros(grid.blocked.shape, dtype=bool))
    named: tuple[tuple[str, np.ndarray], ...] = (
        (EXIT_BLOCKED_BY_CLIMB, grid.climb_mask),
        (EXIT_BLOCKED_BY_POND_KEEP_OFF, grid.keep_off_mask & ~crossing),
        (EXIT_BLOCKED_BY_ROAD_SLOPE, (grid.slope_degrees > MAX_ROAD_SLOPE_DEGREES) & ~crossing),
        (EXIT_BLOCKED_BY_PLAYABLE_EDGE, ~grid.play_mask),
        (EXIT_BLOCKED_BY_AVOID, grid.avoid_mask))
    # The grid keeps no water mask of its own: water is what impassable_mask holds beyond the others.
    water: np.ndarray = grid.impassable_mask & ~np.logical_or.reduce([mask for _, mask in named])
    for name, mask in (*named, (EXIT_BLOCKED_BY_WATER, water)):
        if walk_exit_opening(grid, request, base, opening, grid.blocked & ~mask) is not None:
            return name
    return EXIT_BLOCKED_BY_SEVERAL


def _finish_plan(terrain: Terrain, request: LayoutRequest, chosen: _Attempt, attempts: int,
                 separate_spread_ratio: float | None = None) -> LayoutPlan:
    rng: np.random.Generator = np.random.default_rng(request.seed)
    routes: list[tuple[Cell, ...]] = chosen.lanes + chosen.branches
    lane_routes: list[Route]
    route_crossings: list[RouteCrossing]
    lane_routes, route_crossings = snap_routes_to_crossings(_build_routes(request, chosen, terrain.pocket_ground),
                                                            terrain.crossings)
    trail_share_ratio: float = measure_trail_share([(route.cells, route.width_ratio) for route in lane_routes],
                                                   chosen.grid.play_mask, request.trail_width_world)
    separators: tuple[Separator, ...] = find_separators(chosen.grid, chosen.lanes)
    chokes: list[Choke] = find_chokes(chosen.grid, chosen.lanes) if chosen.lanes else []
    chokes += list_bridge_chokes(lane_routes, route_crossings, len(chosen.lanes))
    if len(chokes) < request.choke_count:
        chokes += propose_chokes(chosen.grid, request, chosen.lanes, routes, chokes, rng)
    sites: tuple[Point, ...] = ()
    if chosen.purpose is not None:
        sites = chosen.purpose.landmark_sites
    elif routes:
        sites = find_landmark_sites(chosen.grid, request, routes, rng)
    warnings: list[str] = [f"No road reaches the capture at {list(map(round, capture))}; move it or clear the ground"
                           for capture in chosen.unreachable]
    if chosen.purpose is not None:
        warnings.extend(_list_unserved_warnings(chosen.purpose.unserved, chosen.purpose.unserved_walls))
    if len(chokes) < request.choke_count:
        warnings.append(f"Only {len(chokes)} of {request.choke_count} chokes fit clear of markers, junctions, "
                        "other roads and held ground; shape the rest by hand")
    if len(chosen.lanes) < request.lane_count:
        warnings.append(f"Only {len(chosen.lanes)} of {request.lane_count} lanes fit between the bases")
    warnings.extend(list_climb_warnings(chosen.grid, lane_routes))
    warnings.extend(list_exit_shortfall_warnings(
        request, chosen.destinations, chosen.purpose.unserved if chosen.purpose is not None else (),
        describe_closed_exit_openings(terrain, chosen.grid, request) if has_base_exits(request) else ()))
    is_split: bool = is_split_by_channel(chosen.grid, request)
    if is_split:
        lanes_by_crossing: dict[Crossing, list[int]] = group_lanes_by_crossing(lane_routes, route_crossings)
        unused_crossings: list[Crossing] = [crossing for crossing in terrain.crossings
                                            if crossing not in lanes_by_crossing]
        warnings.extend(list_lane_crossing_warnings(
            lane_routes, route_crossings, request.lane_count, terrain.crossings, separate_spread_ratio,
            describe_sealed_crossings(chosen.grid, terrain, request, unused_crossings)))
    if request.is_trail_mesh and not is_trail_web(request) and trail_share_ratio < request.trail_share_ratio:
        warnings.append(f"Trail mesh reached a dirt share of {trail_share_ratio:.1%}, under the {request.trail_share_ratio:.0%} "
                        f"target, with {len(chosen.trails)} trails; place more captures or pads to connect, or widen the trails")
    # A trail web's lanes run by way of the captures (route_lanes_by_captures) rather than ending branches at them.
    lane_mask: np.ndarray = _route_mask(chosen.grid.base_cost.shape, chosen.lanes)
    has_capture_lane: bool = (any(route.ends_at == PLACE_CAPTURE for route in lane_routes)
                              or any(_is_served(lane_mask, PlannedDestination(PLACE_CAPTURE, capture,
                                                                              MARKER_REACH_WORLD, ROLE_REQUIRED))
                                     for capture in request.captures))
    checks: LayoutChecks = LayoutChecks(
        not chosen.loop_problems, chosen.loop_problems, has_capture_lane,
        all(separator.is_landform for separator in separators), chosen.spread_ratio <= BALANCE_TOLERANCE_RATIO,
        chosen.spread_ratio, chosen.mirror_ratio, chosen.mirror_ratio <= MAX_MIRROR_RATIO)
    network_shape: NetworkShape | None = None
    if is_trail_web(request):
        painted: np.ndarray = rasterize_route_widths([(route.cells, route.width_ratio) for route in lane_routes],
                                                     chosen.grid.play_mask.shape, request.trail_width_world)
        network_shape = measure_network_shape([route.cells for route in lane_routes], painted, chosen.grid.play_mask)
    return LayoutPlan(tuple(lane_routes), separators, tuple(chokes), sites, chosen.capture_balance, checks,
                      attempts, tuple(warnings), trail_share_ratio, network_shape, chosen.destinations,
                      chosen.purpose.unserved if chosen.purpose is not None else (), tuple(route_crossings), is_split,
                      chosen.purpose.mesh if chosen.purpose is not None else None,
                      chosen.purpose.unserved_walls if chosen.purpose is not None else ())


def group_lanes_by_crossing(routes: Sequence[Route], route_crossings: Sequence[RouteCrossing]
                            ) -> dict[Crossing, list[int]]:
    """The lane route indices crossing each bridge or ford that a lane crosses."""
    lanes_by_crossing: dict[Crossing, list[int]] = {}
    for route_crossing in route_crossings:
        if routes[route_crossing.route_index].kind == "lane":
            lanes_by_crossing.setdefault(route_crossing.crossing, []).append(route_crossing.route_index)
    return lanes_by_crossing


def list_lane_crossing_warnings(routes: Sequence[Route], route_crossings: Sequence[RouteCrossing],
                                lane_count: int, crossings: Sequence[Crossing] = (),
                                separate_spread_ratio: float | None = None,
                                sealed_crossings: Mapping[Crossing, str] | None = None) -> list[str]:
    """Warnings for a channel-split map: lanes that share one crossing (both lanes crossed deck 62 with no
    warning), and lanes left without a crossing of their own, naming the crossings no lane uses and, when a plan with
    a lane on each crossing was tried (separate_spread_ratio), its team spread: an earlier desert test's lanes shared deck 3
    because the plan using deck 13 too came out 19.8% unfair. An unused crossing in sealed_crossings
    (describe_sealed_crossings) gets its seal named instead, as no capture move lets a lane reach it."""
    lanes_by_crossing: dict[Crossing, list[int]] = group_lanes_by_crossing(routes, route_crossings)
    warnings: list[str] = [f"{len(lanes)} lanes share {crossing.describe()}; give each lane its own crossing"
                           for crossing, lanes in lanes_by_crossing.items() if len(lanes) > 1]
    if len(lanes_by_crossing) >= lane_count:
        return warnings
    shortfall: str = (f"A stored river or canyon parts the bases' ground and {len(lanes_by_crossing)} bridge(s) "
                      f"cross it for {lane_count} lanes")
    unused_crossings: list[Crossing] = [crossing for crossing in crossings if crossing not in lanes_by_crossing]
    if not unused_crossings:
        warnings.append(f"{shortfall}; place_bridge the rest (suggested_crossings), then plan again")
        return warnings
    seals: Mapping[Crossing, str] = sealed_crossings or {}
    warnings.extend(f"{shortfall}; {seals[crossing]}" for crossing in unused_crossings if crossing in seals)
    unused: list[str] = [crossing.describe() for crossing in unused_crossings if crossing not in seals]
    if not unused:
        return warnings
    cost: str = ("" if separate_spread_ratio is None else
                 f" (the best plan with a lane on each crossing had a {separate_spread_ratio:.1%} team spread; "
                 f"apply_layout takes under {MAX_APPLY_BALANCE_SPREAD_RATIO:.0%})")
    verb: str = "stands" if len(unused) == 1 else "stand"
    warnings.append(f"{shortfall}; {', '.join(unused)} {verb} unused{cost}: move the captures so a fair lane reaches "
                    "it, or place_bridge nearer the line between the bases (suggested_crossings), then plan again")
    return warnings


def find_seal_cell(wall: np.ndarray, cut_off: np.ndarray, beyond: np.ndarray) -> Cell | None:
    """Where the thinnest stretch of wall parting the cut_off region from the beyond region starts: the wall cell
    bordering cut_off nearest to beyond; None when cut_off borders no wall or nothing lies beyond."""
    border: np.ndarray = relief_raster.grow_mask(cut_off, 1) & wall
    if not border.any() or not beyond.any():
        return None
    distances_cells: np.ndarray = np.where(border, relief_raster.measure_distance_cells(beyond), np.inf)
    row: int
    col: int
    row, col = np.unravel_index(int(np.argmin(distances_cells)), wall.shape)
    return int(row), int(col)


def _describe_blocked_cell(grid: CoarseGrid, cell: Cell) -> str:
    """Why a road cannot pass a blocked planning cell, in build_coarse_grid's order of its masks."""
    if not grid.play_mask[cell]:
        return "the playable edge"
    if grid.avoid_mask[cell]:
        return "an avoid area"
    if grid.keep_off_mask[cell]:
        return "a pond's keep-off ring"
    return (f"ground over the climb limit ({grid.touching_slope_degrees[cell]:.1f} degrees against "
            f"{slope_map.threshold_degrees():.2f})")


def describe_sealed_crossings(grid: CoarseGrid, terrain: Terrain, request: LayoutRequest,
                              crossings: Sequence[Crossing]) -> dict[Crossing, str]:
    """For each of crossings that joins no base to the other on its own (every other crossing closed), a sentence
    naming the base its far bank is cut off from and where the seal is thinnest. an earlier forest test deck 4 stood unused in
    every plan: its east strip ended in a 24-unit step, yet the warning said to move the captures."""
    shape: tuple[int, int] = grid.blocked.shape
    channel: np.ndarray = grid.channel_mask | rasterize_touching(terrain.water_mask, shape)
    hubs: list[np.ndarray] = [_hub_mask(shape, base, BASE_HUB_RADIUS_WORLD) for base in request.bases]
    seals: dict[Crossing, str] = {}
    for crossing in crossings:
        strip: np.ndarray = rasterize_crossings((crossing,), shape)
        closed: np.ndarray = grid.blocked | (channel & ~strip)
        labels: np.ndarray
        labels, _ = relief_raster.label_components(~closed | np.logical_or.reduce(hubs))
        strip_labels: set[int] = set(labels[strip].tolist()) - {0}
        base_labels: list[set[int]] = [set(labels[hub].tolist()) - {0} for hub in hubs]
        unreached: list[int] = [index for index, labels_of_base in enumerate(base_labels)
                                if not strip_labels & labels_of_base]
        # A strip with no open cell is no crossing this test can read; one reaching both bases is not sealed.
        if not strip_labels or not unreached:
            continue
        cut_off_base: int = unreached[0]
        seal: Cell | None = find_seal_cell(closed & ~channel, np.isin(labels, list(strip_labels)),
                                           np.isin(labels, list(base_labels[cut_off_base])))
        where: str = ("" if seal is None else
                      f", sealed at {list(map(round, to_world(seal)))} by {_describe_blocked_cell(grid, seal)}")
        seals[crossing] = (f"{crossing.describe()} leads to ground cut off from the base at "
                           f"{list(map(round, request.bases[cut_off_base]))}{where}: open that seal, or place_bridge "
                           "where both banks reach a base (suggested_crossings), then plan again")
    return seals


def has_lane_per_crossing(grid: CoarseGrid, lanes: list[tuple[Cell, ...]]) -> bool:
    """Whether every lane runs over a crossing strip no other lane runs over (strips labelled as plan_lanes
    reserves them)."""
    if grid.crossing_mask is None or not lanes:
        return False
    labels: np.ndarray
    labels, _ = relief_raster.label_components(grid.crossing_mask)
    strips_by_lane: list[set[int]] = [{int(labels[cell]) for cell in lane if labels[cell]} for lane in lanes]
    strip_total: int = sum(len(strips) for strips in strips_by_lane)
    return all(strips_by_lane) and strip_total == len(set().union(*strips_by_lane))


def is_split_by_channel(grid: CoarseGrid, request: LayoutRequest) -> bool:
    """Whether a stored river or canyon channel alone, bridges closed, parts the bases' playable ground."""
    assert grid.channel_mask is not None, "build_coarse_grid sets the channel mask"
    if not grid.channel_mask.any() or not can_join_bases(~grid.play_mask, request):
        return False
    return not can_join_bases(~grid.play_mask | grid.channel_mask, request)


def snap_routes_to_crossings(routes: list[Route], crossings: tuple[Crossing, ...]
                             ) -> tuple[list[Route], list[RouteCrossing]]:
    """routes with each crossing of a bridge laid straight along its centre line, foot to foot (lay_along_crossing),
    and the crossings: a road routed over the bridge's strip still wanders across it once smoothed, and off the deck
    it would run into the channel beside the causeway."""
    snapped: list[Route] = []
    found: list[RouteCrossing] = []
    for index, route in enumerate(routes):
        points: tuple[Point, ...] = route.points
        spans: list[tuple[Point, Point]] = []
        for crossing in list_crossed_crossings(points, crossings):
            run: tuple[int, int] | None = find_crossing_run(points, crossing)
            if run is None:
                continue
            first, last = run
            leg: tuple[Point, ...] = lay_along_crossing(points[first], points[last], crossing)
            points = points[:first] + leg + points[last + 1:]
            spans.append((leg[0], leg[-1]))
            found.append(RouteCrossing(index, crossing))
        snapped.append(replace(route, points=points, length_world=measure_polyline_world(points),
                               crossing_spans=tuple(spans)))
    return snapped, found


def list_crossed_crossings(points: tuple[Point, ...], crossings: tuple[Crossing, ...]) -> list[Crossing]:
    """The crossings whose strips points cross (find_crossing_run), less any whose run encloses another's: such a
    road ran beside that strip's long ramps on both banks and crossed on the inner deck. Snapping onto the outer strip
    erased the inner leg yet listed both."""
    runs: dict[Crossing, tuple[int, int]] = {}
    for crossing in crossings:
        run: tuple[int, int] | None = find_crossing_run(points, crossing)
        if run is not None:
            runs[crossing] = run
    return [crossing for crossing, run in runs.items()
            if not any(_encloses_run(run, other_run) for other_run in runs.values())]


def _encloses_run(outer: tuple[int, int], inner: tuple[int, int]) -> bool:
    return outer != inner and outer[0] <= inner[0] and inner[1] <= outer[1]


def find_crossing_run(points: tuple[Point, ...], crossing: Crossing) -> tuple[int, int] | None:
    """The first and last of ``points`` on the crossing's strip (CROSSING_SNAP_MARGIN_WORLD wider each way) when
    they lie either side of its middle, so the road crosses it; None when it only touches the strip or misses it."""
    start: np.ndarray = np.asarray(crossing.start)
    along_unit: np.ndarray = np.subtract(crossing.end, crossing.start)
    length_world: float = float(np.linalg.norm(along_unit))
    along_unit /= length_world
    offsets: np.ndarray = np.asarray(points) - start
    along_world: np.ndarray = offsets @ along_unit
    across_world: np.ndarray = offsets @ np.array((-along_unit[1], along_unit[0]))
    is_on_strip: np.ndarray = ((np.abs(across_world) <= crossing.width_world * HALF_RATIO + CROSSING_SNAP_MARGIN_WORLD)
                               & (along_world >= -CROSSING_SNAP_MARGIN_WORLD)
                               & (along_world <= length_world + CROSSING_SNAP_MARGIN_WORLD))
    on_strip: np.ndarray = np.flatnonzero(is_on_strip)
    if not len(on_strip):
        return None
    first: int = int(on_strip[0])
    last: int = int(on_strip[-1])
    middle_world: float = length_world * HALF_RATIO
    if (along_world[first] - middle_world) * (along_world[last] - middle_world) >= 0:
        return None
    return first, last


def lay_along_crossing(entry: Point, exit_point: Point, crossing: Crossing) -> tuple[Point, ...]:
    """The crossing's centre line from the foot on entry's side to the other, with collinear points at most
    CROSSING_LEG_MAX_SPACING_WORLD apart so the stored spline stays on the axis. The whole run, ramps too: a road meeting
    the strip midway would climb onto a ramp across its graded side."""
    start_to_end: np.ndarray = np.subtract(crossing.end, crossing.start)
    is_entered_at_start: bool = (float(np.subtract(entry, crossing.start) @ start_to_end)
                                 <= float(np.subtract(exit_point, crossing.start) @ start_to_end))
    first_foot: Point = crossing.start if is_entered_at_start else crossing.end
    last_foot: Point = crossing.end if is_entered_at_start else crossing.start
    count: int = max(1, math.ceil(math.dist(first_foot, last_foot) / CROSSING_LEG_MAX_SPACING_WORLD))
    fractions: np.ndarray = np.linspace(0.0, 1.0, count + 1)
    leg: np.ndarray = np.asarray(first_foot) + np.outer(fractions, np.subtract(last_foot, first_foot))
    return tuple((float(x), float(y)) for x, y in leg)
