"""Look-first relief synthesis (W13/W14/W15-relief, R5a massifs): a handful of discrete rock massifs with valleys
between them, lumps on the massifs, soft swells on the open ground, plus rolling ground (a billow band beyond the
playable edge and whole mounds inside it) or massif aprons for the rolling flanks.

Owns turning a ReliefProfile and a seed into new heights: massif layout and its valley skeleton (backing massifs and
asked separator heaps round base sites), massif bodies, piles of domes on them, the rolling ground or aprons, the
open-ground swell and trend, and the solves (band energies, band and mound amplitude, mound density, apron flank slope
and width, open-ground slope), and lone heaps drawn as one massif over a given footprint (shape_landform's heap kind)
or along an arc (fit_base_approaches' separators). It never reads reference heights, only the profile's numbers, so
nothing is copied, tiled or remapped. Measuring profiles lives in
relief_profile; writing documents in tededit.agent.tools_relief.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from statistics import NormalDist

import numpy as np

from tededit import shaping, slope_rule, terrain_noise
from . import relief_profile, relief_raster
from .relief_profile import (EVENNESS_INNER_MAX_RADIUS_RATIO, EVENNESS_OUTER_MIN_RADIUS_RATIO, FINE_BAND_SCALE_WORLD,
                             FLOOR_LEVEL_TOLERANCE_WORLD, LUMP_BAND_SCALE_WORLD, MASSIF_MIN_HECTARES,
                             OPEN_GROUND_CLEARANCE_STEPS, RISE_P90_PERCENT, SQUARE_WORLD_PER_HECTARE, SQUARE_WORLD_PER_KM2, TREND_SCALE_WORLD,
                             ROLLING_SLOPE_MAX_DEGREES, ReliefProfile, is_rolling_slope)

# Massif layout: every massif is a warped super-ellipse whose area and elongation are drawn from the
# learned distributions, seeded by Poisson-disc sampling weighted by the learned evenness. Massifs are forbidden to
# merge: each keeps a valley of MASSIF_GAP_CORRIDOR_RATIO of the learned corridor width plus both massifs' measured
# fringes from every other, so the valleys routes follow exist by construction.
# Between an ellipse (2) and a box: massifs read as blunt bodies, not pills.
SUPER_ELLIPSE_EXPONENT = 2.5
# Massif areas are lognormal through the learned median and 90th percentile (the normal's 90th-percentile z-score).
AREA_P90_Z_SCORE = 1.2816
# No massif is drawn larger than this multiple of the learned 90th-percentile area (a construction invariant
# shape_reference_relief also checks on the result).
MAX_MASSIF_AREA_P90_RATIO = 1.5
# Elongations spread around the learned median by this log standard deviation.
MASSIF_ELONGATION_LOG_SD = 0.25
# Bent massifs: a massif's axis may be a circular arc instead of a straight line. Straight-axis massifs
# already read a net spine bend (massif_shape) of STRAIGHT_AXIS_NET_BEND_DEGREES from the warp and roughness: the mean
# of generate_relief over seeds 0-7 on the Hoth, Dantooine, Endor and Tatooine profiles (20.4, 21.0, 21.7, 13.3). Only
# a reference bending more than BENT_MASSIF_MIN_STRAIGHT_RATIO times that gets arcs. The 24 shipped land skirmish maps
# read 19 to 276; the ratio puts the cut in their widest gap, between Dantooine's 69 and Saleucami's 84, so Hoth
# (123) bends and Endor (65) and Tatooine (51) keep straight massifs with margin.
STRAIGHT_AXIS_NET_BEND_DEGREES = 19.0
BENT_MASSIF_MIN_STRAIGHT_RATIO = 4.0
# Drawn arc bend over the learned (measured) one, set on Hoth seeds 0-7: the measure reads the spine between points a
# body half-width in from each tip, and small massifs read no bend at all, so a drawn arc measures less than its full
# turn; most draws then stop at the length limit below.
MASSIF_BEND_DRAW_RATIO = 1.6
# A drawn super-ellipse's spine slenderness (massif_shape: spine length squared over area) over its axis ratio:
# 1.39 on unwarped shapes of ratio 1.5 to 4. The axis alone would give 4 / area factor
# (1.18); the spine runs on from the axis ends to the outline's corners.
SLENDERNESS_PER_ELONGATION_RATIO = 1.39
# Each bent massif's arc spreads around the learned bend by this log standard deviation, turning either way.
MASSIF_BEND_LOG_SD = 0.35
# An arc bends no further than this (its tips would meet), and its inner side keeps at least this radius of open
# ground round its centre of curvature: find_massifs' joining and the body's foot softening fill a tighter bay, and
# the arc then measures as a straight blob (Hoth seed 1: a 164-degree arc with a 0.5-minor inner radius read 17).
MAX_MASSIF_BEND_DEGREES = 270.0
MIN_ARC_INNER_RADIUS_WORLD = 150.0
MASSIF_GAP_CORRIDOR_RATIO = 0.75
# Minimum neck allowance is a quarter of the measured median corridor, plus both 60-unit shoulders.
# Treating the median as a minimum squeezed the learned area distribution into boundary fragments.
MEASURED_GAP_CORRIDOR_RATIO = 0.25
# How far relief_profile.find_massifs (outcrops joined by a 150-unit low-pass) reads a generated massif past its drawn
# cells, per side; without it two massifs a corridor apart measured as one (Felucia).
MEASURED_FRINGE_WORLD = 60.0
# Seeds stand at least this share of the even spacing sqrt(region area / count) apart.
MASSIF_SEED_SPACING_RATIO = 0.6
MASSIF_SEED_ATTEMPTS_PER_MASSIF = 30
# Retaining a measured footprint needs more candidate sites than accepting a clipped boundary fragment.
MEASURED_SEED_ATTEMPTS_PER_MASSIF = 100
# A sampled footprint is an area, not a radius: reject sites losing more than 15% at the boundary.
MIN_MASSIF_KEPT_AREA_RATIO = 0.85
# A learned evenness of almost 0 (Utapau 0.001) still leaves the centre this much seed weight, so a small region
# whose every cell is central can hold a massif.
MIN_SEED_WEIGHT_RATIO = 0.05
# Seed weights alone left Endor's laid-out massifs at 0.31-1.04 of its 0.866 evenness (inner third over outer third,
# relief_profile.measure_evenness_ratio) over seeds 0-7, and an earlier run River then cut the middle further (a review gap
# 2a). So the seeded massifs are drawn again, at most this many times in all, while the layout's evenness departs
# more than this ratio from the learned one; a redraw scales the inner seed weight after each massif by learned over
# placed evenness, no further than this ceiling. Each draw costs a whole placement (about 30 s on a 300-cell
# measured profile), so the redraws stay few.
MASSIF_EVENNESS_ATTEMPTS = 3
MASSIF_EVENNESS_TOLERANCE_RATIO = 0.25
MAX_SEED_WEIGHT_RATIO = 3.0
# A prime stride, so redraw seeds never land on a neighbouring seed's layout stream.
MASSIF_EVENNESS_RETRY_SEED_STEP = 7919
# A massif too close to another shrinks by this area ratio, at most this many times, and is then dropped.
MASSIF_SHRINK_AREA_RATIO = 0.7
MASSIF_SHRINK_ATTEMPTS = 4
# Nearest massif edge: median 398 world units, quartiles 289/508, on 51 bases across 24 shipped maps.
BASE_YARD_RADIUS_WORLD = 400.0
# 80% of shipped outer bases close within 45 degrees of straight behind; median offset 21 degrees.
BACKING_BEARING_TRIES_DEGREES: tuple[float, ...] = (0.0, 20.0, -20.0, 40.0, -40.0, 60.0, -60.0)
# Losing over half the shape to a yard or region edge leaves no backing seat.
BACKING_MIN_KEPT_AREA_RATIO = 0.5
# Two terrain cells of tolerance for the seated outline's nearest edge beyond the yard.
BACKING_EDGE_TOLERANCE_WORLD = 40.0
# On shipped maps the massif nearest a base stands at the 86th area percentile of its map (median, 51 bases on 24 maps).
BACKING_MASSIF_AREA_PERCENTILE_RATIO = 0.86
# Ring yards: a base whose reference team stands in a ring (agent.base_backing.TeamYard.is_ring) gets
# its yard built as shipped rings are, not as a constant-width wall: the yard floor is a shelf raised by the reference
# team's step, its lobed edge falls away as a scarp, one to three lumpy rim masses stand at its back, and across its
# front opening the shelf runs on past the approach ring as a porch whose own scarp closes the mouth but for one graded
# ramp, the passage out (seat_wrap). Shipped Hoth Team_00 closes 64% of its rays on a 47-unit scarp and 28% on rock
# masses, every ray within 800 yet with an opening 561 wide on its ring; an earlier run constant ring closed 91% on a ridge.
# A ring yard's floor is levelled to its median out to the shelf edge, fading back to the generated ground over this
# run down the scarp. A
# 100-unit fade inside the floor left its rim on the generated apron, where the pads nearest the wall stand: an earlier Hoth test's
# yards then spanned 10-46 units under their structures and sent the rest past 800.
YARD_FLOOR_FADE_WORLD = 40.0
# A ring yard's edge is not a circle (find_regular_shapes reads a drawn circle as a regular arc): it lobes round the
# turn as these cosine harmonics of random phase, to the reference's spread of wall distances, and holds the yard
# radius across the opening and for this taper beyond it. Shipped Hoth Team_00's wall rays read 500 / 550 / 600 at the
# quartiles, and the lobes past the approach ring are bays that leave room for a Heavy Vehicle Factory.
YARD_LOBE_HARMONICS: tuple[int, ...] = (2, 3, 5)
YARD_LOBE_TAPER_DEGREES = 30.0
# On top of the lobes the shelf edge wobbles at these harmonics (periods of 45 down to 15 degrees, under the 25-degree
# window the reference's wobble is read over), each weighted by one over its harmonic, to the reference team's wobble
#.
RING_WOBBLE_HARMONICS: tuple[int, ...] = tuple(range(8, 25))
# The scarp falls the shelf step at this rise over run (24 degrees: past the 16.3-degree Steep limit with room for the
# ground's own relief), its width varying up to this ratio either way round the turn, as shipped Hoth's wall
# thickness varies.
RING_SCARP_SLOPE_RATIO = 0.45
RING_SCARP_WIDTH_SPREAD_RATIO = 0.3
# A shelf lower than a two-cell scarp at that slope would read no Steep, so its step is never less.
RING_MIN_STEP_WORLD = 2 * shaping.CELL * RING_SCARP_SLOPE_RATIO
# The passage ramp falls the step at this rise over run (8 degrees), blending into the porch scarp over this taper
# inside the passage's edges.
RING_RAMP_SLOPE_RATIO = 0.14
RING_RAMP_TAPER_DEGREES = 4.0
# The approach ring reads crossability at its own radius and the region beyond out to its outer probe: off the opening
# the scarp's outer edge stands at least this far past the ring radius, so the ring reads Steep (or a shelf top cut
# off behind the scarp); across the opening the porch edge stands this far past the outer probe, so the ring reads the
# porch, which leads out through the passage, as the one opening.
RING_SCARP_RING_MARGIN_WORLD = 2 * shaping.CELL
# A ray from the marker meets the shelf edge before agent.base_backing.YARD_ENCLOSURE_RADIUS_WORLD (800), two cells
# short of it.
RING_MAX_EDGE_WORLD = 800.0 - 2 * shaping.CELL
# One rim mass per this much of the reference's mass arc, at most RING_MAX_MASSES (shipped Hoth Team_00's two span 60
# and 20 degrees), spaced by this ratio of their arc so they stand apart like the shipped ones.
RING_MASS_ARC_DEGREES = 40.0
RING_MAX_MASSES = 3
RING_MASS_SPACING_RATIO = 0.5
# Behind a rim mass the shelf runs on this far before its scarp: the mass stands on the shelf apart from the scarp
#, yet a ray reads mass and scarp as one thick wall.
RING_MASS_TERRACE_WORLD = 60.0
# seat_wrap reads the playable edge round a walled yard's marker on this many bearings.
YARD_EDGE_BEARING_COUNT = 360
QUARTER_TURN_RADIANS = math.pi / 2.0
CELL_AREA_WORLD = shaping.CELL ** 2
SUPER_ELLIPSE_AREA_FACTOR = (4.0 * math.gamma(1.0 + 1.0 / SUPER_ELLIPSE_EXPONENT) ** 2
                            / math.gamma(1.0 + 2.0 / SUPER_ELLIPSE_EXPONENT))
# Outline roughness: warped noise of this scale and weight on the normalized super-ellipse radius.
MASK_NOISE_SCALE_WORLD = 150.0
MASK_NOISE_OCTAVES = 3
MASK_NOISE_WEIGHT_RATIO = 0.15
MASK_WARP_SCALE_WORLD = 420.0
MASK_WARP_AMPLITUDE_WORLD = 110.0
# Bent massifs (is_bent_relief) take the warp and roughness at these shares: an arc is drawn about a fifth of a
# straight massif's width, and the full warp pinched its narrow body into pieces that measured straight (Hoth seeds
# 0-7: net bend 47 with the full warp, 58 without it, 61 with half the roughness and the inner radius below). The
# chains below kept that: under the full warp their links fell apart (a third of the drawn seeded
# massifs kept one link of three).
BENT_OUTLINE_WARP_RATIO = 0.0
# A lone heap (draw_lone_heap_cells) takes the warp at most at this share of its minor half-width: a 100-unit-wide
# choke flank under the full 110-unit warp sheared up to 170 units off its footprint (arid profile, seed 4).
LONE_HEAP_MAX_WARP_MINOR_RATIO = 0.5
BENT_OUTLINE_ROUGHNESS_RATIO = 0.5
# Ragged ridges: a bent massif is not one clean arc but a
# chain of overlapping straight super-ellipses whose centres follow the arc, each of its own width, a little off the
# arc and turned off its tangent, so joins leave spurs and bays as shipped Hoth's rock bands have. One link per this
# many axis ratios of the massif, two to five links.
CHAIN_LINK_ELONGATION_RATIO = 1.5
MIN_CHAIN_LINKS = 2
MAX_CHAIN_LINKS = 5
# Straight links on a tight arc fill its inside: three links round a 200-degree arc drew a blob. So each link turns
# through at most this much of the arc.
CHAIN_LINK_MAX_TURN_RADIANS = math.radians(60.0)
# Each link's half-length over its even share of the arc: links overlap so the chain stays one piece.
CHAIN_LINK_OVERLAP_RATIO = 1.4
# Link widths spread lognormally by the reference's Steep-body width CV (relief_profile ridge texture), about its log
# standard deviation; lengths by half that.
CHAIN_LENGTH_SPREAD_RATIO = 0.5
# A link centre stands off the arc by up to this share of the half-width, and turns off its tangent by up to this.
CHAIN_ACROSS_JITTER_RATIO = 0.35
CHAIN_HEADING_JITTER_RADIANS = math.radians(20.0)
# A bent massif's crest rises and dips along it (_build_crest_variation) at this scale, by this share of the learned
# crest CV; the peak spread and the lumps carry the rest of it.
CREST_VARIATION_SCALE_WORLD = 500.0
CREST_VARIATION_SHARE_RATIO = 0.5
# Massif body: rises from the edge over the learned flank width (no narrower than this) to a plateau; the foot is
# softened by a low-pass of this share of the flank width, at most the scale wider flanks were tuned on, so it eases
# into the valley floor. The fixed 120-unit low-pass smeared Tatooine's 100-unit flanks into gentle ramps, so its
# steep share came from needle lumps alone.
MIN_FLANK_WIDTH_WORLD = 40.0
BODY_FOOT_SOFTEN_FLANK_RATIO = 2.0 / 3.0
MAX_BODY_FOOT_SOFTEN_WORLD = 120.0
# Lump amplitudes are solved in closed form, body amplitudes by bisection; each is capped at this many world units
# on its unit-peak field.
MAX_BAND_AMPLITUDE_WORLD = 2000.0
MAX_BODY_AMPLITUDE_WORLD = 2000.0
BODY_RISE_SOLVE_STEPS = 24
# Massif relief (bodies and lumps) eases from this multiple of the learned body rise towards a ceiling at the second
# multiple, so no stack of domes stands as a needle: an earlier desert test seeds rose 4.5-6.6 times Tatooine's body rise over
# the floor (shipped Tatooine 1.56, Endor 2.28). The temperate family default's tallest heaps stand just under the
# knee, so it leaves them as they were.
MASSIF_RISE_KNEE_RATIO = 4.0
MASSIF_RISE_CEILING_RATIO = 6.0
# Maximum/body-rise ratios measured on shipped Tatooine (1.56) and Endor (2.28).
MEASURED_RISE_KNEE_RATIO = 1.5
MEASURED_RISE_CEILING_RATIO = 2.5
# Drawn massifs within this share of the learned outcrop area count as the reference's rock density (a layout seed
# shortfall); only sparser rock has its lump band scaled down (build_massif_relief).
ROCK_SHARE_TOLERANCE_RATIO = 0.1
# Dome placement ramps from the massif edge inward over this width.
MASK_EDGE_WORLD = 50.0
# Small dome centres may sit this many edge widths outside the mask; the field tapers inside its edge.
FRINGE_RATIO = 0.5
BIG_DOME_REACH_STEPS = 1
SMALL_DOME_REACH_STEPS = 2

# Lumps on the massifs: piles of cosine-bell domes, sized from the learned lump spacing, evenly tall across the
# massifs (the W13 lognormal carrier made 260-unit patches of tall lumps that read as blobs: kurtosis 13-16 on
# Tatooine against 5.5); single domes still vary by DOME_HEIGHT_LOG_SD.
KNOB_SCALE_RATIO = 1.2
# Local maxima of the cubic lattice stand about two lattice spacings apart.
KNOB_LATTICE_SPACING_RATIO = 0.5
# The central three standard deviations retain the measured knob-height variation without Gaussian tails.
KNOB_CARRIER_RANGE_SD = 3.0
# Equal broad carrier and discrete knobs: overlap changes shape, never the permitted peak height.
KNOB_CARRIER_WEIGHT_RATIO = 0.5
# Dome spacing of the big and small layers relative to the lump spacing; each dome's radius is DOME_RADIUS_RATIO of
# its layer's spacing, DOME_DENSITY_RATIO domes per spacing^2 (dense small domes read as gravel, sparse big ones as
# pebble strings).
BIG_DOME_SPACING_RATIO = 0.65
SMALL_DOME_SPACING_RATIO = 0.3
SMALL_DOME_WEIGHT_RATIO = 0.3
DOME_RADIUS_RATIO = 0.7
DOME_DENSITY_RATIO = 0.7
# The big-dome layer is split in three sizes so heaps are not uniform pebbles.
DOME_SIZE_SPREAD_RATIOS: tuple[float, ...] = (0.75, 1.0, 1.3)
DOME_HEIGHT_LOG_SD = 0.3
# A smooth mass under the big domes merges them into one heap; a fixed ratio (solving it ran to plateau massifs).
PLATFORM_RATIO = 0.5
PLATFORM_SMOOTH_WORLD = 80.0
ROCK_GRAIN_SCALE_WORLD = 40.0
ROCK_GRAIN_RATIO = 0.12
# heap^power tames stacked domes before the amplitude solve.
PEAK_COMPRESSION_POWER = 0.85
# Warp beyond about a tenth of the dome spacing smears domes into flakes.
DOME_WARP_SCALE_WORLD = 120.0
DOME_WARP_AMPLITUDE_WORLD = 12.0

# Open ground: a broad trend, plus a swell over SWELL_COVER_RATIO of it whose foot eases out of the flat over
# SWELL_FOOT_SD of the unit noise. A hard foot creases; the design pass's 0.6 foot over 45% outlined Tatooine's rises
# like plates, and a wider foot alone concentrated the slope onto the crests (steep share up to 1.5x), so the foot is
# wide and the swell spread over more ground.
SWELL_SCALE_WORLD = 900.0
# Keep the broad-ground carrier correlated across at least the 2400-unit massif band scale. This primitive rule separates
# floors from rock; the measured open-ground spread still supplies the height budget. Convert the chosen minimum
# correlation length to lattice spacing using Catmull-Rom noise's measured height-RMS / gradient-RMS ratio.
MIN_GROUND_LATTICE_SCALE_WORLD = TREND_SCALE_WORLD / relief_profile.LATTICE_CORRELATION_LENGTH_RATIO
# Terrace primitive: the floor steps up to terraces (and down to basins) over this many of the carrier's standard
# deviations beyond the step's foot, a smoothstep about as wide as the earlier tanh basins' 10-90% rise (0.25 sd tanh
# scale), whose tails tilted the floor beside them. This fixed shape supplies floors and shoulders; how much ground
# steps up or down and its height budget come from measured open ground.
GROUND_TERRACE_FLANK_WIDTH_SD = 0.45
TERRACE_SHARE_SOLVE_STEPS = 16
SWELL_OCTAVES = 3
SWELL_COVER_RATIO = 0.6
SWELL_FOOT_SD = 1.5
OPEN_SLOPE_SOLVE_STEPS = 20
MAX_SWELL_AMPLITUDE_WORLD = 200.0

# Rolling flanks: shipped open ground is bimodal, flat floors plus 10-25 degree flanks, which a smooth swell (mostly
# 3-10 degrees) cannot give. Where the reference's open ground rolls (open_rolling_share at least
# ROLLING_GROUND_MIN_OPEN_ROLLING_SHARE: Tatooine, Saleucami, Hoth, Yavin, Dagobah), rolling ground supplies the
# flanks; where it does not (Endor), skirts around the heaps (aprons) do. Every solve reads slope as the census does
# (slope_rule's engine normals), which read a gradient up to three times steeper in one direction than another.
ROLLING_GROUND_MIN_OPEN_ROLLING_SHARE = 0.06
# Rolling ground is one symmetric texture: shipped rolling ground is a random field with no
# preferred direction beyond about 500 units, peaks every ~140 and most power at 300-500 wavelengths, not mounds on
# a floor (billow and ridged variants read crumpled; finer scales read as foil).
ROLLING_SCALE_WORLD = 300.0
ROLLING_OCTAVES = 3
ROLLING_GAIN_RATIO = 0.45
ROLLING_WARP_SCALE_WORLD = 500.0
ROLLING_WARP_WORLD = 40.0
# Zones are cut along the distance to the playable edge (positive inside), displaced by two noises so the band ends
# in lobes instead of a rectangle.
ROLLING_LOBE_SCALE_WORLD = 900.0
ROLLING_LOBE_WORLD = 200.0
ROLLING_LOBE_FINE_SCALE_WORLD = 350.0
ROLLING_LOBE_FINE_WORLD = 80.0
# The band: the plain texture at full strength from BAND_CORE_OFFSET_WORLD outside the lobed edge, fading in over
# BAND_FADE_WORLD, so its uncapped slopes never reach the playable area (there they doubled the steep share). Every
# zone weight is a blurred indicator of the lobed distance, never a function of it: a fade along the distance pinched
# into a crisp cut wherever the lobe noise is steep.
BAND_CORE_OFFSET_WORLD = 200.0
BAND_FADE_WORLD = 100.0
# low_pass_relief's sigma is half its scale, so this blur scale fades the band over BAND_FADE_WORLD.
BAND_BLUR_SCALE_WORLD = 2.0 * BAND_FADE_WORLD
# Inside, rolling ground is the texture's own mounds above a spatially varying level ("islands"), so whole mounds
# appear or vanish and none is cut mid-flank (a multiplicative mask drew that cut as a line). The wanted island
# density rises to EDGE_DENSITY_RATIO in a zone EDGE_ZONE_WORLD inside the lobed edge (blurred over EDGE_FADE_WORLD),
# to FOOT_DENSITY_RATIO at heap feet (Gaussian reach FOOT_REACH_WORLD), and varies by ROLLING_FIELD_DENSITY_RATIO over
# a noise of ROLLING_FIELD_SCALE_WORLD so mounds gather in fields. A denser edge zone formed a ragged shelf.
EDGE_ZONE_WORLD = 100.0
EDGE_FADE_WORLD = 200.0
EDGE_DENSITY_RATIO = 0.35
FOOT_DENSITY_RATIO = 0.3
FOOT_REACH_WORLD = 150.0
ROLLING_FIELD_SCALE_WORLD = 700.0
ROLLING_FIELD_DENSITY_RATIO = 0.1
# The density solve never goes below this share, so ground whose heaps already meet the rolling share still gets
# scattered mounds instead of bare flat floor.
ROLLING_INTERIOR_MIN_DENSITY_RATIO = 0.08
# An island's foot eases out of the floor over this share of the unit texture.
ISLAND_FOOT_SOFT_RATIO = 0.15
# Islands stand as high as a slope cap of ROLLING_CAP_RATIO times the learned flank slope allows, flanks at the cap:
# shipped interior open ground has no steep ground, which uncapped texture made 1.5-2.2 times the reference's. A
# short low-pass then rounds the cut crests and filled creases.
ROLLING_CAP_RATIO = 1.2
ROLLING_CREST_ROUNDING_WORLD = 40.0
ROLLING_AMPLITUDE_SOLVE_STEPS = 16
ROLLING_DENSITY_SOLVE_STEPS = 10
MAX_ROLLING_AMPLITUDE_WORLD = 200.0
# Shelf room: the lumps on the massifs carry the generated steep share and the rolling mounds the
# open ground's fine relief, where shelves stand (desert seeds 11 and 5: massifs alone 0.069-0.083 steep, mounds
# alone 4.0-4.9 fine against Tatooine's 0.087 and 4.11), so a ShelfRoom eases the lump amplitude and the mound
# height, by bisection, until each sits under its ceiling.
STEEP_ROOM_SOLVE_STEPS = 12
FINE_ROOM_SOLVE_STEPS = 10
# The play area's relief floor wins over the shelf room: an earlier forest test's eased lumps left the play area at 4.70 neighbour
# RMS against the 4.72 a mountain frame needs, and frame_map refused it.
RELIEF_FLOOR_SOLVE_STEPS = 10
# Aprons keep the W14 skirt: a straight-flanked cone rounded over this share of its width at the heap edge (a
# hyperbola, sqrt(r^2 + e^2)) whose foot meets the floor directly; a rounded foot spread gentle 3-10 degree ground.
CREST_ROUNDING_RATIO = 0.2
# Aprons: a skirt of this reference width fixes the height-to-width ratio that gives the learned flank slope; the
# width is then solved up to MAX_APRON_WIDTH_WORLD. The skirt height varies by APRON_VARIATION_RATIO over a noise of
# APRON_VARIATION_SCALE_WORLD, so heaps do not stand in even rings.
APRON_REFERENCE_WIDTH_WORLD = 100.0
MAX_APRON_WIDTH_WORLD = 400.0
APRON_VARIATION_SCALE_WORLD = 300.0
APRON_VARIATION_RATIO = 0.5
FLANK_SOLVE_STEPS = 18
MAX_FLANK_HEIGHT_WORLD = 200.0

# Every stage draws from its own stream, so stages stay independent and one seed is fully deterministic.
SEED_LAYOUT = 0
SEED_MASK = 101
SEED_MASK_WARP = 202
SEED_DOMES = 404
SEED_GRAIN = 505
# The design pass drew the dome warp from the mask warp's offset plus one; kept so its seeds read the same.
SEED_DOME_WARP = 203
SEED_SWELL = 606
SEED_TREND = 707
SEED_APRON = 1111
SEED_ROLLING_TEXTURE = 1212
SEED_ROLLING_WARP = 1313
SEED_ROLLING_FIELD = 1414
SEED_ROLLING_LOBE = 1515
SEED_MASSIF_BEND = 1616
SEED_YARD_LOBES = 1717
SEED_MASSIF_CHAIN = 1818
SEED_MASSIF_PEAKS = 1919
SEED_CREST_VARIATION = 2020
SEED_RING_SCARP = 2121


@dataclass(frozen=True)
class YardWrap:
    """The ring a ring base's yard is built with (seat_wrap); agent.base_separators plans it from the reference team's
    yard (agent.base_backing.TeamYard) and openings."""

    opening_width_world: float    # the one opening's width on the approach ring: the porch
    passage_width_world: float    # the ramp down the porch's scarp at its far end, the way out of the yard
    ring_radius_world: float      # the approach ring the opening is measured on (agent.playability)
    ring_outer_world: float       # the ring's outermost probe; the porch edge stands beyond it
    radius_spread_world: float    # the standard deviation of the yard edge's distance round the turn
    edge_wobble_world: float      # the reference team's wobble of its wall distance (RING_WOBBLE_HARMONICS)
    shelf_step_world: float       # how far the shelf stands over the ground past its scarp
    rock_share_ratio: float       # the share of bearings the rim masses close


@dataclass(frozen=True)
class RingYard:
    """One ring base's shelf as seat_wrap drew it, for build_ring_yard_heights: the floor and the rim masses standing on
    the shelf, per cell how far up the scarp or the passage ramp it stands (1 on the shelf, falling to 0 at their foot),
    and the share of its rise over the plain's level it loses (1 down the scarp, fading to 0 as far again beyond it:
    the scarp's foot, whose ground also gives the plain's level)."""

    floor: np.ndarray
    rim_masses: np.ndarray
    raise_ratio: np.ndarray
    foot_ratio: np.ndarray
    step_world: float


@dataclass(frozen=True)
class BaseSite:
    row_cell: float
    col_cell: float
    back_bearing_radians: float
    # Kept clear of massifs round the marker: the shipped median, or a ring reference team's own yard.
    yard_radius_world: float = BASE_YARD_RADIUS_WORLD
    # Set on a base whose reference team stands in a ring: its yard is built as one (seat_wrap). None seats one heap.
    wrap: YardWrap | None = None


@dataclass(frozen=True)
class GeneratedRelief:
    heights_world: np.ndarray      # zero mean over the region
    massif_mask: np.ndarray
    valley_skeleton: np.ndarray    # the valley floors' medial line between massifs, where routes run
    massif_count: int
    seated_base_labels: tuple[int | None, ...] = ()
    massif_areas_hectares: tuple[float, ...] = ()
    seats: tuple[BackingSeat, ...] = ()
    seated_separator_count: int = 0
    # Ring yards' scarp and passage ramp cells (RingYard.raise_ratio between 0 and 1), recorded with the heaps so
    # smooth_relief keep_heaps holds them: an earlier Hoth test's two smoothing passes eased the scarp under Steep (share 0.62 to
    # 0.04). None without a ring yard.
    ring_scarp_mask: np.ndarray | None = None


@dataclass(frozen=True)
class BackingSeat:
    """What one base site asked of its backing massif and where the seated one stands from the marker."""

    target_hectares: float | None        # the drawn shape before any shrink; None when no shape was left for the site
    bearing_radians: float | None        # marker to the seated massif's centroid; None when nothing seated


@dataclass(frozen=True)
class SeparatorHeap:
    """One small heap asked on a base's front arc, splitting its approach ring (planned by agent.base_separators)."""

    bearing_radians: float               # marker to the heap centre, BaseSite.back_bearing_radians' convention
    distance_world: float                # marker to the heap centre: the approach ring radius
    width_world: float                   # arc of the ring the heap must block, its long axis


@dataclass(frozen=True)
class BaseSeparators:
    """One base site and the separator heaps asked on its front arc."""

    site: BaseSite
    heaps: tuple[SeparatorHeap, ...]


@dataclass(frozen=True)
class ShelfRoom:
    """Ceilings the relief keeps under so place_rock_shelves can still add the reference's shelves before its steep
    and fine relief budgets stop it (built by agent.tools_relief from the reference's shelf share)."""

    max_steep_share: float               # share of the heap region at or over ROLLING_SLOPE_MAX_DEGREES
    max_fine_rms_world: float            # RMS of the open ground's heights minus their fine_scale_world low-pass
    fine_scale_world: float              # the census fine relief scale (terrain_noise.low_pass_world) the budget reads
    min_neighbour_rms_world: float = 0.0  # the play area's floor (measure_neighbour_rms_world); 0 without one


@dataclass(frozen=True)
class MassifLayout:
    labels: np.ndarray             # 1..count on each massif, 0 on open ground
    count: int
    # Open cells where the nearest massif changes: the medial line of every valley between two massifs.
    valley_skeleton: np.ndarray
    seated_base_labels: tuple[int | None, ...] = ()
    seats: tuple[BackingSeat, ...] = ()
    seated_separator_count: int = 0
    # Each ring base's shelf (seat_wrap), which generate_relief levels and raises.
    ring_yards: tuple[RingYard, ...] = ()

    @property
    def mask(self) -> np.ndarray:
        return self.labels > 0


@dataclass(frozen=True)
class _ChainLink:
    """One straight super-ellipse of a bent massif's chain, in the massif's own half-axes."""
    along_ratio: float          # centre's arc length from the massif centre, in major half-axes
    across_ratio: float         # centre's offset off the arc, in minor half-axes
    half_length_ratio: float    # in major half-axes
    half_width_ratio: float     # in minor half-axes
    heading_offset_radians: float  # turn off the arc's tangent at its centre


@dataclass(frozen=True)
class _MassifShape:
    area_cells: float
    elongation: float
    heading_radians: float
    # The turn of the massif's axis from tip to tip, either way; 0 draws a straight axis.
    bend_radians: float = 0.0
    # A bent massif's chain (CHAIN_LINK_ELONGATION_RATIO); empty draws the one clean super-ellipse.
    links: tuple[_ChainLink, ...] = ()


@dataclass(frozen=True)
class ArcSpan:
    """A run of a circle round a base (draw_arc_heap_cells), in cells: its radius, the bearing of its middle (atan2
    of rows, cols, as world y, x) and half its angle, and the heap's half-depth across it."""
    radius_cells: float
    bearing_radians: float
    half_angle_radians: float
    half_depth_cells: float


@dataclass(frozen=True)
class _OutlineField:
    """Warped cell coordinates and roughness noise shared by every massif outline, so neighbouring massifs bend
    together like one landscape and a massif's shape costs only arithmetic."""
    rows: np.ndarray
    cols: np.ndarray
    roughness: np.ndarray


@dataclass
class _PlacedMassifs:
    """build_massifs' running state: the labels so far, and per cell the distance to and label of the nearest one."""
    labels: np.ndarray
    clearance_cells: np.ndarray
    nearest_labels: np.ndarray
    centres: list[np.ndarray]


def is_bent_relief(profile: ReliefProfile) -> bool:
    """Whether the reference's massifs bend enough more than straight-axis ones that the generator draws arcs."""
    return profile.massif_net_bend_degrees > BENT_MASSIF_MIN_STRAIGHT_RATIO * STRAIGHT_AXIS_NET_BEND_DEGREES


def _choose_elongation_p50(profile: ReliefProfile) -> float:
    """The median axis ratio to draw. A bent reference's variance-ratio elongation reads an arc as a squat blob (Hoth
    1.79), so arcs take theirs from the spine slenderness instead, which a straight super-ellipse reads as
    SLENDERNESS_PER_ELONGATION_RATIO times its axis ratio. The area-weighted slenderness, not the median: the median
    is a small lump's, and arcs drawn that squat lost their bend inside the tip trim (Hoth seeds 0-7 read 26 against
    the learned 123)."""
    if not is_bent_relief(profile):
        return profile.massif_elongation_p50
    return max(profile.massif_slenderness_area_weighted / SLENDERNESS_PER_ELONGATION_RATIO, 1.0)


def _draw_bends_radians(profile: ReliefProfile, areas_cells: np.ndarray, elongations: np.ndarray,
                        seed: int) -> np.ndarray:
    """Each massif's arc bend, spread around the learned bend, turning either way, no further than its length allows
    (MIN_ARC_INNER_RADIUS_WORLD); all 0 for a reference that is not bent. Drawn from their own stream, so straight
    layouts are unchanged."""
    if not is_bent_relief(profile):
        return np.zeros(len(elongations))
    generator: np.random.Generator = np.random.default_rng(seed + SEED_MASSIF_BEND)
    drawn_bend_median_radians: float = math.radians(profile.massif_net_bend_degrees * MASSIF_BEND_DRAW_RATIO)
    magnitudes_radians: np.ndarray = drawn_bend_median_radians * np.exp(generator.normal(0.0, MASSIF_BEND_LOG_SD,
                                                                                len(elongations)))
    minors_cells: np.ndarray = np.sqrt(areas_cells / (SUPER_ELLIPSE_AREA_FACTOR * elongations))
    # The arc's radius, its length 2 * major over its bend, stays the inner radius beyond the minor half-axis.
    min_radii_cells: np.ndarray = minors_cells + MIN_ARC_INNER_RADIUS_WORLD / shaping.CELL
    limits_radians: np.ndarray = np.minimum(2.0 * elongations * minors_cells / min_radii_cells,
                                            math.radians(MAX_MASSIF_BEND_DEGREES))
    signs: np.ndarray = generator.choice((-1.0, 1.0), len(elongations))
    return signs * np.minimum(magnitudes_radians, limits_radians)


def _draw_massif_shapes(profile: ReliefProfile, count: int, generator: np.random.Generator,
                        seed: int) -> list[_MassifShape]:
    """count massif shapes, largest first. Areas are stratified: one draw from each of count equal-probability slices
    of the learned lognormal, so a dozen massifs span the learned sizes instead of whatever a dozen free draws give
    (free draws put Endor's 90th percentile anywhere from 50 to 120 hectares). A bent reference's shapes are arcs
    (is_bent_relief)."""
    probabilities: np.ndarray = (np.arange(count) + generator.uniform(0.0, 1.0, count)) / count
    areas_hectares: list[float] = sorted((_measure_massif_area_hectares(profile, float(probability))
                                          for probability in probabilities), reverse=True)
    elongations: np.ndarray = np.maximum(np.exp(generator.normal(math.log(_choose_elongation_p50(profile)),
                                                                 MASSIF_ELONGATION_LOG_SD, count)), 1.0)
    headings_radians: np.ndarray = generator.uniform(0.0, math.pi, count)
    areas_cells: np.ndarray = np.array(areas_hectares) * SQUARE_WORLD_PER_HECTARE / shaping.CELL ** 2
    bends_radians: np.ndarray = _draw_bends_radians(profile, areas_cells, elongations, seed)
    chain_generator: np.random.Generator = np.random.default_rng(seed + SEED_MASSIF_CHAIN)
    return [_MassifShape(float(area), float(elongation), float(heading), float(bend),
                         _draw_chain_links(profile, float(elongation), float(bend), chain_generator) if bend else ())
            for area, elongation, heading, bend in zip(areas_cells, elongations, headings_radians, bends_radians)]


def _draw_chain_links(profile: ReliefProfile, elongation: float, bend_radians: float,
                      generator: np.random.Generator) -> tuple[_ChainLink, ...]:
    """A bent massif's chain: one link per CHAIN_LINK_ELONGATION_RATIO of its axis ratio, and at least one per
    CHAIN_LINK_MAX_TURN_RADIANS of its bend (two to five), spaced evenly
    along the arc and overlapping, widths spread by the reference's ridge width CV. Drawn from their own stream, so
    straight layouts are unchanged."""
    wanted_count: int = max(round(elongation / CHAIN_LINK_ELONGATION_RATIO),
                            math.ceil(abs(bend_radians) / CHAIN_LINK_MAX_TURN_RADIANS))
    count: int = int(np.clip(wanted_count, MIN_CHAIN_LINKS, MAX_CHAIN_LINKS))
    # A lognormal's CV is about its log standard deviation at these spreads.
    width_log_sd: float = profile.ridge_width_cv
    links: list[_ChainLink] = []
    for index in range(count):
        along_ratio: float = -1.0 + (2.0 * index + 1.0) / count
        links.append(_ChainLink(
            along_ratio=along_ratio,
            across_ratio=float(generator.uniform(-CHAIN_ACROSS_JITTER_RATIO, CHAIN_ACROSS_JITTER_RATIO)),
            half_length_ratio=CHAIN_LINK_OVERLAP_RATIO / count * math.exp(
                generator.normal(0.0, CHAIN_LENGTH_SPREAD_RATIO * width_log_sd)),
            half_width_ratio=math.exp(generator.normal(0.0, width_log_sd)),
            heading_offset_radians=float(generator.uniform(-CHAIN_HEADING_JITTER_RADIANS,
                                                           CHAIN_HEADING_JITTER_RADIANS))))
    return tuple(links)


def _measure_massif_area_hectares(profile: ReliefProfile, probability: float) -> float:
    """The learned lognormal's massif area at ``probability``, capped at MAX_MASSIF_AREA_P90_RATIO of its 90th
    percentile."""
    # Joined cores lose the outcrops' shoulders. Draw their rough support area, otherwise thin desert
    # massifs lose nearly a third of their rock before the edge taper is applied a second time.
    support_ratio: float = (profile.outcrop_area_share / profile.massif_area_share
                            if profile.has_measured_rock and profile.massif_area_share else 1.0)
    log_median: float = math.log(profile.massif_area_p50_hectares)
    log_sd: float = max(math.log(profile.massif_area_p90_hectares) - log_median, 0.0) / AREA_P90_Z_SCORE
    largest_hectares: float = MAX_MASSIF_AREA_P90_RATIO * profile.massif_area_p90_hectares
    return min(support_ratio * math.exp(log_median + log_sd * NormalDist().inv_cdf(probability)), largest_hectares)


def _build_outline_field(shape: tuple[int, int], seed: int, is_bent: bool = False) -> _OutlineField:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape, dtype=np.float64)
    warp_world: float = MASK_WARP_AMPLITUDE_WORLD * BENT_OUTLINE_WARP_RATIO if is_bent else MASK_WARP_AMPLITUDE_WORLD
    roughness_ratio: float = (MASK_NOISE_WEIGHT_RATIO * BENT_OUTLINE_ROUGHNESS_RATIO if is_bent
                              else MASK_NOISE_WEIGHT_RATIO)
    shift_cells: float = warp_world / shaping.CELL
    warp_generator: np.random.Generator = np.random.default_rng(seed + SEED_MASK_WARP)
    rows += relief_raster.lattice_noise(shape, MASK_WARP_SCALE_WORLD, warp_generator) * shift_cells
    cols += relief_raster.lattice_noise(shape, MASK_WARP_SCALE_WORLD, warp_generator) * shift_cells
    roughness: np.ndarray = roughness_ratio * relief_raster.fbm(
        shape, MASK_NOISE_SCALE_WORLD, MASK_NOISE_OCTAVES, np.random.default_rng(seed + SEED_MASK))
    return _OutlineField(rows, cols, roughness)


def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(mask)
    if count <= 1:
        return mask
    return labels == int(np.argmax(np.bincount(labels.ravel())[1:])) + 1


def _measure_super_ellipse_radius(along: np.ndarray, across: np.ndarray, half_length_cells: float,
                                  half_width_cells: float) -> np.ndarray:
    """The normalized super-ellipse radius of each point: 1 on the outline, under 1 inside."""
    exponent: float = SUPER_ELLIPSE_EXPONENT
    return (np.abs(along / half_length_cells) ** exponent
            + np.abs(across / half_width_cells) ** exponent) ** (1.0 / exponent)


def _measure_chain_radius(along: np.ndarray, across: np.ndarray, massif: _MassifShape, major_cells: float,
                          minor_cells: float) -> np.ndarray:
    """The normalized radius of a bent massif's chain: each link a straight super-ellipse centred on the arc that
    turns bend_radians over the 2 * major_cells axis (CHAIN_LINK_ELONGATION_RATIO), the union the nearest link's radius,
    scaled so the chain holds the massif's area before roughness."""
    turn_sign: float = math.copysign(1.0, massif.bend_radians)
    arc_radius_cells: float = 2.0 * major_cells / abs(massif.bend_radians)
    chain_radius: np.ndarray = np.full(along.shape, np.inf)
    for link in massif.links:
        # The arc turns about a centre of curvature arc_radius_cells across, on the side it turns toward.
        turn_radians: float = link.along_ratio * major_cells / arc_radius_cells
        normal_along: float = -turn_sign * math.sin(turn_radians)
        normal_across: float = math.cos(turn_radians)
        offset_cells: float = link.across_ratio * minor_cells
        centre_along: float = arc_radius_cells * math.sin(turn_radians) + offset_cells * normal_along
        centre_across: float = (turn_sign * arc_radius_cells * (1.0 - math.cos(turn_radians))
                                + offset_cells * normal_across)
        heading_radians: float = turn_sign * turn_radians + link.heading_offset_radians
        delta_along: np.ndarray = along - centre_along
        delta_across: np.ndarray = across - centre_across
        link_along: np.ndarray = delta_along * math.cos(heading_radians) + delta_across * math.sin(heading_radians)
        link_across: np.ndarray = delta_across * math.cos(heading_radians) - delta_along * math.sin(heading_radians)
        chain_radius = np.minimum(chain_radius, _measure_super_ellipse_radius(
            link_along, link_across, link.half_length_ratio * major_cells, link.half_width_ratio * minor_cells))
    # The radius scales with size, so the area_cells-th smallest radius is the scale that holds the area.
    area_index: int = min(round(massif.area_cells), chain_radius.size - 1)
    return chain_radius / float(np.partition(chain_radius.ravel(), area_index)[area_index])


def _draw_massif_cells(region: np.ndarray, centre: np.ndarray, massif: _MassifShape,
                       outline: _OutlineField) -> np.ndarray:
    """One massif's cells: the super-ellipse of its area and elongation about centre, or a bent massif's chain of
    them, read at the warped coordinates and roughened, inside region, its largest piece only."""
    minor_cells: float = math.sqrt(massif.area_cells / (SUPER_ELLIPSE_AREA_FACTOR * massif.elongation))
    major_cells: float = minor_cells * massif.elongation
    offset_rows: np.ndarray = outline.rows - centre[0]
    offset_cols: np.ndarray = outline.cols - centre[1]
    along: np.ndarray = (offset_cols * math.cos(massif.heading_radians)
                         + offset_rows * math.sin(massif.heading_radians))
    across: np.ndarray = (offset_rows * math.cos(massif.heading_radians)
                          - offset_cols * math.sin(massif.heading_radians))
    radius: np.ndarray = (_measure_chain_radius(along, across, massif, major_cells, minor_cells) if massif.links
                          else _measure_super_ellipse_radius(along, across, major_cells, minor_cells))
    return _keep_largest_component((radius + outline.roughness <= 1.0) & region)


def _draw_seed_centre(placed: _PlacedMassifs, seed_weights: np.ndarray, spacing_cells: float, gap_cells: float,
                      generator: np.random.Generator) -> np.ndarray | None:
    """A Poisson-disc seed: a cell drawn by seed weight, spacing_cells from every earlier centre and outside every
    placed massif's valley margin; None when the draw lands too close."""
    centre: np.ndarray = np.array(np.unravel_index(generator.choice(seed_weights.size, p=seed_weights),
                                                   placed.labels.shape))
    is_crowded: bool = any(np.hypot(*(centre - other)) < spacing_cells for other in placed.centres)
    if is_crowded or placed.clearance_cells[tuple(centre)] < gap_cells:
        return None
    return centre


def _add_massif(placed: _PlacedMassifs, cells: np.ndarray, centre: np.ndarray) -> None:
    """Record (mutating placed) a new massif and update every cell's nearest massif."""
    placed.centres.append(centre)
    label: int = len(placed.centres)
    placed.labels[cells] = label
    distance_cells: np.ndarray = relief_raster.measure_distance_cells(cells)
    is_nearer: np.ndarray = distance_cells < placed.clearance_cells
    placed.nearest_labels[is_nearer] = label
    placed.clearance_cells = np.minimum(placed.clearance_cells, distance_cells)


def _place_massif(region: np.ndarray, massif: _MassifShape, placed: _PlacedMassifs, seed_weights: np.ndarray,
                  spacing_cells: float, gap_cells: float, max_cells: float, fringe_steps: int, outline: _OutlineField,
                  generator: np.random.Generator, has_measured_support: bool = False) -> None:
    """Place (mutating placed) one massif at the first seed where it keeps gap_cells from every placed massif,
    shrinking it when no seed fits; a massif that fits nowhere even shrunk, or shrinks under a hectare, is dropped.

    A drawn outline over max_cells counts as a miss: the warp and roughness can grow the largest massif past the
    cap its nominal area keeps to."""
    min_cells: float = MASSIF_MIN_HECTARES * SQUARE_WORLD_PER_HECTARE / shaping.CELL ** 2
    attempts: int = MEASURED_SEED_ATTEMPTS_PER_MASSIF if has_measured_support else MASSIF_SEED_ATTEMPTS_PER_MASSIF
    kept_ratio: float = MIN_MASSIF_KEPT_AREA_RATIO if has_measured_support else 0.0
    for _ in range(MASSIF_SHRINK_ATTEMPTS + 1):
        for _ in range(attempts):
            centre: np.ndarray | None = _draw_seed_centre(placed, seed_weights, spacing_cells, gap_cells, generator)
            if centre is None:
                continue
            cells: np.ndarray = _draw_massif_cells(region, centre, massif, outline)
            # The cap binds the measured outline, which find_massifs reads past the drawn cells.
            # Joining expands broad outlines but erodes small isolated knobs. A fixed fringe reservation
            # larger than the remaining core made measured hectare-scale bodies impossible to place.
            radius_cells: float = math.sqrt(massif.area_cells / math.pi)
            kept_fringe_steps: int = (min(fringe_steps, max(0, int(radius_cells) - fringe_steps))
                                      if has_measured_support else fringe_steps)
            footprint: np.ndarray = relief_raster.grow_mask(cells, kept_fringe_steps)
            footprint_cells: int = int(footprint.sum())
            minimum_kept_cells: float = max(min_cells, massif.area_cells * kept_ratio)
            is_sized: bool = cells.sum() >= minimum_kept_cells and footprint_cells <= max_cells
            if is_sized and placed.clearance_cells[cells].min() >= gap_cells:
                _add_massif(placed, cells, centre)
                return
        massif = replace(massif, area_cells=massif.area_cells * MASSIF_SHRINK_AREA_RATIO)


def _build_seed_weights(region: np.ndarray, evenness_ratio: float) -> np.ndarray:
    """Seed probability per cell of region: the learned evenness ratio in the inner third, 1 in the outer third,
    blended between, so massifs crowd or avoid the centre as the reference's do."""
    radius_ratio: np.ndarray = relief_profile.measure_centre_radius_ratio(region)
    weights: np.ndarray = np.interp(radius_ratio, (EVENNESS_INNER_MAX_RADIUS_RATIO, EVENNESS_OUTER_MIN_RADIUS_RATIO),
                                    (max(evenness_ratio, MIN_SEED_WEIGHT_RATIO), 1.0))
    weights = np.where(region, weights, 0.0)
    return weights.ravel() / weights.sum()


def _find_valley_skeleton(placed: _PlacedMassifs, region: np.ndarray) -> np.ndarray:
    """Open cells of region whose nearest massif differs from a neighbour's: the medial line between massifs."""
    nearest: np.ndarray = placed.nearest_labels
    changes: np.ndarray = np.zeros(region.shape, dtype=bool)
    changes[:-1, :] |= nearest[:-1, :] != nearest[1:, :]
    changes[:, :-1] |= nearest[:, :-1] != nearest[:, 1:]
    return changes & region & (placed.labels == 0)


def exclude_base_yards(region: np.ndarray, base_sites: tuple[BaseSite, ...]) -> np.ndarray:
    available: np.ndarray = region.copy()
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(region.shape)
    for site in base_sites:
        distance_world: np.ndarray = np.hypot(rows - site.row_cell, cols - site.col_cell) * shaping.CELL
        available &= distance_world >= site.yard_radius_world
    return available


def estimate_ring_room_world(yard_radius_world: float, wrap: YardWrap) -> float:
    """How far a ring base's shelf reaches past its marker on average: its yard radius plus the widest scarp
    (seat_wrap). A Team marker needs this much room inside the playable edge (marker_inset)."""
    return yard_radius_world + _measure_scarp_width_world(wrap) * (1.0 + RING_SCARP_WIDTH_SPREAD_RATIO)


def _measure_scarp_width_world(wrap: YardWrap) -> float:
    """How far the scarp runs to fall the shelf step at RING_SCARP_SLOPE_RATIO, before its spread round the turn."""
    return max(wrap.shelf_step_world, RING_MIN_STEP_WORLD) / RING_SCARP_SLOPE_RATIO


def _draw_unit_wave(offset_radians: np.ndarray, harmonics: tuple[int, ...], generator: np.random.Generator,
                    is_weighted: bool) -> np.ndarray:
    """A sum of cosines of the bearing offset at harmonics, of random phase, each weighted by one over its harmonic
    when is_weighted, rescaled to a standard deviation of one round the turn."""
    weights: np.ndarray = (1.0 / np.array(harmonics, dtype=np.float64) if is_weighted
                           else np.ones(len(harmonics)))
    wave: np.ndarray = np.zeros(offset_radians.shape)
    for harmonic, weight in zip(harmonics, weights):
        wave += weight * np.cos(harmonic * offset_radians + generator.uniform(0.0, 2.0 * math.pi))
    # A unit cosine's variance over the turn is a half, so the weighted sum's is half the sum of squared weights.
    return wave / math.sqrt(float(np.sum(weights ** 2)) / 2.0)


def _draw_yard_radii_world(site: BaseSite, offset_radians: np.ndarray, half_opening_radians: float,
                           seed: int) -> np.ndarray:
    """Each cell's shelf edge distance by its bearing offset from the front: across the opening the porch edge,
    RING_SCARP_RING_MARGIN_WORLD past the approach ring's outer probe; elsewhere the yard radius varied round the turn
    by YARD_LOBE_HARMONICS lobes to the reference's spread (YardWrap.radius_spread_world) and by RING_WOBBLE_HARMONICS
    to its wobble, but held over the taper beside the opening, there RING_SCARP_RING_MARGIN_WORLD short of the ring so
    the scarp crosses it and the opening keeps its planned width."""
    wrap: YardWrap | None = site.wrap
    assert wrap is not None, "only a ring yard has lobes"
    generator: np.random.Generator = np.random.default_rng(seed + SEED_YARD_LOBES)
    lobes: np.ndarray = _draw_unit_wave(offset_radians, YARD_LOBE_HARMONICS, generator, is_weighted=False)
    wobble: np.ndarray = _draw_unit_wave(offset_radians, RING_WOBBLE_HARMONICS, generator, is_weighted=True)
    taper_ratio: np.ndarray = np.clip((np.abs(offset_radians) - half_opening_radians)
                                      / math.radians(YARD_LOBE_TAPER_DEGREES), 0.0, 1.0)
    held_world: float = min(site.yard_radius_world, wrap.ring_radius_world - RING_SCARP_RING_MARGIN_WORLD)
    varied_world: np.ndarray = (site.yard_radius_world + wrap.radius_spread_world * lobes
                                + wrap.edge_wobble_world * wobble)
    radii_world: np.ndarray = held_world + (varied_world - held_world) * taper_ratio
    return np.where(np.abs(offset_radians) < half_opening_radians, _measure_porch_radius_world(wrap), radii_world)


def _measure_porch_radius_world(wrap: YardWrap) -> float:
    return wrap.ring_outer_world + RING_SCARP_RING_MARGIN_WORLD


def _draw_scarp_widths_world(wrap: YardWrap, offset_radians: np.ndarray, half_opening_radians: float,
                             seed: int) -> np.ndarray:
    """Each cell's run down which its bearing's shelf edge falls the step: the scarp width varied
    RING_SCARP_WIDTH_SPREAD_RATIO either way round the turn, lengthening into the ramp across the passage, the
    passage width of the porch edge at the opening's far end (positive offsets)."""
    generator: np.random.Generator = np.random.default_rng(seed + SEED_RING_SCARP)
    variation: np.ndarray = np.clip(_draw_unit_wave(offset_radians, RING_WOBBLE_HARMONICS, generator, is_weighted=True),
                                    -1.0, 1.0)
    scarp_world: np.ndarray = _measure_scarp_width_world(wrap) * (1.0 + RING_SCARP_WIDTH_SPREAD_RATIO * variation)
    ramp_world: float = max(wrap.shelf_step_world, RING_MIN_STEP_WORLD) / RING_RAMP_SLOPE_RATIO
    passage_radians: float = wrap.passage_width_world / _measure_porch_radius_world(wrap)
    # How far a cell's bearing stands inside the passage from its nearer side; negative outside it.
    inside_passage_radians: np.ndarray = np.minimum(offset_radians - (half_opening_radians - passage_radians),
                                                    half_opening_radians - offset_radians)
    ramp_ratio: np.ndarray = relief_raster.smoothstep(np.clip(
        inside_passage_radians / math.radians(RING_RAMP_TAPER_DEGREES), 0.0, 1.0))
    return scarp_world + (ramp_world - scarp_world) * ramp_ratio


def _measure_edge_distances_world(inside: np.ndarray, site: BaseSite, bearing_radians: np.ndarray) -> np.ndarray:
    """Per cell, how far from the marker the first cell off ``inside`` (or off the map) stands on the cell's bearing,
    read on YARD_EDGE_BEARING_COUNT bearings; infinite on a bearing that never leaves it."""
    bearings_radians: np.ndarray = np.linspace(-math.pi, math.pi, YARD_EDGE_BEARING_COUNT, endpoint=False)[:, None]
    reach_world: float = math.hypot(*inside.shape) * shaping.CELL
    steps_world: np.ndarray = np.arange(shaping.CELL, reach_world, shaping.CELL)[None, :]
    rows: np.ndarray = np.rint(site.row_cell + steps_world * np.sin(bearings_radians) / shaping.CELL).astype(int)
    cols: np.ndarray = np.rint(site.col_cell + steps_world * np.cos(bearings_radians) / shaping.CELL).astype(int)
    is_on_map: np.ndarray = (rows >= 0) & (rows < inside.shape[0]) & (cols >= 0) & (cols < inside.shape[1])
    is_outside: np.ndarray = ~is_on_map
    is_outside[is_on_map] = ~inside[rows[is_on_map], cols[is_on_map]]
    edges_world: np.ndarray = np.where(is_outside.any(axis=1), steps_world[0, np.argmax(is_outside, axis=1)], np.inf)
    return edges_world[_measure_bearing_bins(bearing_radians)]


def _measure_bearing_bins(bearing_radians: np.ndarray) -> np.ndarray:
    """Each bearing's index among YARD_EDGE_BEARING_COUNT equal bins from -pi."""
    return (np.rint((bearing_radians + math.pi) / (2.0 * math.pi) * YARD_EDGE_BEARING_COUNT).astype(int)
            % YARD_EDGE_BEARING_COUNT)


def _seat_rim_mass(region: np.ndarray, site: BaseSite, bearing_radians: float, arc_radians: float,
                   inner_world: float, elongation: float, outline: _OutlineField,
                   placed: _PlacedMassifs) -> int | None:
    """Seat (mutating placed) one lumpy mass round the marker: its axis an arc of the circle through its centre,
    spanning arc_radians about bearing_radians, its inner edge inner_world out, its depth the arc length over
    elongation. Returns its label; None when none of it is in region."""
    # An arc's depth must leave its centre circle past the marker, so a mass wider than its elongation squats to it.
    drawn_elongation: float = max(elongation, arc_radians)
    # The axis length is the arc's length at the centre radius, inner + length / (2 * elongation), solved for length.
    length_world: float = arc_radians * inner_world / (1.0 - arc_radians / (2.0 * drawn_elongation))
    major_world: float = length_world / 2.0
    minor_world: float = major_world / drawn_elongation
    centre_radius_world: float = inner_world + minor_world
    direction: np.ndarray = np.array((math.sin(bearing_radians), math.cos(bearing_radians)))
    centre_cells: np.ndarray = np.array((site.row_cell, site.col_cell)) + direction * centre_radius_world / shaping.CELL
    # A positive bend turns the axis toward the marker, so it follows the circle through the centre.
    shape: _MassifShape = _MassifShape(SUPER_ELLIPSE_AREA_FACTOR * major_world * minor_world / CELL_AREA_WORLD,
                                       drawn_elongation, bearing_radians + QUARTER_TURN_RADIANS,
                                       2.0 * major_world / centre_radius_world)
    cells: np.ndarray = _draw_massif_cells(region, centre_cells, shape, outline)
    if not cells.any():
        return None
    _add_massif(placed, cells, centre_cells)
    return len(placed.centres)


def _push_shelf_past_masses(radii_world: np.ndarray, distance_world: np.ndarray, bins: np.ndarray,
                            mass_cells: np.ndarray, yard_radius_world: float) -> np.ndarray:
    """radii_world with the shelf edge moved out RING_MASS_TERRACE_WORLD past the rim masses' outer edge on their
    bearings and as far again either side, so each mass stands on the shelf apart from the scarp. Past
    RING_MAX_EDGE_WORLD only on a bearing whose ray meets a mass inside it: elsewhere (beside a mass's tip) a shelf
    edge out there would leave the ray open."""
    if not mass_cells.any():
        return radii_world
    outer_world: np.ndarray = np.zeros(YARD_EDGE_BEARING_COUNT)
    np.maximum.at(outer_world, bins[mass_cells], distance_world[mass_cells])
    inner_world: np.ndarray = np.full(YARD_EDGE_BEARING_COUNT, np.inf)
    np.minimum.at(inner_world, bins[mass_cells], distance_world[mass_cells])
    pushed_world: np.ndarray = np.where(outer_world > 0.0, outer_world + RING_MASS_TERRACE_WORLD, 0.0)
    bin_world: float = 2.0 * math.pi * yard_radius_world / YARD_EDGE_BEARING_COUNT
    reach_bins: int = math.ceil(RING_MASS_TERRACE_WORLD / bin_world)
    widened_world: np.ndarray = np.max([np.roll(pushed_world, shift) for shift in range(-reach_bins, reach_bins + 1)],
                                       axis=0)
    is_mass_in_reach: np.ndarray = inner_world <= RING_MAX_EDGE_WORLD
    reachable_world: np.ndarray = np.where(is_mass_in_reach, widened_world,
                                           np.minimum(widened_world, RING_MAX_EDGE_WORLD))
    return np.maximum(radii_world, reachable_world[bins])


def _seat_ring_masses(region: np.ndarray, site: BaseSite, radii_world: np.ndarray, profile: ReliefProfile,
                      placed: _PlacedMassifs, seed: int) -> list[int]:
    """Seat (mutating placed) the ring's rim masses and return their labels: the reference's rock arc
    (YardWrap.rock_share_ratio) shared out RING_MASS_ARC_DEGREES each about the back bearing, each mass's inner edge
    on the shelf edge, with the full outline warp and roughness ordinary massifs take."""
    wrap: YardWrap | None = site.wrap
    assert wrap is not None, "only a ring yard has rim masses"
    rock_arc_radians: float = wrap.rock_share_ratio * 2.0 * math.pi
    if rock_arc_radians <= 0.0:
        return []
    rim_outline: _OutlineField = _build_outline_field(region.shape, seed)
    elongation: float = max(profile.massif_elongation_p50, 1.0)
    count: int = min(RING_MAX_MASSES, max(1, round(rock_arc_radians / math.radians(RING_MASS_ARC_DEGREES))))
    arc_radians: float = rock_arc_radians / count
    labels: list[int] = []
    for index in range(count):
        bearing_radians: float = (site.back_bearing_radians
                                  + (index - (count - 1) / 2.0) * arc_radians * (1.0 + RING_MASS_SPACING_RATIO))
        # Its inner edge stands on the shelf edge as drawn at the yard radius on its bearing.
        row: int = min(max(round(site.row_cell + math.sin(bearing_radians) * site.yard_radius_world / shaping.CELL), 0),
                       region.shape[0] - 1)
        col: int = min(max(round(site.col_cell + math.cos(bearing_radians) * site.yard_radius_world / shaping.CELL), 0),
                       region.shape[1] - 1)
        label: int | None = _seat_rim_mass(region, site, bearing_radians, arc_radians, float(radii_world[row, col]),
                                           elongation, rim_outline, placed)
        if label is not None:
            labels.append(label)
    return labels


def seat_wrap(region: np.ndarray, inside: np.ndarray, site: BaseSite, profile: ReliefProfile,
              placed: _PlacedMassifs, seed: int) -> tuple[list[int], RingYard]:
    """Seat (mutating placed) a ring base's rim masses (_seat_ring_masses) and draw its shelf: the floor out to the
    lobed edge and across the opening to the porch edge (_draw_yard_radii_world), moved out past the rim masses,
    falling the step down a scarp all round but the passage, where it falls down the ramp. Drawn on region, which may
    run past ``inside`` (the playable area), but the masses stand inside it and the edge comes in so the whole scarp
    does: frame_map rebuilds the ground past the playable edge. Off the opening the scarp's outer edge stays
    RING_SCARP_RING_MARGIN_WORLD past the approach ring and its inner edge inside RING_MAX_EDGE_WORLD, so the ring reads
    one opening and every ray meets Steep but through the passage. Returns the masses' labels and the shelf."""
    wrap: YardWrap | None = site.wrap
    assert wrap is not None, "only a ring yard's site is seated as a ring"
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(region.shape)
    distance_world: np.ndarray = np.hypot(rows - site.row_cell, cols - site.col_cell) * shaping.CELL
    # Same convention as BaseSite.back_bearing_radians: rows step with the sine, columns with the cosine.
    bearing_radians: np.ndarray = np.arctan2(rows - site.row_cell, cols - site.col_cell)
    offset_radians: np.ndarray = np.angle(np.exp(1j * (bearing_radians - site.back_bearing_radians - math.pi)))
    half_opening_radians: float = wrap.opening_width_world / 2.0 / wrap.ring_radius_world
    scarp_widths_world: np.ndarray = _draw_scarp_widths_world(wrap, offset_radians, half_opening_radians, seed)
    edge_room_world: np.ndarray = _measure_edge_distances_world(inside, site, bearing_radians) - scarp_widths_world
    lowest_world: np.ndarray = wrap.ring_radius_world + RING_SCARP_RING_MARGIN_WORLD - scarp_widths_world
    radii_world: np.ndarray = np.minimum(
        np.clip(_draw_yard_radii_world(site, offset_radians, half_opening_radians, seed), lowest_world,
                RING_MAX_EDGE_WORLD), edge_room_world)
    labels: list[int] = _seat_ring_masses(region & inside, site, radii_world, profile, placed, seed)
    mass_cells: np.ndarray = np.isin(placed.labels, labels)
    radii_world = np.minimum(_push_shelf_past_masses(radii_world, distance_world, _measure_bearing_bins(bearing_radians),
                                                     mass_cells, site.yard_radius_world), edge_room_world)
    past_edge_ratio: np.ndarray = (distance_world - radii_world) / scarp_widths_world
    raise_ratio: np.ndarray = np.clip(1.0 - past_edge_ratio, 0.0, 1.0)
    # The foot runs down the scarp and fades over one more scarp width beyond it.
    # The ground past the shelf edge is lowered to the plain's level down the scarp and as far again beyond it, so the
    # scarp falls the whole step even where the generated ground rises toward the yard (rays east of
    # Hoth Team_00 met no Steep where the plain stood level with the shelf).
    foot_ratio: np.ndarray = np.where(past_edge_ratio > 0.0, np.clip(2.0 - past_edge_ratio, 0.0, 1.0), 0.0)
    floor: np.ndarray = (distance_world < radii_world) & ~mass_cells
    return labels, RingYard(floor, mass_cells, raise_ratio, foot_ratio,
                            max(wrap.shelf_step_world, RING_MIN_STEP_WORLD))


def seat_massif(region: np.ndarray, massif: _MassifShape, site: BaseSite, placed: _PlacedMassifs,
                gap_cells: float, max_cells: float, fringe_steps: int, outline: _OutlineField) -> int | None:
    """Seat one shape behind a base, mutating placed only when a bounded geometric try fits."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(region.shape)
    distances_world: np.ndarray = np.hypot(rows - site.row_cell, cols - site.col_cell) * shaping.CELL
    marker_cells: np.ndarray = np.array((site.row_cell, site.col_cell))
    min_cells: float = MASSIF_MIN_HECTARES * SQUARE_WORLD_PER_HECTARE / CELL_AREA_WORLD
    for attempt in range(MASSIF_SHRINK_ATTEMPTS + 1):
        shape: _MassifShape = replace(massif, area_cells=massif.area_cells * MASSIF_SHRINK_AREA_RATIO ** attempt)
        minor_cells: float = math.sqrt(shape.area_cells / (SUPER_ELLIPSE_AREA_FACTOR * shape.elongation))
        for offset_degrees in BACKING_BEARING_TRIES_DEGREES:
            bearing_radians: float = site.back_bearing_radians + math.radians(offset_degrees)
            direction: np.ndarray = np.array((math.sin(bearing_radians), math.cos(bearing_radians)))
            centre_cells: np.ndarray = marker_cells + direction * (BASE_YARD_RADIUS_WORLD / shaping.CELL + minor_cells)
            shape = replace(shape, heading_radians=bearing_radians + QUARTER_TURN_RADIANS)
            cells: np.ndarray = _draw_massif_cells(region, centre_cells, shape, outline)
            if not cells.any():
                continue
            near_world: float = float(distances_world[cells].min())
            # Slide along the bearing once so the drawn outline's nearest edge meets the yard edge.
            centre_cells += direction * (BASE_YARD_RADIUS_WORLD - near_world) / shaping.CELL
            cells = _draw_massif_cells(region, centre_cells, shape, outline)
            if not cells.any():
                continue
            near_world = float(distances_world[cells].min())
            footprint: np.ndarray = relief_raster.grow_mask(cells, fringe_steps)
            keeps_shape: bool = cells.sum() >= max(min_cells, shape.area_cells * BACKING_MIN_KEPT_AREA_RATIO)
            meets_yard: bool = BASE_YARD_RADIUS_WORLD <= near_world <= BASE_YARD_RADIUS_WORLD + BACKING_EDGE_TOLERANCE_WORLD
            keeps_gap: bool = placed.clearance_cells[cells].min() >= gap_cells
            fits: bool = keeps_shape and footprint.sum() <= max_cells
            can_seat: bool = fits and meets_yard and keeps_gap
            if can_seat:
                _add_massif(placed, cells, centre_cells)
                return len(placed.centres)
    return None


def seat_separator(region: np.ndarray, heap: SeparatorHeap, site: BaseSite, profile: ReliefProfile,
                   placed: _PlacedMassifs, gap_cells: float, outline: _OutlineField) -> bool:
    """Seat (mutating placed) one small heap across the approach ring, its long axis along the ring and as long as
    the arc it must block, thinned by the learned massif elongation; False when it loses over
    BACKING_MIN_KEPT_AREA_RATIO of its shape to the yard or region edge or crowds a placed massif's valley."""
    major_cells: float = heap.width_world / 2.0 / shaping.CELL
    elongation: float = max(profile.massif_elongation_p50, 1.0)
    minor_cells: float = major_cells / elongation
    shape: _MassifShape = _MassifShape(SUPER_ELLIPSE_AREA_FACTOR * major_cells * minor_cells, elongation,
                                       heap.bearing_radians + QUARTER_TURN_RADIANS)
    # Same convention as BaseSite.back_bearing_radians: rows step with the sine, columns with the cosine.
    direction: np.ndarray = np.array((math.sin(heap.bearing_radians), math.cos(heap.bearing_radians)))
    centre_cells: np.ndarray = np.array((site.row_cell, site.col_cell)) + direction * heap.distance_world / shaping.CELL
    cells: np.ndarray = _draw_massif_cells(region, centre_cells, shape, outline)
    min_cells: float = MASSIF_MIN_HECTARES * SQUARE_WORLD_PER_HECTARE / CELL_AREA_WORLD
    keeps_shape: bool = cells.sum() >= max(min_cells, shape.area_cells * BACKING_MIN_KEPT_AREA_RATIO)
    if not keeps_shape or placed.clearance_cells[cells].min() < gap_cells:
        return False
    _add_massif(placed, cells, centre_cells)
    return True


@dataclass(frozen=True)
class _SeededPlacement:
    """What every draw of the seeded massifs shares: where they may stand, the shapes left after the seated ones,
    and _place_massif's spacing, gap, size cap, fringe and outline."""
    available: np.ndarray
    shapes: list[_MassifShape]
    spacing_cells: float
    gap_cells: float
    max_cells: float
    fringe_steps: int
    outline: _OutlineField
    has_measured_support: bool


def _copy_placed(placed: _PlacedMassifs) -> _PlacedMassifs:
    return _PlacedMassifs(placed.labels.copy(), placed.clearance_cells.copy(), placed.nearest_labels.copy(),
                          list(placed.centres))


def _steer_seed_weight_ratio(placed: _PlacedMassifs, region: np.ndarray, learned_ratio: float,
                             weight_ratio: float) -> float:
    """weight_ratio scaled by learned over the placed massifs' evenness, within the seed weight floor and ceiling."""
    measured_ratio: float = relief_profile.measure_evenness_ratio(placed.labels > 0, region)
    # No massif in the inner third reads 0: pull the next one inward as far as the ceiling allows.
    steer_ratio: float = learned_ratio / measured_ratio if measured_ratio > 0.0 else MAX_SEED_WEIGHT_RATIO
    return float(np.clip(weight_ratio * steer_ratio, MIN_SEED_WEIGHT_RATIO, MAX_SEED_WEIGHT_RATIO))


def _place_seeded_massifs_evenly(region: np.ndarray, profile: ReliefProfile, seed: int, seated: _PlacedMassifs,
                                 settings: _SeededPlacement, generator: np.random.Generator) -> _PlacedMassifs:
    """seated plus the seeded massifs, redrawn while their evenness departs more than
    MASSIF_EVENNESS_TOLERANCE_RATIO from the learned ratio (MASSIF_EVENNESS_ATTEMPTS draws at most), each redraw
    steering the inner seed weight after every massif (_steer_seed_weight_ratio); of the draws placing as many
    massifs as the first, the evenest wins."""
    # A learned evenness of almost 0 is judged at the seed weight floor, so a ratio to it stays finite.
    learned_ratio: float = max(profile.massif_evenness_ratio, MIN_SEED_WEIGHT_RATIO)
    best: _PlacedMassifs | None = None
    best_key: tuple[bool, float] = (True, math.inf)
    first_count: int = 0
    for attempt in range(MASSIF_EVENNESS_ATTEMPTS):
        placed: _PlacedMassifs = _copy_placed(seated)
        draw_generator: np.random.Generator = (generator if attempt == 0 else np.random.default_rng(
            seed + SEED_LAYOUT + attempt * MASSIF_EVENNESS_RETRY_SEED_STEP))
        weight_ratio: float = learned_ratio
        for massif in settings.shapes:
            seed_weights: np.ndarray = _build_seed_weights(settings.available, weight_ratio)
            _place_massif(settings.available, massif, placed, seed_weights, settings.spacing_cells, settings.gap_cells,
                          settings.max_cells, settings.fringe_steps, settings.outline, draw_generator,
                          has_measured_support=settings.has_measured_support)
            # The first draw is left unsteered, so a layout already in range is the one earlier versions drew.
            if attempt > 0:
                weight_ratio = _steer_seed_weight_ratio(placed, region, learned_ratio, weight_ratio)
        departure_ratio: float = abs(relief_profile.measure_evenness_ratio(placed.labels > 0, region)
                                     / learned_ratio - 1.0)
        if attempt == 0:
            first_count = len(placed.centres)
        # A redraw that drops a massif the first draw placed never wins over one that keeps the count.
        is_short: bool = len(placed.centres) < first_count
        key: tuple[bool, float] = (is_short, departure_ratio)
        if key < best_key:
            best, best_key = placed, key
        if departure_ratio <= MASSIF_EVENNESS_TOLERANCE_RATIO and not is_short:
            break
    assert best is not None, "MASSIF_EVENNESS_ATTEMPTS must allow at least one draw"
    return best


def _straighten(shape: _MassifShape, profile: ReliefProfile) -> _MassifShape:
    """shape as the straight generator draws it: no bend, the axis ratio scaled back to the learned elongation. A
    backing massif is seated straight behind its base: as arcs, Hoth's two seated under a fifth of their target."""
    if shape.bend_radians == 0.0:
        return shape
    straight_ratio: float = profile.massif_elongation_p50 / _choose_elongation_p50(profile)
    return replace(shape, elongation=max(shape.elongation * straight_ratio, 1.0), bend_radians=0.0, links=())


def build_massifs(region: np.ndarray, profile: ReliefProfile, seed: int,
                   base_sites: tuple[BaseSite, ...] = (),
                   yard_sites: tuple[BaseSite, ...] = (),
                   separators: tuple[BaseSeparators, ...] = (),
                   wall_region: np.ndarray | None = None) -> MassifLayout:
    """The learned count of discrete massifs over region, seated separator heaps included, largest first, none
    closer to another than the valley gap (MASSIF_GAP_CORRIDOR_RATIO of the learned corridor width).

    base_sites each get a massif seated behind them, taken from BACKING_MASSIF_AREA_PERCENTILE_RATIO down; yard_sites (markers already backed by an
    earlier call) only keep their yard clear. Every site's yard is kept clear. separators' heaps are seated after the
    backing massifs, before the seeded ones, so those keep their valley from the heaps. A ring base's shelf (seat_wrap)
    is drawn on wall_region (default the whole map), which may run past region."""
    region_km2: float = float(region.sum()) * shaping.CELL ** 2 / SQUARE_WORLD_PER_KM2
    wanted: int = round(profile.massifs_per_km2 * region_km2)
    placed: _PlacedMassifs = _PlacedMassifs(np.zeros(region.shape, dtype=np.int32), np.full(region.shape, np.inf),
                                            np.zeros(region.shape, dtype=np.int32), [])
    # A profile without massifs (outcrops too small to join), or a region too small for one, gets open ground only.
    available: np.ndarray = exclude_base_yards(region, base_sites + yard_sites)
    seated: list[int | None] = [None] * len(base_sites)
    has_no_room: bool = wanted == 0 or profile.massif_area_p50_hectares <= 0.0 or not available.any()
    if has_no_room:
        return MassifLayout(placed.labels, 0, np.zeros(region.shape, dtype=bool), tuple(seated))
    generator: np.random.Generator = np.random.default_rng(seed + SEED_LAYOUT)
    # Largest first, so the big massifs find room and the small ones fill between them.
    shapes: list[_MassifShape] = _draw_massif_shapes(profile, wanted, generator, seed)
    spacing_cells: float = MASSIF_SEED_SPACING_RATIO * math.sqrt(region.sum() / wanted)
    has_measured_support: bool = profile.has_measured_rock and profile.massif_area_share > 0.0
    gap_ratio: float = MEASURED_GAP_CORRIDOR_RATIO if has_measured_support else MASSIF_GAP_CORRIDOR_RATIO
    gap_cells: float = (gap_ratio * profile.corridor_width_p50_world
                        + 2.0 * MEASURED_FRINGE_WORLD) / shaping.CELL
    max_cells: float = (MAX_MASSIF_AREA_P90_RATIO * profile.massif_area_p90_hectares * SQUARE_WORLD_PER_HECTARE
                        / shaping.CELL ** 2)
    outline: _OutlineField = _build_outline_field(region.shape, seed, is_bent_relief(profile))
    # Reserved on every profile: reserving it only where domes crowd the valleys let a shape drawn at the cap measure
    # over it (plain arid seed 0: 74.6 ha against a 73.2 ha limit).
    fringe_steps: int = math.ceil(MEASURED_FRINGE_WORLD / shaping.CELL)
    # Seating the two largest took temperate evenness from a mean of 0.59 to 0.31 over seeds 0-8: they hold about
    # half the massif area. So the bases take the shapes from the learned percentile index on, in site order.
    first_seat_index: int = round((1.0 - BACKING_MASSIF_AREA_PERCENTILE_RATIO) * (len(shapes) - 1))
    seated_shape_indices: set[int] = set()
    # A ring's target is the rock its first mass drew: the shelf sizes its masses (seat_wrap), not a drawn shape.
    wall_targets_cells: dict[int, float] = {}
    ring_yards: list[RingYard] = []
    # A ring's masses past its first take the place of the smallest seeded shapes, as separator heaps do below.
    extra_ring_masses: int = 0
    for site_index, (site, shape_index) in enumerate(zip(base_sites, range(first_seat_index, len(shapes)))):
        if site.wrap is not None:
            # Only the other bases' yards are kept clear: this yard's own lobes may come inside its median radius.
            other_sites: tuple[BaseSite, ...] = tuple(
                other for other in base_sites + yard_sites
                if (other.row_cell, other.col_cell) != (site.row_cell, site.col_cell))
            labels: list[int]
            ring_yard: RingYard
            labels, ring_yard = seat_wrap(
                exclude_base_yards(np.ones_like(region) if wall_region is None else wall_region, other_sites),
                region, site, profile, placed, seed + site_index)
            ring_yards.append(ring_yard)
            # Seeded massifs keep their valley from the shelf as from any massif.
            available &= ~relief_raster.grow_mask(ring_yard.raise_ratio > 0.0, math.ceil(gap_cells))
            seated[site_index] = labels[0] if labels else None
            extra_ring_masses += max(len(labels) - 1, 0)
            if labels:
                wall_targets_cells[site_index] = float(np.count_nonzero(placed.labels == labels[0]))
        else:
            seated[site_index] = seat_massif(available, _straighten(shapes[shape_index], profile), site, placed,
                                             gap_cells, max_cells, fringe_steps, outline)
        if seated[site_index] is not None:
            seated_shape_indices.add(shape_index)
    # The shared warp shifts cells by up to MASK_WARP_AMPLITUDE_WORLD, more than a separator's half depth, and cut
    # most of them in pieces; separators keep only the roughness.
    unwarped_rows: np.ndarray
    unwarped_cols: np.ndarray
    unwarped_rows, unwarped_cols = np.indices(region.shape, dtype=np.float64)
    separator_outline: _OutlineField = _OutlineField(unwarped_rows, unwarped_cols, outline.roughness)
    seated_separator_count: int = sum(
        seat_separator(available, heap, base.site, profile, placed, gap_cells, separator_outline)
        for base in separators for heap in base.heaps)
    # Unchosen and unseated shapes keep their largest-first order, so the largest is placed by the seeds as before.
    remaining: list[_MassifShape] = [shape for index, shape in enumerate(shapes) if index not in seated_shape_indices]
    # A seated separator heap takes the place of the smallest seeded shape while the reference's base massif share of
    # the learned massifs (backing seats first) has room, and is added on top past it: all added on top, an earlier forest test
    # read 18 massifs against 13; all in place, Endor 8x8 kept about 2 interior massifs where shipped Endor's 11
    # massifs all stand clear of its bases.
    base_slot_count: int = max(round(profile.base_massif_share * wanted) - len(seated_shape_indices), 0)
    replaced_count: int = min(seated_separator_count + extra_ring_masses, base_slot_count)
    remaining = remaining[:max(len(remaining) - replaced_count, 0)]
    seeded_placement: _SeededPlacement = _SeededPlacement(available, remaining, spacing_cells, gap_cells, max_cells,
                                                 fringe_steps, outline, has_measured_support)
    placed = _place_seeded_massifs_evenly(region, profile, seed, placed, seeded_placement, generator)
    targets_cells: list[float | None] = [shape.area_cells for shape in shapes[first_seat_index:]]
    seats: tuple[BackingSeat, ...] = tuple(
        _describe_seat(placed.labels, site, label, wall_targets_cells.get(
            index, targets_cells[index] if index < len(targets_cells) else None))
        for index, (site, label) in enumerate(zip(base_sites, seated)))
    return MassifLayout(placed.labels, len(placed.centres), _find_valley_skeleton(placed, region), tuple(seated), seats,
                        seated_separator_count, tuple(ring_yards))


def _describe_seat(labels: np.ndarray, site: BaseSite, label: int | None, target_cells: float | None) -> BackingSeat:
    target_hectares: float | None = None if target_cells is None else target_cells * CELL_AREA_WORLD / SQUARE_WORLD_PER_HECTARE
    if label is None:
        return BackingSeat(target_hectares, None)
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(labels == label)
    # Same convention as BaseSite.back_bearing_radians: rows step with the sine, columns with the cosine.
    bearing_radians: float = math.atan2(float(rows.mean()) - site.row_cell, float(cols.mean()) - site.col_cell)
    return BackingSeat(target_hectares, bearing_radians)


def _draw_peak_ratios(layout: MassifLayout, profile: ReliefProfile, seed: int) -> np.ndarray:
    """Each massif's peak, per label from 1. A bent reference's seeded massifs spread lognormally about 1 by its
    learned massif_peak_log_sd; the
    massifs seated round the bases keep 1, and every other reference keeps 1 for all, so its relief is unchanged."""
    peaks: np.ndarray = np.ones(layout.count)
    if not is_bent_relief(profile):
        return peaks
    generator: np.random.Generator = np.random.default_rng(seed + SEED_MASSIF_PEAKS)
    peaks = np.exp(generator.normal(0.0, profile.massif_peak_log_sd, layout.count))
    seated_indices: list[int] = [label - 1 for label in layout.seated_base_labels if label is not None]
    peaks[seated_indices] = 1.0
    return peaks


def _build_crest_variation(shape: tuple[int, int], profile: ReliefProfile, seed: int) -> np.ndarray:
    """A bent reference's crest height multiplier: lognormal lattice noise of CREST_VARIATION_SCALE_WORLD whose log
    spread is CREST_VARIATION_SHARE_RATIO of the learned crest CV along the spine (shipped Hoth 0.40; an earlier run flat-topped
    crescents read 0.23), so a ridge rises and dips along its length."""
    noise: np.ndarray = relief_raster.normalize(relief_raster.lattice_noise(
        shape, CREST_VARIATION_SCALE_WORLD, np.random.default_rng(seed + SEED_CREST_VARIATION)))
    return np.exp(CREST_VARIATION_SHARE_RATIO * profile.ridge_crest_cv * noise)


def build_massif_body_unit(layout: MassifLayout, profile: ReliefProfile, seed: int) -> np.ndarray:
    """Each massif rising from its edge over the learned flank width to a plateau, its foot softened into the valley
    floor, peaking at its _draw_peak_ratios height; the overall amplitude is solved by generate_relief.

    Each massif is scaled to its own peak after softening: softened together, small massifs sank to a fraction of the
    big ones, and a free lognormal height per massif let one or two tall ones carry the whole band (blob kurtosis 7-16
    against the references' 3.4-6.7). So only a bent reference spreads the peaks, by its own measured spread.
    """
    inset_world: np.ndarray = relief_raster.measure_distance_cells(~layout.mask) * shaping.CELL
    flank_width_world: float = max(profile.massif_flank_width_world, MIN_FLANK_WIDTH_WORLD)
    rise_ratio: np.ndarray = np.where(layout.mask, 1.0 - _shape_flank(inset_world / flank_width_world), 0.0)
    soften_world: float = min(BODY_FOOT_SOFTEN_FLANK_RATIO * flank_width_world, MAX_BODY_FOOT_SOFTEN_WORLD)
    peak_ratios: np.ndarray = _draw_peak_ratios(layout, profile, seed)
    if is_bent_relief(profile):
        rise_ratio = rise_ratio * _build_crest_variation(layout.labels.shape, profile, seed)
    body: np.ndarray = np.zeros(layout.labels.shape)
    for label in range(1, layout.count + 1):
        softened: np.ndarray = relief_raster.low_pass_relief(np.where(layout.labels == label, rise_ratio, 0.0),
                                                             soften_world)
        body += softened / softened.max() * peak_ratios[label - 1]
    return body


def _measure_band(field: np.ndarray, low_scale_world: float, high_scale_world: float) -> np.ndarray:
    """field's low-pass at low_scale_world (the field itself for 0) minus its low-pass at high_scale_world."""
    finer: np.ndarray = relief_raster.low_pass_relief(field, low_scale_world) if low_scale_world else field
    return finer - relief_raster.low_pass_relief(field, high_scale_world)


def solve_band_amplitude(base_world: np.ndarray, unit: np.ndarray, cells: np.ndarray, low_scale_world: float,
                         high_scale_world: float, target_rms_world: float) -> float:
    """The multiplier a >= 0 of unit whose band (low_scale_world to high_scale_world) of base_world + a * unit has
    the standard deviation target_rms_world over cells; 0 when the base alone already reaches it.

    The band is linear, so its variance is a quadratic in a: var(B) + 2a cov(B, U) + a^2 var(U).
    """
    base_band: np.ndarray = _measure_band(base_world, low_scale_world, high_scale_world)[cells]
    unit_band: np.ndarray = _measure_band(unit, low_scale_world, high_scale_world)[cells]
    unit_variance: float = float(unit_band.var())
    if unit_variance <= relief_raster.NORMALIZE_EPSILON:
        return 0.0
    covariance: float = float(np.mean((base_band - base_band.mean()) * (unit_band - unit_band.mean())))
    discriminant: float = covariance ** 2 - unit_variance * (float(base_band.var()) - target_rms_world ** 2)
    if discriminant < 0.0:
        return 0.0
    return float(np.clip((-covariance + math.sqrt(discriminant)) / unit_variance, 0.0, MAX_BAND_AMPLITUDE_WORLD))


def splat_domes(placement: np.ndarray, spacing_world: float, generator: np.random.Generator) -> np.ndarray:
    """Cosine-bell domes of DOME_RADIUS_RATIO x spacing at cells drawn with probability ~ placement,
    DOME_DENSITY_RATIO per spacing^2 of placement area, each with a lognormal height."""
    radius_cells: float = max(spacing_world * DOME_RADIUS_RATIO / shaping.CELL, 1.0)
    count: int = int(placement.sum() * shaping.CELL ** 2 / spacing_world ** 2 * DOME_DENSITY_RATIO)
    impulses: np.ndarray = np.zeros(placement.size)
    if count > 0:
        picks: np.ndarray = generator.choice(placement.size, size=count, p=placement.ravel() / placement.sum())
        np.add.at(impulses, picks, np.exp(generator.normal(0.0, DOME_HEIGHT_LOG_SD, count)))
    reach_cells: int = int(math.ceil(radius_cells))
    offsets: np.ndarray = np.arange(-reach_cells, reach_cells + 1)
    distance_ratio: np.ndarray = np.hypot(offsets[:, None], offsets[None, :]) / radius_cells
    bell: np.ndarray = np.where(distance_ratio < 1.0,
                                0.5 * (1.0 + np.cos(math.pi * np.minimum(distance_ratio, 1.0))), 0.0)
    # FFT round-off leaves tiny negatives where no dome reaches; heaps raise to a fractional power, so clamp them.
    return np.maximum(relief_raster.convolve(impulses.reshape(placement.shape), bell), 0.0)


def _build_dome_placements(inset_cells: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where big and small domes may stand: big ones favour a massif's heart, small ones also its fringe.
    inset_cells is the signed distance to the massif edge, positive inside."""
    margin_ratio: np.ndarray = inset_cells / (MASK_EDGE_WORLD / shaping.CELL)
    big: np.ndarray = (relief_raster.smoothstep(margin_ratio)
                       * relief_raster.grow_mask(mask, BIG_DOME_REACH_STEPS))
    small: np.ndarray = (relief_raster.smoothstep(margin_ratio + FRINGE_RATIO)
                         * relief_raster.grow_mask(mask, SMALL_DOME_REACH_STEPS))
    return big, small


def build_heap_unit(mask: np.ndarray, profile: ReliefProfile, seed: int) -> np.ndarray:
    """Unit-amplitude lumps on the massifs: piles of domes over mask.

    Domes retain their lobes inside the body and ease to zero over MASK_EDGE_WORLD at its edge. Their support cannot
    bridge the valley, even when the learned knob spacing makes the individual domes wider than the valley.
    """
    inset_cells: np.ndarray = (relief_raster.measure_distance_cells(~mask)
                               - relief_raster.measure_distance_cells(mask))
    placement_big: np.ndarray
    placement_small: np.ndarray
    placement_big, placement_small = _build_dome_placements(inset_cells, mask)
    dome_generator: np.random.Generator = np.random.default_rng(seed + SEED_DOMES)
    has_measured_rock: bool = profile.has_measured_rock
    lump_spacing_world: float = profile.knob_spacing_world * (1.0 if has_measured_rock else KNOB_SCALE_RATIO)
    big_spacing_ratio: float = 1.0 if has_measured_rock else BIG_DOME_SPACING_RATIO
    big: np.ndarray = sum(splat_domes(placement_big / len(DOME_SIZE_SPREAD_RATIOS),
                                      lump_spacing_world * big_spacing_ratio * size_ratio, dome_generator)
                          for size_ratio in DOME_SIZE_SPREAD_RATIOS)
    small: np.ndarray = splat_domes(placement_small, lump_spacing_world * SMALL_DOME_SPACING_RATIO,
                                    dome_generator)
    platform: np.ndarray = PLATFORM_RATIO * relief_raster.low_pass_relief(big, PLATFORM_SMOOTH_WORLD)
    grain: np.ndarray = np.abs(relief_raster.lattice_noise(mask.shape, ROCK_GRAIN_SCALE_WORLD,
                                                           np.random.default_rng(seed + SEED_GRAIN)))
    grain = grain / grain.mean() - 1.0
    domes: np.ndarray = big + SMALL_DOME_WEIGHT_RATIO * small
    grain_ratio: float = 0.0 if has_measured_rock else ROCK_GRAIN_RATIO
    heap_unit: np.ndarray = ((domes + platform) ** PEAK_COMPRESSION_POWER
                             * (1.0 + grain_ratio * grain))
    warped: np.ndarray = relief_raster.warp(heap_unit, np.random.default_rng(seed + SEED_DOME_WARP),
                                            DOME_WARP_SCALE_WORLD, DOME_WARP_AMPLITUDE_WORLD)
    # Dome centres stay on a body, but their radii scale with knob spacing (Felucia reaches 225 units). Ease their
    # tails to zero at the body's edge; measurement alone then occupies the reserved fringe of the valley.
    fringe_weight: np.ndarray = relief_raster.smoothstep(inset_cells * shaping.CELL / MASK_EDGE_WORLD)
    eased_domes: np.ndarray = warped * fringe_weight
    if not has_measured_rock:
        return eased_domes
    # A lattice has about two samples per local maximum. A bounded carrier fills the spaces between
    # discrete knobs; additive Poisson piles left holes and allowed coincident knobs to become needles.
    carrier: np.ndarray = relief_raster.lattice_noise(
        mask.shape, profile.knob_spacing_world * KNOB_LATTICE_SPACING_RATIO,
        np.random.default_rng(seed + SEED_DOMES))
    carrier = relief_raster.smoothstep((carrier + KNOB_CARRIER_RANGE_SD / 2) / KNOB_CARRIER_RANGE_SD)
    dome_peak: float = float(np.percentile(eased_domes[mask], RISE_P90_PERCENT))
    texture: np.ndarray = (KNOB_CARRIER_WEIGHT_RATIO * carrier
        + (1.0 - KNOB_CARRIER_WEIGHT_RATIO)
        * np.minimum(eased_domes / max(dome_peak, relief_raster.NORMALIZE_EPSILON), 1.0))
    # Lumps roughen a body's surface. A positive-only pile adds a second pedestal as well as texture.
    support_weight: np.ndarray = relief_raster.smoothstep(
        (inset_cells * shaping.CELL + MEASURED_FRINGE_WORLD) / MASK_EDGE_WORLD)
    return (texture - float(texture[mask].mean())) * support_weight


def fit_lone_heap_shape(footprint: np.ndarray) -> tuple[np.ndarray, _MassifShape]:
    """The centre (row, col cells) and super-ellipse that span footprint along and across its principal axis: a lone
    heap's drawn shape (draw_lone_heap_cells), so its ends reach the footprint's ends."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(footprint)
    centre: np.ndarray = np.array((rows.mean(), cols.mean()))
    _, axes = np.linalg.eigh(np.cov(np.vstack((cols - centre[1], rows - centre[0]))))
    # eigh sorts the eigenvalues ascending, so the last eigenvector is the long axis, as (col, row).
    heading_radians: float = math.atan2(axes[1, -1], axes[0, -1])
    along: np.ndarray = (cols - centre[1]) * math.cos(heading_radians) + (rows - centre[0]) * math.sin(heading_radians)
    across: np.ndarray = (rows - centre[0]) * math.cos(heading_radians) - (cols - centre[1]) * math.sin(heading_radians)
    # A cell reaches half a cell past its centre on each side.
    major_cells: float = (float(along.max() - along.min()) + 1.0) / 2.0
    minor_cells: float = max((float(across.max() - across.min()) + 1.0) / 2.0, 1.0)
    return centre, _MassifShape(SUPER_ELLIPSE_AREA_FACTOR * major_cells * minor_cells,
                                max(major_cells / minor_cells, 1.0), heading_radians)


def draw_lone_heap_cells(footprint: np.ndarray, region: np.ndarray, profile: ReliefProfile, seed: int) -> np.ndarray:
    """A lone heap's outline over footprint, inside region, drawn as the reference's massifs are (_draw_massif_cells):
    the super-ellipse spanning the footprint (fit_lone_heap_shape) read at the massif outline field's warped
    coordinates and roughened, so no edge of a box or ring-sector footprint survives as a straight face."""
    centre: np.ndarray
    shape: _MassifShape
    centre, shape = fit_lone_heap_shape(footprint)
    outline: _OutlineField = _build_outline_field(footprint.shape, seed, is_bent_relief(profile))
    # The warp carries a whole massif up to a few times its amplitude off its seed, which suits a seeded massif but
    # would carry a heap off the spot it was asked for. So the warp
    # is pinned at the heap's centre, and scaled down to LONE_HEAP_MAX_WARP_MINOR_RATIO of a narrow heap's half-width,
    # so it bends the outline without shearing the heap off its footprint.
    row, col = (int(index) for index in np.clip(np.rint(centre), 0, np.array(footprint.shape) - 1))
    grid_rows: np.ndarray
    grid_cols: np.ndarray
    grid_rows, grid_cols = np.indices(footprint.shape, dtype=np.float64)
    minor_world: float = math.sqrt(shape.area_cells / (SUPER_ELLIPSE_AREA_FACTOR * shape.elongation)) * shaping.CELL
    warp_ratio: float = min(1.0, LONE_HEAP_MAX_WARP_MINOR_RATIO * minor_world / MASK_WARP_AMPLITUDE_WORLD)
    row_shifts: np.ndarray = (outline.rows - grid_rows) - (outline.rows[row, col] - row)
    col_shifts: np.ndarray = (outline.cols - grid_cols) - (outline.cols[row, col] - col)
    pinned: _OutlineField = _OutlineField(grid_rows + warp_ratio * row_shifts, grid_cols + warp_ratio * col_shifts,
                                          outline.roughness)
    return _draw_massif_cells(region, centre, shape, pinned)


def draw_arc_heap_cells(region: np.ndarray, base_cells: tuple[float, float], arc: ArcSpan, profile: ReliefProfile,
                        seed: int) -> np.ndarray:
    """A heap along an arc round base_cells (row, col), inside region: a super-ellipse bent along the arc, reaching
    its whole length on the arc's own radius and the arc's half-depth either side of it at its middle, roughened as a
    massif's outline is.

    A base approach separator closes a run of the approach ring, so it follows the ring: a straight super-ellipse
    spanning the curved run bulged far past it toward the base, and the ring sector's own edge stood as a straight face
   . It takes no outline warp, as a bent reference's massifs take none: the warp bends a massif's
    axis, and an arc heap's axis is the ring (even pinned at its middle, the warp carried its ends 3 cells off it)."""
    roughness: np.ndarray = _build_outline_field(region.shape, seed, is_bent_relief(profile)).roughness
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(region.shape, dtype=np.float64)
    offset_rows: np.ndarray = rows - base_cells[0]
    offset_cols: np.ndarray = cols - base_cells[1]
    # Wrapped to (-pi, pi], so a point either side of the bearing reads its arc length from the middle.
    off_bearing_radians: np.ndarray = np.angle(np.exp(1j * (np.arctan2(offset_rows, offset_cols)
                                                            - arc.bearing_radians)))
    along_cells: np.ndarray = arc.radius_cells * off_bearing_radians
    across_cells: np.ndarray = np.hypot(offset_rows, offset_cols) - arc.radius_cells
    radius: np.ndarray = _measure_super_ellipse_radius(along_cells, across_cells,
                                                       arc.radius_cells * arc.half_angle_radians, arc.half_depth_cells)
    return _keep_largest_component((radius + roughness <= 1.0) & region)


def build_lone_heap_body(cells: np.ndarray, profile: ReliefProfile, seed: int,
                         max_flank_width_world: float = math.inf) -> np.ndarray:
    """A heap's body over cells (draw_lone_heap_cells, draw_arc_heap_cells), peaking at 1: a massif body
    (build_massif_body_unit) rising over the learned flank width, no wider than the heap's own half-width nor
    max_flank_width_world, its foot softened into the ground round it as a massif's is. A heap narrower than two flanks
    peaks in a rounded crest instead of the plateau a box hill's noise flattened; a heap that
    must read Steep (a base approach separator) narrows its flank with max_flank_width_world."""
    inset_world: float = float(relief_raster.measure_distance_cells(~cells).max()) * shaping.CELL
    flank_width_world: float = min(max(profile.massif_flank_width_world, MIN_FLANK_WIDTH_WORLD), inset_world,
                                   max_flank_width_world)
    layout: MassifLayout = MassifLayout(cells.astype(np.int32), 1, np.zeros(cells.shape, dtype=bool))
    body: np.ndarray = build_massif_body_unit(layout, replace(profile, massif_flank_width_world=flank_width_world),
                                              seed)
    return body / max(float(body.max()), relief_raster.NORMALIZE_EPSILON)


def build_lone_heap_world(cells: np.ndarray, profile: ReliefProfile, crest_world: float, seed: int) -> np.ndarray:
    """One heap over cells (draw_lone_heap_cells) in world units over the ground, never under it: its body
    (build_lone_heap_body) cresting at crest_world, plus the learned rock lumps (build_heap_unit) at the learned rock
    fine relief (lump band on a family profile), carried on the body so they fade out down its foot."""
    body: np.ndarray = build_lone_heap_body(cells, profile, seed)
    lumps: np.ndarray = build_heap_unit(cells, profile, seed)
    lump_rms_world: float = profile.rock_fine_rms_world if profile.has_measured_rock else profile.lump_band_rms_world
    lump_spread: float = float(lumps[cells].std())
    lump_world: np.ndarray = (lumps * lump_rms_world / lump_spread if lump_spread > relief_raster.NORMALIZE_EPSILON
                              else np.zeros(cells.shape))
    heap_world: np.ndarray = np.maximum((crest_world + lump_world) * body, 0.0)
    # The lumps may stack on the crest; the heap still peaks at crest_world, the tool's maximum height change.
    return heap_world * crest_world / max(float(heap_world.max()), relief_raster.NORMALIZE_EPSILON)


def _build_swell_unit(region: np.ndarray, seed: int) -> np.ndarray:
    """Unit-std swell that rises over SWELL_COVER_RATIO of the region and leaves the rest flat, with a soft foot."""
    swell: np.ndarray = relief_raster.fbm(region.shape, SWELL_SCALE_WORLD, SWELL_OCTAVES,
                                          np.random.default_rng(seed + SEED_SWELL))
    foot: float = float(np.quantile(swell[region], 1.0 - SWELL_COVER_RATIO))
    eased: np.ndarray = (swell - foot) * relief_raster.smoothstep((swell - foot) / SWELL_FOOT_SD)
    return eased / (eased[region].std() + relief_raster.NORMALIZE_EPSILON)


def build_trend(region: np.ndarray, profile: ReliefProfile, seed: int) -> np.ndarray:
    # Tier residuals have no rising rock: their level-relative texture keeps the legacy band interpretation.
    has_broad_ground: bool = profile.has_measured_rock and profile.ground_scale_world > 0.0
    scale_world: float = (max(profile.ground_scale_world, MIN_GROUND_LATTICE_SCALE_WORLD)
                           if has_broad_ground else TREND_SCALE_WORLD)
    amplitude_world: float = profile.ground_rms_world if has_broad_ground else profile.trend_rms_world
    trend: np.ndarray = relief_raster.lattice_noise(region.shape, scale_world,
                                                    np.random.default_rng(seed + SEED_TREND))
    if has_broad_ground:
        return build_floor_terraces(trend, region, profile)
    return _scale_to_spread(trend, region, amplitude_world)


def _scale_to_spread(field: np.ndarray, region: np.ndarray, spread_world: float) -> np.ndarray:
    return field * spread_world / (field[region].std() + relief_raster.NORMALIZE_EPSILON)


def build_floor_terraces(lattice: np.ndarray, region: np.ndarray, profile: ReliefProfile) -> np.ndarray:
    """One level floor at 0 with terraces stepping up over the learned over-floor share of region and basins stepping
    down under its learned under-floor share, cut from the broad lattice; the learned ground spread over region.

    A small map sees only a tilt in a very broad lattice; stepping it keeps valley floors level instead of stretching
    that tilt into ramps. The steps are one-sided because shipped broad ground is one floor with terraces over it
    (Endor: 27% of the open ground over the floor, 0.6% under it); a step at the lattice median split the floor in
    two levels a terrace height apart.
    Each flank lies inside its step's share, so the ground beside it stays exactly on the floor; the terraces' share
    is solved so the ground standing more than FLOOR_LEVEL_TOLERANCE_WORLD over the floor is the learned share
    (their low flanks stand under it). Basins keep the direct cut: a shortfall there only leaves more floor."""
    flank_width: float = GROUND_TERRACE_FLANK_WIDTH_SD * lattice[region].std() + relief_raster.NORMALIZE_EPSILON
    basins: np.ndarray = _step_over_share(-lattice, region, profile.ground_under_floor_share, flank_width)
    if profile.ground_over_floor_share <= 0.0:
        return _scale_to_spread(basins, region, profile.ground_rms_world)
    low_share: float = profile.ground_over_floor_share
    high_share: float = 1.0
    for _ in range(TERRACE_SHARE_SOLVE_STEPS):
        middle_share: float = 0.5 * (low_share + high_share)
        ground_world: np.ndarray = _scale_to_spread(
            _step_over_share(lattice, region, middle_share, flank_width) - basins, region, profile.ground_rms_world)
        terrace_share: float = float(np.mean(ground_world[region] > FLOOR_LEVEL_TOLERANCE_WORLD))
        if terrace_share < profile.ground_over_floor_share:
            low_share = middle_share
        else:
            high_share = middle_share
    terraces: np.ndarray = _step_over_share(lattice, region, 0.5 * (low_share + high_share), flank_width)
    return _scale_to_spread(terraces - basins, region, profile.ground_rms_world)


def _step_over_share(lattice: np.ndarray, region: np.ndarray, share: float, flank_width: float) -> np.ndarray:
    """0 up to the lattice level that share of region stands over, easing (smoothstep) up to 1 over flank_width
    beyond it, so all the rest of region stays exactly on the floor; all 0 for no share."""
    if share <= 0.0:
        return np.zeros(lattice.shape)
    foot: float = float(np.quantile(lattice[region], 1.0 - share))
    return relief_raster.smoothstep((lattice - foot) / flank_width)


def find_open_cells(region: np.ndarray, heap_mask: np.ndarray) -> np.ndarray:
    open_cells: np.ndarray = region & ~relief_raster.grow_mask(heap_mask, OPEN_GROUND_CLEARANCE_STEPS)
    # Heaps covering the whole region leave no open ground; the open-ground solves then read the region itself.
    return open_cells if open_cells.any() else region


def _shape_flank(position_ratio: np.ndarray) -> np.ndarray:
    """1 at position 0 (crest or heap edge), rounded there, falling straight to 0 at position 1 (foot) and beyond."""
    foot_level: float = math.hypot(1.0, CREST_ROUNDING_RATIO)
    cone: np.ndarray = foot_level - np.hypot(position_ratio, CREST_ROUNDING_RATIO)
    return np.maximum(cone, 0.0) / (foot_level - CREST_ROUNDING_RATIO)


def _measure_rolling_share(heights_world: np.ndarray, cells: np.ndarray) -> float:
    slopes_degrees: np.ndarray = slope_rule.slope_plane_world(heights_world)[cells]
    return float(np.mean(is_rolling_slope(slopes_degrees)))


def _solve_flank_height(unit_world: np.ndarray, cells: np.ndarray, flank_slope_degrees: float) -> float:
    """The multiplier of unit_world whose rolling cells (within cells) average flank_slope_degrees (bisection)."""
    low: float = 0.0
    high: float = MAX_FLANK_HEIGHT_WORLD
    for _ in range(FLANK_SOLVE_STEPS):
        middle: float = 0.5 * (low + high)
        slopes_degrees: np.ndarray = slope_rule.slope_plane_world(middle * unit_world)[cells]
        flanks: np.ndarray = slopes_degrees[is_rolling_slope(slopes_degrees)]
        # Forms too low to reach the band have no flank cells yet; they are raised.
        if not flanks.size or flanks.mean() < flank_slope_degrees:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def build_rolling_texture(shape: tuple[int, int], seed: int) -> np.ndarray:
    """The symmetric, warped fbm both the band and the islands are made of; zero mean, unit std."""
    texture: np.ndarray = relief_raster.fbm(shape, ROLLING_SCALE_WORLD, ROLLING_OCTAVES,
                                            np.random.default_rng(seed + SEED_ROLLING_TEXTURE), ROLLING_GAIN_RATIO)
    warped: np.ndarray = relief_raster.warp(texture, np.random.default_rng(seed + SEED_ROLLING_WARP),
                                            ROLLING_WARP_SCALE_WORLD, ROLLING_WARP_WORLD)
    return relief_raster.normalize(warped)


def measure_lobed_edge_distance(region: np.ndarray, heap_region: np.ndarray, seed: int) -> np.ndarray:
    """World distance to the edge of heap_region (positive inside, negative in the band), displaced by lobe noise."""
    band: np.ndarray = region & ~heap_region
    inside_world: np.ndarray = relief_raster.measure_distance_cells(band | ~region) * shaping.CELL
    outside_world: np.ndarray = relief_raster.measure_distance_cells(heap_region) * shaping.CELL
    generator: np.random.Generator = np.random.default_rng(seed + SEED_ROLLING_LOBE)
    lobes_world: np.ndarray = ROLLING_LOBE_WORLD * relief_raster.lattice_noise(region.shape, ROLLING_LOBE_SCALE_WORLD,
                                                                               generator)
    lobes_world += ROLLING_LOBE_FINE_WORLD * relief_raster.lattice_noise(region.shape, ROLLING_LOBE_FINE_SCALE_WORLD,
                                                                         generator)
    return np.where(band, -outside_world, inside_world) + lobes_world


def _solve_texture_amplitude(texture: np.ndarray, cells: np.ndarray, base_world: np.ndarray | float,
                             mean_slope_degrees: float) -> float:
    """The multiplier of texture whose mean census slope over cells (with base_world) is mean_slope_degrees."""
    low: float = 0.0
    high: float = MAX_ROLLING_AMPLITUDE_WORLD
    for _ in range(ROLLING_AMPLITUDE_SOLVE_STEPS):
        middle: float = 0.5 * (low + high)
        if slope_rule.slope_plane_world(base_world + middle * texture)[cells].mean() < mean_slope_degrees:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


@dataclass(frozen=True)
class RollingLayout:
    """Everything about the rolling ground except the island density, which build_rolling solves."""
    texture: np.ndarray
    sorted_texture: np.ndarray       # the texture over the region, ascending: its quantiles set the island level
    band_ground: np.ndarray          # band weight times the texture at the solved band amplitude
    band_weight: np.ndarray          # 1 deep in the band, 0 inside the playable area
    edge_zone: np.ndarray            # 1 in the zone just inside the lobed edge, where islands are denser
    foot_density: np.ndarray         # the wanted island density at heap feet, falling away from them
    field_noise: np.ndarray          # unit noise that gathers islands in fields
    interior_amplitude_world: float
    cap_degrees: float


def _build_rolling_layout(region: np.ndarray, profile: ReliefProfile, heap_region: np.ndarray,
                          heap_mask: np.ndarray, base_world: np.ndarray, seed: int) -> RollingLayout:
    texture: np.ndarray = build_rolling_texture(region.shape, seed)
    band: np.ndarray = region & ~heap_region
    cap_degrees: float = profile.open_rolling_slope_mean_degrees * ROLLING_CAP_RATIO
    # As high as the cap allows: the uncapped texture's mean slope is the cap, so capped flanks stand at it.
    interior_amplitude_world: float = _solve_texture_amplitude(texture, region, 0.0, cap_degrees)
    band_weight: np.ndarray = np.zeros(region.shape)
    edge_zone: np.ndarray = np.zeros(region.shape)
    band_amplitude_world: float = interior_amplitude_world
    if band.any():
        edge_world: np.ndarray = measure_lobed_edge_distance(region, heap_region, seed)
        band_core: np.ndarray = (edge_world < -BAND_CORE_OFFSET_WORLD).astype(float)
        band_weight = relief_raster.low_pass_relief(band_core, BAND_BLUR_SCALE_WORLD)
        edge_zone = relief_raster.low_pass_relief((edge_world < EDGE_ZONE_WORLD).astype(float), EDGE_FADE_WORLD)
    if band.any() and profile.band_mean_slope_degrees is not None:
        # Solved without the band weight: with it in place the band's steep share overshot (whole-map steep 1.5x).
        band_amplitude_world = _solve_texture_amplitude(texture, band, base_world, profile.band_mean_slope_degrees)
    foot_density: np.ndarray = np.zeros(region.shape)
    if heap_mask.any():
        heap_distance_world: np.ndarray = relief_raster.measure_distance_cells(heap_mask) * shaping.CELL
        foot_density = FOOT_DENSITY_RATIO * np.exp(-np.square(heap_distance_world / FOOT_REACH_WORLD))
    field_noise: np.ndarray = relief_raster.lattice_noise(region.shape, ROLLING_FIELD_SCALE_WORLD,
                                                          np.random.default_rng(seed + SEED_ROLLING_FIELD))
    return RollingLayout(texture, np.sort(texture[region]), band_weight * band_amplitude_world * texture, band_weight,
                         edge_zone, foot_density, field_noise, interior_amplitude_world, cap_degrees)


def _compose_rolling(layout: RollingLayout, interior_density: float) -> np.ndarray:
    """The band plus, inside it, the texture's mounds above the level that puts the wanted share of the region under
    mounds, slope-capped and rounded."""
    wanted_density_ratio: np.ndarray = (interior_density
                                        + (EDGE_DENSITY_RATIO - interior_density) * layout.edge_zone)
    wanted_density_ratio = np.clip(np.maximum(wanted_density_ratio, layout.foot_density)
                                   + ROLLING_FIELD_DENSITY_RATIO * layout.field_noise, 0.0, 1.0)
    last_index: int = layout.sorted_texture.size - 1
    level_indices: np.ndarray = np.clip(((1.0 - wanted_density_ratio) * last_index).astype(int), 0, last_index)
    island_level: np.ndarray = layout.sorted_texture[level_indices]
    above_level: np.ndarray = layout.texture - island_level
    islands: np.ndarray = above_level * relief_raster.smoothstep(above_level / ISLAND_FOOT_SOFT_RATIO)
    capped: np.ndarray = relief_raster.cap_slopes(layout.interior_amplitude_world * islands, layout.cap_degrees)
    interior: np.ndarray = relief_raster.low_pass_relief(capped, ROLLING_CREST_ROUNDING_WORLD)
    return layout.band_ground + (1.0 - layout.band_weight) * interior


def measure_fine_rms_world(heights_world: np.ndarray, cells: np.ndarray, scale_world: float) -> float:
    """RMS over cells of heights_world minus its terrain_noise low-pass at scale_world: the census fine relief."""
    residual_world: np.ndarray = heights_world - terrain_noise.low_pass_world(heights_world, scale_world)
    return float(np.sqrt(np.mean(np.square(residual_world[cells]))))


def measure_neighbour_rms_world(heights_world: np.ndarray, cells: np.ndarray) -> float:
    """RMS of the height steps between neighbouring cells both in cells: the playable relief frame_map's mountain
    floor reads (census._measure_masked_neighbour_relief)."""
    steps_world: np.ndarray = np.concatenate((np.diff(heights_world, axis=0)[cells[:-1] & cells[1:]],
                                              np.diff(heights_world, axis=1)[cells[:, :-1] & cells[:, 1:]]))
    return float(np.sqrt(np.mean(np.square(steps_world)))) if steps_world.size else 0.0


def solve_relief_floor_ratio(roomy_world: np.ndarray, full_world: np.ndarray, cells: np.ndarray,
                             min_neighbour_rms_world: float) -> float:
    """The smallest share (from 0) of the way from roomy_world back to full_world whose neighbour RMS over cells
    reaches min_neighbour_rms_world (bisection); 1 when even full_world stays under it."""
    def measure_blend(ratio: float) -> float:
        return measure_neighbour_rms_world(roomy_world + ratio * (full_world - roomy_world), cells)

    if measure_blend(0.0) >= min_neighbour_rms_world:
        return 0.0
    low: float = 0.0
    high: float = 1.0
    for _ in range(RELIEF_FLOOR_SOLVE_STEPS):
        middle: float = 0.5 * (low + high)
        if measure_blend(middle) >= min_neighbour_rms_world:
            high = middle
        else:
            low = middle
    return high


def measure_steep_share(heights_world: np.ndarray, cells: np.ndarray) -> float:
    """Share of cells at or over ROLLING_SLOPE_MAX_DEGREES (the census steep band's floor)."""
    return float(np.mean(slope_rule.slope_plane_world(heights_world)[cells] >= ROLLING_SLOPE_MAX_DEGREES))


@dataclass(frozen=True)
class RollingGround:
    """build_rolling's band and mounds: the layout and the solved island density, composed at any mound height."""
    layout: RollingLayout
    density: float

    def compose(self, mound_ratio: float = 1.0) -> np.ndarray:
        """The band plus the mounds at mound_ratio of their solved height."""
        lowered: RollingLayout = replace(self.layout,
                                         interior_amplitude_world=mound_ratio * self.layout.interior_amplitude_world)
        return _compose_rolling(lowered, self.density)


def build_rolling(region: np.ndarray, profile: ReliefProfile, heap_region: np.ndarray, heap_mask: np.ndarray,
                  base_world: np.ndarray, seed: int) -> RollingGround:
    """Rolling ground: beyond heap_region a billow band whose mean slope is the learned band slope; inside, whole
    mounds dense enough for the learned rolling share of heap_region (with base_world: the trend and heaps).

    The share counts heaps too, so the mounds also make up for heap feet gentler than the reference's. Without a band
    (a framed reference or a polygon) the mounds stand alone.
    """
    layout: RollingLayout = _build_rolling_layout(region, profile, heap_region, heap_mask, base_world, seed)
    low: float = 0.0
    high: float = 1.0
    for _ in range(ROLLING_DENSITY_SOLVE_STEPS):
        middle: float = 0.5 * (low + high)
        rolling_world: np.ndarray = _compose_rolling(layout, middle)
        if _measure_rolling_share(base_world + rolling_world, heap_region) < profile.playable_rolling_share:
            low = middle
        else:
            high = middle
    return RollingGround(layout, max(0.5 * (low + high), ROLLING_INTERIOR_MIN_DENSITY_RATIO))


def solve_fine_room_ratios(rolling: RollingGround, trend: np.ndarray, rest_world: np.ndarray, open_cells: np.ndarray,
                           room: ShelfRoom) -> tuple[float, float]:
    """The shares (each up to 1) of the mounds' solved height and of the trend whose open ground (with rest_world)
    stays at or under the room's fine relief ceiling, by bisection: the mounds lower first, and only when no mounds
    still leave it over the ceiling does the trend lower too.

    Height, not density: the edge zone and heap feet keep their own mound density, so thinning alone left the
    synthetic family reliefs over their ceiling with no interior mounds at all. The trend's terrace flanks alone read
    2.71-3.49 on Tatooine 6x6 against the reference's shelf-free 2.71, which left the shelves no room."""
    def measure_fine(mound_ratio: float, trend_ratio: float) -> float:
        return measure_fine_rms_world(trend_ratio * trend + rest_world + rolling.compose(mound_ratio), open_cells,
                                      room.fine_scale_world)

    def solve_largest_ratio(measure_fine_at: Callable[[float], float]) -> float:
        low: float = 0.0
        high: float = 1.0
        for _ in range(FINE_ROOM_SOLVE_STEPS):
            middle: float = 0.5 * (low + high)
            if measure_fine_at(middle) <= room.max_fine_rms_world:
                low = middle
            else:
                high = middle
        return low

    if measure_fine(1.0, 1.0) <= room.max_fine_rms_world:
        return 1.0, 1.0
    if measure_fine(0.0, 1.0) <= room.max_fine_rms_world:
        return solve_largest_ratio(lambda mound_ratio: measure_fine(mound_ratio, 1.0)), 1.0
    return 0.0, solve_largest_ratio(lambda trend_ratio: measure_fine(0.0, trend_ratio))


def _build_unit_apron(heap_mask: np.ndarray, width_world: float, variation: np.ndarray) -> np.ndarray:
    distance_world: np.ndarray = relief_raster.measure_distance_cells(heap_mask) * shaping.CELL
    return variation * _shape_flank(distance_world / width_world)


def build_aprons(region: np.ndarray, profile: ReliefProfile, heap_mask: np.ndarray, base_world: np.ndarray,
                 seed: int) -> np.ndarray:
    """Skirts that lift each heap's foot and fall away at the learned flank slope, as wide as it takes for the
    learned rolling share of region (with base_world: the trend and heaps)."""
    if not heap_mask.any():
        return np.zeros(region.shape)
    variation_noise: np.ndarray = relief_raster.lattice_noise(region.shape, APRON_VARIATION_SCALE_WORLD,
                                                              np.random.default_rng(seed + SEED_APRON))
    variation: np.ndarray = np.maximum(1.0 + APRON_VARIATION_RATIO * variation_noise, 0.0)
    reference_apron: np.ndarray = _build_unit_apron(heap_mask, APRON_REFERENCE_WIDTH_WORLD, variation)
    skirt: np.ndarray = (reference_apron > 0.0) & ~heap_mask & region
    # A skirt keeps its flank slope at any width when its height grows with it.
    height_per_width: float = (_solve_flank_height(reference_apron, skirt, profile.open_rolling_slope_mean_degrees)
                               / APRON_REFERENCE_WIDTH_WORLD)
    low: float = 0.0
    high: float = MAX_APRON_WIDTH_WORLD
    for _ in range(FLANK_SOLVE_STEPS):
        # At least one cell wide: _shape_flank divides by the width.
        middle: float = max(0.5 * (low + high), shaping.CELL)
        aprons: np.ndarray = height_per_width * middle * _build_unit_apron(heap_mask, middle, variation)
        if _measure_rolling_share(base_world + aprons, region) < profile.playable_rolling_share:
            low = middle
        else:
            high = middle
    width_world: float = max(0.5 * (low + high), shaping.CELL)
    return height_per_width * width_world * _build_unit_apron(heap_mask, width_world, variation)


def build_swell(region: np.ndarray, profile: ReliefProfile, open_cells: np.ndarray, base_world: np.ndarray,
                seed: int) -> np.ndarray:
    """The open-ground swell, its amplitude solved so the open ground's mean slope (with base_world: the trend and
    rolling ground) is the learned one.

    No fine grain: the shipped maps' open ground is flat at the cell scale, and grain there wrecked flat share.
    """
    swell: np.ndarray = _build_swell_unit(region, seed)
    low: float = 0.0
    high: float = MAX_SWELL_AMPLITUDE_WORLD
    for _ in range(OPEN_SLOPE_SOLVE_STEPS):
        middle: float = 0.5 * (low + high)
        slopes_degrees: np.ndarray = relief_raster.measure_slope_degrees(base_world + middle * swell)
        slope_degrees: float = float(slopes_degrees[open_cells].mean())
        if slope_degrees < profile.open_slope_mean_degrees:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high) * swell


def solve_body_rise_amplitude(base_world: np.ndarray, body_unit: np.ndarray, mask: np.ndarray,
                              target_rise_world: float) -> float:
    """The multiplier of body_unit whose massif cells (mask), standing on base_world, rise target_rise_world over the
    2400-unit trend at their 90th percentile (bisection; the rise is linear in the multiplier, its percentile not)."""
    base_rise: np.ndarray = (base_world - relief_raster.low_pass_relief(base_world, TREND_SCALE_WORLD))[mask]
    unit_rise: np.ndarray = (body_unit - relief_raster.low_pass_relief(body_unit, TREND_SCALE_WORLD))[mask]
    low: float = 0.0
    high: float = MAX_BODY_AMPLITUDE_WORLD
    for _ in range(BODY_RISE_SOLVE_STEPS):
        middle: float = 0.5 * (low + high)
        if np.percentile(base_rise + middle * unit_rise, RISE_P90_PERCENT) < target_rise_world:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _solve_steep_room_amplitude(compose_relief: Callable[[float], np.ndarray], base_world: np.ndarray,
                                cells: np.ndarray, amplitude_world: float, max_steep_share: float) -> float:
    """The largest lump amplitude up to amplitude_world whose massif relief (compose_relief) on base_world keeps the
    steep share over cells at or under max_steep_share (bisection); 0 when even bare bodies pass it."""
    def measure_steep(candidate_world: float) -> float:
        return measure_steep_share(base_world + compose_relief(candidate_world), cells)

    if measure_steep(amplitude_world) <= max_steep_share:
        return amplitude_world
    low_world: float = 0.0
    high_world: float = amplitude_world
    for _ in range(STEEP_ROOM_SOLVE_STEPS):
        middle_world: float = 0.5 * (low_world + high_world)
        if measure_steep(middle_world) <= max_steep_share:
            low_world = middle_world
        else:
            high_world = middle_world
    return low_world


def build_massif_relief(base_world: np.ndarray, body_unit: np.ndarray, lump_unit: np.ndarray, mask: np.ndarray,
                        cells: np.ndarray, profile: ReliefProfile, max_steep_share: float | None = None) -> np.ndarray:
    """Independent body rise and rock texture budgets; broad ground supplies its own height variation. With
    max_steep_share the lumps are then eased until the steep share over cells sits at or under it.

    Measured rock texture is fitted after floor clipping and peak easing, since both operations change its
    energy. Older family profiles and tier residuals retain their original map-wide band interpretation.
    """
    # A region too small for any massif (or a profile without them) keeps open ground only.
    if not mask.any():
        return np.zeros(base_world.shape)
    body_world: np.ndarray = solve_body_rise_amplitude(
        base_world, body_unit, mask, profile.massif_body_rise_world) * body_unit
    if profile.has_measured_rock:
        def compose_measured(amplitude_world: float) -> np.ndarray:
            return ease_massif_rise(np.maximum(body_world + amplitude_world * lump_unit, 0.0),
                                    profile.massif_body_rise_world, MEASURED_RISE_KNEE_RATIO,
                                    MEASURED_RISE_CEILING_RATIO)

        low_world: float = 0.0
        high_world: float = MAX_BAND_AMPLITUDE_WORLD
        for _ in range(BODY_RISE_SOLVE_STEPS):
            amplitude_world: float = (low_world + high_world) / 2
            fine_world: np.ndarray = _measure_band(base_world + compose_measured(amplitude_world), 0.0,
                                                   FINE_BAND_SCALE_WORLD)
            if fine_world[mask].std() < profile.rock_fine_rms_world:
                low_world = amplitude_world
            else:
                high_world = amplitude_world
        if max_steep_share is not None:
            high_world = _solve_steep_room_amplitude(compose_measured, base_world, cells, high_world, max_steep_share)
        return compose_measured(high_world)
    base_with_body_world: np.ndarray = base_world + body_world
    # The reference's lump band lives on its outcrops (outcrop_area_share of the region), these lumps on the drawn
    # massifs only: solved to the map-wide RMS over fewer cells they stood as needles (lump band on
    # target, kurtosis 10-14 against 5.45). So the target keeps the reference's band energy per rock cell. The fine
    # band stays map-wide, as shipped open ground carries cell-scale grain too.
    # A tier surface profile (the residual over its levels) learns no rise there (Mandalore -1.14): its lumps are not
    # outcrops, and tier_generator.build_surface rescales the relief to its own spread. Scaled or eased, Mandalore's
    # surface closed a base exit in the urban layer replay.
    has_rising_rock: bool = profile.massif_body_rise_world > 0.0
    dense_rock_share: float = (1.0 - ROCK_SHARE_TOLERANCE_RATIO) * profile.outcrop_area_share
    rock_share_ratio: float = (min(float(mask[cells].mean()) / dense_rock_share, 1.0) if has_rising_rock else 1.0)
    lump_target_world: float = profile.lump_band_rms_world * math.sqrt(rock_share_ratio)
    lump_amplitude_world: float = max(
        solve_band_amplitude(base_with_body_world, lump_unit, cells, 0.0, FINE_BAND_SCALE_WORLD,
                             profile.fine_band_rms_world),
        solve_band_amplitude(base_with_body_world, lump_unit, cells, FINE_BAND_SCALE_WORLD, LUMP_BAND_SCALE_WORLD,
                             lump_target_world))

    def compose_family(amplitude_world: float) -> np.ndarray:
        relief_world: np.ndarray = body_world + amplitude_world * lump_unit
        return ease_massif_rise(relief_world, profile.massif_body_rise_world) if has_rising_rock else relief_world

    if max_steep_share is not None:
        lump_amplitude_world = _solve_steep_room_amplitude(compose_family, base_world, cells, lump_amplitude_world,
                                                           max_steep_share)
    return compose_family(lump_amplitude_world)


def ease_massif_rise(relief_world: np.ndarray, body_rise_world: float,
                     knee_ratio: float = MASSIF_RISE_KNEE_RATIO,
                     ceiling_ratio: float = MASSIF_RISE_CEILING_RATIO) -> np.ndarray:
    """relief_world unchanged up to knee_ratio times body_rise_world, easing above it towards
    ceiling_ratio times body_rise_world (tanh: no kink at the knee, never past the ceiling)."""
    assert body_rise_world > 0.0, f"no body rise to ease massif relief against: {body_rise_world}"
    knee_world: float = knee_ratio * body_rise_world
    span_world: float = (ceiling_ratio - knee_ratio) * body_rise_world
    excess_world: np.ndarray = np.maximum(relief_world - knee_world, 0.0)
    return np.where(relief_world > knee_world, knee_world + span_world * np.tanh(excess_world / span_world),
                    relief_world)


def _hold_relief_floor(roomy_world: np.ndarray, region: np.ndarray, min_neighbour_rms_world: float,
                       build_full_heights: Callable[[], np.ndarray]) -> np.ndarray:
    """roomy_world (the heights under the shelf room) while the play area's neighbour RMS stays at the floor;
    otherwise moved back toward build_full_heights' heights (no room: full trend, lumps and mounds) just far enough to
    reach it."""
    if measure_neighbour_rms_world(roomy_world, region) >= min_neighbour_rms_world:
        return roomy_world
    full_world: np.ndarray = build_full_heights()
    # A floor even the unroomed relief misses is left to frame_map, which refuses the map loudly.
    ratio: float = solve_relief_floor_ratio(roomy_world, full_world, region, min_neighbour_rms_world)
    return roomy_world + ratio * (full_world - roomy_world)


def build_ring_yard_heights(heights_world: np.ndarray, region: np.ndarray,
                       ring_yards: tuple[RingYard, ...]) -> np.ndarray:
    """heights_world with each ring yard (MassifLayout.ring_yards) built in region: the plain's level is the median
    ground past the scarp (its foot, beyond the raise); the floor is set to that level, fading back over
    YARD_FLOOR_FADE_WORLD past it; ground at the foot standing over the level is lowered to it as far as the foot ratio
    reaches; then the shelf top stands the step over the level, the scarp and passage ramp blend from it down to that
    ground as their raise ratio falls, and the rim masses rise the step with it. The floor's own median would
    put the shelf top a step over a high yard, and the passage ramp ended in a drop."""
    levelled_world: np.ndarray = heights_world.copy()
    for ring_yard in ring_yards:
        full_floor: np.ndarray = ring_yard.floor & region
        # A yard whose floor lies wholly outside region (its marker past the relief window) has nothing to level.
        if not full_floor.any():
            continue
        plain: np.ndarray = region & (ring_yard.foot_ratio > 0.0) & (ring_yard.raise_ratio == 0.0)
        level_world: float = float(np.median(levelled_world[plain if plain.any() else full_floor]))
        weight: np.ndarray = np.clip(1.0 - relief_raster.measure_distance_cells(ring_yard.floor) * shaping.CELL
                                     / YARD_FLOOR_FADE_WORLD, 0.0, 1.0)
        levelled: np.ndarray = region & (weight > 0.0)
        levelled_world[levelled] += weight[levelled] * (level_world - levelled_world[levelled])
        rise_world: np.ndarray = np.maximum(levelled_world - level_world, 0.0)
        levelled_world[region] -= ring_yard.foot_ratio[region] * rise_world[region]
        top_world: float = level_world + ring_yard.step_world
        is_shaped: np.ndarray = region & ~ring_yard.rim_masses
        levelled_world[is_shaped] += ring_yard.raise_ratio[is_shaped] * (top_world - levelled_world[is_shaped])
        is_mass: np.ndarray = region & ring_yard.rim_masses
        levelled_world[is_mass] += ring_yard.step_world * ring_yard.raise_ratio[is_mass]
    return levelled_world


def generate_relief(region: np.ndarray, profile: ReliefProfile, seed: int, strength_ratio: float = 1.0,
                    heap_region: np.ndarray | None = None,
                    base_sites: tuple[BaseSite, ...] = (),
                    yard_sites: tuple[BaseSite, ...] = (),
                    separators: tuple[BaseSeparators, ...] = (),
                    shelf_room: ShelfRoom | None = None) -> GeneratedRelief:
    """New seeded relief for region from the profile, zero mean over region.

    strength_ratio scales the solved massif, lump, rolling and swell amplitudes together, keeping the look and
    changing the relief; the broad trend keeps the learned amplitude. heap_region (default region) is where massifs
    stand and where the bands and rolling share are solved: the area the profile was learned on. Open ground covers
    all of region. base_sites, yard_sites and separators are build_massifs'. shelf_room, when given, holds the steep
    share and the open ground's fine relief over heap_region under its ceilings (lowering the trend too when lowering
    the mounds is not enough), except where its min_neighbour_rms_world pulls the relief back toward the unroomed one.
    """
    max_steep_share: float | None = None if shelf_room is None else shelf_room.max_steep_share
    heap_area: np.ndarray = region if heap_region is None else heap_region
    layout: MassifLayout = build_massifs(heap_area, profile, seed, base_sites, yard_sites, separators, region)
    # Broad-ground spread was measured on the playable area. Including the outer band in its normalization
    # starves the smaller playable interior of height variation, especially on a fresh map without bounds.
    trend_cells: np.ndarray = heap_area if profile.has_measured_rock else region
    trend: np.ndarray = build_trend(trend_cells, profile, seed)
    body_unit: np.ndarray = build_massif_body_unit(layout, profile, seed)
    lump_unit: np.ndarray = build_heap_unit(layout.mask, profile, seed) if layout.count else np.zeros(region.shape)
    massifs: np.ndarray = build_massif_relief(trend, body_unit, lump_unit, layout.mask, heap_area, profile,
                                              max_steep_share)
    open_cells: np.ndarray = find_open_cells(region, layout.mask)
    flanks: np.ndarray
    rolling: RollingGround | None = None
    if profile.open_rolling_share >= ROLLING_GROUND_MIN_OPEN_ROLLING_SHARE:
        rolling = build_rolling(region, profile, heap_area, layout.mask, trend + massifs, seed)
        flanks = rolling.compose()
    else:
        flanks = build_aprons(heap_area, profile, layout.mask, trend + massifs, seed)
    swell: np.ndarray = build_swell(region, profile, open_cells, trend + flanks, seed)
    # Flanks and swell add to both bands (they overshot the massif band by a third), so the massifs are solved again
    # with them in the base.
    massifs = build_massif_relief(trend + flanks + swell, body_unit, lump_unit, layout.mask, heap_area, profile,
                                  max_steep_share)
    # Lowered last, on everything else as it will be written: the swell solve would otherwise raise the swell to win
    # the open slope back, and the mounds' fine relief with it. Lower mounds leave less rolling ground; the shelves'
    # back slopes add rolling ground of their own.
    trend_ratio: float = 1.0
    if shelf_room is not None and rolling is not None:
        mound_ratio: float
        mound_ratio, trend_ratio = solve_fine_room_ratios(rolling, trend, massifs + swell,
                                                          find_open_cells(heap_area, layout.mask), shelf_room)
        flanks = rolling.compose(mound_ratio)
    heights_world: np.ndarray = trend_ratio * trend + strength_ratio * (massifs + flanks + swell)
    if shelf_room is not None:
        # The shelf room's mounds and trend go back to full height; aprons have no room to give back.
        full_flanks: np.ndarray = flanks if rolling is None else rolling.compose()

        def build_full_heights() -> np.ndarray:
            return trend + strength_ratio * (build_massif_relief(trend + full_flanks + swell, body_unit, lump_unit,
                                                                 layout.mask, heap_area, profile) + full_flanks + swell)

        heights_world = _hold_relief_floor(heights_world, region, shelf_room.min_neighbour_rms_world,
                                           build_full_heights)
    heights_world = build_ring_yard_heights(heights_world, region, layout.ring_yards)
    heights_world -= heights_world[region].mean()
    areas_hectares: tuple[float, ...] = tuple(float(cells) * CELL_AREA_WORLD / SQUARE_WORLD_PER_HECTARE
                                              for cells in np.bincount(layout.labels.ravel())[1:])
    ring_scarp_mask: np.ndarray | None = None
    for ring_yard in layout.ring_yards:
        scarp: np.ndarray = (ring_yard.raise_ratio > 0.0) & (ring_yard.raise_ratio < 1.0)
        ring_scarp_mask = scarp if ring_scarp_mask is None else ring_scarp_mask | scarp
    return GeneratedRelief(heights_world, layout.mask, layout.valley_skeleton, layout.count,
                           layout.seated_base_labels, areas_hectares, layout.seats, layout.seated_separator_count,
                           ring_scarp_mask)
