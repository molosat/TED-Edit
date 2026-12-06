"""Map objects as ALO meshes in the native view and render_capture (pass44,
pass45).

Types, ALOs and texture bytes arrive already parsed from the background
loader (``ObjectAssets``); this module uploads them and binds constants.

- One effect instance per material (model, mesh, sub-mesh, background), its
  ALO material bound once. The frame's camera, lighting and wind are set on
  each effect once per change; the per-object values (world, eye and light
  in object space, team colour, a skin palette, a tree's wind bend) go into
  one parameter block per draw.
- Blocks are recorded many at a time in one native call, replaced in place,
  and only when the camera, the lighting or the object changes, or (trees
  only) when the scene clock moves.
- The ready draws live in flat arrays, rebuilt when materials change and
  patched when objects do (only the changed objects' rows are built), so a
  frame's culling, LOD choice (pass45), sorting and draw records are
  vectorized rather than a Python loop over every placed sub-mesh.
- Materials are uploaded a few at a time within a per-frame budget, so a
  large map never stalls the GUI thread; objects appear as their materials
  become ready.
- Object edits re-place only the changed objects; new models or textures
  arrive through a new asset set.
- Failures are reported per material; a pending device reset (-4)
  propagates and the work is retried on the next frame.
- Shadow volumes (pass46) are object draws of their own group: the
  MeshShadowVolume / RSkinShadowVolume sub-meshes, culled by their swept
  bounds and drawn with the shadow phase's biased projection. ShadowScene
  (shadows.py) adds the darken pass after them.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import compress
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING

import numpy as np

from ..alo import AloError, declaration_vertices
from ..model import ObjectInfo
from ..overlay_style import ALPHA_MAX, ALPHA_SHIFT, HALF_RATIO, apply_opacity
from .members import BlockerBox, company_members, occluded_mask, placed_blocker_boxes
from .objects import (DRAW_KEYS, HEAT_PHASE, OCCLUDED_PHASE, OCCLUDED_SHADERS, OPAQUE_PHASES, SHADOW_STEMS, SKIN,
                      SKIPPED_PHASES, TRANSPARENT_PHASE, TREE, draw_constant_rows, frame_constants, hysteresis_lods,
                      idle_pose, lod_factors, member_company, member_draws, member_id, object_draws, scene_time, shadow_bounds,
                      shadow_extrusions, shadow_projection, skipped_summary, visible, wind_bend, wind_vector,
                      ObjectAssets)
from .prims import FVF_LINE, LINE_VERTEX, RS, TSS_TEXCOORDINDEX, TSS_TEXTURETRANSFORMFLAGS, d3d_material, prim_lights
from .renderer import (COPY_FRAME_DRAW, D3DTS_PROJECTION, D3DTS_VIEW, D3DTS_WORLD, FRAME_TEXTURE,
                       STATE_RENDER, STATE_SAMPLER, STATE_STAGE, STATE_TRANSFORM,
                       TOPOLOGY_SCREEN, TOPOLOGY_TRIANGLES, RendererError, UnknownParameterError)
from .scene import solid_texture
from .terrain_lighting import _read, cloud_planes, terrain_lighting
from .water import CUBE_SIZE, d3dcolor, fow_texgen

if TYPE_CHECKING:
    from ..alo import SubMesh
    from .camera import EditorCamera
    from .members import MemberInstance
    from .objects import ObjectDraw, ObjectType
    from .terrain_lighting import TerrainLighting

# Render state presets (sky 10..13 and 16, water 6/8/9, shadow darken 15, tracks from 32). OBSERVED on
# every object draw: CULL CW, the environment's fog, colour writes RGB for
# opaque and RGBA for transparent effects; the effects set Z and blending.
OBJECT_PRESET, OBJECT_TRANSPARENT_PRESET = 7, 14
# Heat-phase objects (pass47): the transparent preset's states plus LINEAR
# filters on sampler 0. OBSERVED (trace_p_bacta): MeshHeat's distortion
# sampler filters LINEAR as earlier draws left it; the effect sets none.
OBJECT_HEAT_PRESET = 18
_HEAT_SAMPLERS = tuple((STATE_SAMPLER, 0, state, 2) for state in (5, 6, 7))
# Fixed-function objects (effects whose only valid technique has no vertex
# shader: the shipped MeshAlpha and MeshAlphaScroll). OBSERVED (pass50
# trace_objs, every MeshAlpha / MeshAlphaScroll object draw): the engine sets
# WORLD to the draw's world matrix (bone . placement), VIEW and PROJECTION to
# the frame's, lights 0..2 to the frame's lights, linear vertex range fog from
# the environment and trilinear filtering on stage 0; the technique sets the
# material, texture and blending. One preset and one stored world matrix per
# draw from these ids (view and projection: the two ids below them).
OBJECT_FF_PRESET, OBJECT_FF_MATRIX, OBJECT_FF_LIMIT = 16384, 16386, 16000
_FF_STATES = (("COLORVERTEX", 0), ("LOCALVIEWER", 0), ("NORMALIZENORMALS", 1),
              ("DIFFUSEMATERIALSOURCE", 0), ("SPECULARMATERIALSOURCE", 0),
              ("FOGVERTEXMODE", 3), ("RANGEFOGENABLE", 1))
_NOT_READY = -4
# Effect-loading budget per frame (seconds).
BUDGET = 0.025
# Grass.fx's phase. OBSERVED (pass45): its draws interleave with the
# Transparent ones in the back-to-front list, with RGBA colour writes, though
# FUN_1401293c0 maps unknown phase names to Opaque (THEORY: its
# _ALAMO_Z_SORT puts it in the sorted list).
SEMI_OPAQUE_PHASE = "SEMIOPAQUE"
BEND_KEY = ("WIND_BEND_VECTOR", 4)
SHADOW_PHASE = "SHADOW"
# Draw groups. Silhouettes (the Occluded phase, pass52 / pass54 §2) draw
# after the opaque groups and before the shadow volumes, whose stencil reset
# then still runs after them (plan Decision 7).
_BACKGROUND, _OPAQUE, _TRANSPARENT, _SHADOW, _HEAT, _SILHOUETTE = 0, 1, 2, 3, 4, 5
_GROUPS = 6
GHOST_BLEND_PRESET = 50005
GHOST_FADE_PRESET = 23
GHOST_ALPHA_WRITE_PRESET, GHOST_COLOUR_WRITE_PRESET = 50001, 50003
GHOST_FADE_EFFECT = "PrimAlpha"
D3DRS_ALPHATESTENABLE = 15
D3DRS_STENCILENABLE = 52
D3DRS_BLENDOP = 171
D3DRS_BLENDFACTOR = 193
D3DRS_SEPARATEALPHABLENDENABLE = 206
D3DBLEND_SRCALPHA = 5
D3DBLEND_INVSRCALPHA = 6
D3DBLEND_DESTALPHA = 7
D3DBLEND_INVDESTALPHA = 8
D3DBLEND_BLENDFACTOR = 14
D3DBLEND_ZERO = 1
D3DBLENDOP_ADD = 1
D3DTSS_COLOROP, D3DTSS_COLORARG1, D3DTSS_ALPHAOP, D3DTSS_ALPHAARG1 = 1, 2, 4, 5
D3DTOP_SELECTARG1 = 2
D3DTA_DIFFUSE, D3DTA_TEXTURE = 0, 2
D3DCOLORWRITE_RGB = 7
D3DCOLORWRITE_ALPHA = 8
D3DSAMP_MAGFILTER, D3DSAMP_MINFILTER = 5, 6
D3DTEXF_POINT = 1
WHITE_ARGB = 0xFFFFFFFF
SCREEN_QUAD_TRIANGLES = 2
SCREEN_QUAD_XY = np.array(((-1, -1), (1, -1), (-1, 1), (-1, 1), (1, -1), (1, 1)))
DRAW_POST_PRESET_INDEX = 6
GHOST_COMMON_STATES = (
    (STATE_RENDER, 0, RS["ALPHABLENDENABLE"], 1),
    (STATE_RENDER, 0, D3DRS_BLENDOP, D3DBLENDOP_ADD),
    (STATE_RENDER, 0, D3DRS_SEPARATEALPHABLENDENABLE, 0),
    (STATE_RENDER, 0, RS["ZWRITEENABLE"], 0),
)
GHOST_ALPHA_STATES = (
    *GHOST_COMMON_STATES,
    (STATE_RENDER, 0, RS["SRCBLEND"], D3DBLEND_SRCALPHA),
    (STATE_RENDER, 0, RS["DESTBLEND"], D3DBLEND_INVSRCALPHA),
)
GHOST_COLOUR_WRITE_STATES = (
    *GHOST_COMMON_STATES,
    (STATE_RENDER, 0, RS["SRCBLEND"], D3DBLEND_DESTALPHA),
    (STATE_RENDER, 0, RS["DESTBLEND"], D3DBLEND_INVDESTALPHA),
    (STATE_RENDER, 0, RS["COLORWRITEENABLE"], D3DCOLORWRITE_RGB),
)
GHOST_FADE_STATES = (
    *GHOST_ALPHA_STATES,
    (STATE_RENDER, 0, RS["ZENABLE"], 0),
    (STATE_RENDER, 0, D3DRS_ALPHATESTENABLE, 0),
    (STATE_RENDER, 0, D3DRS_STENCILENABLE, 0),
    (STATE_RENDER, 0, RS["CULLMODE"], 1),
    (STATE_RENDER, 0, RS["LIGHTING"], 0),
    (STATE_RENDER, 0, RS["FOGENABLE"], 0),
    (STATE_RENDER, 0, RS["COLORWRITEENABLE"], D3DCOLORWRITE_RGB),
    (STATE_STAGE, 0, D3DTSS_COLOROP, D3DTOP_SELECTARG1),
    (STATE_STAGE, 0, D3DTSS_COLORARG1, D3DTA_TEXTURE),
    (STATE_STAGE, 0, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1),
    (STATE_STAGE, 0, D3DTSS_ALPHAARG1, D3DTA_DIFFUSE),
    (STATE_STAGE, 0, TSS_TEXCOORDINDEX, 0),
    (STATE_STAGE, 0, TSS_TEXTURETRANSFORMFLAGS, 0),
    (STATE_SAMPLER, 0, D3DSAMP_MAGFILTER, D3DTEXF_POINT),
    (STATE_SAMPLER, 0, D3DSAMP_MINFILTER, D3DTEXF_POINT),
)
# How far a terrain edit reaches: companies within this many world units of
# the changed cells re-spawn their members (their ground and cells moved).
MEMBER_REACH = 120.


def _float_bits(value: float) -> int:
    return int(np.array(value, dtype=np.float32).view(np.uint32))


def _recoverable(exc: RendererError) -> bool:
    return not (isinstance(exc, RendererError) and exc.status == _NOT_READY)


@dataclass(frozen=True)
class PlacedBoxesMemo:
    """members.placed_blocker_boxes for one set of placed objects. A brush stamp
    changes only the terrain, which the boxes do not depend on, so a stamp that
    re-spawns the companies in reach reuses them (rebuilding them from about
    900 placed objects cost about 20 ms per stamp on a 1971-object map)."""
    objects: tuple[ObjectInfo, ...]
    assets: ObjectAssets
    hidden: frozenset[int]
    boxes: list[BlockerBox]

    def is_for(self, objects: list[ObjectInfo], assets: ObjectAssets, hidden: frozenset[int]) -> bool:
        """Whether these are the boxes of ``objects``: the same instances (an
        ObjectInfo is frozen, so a changed object is a new instance), the same
        asset set and the same hidden objects."""
        return (self.assets is assets and self.hidden == hidden and len(self.objects) == len(objects)
                and all(kept is placed for kept, placed in zip(self.objects, objects)))


@dataclass
class Material:
    effect: int
    mesh: int
    primitives: int
    phase: str
    shader: str
    fixed: bool = False      # fixed-function technique: transforms, not constants


class _Flat:
    """The draws whose materials are ready, as arrays (rebuilt when objects
    or materials change)."""

    def __init__(self, entries: list) -> None:
        n = len(entries)
        self.entries = entries            # [(key, draw, material)]
        self.keys = [e[0] for e in entries]
        draws = [e[1] for e in entries]
        self.centres = np.array([d.centre for d in draws], dtype=np.float64).reshape(n, 3)
        self.radii = np.array([d.radius for d in draws], dtype=np.float64)
        self.worlds = np.array([d.world for d in draws], dtype=np.float64).reshape(n, 4, 4)
        self.lods = np.array([d.lod for d in draws], dtype=np.int64)
        self.tree = np.array([d.kind == TREE and d.bend is not None for d in draws], dtype=bool)
        self.background = np.array([d.background for d in draws], dtype=bool)
        transparent = np.array([m.phase == TRANSPARENT_PHASE for _, _, m in entries], dtype=bool)
        self.transparent = transparent
        self.terrain_mesh = np.array([m.phase == "TERRAINMESH" for _, _, m in entries], dtype=bool)
        self.shadow = np.array([d.shadow for d in draws], dtype=bool)
        self.silhouette = np.array([d.silhouette for d in draws], dtype=bool)
        heat = np.array([m.phase == HEAT_PHASE for _, _, m in entries], dtype=bool)
        self.group = np.where(self.silhouette, _SILHOUETTE, np.where(self.shadow, _SHADOW, np.where(heat, _HEAT, np.where(
            self.background, _BACKGROUND, np.where(transparent, _TRANSPARENT, _OPAQUE)))))
        # World extrusion length per shadow volume (0 elsewhere), for its cull.
        self.extrusions = np.zeros(n)
        if self.shadow.any():
            self.extrusions[self.shadow] = shadow_extrusions([d for d in draws if d.shadow])
        # One LOD row per object: its box and highest LOD.
        objects, rows = {}, []
        boxes, max_lods, biases, anchors, collisions = [], [], [], [], []
        for draw in draws:
            row = objects.get(draw.objectid)
            if row is None:
                row = objects[draw.objectid] = len(boxes)
                boxes.append(draw.box if draw.box is not None else np.array((draw.world[3, :3], np.zeros(3))))
                max_lods.append(draw.max_lod)
                biases.append(draw.lod_bias)
                anchors.append(draw.anchor if draw.anchor is not None else draw.world[3, :3])
                collisions.append(draw.collider if draw.collider is not None else np.full((2, 3), np.nan))
            rows.append(row)
        self.object_rows = np.array(rows, dtype=np.int64)
        self.boxes = np.array(boxes, dtype=np.float64).reshape(-1, 2, 3)
        # The collision box (centre, extents) per object with a collision mesh,
        # NaN for the rest: the silhouettes' occlusion rays test these boxes.
        self.collisions = np.array(collisions, dtype=np.float64).reshape(-1, 2, 3)
        self.max_lods = np.array(max_lods, dtype=np.int64)
        self.lod_biases = np.array(biases, dtype=np.float64)
        # Where each object's occlusion rays start (its position).
        self.anchors = np.array(anchors, dtype=np.float64).reshape(-1, 3)
        self.object_ids = np.array(list(objects), dtype=np.int64)
        # The LOD each object last chose and the factor it chose at (-1: none).
        self.last_factors = np.full(len(boxes), -1.)
        self.last_lods = np.zeros(len(boxes), dtype=np.int64)
        self.sites = np.array([d.bend if d.bend is not None else (0., 0., 0.) for d in draws],
                              dtype=np.float64).reshape(n, 3)
        # Block layouts: the override names and sizes, whether a bend follows,
        # and whether the draw is a shadow volume (its biased projection).
        self.layouts, layout_ids, self.overrides = [], {}, []
        rows = []
        for draw, tree in zip(draws, self.tree.tolist()):
            names = tuple((name, int(np.asarray(value).size)) for name, value in draw.overrides)
            rows.append(layout_ids.setdefault((names, tree, draw.shadow), len(layout_ids)))
            self.overrides.append(np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1)
                                                  for _, v in draw.overrides]) if names else None)
        self.layouts = list(layout_ids)
        self.layout_rows = np.array(rows, dtype=np.int64)
        # Shadow volumes take no preset: their effect sets every state they use.
        # Silhouettes take the opaque preset (cull, fog, RGB writes: OBSERVED
        # trace_land) and their effect sets the Occluded states.
        presets = np.where(self.shadow, -1, np.where(heat, OBJECT_HEAT_PRESET, np.where(
            transparent & ~self.silhouette, OBJECT_TRANSPARENT_PRESET, OBJECT_PRESET)))
        self.rows = np.array([(m.effect, m.mesh, 0, m.primitives, -1, 0, -1, -1, TOPOLOGY_TRIANGLES, -1)
                              for _, _, m in entries], dtype=np.int64).reshape(n, 10)
        self.rows[:, 5] = presets
        self.effects = self.rows[:, 0].astype(np.int32)
        # Fixed-function draws take no parameter block; each gets its own
        # preset with its world matrix (ObjectScene._fixed_presets), up to
        # OBJECT_FF_LIMIT of them.
        self.fixed = np.array([m.fixed for _, _, m in entries], dtype=bool).reshape(n)
        self.fixed_slots = np.full(n, -1, dtype=np.int64)
        self._number_fixed()
        self.fixed_done = np.zeros(n, dtype=bool)   # preset set at its slot under fixed_key
        self.fixed_key = None
        # The recorded state of each draw's block: id, frame serial and (trees)
        # clock, and the scene's record of it ([block, serial, material key, clock]).
        self.records = [None] * n
        self.blocks = np.full(n, -1, dtype=np.int64)
        self.serials = np.full(n, -1, dtype=np.int64)
        self.times = np.full(n, np.nan)
        self.selected_serial = None
        self.selected = np.zeros(n, dtype=bool)
        self.distance = np.zeros(n)

    def _number_fixed(self) -> None:
        self.fixed_slots = np.full(len(self.fixed), -1, dtype=np.int64)
        fixed = np.flatnonzero(self.fixed)
        self.fixed_slots[fixed[:OBJECT_FF_LIMIT]] = np.arange(min(len(fixed), OBJECT_FF_LIMIT))
        self.fixed_dropped = max(0, len(fixed) - OBJECT_FF_LIMIT)

    _DRAW_ARRAYS = ("centres", "radii", "worlds", "lods", "tree", "background", "transparent", "terrain_mesh",
                    "shadow", "silhouette", "group", "extrusions", "sites", "rows", "effects", "fixed", "blocks",
                    "serials", "times", "selected", "distance")
    _DRAW_LISTS = ("entries", "keys", "overrides", "records")
    _OBJECT_ARRAYS = ("boxes", "max_lods", "lod_biases", "anchors", "collisions", "object_ids", "last_factors",
                      "last_lods")

    def patched(self, changed: set[int], extra: _Flat) -> _Flat:
        """These arrays without the draws of the ``changed`` objectids, then
        ``extra`` (a _Flat of those objects' new draws): what a rebuild gives
        when the changed objects were placed last, keeping the other draws'
        recorded blocks, LOD state and fixed-function presets."""
        flat = _Flat.__new__(_Flat)
        kept_objects = ~np.isin(self.object_ids, np.fromiter(changed, dtype=np.int64, count=len(changed)))
        keep = kept_objects[self.object_rows]
        for name in self._DRAW_ARRAYS:
            setattr(flat, name, np.concatenate((getattr(self, name)[keep], getattr(extra, name))))
        kept_rows = keep.tolist()
        for name in self._DRAW_LISTS:
            setattr(flat, name, list(compress(getattr(self, name), kept_rows)) + getattr(extra, name))
        for name in self._OBJECT_ARRAYS:
            setattr(flat, name, np.concatenate((getattr(self, name)[kept_objects], getattr(extra, name))))
        renumbered = np.cumsum(kept_objects) - 1
        flat.object_rows = np.concatenate((renumbered[self.object_rows[keep]],
                                           extra.object_rows + int(kept_objects.sum())))
        # The new draws' layouts join this flat's (ids only group the block recording).
        flat.layouts = list(self.layouts)
        ids = {layout: i for i, layout in enumerate(flat.layouts)}
        mapping = np.array([ids.setdefault(layout, len(ids)) for layout in extra.layouts], dtype=np.int64)
        flat.layouts = list(ids)
        flat.layout_rows = np.concatenate((self.layout_rows[keep], mapping[extra.layout_rows]))
        # A slot only names a fixed-function draw's preset: a kept draw keeps
        # its slot (and its preset), the others take the free ones. Over the
        # limit, which draws go without depends on the order, so they are
        # numbered as a rebuild numbers them.
        kept = int(keep.sum())
        flat.fixed_done = np.zeros(len(flat.fixed), dtype=bool)
        if int(flat.fixed.sum()) > OBJECT_FF_LIMIT:
            flat._number_fixed()
            flat.fixed_done[:kept] = self.fixed_done[keep] & (self.fixed_slots[keep] == flat.fixed_slots[:kept])
        else:
            flat.fixed_slots = np.concatenate((self.fixed_slots[keep], np.full(len(extra.fixed), -1, dtype=np.int64)))
            flat.fixed_done[:kept] = self.fixed_done[keep]
            wanting = np.flatnonzero(flat.fixed & (flat.fixed_slots < 0))
            free = np.ones(OBJECT_FF_LIMIT, dtype=bool)
            free[flat.fixed_slots[flat.fixed_slots >= 0]] = False
            flat.fixed_slots[wanting] = np.flatnonzero(free)[:len(wanting)]
            flat.fixed_dropped = 0
        flat.fixed_key = self.fixed_key
        flat.selected_serial = None
        return flat


class ObjectScene:
    def __init__(self, renderer, effects) -> None:
        self.renderer, self.effects = renderer, effects
        self._model = self._document = None
        self._assets = None
        self._external_lighting = None
        self.lighting = terrain_lighting(None)
        self._sph_key = None
        self._wind = 0.
        self._light = (0., 0., 1.)
        self._wind_vector = np.zeros(3)
        self._fow = None
        self._settings_stale = True
        self._visible = True
        self._hidden_objects = frozenset()
        self._draft_hidden_objects: frozenset[int] = frozenset()
        self._position_preview = {}
        self._ff_preset_base, self._ff_matrix_base = OBJECT_FF_PRESET, OBJECT_FF_MATRIX
        self._shadows = True
        self._heat_debug = False
        self._sky = None
        self._objects = {}         # objectid -> ObjectInfo placed (members: MemberInstance, negative ids)
        self._draws = {}           # objectid -> [ObjectDraw]
        self.boxes_version = 0     # bumped whenever _draws may change (_invalidate): object_boxes' memo key
        self._skipped = {}         # objectid -> {reason: count}
        # Company members (Phase 6 M2, plan Decision 5): per company objectid
        # its spawned MemberInstances and the spawn report lines; the idle
        # poses by (model, animation, frame); the terrain arrays the members
        # were spawned on.
        self.members = {}
        self._member_reports = {}
        self._members_on = True
        self._pose_cache = {}
        self._terrain_seen = (None, None)
        self._placed_boxes_memo: PlacedBoxesMemo | None = None
        self._materials = {}       # (model, mesh, sub, background) -> Material, or None (failed)
        self._pending = []         # material keys awaiting upload
        self._material_failures = {}
        self._status_cache = None
        self._textures = {}        # texture name (lower case) -> id
        self._texture_sources = {} # texture name -> the asset bytes it was made from (None: white)
        self._material_models = {} # material key -> the AloModel it was built from
        self._white = None
        self._cube = None
        self._cube_users = set()
        self._cube_key = None      # what the cube faces were last rendered from
        self._effect_frames = {}   # effect -> frame serial of its frame constants
        # (objectid, index) -> [block id, frame serial, material key, clock]
        self._blocks = {}
        self._object_blocks = {}   # objectid -> {(objectid, index)}
        self._effect_bytes = {}
        self._failed_effects = {}
        self._time_missing = set()
        self._cloud_users = {}       # effect -> the cloud planes last set (bytes) or None
        self._cloud_data = self._cloud = None   # the terrain's cloud texture bytes, its resource
        self._cloud_stale = self._failed_cloud = False
        self._lod_state = {}         # objectid -> (factor, LOD) last chosen (hysteresis)
        self._dirty = True
        self._frame_key = None
        self._serial = 0
        self._flat = None
        self._constant_rows = None    # ((layout id, serial, group), flat, rows): the last draw_constant_rows
        # The flat arrays an object edit invalidated, and the objectids whose
        # draws changed since: the next _flatten patches them.
        self._patch_base, self._patch_oids = None, set()
        self.failures = []
        self._lists = tuple([] for _ in range(_GROUPS))
        self._distances = tuple([] for _ in range(_GROUPS))

    # --- inputs -----------------------------------------------------------

    def set_model(self, model) -> None:
        self._model = model
        if model is not None and model.heights is not None:
            fow = fow_texgen(*model.heights.shape)
        else:
            fow = None
        if (fow is None) != (self._fow is None) or (fow is not None and not all(
                np.array_equal(a, b) for a, b in zip(fow, self._fow))):
            self._fow = fow
            self._frame_key = None
        reach = self._terrain_change(model)
        self._place()
        if reach is not None:
            self._rebuild_members(self._companies_within(reach))

    def _terrain_change(self, model) -> tuple[np.ndarray, np.ndarray] | None:
        """None when the terrain the members stand on is unchanged, else the
        (low, high) world x, y box the changed heights or passability cells
        cover (the whole map when the arrays were replaced by a different
        shape), widened by MEMBER_REACH."""
        heights = None if model is None else model.heights
        cells = None if model is None else getattr(model, "passability", None)
        previous = self._terrain_seen
        self._terrain_seen = (heights, cells)
        box = None
        for old, new in zip(previous, (heights, cells)):
            if old is new:
                continue
            if old is None or new is None or old.shape != new.shape:
                return (np.array((-np.inf, -np.inf)), np.array((np.inf, np.inf)))
            changed = np.argwhere(old != new)
            if not len(changed):
                continue
            low = changed.min(axis=0)[::-1] * 20. - MEMBER_REACH
            high = changed.max(axis=0)[::-1] * 20. + MEMBER_REACH
            box = (low, high) if box is None else (np.minimum(box[0], low), np.maximum(box[1], high))
        return box

    def _companies_within(self, box: tuple[np.ndarray, np.ndarray]) -> set:
        low, high = box
        return {oid for oid, obj in self._objects.items() if oid >= 0 and self._is_company(obj)
                and bool(np.all(low <= np.asarray(obj.position[:2])) and np.all(np.asarray(obj.position[:2]) <= high))}

    def _is_company(self, obj: ObjectInfo) -> bool:
        otype = self._assets.types.get(int(obj.type_crc)) if self._assets is not None else None
        return bool(otype is not None and otype.company_units)

    def set_document(self, document) -> None:
        if document is not self._document:
            # Another map: its objects start their LOD choice afresh, as the
            # engine's new instances do (pass50 §3).
            self._lod_state = {}
            self._invalidate()
        self._document = document
        self._settings_stale = True

    def set_lighting(self, lighting: TerrainLighting) -> None:
        if lighting is not self._external_lighting:
            self._external_lighting = lighting
            self._settings_stale = True

    def set_assets(self, assets: ObjectAssets) -> None:
        if assets is not self._assets:
            self._assets = assets
            self._dirty = True

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)

    @property
    def hidden_objects(self) -> frozenset[int]:
        if not self._draft_hidden_objects:
            return self._hidden_objects
        return self._hidden_objects | self._draft_hidden_objects

    def set_hidden_objects(self, ids: frozenset[int]) -> None:
        previous: frozenset[int] = self.hidden_objects
        self._hidden_objects = frozenset(ids)
        self._refresh_hidden_objects(previous)

    def set_draft_hidden_objects(self, ids: frozenset[int]) -> None:
        previous: frozenset[int] = self.hidden_objects
        self._draft_hidden_objects = ids
        self._refresh_hidden_objects(previous)

    def _refresh_hidden_objects(self, previous: frozenset[int]) -> None:
        if self.hidden_objects == previous:
            return
        if self._flat is not None:
            self._flat.selected_serial = None
        # Hidden objects neither spawn members nor block them (pass54 §1.2 (5)).
        self._rebuild_members()

    def set_members(self, on: bool) -> None:
        """Draw the companies' members (render_capture --no-members off)."""
        if bool(on) != self._members_on:
            self._members_on = bool(on)
            self._rebuild_members()

    def set_position_preview(self, positions: dict) -> None:
        if positions != self._position_preview:
            self._position_preview = dict(positions)
            self._place()

    def set_heat_debug(self, on: bool) -> None:
        """View > Heat Distortions > Heat Debug (off): heat-phase items draw
        in the transparent phase, sorted with it (DECOMPILED: the item phase
        11 becomes 8 while DAT_140f61d83 is set, whatever View Heat says;
        OBSERVED trace_c_heatdebug)."""
        self._heat_debug = bool(on)

    def set_shadows(self, shadows: bool) -> None:
        """Draw the shadow volumes (the Shadows layer)."""
        if bool(shadows) != self._shadows:
            self._shadows = bool(shadows)
            if self._flat is not None:
                self._flat.selected_serial = None

    def set_sky(self, sky) -> None:
        """The sky scene whose cube faces feed SKY_CUBE_TEXTURE (reflective effects)."""
        self._sky = sky

    @property
    def effect_names(self) -> tuple[str, ...]:
        names = {Path(m.shader).name for m in self._materials.values() if m is not None}
        return tuple(sorted(names | set(self._failed_effects)))

    def reload_effect(self, name: str) -> bool:
        if name not in self.effect_names:
            return False
        self._effect_bytes.pop(name.upper(), None)
        self._failed_effects.pop(name, None)
        for key, material in list(self._materials.items()):
            if material is None or Path(material.shader).name == name:
                self._release_material(key)
        # Every failed material is retried, so only texture and other effects'
        # failures still stand.
        self._material_failures = {k: v for k, v in self._material_failures.items()
                                   if k.startswith("texture ") or k in self._failed_effects}
        self._frame_key = None
        self._queue_missing()
        return True

    # --- helpers ----------------------------------------------------------

    def _refresh_settings(self) -> None:
        if not self._settings_stale:
            return
        self._settings_stale = False
        lighting = self._external_lighting
        if lighting is None:
            lighting = terrain_lighting(self._document)
        previous = self.lighting, self._wind_vector
        self.lighting = lighting
        env = {"env": lighting.env}
        wind = float(_read(self._document, "env.wind_heading", env, 0.) or 0.)
        speed = float(_read(self._document, "env.wind_speed", env, 0.) or 0.)
        self._wind_vector = wind_vector(speed, wind)
        light = tuple(float(v) for v in np.asarray(lighting.constants["m_light0Vector"])[:3])
        # Each object's draws carry its SH (frame fills and sun plus the
        # model's own lights, pass52): a lighting change re-places them all.
        sph = b"".join(np.asarray(lighting.constants[k], dtype=np.float32).tobytes()
                       for k in ("m_sphFill", "m_sphAll"))
        if sph != self._sph_key:
            self._sph_key = sph
            self._wind, self._light = wind, light
            self._place(force=True)
        elif wind != self._wind:
            # Wind billboards follow the wind heading.
            self._wind, self._light = wind, light
            self._place(force=True)
        elif light != self._light:
            # Sun-facing billboards follow the sun.
            self._light = light
            self._place(force={oid for oid, draws in self._draws.items() if any(d.sun for d in draws)})
        # The recorded blocks bind the lighting and the wind: an unchanged pair
        # (a brush stroke or object edit) keeps them.
        if lighting is not previous[0] or not np.array_equal(self._wind_vector, previous[1]):
            self._frame_key = None

    def _place(self, force: bool | set[int] = False) -> None:
        """Re-place changed objects only: ``force`` True re-places all of them
        (new assets or wind), a set those objects too (the sun moved)."""
        objects = {} if self._model is None else {o.objectid: o for o in self._model.objects}
        for oid, position in self._position_preview.items():
            if oid in objects:
                objects[oid] = replace(objects[oid], position=position)
        assets = self._assets
        for oid in list(self._draws):
            if oid >= 0 and oid not in objects:
                self._drop_object(oid)
        for oid in [oid for oid in self._lod_state if oid >= 0 and oid not in objects]:
            del self._lod_state[oid]
        placed = []
        for oid, obj in objects.items():
            forced = force is True or (bool(force) and oid in force)
            previous = self._objects.get(oid)
            if not forced and (previous is obj or previous == obj) and oid in self._draws:
                continue
            self._drop_object(oid)
            draws, skipped = (object_draws(obj, assets, self._wind, shadows=True, light=self._light,
                                           lighting=self.lighting, silhouettes=True)
                              if assets is not None else ([], {}))
            self._objects[oid], self._draws[oid], self._skipped[oid] = obj, draws, skipped
            self._invalidate(oid)
            placed.append(oid)
        self._queue_missing(placed)
        # A re-placed company (moved, turned, re-owned, damaged) or a gone one
        # re-spawns its members; new assets or wind re-spawn them all.
        gone = {oid for oid in self.members if oid not in objects}
        changed = {oid for oid in placed if self._is_company(objects[oid])}
        if force is True:
            self._rebuild_members()
        elif gone or changed:
            self._rebuild_members(gone | changed)

    def _rebuild_members(self, company_ids: set | None = None) -> None:
        """Re-spawn the members of the given companies (all of them when
        None) from the placed objects, the terrain and the hidden set, and
        place their draws (members.company_members, objects.member_draws)."""
        if company_ids is None:
            company_ids = {oid for oid, obj in self._objects.items() if oid >= 0 and self._is_company(obj)}
            company_ids |= set(self.members)
        for oid in list(self._draws):
            if oid < 0 and member_company(oid) in company_ids:
                self._drop_object(oid)
        for oid in company_ids:
            self.members.pop(oid, None)
            self._member_reports.pop(oid, None)
        # A height edit with no company in reach (most brush stamps) spawns nothing.
        can_spawn: bool = (bool(company_ids) and self._assets is not None and self._model is not None
                           and self._members_on)
        if not can_spawn:
            return
        objects = [self._objects[oid] for oid in self._objects if oid >= 0]
        members, reports = company_members(objects, self._assets, self._model.heights,
                                           getattr(self._model, "passability", None),
                                           hidden=self.hidden_objects, only=company_ids,
                                           placed_boxes=self._placed_blocker_boxes(objects))
        placed = []
        for oid, spawned in members.items():
            if reports.get(oid):
                self._member_reports[oid] = reports[oid]
            if not spawned:
                continue
            self.members[oid] = spawned
            for member in spawned:
                member_type = self._assets.type_named(member.type_name)
                draws, silhouettes = member_draws(member, member_type, self._assets, wind_heading=self._wind,
                                                  shadows=True, light=self._light, lighting=self.lighting,
                                                  pose=self._pose(member_type, member))
                key = member_id(member)
                self._objects[key], self._draws[key], self._skipped[key] = member, draws + silhouettes, {}
                self._invalidate(key)
                placed.append(key)
        self._queue_missing(placed)

    def _placed_blocker_boxes(self, objects: list[ObjectInfo]) -> list[BlockerBox]:
        """The placed objects' blocker boxes, rebuilt only when the objects,
        the assets or the hidden set changed since the last call."""
        memo: PlacedBoxesMemo | None = self._placed_boxes_memo
        hidden: frozenset[int] = self.hidden_objects
        if memo is not None and memo.is_for(objects, self._assets, hidden):
            return memo.boxes
        boxes: list[BlockerBox] = placed_blocker_boxes(objects, self._assets, hidden)
        self._placed_boxes_memo = PlacedBoxesMemo(tuple(objects), self._assets, hidden, boxes)
        return boxes

    def _pose(self, member_type: ObjectType, member: MemberInstance) -> dict[int, np.ndarray]:
        """The member's idle pose (objects.idle_pose), cached per model,
        animation and frame; {} (the rest pose) without the animation."""
        from .objects import model_key
        model = self._assets.models.get(model_key(member_type))
        animation = self._assets.animations.get(member.animation)
        if model is None or animation is None:
            return {}
        key = (id(model), member.animation, int(member.frame))
        pose = self._pose_cache.get(key)
        if pose is None:
            if len(self._pose_cache) > 4096:
                self._pose_cache.clear()
            pose = self._pose_cache[key] = idle_pose(model, animation, member.frame)
        return pose

    def _drop_object(self, oid: int) -> None:
        blocks = self._object_blocks.pop(oid, ())
        for key in list(blocks):
            self._delete_block(key)
        if oid in self._draws or blocks:
            self._invalidate(oid)
        self._objects.pop(oid, None)
        self._draws.pop(oid, None)
        self._skipped.pop(oid, None)
        self._lod_state.pop(oid, None)

    def _delete_block(self, key: tuple[int, int]) -> None:
        entry = self._blocks.pop(key, None)
        if entry is None:
            return
        self._object_blocks.get(key[0], set()).discard(key)
        # A dropped object's rows leave the flat arrays with it; other callers
        # (a released material, everything) rebuild them.
        try:
            self.renderer.delete_param_block(entry[0])
        except RendererError:
            pass  # the block went with its effect

    def _queue_missing(self, oids: list | None = None) -> None:
        """Queue the materials the draws (of ``oids``, or all) need."""
        queued = set(self._pending)
        for draws in (self._draws.values() if oids is None else (self._draws[oid] for oid in oids)):
            for draw in draws:
                key = (*draw.material, draw.background, draw.silhouette)
                if key not in self._materials and key not in queued:
                    self._pending.append(key)
                    queued.add(key)

    def _effect_data(self, shader: str) -> bytes:
        key = Path(shader).name.upper()
        if key not in self._effect_bytes:
            self._effect_bytes[key] = self.effects.resolve(shader).data
        return self._effect_bytes[key]

    def _texture(self, name: str) -> int:
        key = name.lower()
        if key in self._textures:
            return self._textures[key]
        data = self._assets.textures.get(key) if self._assets is not None else None
        resource = None
        if data is not None:
            try:
                resource = self.renderer.load_texture(data)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                self._material_failures[f"texture {name}"] = f"Object texture {name} failed to load ({exc}); using white"
        else:
            self._material_failures[f"texture {name}"] = f"Missing object texture {name}; using white"
        if resource is None:
            resource = self._white_texture()
        self._textures[key] = resource
        self._texture_sources[key] = data
        return resource

    def set_cloud_texture(self, data: bytes | None) -> None:
        """The terrain's cloud texture bytes (the terrain texture load's
        "cloud" entry), which TerrainMesh-phase materials sample; None for
        white. Bound materials take the new texture at once."""
        if data is self._cloud_data:
            return
        self._cloud_data = data
        if self._cloud is not None:
            self.renderer.release_texture(self._cloud)
            self._cloud = None
        self._failed_cloud = False
        self._material_failures.pop("texture cloud", None)
        # Rebound in sync, where a pending device reset is handled; the flag
        # clears only once every material has the new texture.
        self._cloud_stale = bool(self._cloud_users)

    def _rebind_clouds(self) -> None:
        if self._cloud_stale:
            texture = self._cloud_texture()
            for effect in list(self._cloud_users):
                self.renderer.set_texture(effect, "m_cloudTexture", texture)
            self._cloud_stale = False

    def _cloud_texture(self) -> int:
        if self._cloud is None and self._cloud_data is not None and not self._failed_cloud:
            try:
                self._cloud = self.renderer.load_texture(self._cloud_data)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                self._failed_cloud = True
                self._material_failures["texture cloud"] = f"Cloud texture failed to load ({exc}); using white"
        return self._white_texture() if self._cloud is None else self._cloud

    def _white_texture(self) -> int:
        if self._white is None:
            self._white = self.renderer.load_texture(solid_texture(255, 255, 255))
        return self._white

    def _cube_texture(self) -> int:
        if self._cube is None:
            self._cube = self.renderer.create_target(CUBE_SIZE, CUBE_SIZE, True)
        return self._cube

    def _release_material(self, key: tuple[int | str, ...]) -> None:
        material = self._materials.pop(key, None)
        self._material_models.pop(key, None)
        self._invalidate()
        for block_key in [k for k, entry in self._blocks.items() if entry[2] == key]:
            self._delete_block(block_key)
        if material is None:
            return
        self._cube_users.discard(material.effect)
        self._time_missing.discard(material.effect)
        self._cloud_users.pop(material.effect, None)
        self._effect_frames.pop(material.effect, None)
        self.renderer.release_effect(material.effect)
        self.renderer.release_mesh(material.mesh)

    def clear(self) -> None:
        """Release every device resource (the renderer is being replaced)."""
        self._drop_all()
        self._dirty = True

    def _drop_all(self) -> None:
        for key in list(self._blocks):
            self._delete_block(key)
        for key in list(self._materials):
            self._release_material(key)
        for texture in set(self._textures.values()) | {self._white, self._cube, self._cloud} - {None}:
            self.renderer.release_texture(texture)
        self._textures, self._white, self._cube, self._texture_sources = {}, None, None, {}
        self._cloud, self._failed_cloud = None, False
        self._cube_key = None
        self._materials, self._pending, self._material_failures = {}, [], {}
        self._cube_users, self._time_missing, self._failed_effects = set(), set(), {}
        self._cloud_users = {}
        self._effect_frames = {}
        self._frame_key = None
        self._invalidate()
        self._lists = ([], [], [], [], [])

    # --- building ---------------------------------------------------------

    def _rebuild(self) -> None:
        """New assets: keep the materials whose ALO and textures are the same
        objects (the loader's cache shares them), drop the rest, and re-place
        every object."""
        assets = self._assets
        textures_kept = assets is not None and all(
            assets.textures.get(name) is source for name, source in self._texture_sources.items())
        if not textures_kept:
            self._drop_all()
        else:
            for key in list(self._materials):
                if self._materials[key] is None or assets.models.get(key[0]) is not self._material_models.get(key):
                    self._release_material(key)
            self._pending = []
            self._material_failures = {k: v for k, v in self._material_failures.items() if k.startswith("texture ")}
            self._failed_effects = {}
        for oid in list(self._draws):
            self._drop_object(oid)
        self._place(force=True)
        self.renderer.set_render_state_preset(OBJECT_PRESET, self._preset_states(7))
        self.renderer.set_render_state_preset(OBJECT_TRANSPARENT_PRESET, self._preset_states(15))
        self.renderer.set_state_preset(OBJECT_HEAT_PRESET, tuple(
            (STATE_RENDER, 0, state, value) for state, value in self._preset_states(15)) + _HEAT_SAMPLERS)
        # Cleared only after a complete rebuild, so a pending reset (-4) retries it.
        self._dirty = False

    def _preset_states(self, colour_writes: int,
                       ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
        r, g, b = (int(np.clip(c, 0, 1) * 255) for c in self.lighting.fog_colour)
        fog_colour = 0xFF000000 | (r << 16) | (g << 8) | b
        # D3DRS_CULLMODE CW, FOGENABLE, FOGCOLOR, COLORWRITEENABLE.
        return ((22, 2), (28, int(self.lighting.fog_enabled)), (34, fog_colour), (168, colour_writes))

    def _upload(self, budget: float = BUDGET) -> None:
        start = time.perf_counter()
        while self._pending and time.perf_counter() - start < budget:
            key = self._pending.pop(0)
            if key in self._materials:
                continue
            self._materials[key] = self._load_material(key)
            self._invalidate()

    def _load_material(self, key: tuple[int | str, ...]) -> Material | None:
        model_key, mesh_index, sub_index, background, silhouette = key
        model = self._assets.models.get(model_key) if self._assets is not None else None
        if model is None:
            return None
        sub = model.meshes[mesh_index].submeshes[sub_index]
        shader = sub.shader
        if silhouette:
            # The sub-mesh again with its kind's OccludedUnit effect (pass52).
            stem = Path(sub.shader.replace("\\", "/")).stem.upper()
            shader = OCCLUDED_SHADERS["skin" if sub.skinned or stem.startswith("RSKIN") else "rigid"]
        name = Path(shader.replace("\\", "/")).name
        label = f"{model_key}/{model.meshes[mesh_index].name}"
        if name in self._failed_effects:
            return None
        try:
            data = self._effect_data(shader)
        except Exception as exc:
            self._failed_effects[name] = str(exc)
            self._material_failures[name] = f"Object effect {name} unavailable: {exc}"
            return None
        effect = mesh = None
        try:
            effect = self.renderer.load_effect(data)
            self.renderer.select_engine_technique(effect)
            phase = self._string(effect, "_ALAMO_RENDER_PHASE", "Opaque").upper()
            shadow = Path(name).stem.upper() in SHADOW_STEMS
            if shadow and phase != SHADOW_PHASE:
                raise RendererError(f"a shadow volume effect in the {phase} phase")
            if silhouette and phase != OCCLUDED_PHASE:
                raise RendererError(f"a silhouette effect in the {phase} phase")
            if phase in SKIPPED_PHASES and not (shadow or silhouette):
                self.renderer.release_effect(effect)
                return None
            if phase == SEMI_OPAQUE_PHASE:
                phase = TRANSPARENT_PHASE
            elif phase not in OPAQUE_PHASES + (TRANSPARENT_PHASE, HEAT_PHASE):
                phase = "OPAQUE"  # DECOMPILED FUN_1401293c0: unknown names are Opaque
            vertex_type = self._string(effect, "_ALAMO_VERTEX_TYPE", sub.vertex_format)
            vertices, elements = declaration_vertices(sub, vertex_type)
            mesh = self.renderer.set_decl_mesh(vertices, elements, sub.indices)
            self._bind_material(effect, sub, phase)
            self._material_models[key] = model
            probe = getattr(self.renderer, "effect_fixed_function", None)
            fixed = bool(probe(effect)) if probe is not None else False
            return Material(effect, mesh, len(sub.indices) // 3, phase, shader, fixed)
        except (AloError, Exception) as exc:
            if effect is not None:
                # A bind that failed part-way may have registered the effect.
                self._cloud_users.pop(effect, None)
                self._cube_users.discard(effect)
                self._time_missing.discard(effect)
                self.renderer.release_effect(effect)
            if mesh is not None:
                self.renderer.release_mesh(mesh)
            if not _recoverable(exc):
                self._pending.insert(0, key)
                raise
            self._material_failures[label] = f"Object {label} ({name}) not drawn: {exc}"
            return None

    def _string(self, effect: int, key: str, default: str) -> str:
        try:
            return self.renderer.effect_string(effect, key) or default
        except UnknownParameterError:
            return default

    def _bind_material(self, effect: int, sub: SubMesh, phase: str = "OPAQUE") -> None:
        from .sky import material_values
        for name, kind, value in material_values(sub.params):
            try:
                if kind == "vector":
                    self.renderer.set_vector(effect, name, value)
                else:
                    self.renderer.set_float_array(effect, name, value)
            except UnknownParameterError:
                pass
        for p in sub.params:
            if p.kind == "texture" and p.value:
                try:
                    self.renderer.set_texture(effect, p.name, self._texture(p.value))
                except UnknownParameterError:
                    pass
        try:
            self.renderer.set_texture(effect, "FOW_TEXTURE", self._white_texture())
        except UnknownParameterError:
            pass
        # TerrainMesh-phase effects sample the terrain's cloud texture with the
        # terrain's cloud planes (OBSERVED pass50 trace_objs draw 177:
        # CloudSampler holds the terrain's texture, m_cloudTexU/V equal the
        # terrain draws'). Every effect declares them (AlamoEngine.fxh); of
        # the shipped ones only TerrainMeshBump and TerrainMeshGloss sample
        # them, so only TerrainMesh-phase materials get them. The texture is
        # the terrain's (set_cloud_texture); white until it arrives.
        if phase == "TERRAINMESH":
            try:
                self.renderer.set_texture(effect, "m_cloudTexture", self._cloud_texture())
                self._cloud_users[effect] = None
            except UnknownParameterError:
                pass
        try:
            self.renderer.set_texture(effect, "SKY_CUBE_TEXTURE", self._cube_texture())
            self._cube_users.add(effect)
        except UnknownParameterError:
            pass

    # --- per frame --------------------------------------------------------

    def _invalidate(self, oid: int | None = None) -> None:
        """Drop the flat arrays: all of them, or (an ``oid`` re-placed or
        dropped) only that object's draws, which _flatten then patches."""
        self.boxes_version += 1
        if oid is None:
            self._flat = self._patch_base = None
            self._patch_oids = set()
            return
        if self._flat is not None:
            self._patch_base, self._patch_oids = self._flat, set()
            self._flat = None
        if self._patch_base is not None:
            self._patch_oids.add(oid)

    def _flatten(self) -> _Flat:
        base, changed = self._patch_base, self._patch_oids
        self._patch_base, self._patch_oids = None, set()
        if base is None:
            return self._flat_of(self._draws)
        # A re-placed object went to the end of _draws: the patched arrays
        # keep the others' order and take the changed ones after them.
        return base.patched(changed, self._flat_of([oid for oid in self._draws if oid in changed]))

    def _flat_of(self, oids) -> _Flat:
        entries = []
        for oid in oids:
            for index, draw in enumerate(self._draws[oid]):
                material = self._materials.get((*draw.material, draw.background, draw.silhouette))
                if material is not None:
                    entries.append(((oid, index), draw, material))
        flat = _Flat(entries)
        for row, oid in enumerate(flat.object_ids.tolist()):
            state = self._lod_state.get(oid)
            if state is not None:
                flat.last_factors[row], flat.last_lods[row] = state
        for i, key in enumerate(flat.keys):
            entry = self._blocks.get(key)
            if entry is not None:
                flat.records[i] = entry
                flat.blocks[i], flat.serials[i], flat.times[i] = entry[0], entry[1], entry[3]
        return flat

    def sync(self, camera: EditorCamera, width: int, height: int, seconds: float = 0.,
             budget: float | None = BUDGET) -> None:
        """Upload pending materials within the budget (None: all of them), then
        record the visible draws' parameter blocks when the camera, lighting
        or (trees) the scene clock changed."""
        self._refresh_settings()
        if self._dirty:
            self._rebuild()
        self._upload(float("inf") if budget is None else budget)
        self._rebind_clouds()
        self._lists = tuple([] for _ in range(_GROUPS))
        self._distances = tuple([] for _ in range(_GROUPS))
        if not self._visible or not self._draws:
            return
        _, view, projection = camera.matrices(width, height)
        eye = np.asarray(camera.eye, dtype=float)
        clock = scene_time(seconds)
        frame_key = (view.tobytes(), projection.tobytes(), id(self.lighting), self._wind_vector.tobytes(),
                     None if self._fow is None else self._fow[0].tobytes() + self._fow[1].tobytes())
        if frame_key != self._frame_key:
            self._frame_key = frame_key
            self._serial += 1
            self.renderer.set_render_state_preset(OBJECT_PRESET, self._preset_states(7))
            self.renderer.set_render_state_preset(OBJECT_TRANSPARENT_PRESET, self._preset_states(15))
            self.renderer.set_state_preset(OBJECT_HEAT_PRESET, tuple(
                (STATE_RENDER, 0, state, value) for state, value in self._preset_states(15)) + _HEAT_SAMPLERS)
        # A failed block drops its material, which invalidates the flat arrays;
        # each pass drops at least one material, so this ends.
        for _ in range(len(self._materials) + 2):
            if self._flat is None:
                self._flat = self._flatten()
            flat = self._flat
            if flat.selected_serial != self._serial:
                self._select(flat, view, projection, eye)
            if not self._frame_values(flat, view, projection, eye) or self._flat is not flat:
                continue
            stale = flat.selected & ~flat.fixed & ((flat.serials != self._serial)
                                                   | (flat.tree & (flat.times != clock)))
            if self._record(flat, np.flatnonzero(stale), view, projection, eye, clock) and self._flat is flat:
                break
        if self._flat is None:
            self._flat = self._flatten()
            self._select(self._flat, view, projection, eye)
        flat = self._flat
        self._fixed_presets(flat, view, projection)
        shown = np.flatnonzero(flat.selected & ((flat.blocks >= 0) | (flat.fixed_slots >= 0)))
        rows = flat.rows[shown].copy()
        rows[:, 4] = np.where(flat.fixed[shown], -1, flat.blocks[shown])
        fixed_shown = flat.fixed[shown]
        rows[fixed_shown, 5] = self._ff_preset_base + 2 * flat.fixed_slots[shown][fixed_shown] + 2
        group = flat.group[shown]
        if self._heat_debug:
            group = np.where(group == _HEAT, _TRANSPARENT, group)
        background = shown[group == _BACKGROUND]
        # Background: opaque phases first (stable); opaque: TerrainMesh-phase
        # effects first (FUN_1401293c0 phase 1); transparent: farthest first.
        background_order = np.argsort(flat.transparent[background], kind="stable")
        opaque = shown[group == _OPAQUE]
        opaque_order = np.argsort(~flat.terrain_mesh[opaque], kind="stable")
        transparent = shown[group == _TRANSPARENT]
        transparent_order = np.argsort(-flat.distance[transparent], kind="stable")
        # The rows keep their heat preset (its sampler states) under Heat Debug.
        # The heat phase sorts as Transparent does (DECOMPILED FUN_1400edd90).
        heat = shown[group == _HEAT]
        heat_order = np.argsort(-flat.distance[heat], kind="stable")
        lists, distances = [], []
        shadow = group == _SHADOW
        silhouette = group == _SILHOUETTE
        shown_distance = flat.distance[shown]
        for chosen, order in ((group == _BACKGROUND, background_order), (group == _OPAQUE, opaque_order),
                              (group == _TRANSPARENT, transparent_order),
                              (shadow, np.arange(int(shadow.sum()))), (group == _HEAT, heat_order),
                              (silhouette, np.arange(int(silhouette.sum())))):
            lists.append([tuple(row) for row in rows[chosen][order].tolist()])
            distances.append(shown_distance[chosen][order].tolist())
        self._set_time(clock, np.unique(rows[:, 0]), seconds)
        self._lists = tuple(lists)
        self._distances = tuple(distances)
        self._render_cube()

    def _select(self, flat: _Flat, view: np.ndarray, projection: np.ndarray, eye: np.ndarray) -> None:
        """The frame's visible draws at their object's LOD (pass45) and the
        transparent sort distances."""
        centres, radii = flat.centres, flat.radii
        if flat.shadow.any():
            # A volume is tested by its bounds swept along the extrusion.
            centres, radii = centres.copy(), radii.copy()
            centres[flat.shadow], radii[flat.shadow] = shadow_bounds(
                flat.centres[flat.shadow], flat.radii[flat.shadow], flat.extrusions[flat.shadow], self.lighting)
        mask = visible(None, view, projection, centres=centres, radii=radii)
        hidden: frozenset[int] = self.hidden_objects
        if hidden:
            mask &= ~np.isin(flat.object_ids[flat.object_rows], tuple(hidden))
        if not self._shadows:
            mask &= ~flat.shadow
        if flat.silhouette.any():
            # A silhouette shows only while its object is occluded from the eye
            # (pass54 §2: any of the five rays hits the terrain or, pass54 §4,
            # another drawn object's collision box).
            # Only the objects with a silhouette in view are tested: the ray
            # march costs ~40 us an anchor, every camera move.
            heights = self._model.heights if self._model is not None else None
            occluded = np.zeros(len(flat.anchors), dtype=bool)
            rows = np.unique(flat.object_rows[flat.silhouette & mask])
            if len(rows):
                have = np.isfinite(flat.collisions[:, 0, 0])
                if hidden:
                    have &= ~np.isin(flat.object_ids, tuple(hidden))
                box_rows = np.flatnonzero(have)
                own = np.full(len(flat.anchors), -1, dtype=np.int64)
                own[box_rows] = np.arange(len(box_rows))
                occluded[rows] = occluded_mask(flat.anchors[rows], eye, heights,
                                               boxes=(flat.collisions[box_rows, 0], flat.collisions[box_rows, 1]),
                                               own=own[rows])
            mask &= ~flat.silhouette | occluded[flat.object_rows]
        # The engine's hysteresis (DECOMPILED FUN_1400c3a80): an object keeps
        # its LOD until its factor moves LOD_HYSTERESIS from the one it chose
        # at. The choice runs for the objects in view, and persists across
        # flat rebuilds by objectid.
        lods, kept = hysteresis_lods(lod_factors(flat.boxes, view, projection, flat.lod_biases) * getattr(getattr(self.renderer, "graphics_quality", None), "mesh_detail_ratio", 1.0), flat.max_lods,
                                     flat.last_factors, flat.last_lods)
        seen = np.zeros(len(flat.boxes), dtype=bool)
        seen[flat.object_rows[mask & ~flat.shadow]] = True
        changed = seen & ((kept != flat.last_factors) | (lods != flat.last_lods))
        flat.last_factors[seen], flat.last_lods[seen] = kept[seen], lods[seen]
        for oid, factor, lod in zip(flat.object_ids[changed].tolist(), kept[changed].tolist(),
                                    lods[changed].tolist()):
            self._lod_state[oid] = (factor, lod)
        mask &= (flat.lods == -1) | (flat.lods == lods[flat.object_rows])
        flat.selected = mask
        flat.distance = np.linalg.norm(flat.centres - eye, axis=1) if len(flat.centres) else np.zeros(0)
        flat.selected_serial = self._serial

    def _frame_values(self, flat: _Flat, view: np.ndarray, projection: np.ndarray, eye: np.ndarray) -> bool:
        """Set the frame constants on every effect a selected draw uses whose
        values are older than this frame. Returns False when a failure
        dropped a material (the caller rebuilds and retries)."""
        effects, first = np.unique(flat.effects[flat.selected], return_index=True)
        indices = np.flatnonzero(flat.selected)[first]
        frames = {}
        for effect, index in zip(effects.tolist(), indices.tolist()):
            if self._effect_frames.get(effect) == self._serial:
                continue
            kind = (bool(flat.background[index]), bool(flat.shadow[index]))
            if kind not in frames:
                background, shadow = kind
                frame = frame_constants(view, shadow_projection(projection) if shadow else projection, eye,
                                        self.lighting, self._fow, background, self._wind_vector, shadow)
                frames[kind] = (self.renderer.block_layout([(k, np.asarray(v).size) for k, v in frame.items()]),
                                np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1)
                                                for v in frame.values()]))
            layout, row = frames[kind]
            try:
                self.renderer.set_values(effect, layout, row)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                self._fail_material(flat.entries[index], exc)
                return False
            self._effect_frames[effect] = self._serial
        return True

    def _fail_material(self, entry: tuple[tuple[int, int], ObjectDraw, Material], error: RendererError) -> None:
        """Drop an entry's material (its other draws too) and report it."""
        _, draw, material = entry
        material_key = (*draw.material, draw.background, draw.silhouette)
        self._release_material(material_key)
        self._materials[material_key] = None
        label = f"{material_key[0]}/{material_key[1]}.{material_key[2]}"
        self._material_failures[label] = f"Object {label} ({Path(material.shader).name}) not drawn: {error}"

    def _set_time(self, clock: float, effects: np.ndarray, seconds: float = 0.) -> None:
        effects = set(int(e) for e in effects)
        for effect in effects - self._time_missing:
            try:
                self.renderer.set_float_array(effect, "TIME", np.array((clock,), dtype=np.float32))
            except UnknownParameterError:
                self._time_missing.add(effect)
        # The cloud planes scroll with the unwrapped scene clock, as the
        # terrain's do (TerrainScene._bind_globals). Every effect declares
        # them (AlamoEngine.fxh); only those that bind the cloud texture read
        # them, and they are set again only when they move.
        users = [e for e in effects if e in self._cloud_users]
        if users:
            planes = cloud_planes(self.lighting, seconds)
            key = planes[0].tobytes() + planes[1].tobytes()
            for effect in users:
                if self._cloud_users[effect] == key:
                    continue
                for name, value in zip(("m_cloudTexU", "m_cloudTexV"), planes):
                    self.renderer.set_vector(effect, name, value)
                self._cloud_users[effect] = key

    def _record(self, flat: _Flat, indices: np.ndarray, view: np.ndarray, projection: np.ndarray, eye: np.ndarray,
                clock: float) -> bool:
        """Record the blocks of the given flat draws: the per-object
        constants, computed for all of them at once and passed to the device
        in one native call per layout. Returns False when a failed block
        dropped a material (the caller rebuilds and retries)."""
        if not len(indices):
            return True
        intact = True
        released = set()           # effects whose material a failed block dropped
        layouts = flat.layout_rows[indices]
        for layout_id in np.unique(layouts).tolist():
            names, tree, shadow = flat.layouts[layout_id]
            group = indices[layouts == layout_id]
            # One run per effect, so the native call looks keys up once per run.
            group = group[np.argsort(flat.effects[group], kind="stable")]
            if released:
                group = group[~np.isin(flat.effects[group], list(released))]
                if not len(group):
                    continue
            layout = self.renderer.block_layout(list(DRAW_KEYS) + list(names) + ([BEND_KEY] if tree else []))
            constant_key = (layout_id, self._serial, group.tobytes())
            cached = self._constant_rows
            if cached is not None and cached[1] is flat and cached[0] == constant_key:
                constants = cached[2]
            else:
                constants = draw_constant_rows(flat.worlds[group], view,
                                               shadow_projection(projection) if shadow else projection, eye,
                                               self.lighting)
                self._constant_rows = (constant_key, flat, constants)
            columns = [constants]
            if names:
                columns.append(np.stack([flat.overrides[i] for i in group.tolist()]))
            if tree:
                columns.append(wind_bend(flat.sites[group], clock, self._wind_vector))
            table = np.ascontiguousarray(np.hstack(columns), dtype=np.float32)
            intact &= self._record_rows(flat, group, layout, table, clock, released)
        return intact

    def _record_rows(self, flat: _Flat, group: np.ndarray, layout, table: np.ndarray, clock: float,
                     released: set) -> bool:
        start = 0
        intact = True
        while start < len(group):
            rows = group[start:]
            ids, done, error = self.renderer.record_block_rows(flat.effects[rows], layout, table[start:],
                                                               flat.blocks[rows])
            recorded = rows[:done]
            flat.blocks[recorded], flat.serials[recorded], flat.times[recorded] = ids[:done], self._serial, clock
            for i, block in zip(recorded.tolist(), ids[:done].tolist()):
                entry = flat.records[i]
                if entry is not None and entry[0] == block:
                    entry[1], entry[3] = self._serial, clock     # replaced in place
                    continue
                key = flat.keys[i]
                draw = flat.entries[i][1]
                entry = flat.records[i] = self._blocks[key] = [block, self._serial,
                                                                (*draw.material, draw.background, draw.silhouette),
                                                                clock]
                self._object_blocks.setdefault(key[0], set()).add(key)
            if error is None:
                break
            # Drop only the failing draw's material (its other draws too) and report it.
            failed = rows[done]
            material = flat.entries[failed][2]
            released.add(material.effect)
            self._fail_material(flat.entries[failed], error)
            intact = False
            # The rest of the group, without that material's draws.
            remaining = group[start + done + 1:]
            keep = flat.effects[remaining] != material.effect
            group = np.concatenate((group[:start + done + 1], remaining[keep]))
            table = np.concatenate((table[:start + done + 1], table[start + done + 1:][keep]))
            start += done + 1
        return intact

    def _fixed_presets(self, flat: _Flat, view: np.ndarray, projection: np.ndarray) -> None:
        """Per frame: the frame's view, projection and lights for the
        fixed-function draws; their presets (world matrix, frame states) are
        set for new or renumbered draws, and for all of them when the lighting
        or the device changes."""
        slots = np.flatnonzero(flat.fixed_slots >= 0)
        if not len(slots):
            return
        self.renderer.set_texture_transform(self._ff_matrix_base - 2, np.asarray(view, dtype=np.float32))
        self.renderer.set_texture_transform(self._ff_matrix_base - 1, np.asarray(projection, dtype=np.float32))
        self.renderer.set_fixed_function(np.eye(4), view, projection, prim_lights(self.lighting), d3d_material())
        key = (id(self.lighting), getattr(self.renderer, "reset_generation", None))
        if flat.fixed_key != key:
            flat.fixed_done[:] = False
        slots = slots[~flat.fixed_done[slots]]
        if not len(slots):
            return
        lighting = self.lighting
        common = [(STATE_RENDER, 0, RS["FOGSTART"], _float_bits(lighting.fog_start)),
                  (STATE_RENDER, 0, RS["FOGEND"], _float_bits(lighting.fog_end))]
        common += [(STATE_RENDER, 0, RS[name], value) for name, value in _FF_STATES]
        common += [(STATE_SAMPLER, 0, state, 2) for state in (5, 6, 7)]
        common += [(STATE_TRANSFORM, 0, D3DTS_VIEW, self._ff_matrix_base - 2),
                   (STATE_TRANSFORM, 0, D3DTS_PROJECTION, self._ff_matrix_base - 1)]
        for i in slots.tolist():
            slot = int(flat.fixed_slots[i])
            # RGBA for transparent and heat phases, background or not (as _Flat's presets).
            writes = 15 if flat.transparent[i] or flat.group[i] == _HEAT else 7
            states = [(STATE_RENDER, 0, state, value) for state, value in self._preset_states(writes)]
            matrix = self._ff_matrix_base + 2 * slot
            self.renderer.set_texture_transform(matrix, np.asarray(flat.worlds[i], dtype=np.float32))
            self.renderer.set_state_preset(self._ff_preset_base + 2 * slot + 2, states + common
                                           + [(STATE_TRANSFORM, 0, D3DTS_WORLD, matrix)])
        flat.fixed_done[slots] = True
        flat.fixed_key = key

    def _render_cube(self) -> None:
        """THEORY: reflective effects sample the water's sky cube (cleared to
        the water sky colour, then the domes), rendered here when used. The
        faces do not depend on the camera (time 0, at the origin), so they
        are re-rendered only when the sky, its lighting or the device (a reset
        empties targets) changed; the editor renders its cube every frame."""
        if self._cube is None or not self._cube_users:
            return
        colour = (0., 0., 0.)
        if self._sky is not None and self._sky.clear_colour is not None:
            colour = self._sky.clear_colour
        sky = self._sky
        key = (self._cube, getattr(self.renderer, "reset_generation", None), id(sky),
               getattr(sky, "version", None), id(getattr(sky, "lighting", None)), tuple(colour))
        if key == self._cube_key:
            return
        self._cube_key = None
        for face in range(6):
            draws = sky.cube_draws(face) if sky is not None else []
            self.renderer.render_target(self._cube, draws, d3dcolor(colour), face)
        self._cube_key = key

    def object_boxes(self, ids=None, select: bool = False) -> dict[int, np.ndarray]:
        """{objectid: (centre, half extents)} of the objects with draws: the
        placed model box, or a point box at the position (extents 0) for a
        model without bounds. ``select`` gives the collision box the
        selection highlight uses instead (pass52). ``ids`` limits the result."""
        wanted = self._draws if ids is None else {oid: self._draws[oid] for oid in ids if oid in self._draws}
        key = "select" if select else "box"
        hidden: frozenset[int] = self.hidden_objects
        return {oid: np.asarray(getattr(draws[0], key), dtype=np.float64) for oid, draws in wanted.items()
                  if oid >= 0 and oid not in hidden and draws and getattr(draws[0], key) is not None}

    def _drawn_members(self) -> list:
        """(company objectid, first draw) per drawn member of a visible company."""
        if not self._visible:
            return []
        hidden: frozenset[int] = self.hidden_objects
        return [(member_company(oid), draws[0]) for oid, draws in self._draws.items()
                if oid < 0 and draws and member_company(oid) not in hidden]

    def member_hit(self, origin: np.ndarray, direction: np.ndarray | tuple[float, float, float], *,
                   within: float | None = None) -> int | None:
        """The company objectid of the nearest drawn member whose placed model
        box the ray enters, or None (G19: a member pick selects its company;
        members are never picked on their own). ``within`` is the entry
        distance of the placed-object pick: a member counts only when the
        ray enters its box nearer than that (a placed object in front wins)."""
        from .overlays import pick_boxes
        drawn = [(company, draw.box) for company, draw in self._drawn_members() if draw.box is not None]
        hit = pick_boxes(np.asarray(origin, dtype=np.float64), np.asarray(direction, dtype=np.float64),
                         [np.asarray(box, dtype=np.float64) for _, box in drawn], distance=True)
        if hit is None or (within is not None and hit[1] >= within):
            return None
        return drawn[hit[0]][0]

    def member_anchors(self) -> list:
        """(company objectid, member position) per drawn member of a visible
        company, in spawn order (G19: a marquee over a member takes its company)."""
        return [(company, tuple(float(v) for v in draw.anchor)) for company, draw in self._drawn_members()
                if draw.anchor is not None]

    @property
    def pending(self) -> int:
        return len(self._pending)

    @property
    def uploads_pending(self) -> bool:
        """Materials of the current assets still to place or upload."""
        return self._dirty or bool(self._pending)

    @property
    def background_draws(self) -> list:
        """In_Background objects (space), before the depth-only clear."""
        return list(self._lists[0])

    @property
    def opaque_draws(self) -> list:
        return list(self._lists[1])

    @property
    def transparent_draws(self) -> list:
        """Transparent-phase objects, trees and grass, farthest first."""
        return list(self._lists[2])

    @property
    def transparent_distances(self) -> list:
        """The eye distances of transparent_draws (the sort key), for merging
        other far-to-near lists (particles, pass53)."""
        return list(self._distances[2])

    @property
    def heat_distances(self) -> list:
        return list(self._distances[4])

    @property
    def shadow_draws(self) -> list:
        """Shadow volumes (stencil only), drawn after the opaque sky (pass46);
        empty while the Shadows layer is off."""
        return list(self._lists[3])

    @property
    def heat_draws(self) -> list:
        """Heat-phase objects (MeshHeat, RSkinHeat), farthest first: drawn into
        the cleared distortion frame by the post scene (pass47); empty under
        Heat Debug, which draws them with the transparent phase."""
        return list(self._lists[4])

    @property
    def silhouette_draws(self) -> list:
        """The Occluded-phase silhouettes of the occluded members and
        Occlusion_Silhouette_Enabled units (pass52, pass54 §2), drawn after
        the opaque objects and before the shadow volumes."""
        return list(self._lists[5])

    @property
    def draws(self) -> list:
        """The scene-phase draws; heat_draws belong to the post scene."""
        return (self.background_draws + self.opaque_draws + self.silhouette_draws + self.shadow_draws
                + self.transparent_draws)

    @property
    def status(self) -> list[str]:
        """Failures and the objects left out, for the status line. Kept
        while its inputs stand: every placement (the skipped reasons, the
        members and their reports) drops the flat arrays, so the flat object,
        the assets and the failure labels identify them."""
        flat = self._flat
        key = (None if flat is None else id(flat), id(self._assets), len(self._skipped), len(self._objects),
               tuple(self._material_failures), len(self._member_reports), len(self.members))
        cached = self._status_cache
        if flat is not None and cached is not None and cached[0] == key and cached[1] is flat:
            return list(cached[2])
        status = self._status()
        self._status_cache = None if flat is None else (key, flat, status)
        return list(status)

    def _status(self) -> list[str]:
        skipped = {}
        for reasons in self._skipped.values():
            for key, value in reasons.items():
                skipped[key] = skipped.get(key, 0) + value
        assets = list(self._assets.failures) if self._assets is not None else []
        dropped = self._flat.fixed_dropped if self._flat is not None else 0
        extra = [f"{dropped} fixed-function object sub-meshes not drawn (over {OBJECT_FF_LIMIT})"] if dropped else []
        members = sum(len(m) for m in self.members.values())
        if members:
            extra.append(f"{members} members of {len(self.members)} companies")
        reports = [line for lines in self._member_reports.values() for line in lines]
        return assets + list(self._material_failures.values()) + skipped_summary(skipped) + extra + reports


class GhostScene(ObjectScene):
    """An isolated transient draw list; never uses the map's keyed placement path.

    Material uploads and parameter recording reuse ObjectScene, while the only
    input is a synthetic ObjectInfo. Neither map boxes nor map draws see it.
    """
    def __init__(self, renderer, effects) -> None:
        super().__init__(renderer, effects)
        self._ghosts = ()
        self._opacity_ratio = 1.0
        self._fade_effect: int | None = None
        self._fade_mesh: int | None = None
        self._fade_key: tuple[int, int, float] | None = None
        # Keep transient fixed-function world matrices/presets disjoint from
        # all 16,000 retained map slots.
        self._ff_preset_base, self._ff_matrix_base = 50000, 50002

    def set_ghosts(self, ghosts: tuple) -> None:
        if ghosts != self._ghosts:
            self._ghosts = tuple(ghosts)
            self._place()

    def set_opacity(self, opacity_ratio: float) -> None:
        if opacity_ratio == self._opacity_ratio:
            return
        if opacity_ratio < 1 and self.renderer.back_buffer_alpha:
            alpha_factor: int = round(opacity_ratio * ALPHA_MAX) << ALPHA_SHIFT
            self.renderer.set_state_preset(GHOST_ALPHA_WRITE_PRESET, (
                *GHOST_COMMON_STATES,
                (STATE_RENDER, 0, RS["SRCBLEND"], D3DBLEND_BLENDFACTOR),
                (STATE_RENDER, 0, RS["DESTBLEND"], D3DBLEND_ZERO),
                (STATE_RENDER, 0, D3DRS_BLENDFACTOR, alpha_factor),
                (STATE_RENDER, 0, RS["COLORWRITEENABLE"], D3DCOLORWRITE_ALPHA),
            ))
            self.renderer.set_state_preset(GHOST_COLOUR_WRITE_PRESET, GHOST_COLOUR_WRITE_STATES)
        elif opacity_ratio < 1:
            self.renderer.set_state_preset(GHOST_BLEND_PRESET, GHOST_ALPHA_STATES)
        self._opacity_ratio = opacity_ratio

    def sync_preview(self, width_px: int, height_px: int) -> None:
        if self._opacity_ratio == 1 or self.renderer.back_buffer_alpha:
            return
        if not self.draws:
            return
        key: tuple[int, int, float] = (width_px, height_px, self._opacity_ratio)
        if key == self._fade_key:
            return
        self._fade_key = None
        if self._fade_effect is None:
            self.renderer.set_state_preset(GHOST_FADE_PRESET, GHOST_FADE_STATES)
            self._fade_effect = self.renderer.load_effect(self._effect_data(GHOST_FADE_EFFECT))
        vertices: np.ndarray = np.zeros(len(SCREEN_QUAD_XY), dtype=LINE_VERTEX)
        vertices["position"][:, :2] = SCREEN_QUAD_XY
        vertices["colour"] = apply_opacity(WHITE_ARGB, 1 - self._opacity_ratio)
        # Restore the original frame by the complement of the ghost opacity.
        # Sampling at texel centres keeps the underlying scene sharp.
        vertices["uv"] = (SCREEN_QUAD_XY * [HALF_RATIO, -HALF_RATIO] + HALF_RATIO
                          + [HALF_RATIO / width_px, HALF_RATIO / height_px])
        mesh: int = self.renderer.set_prim_mesh(vertices, FVF_LINE)
        if self._fade_mesh is not None:
            self.renderer.release_mesh(self._fade_mesh)
        self._fade_mesh, self._fade_key = mesh, key

    @property
    def preview_draws(self) -> list[tuple[int, ...]]:
        draws: list[tuple[int, ...]] = self.draws
        if not draws or self._opacity_ratio == 1:
            return draws
        if self.renderer.back_buffer_alpha:
            # Stage the scaled alpha, then use it for RGB. Both draws retain material alpha testing.
            return [
                _with_ghost_preset(draw, preset)
                for draw in draws
                for preset in (GHOST_ALPHA_WRITE_PRESET, GHOST_COLOUR_WRITE_PRESET)
            ]
        if self._fade_key is None:
            return []
        assert self._fade_effect is not None and self._fade_mesh is not None, "Ghost fade resources are missing"
        # Blend with the original frame after the material's alpha test and blend.
        fade: tuple[int, ...] = (self._fade_effect, self._fade_mesh, 0, SCREEN_QUAD_TRIANGLES, -1, -1,
                                GHOST_FADE_PRESET, FRAME_TEXTURE, TOPOLOGY_SCREEN, -1)
        return [COPY_FRAME_DRAW, *(_with_ghost_preset(draw, GHOST_BLEND_PRESET) for draw in draws), fade]

    def clear(self) -> None:
        if self._fade_mesh is not None:
            self.renderer.release_mesh(self._fade_mesh)
        if self._fade_effect is not None:
            self.renderer.release_effect(self._fade_effect)
        self._fade_mesh = self._fade_effect = self._fade_key = None
        super().clear()

    def _place(self, force: bool = False) -> None:
        from ..model import ObjectInfo
        objects = {-(n+1): ObjectInfo(-(n+1), crc, tuple(point), (0., 0., heading), False)
                   for n, (crc, point, heading) in enumerate(self._ghosts)}
        for oid in tuple(self._draws):
            if oid not in objects or self._assets is None:
                self._drop_object(oid)
        if self._assets is None: return
        placed = []
        for oid, obj in objects.items():
            if not force and self._objects.get(oid) == obj and oid in self._draws:
                continue
            self._drop_object(oid)
            draws, skipped = object_draws(obj, self._assets, self._wind, shadows=False,
                light=self._light, lighting=self.lighting)
            self._objects[oid], self._draws[oid], self._skipped[oid] = obj, draws, skipped
            self._invalidate(oid)
            placed.append(oid)
        self._queue_missing(placed)

    def object_boxes(self, ids=None, select: bool = False) -> dict:
        return {}


def _with_ghost_preset(draw: tuple[int, ...], preset: int) -> tuple[int, ...]:
    return (*draw[:DRAW_POST_PRESET_INDEX], preset, *draw[DRAW_POST_PRESET_INDEX + 1:])
