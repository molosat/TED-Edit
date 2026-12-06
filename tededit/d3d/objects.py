"""Map objects as static ALO meshes: types, assets, placement, colour and
constants (pass44).

Pure numpy, no Qt and no device, so the view and render_capture share one recipe.

- Types (pass38 section 7 rule, as the Add Object list): the type's nearest
  Land_Model_Name (Space_Model_Name on space maps), Scale_Factor,
  In_Background, damage thresholds and alternates, No_Colorization_Color and
  behaviours, from the unpatched XML.
- Placement (OBSERVED, every object draw of the Naboo, Alderaan and water
  traces): world = bone @ object, where object = Rz(z + 90) scaled by
  Scale_Factor and translated to the stored position. No Layer_Z_Adjust.
  Rotations about x and y compose like the domes', Rz Ry Rx Rz(90)
  (OBSERVED pass50 trace_objs: rocks at (30, 0, z), (0, 30, z), (20, 40, 60)).
- Damage variant (OBSERVED at health 1, see damage_alt): the alternate of the
  last Land_Damage_Thresholds entry the health is at or below, else _ALT0.
  A mesh without an _ALT suffix belongs to every variant (DECOMPILED
  FUN_140111f60 / FUN_1400e56d0).
- Team colour (DECOMPILED FUN_1401fda40 / FUN_1404a0300 / FUN_1401d0010,
  OBSERVED trace_team): "Colorization" is (r, g, b, 1) / 255 from the owner's
  faction Color for capture points and build pads, otherwise the type's
  No_Colorization_Color when nonzero, otherwise the faction's. Owners past
  the faction list are not drawn. A capture point also sets the float4
  "Color" of its MeshAdditive* materials to (r, g, b, 1) of that colour
  (DECOMPILED FUN_1404a1160 from FUN_14049ffa0 / FUN_1404a0110, OBSERVED).
- Phase 5b (pass45): every mesh LOD is placed and the scene picks one per
  object and frame (``lod_factors`` / ``chosen_lods``, DECOMPILED
  FUN_1400c3a80 with an OBSERVED screen scale); skinned sub-meshes draw in
  the rest pose through a palette (``skin_palette``); Tree.fx bends with the
  scene clock (``wind_bend``) and Grass.fx reads the scene wind
  (``wind_grass_params``). Company members, which the editor spawns around a
  company in formation with idle animations, are reported, not drawn.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
import math
from pathlib import Path
import re
import threading
import weakref
from typing import TYPE_CHECKING, Any

import numpy as np

from ..model import MapModel
from ..alo import (LIGHT_DIRECTIONAL, LIGHT_OMNI, LIGHT_SPOT, AloError, collision_box, engine_lod, max_lod,
                   model_box, object_meshes, parse_alo)

if TYPE_CHECKING:
    from ..alo import AloModel, Mesh, SubMesh
    from ..gamedata import GameData
    from ..model import ObjectInfo
    from .members import MemberInstance
    from .terrain_lighting import TerrainLighting

MODEL_TAGS = {"land": "LAND_MODEL_NAME", "space": "SPACE_MODEL_NAME"}
# DECOMPILED (pass50): the type table has only Land_Damage_Thresholds
# (0x140f12b40, type +0xea8) and Land_Damage_Alternates; the exe has no
# Space_Damage_* tag, so space objects use the same fields.
DAMAGE_TAGS = {"land": ("LAND_DAMAGE_THRESHOLDS", "LAND_DAMAGE_ALTERNATES"),
               "space": ("LAND_DAMAGE_THRESHOLDS", "LAND_DAMAGE_ALTERNATES")}
# Behaviours whose objects take the owner's faction Color (DECOMPILED FUN_1404a0300
# reads the capture-point and build-pad components).
TEAM_COLOUR_BEHAVIOURS = frozenset(("CAPTURE_POINT", "TACTICAL_BUILD_OBJECTS"))
# Shader stems the objects scene leaves out: shadow volumes (Phase 6, drawn
# only as shadow parts), collision meshes, and ALO sub-meshes with an
# occluded-unit shader (no traced map has one). The editor's occluded
# silhouettes are engine-made: OBSERVED pass50 (trace_land, 96 draws) it draws
# spawned company members' RSkin meshes again in the Occluded phase (ZFUNC
# GREATER, no depth write, alpha blend) with Color = the owner faction's Color
# at alpha 128/255, never a placed object; TED-Edit draws no members (pass45
# §4). MeshHeat/RSkinHeat draw in the heat phase (Phase 7, pass47).
SHADOW_STEMS = ("MESHSHADOWVOLUME", "RSKINSHADOWVOLUME")
NOT_DRAWN = SHADOW_STEMS + ("MESHOCCLUDEDUNIT", "RSKINOCCLUDEDUNIT", "MESHCOLLISION")
# The Occluded-phase effects a silhouette draws with (OBSERVED trace_land:
# the 96 skinned silhouette draws bind m_viewProj, m_skinMatrixArray and
# m_fogVals with a pixel Color; the rigid one m_worldViewProj, m_fogVals and
# Color: the shipped RSkinOccludedUnit / MeshOccludedUnit signatures) and
# their phase. The effects set the Occluded states themselves (ZFUNC GREATER,
# no depth write, SRCALPHA / INVSRCALPHA, stencil NOTEQUAL ref 64 mask 64
# pass REPLACE; THEORY from the trace's states, as the shadow effects do).
OCCLUDED_PHASE = "OCCLUDED"
OCCLUDED_SHADERS = {"skin": "RSkinOccludedUnit.fx", "rigid": "MeshOccludedUnit.fx"}
SILHOUETTE_ALPHA = float(np.float32(0x80) / np.float32(255))
# Draw kinds (pass45): rigid meshes, Tree.fx (per-frame wind bend), Grass.fx
# (scene wind) and skinned meshes (a bone palette).
RIGID, TREE, GRASS, SKIN = "rigid", "tree", "grass", "skin"
KIND_STEMS = {"TREE": TREE, "GRASS": GRASS}
# AlamoEngineSkinning.fxh: float4x3 m_skinMatrixArray[24] : SKINMATRIXARRAY.
MAX_BONES = 24
# DECOMPILED FUN_1401293c0: render phases the objects scene draws. Unknown
# names (SemiOpaque) fall back to Opaque.
OPAQUE_PHASES = ("OPAQUE", "TERRAINMESH")
TRANSPARENT_PHASE = "TRANSPARENT"
# DECOMPILED FUN_1400ed350 (pass47): phase 11, after Transparent, draws into
# the cleared distortion frame, sorted farthest first like Transparent.
HEAT_PHASE = "HEAT"
SKIPPED_PHASES = ("SHADOW", "OCCLUDED", "FISSURE", "WATER")
# The rigid and skinned effects whose _ALAMO_RENDER_PHASE is "Heat" (as
# TRANSPARENT_STEMS, for device-free tools).
HEAT_STEMS = frozenset(("MESHHEAT", "RSKINHEAT"))
# The rigid-mesh effects whose _ALAMO_RENDER_PHASE is "Transparent" (derived
# from the effects; the scene reads the phase from each loaded effect, and
# this table serves device-free tools such as the trace verifier).
# Tree.fx is Transparent; Grass.fx is SemiOpaque, which OBSERVED (pass45)
# draws in the sorted transparent list with RGBA colour writes.
TRANSPARENT_STEMS = frozenset(("MESHADDITIVE", "MESHADDITIVEOFFSET", "MESHADDITIVEVCOLOR", "MESHALPHA",
                               "MESHALPHAGLOSS", "MESHALPHASCROLL", "BATCHMESHALPHA", "MESHSHIELD", "NEBULA",
                               "TREE", "GRASS", "RSKINALPHA", "RSKINALPHAGLOSS", "RSKINADDITIVE",
                               "RSKINADDITIVEVCOLOR"))
# The effects whose phase is "TerrainMesh" (phase 1, drawn before Opaque).
TERRAIN_MESH_STEMS = frozenset(("TERRAINMESHBUMP", "TERRAINMESHGLOSS", "MESHADDITIVEREFLECTION"))
# OBSERVED (Naboo BatchMeshGloss/BatchMeshAlpha): m_distanceFadeVals.
DISTANCE_FADE = np.array((-0.001, 11.0, 0, 0), dtype=np.float32)
# Shadow volumes (pass46). DECOMPILED FUN_140126230 (SHADOW_EXTRUSION_DISTANCE)
# sets FUN_140105490() = DAT_140f09378, a static 200.0 with no writers;
# OBSERVED (every trace) m_extrusion (200, 0, 0, 0) on mesh and skin volumes.
SHADOW_EXTRUSION = 200.
# DECOMPILED FUN_1400ed350: the shadow phase adds 0.001 to the camera's z bias
# (+0x38), which rebuilds the projection with P[3][2] + 0.001 (OBSERVED: the
# volumes' m_viewProj and m_worldViewProj carry it).
SHADOW_DEPTH_BIAS = 0.001


# --- types and factions -----------------------------------------------------

@dataclass(frozen=True)
class ObjectRequest:
    """What the background loader resolves: the map kind and the type CRCs."""
    kind: str
    types: tuple


@dataclass(frozen=True)
class ObjectType:
    crc: int
    name: str
    model: str
    scale: float = 1.
    in_background: bool = False
    thresholds: tuple = ()
    alternates: tuple = ()
    no_colorization: tuple | None = None   # (r, g, b) 0..255, None when zero/absent
    team_colour: bool = False              # capture point or build pad
    company_units: tuple = ()              # Company_Units type names (a company's members)
    select_box: float = 0.                 # Scale_Factor x Select_Box_Scale of a SELECTABLE type, else 0
    range_radius: float = 0.               # View > Show Object Ranges ring radius, 0 for none
    lod_bias: float = 4.                   # LOD_Bias, DEFAULT_LOD_BIAS when absent (pass52)
    # A raised base shield (BASE_SHIELD behaviour, Base_Shield_Always_Off
    # false): the Shield_Sub_Mesh name ("" for none) and Shield_Normal_Color
    # (None when absent: the ALO's Color stays). pass52.
    shield_mesh: str = ""
    shield_colour: tuple | None = None
    # Occlusion_Silhouette_Enabled (type +0xd9; False when absent, THEORY):
    # the editor draws the unit's silhouette where terrain or an object
    # hides it (pass52; TED-Edit does not, a recorded deviation).
    silhouette: bool = False
    # Land_Model_Anim_Override_Name (type +0x248, "" when absent): the model
    # whose animations a land unit plays; a company member's idle animation
    # is <its stem>_IDLE_00.ALA (pass45 §4, pass54 §1). Members only: a
    # placed object stays in the rest pose.
    anim_override: str = ""
    # Is_Decoration (pass54 §1.2 (5)): a decoration is no formation blocker.
    # Bushes, weeds and ground cover carry it (OBSERVED trace_land).
    decoration: bool = False
    # Is_Marker/MARKER models are editor placement aids, absent from gameplay.
    editor_only: bool = False
    # Marker_For_Specific_Object_Type: the game swaps this marker for a real structure at load
    # (a skirmish base's command centre, factories and build pads), so game views keep it.
    structure_stand_in: bool = False


@dataclass(frozen=True)
class Faction:
    name: str
    colour: tuple            # (r, g, b) 0..255
    no_colorization: tuple   # (r, g, b) 0..255


@dataclass(frozen=True, eq=False)
class ObjectAssets:
    request: ObjectRequest
    types: dict              # crc -> ObjectType or None (unknown / no model)
    models: dict             # model file name (upper case) -> AloModel
    textures: dict           # texture name (lower case) -> bytes
    factions: tuple
    failures: tuple = ()
    colour_override: tuple | None = None  # fixed RGBA for isolated asset captures
    # Phase 6 M2: every loaded type by name (Company_Units members included)
    # and the members' idle animations (ALA key -> kernel Animation, None
    # when unreadable; absent when never asked for).
    names: dict = field(default_factory=dict)
    animations: dict = field(default_factory=dict)

    def type_named(self, name: str) -> ObjectType | None:
        """The ObjectType of a loaded type name (a company's member), or None."""
        crc = self.names.get(name.upper())
        return None if crc is None else self.types.get(crc)


def editor_marker_ids(model: MapModel | None, assets: ObjectAssets | None) -> frozenset[int]:
    if model is None or assets is None:
        return frozenset()
    # XML semantics keep actual capture points and mines visible in game reviews, and markers
    # standing in for structures the game builds there.
    editor_types: set[int] = {crc for crc, definition in assets.types.items()
                              if definition is not None and definition.editor_only
                              and not definition.structure_stand_in}
    return frozenset(placed.objectid for placed in model.objects if placed.type_crc in editor_types)


def object_request(model, document=None, extra_types: Iterable[int] = ()) -> ObjectRequest | None:
    """The request for a map snapshot, or None without objects."""
    crcs = {int(o.type_crc) for o in getattr(model, "objects", ()) or ()} | set(map(int, extra_types))
    if not crcs:
        return None
    kind = "space" if getattr(document, "kind", getattr(model, "kind", "land")) == "space" else "land"
    return ObjectRequest(kind, tuple(sorted(crcs)))


def _numbers(text: str) -> list:
    out = []
    for token in (text or "").replace(",", " ").split():
        try:
            out.append(float(token))
        except ValueError:
            pass
    return out


def _colour(text: str) -> tuple[float, float, float] | None:
    values = _numbers(text)
    return tuple(values[:3]) if len(values) >= 3 else None


def _bool(text: str) -> bool:
    return (text or "").strip().lower() in ("yes", "true", "1")


def resolve_type(synth, definitions, name: str, crc: int, kind: str) -> ObjectType:
    """ObjectType for one XML type name (no model: model "")."""
    chain = synth._type_chain(definitions, name)

    def text(tag: str) -> str:
        node = synth._nearest(chain, tag)
        return node.text.strip() if node is not None and node.text else ""

    behaviours = set()
    for tag in ("BEHAVIOR", "LANDBEHAVIOR" if kind == "land" else "SPACEBEHAVIOR"):
        node = synth._nearest(chain, tag)
        if node is not None:
            behaviours.update(synth._tokens(node.text or ""))
    scale = _numbers(text("SCALE_FACTOR"))
    thresholds, alternates = (tuple(_numbers(text(tag))) for tag in DAMAGE_TAGS[kind])
    plain = _colour(text("NO_COLORIZATION_COLOR"))
    if plain is not None and not any(plain):
        plain = None
    units = synth._nearest(chain, "COMPANY_UNITS")
    box = _numbers(text("SELECT_BOX_SCALE"))
    select_box = (float(np.float32(scale[0] if scale else 1.) * np.float32(box[0]))
                  if "SELECTABLE" in behaviours and box else 0.)
    bias = _numbers(text("LOD_BIAS"))
    shield, shield_colour = "", None
    if "BASE_SHIELD" in behaviours and not _bool(text("BASE_SHIELD_ALWAYS_OFF")):
        shield = text("SHIELD_SUB_MESH") or DEFAULT_SHIELD_SUB_MESH
        values = _numbers(text("SHIELD_NORMAL_COLOR"))
        shield_colour = tuple(values[:4]) if len(values) >= 4 else None
    return ObjectType(crc, name, text(MODEL_TAGS[kind]), scale[0] if scale else 1., _bool(text("IN_BACKGROUND")),
                      thresholds, tuple(int(a) for a in alternates), plain,
                      bool(behaviours & TEAM_COLOUR_BEHAVIOURS),
                      _token_list(synth, units.text or "") if units is not None else (),
                      select_box, range_radius(synth, definitions, chain, behaviours),
                      bias[0] if bias else DEFAULT_LOD_BIAS, shield, shield_colour,
                      _bool(text("OCCLUSION_SILHOUETTE_ENABLED")),
                      text("LAND_MODEL_ANIM_OVERRIDE_NAME") if kind == "land" else "",
                      _bool(text("IS_DECORATION")),
                      _bool(text("IS_MARKER")) or "MARKER" in behaviours,
                      bool(text("MARKER_FOR_SPECIFIC_OBJECT_TYPE")))


def _token_list(synth, text: str) -> tuple[str, str]:
    """The tag's tokens in order with repeats (Company_Units spawns one
    member per entry, pass54 §1): the kernel's ``token_list`` when it has
    one, else the same split here (older kernels only offer the set)."""
    token_list = getattr(synth, "token_list", None)
    if token_list is not None:
        return tuple(token_list(text))
    return tuple(token for token in re.split(r"[,\s]+", text.strip().upper()) if token)


def _first(synth, chain, tag: str, default: float = 0.) -> float:
    node = synth._nearest(chain, tag)
    values = _numbers(node.text) if node is not None else []
    return np.float32(values[0] if values else default)


def _grenade(synth, chain) -> bool:
    node = synth._nearest(chain, "PROJECTILE_CATEGORY")
    return node is not None and (node.text or "").strip().upper() == "GRENADE"


def range_radius(synth, definitions, chain, behaviours: set) -> float:
    """The ring View > Show Object Ranges draws for a placed object of the
    type (FUN_140064720 and FUN_14026d630, DECOMPILED; radii OBSERVED
    trace_c_ranges and trace_c_ranges2): Base_Shield_Radius when positive;
    else, for a TURRET type, the lob range Max_Speed^2 / (Projectile_Grenade_
    Gravity x Projectile_Grenade_Gravity_Lob_Mod) of a GRENADE first
    projectile (or of the type itself), else Targeting_Max_Attack_Distance.
    A placed object in the editor has no active ability and is not deployed,
    so the ability and Deployed_Max_Attack_Distance_Multiplier branches never
    apply. 0 when no ring is drawn."""
    shield = _first(synth, chain, "BASE_SHIELD_RADIUS")
    if shield > 0:
        return float(shield)
    if "TURRET" not in behaviours:
        return 0.
    grenade = chain if _grenade(synth, chain) else None
    if grenade is None:
        node = synth._nearest(chain, "PROJECTILE_TYPES")
        names = (node.text or "").replace(",", " ").split() if node is not None else []
        if names:
            try:
                projectile = synth._type_chain(definitions, names[0])
            except (KeyError, ValueError):
                projectile = None
            if projectile and _grenade(synth, projectile):
                grenade = projectile
    if grenade is not None:
        speed = _first(synth, grenade, "MAX_SPEED")
        lob = (_first(synth, grenade, "PROJECTILE_GRENADE_GRAVITY")
               * _first(synth, grenade, "PROJECTILE_GRENADE_GRAVITY_LOB_MOD", 1.))
        radius = speed * speed / lob if lob > 0 else np.float32(0)
    else:
        radius = _first(synth, chain, "TARGETING_MAX_ATTACK_DISTANCE")
    return float(radius) if np.isfinite(radius) and radius > 0 else 0.


def load_factions(read: Callable[..., Any]) -> tuple[Faction, ...]:
    """Factions in FACTIONFILES.XML order with their Color and No_Colorization_Color.
    THEORY: a missing No_Colorization_Color reads as white."""
    from ..kernel import import_kernel_module
    parser = import_kernel_module("xml_tolerant")
    root, _warnings = parser.parse_bytes(read("DATA/XML/FACTIONFILES.XML"))
    out = []
    for entry in root.children:
        path = (entry.text or "").strip().replace("\\", "/")
        if not path:
            continue
        if not path.upper().startswith("DATA/"):
            path = "DATA/XML/" + path
        faction_root, _warnings = parser.parse_bytes(read(path))
        for element in faction_root.children:
            if element.tag.upper() != "FACTION":
                continue
            name = next((v for k, v in element.attrib.items() if k.upper() == "NAME"), None)
            if not name:
                continue
            tags = {c.tag.upper(): (c.text or "") for c in element.children}
            out.append(Faction(name, _colour(tags.get("COLOR")) or (255., 255., 255.),
                               _colour(tags.get("NO_COLORIZATION_COLOR")) or (255., 255., 255.)))
    return tuple(out)


class ObjectAssetCache:
    """Definitions, factions, types, ALOs and texture bytes shared by the
    background loads of one game installation (thread safe)."""

    def __init__(self, definitions: dict | None = None) -> None:
        self._lock = threading.Lock()
        self.definitions = definitions
        self.factions = None
        self.names = None
        self.types = {}
        self.models = {}
        self.textures = {}
        self.animations = {}
        # Cache key -> failure message, re-reported by every load that hits it.
        self.failures = {}


def _model_textures(model: AloModel, shown: tuple = ()) -> set:
    """Texture names of the model's drawn meshes: the visible ones and the
    hidden ones named in ``shown`` (a raised base shield's sub-meshes)."""
    shown = {name.lower() for name in shown}
    names = set()
    for mesh in model.meshes:
        if mesh.hidden and mesh.name.lower() not in shown:
            continue
        for sub in mesh.submeshes:
            names.update(t for t in sub.textures.values() if t)
    return names


def load_object_assets(gamedata, request: ObjectRequest | None, cache: ObjectAssetCache | None = None,
                       xml_gamedata: GameData | None = None) -> ObjectAssets:
    """Resolve the request's types, ALOs and textures (background thread).

    ``xml_gamedata`` reads the type XML (the editor's unpatched view, pass38
    section 7); it defaults to ``gamedata``.
    """
    from ..gamedata import texture_path
    from ..kernel import import_kernel_module
    cache = cache or ObjectAssetCache()
    failures = {}
    if request is None:
        return ObjectAssets(request, {}, {}, {}, (), ())
    xml = xml_gamedata or gamedata
    synth = import_kernel_module("ted_object_synth")
    crc32 = import_kernel_module("crc").eaw_crc32
    with cache._lock:
        if cache.definitions is None:
            from ..definitions import definitions
            cache.definitions = definitions(xml)
        if cache.names is None:
            cache.names = {crc32(name): name for name in cache.definitions}
        if cache.factions is None:
            try:
                cache.factions = load_factions(xml.read)
            except Exception as exc:
                cache.factions = ()
                cache.failures["factions"] = f"Factions unreadable ({exc}); objects drawn with white team colours"

        def failed(key: str | tuple[str, str | tuple[str, int]]) -> None:
            if key in cache.failures:
                failures[key] = cache.failures[key]

        failed("factions")
        types, models, textures, names, animations = {}, {}, {}, {}, {}

        def load_type(crc: int) -> ObjectType | None:
            key = (request.kind, crc)
            if key not in cache.types:
                name = cache.names.get(crc)
                otype = None
                if name is not None:
                    try:
                        otype = resolve_type(synth, cache.definitions, name, crc, request.kind)
                    except Exception as exc:
                        cache.failures[("type", key)] = f"Object type {name}: XML unreadable ({exc})"
                cache.types[key] = otype
            failed(("type", key))
            otype = types[crc] = cache.types[key]
            if otype is None:
                return None
            names[otype.name.upper()] = crc
            if not otype.model:
                return otype
            model_key = _model_file(otype.model)
            if model_key not in cache.models:
                try:
                    cache.models[model_key] = parse_alo(gamedata.read("DATA/ART/MODELS/" + model_key))
                except (OSError, AloError, ValueError, KeyError) as exc:
                    cache.models[model_key] = None
                    cache.failures[("model", model_key)] = f"Object model {otype.model} unavailable ({exc})"
            failed(("model", model_key))
            model = cache.models[model_key]
            if model is None:
                return otype
            models[model_key] = model
            for texture in _model_textures(model, shield_meshes(otype.shield_mesh)):
                tkey = texture.lower()
                if tkey not in cache.textures:
                    try:
                        path = texture_path(gamedata, texture)
                        if path is None:
                            raise FileNotFoundError(texture)
                        cache.textures[tkey] = gamedata.read(path)
                    except Exception as exc:
                        cache.textures[tkey] = None
                        cache.failures[("texture", tkey)] = f"Object texture {texture}: {exc}"
                failed(("texture", tkey))
                if cache.textures[tkey] is not None:
                    textures[tkey] = cache.textures[tkey]
            return otype

        def load_animation(member_type: ObjectType) -> None:
            # The member's idle animation (pass45 §4, members.idle_animation).
            from .members import idle_animation
            ala = idle_animation(member_type)
            if ala not in cache.animations:
                try:
                    cache.animations[ala] = import_kernel_module("alamo_anim").parse_animation(
                        gamedata.read("DATA/ART/MODELS/" + ala))
                except Exception as exc:
                    cache.animations[ala] = None
                    cache.failures[("animation", ala)] = f"Member animation {ala} unavailable ({exc})"
            failed(("animation", ala))
            animations[ala] = cache.animations[ala]

        for crc in request.types:
            otype = load_type(crc)
            if otype is None or not otype.company_units or request.kind != "land":
                continue
            # A company's members: their types, models, textures and idle
            # animations load with it (Phase 6 M2; the editor spawns them).
            for member_name in dict.fromkeys(otype.company_units):
                member_crc = crc32(member_name)
                member_type = types.get(member_crc) if member_crc in types else load_type(member_crc)
                if member_type is not None and member_type.model and _model_file(member_type.model) in models:
                    load_animation(member_type)
        return ObjectAssets(request, types, models, textures, cache.factions, tuple(failures.values()),
                            names=names, animations=animations)


def model_key(otype) -> str:
    """The type's model as an upper-case file name with .ALO ("" without one)."""
    return "" if otype is None or not otype.model else _model_file(otype.model)


@lru_cache(maxsize=4096)
def _model_file(model: str) -> str:
    key = Path(model.replace("\\", "/")).name.upper()
    return key if key.endswith(".ALO") else key + ".ALO"


# --- per object ---------------------------------------------------------------

def damage_alt(health: float | None, thresholds: tuple, alternates: tuple) -> int:
    """The _ALT index for a health: the alternate of the last threshold the
    health is at or below, else 0, compared as float32 (the engine's health
    and Land_Damage_Thresholds are floats). OBSERVED at health 1 (pass44:
    [1]/[3] ALT3, [1, .5, 0]/[1, 2, 3] ALT1, [1, .66, .33, 0]/[0, 1, 2, 3]
    ALT0, [.66, .33, 0]/[1, 2, 3] ALT0) and below it (pass50 trace_objs,
    [1, .66, .33, 0]/[0, 1, 2, 3]: 0.8 ALT0, 0.66 ALT1, 0.5 ALT1, 0.33 ALT2,
    0.1 ALT2, 0 ALT3; 0.66 and 0.33 hit their threshold only in float32)."""
    health = np.float32(1. if health is None else health)
    alt = 0
    for threshold, alternate in zip(thresholds, alternates):
        if health <= np.float32(threshold):
            alt = int(alternate)
    return alt


def colorization(otype: ObjectType, owner: int | None, factions: tuple) -> np.ndarray | None:
    """(r, g, b, 1) in 0..1 for the material's Colorization, or None when the
    editor does not draw the object (owner past the faction list). The array
    is shared between calls: treat it as read-only."""
    return _colorization(otype, 0 if owner is None else int(owner), tuple(factions))


@lru_cache(maxsize=4096)
def _colorization(otype: ObjectType, owner: int, factions: tuple) -> np.ndarray | None:
    if not factions:
        # Factions unreadable (reported by the loader): draw every object,
        # white unless the type has its own colour.
        own = otype.no_colorization is not None and not otype.team_colour
        rgb = otype.no_colorization if own else (255., 255., 255.)
        colour = np.array((*(np.float32(c) / np.float32(255) for c in rgb), 1.), dtype=np.float32)
        colour.setflags(write=False)
        return colour
    if not 0 <= owner < len(factions):
        return None
    faction = factions[owner]
    if otype.team_colour:
        rgb = faction.colour
    elif otype.no_colorization is not None:
        rgb = otype.no_colorization
    else:
        rgb = faction.no_colorization
    colour = np.array((*(np.float32(c) / np.float32(255) for c in rgb), 1.), dtype=np.float32)
    colour.setflags(write=False)
    return colour


def _rz(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(((math.cos(a), -math.sin(a), 0), (math.sin(a), math.cos(a), 0), (0, 0, 1)))


def _ry(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(((math.cos(a), 0, math.sin(a)), (0, 1, 0), (-math.sin(a), 0, math.cos(a))))


def _rx(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(((1, 0, 0), (0, math.cos(a), -math.sin(a)), (0, math.sin(a), math.cos(a))))


def object_matrix(position: tuple[float, float, float], rotation: tuple[float, float, float],
                  scale: float = 1.) -> np.ndarray:
    """D3D row-vector object transform: column-vector Rz(z) Ry(y) Rx(x) Rz(90)
    scaled by Scale_Factor, at the stored position (OBSERVED for z, pass44;
    for x and y, pass50 trace_objs)."""
    x, y, z = (float(v) for v in rotation)
    r = _rz(z + 90.) if x == 0 and y == 0 else _rz(z) @ _ry(y) @ _rx(x) @ _rz(90.)
    m = np.eye(4)
    m[:3, :3] = r.T * float(scale)
    m[3, :3] = np.asarray(position, dtype=float)
    return m


@dataclass(frozen=True, eq=False)
class ObjectDraw:
    """One sub-mesh of one placed object."""
    objectid: int
    model: str               # model key (upper case file name)
    mesh: int
    submesh: int
    shader: str
    world: np.ndarray = field(repr=False)        # 4x4 row-vector
    centre: np.ndarray = field(repr=False)       # world-space bounds centre
    radius: float = 0.
    colour: np.ndarray | None = field(default=None, repr=False)
    background: bool = False
    # Per-object material values bound with the draw (name -> float array):
    # Colorization, a capture point's MeshAdditive "Color", and a skinned
    # sub-mesh's SKINMATRIXARRAY palette.
    overrides: tuple = ()
    kind: str = RIGID
    lod: int = -1            # the mesh's engine LOD, -1 for every LOD
    # Per object (shared by its draws): the engine's LOD count and the world
    # box (centre, half extents) that picks the LOD; the wind-bend site
    # (box centre x, y and scaled height) of a tree.
    max_lod: int = 0
    box: np.ndarray | None = field(default=None, repr=False)     # (2, 3) centre, extents
    bend: np.ndarray | None = field(default=None, repr=False)    # (cx, cy, h)
    # A shadow volume (MeshShadowVolume / RSkinShadowVolume, pass46).
    shadow: bool = False
    # On a sun-facing billboard bone: its world follows the sun.
    sun: bool = False
    # Per object: the type's LOD_Bias (pass52) and the world collision box
    # (centre, half extents) the selection highlight uses.
    lod_bias: float = 4.
    select: np.ndarray | None = field(default=None, repr=False)
    # An Occluded-phase silhouette (pass52, pass54 §2): the sub-mesh drawn
    # again with the MeshOccludedUnit / RSkinOccludedUnit effect in the
    # owner's faction Color at alpha 128/255, shown only while the object is
    # occluded (``anchor`` is the position the occlusion rays start from).
    silhouette: bool = False
    anchor: np.ndarray | None = field(default=None, repr=False)
    # Per object: ``select`` again when the model has a collision mesh, else
    # None: only these boxes occlude (the silhouettes' rays, objects_scene).
    collider: np.ndarray | None = field(default=None, repr=False)

    @property
    def material(self) -> tuple[str, int, int]:
        return (self.model, self.mesh, self.submesh)

    @property
    def stem(self) -> str:
        return Path(self.shader.replace("\\", "/")).stem.upper()


def _bounds(mesh: Mesh, sub: SubMesh) -> tuple[np.ndarray, float]:
    if mesh.bounds is not None:
        low, high = (np.asarray(b, dtype=float) for b in mesh.bounds)
        if np.all(np.isfinite(low)) and np.all(np.isfinite(high)) and np.all(high >= low):
            return (low + high) / 2, float(np.linalg.norm(high - low)) / 2
    p = sub.vertices["position"].astype(float)
    low, high = p.min(axis=0), p.max(axis=0)
    return (low + high) / 2, float(np.linalg.norm(high - low)) / 2


# ALO bone billboard mode 5: the bone turns about z with the wind. OBSERVED
# (lava, ice: RB_RIB_FLAG_ALT0): rotation Rz(90 + wind heading) whatever the
# object's heading, at the bone's placed position (heading 0 on lava and ice;
# 60 on trace_icewind60, where Rz(90) alone fails, pass50).
BILLBOARD_WIND = 5


# ALO bone billboard mode 4: OBSERVED (pass46, Naboo: the twelve W_Tree_Dec
# "DecShadow" cards, the only mode 4 bones on the traces) the bone turns about
# z so that its +y axis points horizontally away from the sun, whatever the
# object's heading, at the placed bone's position: the card's shadow volume
# then extrudes its full width.
BILLBOARD_SUN = 4


def sun_world(world: np.ndarray, light: np.ndarray | tuple[float, float, float], scale: float = 1.) -> np.ndarray:
    """A sun-facing billboard's world matrix: x' = (dy, -dx), y' = (dx, dy)
    for d the horizontal direction away from the light, scaled, at the
    bone's translation. A light straight overhead keeps the placed matrix."""
    away = -np.asarray(light, dtype=np.float64)[:2]
    norm = float(np.linalg.norm(away))
    if norm <= 1e-9:
        return np.asarray(world, dtype=np.float64)
    dx, dy = away / norm
    m = np.eye(4)
    m[:3, :3] = np.array(((dy, -dx, 0.), (dx, dy, 0.), (0., 0., 1.))) * float(scale)
    m[3, :3] = np.asarray(world)[3, :3]
    return m


def wind_world(world: np.ndarray, heading: float = 0., scale: float = 1.) -> np.ndarray:
    """A wind billboard's world matrix: Rz(90 + heading) at the placed
    bone's translation (OBSERVED heading 0 and 60, pass50)."""
    m = np.eye(4)
    m[:3, :3] = _rz(90. + float(heading)).T * float(scale)
    m[3, :3] = np.asarray(world)[3, :3]
    return m


@dataclass(frozen=True, eq=False)
class _Part:
    """A drawable sub-mesh of one model and damage variant, in model space."""
    mesh: int
    submesh: int
    shader: str
    stem: str
    bone: np.ndarray
    wind: bool
    centre: np.ndarray
    radius: float
    colour_param: bool       # a float4 "Color" (capture points recolour it)
    kind: str = RIGID
    lod: int = -1
    shadow: bool = False
    sun: bool = False        # billboard mode 4: turns away from the sun


@dataclass(frozen=True, eq=False)
class _Shape:
    """Per model: the engine's highest LOD and its box (None without bounds)."""
    max_lod: int
    box: tuple | None
    collision: tuple | None = None   # collision_box, None without collision meshes


# Model parts by (model identity, alt). Entries hold only a weak reference to
# the model, which also guards id reuse, and leave with the model, so a
# dropped asset cache (new installation or mod) frees its ALOs.
_PARTS = {}


def _forget(identity: int) -> None:
    for key in [k for k in list(_PARTS) if k[0] == identity]:
        _PARTS.pop(key, None)


def _cached(model: AloModel, key: tuple[int | str, str], build: Callable[..., Any],
            ) -> _Shape | tuple[tuple[_Part, ...], dict]:
    hit = _PARTS.get((id(model), key))
    if hit is not None and hit[0]() is model:
        return hit[1]
    value = build()
    if len(_PARTS) > 4096:
        _PARTS.clear()
    _PARTS[(id(model), key)] = (weakref.ref(model, lambda _ref, identity=id(model): _forget(identity)), value)
    return value


def model_parts(model: AloModel, alt: int, shield: str = "") -> tuple[tuple[_Part, ...], dict]:
    """(parts, skipped) of a model's meshes for one damage variant, every LOD
    included (each part carries its engine LOD; the scene picks one LOD per
    object and frame). ``shield`` names a raised base shield's sub-mesh,
    drawn with shield_cone although the ALO hides them (shield_meshes)."""
    return _cached(model, (alt, shield), lambda: _model_parts(model, alt, shield))


def model_shape(model: AloModel, shield: str = "") -> _Shape:
    """The model's _Shape: highest LOD and box (cached like model_parts);
    a raised shield's sub-mesh joins the collision box."""
    return _cached(model, ("shape", shield),
                   lambda: _Shape(max_lod(model), model_box(model),
                                  collision_box(model, (shield,) if shield else ())))


def shield_meshes(shield: str) -> tuple:
    """The sub-objects a raised base shield shows. DECOMPILED FUN_140455460
    (BaseShieldBehaviorClass): for the type's Shield_Sub_Mesh (ModelClass
    +0xa8) and the sub-object named "shield_cone" it clears the hidden flag
    (+0x30 bit 0) when the shield is up, and sets the sub-mesh's collision
    flag (bit 7). OBSERVED trace_c_units: both are drawn for
    E_Ground_Base_Shield and R_Ground_Base_Shield_Small."""
    return (shield, SHIELD_CONE) if shield else ()


def _model_parts(model: AloModel, alt: int, shield: str = "") -> tuple[tuple[_Part, ...], dict]:
    parts, skipped = [], {}
    for index in object_meshes(model, alt=alt, shown=shield_meshes(shield)):
        mesh = model.meshes[index]
        bone = model.mesh_transform(index)
        bone_index = model.mesh_bone(index)
        billboard = model.bones[bone_index].billboard if bone_index is not None else 0
        wind = billboard == BILLBOARD_WIND
        lod = engine_lod(mesh.name)
        for number, sub in enumerate(mesh.submeshes):
            stem = Path(sub.shader.replace("\\", "/")).stem.upper()
            shadow = stem in SHADOW_STEMS
            if shadow:
                # Kept as shadow parts; object_draws leaves them out unless asked.
                skipped["shadow"] = skipped.get("shadow", 0) + 1
            elif stem in NOT_DRAWN:
                continue
            kind = KIND_STEMS.get(stem, RIGID)
            if sub.skinned or stem.startswith("RSKIN"):
                kind = SKIN
                if len(sub.skin_map) > MAX_BONES:
                    skipped["bones"] = skipped.get("bones", 0) + 1
                    continue
            centre, radius = _bounds(mesh, sub)
            # A skinned sub-mesh is stored in model space; its palette places it.
            parts.append(_Part(index, number, sub.shader, stem, np.eye(4) if kind == SKIN else bone,
                               wind and kind != SKIN, np.append(centre, 1.), radius,
                               any(p.name == "Color" and p.kind == "float4" for p in sub.params), kind, lod,
                               shadow, billboard == BILLBOARD_SUN and kind != SKIN))
    return tuple(parts), skipped


def object_draws(obj: ObjectInfo, assets: ObjectAssets | None, wind_heading: float = 0., shadows: bool = False,
                 light: tuple[float, float, float] = (0., 0., 1.), lighting: TerrainLighting | None = None,
                 silhouettes: bool = False) -> tuple[list, dict]:
    """(draws, skipped) for one placed object: skipped counts reasons (owner,
    shadow, bones) for status reporting. ``shadows`` adds the shadow-volume
    sub-meshes as draws (``ObjectDraw.shadow``) instead of counting them as
    skipped; ``silhouettes`` adds the Occluded-phase draws of a type with
    Occlusion_Silhouette_Enabled (``ObjectDraw.silhouette``). ``light`` is
    the world sun vector (towards the light) that sun-facing billboards turn
    from. With ``lighting`` (a TerrainLighting) every draw not In_Background
    carries its object's SPH_LIGHT_FILL and SPH_LIGHT_ALL, the frame's plus
    the model's own lights (object_sph, pass52). A company's members are
    spawned by the scene (members.py), not here."""
    otype = assets.types.get(int(obj.type_crc)) if assets is not None else None
    key = model_key(otype)
    model = assets.models.get(key) if key else None
    if model is None:
        return [], {}
    colour = (np.asarray(assets.colour_override, dtype=np.float32) if assets.colour_override is not None
              else colorization(otype, getattr(obj, "owner", None), assets.factions))
    if colour is None:
        return [], {"owner": 1}
    alt = damage_alt(getattr(obj, "health", None), otype.thresholds, otype.alternates)
    parts, skipped = model_parts(model, alt, otype.shield_mesh)
    skipped = dict(skipped)
    if shadows:
        skipped.pop("shadow", None)
    else:
        parts = [part for part in parts if not part.shadow]
    placement = object_matrix(obj.position, obj.rotation, otype.scale)
    out = _part_draws(int(obj.objectid), key, model, otype, parts, placement, colour, wind_heading, light, lighting,
                      anchor=np.asarray(obj.position, dtype=np.float64))
    # A placed unit with Occlusion_Silhouette_Enabled draws its silhouette
    # while occluded (pass52; the scene decides per frame).
    if silhouettes and otype.silhouette:
        out += silhouette_draws(out, silhouette_colour(getattr(obj, "owner", None), assets.factions))
    return out, skipped


def _part_draws(oid: int, key: str, model: AloModel, otype: ObjectType, parts: list[_Part] | tuple[_Part, ...],
                placement: np.ndarray, colour: np.ndarray, wind_heading: float, light: tuple[float, float, float],
                lighting: TerrainLighting | None, *, anchor: np.ndarray | None = None,
                palettes: Callable[..., Any] | None = None) -> list[ObjectDraw]:
    """ObjectDraws of ``parts`` at ``placement``. ``palettes`` (sub-mesh
    skin map -> palette) poses the skinned parts; without it they stand in
    the rest pose."""
    shape = model_shape(model, otype.shield_mesh)
    if shape.box is not None:
        box = object_box(shape.box, placement)
        # DECOMPILED FUN_140126400: the bend reads the object's box centre and
        # height (OBSERVED: the model box's z extent times Scale_Factor).
        bend = np.array((box[0][0], box[0][1], float(otype.scale) * (shape.box[1][2] - shape.box[0][2])))
    else:
        # No bounds: a point box (LOD 0) and no bend.
        box = np.array((placement[3, :3], np.zeros(3)))
        bend = np.array((placement[3, 0], placement[3, 1], 0.))
    select = object_box(shape.collision if shape.collision is not None else UNIT_BOX, placement)
    collider = select if shape.collision is not None else None
    sph = ()
    if lighting is not None and not otype.in_background:
        # Only a model with lights in reach differs from the frame's SH,
        # which the effect's frame constants already carry.
        lights = model_lights(model, placement)
        if lights:
            fill, every = object_sph(lighting, lights)
            sph = (("SPH_LIGHT_FILL", fill), ("SPH_LIGHT_ALL", every))
    palette = None
    out = []
    for part in parts:
        world = part.bone @ placement
        if part.wind:
            world = wind_world(world, wind_heading, otype.scale)
        elif part.sun:
            world = sun_world(world, light, otype.scale)
        scale = float(np.sqrt(world[0, 0] ** 2 + world[0, 1] ** 2 + world[0, 2] ** 2))
        overrides = [("Colorization", colour), *sph]
        if otype.team_colour and part.colour_param and part.stem.startswith("MESHADDITIVE"):
            overrides.append(("Color", colour))
        elif otype.shield_colour is not None and part.colour_param and part.stem == "MESHSHIELD":
            # DECOMPILED FUN_1404551f0: every MeshShield material's float4
            # Color takes Shield_Normal_Color (Shield_Upgraded_Color once
            # upgraded, never in the editor). OBSERVED (0.2, 0.2, 0.8, 1).
            overrides.append(("Color", np.asarray(otype.shield_colour, dtype=np.float32)))
        if part.kind == SKIN:
            if palettes is not None:
                overrides.append(("SKINMATRIXARRAY", palettes(part)))
            else:
                if palette is None:
                    palette = skin_palette(placement)
                overrides.append(("SKINMATRIXARRAY", palette))
        out.append(ObjectDraw(oid, key, part.mesh, part.submesh, part.shader, world,
                              (part.centre @ world)[:3], part.radius * scale, colour, otype.in_background,
                              tuple(overrides), part.kind, part.lod, shape.max_lod, box,
                              bend if part.kind == TREE else None, part.shadow, part.sun, float(otype.lod_bias),
                              select, anchor=anchor, collider=collider))
    return out


def silhouette_colour(owner: int | None, factions: Sequence[Faction]) -> np.ndarray | None:
    """The owner faction's Color at alpha 128/255 as a float32 RGBA (DECOMPILED
    FUN_140215210: FUN_140154890(colour, 0x80)), or None without a faction."""
    owner = 0 if owner is None else int(owner)
    if not 0 <= owner < len(factions):
        return None
    rgb = factions[owner].colour
    return np.array([*(np.float32(v) / np.float32(255) for v in rgb), SILHOUETTE_ALPHA], dtype=np.float32)


def silhouette_draws(draws: list[ObjectDraw], colour: np.ndarray | None) -> list[ObjectDraw]:
    """The Occluded-phase draws of an object's drawn parts (not its shadow
    volumes): each sub-mesh again with its kind's OccludedUnit effect, the
    skin palette kept, Color = ``colour`` (none when it is None)."""
    if colour is None:
        return []
    out = []
    for draw in draws:
        if draw.shadow or draw.silhouette:
            continue
        shader = OCCLUDED_SHADERS["skin" if draw.kind == SKIN else "rigid"]
        overrides = tuple((name, value) for name, value in draw.overrides if name == "SKINMATRIXARRAY")
        out.append(replace(draw, shader=shader, overrides=(("Color", colour),) + overrides, silhouette=True))
    return out


def member_draws(member: MemberInstance, member_type: ObjectType, assets: ObjectAssets, animation=None,
                 wind_heading: float = 0., shadows: bool = False, light: tuple[float, float, float] = (0., 0., 1.),
                 lighting: TerrainLighting | None = None, pose: dict | None = None) -> tuple[list, list]:
    """(draws, silhouette draws) of one spawned company member (members.py):
    its type's land model at the member's position, heading and scale, the
    company owner's team colour, skinned parts and the rigid parts on
    animated bones posed at the member's idle frame (``pose`` from
    idle_pose, computed here from ``animation`` when None; the rest pose
    without an animation), full health."""
    key = model_key(member_type)
    model = assets.models.get(key) if key else None
    if model is None:
        return [], []
    colour = (np.asarray(assets.colour_override, dtype=np.float32) if assets.colour_override is not None
              else colorization(member_type, member.owner, assets.factions))
    if colour is None:
        return [], []
    parts, _skipped = model_parts(model, 0, member_type.shield_mesh)
    if not shadows:
        parts = [part for part in parts if not part.shadow]
    placement = object_matrix(member.position, (0., 0., member.heading), member.scale)
    if pose is None:
        pose = idle_pose(model, animation, member.frame)
    # A rigid part on an animated bone (a held weapon) follows the pose too
    # (OBSERVED trace_land: Tyber's basemesh01 m_world is the posed hand).
    parts = [replace(part, bone=pose[model.mesh_bone(part.mesh)])
             if part.kind != SKIN and model.mesh_bone(part.mesh) in pose else part for part in parts]
    cache = {}

    def palettes(part: _Part) -> np.ndarray:
        sub = model.meshes[part.mesh].submeshes[part.submesh]
        if sub.skin_map not in cache:
            cache[sub.skin_map] = posed_palette(model, placement, pose, sub.skin_map)
        return cache[sub.skin_map]
    draws = _part_draws(member_id(member), key, model, member_type, parts, placement, colour, wind_heading, light,
                        lighting, anchor=np.asarray(member.position, dtype=np.float64), palettes=palettes)
    # A member's silhouette follows its type's Occlusion_Silhouette_Enabled
    # (OBSERVED trace_land, pass54 §4: the troopers' types carry it, the
    # Bothan civilians' does not and they draw none).
    if not getattr(member_type, "silhouette", False):
        return draws, []
    return draws, silhouette_draws(draws, silhouette_colour(member.owner, assets.factions))


# Members are scene objects without a file objectid: their draws carry a
# negative id derived from the company's (never a placed object's, which
# are positive), so the flat arrays, LOD state and hidden set treat them as
# objects of their own.
MEMBER_SLOTS = 1024


def member_id(member) -> int:
    """The negative draw id of a company member (company objectid, index)."""
    return -(int(member.company_objectid) * MEMBER_SLOTS + int(member.index) + 1)


def member_company(oid: int) -> int | None:
    """The company objectid of a member draw id, or None for a placed object."""
    return None if oid >= 0 else (-oid - 1) // MEMBER_SLOTS


def skipped_summary(skipped: dict) -> list:
    """Status lines for the objects and sub-meshes the scene leaves out."""
    text = []
    if skipped.get("bones"):
        text.append(f"{skipped['bones']} skinned sub-meshes not drawn: more than {MAX_BONES} bones")
    if skipped.get("owner"):
        text.append(f"{skipped['owner']} objects not drawn: owner past the faction list (as the editor)")
    return text


# --- skinning, LOD and wind (pass45) -------------------------------------------

def skin_palette(placement: np.ndarray) -> np.ndarray:
    """The SKINMATRIXARRAY palette of a placed skinned object in the rest
    pose, as 24 row-vector 4x4 matrices (384 floats; the device keeps the
    float4x3 part). OBSERVED (every trace, error <= 2e-4): entry 0 identity
    (the exporter reserves it; no vertex uses it), every other entry the
    object placement (inverse rest bone x rest bone x placement)."""
    palette = np.repeat(np.asarray(placement, dtype=np.float32)[None], MAX_BONES, axis=0)
    palette[0] = np.eye(4, dtype=np.float32)
    palette.setflags(write=False)
    return palette.reshape(-1)


def posed_palette(model: AloModel, placement: np.ndarray, pose: dict, skin_map: tuple = ()) -> np.ndarray:
    """The SKINMATRIXARRAY palette of a skinned object at a pose (a company
    member's idle frame, pass45 §4): entry j is inv(rest) x pose x placement
    of skeleton bone ``skin_map[j]`` (the sub-mesh's 0x10006 map; bone j
    without one), entry 0 the identity, and the placement alone where the
    pose has no bone. An empty pose is the rest-pose palette, byte for byte."""
    palette = np.repeat(np.asarray(placement, dtype=np.float64)[None], MAX_BONES, axis=0)
    for j in range(1, MAX_BONES):
        bone = skin_map[j] if j < len(skin_map) else j
        world = pose.get(bone) if pose else None
        if world is None or not 0 <= bone < len(model.bones):
            continue
        palette[j] = np.linalg.inv(model.bone_world(bone)) @ world @ palette[j]
    palette = palette.astype(np.float32)
    palette[0] = np.eye(4, dtype=np.float32)
    palette.setflags(write=False)
    return palette.reshape(-1)


def idle_pose(model: AloModel, animation, frame: int) -> dict:
    """{bone index: model-space 4x4 row-vector world matrix} of the model's
    skeleton at ``frame`` of a kernel ``alamo_anim.Animation`` (clamped to
    the animation, as the kernel does); {} without an animation (the rest
    pose). The kernel samples column-vector 3x4 matrices; they come back
    transposed into the renderer's row-vector form."""
    if animation is None:
        return {}
    from ..kernel import import_kernel_module
    anim = import_kernel_module("alamo_anim")
    skeleton = anim.Skeleton(tuple(anim.Bone(b.name, b.parent, _column_matrix(b.local)) for b in model.bones))
    locals_ = anim.local_pose(skeleton, animation, float(frame))
    return {i: _row_matrix(m) for i, m in enumerate(anim.world_pose(skeleton, locals_))}


def _column_matrix(matrix: np.ndarray) -> tuple[float, ...]:
    """A row-vector 4x4 as the kernel's row-major 3x4 (column-vector) tuple."""
    m = np.asarray(matrix, dtype=np.float64)
    return tuple(float(m[c, r]) for r in range(3) for c in range(4))


def _row_matrix(values: tuple[float, ...]) -> np.ndarray:
    """The kernel's 3x4 column-vector tuple as a row-vector 4x4."""
    m = np.asarray(values, dtype=np.float64).reshape(3, 4)
    out = np.eye(4)
    out[:3, :3] = m[:, :3].T
    out[3, :3] = m[:, 3]
    return out


# DECOMPILED FUN_140455390 / FUN_140455460: the cone a raised base shield
# also shows (PTR 0x140f0f3c0). THEORY: the default Shield_Sub_Mesh is
# "shield" (no shipped base shield sets the tag; OBSERVED its "shield" mesh
# drawn on trace_c_units).
SHIELD_CONE = "shield_cone"
DEFAULT_SHIELD_SUB_MESH = "shield"

# A model without collision meshes keeps a unit box at its origin as its
# collision box (DECOMPILED FUN_1400c3350: centre 0, extents 2 x 0.5).
UNIT_BOX = (np.full(3, -1.), np.full(3, 1.))


def model_lights(model: AloModel, placement: np.ndarray) -> list:
    """(colour, direction) world-space SH lights a placed model's own light
    objects add to its draws (DECOMPILED pass52: FUN_1400c12b0 copies the
    frame's light context once the model has a light and FUN_140110500 adds
    each light to it with FUN_140179a20, the same projection as the sun and
    fills; OBSERVED trace_c_units, the T2B's m_sphFill to 2e-7).

    For each light, d = light position - object origin and r = |d|: no light
    beyond the attenuation end; otherwise the colour x intensity x
    min((end - r) / (end - start), 1). An omni light shines along d / r, a
    directional or spot light along its bone's z axis (normalized for a spot);
    a spot also scales by clamp((d/r . z - cos(falloff/2)) /
    (cos(hotspot/2) - cos(falloff/2)), 0, 1) (loader FUN_140110900)."""
    lights = getattr(model, "lights", ())
    if not lights:
        return []
    placement = np.asarray(placement, dtype=np.float64)
    origin = placement[3, :3]
    out = []
    for light in lights:
        world = model.light_transform(light) @ placement
        d = world[3, :3] - origin
        r = float(np.linalg.norm(d))
        if not r <= light.far:
            continue
        span = light.far - light.near
        attenuation = min((light.far - r) / span, 1.) if span > 0 else 1.
        colour = np.asarray(light.colour, dtype=np.float64) * light.intensity * attenuation
        if light.kind == LIGHT_OMNI:
            if r <= 0:
                continue
            direction = d / r
        elif light.kind in (LIGHT_DIRECTIONAL, LIGHT_SPOT):
            direction = world[2, :3].copy()
            if light.kind == LIGHT_SPOT:
                norm = float(np.linalg.norm(direction))
                direction = direction / norm if norm > 0 else direction
                outer, inner = math.cos(light.falloff * .5), math.cos(light.hotspot * .5)
                along = float(np.dot(d / r, direction)) if r > 0 else 0.
                scale = (along - outer) / (inner - outer) if inner != outer else 0.
                colour = colour * min(max(scale, 0.), 1.)
        else:
            continue
        out.append((colour, direction))
    return out


def object_sph(lighting: TerrainLighting,
               lights: list[tuple[np.ndarray, np.ndarray]] | tuple = ()) -> tuple[np.ndarray, np.ndarray]:
    """(SPH_LIGHT_FILL, SPH_LIGHT_ALL) of one object: the frame's fills and
    ambient (plus the sun for ALL) with the object's own lights added."""
    from .terrain_lighting import sph_matrices
    if not lights:
        return (np.asarray(lighting.constants["m_sphFill"], dtype=np.float32),
                np.asarray(lighting.constants["m_sphAll"], dtype=np.float32))
    fills = [(np.asarray(c, dtype=np.float64), np.asarray(d, dtype=np.float64)) for c, d in lighting.fills]
    sun_colour, intensity, direction = lighting.sun
    sun = (np.asarray(sun_colour, dtype=np.float64) * np.float32(intensity), np.asarray(direction, dtype=np.float64))
    lights = list(lights)
    return (sph_matrices(fills + lights, lighting.ambient), sph_matrices(fills + [sun] + lights, lighting.ambient))


def object_box(box: tuple[np.ndarray, np.ndarray], placement: np.ndarray) -> np.ndarray:
    """(centre, half extents) of a model box placed in the world: the centre
    transformed and the extents through |M| (DECOMPILED FUN_1400e5a50)."""
    low, high = (np.asarray(b, dtype=np.float64) for b in box)
    m = np.asarray(placement, dtype=np.float64)
    centre = np.append((low + high) / 2, 1.) @ m
    extents = (high - low) / 2 @ np.abs(m[:3, :3])
    return np.array((centre[:3], extents))


# DAT_140bdbf40 (DECOMPILED FUN_1400c12b0 / FUN_1400c3160).
LOD_SCALE = 10.995574
# The model's LOD bias (+0x1a0) multiplies the clamped factor and the product
# is capped at 1 (DECOMPILED FUN_1400c3a80; DAT_140f09400 is 1). It is the
# type's LOD_Bias, 4 when the type has none (OBSERVED pass52 by reading the
# running editor's models: 4 for trees, T2B and MPTL, 0.5 for the AT-AT, 1
# for the SPMAT, 5 for the Stormtrooper, as their XML). pass45's "4 x the
# NDC distance" was this default bias.
DEFAULT_LOD_BIAS = 4.


# DAT_140bd3adc (DECOMPILED FUN_1400c3a80): the model keeps its LOD until
# the factor moves this far from the factor it was last chosen at (+0x1a4;
# the constructors FUN_1400c04e0 / FUN_1400c0790 start it at -1, so the
# first frame always chooses).
LOD_HYSTERESIS = 0.1


def lod_factors(boxes: np.ndarray, view: np.ndarray, projection: np.ndarray,
                biases: float | np.ndarray | tuple[float, float] = DEFAULT_LOD_BIAS) -> np.ndarray:
    """The engine's dynamic-LOD factor in [0, 1] per object box ((n, 2, 3)
    centres and half extents): the largest squared screen distance between
    the box centre and the centre moved by one world-axis extent, scaled
    (DECOMPILED FUN_1400c3160). FUN_1400c4600 divides each point by its own
    w with no test, so a point behind the eye projects through the mirror
    image like any other; an infinite distance clamps to 1 and NaN to 0
    (the engine's `0 <= f` test fails for NaN). The clamped factor is then
    multiplied by the model's LOD bias and capped at 1 (``biases``: one per
    box or a scalar; DEFAULT_LOD_BIAS when the type has no LOD_Bias)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 2, 3)
    n = len(boxes)
    if not n:
        return np.zeros(0)
    vp = np.asarray(view, dtype=np.float64) @ np.asarray(projection, dtype=np.float64)
    points = np.repeat(boxes[:, :1], 4, axis=1)
    for axis in range(3):
        points[:, axis + 1, axis] += boxes[:, 1, axis]
    clip = np.concatenate((points, np.ones((n, 4, 1))), axis=2) @ vp
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ndc = clip[..., :2] / clip[..., 3:4]
        distance = np.max(np.sum((ndc[:, 1:] - ndc[:, :1]) ** 2, axis=2), axis=1)
        factor = distance * LOD_SCALE
    factor = np.clip(np.nan_to_num(factor, nan=0., posinf=1., neginf=0.), 0., 1.)
    return np.minimum(factor * np.asarray(biases, dtype=np.float64), 1.)


def chosen_lods(factors: list[float] | np.ndarray, max_lods: list[int] | np.ndarray) -> np.ndarray:
    """DECOMPILED FUN_1400c3a80: clamp(int((maxLod + 1) * f), 0, maxLod),
    with f the factor times the model's LOD bias (1; OBSERVED, LOD_Bias does
    not apply to placed objects) capped at 1."""
    max_lods = np.asarray(max_lods, dtype=np.int64)
    return np.clip(((max_lods + 1) * np.asarray(factors, dtype=np.float64)).astype(np.int64), 0, max_lods)


def hysteresis_lods(factors: list[float] | np.ndarray, max_lods: list[int] | np.ndarray,
                    last_factors: list[float] | np.ndarray,
                    last_lods: list[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lods, factors kept) with the engine's hysteresis (DECOMPILED
    FUN_1400c3a80): an object re-chooses only when its factor differs from
    the one it last chose at by LOD_HYSTERESIS or more; otherwise it keeps
    its LOD and that factor. Use -1 as the last factor of a new object."""
    factors = np.asarray(factors, dtype=np.float64)
    last_factors = np.asarray(last_factors, dtype=np.float64)
    redo = np.abs(factors - last_factors) >= LOD_HYSTERESIS
    # A kept LOD never exceeds the model's highest (a reloaded model may have fewer).
    kept = np.minimum(np.asarray(last_lods, dtype=np.int64), np.asarray(max_lods, dtype=np.int64))
    lods = np.where(redo, chosen_lods(factors, max_lods), kept)
    return lods, np.where(redo, factors, last_factors)


def lod_range(factor: float, max_lod: int) -> tuple[int, int]:
    """(lowest, highest) LOD the engine can show at this factor: any LOD
    chosen at a factor within LOD_HYSTERESIS of it (FUN_1400c3a80)."""
    low = chosen_lods([max(0., factor - LOD_HYSTERESIS)], [max_lod])[0]
    high = chosen_lods([min(1., factor + LOD_HYSTERESIS)], [max_lod])[0]
    return int(low), int(high)


# alScene (DECOMPILED FUN_140122400): the bend period +0x1b8 and the wind
# wavelength +0x1bc; the scene clock wraps at DAT_140bdfd90 (FUN_140122e20).
BEND_PERIOD, WIND_WAVELENGTH, CLOCK_WRAP = 3.0, 1000.0, 28800.0


def scene_time(seconds: float) -> float:
    """The editor's scene clock for elapsed seconds (wraps at 28800 s).
    Deviation: the engine also caps each frame's step at 1 s."""
    return float(seconds) % CLOCK_WRAP


def wind_vector(speed: float, heading: float) -> np.ndarray:
    """OBSERVED (pass45): the scene wind is wind_speed * (cos h, sin h, 0)."""
    a = math.radians(float(heading))
    return np.array((math.cos(a), math.sin(a), 0.)) * float(speed)


def wind_grass_params(wind: np.ndarray | tuple[int, int, int]) -> np.ndarray:
    """WIND_GRASS_PARAMS (DECOMPILED FUN_140126530): the wind direction and
    speed, (0, 0, 0, 0) without wind."""
    wind = np.asarray(wind, dtype=np.float64)
    speed = float(np.linalg.norm(wind))
    direction = wind / speed if speed > 0 else np.zeros(3)
    return np.array((*direction, speed), dtype=np.float32)


def wind_bend(sites: list[tuple[float, float, float]] | np.ndarray, seconds: float, wind: np.ndarray) -> np.ndarray:
    """WIND_BEND_VECTOR per tree (DECOMPILED FUN_140126400 / FUN_140122770,
    OBSERVED to 4 decimals): xyz = 0.5 (sin(2 pi t / 3 + 2 pi sin(2 pi cx /
    1000) sin(2 pi cy / 1000)) + 1) * wind and w = 1 / h^2, for sites (n, 3)
    of (cx, cy, h). Deviation: h = 0 gives w = 0 (no bend) where the engine
    divides by zero."""
    sites = np.asarray(sites, dtype=np.float64).reshape(-1, 3)
    tau = 2 * math.pi
    phase = (tau * float(seconds) / BEND_PERIOD
             + tau * np.sin(tau * sites[:, 0] / WIND_WAVELENGTH) * np.sin(tau * sites[:, 1] / WIND_WAVELENGTH))
    amount = 0.5 * (np.sin(phase) + 1.)
    h2 = sites[:, 2] ** 2
    w = np.divide(1., h2, out=np.zeros_like(h2), where=h2 > 0)
    out = np.empty((len(sites), 4))
    out[:, :3] = amount[:, None] * np.asarray(wind, dtype=np.float64)[None]
    out[:, 3] = w
    return out.astype(np.float32)


# --- constants ----------------------------------------------------------------

def frame_constants(view: np.ndarray, projection: np.ndarray, eye: np.ndarray, lighting: TerrainLighting,
                    fow: tuple[np.ndarray, np.ndarray] | None = None, background: bool = False,
                    wind: np.ndarray | None = None, shadow: bool = False) -> dict[str, np.ndarray]:
    """Semantic -> value shared by every object draw in a frame.

    OBSERVED (Naboo): the sph, light and fog constants equal the terrain's;
    m_lightScale is 1; Batch* effects read the FOW planes and fade values.
    OBSERVED (trace_space): In_Background objects light with the sky's
    background context: m_sphAll from the sun alone, m_sphFill the ambient.
    """
    from .sky import sky_sph
    from .terrain_lighting import sph_matrices
    view = np.asarray(view, dtype=np.float32)
    projection = np.asarray(projection, dtype=np.float32)
    c = lighting.constants
    out = {"VIEW": view, "PROJECTION": projection, "VIEWPROJECTION": view @ projection,
           "VIEWINVERSE": np.linalg.inv(view.astype(np.float64)).astype(np.float32),
           "EYE_POSITION": np.array((*eye, 1), dtype=np.float32),
           "LIGHT_SCALE": np.ones(4, dtype=np.float32),
           "SPH_LIGHT_ALL": np.asarray(sky_sph(lighting, "background") if background else c["m_sphAll"],
                                       dtype=np.float32),
           "SPH_LIGHT_FILL": np.asarray(sph_matrices([], lighting.ambient) if background else c["m_sphFill"],
                                        dtype=np.float32),
           "DISTANCE_FADE_VALS": DISTANCE_FADE}
    for semantic, name in (("DIR_LIGHT_VEC_0", "m_light0Vector"), ("DIR_LIGHT_DIFFUSE_0", "m_light0Diffuse"),
                           ("DIR_LIGHT_SPECULAR_0", "m_light0Specular"), ("FOG_VALS", "m_fogVals")):
        if name in c:
            out[semantic] = np.asarray(c[name], dtype=np.float32)
    if fow is not None:
        out["FOW_TEX_U"], out["FOW_TEX_V"] = (np.asarray(v, dtype=np.float32) for v in fow)
    if wind is not None:
        out["WIND_GRASS_PARAMS"] = wind_grass_params(wind)
    if shadow:
        out["SHADOW_EXTRUSION_DISTANCE"] = np.array((SHADOW_EXTRUSION, 0, 0, 0), dtype=np.float32)
    return out


def shadow_projection(projection: np.ndarray) -> np.ndarray:
    """The shadow phase's projection: P[3][2] + SHADOW_DEPTH_BIAS (pass46)."""
    out = np.array(projection, dtype=np.float64)
    out[3, 2] += SHADOW_DEPTH_BIAS
    return out


def shadow_extrusions(draws: list) -> np.ndarray:
    """World-space extrusion length per shadow draw: a rigid volume extrudes
    SHADOW_EXTRUSION in object space (scaled by its world matrix), a skinned
    one SHADOW_EXTRUSION in world space (RSkinShadowVolume.fx)."""
    return np.array([SHADOW_EXTRUSION if d.kind == SKIN else
                     SHADOW_EXTRUSION * float(np.linalg.norm(np.asarray(d.world)[0, :3])) for d in draws],
                    dtype=np.float64)


def shadow_bounds(centres: np.ndarray, radii: np.ndarray, extrusions: np.ndarray,
                  lighting) -> tuple[np.ndarray, np.ndarray]:
    """Spheres that hold each volume: its bounds swept along the extrusion
    (away from the light by ``extrusions``). A TED-Edit cull: OBSERVED on
    Naboo, every volume the editor draws whose extruded geometry is in view
    passes this test (pass46 section 5)."""
    light = np.asarray(lighting.constants["m_light0Vector"], dtype=np.float64)[:3]
    norm = np.linalg.norm(light)
    light = light / norm if norm > 0 else light
    half = np.asarray(extrusions, dtype=np.float64) / 2
    return (np.asarray(centres, dtype=np.float64) - half[:, None] * light,
            np.asarray(radii, dtype=np.float64) + half)


def draw_constants(world: np.ndarray, view: np.ndarray, projection: np.ndarray,
                   eye: np.ndarray | tuple[float, float, float], lighting,
                   overrides: tuple = ()) -> dict[str, np.ndarray]:
    """Semantic (or name) -> value that depends on the object's world matrix.

    OBSERVED (Naboo, error <= 2.4e-7): m_light0ObjVector is the world light
    direction through the inverse world rotation, normalized; m_eyePosObj is
    the eye through the inverse world matrix.
    """
    world = np.asarray(world, dtype=np.float64)
    inverse = np.linalg.inv(world)
    view = np.asarray(view, dtype=np.float64)
    world_view = world @ view
    light = np.asarray(lighting.constants["m_light0Vector"], dtype=np.float64)[:3]
    obj_light = light @ np.linalg.inv(world[:3, :3])
    norm = np.linalg.norm(obj_light)
    obj_light = obj_light / norm if norm > 0 else obj_light
    eye_obj = np.append(np.asarray(eye, dtype=np.float64), 1.) @ inverse
    out = {"WORLD": world, "WORLDINVERSE": inverse, "WORLDVIEW": world_view,
           "WORLDVIEWPROJECTION": world_view @ np.asarray(projection, dtype=np.float64),
           "WORLDVIEWINVERSE": np.linalg.inv(world_view),
           "EYE_OBJ_POSITION": np.array((*eye_obj[:3], 1.)),
           "DIR_LIGHT_OBJ_VEC_0": np.array((*obj_light, 0.))}
    for name, value in overrides:
        out[name] = np.asarray(value, dtype=np.float64)
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def draw_centres(draws: list) -> np.ndarray:
    """(n, 3) world bounds centres of draws."""
    return np.array([d.centre for d in draws], dtype=np.float64).reshape(-1, 3)


DRAW_KEYS = (("WORLD", 16), ("WORLDINVERSE", 16), ("WORLDVIEW", 16), ("WORLDVIEWPROJECTION", 16),
             ("WORLDVIEWINVERSE", 16), ("EYE_OBJ_POSITION", 4), ("DIR_LIGHT_OBJ_VEC_0", 4))


def draw_constant_rows(worlds: list[np.ndarray] | np.ndarray, view: np.ndarray, projection: np.ndarray, eye: np.ndarray,
                       lighting: TerrainLighting) -> np.ndarray:
    """``draw_constants`` for n world matrices at once, without overrides:
    an (n, 88) float32 array laid out as DRAW_KEYS."""
    worlds = np.asarray(worlds, dtype=np.float64).reshape(-1, 4, 4)
    n = len(worlds)
    inverse = np.linalg.inv(worlds)
    world_view = worlds @ np.asarray(view, dtype=np.float64)
    wvp = world_view @ np.asarray(projection, dtype=np.float64)
    light = np.asarray(lighting.constants["m_light0Vector"], dtype=np.float64)[:3]
    # The inverse of an affine matrix's 3x3 block is the inverse's 3x3 block.
    obj_light = np.einsum("j,njk->nk", light, inverse[:, :3, :3])
    norms = np.linalg.norm(obj_light, axis=1, keepdims=True)
    obj_light = np.divide(obj_light, norms, out=obj_light.copy(), where=norms > 0)
    eye_obj = np.einsum("j,njk->nk", np.append(np.asarray(eye, dtype=np.float64), 1.), inverse)
    eye_obj[:, 3] = 1.
    columns = (worlds.reshape(n, 16), inverse.reshape(n, 16), world_view.reshape(n, 16), wvp.reshape(n, 16),
               np.linalg.inv(world_view).reshape(n, 16), eye_obj, np.hstack((obj_light, np.zeros((n, 1)))))
    return np.hstack(columns).astype(np.float32)


def visible(draws: list | None, view: np.ndarray, projection: np.ndarray, margin: float = 1.,
            centres: np.ndarray | None = None, radii: np.ndarray | None = None) -> np.ndarray:
    """Bounding-sphere frustum test (a TED-Edit cull; the editor culls too,
    OBSERVED: off-screen objects have no draws). ``centres`` (n, 3) and
    ``radii`` (n,) may be passed precomputed for the draws."""
    if centres is None:
        if not draws:
            return np.zeros(0, dtype=bool)
        centres = draw_centres(draws)
        radii = np.array([d.radius for d in draws], dtype=np.float64)
    if not len(centres):
        return np.zeros(0, dtype=bool)
    vp = np.asarray(view, dtype=np.float64) @ np.asarray(projection, dtype=np.float64)
    centres = np.hstack((np.asarray(centres, dtype=np.float64), np.ones((len(centres), 1))))
    radii = np.asarray(radii, dtype=np.float64) * margin
    # Planes of the row-vector clip matrix: left, right, bottom, top, near, far.
    cols = vp.T
    planes = np.array((cols[3] + cols[0], cols[3] - cols[0], cols[3] + cols[1], cols[3] - cols[1],
                       cols[2], cols[3] - cols[2]))
    norms = np.linalg.norm(planes[:, :3], axis=1)
    distance = centres @ planes.T / np.where(norms > 0, norms, 1)
    return np.all(distance >= -radii[:, None], axis=1)


def back_to_front(draws: list, eye: np.ndarray, centres=None) -> list:
    """Transparent order: farthest bounds centre first (OBSERVED pass45: the
    editor sorts by the eye distance to the world sub-mesh bounds centre; no
    inversion on any trace). Stable for ties."""
    centres = draw_centres(draws) if centres is None else np.asarray(centres, dtype=np.float64)
    if not len(centres):
        return []
    distance = np.linalg.norm(centres - np.asarray(eye, dtype=np.float64), axis=1)
    return np.argsort(-distance, kind="stable").tolist()


def type_light_counts(cache: ObjectAssetCache, kind: str, crcs: tuple[int, ...]) -> tuple[dict, int]:
    """({crc: ALO light count}, missing): the light counts of the types whose
    type and model are loaded in ``cache`` (a type without a model has none);
    the other CRCs are missing. Never waits: while a load holds the cache's
    lock every CRC is missing (the budget readout shows "+" or "?")."""
    crcs = tuple(crcs)
    if not cache._lock.acquire(blocking=False):
        return {}, len(crcs)
    try:
        counts, missing = {}, 0
        for crc in crcs:
            key = (kind, crc)
            otype = cache.types.get(key)
            if otype is None:
                missing += 1
                continue
            if not otype.model:
                counts[crc] = 0
                continue
            model = cache.models.get(_model_file(otype.model))
            if model is None:
                missing += 1
                continue
            counts[crc] = len(model.lights)
        return counts, missing
    finally:
        cache._lock.release()
