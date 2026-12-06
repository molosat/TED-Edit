"""Sky domes: type resolution, placement, cameras and constants (pass43).

Pure numpy, no Qt and no device, so the view and render_capture share one recipe.

- Names: the current environment's minis 0x19/0x1A (env.skydome_primary and
  env.skydome_secondary), looked up in the map kind's Primary/Secondary
  skydome category; a name the category lacks is dropped (DECOMPILED
  FUN_1401e99c0 clears it).
- Placement (DECOMPILED FUN_1401e99c0 / FUN_1401f2020 / FUN_140218420,
  OBSERVED in every trace): a land dome sits at the terrain box's half
  extents, a space dome at the origin, plus the type's Layer_Z_Adjust;
  rotation Rz(z) Rx(tilt) Rz(90) from env minis 0x1D..0x20 (degrees); the
  type's Scale_Factor; each mesh is placed by its bone: world = bone @ object.
- Billboard bones (the sun) face the eye from eye + |bone| * sun (OBSERVED).
- The water's sky cube draws the domes at the origin with the bone transform
  only (DECOMPILED FUN_1401e9d90, identity object transform DAT_140bcf640).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

import numpy as np

from ..alo import AloError, engine_vertices, parse_alo, static_meshes
from ..terrain import CELL_SIZE
from .terrain_lighting import _read, current_environment, sph_matrices

if TYPE_CHECKING:
    from ..document import MapDocument
    from .terrain_lighting import TerrainLighting

PRIMARY, SECONDARY = 0, 1
CATEGORIES = {("land", PRIMARY): "LandPrimarySkydome", ("land", SECONDARY): "LandSecondarySkydome",
              ("space", PRIMARY): "SpacePrimarySkydome", ("space", SECONDARY): "SpaceSecondarySkydome"}
MODEL_TAGS = {"land": "LAND_MODEL_NAME", "space": "SPACE_MODEL_NAME"}
SKY_ASSETS_KEY = ("sky", "assets")

# Shader stem -> engine render phase (the effects' _ALAMO_RENDER_PHASE, from
# source: Skydome, MeshGloss, MeshSolidColor Opaque; MeshAdditive*, MeshAlpha*,
# Nebula Transparent). Opaque sky meshes draw after the prims, Transparent ones
# after the water (OBSERVED: Naboo #239 / #606, Bothawui #653 / water / #1422).
_TRANSPARENT_PREFIXES = ("MESHADDITIVE", "MESHALPHA", "NEBULA", "RSKINADDITIVE", "RSKINALPHA")

# OBSERVED (all water traces): the six 128x128 sky-cube faces, D3D face order
# +X, -X, +Y, -Y, +Z, -Z, each a view at the origin and a 90-degree projection
# with near 10, far 10000.
_FACE_ROWS = (((0, 0, -1), (0, 1, 0), (-1, 0, 0)), ((0, 0, 1), (0, 1, 0), (1, 0, 0)),
              ((1, 0, 0), (0, 0, -1), (0, -1, 0)), ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
              ((1, 0, 0), (0, 1, 0), (0, 0, -1)), ((-1, 0, 0), (0, 1, 0), (0, 0, 1)))
CUBE_NEAR, CUBE_FAR = 10., 10000.
# DECOMPILED FUN_140123c90 / FUN_140123a30: the cube's light context copies
# the environment's fill SH and sun colour but not the sun intensity (+0x1c),
# which keeps the context default 0.5 (OBSERVED in all four cube traces).
CUBE_SUN_INTENSITY = .5


def cube_views() -> tuple[np.ndarray, ...]:
    views = []
    for rows in _FACE_ROWS:
        v = np.eye(4, dtype=np.float32)
        v[:3, :3] = np.asarray(rows, dtype=np.float32)
        views.append(v)
    return tuple(views)


def cube_projection() -> np.ndarray:
    a, b = CUBE_FAR / (CUBE_NEAR - CUBE_FAR), CUBE_NEAR * CUBE_FAR / (CUBE_NEAR - CUBE_FAR)
    return np.array(((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, a, -1), (0, 0, b, 0)), dtype=np.float32)


# --- requests and types ----------------------------------------------------

@dataclass(frozen=True)
class SkyRequest:
    """What the background loader resolves: the map kind and both dome names."""
    kind: str
    names: tuple


@dataclass(frozen=True)
class SkySettings:
    kind: str
    env: int
    names: tuple
    angles: tuple          # ((tilt, z) primary, (tilt, z) secondary), degrees
    clear: tuple | None    # main-frame clear colour (r, g, b) in 0..1

    @property
    def request(self) -> SkyRequest:
        return SkyRequest(self.kind, self.names)


@dataclass(frozen=True)
class DomeType:
    slot: int
    category: str
    name: str
    model: str
    scale: float = 1.
    layer_z: float = 0.
    in_background: bool = False
    sort_order: int = 0


@dataclass(frozen=True, eq=False)
class SkyAssets:
    """Parsed dome types, ALOs and raw texture bytes from the background loader."""
    request: SkyRequest
    types: tuple            # per slot: DomeType or None
    models: dict            # model file name (upper case) -> AloModel
    textures: dict          # texture name (lower case) -> bytes
    failures: tuple = ()


def document_kind(document: MapDocument) -> str:
    return "space" if getattr(document, "kind", "land") == "space" else "land"


def _name(document: MapDocument, field: str, env: int) -> str:
    value = _read(document, field, {"env": env}, None)
    return value.strip() if isinstance(value, str) else ""


def sky_settings(document, env: int | None = None) -> SkySettings | None:
    """Dome names, angles and the clear colour, or None without a document.

    Pass the current environment when it is known: reading it is not free.
    """
    if document is None or not hasattr(document, "preview_bytes"):
        return None
    if env is None:
        env = current_environment(document)
    kind = document_kind(document)
    names = (_name(document, "env.skydome_primary", env), _name(document, "env.skydome_secondary", env))
    def f(field: str) -> float:
        return float(_read(document, "env." + field, {"env": env}, 0.) or 0.)
    angles = ((f("dome1_tilt"), f("dome1_z")), (f("dome2_tilt"), f("dome2_z")))
    if kind == "land":
        # DECOMPILED FUN_1401e7a90: the land frame clears to FUN_1401c06e0(env)
        # = environment +0x104, the water sky colour (OBSERVED 0xFFB3BAD9 Naboo,
        # 0xFF8C88B3 Bothawui, black lava, white ice).
        sky = _read(document, "env.water_sky_color", {"env": env}, None)
        clear = tuple(map(float, sky)) if sky is not None else None
    else:
        # OBSERVED: the editor's space frame keeps the previous map's clear
        # colour (black after lava, 0xFFB3BAD9 after Naboo). The game's intent
        # is a black void behind the opaque star sphere; TED-Edit clears black.
        clear = (0., 0., 0.)
    return SkySettings(kind, int(env), names, angles, clear)


def _xml_root(data: bytes):
    try:
        from ..kernel import import_kernel_module
        parser = import_kernel_module("xml_tolerant")
        root, _warnings = parser.parse_bytes(data)
        return root
    except Exception:
        text = data.decode("utf-8", errors="ignore")
        return ET.fromstring(text)


def _children(node):
    children = getattr(node, "children", None)    # the tolerant reader's nodes
    return list(children) if children is not None else list(node)


def _text(node) -> str:
    return (getattr(node, "text", "") or "").strip()


def _bool(text: str) -> bool:
    return text.strip().lower() in ("yes", "true", "1")


def _float(text: str | None, default: float) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def _xml_name(node) -> str | None:
    return next((value for key, value in node.attrib.items() if key.casefold() == "name"), None)


def _dome_type(node, category: str, slot: int, model_tag: str) -> DomeType:
    fields = {c.tag.upper(): _text(c) for c in _children(node)}
    return DomeType(slot, category, _xml_name(node), fields.get(model_tag, ""),
                    _float(fields.get("SCALE_FACTOR"), 1.), _float(fields.get("LAYER_Z_ADJUST"), 0.),
                    _bool(fields.get("IN_BACKGROUND", "")), int(_float(fields.get("SORT_ORDER_ADJUST"), 0)))


def parse_dome_types(data: bytes, category: str, slot: int, model_tag: str) -> dict[str, DomeType]:
    """Name (casefold) -> DomeType for every ``category`` entry of one XML file."""
    out = {}
    for child in _children(_xml_root(data)):
        if child.tag.casefold() == category.casefold() and _xml_name(child):
            out.setdefault(_xml_name(child).casefold(), _dome_type(child, category, slot, model_tag))
    return out


def _dome_from(element, kind: str, slot: int) -> DomeType | None:
    category = CATEGORIES[kind, slot]
    if element is None or element.tag.casefold() != category.casefold():
        return None
    return _dome_type(element, category, slot, MODEL_TAGS[kind])


def find_dome_types(gamedata, kind: str, names: list[str] | tuple[str, str]) -> tuple[DomeType | None, DomeType | None]:
    """The dome type the engine makes for each slot's name (None for an
    empty name or when there is none), in one pass over the registry.

    The editor looks the name up in the GameObject type manager's name map
    (DECOMPILED FUN_1401e99c0 -> FUN_1402791f0: upper-cased CRC into the map
    at DAT_141018ed0), and the skydome lists are registered GameObject files
    (GAMEOBJECTFILES.XML in every shipped game and Workshop mod here), so
    the dome is the name's first registration: the shared parse's winner
    (definitions.winners, which reads the registered files only up to the
    last of them when that parse is not finished). TED-Edit keeps its
    category check: a winner of another category is no dome (pass43
    section 2).
    """
    from ..definitions import winners
    found = winners(gamedata, [name for name in names if name])
    return tuple(_dome_from(found[name.upper()], kind, slot) if name else None
                 for slot, name in enumerate(names))


def find_dome_type(gamedata, kind: str, slot: int, name: str) -> DomeType | None:
    """The dome type the engine makes for one name in ``slot``, or None."""
    names = ["", ""]
    names[slot] = name
    return find_dome_types(gamedata, kind, names)[slot]


def load_sky_assets(gamedata, request: SkyRequest | None) -> SkyAssets:
    """Resolve the request's dome types, ALOs and textures (background thread)."""
    from ..gamedata import texture_path
    types, models, textures, failures = [None, None], {}, {}, []
    if request is None:
        return SkyAssets(request, tuple(types), models, textures, ())
    try:
        domes = find_dome_types(gamedata, request.kind, request.names)
    except Exception as exc:
        failures.extend(f"Sky dome {name}: XML unreadable ({exc})" for name in request.names if name)
        return SkyAssets(request, tuple(types), models, textures, tuple(failures))
    for slot, name in enumerate(request.names):
        if not name:
            continue
        dome = domes[slot]
        if dome is None:
            failures.append(f"Sky dome {name} is not a {CATEGORIES[request.kind, slot]}; not drawn")
            continue
        types[slot] = dome
        key = dome.model.upper()
        if not dome.model or key in models:
            continue
        try:
            models[key] = model = parse_alo(gamedata.read("DATA/ART/MODELS/" + Path(dome.model).name))
        except (OSError, AloError, ValueError) as exc:
            failures.append(f"Sky dome {name}: model {dome.model} unavailable ({exc})")
            continue
        for index in static_meshes(model):
            for sub in model.meshes[index].submeshes:
                for texture in sub.textures.values():
                    if not texture or texture.lower() in textures:
                        continue
                    try:
                        path = texture_path(gamedata, texture)
                        if path is None:
                            raise FileNotFoundError(texture)
                        textures[texture.lower()] = gamedata.read(path)
                    except Exception as exc:
                        failures.append(f"Sky texture {texture}: {exc}")
    return SkyAssets(request, tuple(types), models, textures, tuple(failures))


# --- items -----------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class SkyItem:
    """One dome sub-mesh draw."""
    slot: int
    dome: DomeType
    mesh: int
    submesh: int
    shader: str
    params: tuple
    fvf: int
    vertices: np.ndarray
    indices: np.ndarray
    bone: np.ndarray          # bone world (4x4, row-vector), identity when unattached
    billboard: bool
    distance: float           # billboards: |bone translation|

    @property
    def transparent(self) -> bool:
        return Path(self.shader).stem.upper().startswith(_TRANSPARENT_PREFIXES)

    @property
    def in_background(self) -> bool:
        return self.dome.in_background

    @property
    def primitive_count(self) -> int:
        return len(self.indices) // 3


def sky_items(assets: SkyAssets | None) -> tuple[list[SkyItem], list]:
    """Every drawable sub-mesh, primary dome first, in model order; plus failures."""
    items, failures = [], []
    if assets is None:
        return items, failures
    for dome in assets.types:
        if dome is None:
            continue
        model = assets.models.get(dome.model.upper())
        if model is None:
            continue
        for index in static_meshes(model):
            mesh = model.meshes[index]
            bone_index = model.mesh_bone(index)
            bone = model.mesh_transform(index)
            billboard = bone_index is not None and model.bones[bone_index].billboard != 0
            for number, sub in enumerate(mesh.submeshes):
                try:
                    fvf, vertices = engine_vertices(sub)
                except AloError as exc:
                    failures.append(f"Sky dome {dome.name} mesh {mesh.name}: {exc}")
                    continue
                items.append(SkyItem(dome.slot, dome, index, number, sub.shader, sub.params, fvf,
                                     vertices, sub.indices, bone, billboard,
                                     float(np.linalg.norm(bone[3, :3]))))
    return items, failures


# --- placement -------------------------------------------------------------

def dome_position(kind: str, heights: np.ndarray | None, layer_z: float = 0.) -> np.ndarray:
    """DECOMPILED FUN_1401e99c0: half the terrain box, (cols, rows) * cell and
    the height range including 0, in float32; the origin on space maps
    (FUN_1402b27d0). FUN_1401f2020 adds the type's Layer_Z_Adjust to z."""
    f = np.float32
    if kind != "land" or heights is None or not np.size(heights):
        return np.array((0., 0., layer_z), dtype=np.float32)
    rows, cols = heights.shape
    low = min(f(0), f(np.min(heights)))
    high = max(f(0), f(np.max(heights)))
    return np.array((f(cols) * f(CELL_SIZE) / f(2), f(rows) * f(CELL_SIZE) / f(2),
                     (high - low) / f(2) + f(layer_z)), dtype=np.float32)


def _rz(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(((math.cos(a), -math.sin(a), 0), (math.sin(a), math.cos(a), 0), (0, 0, 1)))


def _rx(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(((1, 0, 0), (0, math.cos(a), -math.sin(a)), (0, math.sin(a), math.cos(a))))


def dome_object(position: np.ndarray | tuple[float, float, float], tilt: float = 0., z: float = 0.,
                scale: float = 1.) -> np.ndarray:
    """DECOMPILED FUN_140218420: column-vector Rz(z) Ry(0) Rx(tilt) Rz(90), with
    the degree fields as stored (OBSERVED: ice dome1_z 128 -> 218 degrees);
    returned as a D3D row-vector matrix with the type's uniform scale."""
    rotation = _rz(z) @ _rx(tilt) @ _rz(90.)
    m = np.eye(4)
    m[:3, :3] = rotation.T * float(scale)
    m[3, :3] = position
    return m


def billboard_world(eye: np.ndarray, sun: np.ndarray | tuple[int, int, int], view: np.ndarray, distance: float,
                    scale: float = 1.) -> np.ndarray:
    """OBSERVED (Naboo, Bothawui, Alderaan main frames and cube faces): the
    quad's local Y faces the eye from eye + distance * sun; local X is
    normalize(view up x normal) and local Z completes the basis. THEORY: the
    dome's Scale_Factor scales the quad but not its distance."""
    sun = np.asarray(sun, dtype=float)
    sun = sun / max(np.linalg.norm(sun), 1e-12)
    normal = -sun
    up = np.asarray(view, dtype=float)[:3, 1]
    right = np.cross(up, normal)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross((1., 0., 0.), normal)
    right /= np.linalg.norm(right)
    top = np.cross(normal, right)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = right * scale, normal * scale, top * scale
    m[3, :3] = np.asarray(eye, dtype=float) + distance * sun
    return m


def item_world(item: SkyItem, settings: SkySettings | None, heights: np.ndarray, eye: np.ndarray | None = None,
               view: np.ndarray | None = None, sun: np.ndarray | tuple[int, int, int] | None = None,
               cube: bool = False) -> np.ndarray:
    """World matrix for one item in the main frame (or the cube when ``cube``)."""
    scale = 1. if cube else item.dome.scale
    if item.billboard:
        return billboard_world(np.zeros(3) if cube else eye, sun, view, item.distance, scale)
    if cube:
        return item.bone.astype(float)
    tilt, z = settings.angles[item.slot] if settings is not None else (0., 0.)
    kind = settings.kind if settings is not None else "land"
    obj = dome_object(dome_position(kind, heights, item.dome.layer_z), tilt, z, scale)
    return item.bone.astype(float) @ obj


# --- lighting --------------------------------------------------------------

def sky_sph(lighting: TerrainLighting, role: str) -> np.ndarray:
    """m_sphAll for the sky in one pass.

    main: the scene's (OBSERVED, Naboo #239 matches TED-Edit's terrain value);
    cube: fills, ambient and the sun at intensity 0.5 (DECOMPILED, OBSERVED);
    background (space In_Background domes): the sun at its intensity and the
    ambient, without fills (OBSERVED trace_space at intensity 0.5 and 0.8).
    """
    if role == "main":
        return np.asarray(lighting.constants["m_sphAll"], dtype=np.float32)
    colour, intensity, direction = lighting.sun
    fills = [(np.asarray(c), np.asarray(d)) for c, d in lighting.fills]
    if role == "cube":
        return sph_matrices(fills + [(np.asarray(colour) * CUBE_SUN_INTENSITY, np.asarray(direction))],
                            lighting.ambient)
    return sph_matrices([(np.asarray(colour, dtype=np.float32) * intensity, np.asarray(direction))],
                        lighting.ambient)


def sun_vector(lighting: TerrainLighting) -> np.ndarray:
    return np.asarray(lighting.sun[2], dtype=float)


def engine_constants(world: np.ndarray, view: np.ndarray, projection: np.ndarray,
                     eye: np.ndarray | tuple[float, float, float], seconds: float, sph: np.ndarray,
                     lighting: TerrainLighting) -> dict[str, np.ndarray]:
    """Semantic -> value for the engine globals the sky effects read."""
    world = np.asarray(world, dtype=np.float32)
    world_view = world @ view
    out = {"WORLD": world, "VIEW": view, "PROJECTION": projection, "WORLDVIEW": world_view,
           "VIEWPROJECTION": view @ projection, "WORLDVIEWPROJECTION": world_view @ projection,
           "EYE_POSITION": np.array((*eye, 1), dtype=np.float32),
           "TIME": np.array((seconds,), dtype=np.float32),
           # OBSERVED (1, 1, 1, 1) on every sky draw.
           "LIGHT_SCALE": np.ones(4, dtype=np.float32),
           "SPH_LIGHT_ALL": np.asarray(sph, dtype=np.float32)}
    c = lighting.constants
    for semantic, name in (("DIR_LIGHT_VEC_0", "m_light0Vector"), ("DIR_LIGHT_OBJ_VEC_0", "m_light0ObjVector"),
                           ("DIR_LIGHT_DIFFUSE_0", "m_light0Diffuse"), ("DIR_LIGHT_SPECULAR_0", "m_light0Specular"),
                           ("FOG_VALS", "m_fogVals"), ("SPH_LIGHT_FILL", "m_sphFill")):
        if name in c:
            out[semantic] = np.asarray(c[name], dtype=np.float32)
    return out


def material_values(params: tuple) -> list:
    """ALO material parameters -> (name, kind, value) for binding; textures excluded."""
    out = []
    for p in params:
        if p.kind == "float":
            out.append((p.name, "float", np.array((p.value,), dtype=np.float32)))
        elif p.kind == "int":
            out.append((p.name, "float", np.array((float(p.value),), dtype=np.float32)))
        elif p.kind in ("float3", "float4"):
            v = np.zeros(4, dtype=np.float32)
            v[:len(p.value)] = p.value
            out.append((p.name, "vector", v))
    return out

