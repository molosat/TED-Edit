"""Read Alamo .alo meshes, materials and skeletons for static rendering (no Qt).

Chunk layout (format references: the particle editor's MIT ``AloModel.cpp``,
ALO format reference, ALO format reference):

- 0x200 skeleton: 0x201 info, 0x202 bones (0x203 name, 0x205 or 0x206 data:
  parent, visible, [billboard mode,] a 3x4 parent-local matrix).
- 0x400 mesh: 0x401 name, 0x402 info (sub-mesh count, bounds, hidden,
  collision-enabled), then per sub-mesh a 0x10100 material (0x10101 shader name,
  0x10102..0x10106 int/float/float3/texture/float4 parameters) followed by a
  0x10000 geometry container (0x10001 counts, 0x10002 vertex format name,
  0x10007 144-byte master vertices or legacy 0x10005, 0x10004 u16 indices,
  0x10006 skin bone map).
- 0x600 connections: 0x601 counts, 0x602 object -> bone, 0x603 proxies (name, bone,
  hidden, alt-decrease-stay-hidden).
- 0x1300 light: 0x1301 name, 0x1302 info (type, colour, intensity, far
  attenuation end and start, hotspot and falloff angles; DECOMPILED loader
  FUN_140110900, pass52).

Every vertex is stored as the same 144-byte master record; the vertex format
name only selects the fields the engine uploads (see ``vertex_layout``).
Matrices are returned as D3D row-vector 4x4 float32 (points are
``[x, y, z, 1] @ m``). Skinning, trees and grass reuse these structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import struct

import numpy as np

MASTER_VERTEX = np.dtype([
    ("position", "<f4", 3), ("normal", "<f4", 3), ("uv", "<f4", (4, 2)),
    ("tangent", "<f4", 3), ("binormal", "<f4", 3), ("colour", "<f4", 4),
    ("reserved", "<f4", 4), ("bone_index", "<u4", 4), ("bone_weight", "<f4", 4)])
assert MASTER_VERTEX.itemsize == 144
# The legacy 0x10005 record is the same without the trailing weights (128 bytes).
LEGACY_VERTEX = np.dtype({"names": [n for n in MASTER_VERTEX.names if n != "bone_weight"],
                          "formats": [MASTER_VERTEX.fields[n][0] for n in MASTER_VERTEX.names if n != "bone_weight"],
                          "offsets": [MASTER_VERTEX.fields[n][1] for n in MASTER_VERTEX.names if n != "bone_weight"],
                          "itemsize": 128})

PARAM_INT, PARAM_FLOAT, PARAM_FLOAT3, PARAM_TEXTURE, PARAM_FLOAT4 = 0x10102, 0x10103, 0x10104, 0x10105, 0x10106
_PARAM_KINDS = {PARAM_INT: "int", PARAM_FLOAT: "float", PARAM_FLOAT3: "float3",
                PARAM_TEXTURE: "texture", PARAM_FLOAT4: "float4"}
_MAX_DEPTH = 16


class AloError(ValueError):
    """Malformed, truncated or unsupported ALO data."""


@dataclass(frozen=True)
class Param:
    kind: str          # "int", "float", "float3", "float4" or "texture"
    name: str
    value: object      # int, float, tuple of floats, or a texture file name


@dataclass(frozen=True)
class SubMesh:
    shader: str
    vertex_format: str
    params: tuple
    vertices: np.ndarray = field(repr=False)   # MASTER_VERTEX records
    indices: np.ndarray = field(repr=False)    # uint16 triangle list
    skin_map: tuple = ()                       # 0x10006 sub-mesh bone -> skeleton bone

    @property
    def textures(self):
        return {p.name: p.value for p in self.params if p.kind == "texture"}

    @property
    def skinned(self):
        return self.vertex_format.startswith(("alD3dVertRSkin", "alD3dVertB4I4"))


@dataclass(frozen=True)
class Mesh:
    name: str
    hidden: bool
    # The 0x402 collision flag: the mesh takes part in collision. It is still
    # drawn (OBSERVED pass44: BatchMeshGloss rocks with the flag set).
    collision: bool
    bounds: tuple       # ((min x, y, z), (max x, y, z)) or None
    submeshes: tuple


@dataclass(frozen=True)
class Bone:
    name: str
    parent: int | None
    visible: bool
    billboard: int     # 0 none; otherwise the 0x206 billboard mode
    local: np.ndarray = field(repr=False)  # 4x4 row-vector, parent-local


# 0x1302 light types (alLightSource +0xec, DECOMPILED FUN_140110500).
LIGHT_OMNI, LIGHT_DIRECTIONAL, LIGHT_SPOT = 0, 1, 2


@dataclass(frozen=True)
class Light:
    """A model's light object (chunk 0x1300). ``obj`` is its index in the
    shared mesh-and-light object numbering that the 0x602 connections use."""
    name: str
    kind: int
    colour: tuple       # RGB
    intensity: float
    far: float          # attenuation end: no light beyond it
    near: float         # attenuation start: full light within it
    hotspot: float      # spot cone angles in radians
    falloff: float
    obj: int


@dataclass(frozen=True)
class AloModel:
    meshes: tuple
    bones: tuple
    # object index (meshes and lights together, in file order) -> bone index
    connections: dict
    light_count: int = 0
    # 0x603 proxies: (name, bone index), e.g. a particle system (p_stars_med)
    # or a lens flare the engine attaches to the bone. Not drawn by this reader.
    proxies: tuple = ()
    # Mesh index -> object index: meshes and lights share one numbering in
    # file order (OBSERVED pass44: RB_CommandCenter's spot lights precede its
    # meshes). Empty means the identity.
    mesh_objects: tuple = ()
    lights: tuple = ()      # Light records in file order
    # Per proxy, parallel to ``proxies``: (hidden, alt_decrease_stay_hidden),
    # the 0x603 minis 7 and 8 (DECOMPILED FUN_1400c0d80, pass53).
    proxy_flags: tuple = ()

    def light_transform(self, light):
        """Object-space 4x4 transform of a light (its connected bone)."""
        bone = self.connections.get(light.obj)
        return self.bone_world(bone) if bone is not None and 0 <= bone < len(self.bones) else np.eye(4)

    def bone_index(self, name):
        name = name.casefold()
        return next((i for i, b in enumerate(self.bones) if b.name.casefold() == name), -1)

    def bone_world(self, index):
        """Object-space 4x4 transform of a bone (parents applied)."""
        matrix = np.eye(4, dtype=np.float64)
        seen = set()
        while index is not None:
            if index in seen or not 0 <= index < len(self.bones):
                raise AloError(f"Bad bone hierarchy at {index}")
            seen.add(index)
            matrix = matrix @ self.bones[index].local.astype(np.float64)
            index = self.bones[index].parent
        return matrix

    def mesh_bone(self, mesh_index):
        """The bone that places a mesh, or None (identity) when unconnected."""
        if self.mesh_objects:
            mesh_index = self.mesh_objects[mesh_index]
        bone = self.connections.get(mesh_index)
        return bone if bone is not None and 0 <= bone < len(self.bones) else None

    def mesh_transform(self, mesh_index):
        bone = self.mesh_bone(mesh_index)
        return np.eye(4) if bone is None else self.bone_world(bone)


def _chunks(data, offset=0, end=None):
    end = len(data) if end is None else end
    while offset < end:
        if end - offset < 8:
            raise AloError(f"Truncated chunk header at {offset}")
        ident, size = struct.unpack_from("<II", data, offset)
        length = size & 0x7FFFFFFF
        body = offset + 8
        if body + length > end:
            raise AloError(f"Chunk 0x{ident:X} at {offset} overruns its parent")
        yield ident, bool(size & 0x80000000), body, body + length
        offset = body + length


def _minis(data, offset, end):
    while offset < end:
        if end - offset < 2:
            raise AloError(f"Truncated mini chunk at {offset}")
        ident, size = data[offset], data[offset + 1]
        if offset + 2 + size > end:
            raise AloError(f"Mini chunk {ident} at {offset} overruns its chunk")
        yield ident, offset + 2, offset + 2 + size
        offset += 2 + size


def _string(data, start, end):
    raw = bytes(data[start:end])
    return raw.split(b"\0", 1)[0].decode("latin-1")


def _param(data, kind, start, end):
    name, value = "", None
    for ident, a, b in _minis(data, start, end):
        if ident == 1:
            name = _string(data, a, b)
        elif ident == 2:
            raw = bytes(data[a:b])
            if kind == "int":
                value = struct.unpack("<i", raw[:4])[0] if len(raw) >= 4 else 0
            elif kind == "float":
                value = struct.unpack("<f", raw[:4])[0] if len(raw) >= 4 else 0.
            elif kind in ("float3", "float4"):
                n = 3 if kind == "float3" else 4
                if len(raw) < 4 * n:
                    raise AloError(f"Short {kind} parameter {name!r}")
                value = struct.unpack(f"<{n}f", raw[:4 * n])
            else:
                value = _string(data, a, b)
    return Param(kind, name, value)


def _geometry(data, start, end):
    counts = fmt = vertices = indices = None
    skin = ()
    for ident, container, a, b in _chunks(data, start, end):
        if ident == 0x10001:
            if b - a < 8:
                raise AloError("Short sub-mesh counts")
            counts = struct.unpack_from("<II", data, a)
        elif ident == 0x10002:
            fmt = _string(data, a, b)
        elif ident in (0x10007, 0x10005):
            dtype = MASTER_VERTEX if ident == 0x10007 else LEGACY_VERTEX
            if (b - a) % dtype.itemsize:
                raise AloError(f"Vertex chunk size {b - a} is not a multiple of {dtype.itemsize}")
            raw = np.frombuffer(data, dtype=dtype, count=(b - a) // dtype.itemsize, offset=a)
            if dtype is LEGACY_VERTEX:
                full = np.zeros(len(raw), dtype=MASTER_VERTEX)
                for name in LEGACY_VERTEX.names:
                    full[name] = raw[name]
                raw = full
            vertices = np.array(raw)
        elif ident == 0x10004:
            if (b - a) % 2:
                raise AloError("Odd index chunk size")
            indices = np.frombuffer(data, dtype="<u2", count=(b - a) // 2, offset=a).copy()
        elif ident == 0x10006:
            skin = tuple(struct.unpack_from(f"<{(b - a) // 4}I", data, a))
    if counts is None or vertices is None or indices is None:
        raise AloError("Sub-mesh geometry lacks counts, vertices or indices")
    vertex_count, triangle_count = counts
    if len(vertices) != vertex_count or len(indices) != 3 * triangle_count:
        raise AloError(f"Sub-mesh counts {counts} disagree with {len(vertices)} vertices, {len(indices)} indices")
    if len(indices) and int(indices.max()) >= vertex_count:
        raise AloError("Sub-mesh index out of range")
    return fmt or "", vertices, indices, skin


def _material(data, start, end):
    shader, params = "", []
    for ident, container, a, b in _chunks(data, start, end):
        if ident == 0x10101:
            shader = _string(data, a, b)
        elif ident in _PARAM_KINDS and not container:
            params.append(_param(data, _PARAM_KINDS[ident], a, b))
    return shader, tuple(params)


def _mesh(data, start, end):
    name, hidden, collision, bounds = "", False, False, None
    submeshes, material = [], None
    for ident, container, a, b in _chunks(data, start, end):
        if ident == 0x401:
            name = _string(data, a, b)
        elif ident == 0x402 and b - a >= 40:
            values = struct.unpack_from("<I6fIII", data, a)
            bounds = (values[1:4], values[4:7])
            hidden, collision = bool(values[8]), bool(values[9])
        elif ident == 0x10100:
            material = _material(data, a, b)
        elif ident == 0x10000:
            if material is None:
                raise AloError(f"Mesh {name!r}: geometry without a material")
            fmt, vertices, indices, skin = _geometry(data, a, b)
            submeshes.append(SubMesh(material[0], fmt, material[1], vertices, indices, skin))
            material = None
    return Mesh(name, hidden, collision, bounds, tuple(submeshes))


def _matrix(values):
    """File 3x4 (rows act on column vectors) -> D3D row-vector 4x4."""
    m = np.eye(4, dtype=np.float32)
    rows = np.asarray(values, dtype=np.float32).reshape(3, 4)
    m[:3, :3] = rows[:, :3].T
    m[3, :3] = rows[:, 3]
    return m


def _bone(data, start, end):
    name, parent, visible, billboard, local = "", None, True, 0, np.eye(4, dtype=np.float32)
    for ident, container, a, b in _chunks(data, start, end):
        if ident == 0x203:
            name = _string(data, a, b)
        elif ident in (0x205, 0x206):
            size = 56 if ident == 0x205 else 60
            if b - a < size:
                raise AloError(f"Short bone data for {name!r}")
            head = struct.unpack_from("<II" if ident == 0x205 else "<III", data, a)
            parent = None if head[0] == 0xFFFFFFFF else head[0]
            visible = bool(head[1])
            billboard = head[2] if ident == 0x206 else 0
            local = _matrix(struct.unpack_from("<12f", data, a + 4 * len(head)))
    return Bone(name, parent, visible, billboard, local)


def _light(data, start, end, obj):
    name, info = "", None
    for child, _, a, b in _chunks(data, start, end):
        if child == 0x1301:
            name = _string(data, a, b)
        elif child == 0x1302 and b - a >= 36:
            info = struct.unpack_from("<I8f", data, a)
    if info is None:
        # No info: a light with no colour, which adds nothing to the SH.
        return None
    kind, r, g, b_, intensity, far, near, hotspot, falloff = info
    return Light(name, int(kind), (r, g, b_), intensity, far, near, hotspot, falloff, obj)


def parse_alo(data) -> AloModel:
    data = memoryview(bytes(data))
    meshes, bones, connections, lights, proxies = [], [], {}, 0, []
    proxy_flags = []
    light_records = []
    objects, mesh_objects = 0, []
    for ident, container, a, b in _chunks(data):
        if ident == 0x400:
            meshes.append(_mesh(data, a, b))
            mesh_objects.append(objects)
            objects += 1
        elif ident == 0x1300:
            light = _light(data, a, b, objects)
            if light is not None:
                light_records.append(light)
            lights += 1
            objects += 1
        elif ident == 0x200:
            for child, _, ca, cb in _chunks(data, a, b):
                if child == 0x202:
                    bones.append(_bone(data, ca, cb))
        elif ident == 0x600:
            for child, _, ca, cb in _chunks(data, a, b):
                if child == 0x602:
                    values = {i: struct.unpack_from("<I", data, x)[0]
                              for i, x, y in _minis(data, ca, cb) if y - x == 4}
                    if 2 in values and 3 in values:
                        connections[values[2]] = values[3]
                elif child == 0x603:
                    name, bone_index, hidden, stay_hidden = "", None, False, False
                    for i, x, y in _minis(data, ca, cb):
                        if i == 5:
                            name = _string(data, x, y)
                        elif i == 6 and y - x == 4:
                            bone_index = struct.unpack_from("<I", data, x)[0]
                        elif i == 7 and y > x:
                            hidden = data[x] != 0
                        elif i == 8 and y > x:
                            stay_hidden = data[x] != 0
                    proxies.append((name, bone_index))
                    proxy_flags.append((hidden, stay_hidden))
    for bone in bones:
        if bone.parent is not None and not 0 <= bone.parent < len(bones):
            raise AloError(f"Bone {bone.name!r} has parent {bone.parent} out of range")
    return AloModel(tuple(meshes), tuple(bones), connections, lights, tuple(proxies), tuple(mesh_objects),
                    tuple(light_records), tuple(proxy_flags))


# --- static selection -----------------------------------------------------

_LOD = re.compile(r"_LOD(\d+)$", re.IGNORECASE)
_ALT = re.compile(r"_ALT(\d+)$", re.IGNORECASE)


def mesh_lod(name):
    """LOD level from a ``_LOD<n>`` suffix (0, the most detailed, when absent)."""
    match = _LOD.search(name)
    return int(match.group(1)) if match else 0


def mesh_alt(name):
    """Damage variant from an ``_ALT<n>`` suffix (before any ``_LOD<n>``), or
    None when the mesh has none and so belongs to every variant."""
    match = _ALT.search(_LOD.sub("", name))
    return int(match.group(1)) if match else None


def static_meshes(model: AloModel, lod=0, alt=0):
    """Indices of the meshes a static render draws: not hidden, of the
    requested LOD (THEORY: the editor draws LOD 0, the most detailed) and
    damage variant. DECOMPILED FUN_140111f60 / FUN_1400e56d0 (pass44): a mesh
    without an ``_ALT<n>`` suffix is drawn with every variant; OBSERVED, a
    collision-enabled mesh is drawn. Shadow-volume meshes are left to the
    caller, which knows the effect's render phase."""
    out = []
    for i, mesh in enumerate(model.meshes):
        if mesh.hidden:
            continue
        variant = mesh_alt(mesh.name)
        if variant is not None and variant != alt:
            continue
        if mesh_lod(mesh.name) != lod:
            continue
        bone = model.mesh_bone(i)
        if bone is not None and not _bone_visible(model, bone):
            continue
        out.append(i)
    return out


# DECOMPILED (pass45): the engine reads a mesh's LOD and damage variant from
# its name when the model loads. LOD (mesh +0x11c, FUN_1400e56d0): strstr
# "_LOD" (case-sensitive, FUN_140a7bf08), then atoi of the one character after
# it, -1 when absent. ALT (+0xc4, FUN_140111f60): strstr "_ALT" and atoi of
# the rest, -1 when absent. A mesh with -1 belongs to every LOD or variant.


def engine_lod(name):
    """The engine's LOD of a mesh name: the digit after ``_LOD``, -1 without
    one (higher numbers are more detailed, pass45)."""
    at = name.find("_LOD")
    return -1 if at < 0 else _atoi(name[at + 4:at + 5])


def engine_alt(name):
    """The engine's damage variant of a mesh name: atoi after ``_ALT``, -1
    without one."""
    at = name.find("_ALT")
    return -1 if at < 0 else _atoi(name[at + 4:])


def _atoi(text):
    """C atoi: optional whitespace and sign, then leading digits; 0 without
    any (the engine's value for a bare ``_LOD`` or ``_ALT``)."""
    match = re.match(r"\s*([+-]?\d+)", text)
    return int(match.group(1)) if match else 0


def object_meshes(model: AloModel, alt=0, shown=()):
    """Indices of the meshes an object draws for a damage variant, at every
    LOD (the caller picks the LOD per frame with ``engine_lod``): not hidden
    (or named, case-insensitively, in ``shown``: the sub-objects a behaviour
    unhides), on a visible bone, with no ``_ALT`` suffix or the requested one."""
    shown = {name.lower() for name in shown}
    out = []
    for i, mesh in enumerate(model.meshes):
        if mesh.hidden and mesh.name.lower() not in shown:
            continue
        variant = engine_alt(mesh.name)
        if variant != -1 and variant != alt:
            continue
        bone = model.mesh_bone(i)
        if bone is not None and not _bone_visible(model, bone):
            continue
        out.append(i)
    return out


def max_lod(model: AloModel):
    """DECOMPILED FUN_1400c3a80: the highest mesh LOD, from 0 (every mesh
    counts, as in the engine)."""
    return max([0] + [engine_lod(m.name) for m in model.meshes])


def model_box(model: AloModel):
    """(low, high) of the model's box: every mesh's 0x402 bounds (hidden,
    shadow and every LOD included) through its bone, eight corners each.
    OBSERVED (pass45): the box the engine's wind bend and dynamic LOD read.
    None when no mesh has finite bounds."""
    corners = []
    for i, mesh in enumerate(model.meshes):
        if mesh.bounds is None:
            continue
        low, high = (np.asarray(b, dtype=np.float64) for b in mesh.bounds)
        if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
            continue
        box = np.array([(x, y, z, 1.) for x in (low[0], high[0]) for y in (low[1], high[1])
                        for z in (low[2], high[2])])
        corners.append(box @ model.mesh_transform(i))
    if not corners:
        return None
    points = np.concatenate(corners)[:, :3]
    return points.min(axis=0), points.max(axis=0)


def collision_box(model: AloModel, extra=()):
    """(low, high) of the meshes with the 0x402 collision flag through their
    bones, or None when no mesh has it. DECOMPILED FUN_1400c3350 (pass52):
    the model keeps this box at +0x120 beside the full box (+0x108), from
    the sub-objects whose flag bit 7 (the collision flag) is set; without
    one it is a unit box at the origin. The selection highlight reads it
    (FUN_14007a2a0 -> FUN_1401cd950 -> FUN_1400c30c0). ``extra`` names
    meshes whose flag a behaviour sets (a raised base shield's sub-mesh,
    FUN_140455460)."""
    extra = {name.lower() for name in extra}
    corners = []
    for i, mesh in enumerate(model.meshes):
        if not (mesh.collision or mesh.name.lower() in extra) or mesh.bounds is None:
            continue
        low, high = (np.asarray(b, dtype=np.float64) for b in mesh.bounds)
        if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
            continue
        box = np.array([(x, y, z, 1.) for x in (low[0], high[0]) for y in (low[1], high[1])
                        for z in (low[2], high[2])])
        corners.append(box @ model.mesh_transform(i))
    if not corners:
        return None
    points = np.concatenate(corners)[:, :3]
    return points.min(axis=0), points.max(axis=0)


def _bone_visible(model, index):
    seen = set()
    while index is not None and index not in seen:
        seen.add(index)
        if not model.bones[index].visible:
            return False
        index = model.bones[index].parent
    return True


# --- engine vertex layouts ------------------------------------------------

D3DFVF_XYZ, D3DFVF_NORMAL, D3DFVF_DIFFUSE, D3DFVF_TEX1, D3DFVF_TEX2 = 0x2, 0x10, 0x40, 0x100, 0x200


def _colour_bytes(colour):
    """float RGBA -> D3DCOLOR bytes (B, G, R, A), truncated like the engine."""
    c = np.clip(np.asarray(colour, dtype=np.float32), 0, 1) * np.float32(255)
    c = c.astype(np.uint32)
    return (c[:, 3] << 24) | (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]


# Format name -> (FVF, fields). Fields are ("position"|"normal"|"colour"|"uv0"|"uv1").
# OBSERVED (pass43): alD3dVertNU2C is FVF 338 (stride 36), alD3dVertNU2 FVF 274 (32).
VERTEX_FORMATS = {
    "alD3dVertN": (D3DFVF_XYZ | D3DFVF_NORMAL, ("position", "normal")),
    "alD3dVertNU2": (D3DFVF_XYZ | D3DFVF_NORMAL | D3DFVF_TEX1, ("position", "normal", "uv0")),
    "alD3dVertNU2C": (D3DFVF_XYZ | D3DFVF_NORMAL | D3DFVF_DIFFUSE | D3DFVF_TEX1,
                      ("position", "normal", "colour", "uv0")),
    "alD3dVertNU2U2": (D3DFVF_XYZ | D3DFVF_NORMAL | D3DFVF_TEX2, ("position", "normal", "uv0", "uv1")),
}


def vertex_layout(vertex_format):
    """(FVF, numpy dtype) of the engine's upload for a format, or None when the
    format needs a vertex declaration this static path does not build (bump
    tangents, skinning)."""
    entry = VERTEX_FORMATS.get(vertex_format)
    if entry is None:
        return None
    fvf, fields = entry
    sizes = {"position": ("<f4", 3), "normal": ("<f4", 3), "colour": ("<u4",), "uv0": ("<f4", 2), "uv1": ("<f4", 2)}
    return fvf, np.dtype([(name, *sizes[name]) for name in fields])


# D3DDECLTYPE and D3DDECLUSAGE values used by the ALO declarations.
DECL_FLOAT2, DECL_FLOAT3, DECL_D3DCOLOR, DECL_SHORT2, DECL_SHORT4 = 1, 2, 4, 6, 7
USAGE_POSITION, USAGE_NORMAL, USAGE_TEXCOORD, USAGE_TANGENT, USAGE_BINORMAL, USAGE_COLOR = 0, 3, 5, 6, 7, 10
_FIELDS = {"position": ("<f4", 3, DECL_FLOAT3, USAGE_POSITION, 0),
           "normal": ("<f4", 3, DECL_FLOAT3, USAGE_NORMAL, 0),
           "colour": ("<u4", 1, DECL_D3DCOLOR, USAGE_COLOR, 0),
           "uv0": ("<f4", 2, DECL_FLOAT2, USAGE_TEXCOORD, 0),
           "uv1": ("<f4", 2, DECL_FLOAT2, USAGE_TEXCOORD, 1),
           "tangent": ("<f4", 3, DECL_FLOAT3, USAGE_TANGENT, 0),
           "binormal": ("<f4", 3, DECL_FLOAT3, USAGE_BINORMAL, 0),
           # Packed (pass45, OBSERVED byte-exact): the skinned normal as
           # SHORT4 trunc(n * 16384) with w the palette index (bone_index[0]),
           # SHORT2 uv trunc(uv * 4096), and the grass clump centre
           # (bone_weight x, y) as a second texture coordinate.
           "normal_skin": ("<i2", 4, DECL_SHORT4, USAGE_NORMAL, 0),
           "uv0_short": ("<i2", 2, DECL_SHORT2, USAGE_TEXCOORD, 0),
           "clump": ("<f4", 2, DECL_FLOAT2, USAGE_TEXCOORD, 1)}
# OBSERVED (pass44, the object draws of every trace): the editor binds a vertex
# declaration for each rigid-mesh format, fields in this order on stream 0
# (alD3dVertNU2 stride 32, alD3dVertNU2U3U3 stride 56: tangent at 32,
# binormal at 44). The colour and second-UV orders follow the FVF layouts above.
DECLARATION_FORMATS = {
    "alD3dVertN": ("position", "normal"),
    "alD3dVertNU2": ("position", "normal", "uv0"),
    "alD3dVertNU2C": ("position", "normal", "colour", "uv0"),
    "alD3dVertNU2U2": ("position", "normal", "uv0", "uv1"),
    "alD3dVertNU2U3U3": ("position", "normal", "uv0", "tangent", "binormal"),
    # DECOMPILED: the engine's D3DVERTEXELEMENT9 tables at 0x140f08ff0,
    # 0x140f09010, 0x140f09038 and 0x140f09158 (pass45). RSkinNU2, RSkinNU2U3U3
    # and Grass OBSERVED byte-exact; RSkinNU2C from the table only.
    "alD3dVertRSkinNU2": ("position", "normal_skin", "uv0_short"),
    "alD3dVertRSkinNU2C": ("position", "normal_skin", "colour", "uv0"),
    "alD3dVertRSkinNU2U3U3": ("position", "normal_skin", "uv0", "tangent", "binormal"),
    "alD3dVertGrass": ("position", "uv0_short", "clump"),
}


def _short(values, scale):
    """DECOMPILED (pass50, the vertex converters FUN_1400e9be0, FUN_1400e9c70,
    FUN_1400e9d40 and FUN_1400e9840): (short)(int)(x * scale) in float32.
    cvttss2si truncates toward zero (INT_MIN when out of the int32 range or
    NaN) and the store keeps the low 16 bits, so values past the int16 range
    wrap; they do not clamp."""
    scaled = np.asarray(values, dtype=np.float32) * np.float32(scale)
    with np.errstate(invalid="ignore"):
        inside = np.isfinite(scaled) & (np.abs(scaled.astype(np.float64)) < 2. ** 31)
        ints = np.where(inside, np.trunc(np.where(inside, scaled, 0)), -2. ** 31).astype(np.int64)
    return _low16(ints)


def _low16(values):
    return (np.asarray(values, dtype=np.int64) & 0xFFFF).astype(np.uint16).view(np.int16)


def skin_upload_format(vertex_format):
    """The format the engine uploads a sub-mesh in when its effect asks for
    the matching RSkin type: OBSERVED (pass50 trace_objs, NI_EWOK and
    W_ALLSHADERS_NOTEXT) the four-weight alD3dVertB4I4* sub-meshes are drawn
    in the one-bone alD3dVertRSkin* layout of their RSkin effect, byte-exact
    with the first bone index as the palette index. Other formats map to
    themselves."""
    if vertex_format.startswith("alD3dVertB4I4"):
        return "alD3dVertRSkin" + vertex_format[len("alD3dVertB4I4"):]
    return vertex_format


def declaration_layout(vertex_format):
    """(numpy dtype, elements) for an engine format, where elements are
    (offset, D3DDECLTYPE, D3DDECLUSAGE, usage index) rows; None for a format
    without its own declaration (the four-weight B4I4 skins upload in the
    RSkin layout, see ``skin_upload_format``)."""
    fields = DECLARATION_FORMATS.get(vertex_format)
    if fields is None:
        return None
    dtype = np.dtype([(name, _FIELDS[name][0], _FIELDS[name][1]) if _FIELDS[name][1] > 1
                      else (name, _FIELDS[name][0]) for name in fields])
    elements = tuple((dtype.fields[name][1], *_FIELDS[name][2:]) for name in fields)
    return dtype, elements


def declaration_vertices(submesh: SubMesh, vertex_format=None):
    """(vertices, elements) of the sub-mesh in an engine declaration layout,
    by default its own format (pass the effect's _ALAMO_VERTEX_TYPE to follow
    the engine)."""
    vertex_format = vertex_format or submesh.vertex_format
    layout = declaration_layout(vertex_format)
    if layout is None:
        raise AloError(f"Unsupported vertex format {vertex_format!r}")
    dtype, elements = layout
    src = submesh.vertices
    out = np.zeros(len(src), dtype=dtype)
    for name in dtype.names:
        if name == "colour":
            out[name] = _colour_bytes(src["colour"])
        elif name == "normal_skin":
            out[name][:, :3] = _short(src["normal"], 16384)
            # The low 16 bits of the ALO's first bone index (the converters' 16-bit copy).
            out[name][:, 3] = _low16(src["bone_index"][:, 0])
        elif name == "uv0_short":
            out[name] = _short(src["uv"][:, 0], 4096)
        elif name == "clump":
            out[name] = src["bone_weight"][:, :2]
        elif name.startswith("uv"):
            out[name] = src["uv"][:, int(name[2])]
        else:
            out[name] = src[name]
    return out, elements


def engine_vertices(submesh: SubMesh):
    """The sub-mesh's vertices in its engine layout (see ``vertex_layout``)."""
    layout = vertex_layout(submesh.vertex_format)
    if layout is None:
        raise AloError(f"Unsupported vertex format {submesh.vertex_format!r}")
    fvf, dtype = layout
    src = submesh.vertices
    out = np.zeros(len(src), dtype=dtype)
    for name in dtype.names:
        if name == "colour":
            out[name] = _colour_bytes(src["colour"])
        elif name.startswith("uv"):
            out[name] = src["uv"][:, int(name[2])]
        else:
            out[name] = src[name]
    return fvf, out
