"""Read Alamo skeletons and sample translation/rotation bone poses (stdlib only).

Matrices are row-major affine 3x4 tuples, acting on column vectors. Frames are
clamped, translations lerped and rotations shortest-path normalised-lerped.
Visibility and step tracks do not affect the sampled transform.
"""
# Decoding layout verified against animation format references.
# Confirms xyzw / 32767, offset + scale * u16 and frame-major component strides.
# Older layout / constant rotation and shared component offsets corroborated by:
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Sequence

from .tec_format import ParseError as _ChunkError, _read_chunks

Matrix = tuple[float, ...]
Vector = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]  # x, y, z, w
IDENTITY: Matrix = (1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.)


class AlamoError(ValueError):
    """Malformed, truncated or unsupported Alamo skeleton/animation data."""


@dataclass(frozen=True)
class Bone:
    name: str
    parent: int | None
    local: Matrix


@dataclass(frozen=True)
class Skeleton:
    bones: tuple[Bone, ...]
    _names: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        names = {}
        for i, bone in enumerate(self.bones):
            names.setdefault(bone.name.casefold(), i)
        object.__setattr__(self, "_names", MappingProxyType(names))

    def bone_index(self, name: str) -> int:
        """Return the first matching bone index, or -1 (case insensitive)."""
        return self._names.get(name.casefold(), -1)


@dataclass(frozen=True)
class BoneChannels:
    name: str
    translation_offset: Vector | None
    translation_scale: Vector | None
    scale_offset: Vector | None
    scale_scale: Vector | None
    flag: int
    translations: tuple[Vector, ...] | None
    rotations: tuple[Quaternion, ...] | None
    default_rotation: Quaternion | None
    visibility: bytes | None
    step_keys: bytes | None


@dataclass(frozen=True)
class Animation:
    frame_count: int
    fps: float
    bones: Mapping[int, BoneChannels]

    def __post_init__(self):
        object.__setattr__(self, "bones", MappingProxyType(dict(self.bones)))


def _chunks(data: bytes):
    try:
        return _read_chunks(data)
    except _ChunkError as exc:
        raise AlamoError(str(exc)) from exc


def _fields(chunks, context: str, containers=()):
    fields = {}
    for ident, container, payload in chunks:
        if ident in fields:
            raise AlamoError(f"{context}: duplicate chunk 0x{ident:X}")
        if container != (ident in containers):
            raise AlamoError(f"{context}: wrong container flag on 0x{ident:X}")
        fields[ident] = payload
    return fields


def _minis(data: bytes):
    fields = {}
    pos = 0
    while pos < len(data):
        if len(data) - pos < 2:
            raise AlamoError(f"truncated mini header at {pos}")
        ident, size = data[pos:pos + 2]
        end = pos + 2 + size
        if end > len(data):
            raise AlamoError(f"mini {ident} overruns body at {pos}")
        if ident in fields:
            raise AlamoError(f"duplicate mini {ident}")
        fields[ident] = data[pos + 2:end]
        pos = end
    return fields


def _required(fields, ident, context):
    if ident not in fields:
        raise AlamoError(f"{context}: missing field 0x{ident:X}")
    return fields[ident]


def _unpack(fmt, raw, context):
    if len(raw) != struct.calcsize('<' + fmt):
        raise AlamoError(f"{context}: expected {struct.calcsize('<' + fmt)} bytes, got {len(raw)}")
    values = struct.unpack('<' + fmt, raw)
    if fmt.endswith('f') and not all(math.isfinite(v) for v in values):
        raise AlamoError(f"{context}: non-finite float")
    return values


def _name(raw: bytes):
    if not raw or raw[-1] != 0 or b'\0' in raw[:-1]:
        raise AlamoError("bone name must be NUL-terminated ASCII")
    try:
        return raw[:-1].decode('ascii')
    except UnicodeDecodeError as exc:
        raise AlamoError("non-ASCII bone name") from exc


def _hierarchy(skeleton: Skeleton):
    """Return parent-before-child indices without recursion/depth limits."""
    count = len(skeleton.bones)
    done = set()
    order = []
    for start in range(count):
        path, visiting = [], set()
        index = start
        while index is not None and index not in done:
            if not isinstance(index, int) or not 0 <= index < count:
                raise AlamoError(f"bone parent index {index} out of range")
            if index in visiting:
                raise AlamoError(f"bone parent cycle at index {index}")
            visiting.add(index)
            path.append(index)
            index = skeleton.bones[index].parent
        for index in reversed(path):
            done.add(index)
            order.append(index)
    return order


def parse_skeleton(data: bytes) -> Skeleton:
    """Read 0x200 skeleton; ignore model meshes, lights and proxies."""
    roots = [c for c in _chunks(data) if c[0] == 0x200]
    if len(roots) != 1 or not roots[0][1]:
        raise AlamoError("expected one skeleton container 0x200")
    children = _chunks(roots[0][2])
    counts = [c for c in children if c[0] == 0x201]
    if len(counts) != 1 or counts[0][1] or len(counts[0][2]) < 4:
        raise AlamoError("missing or truncated skeleton bone count 0x201")
    count = struct.unpack_from('<I', counts[0][2])[0]  # count chunk may be padded
    bones = []
    for ident, container, payload in children:
        if ident != 0x202:
            continue
        if not container:
            raise AlamoError("bone 0x202 must be a container")
        fields = _fields(_chunks(payload), 'bone')
        name = _name(_required(fields, 0x203, 'bone'))
        layouts = [i for i in (0x205, 0x206) if i in fields]
        if len(layouts) != 1:
            raise AlamoError(f"bone {name}: expected one 0x205 or 0x206 transform")
        layout = layouts[0]
        values = _unpack('II12f' if layout == 0x205 else 'III12f', fields[layout], f'bone {name}')
        parent = None if values[0] == 0xFFFFFFFF else values[0]
        bones.append(Bone(name, parent, values[-12:]))
    if len(bones) != count:
        raise AlamoError(f"skeleton bone count {count} disagrees with {len(bones)} bones")
    skeleton = Skeleton(tuple(bones))
    _hierarchy(skeleton)
    return skeleton


def _normalise(q: Sequence[float]) -> Quaternion:
    length = math.sqrt(sum(v * v for v in q))
    if not math.isfinite(length) or length == 0:
        raise AlamoError("rotation quaternion has zero or non-finite length")
    return tuple(v / length for v in q)


def _rotation(raw: bytes) -> Quaternion:
    packed = _unpack('4h', raw, 'packed rotation')
    return _normalise(tuple(v / 32767.0 for v in packed))


def parse_animation(data: bytes) -> Animation:
    """Decode EaW per-bone or FoC frame-major shared translation/rotation."""
    roots = _chunks(data)
    if len(roots) != 1 or roots[0][:2] != (0x1000, True):
        raise AlamoError("expected one animation root container 0x1000")
    children = _chunks(roots[0][2])
    fields = _fields([c for c in children if c[0] != 0x1002], 'animation')
    info = _minis(_required(fields, 0x1001, 'animation'))
    def scalar(ident, fmt):
        return _unpack(fmt, _required(info, ident, 'animation info'), f'info mini {ident}')[0]
    frames, fps, count = scalar(1, 'I'), scalar(2, 'f'), scalar(3, 'I')
    if frames < 1 or fps <= 0:
        raise AlamoError("animation requires a positive frame count and fps")
    shared = any(i in info for i in (11, 12, 13))
    streams = {}
    if shared:
        for mini, chunk, width in ((11, 0x1009, 4), (12, 0x100A, 3)):
            stride = scalar(mini, 'I')
            raw = fields.get(chunk, b'')
            if stride % width or len(raw) != frames * stride * 2:
                raise AlamoError(f"shared chunk 0x{chunk:X}: invalid frame stride or truncated stream")
            streams[chunk] = (stride, raw)
        if scalar(13, 'I') != 0 or 0x100B in fields:
            raise AlamoError("shared animated scale is unsupported")
    elif any(i in fields for i in (0x1009, 0x100A, 0x100B)):
        raise AlamoError("shared streams require info minis 11, 12, 13")
    bones = {}
    for ident, container, payload in children:
        if ident != 0x1002:
            continue
        if not container:
            raise AlamoError("animation bone 0x1002 must be a container")
        per_bone = _fields(_chunks(payload), 'animation bone')
        minis = _minis(_required(per_bone, 0x1003, 'animation bone'))
        name = _name(_required(minis, 4, 'animation bone'))
        index = _unpack('I', _required(minis, 5, 'animation bone'), 'bone index')[0]
        if index in bones:
            raise AlamoError(f"duplicate animation bone index {index}")
        def vector(mini):
            return _unpack('3f', minis[mini], f'{name} mini {mini}') if mini in minis else None
        offset, scale = vector(6), vector(7)
        scale_offset, scale_scale = vector(8), vector(9)
        flag = _unpack('I', minis[10], 'bone flag')[0] if 10 in minis else 0
        default = _rotation(minis[17]) if 17 in minis else None
        translations = rotations = None
        def translate(raw):
            if offset is None or scale is None:
                raise AlamoError(f'{name}: translation stream requires offset and scale')
            packed = _unpack('3H', raw, 'packed translation')
            result = tuple(o + s * v for o, s, v in zip(offset, scale, packed))
            if not all(math.isfinite(v) for v in result):
                raise AlamoError(f'{name}: non-finite decoded translation')
            return result
        if shared:
            if any(i in per_bone for i in (0x1004, 0x1005, 0x1006)):
                raise AlamoError(f'{name}: mixed shared and per-bone channels')
            indices = {i: _unpack('h', _required(minis, i, name), f'{name} channel index')[0]
                       for i in (14, 15, 16)}
            if indices[15] != -1:
                raise AlamoError(f'{name}: animated scale is unsupported')
            for mini, chunk, width, decode in ((14, 0x100A, 3, translate), (16, 0x1009, 4, _rotation)):
                start = indices[mini]
                if start == -1:
                    continue
                stride, raw = streams[chunk]
                if start < 0 or start % width or start + width > stride:
                    raise AlamoError(f'{name}: channel index {start} outside shared frame stride {stride}')
                values = tuple(decode(raw[(f * stride + start) * 2:(f * stride + start + width) * 2])
                               for f in range(frames))
                if mini == 14:
                    translations = values
                else:
                    rotations = values
        else:
            if any(i in minis for i in (14, 15, 16)):
                raise AlamoError(f'{name}: shared channel indices in per-bone layout')
            if 0x1005 in per_bone:
                raise AlamoError(f'{name}: animated scale is unsupported')
            if 0x1004 in per_bone:
                raw = per_bone[0x1004]
                if len(raw) != frames * 6:
                    raise AlamoError(f'{name}: translation stream size must be frames * 6')
                translations = tuple(translate(raw[f * 6:f * 6 + 6]) for f in range(frames))
            if 0x1006 in per_bone:
                raw = per_bone[0x1006]
                if len(raw) == 8:
                    default = _rotation(raw)
                elif len(raw) == frames * 8:
                    rotations = tuple(_rotation(raw[f * 8:f * 8 + 8]) for f in range(frames))
                else:
                    raise AlamoError(f'{name}: rotation stream size must be 8 or frames * 8')
        visibility = per_bone.get(0x1007)
        if visibility is not None and len(visibility) != (frames + 7) // 8:
            raise AlamoError(f'{name}: truncated or oversized visibility bitfield')
        bones[index] = BoneChannels(name, offset, scale, scale_offset, scale_scale, flag,
                                   translations, rotations, default, visibility, per_bone.get(0x1008))
    if len(bones) != count:
        raise AlamoError(f'animation bone count {count} disagrees with {len(bones)} bones')
    return Animation(frames, fps, bones)


def _lerp(a, b, fraction):
    return tuple(x + (y - x) * fraction for x, y in zip(a, b))


def _rotation_matrix(q: Quaternion) -> Matrix:
    x, y, z, w = q
    return (1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w), 0.,
            2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w), 0.,
            2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y), 0.)


def local_pose(skeleton: Skeleton, animation: Animation, frame: float) -> tuple[Matrix, ...]:
    """Sample absolute local transforms; unrepresented bones retain rest locals.

    Missing translation streams use the metadata offset (rest translation if
    absent). Missing rotation streams use the default quaternion (rest linear
    matrix if absent). Scale metadata is retained, but scale is not evaluated.
    """
    if not math.isfinite(frame):
        raise AlamoError('frame must be finite')
    if animation.frame_count < 1:
        raise AlamoError('animation frame count must be positive')
    frame = min(max(float(frame), 0.), animation.frame_count - 1)
    first = int(frame)
    second = min(first + 1, animation.frame_count - 1)
    fraction = frame - first
    result = [bone.local for bone in skeleton.bones]
    for index, channels in animation.bones.items():
        if not 0 <= index < len(result):
            raise AlamoError(f'animation bone index {index} outside skeleton')
        rest = result[index]
        translation = channels.translation_offset or (rest[3], rest[7], rest[11])
        if channels.translations is not None:
            if len(channels.translations) != animation.frame_count:
                raise AlamoError('translation channel frame count mismatch')
            translation = _lerp(channels.translations[first], channels.translations[second], fraction)
        rotation = channels.default_rotation
        if channels.rotations is not None:
            if len(channels.rotations) != animation.frame_count:
                raise AlamoError('rotation channel frame count mismatch')
            a, b = channels.rotations[first], channels.rotations[second]
            if sum(x*y for x, y in zip(a, b)) < 0:
                b = tuple(-v for v in b)
            rotation = _normalise(_lerp(a, b, fraction))
        matrix = list(rest if rotation is None else _rotation_matrix(_normalise(rotation)))
        matrix[3], matrix[7], matrix[11] = translation
        result[index] = tuple(matrix)
    return tuple(result)


def _matrix(values: Sequence[float], context: str) -> Matrix:
    if len(values) != 12 or not all(math.isfinite(v) for v in values):
        raise AlamoError(f'{context} must contain 12 finite floats (row-major 3x4)')
    return tuple(values)


def _multiply(a: Matrix, b: Matrix) -> Matrix:
    return tuple(sum(a[r*4+k] * b[k*4+c] for k in range(3)) + (a[r*4+3] if c == 3 else 0.)
                 for r in range(3) for c in range(4))


def world_pose(skeleton: Skeleton, locals: Sequence[Matrix],
               object_matrix: Matrix | None = None) -> tuple[Matrix, ...]:
    """Compose object * root local, then parent world * child local."""
    if len(locals) != len(skeleton.bones):
        raise AlamoError('local pose must have one matrix per skeleton bone')
    local_matrices = tuple(_matrix(m, 'local matrix') for m in locals)
    object_matrix = IDENTITY if object_matrix is None else _matrix(object_matrix, 'object matrix')
    result = [IDENTITY] * len(locals)
    for index in _hierarchy(skeleton):
        parent = skeleton.bones[index].parent
        result[index] = _multiply(object_matrix if parent is None else result[parent], local_matrices[index])
    return tuple(result)


def bone_world_matrix(skeleton: Skeleton, animation_or_None: Animation | None,
                      frame: float, name: str, object_matrix: Matrix | None = None) -> Matrix | None:
    """Return a named bone's affine world transform, or None if absent."""
    index = skeleton.bone_index(name)
    if index == -1:
        return None
    locals = (tuple(b.local for b in skeleton.bones) if animation_or_None is None
              else local_pose(skeleton, animation_or_None, frame))
    return world_pose(skeleton, locals, object_matrix)[index]
