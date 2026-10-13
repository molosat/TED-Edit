"""Synthetic Alamo fixtures only; no proprietary model/animation bytes."""
import math
import struct
from dataclasses import FrozenInstanceError

import pytest

from eaw_formats import alamo_anim as alamo


def chunk(ident, payload=b'', container=False):
    return struct.pack('<II', ident, len(payload) | (0x80000000 if container else 0)) + payload


def mini(ident, fmt, *values):
    raw = struct.pack('<' + fmt, *values)
    return bytes((ident, len(raw))) + raw


def name_mini(name):
    raw = name.encode('ascii') + b'\0'
    return bytes((4, len(raw))) + raw


def matrix(x=0, y=0, z=0):
    return (1., 0., 0., x, 0., 1., 0., y, 0., 0., 1., z)


def bone(name, parent, local, old=False):
    raw = struct.pack('<II', parent, 1)
    if not old:
        raw += struct.pack('<I', 0)
    raw += struct.pack('<12f', *local)
    return chunk(0x202, chunk(0x203, name.encode('ascii') + b'\0') +
                 chunk(0x205 if old else 0x206, raw), True)


def skeleton_bytes(parents=(0xFFFFFFFF, 0, 1), old=False):
    middle = (0., -1., 0., 1., 1., 0., 0., 0., 0., 0., 1., 0.)
    bones = [bone(n, p, m, old) for n, p, m in zip(
        ('Root', 'Arm', 'MuzzleA_00'), parents, (matrix(10), middle, matrix(1, 0, 2)))]
    return chunk(0x200, chunk(0x201, struct.pack('<I', 3) + b'\0' * 124) + b''.join(bones), True)


def bone_info(name, index, offset=(1., 2., 3.), scale=(.5, 2., -1.), shared=None):
    raw = name_mini(name) + mini(5, 'I', index) + mini(10, 'I', 0)
    if offset is not None:
        raw += mini(6, '3f', *offset)
    if scale is not None:
        raw += mini(7, '3f', *scale)
    raw += mini(8, '3f', 1., 1., 1.) + mini(9, '3f', 0., 0., 0.)
    if shared is not None:
        t, r, default = shared
        raw += mini(14, 'h', t) + mini(15, 'h', -1) + mini(16, 'h', r) + mini(17, '4h', *default)
    return chunk(0x1003, raw)


def animation_bytes(shared=False, q1=(0, 0, 32767, 0)):
    info = mini(1, 'I', 2) + mini(2, 'f', 30.) + mini(3, 'I', 2)
    translations = struct.pack('<6H', 0, 0, 0, 4, 1, 2)
    rotations = struct.pack('<8h', 0, 0, 0, 32767, *q1)
    constant = (0, 0, 23170, 23170)
    if shared:
        info += mini(11, 'I', 4) + mini(12, 'I', 3) + mini(13, 'I', 0)
        arm = bone_info('Arm', 1, shared=(0, 0, (0, 0, 0, 32767)))
        tip = bone_info('MuzzleA_00', 2, (1., 0., 2.), shared=(-1, -1, constant))
        blocks = chunk(0x100A, translations) + chunk(0x1009, rotations)
    else:
        arm = bone_info('Arm', 1) + chunk(0x1004, translations) + chunk(0x1006, rotations)
        tip = bone_info('MuzzleA_00', 2, (1., 0., 2.)) + chunk(0x1006, struct.pack('<4h', *constant))
        blocks = b''
    tip += chunk(0x1007, b'\3') + chunk(0x1008, b'\3')
    return chunk(0x1000, chunk(0x1001, info) + chunk(0x1002, arm, True) +
                 chunk(0x1002, tip, True) + blocks, True)


def position(m):
    return m[3], m[7], m[11]


@pytest.mark.parametrize('old', [False, True])
def test_skeleton_chain_rest_and_lookup(old):
    # Non-skeleton containers are deliberately opaque.
    skel = alamo.parse_skeleton(skeleton_bytes(old=old) + chunk(0x400, b'ignored mesh', True))
    assert skel.bone_index('mUzZlEa_00') == 2
    assert skel.bone_index('MuzzleA_01') == -1
    assert skel.bones[0].parent is None
    assert skel.bones[1].local[3] == 1
    assert isinstance(skel.bones, tuple)
    with pytest.raises(FrozenInstanceError):
        skel.bones[0].name = 'changed'
    worlds = alamo.world_pose(skel, tuple(b.local for b in skel.bones))
    assert position(worlds[2]) == pytest.approx((11, 1, 2))
    assert alamo.bone_world_matrix(skel, None, 0, 'MuzzleA_00') == worlds[2]
    assert alamo.bone_world_matrix(skel, None, 0, 'missing') is None


@pytest.mark.parametrize('shared', [False, True])
def test_layouts_sample_absolute_channels_and_constant_rotation(shared):
    skel = alamo.parse_skeleton(skeleton_bytes())
    anim = alamo.parse_animation(animation_bytes(shared))
    assert anim.frame_count == 2
    assert anim.fps == 30
    assert set(anim.bones) == {1, 2}  # Bone count is not an upper bound on indices.
    assert anim.bones[1].translations[1] == pytest.approx((3, 4, 1))
    assert anim.bones[2].rotations is None
    assert anim.bones[2].visibility == b'\3'
    assert anim.bones[2].step_keys == b'\3'
    with pytest.raises(TypeError):
        anim.bones[1] = anim.bones[2]
    locals = alamo.local_pose(skel, anim, .5)
    assert locals[0] == skel.bones[0].local  # Unrepresented bone retains rest.
    assert locals[1] == pytest.approx((0, -1, 0, 2, 1, 0, 0, 3, 0, 0, 1, 2))
    assert locals[2] == pytest.approx((0, -1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 2))
    world = alamo.bone_world_matrix(skel, anim, .5, 'muzzlea_00')
    assert world == pytest.approx((-1, 0, 0, 12, 0, -1, 0, 4, 0, 0, 1, 4))
    assert alamo.bone_world_matrix(skel, anim, .5, 'absent') is None
    assert alamo.local_pose(skel, anim, -100) == alamo.local_pose(skel, anim, 0)
    assert alamo.local_pose(skel, anim, 300) == alamo.local_pose(skel, anim, 1)
    # Verify nlerp, rather than slerp, at a non-midpoint fraction.
    quarter = alamo.local_pose(skel, anim, .25)[1]
    assert (quarter[0], quarter[4]) == pytest.approx((.8, .6))
    # object rotation, nonuniform scale and translation are applied exactly once.
    obj = (0, -2, 0, 100, 3, 0, 0, 200, 0, 0, 4, 300)
    transformed = alamo.bone_world_matrix(skel, anim, .5, 'MuzzleA_00', obj)
    assert transformed == pytest.approx((0, 2, 0, 92, -3, 0, 0, 236, 0, 0, 4, 316))


def test_shared_streams_use_component_indices_and_frame_strides():
    info = (mini(1, 'I', 2) + mini(2, 'f', 30) + mini(3, 'I', 2) +
            mini(11, 'I', 8) + mini(12, 'I', 6) + mini(13, 'I', 0))
    channels = b''.join(chunk(0x1002, bone_info(n, i, (0, 0, 0), (1, 1, 1),
        shared=(t, r, (0, 0, 0, 32767))), True)
        for n, i, t, r in [('Arm', 1, 3, 4), ('Root', 0, 0, 0)])
    translations = struct.pack('<12H', 10, 0, 0, 0, 5, 0, 20, 0, 0, 0, 9, 0)
    rotations = struct.pack('<16h', 0, 0, 0, 32767, 0, 0, 23170, 23170,
                            0, 0, 0, -32768, 0, 0, -23170, -23170)
    raw = chunk(0x1000, chunk(0x1001, info) + channels +
                chunk(0x1009, rotations) + chunk(0x100A, translations), True)
    anim = alamo.parse_animation(raw)
    skel = alamo.parse_skeleton(skeleton_bytes())
    assert anim.bones[1].translations == ((0, 5, 0), (0, 9, 0))
    # Antipodal quaternion samples must not interpolate through zero.
    locals = alamo.local_pose(skel, anim, .5)
    assert locals[0] == pytest.approx(matrix(15))
    assert locals[1] == pytest.approx((0, -1, 0, 0, 1, 0, 0, 7, 0, 0, 1, 0))
    assert position(alamo.world_pose(skel, locals)[2]) == pytest.approx((15, 8, 2))


def test_missing_channels_keep_rest_components_or_metadata_defaults():
    skel = alamo.parse_skeleton(skeleton_bytes())
    info = mini(1, 'I', 2) + mini(2, 'f', 30) + mini(3, 'I', 1)
    raw = chunk(0x1000, chunk(0x1001, info) + chunk(0x1002,
        bone_info('Arm', 1, offset=None, scale=None), True), True)
    anim = alamo.parse_animation(raw)
    assert alamo.local_pose(skel, anim, .75)[1] == skel.bones[1].local
    raw = chunk(0x1000, chunk(0x1001, info) + chunk(0x1002,
        bone_info('Arm', 1, offset=(4, 5, 6)), True), True)
    pose = alamo.local_pose(skel, alamo.parse_animation(raw), 1)
    assert pose[1] == pytest.approx((0, -1, 0, 4, 1, 0, 0, 5, 0, 0, 1, 6))


def test_out_of_order_parent_chain():
    raw = chunk(0x200, chunk(0x201, struct.pack('<I', 3)) +
                bone('tip', 2, matrix(0, 0, 3)) + bone('root', 0xFFFFFFFF, matrix(1)) +
                bone('middle', 1, matrix(0, 2)), True)
    skel = alamo.parse_skeleton(raw)
    assert position(alamo.bone_world_matrix(skel, None, 0, 'tip')) == pytest.approx((1, 2, 3))


@pytest.mark.parametrize('parents', [(0xFFFFFFFF, 9, 1), (0xFFFFFFFF, 2, 1), (0, 0, 1)])
def test_invalid_parents(parents):
    with pytest.raises(alamo.AlamoError, match='parent'):
        alamo.parse_skeleton(skeleton_bytes(parents))


@pytest.mark.parametrize('parser,raw', [
    (alamo.parse_skeleton, skeleton_bytes()),
    (alamo.parse_animation, animation_bytes()),
    (alamo.parse_animation, animation_bytes(True)),
])
def test_every_truncated_prefix_is_value_error(parser, raw):
    for end in range(len(raw)):
        with pytest.raises(alamo.AlamoError) as caught:
            parser(raw[:end])
        assert str(caught.value)


@pytest.mark.parametrize('raw,message', [
    (chunk(0x1000, b'\1', True), 'header'),
    (chunk(0x1000, chunk(0x1001, b'\1'), True), 'mini header'),
    (chunk(0x1000, chunk(0x1001, b'\1\4\0'), True), 'overruns'),
    (chunk(0x1000, chunk(0x1001, mini(1, 'H', 2)), True), 'expected 4 bytes'),
    (chunk(0x1000, chunk(0x1001, mini(1, 'I', 0) + mini(2, 'f', 30) + mini(3, 'I', 0)), True), 'positive'),
    (chunk(0x1000, chunk(0x1001, mini(1, 'I', 1) + mini(2, 'f', math.nan) + mini(3, 'I', 0)), True), 'non-finite'),
])
def test_malformed_minis_and_counts(raw, message):
    with pytest.raises(alamo.AlamoError, match=message):
        alamo.parse_animation(raw)


@pytest.mark.parametrize('payload,message', [
    (bone_info('Arm', 1) + chunk(0x1004, b'\0' * 5), 'translation stream size'),
    (bone_info('Arm', 1) + chunk(0x1006, b'\0' * 7), 'rotation stream size'),
    (bone_info('Arm', 1) + chunk(0x1006, b'\0' * 8), 'zero'),
    (bone_info('Arm', 1) + chunk(0x1007, b''), 'visibility'),
    (bone_info('Arm', 1) + chunk(0x1005, b'\0' * 12), 'scale'),
    (bone_info('Arm', 1, None, None) + chunk(0x1004, b'\0' * 12), 'offset and scale'),
])
def test_invalid_per_bone_channels(payload, message):
    info = mini(1, 'I', 2) + mini(2, 'f', 30) + mini(3, 'I', 1)
    with pytest.raises(alamo.AlamoError, match=message):
        alamo.parse_animation(chunk(0x1000, chunk(0x1001, info) + chunk(0x1002, payload, True), True))


@pytest.mark.parametrize('stride,start,stream_size,message', [
    (4, 0, 12, 'stride'), (3, 1, 12, 'index'), (3, 3, 12, 'index'),
    (3, -2, 12, 'index'), (3, 0, 10, 'truncated'),
])
def test_invalid_shared_streams(stride, start, stream_size, message):
    info = (mini(1, 'I', 2) + mini(2, 'f', 30) + mini(3, 'I', 1) +
            mini(11, 'I', 0) + mini(12, 'I', stride) + mini(13, 'I', 0))
    raw = chunk(0x1000, chunk(0x1001, info) + chunk(0x1002,
        bone_info('Arm', 1, shared=(start, -1, (0, 0, 0, 32767))), True) +
        chunk(0x100A, b'\0' * stream_size), True)
    with pytest.raises(alamo.AlamoError, match=message):
        alamo.parse_animation(raw)


def test_single_frame_constant_and_all_missing_shared_channels():
    info = (mini(1, 'I', 1) + mini(2, 'f', 30) + mini(3, 'I', 1) +
            mini(11, 'I', 0) + mini(12, 'I', 0) + mini(13, 'I', 0))
    raw = chunk(0x1000, chunk(0x1001, info) + chunk(0x1002,
        bone_info('Arm', 1, shared=(-1, -1, (0, 0, 0, 32767))), True), True)
    anim = alamo.parse_animation(raw)
    skel = alamo.parse_skeleton(skeleton_bytes())
    assert alamo.local_pose(skel, anim, 100)[1] == pytest.approx(matrix(1, 2, 3))


def test_structural_validation_and_pose_inputs():
    skel = alamo.parse_skeleton(skeleton_bytes())
    anim = alamo.parse_animation(animation_bytes())
    for frame in (math.nan, math.inf):
        with pytest.raises(alamo.AlamoError, match='finite'):
            alamo.local_pose(skel, anim, frame)
    with pytest.raises(alamo.AlamoError, match='one matrix'):
        alamo.world_pose(skel, [])
    with pytest.raises(alamo.AlamoError, match='12 finite'):
        alamo.world_pose(skel, [alamo.IDENTITY] * 3, (1, 2))
    mismatch = alamo.Animation(2, 30, {99: anim.bones[1]})
    with pytest.raises(alamo.AlamoError, match='outside skeleton'):
        alamo.local_pose(skel, mismatch, 0)
    # Truncated leaf bodies with valid outer framing still fail.
    malformed = chunk(0x200, chunk(0x201, struct.pack('<I', 1)) + chunk(0x202,
        chunk(0x203, b'Root\0') + chunk(0x206, b'\0' * 59), True), True)
    with pytest.raises(alamo.AlamoError, match='expected 60'):
        alamo.parse_skeleton(malformed)
    with pytest.raises(alamo.AlamoError, match='bone count'):
        alamo.parse_skeleton(chunk(0x200, chunk(0x201, struct.pack('<I', 1)), True))
