"""Hand-calculated transition expectations, links, endpoints and shake."""

import math

import pytest

from tededit import kernel
from tededit.cinematic import codec
from tededit.cinematic_eval import (FogSample, camera_basis, ease, evaluate, evaluate_position,
                                    evaluate_scalar, resolve_position)

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)

k = codec()


def test_absolute_attachment_uses_unrotated_offset_and_optional_third_element():
    key = k.PositionKey(index=11, vector3=(2., 3., 4.))
    assert resolve_position(key, lambda _: ((10., 20., 30.), 90., (100., 200., 300.))) == (102., 203., 304.)
    assert resolve_position(key, lambda _: ((10., 20., 30.), 90., None)) == pytest.approx((7., 22., 34.))
    assert resolve_position(key, lambda _: ((10., 20., 30.), 90.)) == pytest.approx((7., 22., 34.))


@pytest.mark.parametrize("transition,expected", [(1, (2.5, 5., 7.5)), (2, (0., 0., 0.)),
                                                   (0, (2.03125, 4.0625, 6.09375))])
def test_linear_cut_and_endpoint_hermite(transition, expected):
    tec = k.new_tec(camera=[k.PositionKey(transition=transition),
                          k.PositionKey(frame=100, position=(10., 20., 30.))])
    # t=.25: h01=.15625, h10=.140625, h11=-.046875, tangents=.5*delta.
    assert evaluate_position(tec, 0, 25) == pytest.approx(expected)
    assert evaluate_position(tec, 0, -10) == (0., 0., 0.)
    assert evaluate_position(tec, 0, 110) == (10., 20., 30.)


def test_interior_catmull_tangents_tension_and_stored_tangent_is_inert():
    tec = k.new_tec(camera=[k.PositionKey(position=(0., 0., 0.)),
        k.PositionKey(frame=100, position=(10., 0., 0.), transition=0, tension=.25, vector2=(999., 0., 0.)),
        k.PositionKey(frame=200, position=(30., 0., 0.), tension=.75),
        k.PositionKey(frame=300, position=(50., 0., 0.))])
    # t=.5 -> (10+30)/2 + .125*(7.5-30) = 17.1875.
    raw = tec.to_bytes()
    assert evaluate_position(tec, 0, 150) == pytest.approx((17.1875, 0., 0.))
    assert tec.to_bytes() == raw


@pytest.mark.parametrize("t,expected", [(0., 0.), (.125, 1/24), (.25, 1/6),
                                          (.5, .5), (.75, 5/6), (.875, 23/24), (1., 1.)])
def test_quadratic_ease_ramp(t, expected):
    # a=b=.25 -> speed=4/3; ramp t=.125 -> (4/3)*(.125)^2/.5 = 1/24.
    assert ease(t, .25, .25) == pytest.approx(expected)


def test_outgoing_and_incoming_ease_are_taken_from_different_keys():
    tec = k.new_tec(camera=[k.PositionKey(ease_out=.5, ease_in=.1),
        k.PositionKey(frame=100, position=(7., 0., 0.), ease_in=.25, ease_out=.1)])
    # speed=1.6, t=.25 in the start ramp -> .1.
    assert evaluate_position(tec, 0, 25) == pytest.approx((.7, 0., 0.))
    # t=.875 in the end ramp -> .95.
    assert evaluate_position(tec, 0, 87.5) == pytest.approx((6.65, 0., 0.))


@pytest.mark.parametrize("flag,expected", [(0, (math.sqrt(2)*1.5, math.sqrt(2)*1.5, 4.)),
                                            (1, (-math.sqrt(2)*1.5, -math.sqrt(2)*1.5, 4.))])
def test_rotate_radius_height_and_reverse_complement(flag, expected):
    tec = k.new_tec(camera=[k.PositionKey(position=(2., 0., 2.), transition=3, flag=flag),
        k.PositionKey(frame=100, position=(0., 4., 6.))], target=[k.PositionKey()])
    assert evaluate_position(tec, 0, 50) == pytest.approx(expected)


def test_rotate_clockwise_endpoint_and_moving_center():
    tec = k.new_tec(camera=[k.PositionKey(position=(12., 20., 5.), transition=3),
        k.PositionKey(frame=100, position=(10., 18., 5.))],
        target=[k.PositionKey(position=(10., 20., 0.))])
    # Native default uses the CCW 270-degree arc. flag chooses the CW 90-degree complement.
    assert evaluate_position(tec, 0, 50) == pytest.approx((10-math.sqrt(2), 20+math.sqrt(2), 5.))
    tec.slots[0].records[0].flag = 1
    assert evaluate_position(tec, 0, 50) == pytest.approx((10+math.sqrt(2), 20-math.sqrt(2), 5.))


@pytest.mark.parametrize("flag,y", [(0, 2.), (1, -2.)])
def test_single_first_last_key_end_orbit_duration_and_modulus(flag, y):
    tec = k.new_tec(camera=[k.PositionKey(frame=10, position=(2., 0., 3.), transition=3,
                                       duration=40, flag=flag)], target=[k.PositionKey()])
    assert evaluate_position(tec, 0, 0) == (2., 0., 3.)
    assert evaluate_position(tec, 0, 20) == pytest.approx((0., y, 3.), abs=1e-12)
    assert evaluate_position(tec, 0, 60) == pytest.approx((0., y, 3.), abs=1e-12)
    tec.slots[0].records[0].ease_out = .5
    # phase .25 -> eased 1/12 -> angle pi/6 (or -pi/6).
    assert evaluate_position(tec, 0, 20) == pytest.approx((math.sqrt(3), y/2, 3.))


def test_link_world_resolution_and_linked_spline_linear_fallback():
    key = k.PositionKey(position=(999., 999., 999.), vector3=(4., -2., 5.), index=42, transition=0)
    resolver = lambda objectid: ((10., 20., 3.), 90.) if objectid == 42 else None
    assert resolve_position(key, resolver) == pytest.approx((12., 24., 8.))
    tec = k.new_tec(camera=[key, k.PositionKey(frame=100, position=(20., 40., 16.))])
    assert evaluate_position(tec, 0, 25, resolver) == pytest.approx((14., 28., 10.))
    assert resolve_position(key, lambda _: None) == key.position


def test_new_tec_hits_every_camera_and_target_key_frame_exactly():
    tec = k.new_tec(camera=[k.PositionKey(frame=i*100, position=(i*9., i*7., i*2.), transition=i)
                           for i in range(4)],
                    target=[k.PositionKey(frame=i*100, position=(i*3., i*5., i*4.), transition=i)
                            for i in range(4)])
    tec = k.parse(tec.to_bytes())
    for slot in tec.slots[:2]:
        for key in slot.records:
            assert evaluate_position(tec, slot.slot_id, key.frame) == key.position


@pytest.mark.parametrize("transition,expected", [(0, 2.5), (1, 2.5), (2, 0.), (3, 2.5)])
def test_scalar_transition_policy(transition, expected):
    tec = k.new_tec(fov=[k.ScalarKey(transition=transition), k.ScalarKey(frame=100, value=10.)])
    assert evaluate_scalar(tec, 2, 25) == pytest.approx(expected)
    assert evaluate_scalar(tec, 2, 100) == 10.
    assert evaluate_scalar(tec, 3, 20) == 0.


def test_shake_uses_camera_local_axes_and_engine_eye_lookat_scales():
    tec = k.new_tec(camera=[k.PositionKey(position=(0., -10., 0.))], target=[k.PositionKey()],
        shake=[k.ShakeKey(duration=150, frequency=15., left_right=5., up_down=7., ease_in=0., ease_out=0.)])
    offset = kernel.import_kernel_module("tec_shake").shake_offset(tec.slots[4].records, 50)
    assert abs(offset.right)+abs(offset.up) > 0
    sample = evaluate(tec, 50)
    assert sample.camera == pytest.approx((.1*offset.right, -10., .1*offset.up))
    assert sample.target == pytest.approx((offset.right, 990., offset.up))
    tec.slots[4].records *= 2
    sample2 = evaluate(tec, 50)
    assert sample2.camera[0] == pytest.approx(2*sample.camera[0])
    assert sample2.roll == 0.
    assert evaluate(tec, 151).camera == (0., -10., 0.)


@pytest.mark.parametrize("slot,name,default", [(2, "fov", 55.), (3, "roll", 0.)])
def test_scalar_defaults_and_single_key_activation(slot, name, default):
    assert evaluate_scalar(k.new_tec(), slot, 50) == default
    tec = k.new_tec(**{name: [k.ScalarKey(frame=10, value=12.)]})
    assert evaluate_scalar(tec, slot, 9) == default
    assert evaluate_scalar(tec, slot, 10) == 12.
    assert evaluate_scalar(tec, slot, 100) == 12.


@pytest.mark.parametrize("slot,name,default", [(2, "fov", 55.), (3, "roll", 0.)])
@pytest.mark.parametrize("transition", [0, 1, 3])
def test_scalar_before_first_after_last_and_eased_linear(slot, name, default, transition):
    tec = k.new_tec(**{name: [
        k.ScalarKey(frame=10, value=20., transition=transition, ease_out=.5, ease_in=.1),
        k.ScalarKey(frame=110, value=40., ease_in=.25, ease_out=.1)]})
    assert evaluate_scalar(tec, slot, 9) == default
    assert evaluate_scalar(tec, slot, 10) == 20.
    assert evaluate_scalar(tec, slot, 35) == pytest.approx(22.)
    assert evaluate_scalar(tec, slot, 97.5) == pytest.approx(39.)
    assert evaluate_scalar(tec, slot, 110) == 40.
    assert evaluate_scalar(tec, slot, 150) == 40.


@pytest.mark.parametrize("slot,name,held", [(2, "fov", 2.), (3, "roll", math.degrees(2.))])
def test_scalar_cut_and_roll_raw_radian_quirk(slot, name, held):
    tec = k.new_tec(**{name: [k.ScalarKey(frame=10, value=2., transition=2),
                            k.ScalarKey(frame=100, value=10.)]})
    assert evaluate_scalar(tec, slot, 10) == pytest.approx(held)
    assert evaluate_scalar(tec, slot, 99) == pytest.approx(held)
    assert evaluate_scalar(tec, slot, 100) == 10.
    assert getattr(evaluate(tec, 50, shake=False), name) == pytest.approx(held)


def test_fog_defaults_single_key_activation_and_frozen_sample():
    from dataclasses import FrozenInstanceError
    tec = k.new_tec()
    sample = evaluate(tec, 50, shake=False)
    assert sample.fog is None and sample.fov == 55. and sample.roll == 0.
    assert sample.camera == sample.target == (0., 0., 0.)
    tec = k.new_tec(fog=[k.PositionKey(frame=10, position=(1., .5, .25),
                                     vector3=(100., 1000., 0.))])
    assert evaluate(tec, 9, shake=False).fog is None
    expected = FogSample(100., 1000., (1., .5, .25))
    assert evaluate(tec, 10, shake=False).fog == expected
    assert evaluate(tec, 100, shake=False).fog == expected
    with pytest.raises(FrozenInstanceError):
        expected.near = 12.


@pytest.mark.parametrize("transition", [0, 1, 2, 3])
def test_fog_eased_lerp_hold_and_endpoints(transition):
    tec = k.new_tec(fog=[
        k.PositionKey(frame=10, transition=transition, ease_out=.5, ease_in=.1,
                      position=(1., .5, .25), vector3=(100., 1000., 0.)),
        k.PositionKey(frame=110, ease_in=.25, ease_out=.1,
                      position=(0., .25, .75), vector3=(200., 2000., 0.))])
    raw = tec.to_bytes()
    first = FogSample(100., 1000., (1., .5, .25))
    last = FogSample(200., 2000., (0., .25, .75))
    assert evaluate(tec, -100, shake=False).fog == first  # safe clamp, no extrapolation
    assert evaluate(tec, 10, shake=False).fog == first
    for frame, t in ((35, .1), (97.5, .95)):
        fog = evaluate(tec, frame, shake=False).fog
        if transition in (2, 3):
            assert fog == first
        else:
            assert fog.near == pytest.approx(100.+100.*t)
            assert fog.far == pytest.approx(1000.+1000.*t)
            assert fog.colour == pytest.approx((1.-t, .5-.25*t, .25+.5*t))
    assert evaluate(tec, 110, shake=False).fog == last
    assert evaluate(tec, 200, shake=False).fog == last
    assert tec.to_bytes() == raw


def test_camera_only_tec_looks_at_world_origin():
    tec = k.new_tec(camera=[k.PositionKey(position=(10., 20., 30.))])
    sample = evaluate(tec, 50)
    assert sample.camera == (10., 20., 30.)
    assert sample.target == (0., 0., 0.)


def test_roll_rotates_right_up_and_vertical_camera_is_finite():
    forward, right, up = camera_basis((0., 0., 0.), (0., 1., 0.), 90.)
    assert forward == (0., 1., 0.)
    assert right == pytest.approx((0., 0., 1.), abs=1e-12)
    assert up == pytest.approx((-1., 0., 0.), abs=1e-12)
    assert all(math.isfinite(v) for axis in camera_basis((0, 0, 0), (0, 0, 1)) for v in axis)
