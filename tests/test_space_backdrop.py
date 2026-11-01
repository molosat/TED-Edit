"""The backdrop and planet helper's logic (Phase 8 M9 verification criteria, Decision 7;
X9, E11, Review Focus 5): which types are backdrops, their defaults, the
bearing convention, the binary32 placement and its extent refusal, and the
preview camera. Qt-free."""

import numpy as np
import pytest

from tededit import camera_math, space_backdrop as sb
from gameplay_helpers import SPACE_TYPES_XML, space_catalogue

ODD = (b'  <SpaceProp Name="Odd_Background_Prop"><Behavior>IDLE</Behavior><In_Background>Maybe</In_Background>'
       b'<Layer_Z_Adjust>-100</Layer_Z_Adjust></SpaceProp>\n</GameObjectFiles>')


def with_odd():
    return space_catalogue(SPACE_TYPES_XML.replace(b"</GameObjectFiles>", ODD))


def test_types_planets_first_obstacles_out():
    types, unknown = sb.backdrop_types(space_catalogue())
    assert [t.name for t in types] == ["Alderaan_Backdrop_Large", "Coruscant_Backdrop", "Moon_Small",
                                       "Black_hole", "Death_Star_Position"]
    assert [t.group for t in types] == ["planet", "planet", "moon", "black hole", "death star"]
    assert unknown == 0 and "Death_Star_Chunks" not in [t.name for t in types]
    alderaan = types[0]
    assert (alderaan.scale_factor, alderaan.layer_z_adjust, alderaan.decoration) == (500.0, -2500.0, False)
    # A type whose In_Background is unreadable is counted, never listed.
    types, unknown = sb.backdrop_types(with_odd())
    assert unknown == 1 and "Odd_Background_Prop" not in [t.name for t in types]
    assert sb.group_of("Odd_Background_Prop") == "other"


def test_defaults():
    assert sb.defaults_for("Alderaan_Backdrop_Large") == sb.Defaults(0.0, 0.5, -1500.0)
    assert sb.defaults_for("Moon_Small").offset == -3000.0
    assert sb.defaults_for("Moon_Large") == sb.DEFAULTS["moon"]
    assert sb.defaults_for("Black_hole") == sb.Defaults(0.0, 1.2, 0.0)
    assert sb.defaults_for("Death_Star_Position").offset == -3500.0
    assert sb.defaults_for("Some_Prop") == sb.DEFAULTS["other"]


def test_bearing_convention():
    centre, half = (100.0, 200.0), 1000.0
    assert sb.position(centre, half, 0, 0.5) == pytest.approx((100.0, 700.0))
    assert sb.position(centre, half, 90, 0.5) == pytest.approx((600.0, 200.0))
    assert sb.position(centre, half, -90, 0.5) == pytest.approx((-400.0, 200.0))
    # The smaller half side of the playable rectangle, else of the extent.
    assert sb.half_extent(((-2000.0, -1000.0), (2000.0, 1000.0)), (5000.0, 5000.0)) == 1000.0
    assert sb.half_extent(None, (6000.0, 5000.0)) == 2500.0


def test_placement_z_and_extent():
    """Review Focus 5: z is the layer depth plus the offset as binary32;
    the Death Star (no Layer_Z_Adjust) takes the offset itself; a position
    outside the space extent refuses naming it."""
    types = {t.name: t for t in sb.backdrop_types(space_catalogue())[0]}
    extent = (5000.0, 5000.0)
    x, y, z = sb.placement(types["Alderaan_Backdrop_Large"], (0.0, 0.0), 2000.0, extent, 0.0, 0.5, -1500.0)
    assert (x, y, z) == (0.0, 1000.0, -4000.0)
    for value in (x, y, z):
        assert float(np.float32(value)) == value
    # An offset that is not binary32-exact: z is the binary32 sum.
    z = sb.placement(types["Coruscant_Backdrop"], (0.0, 0.0), 2000.0, extent, 0.0, 0.5, -0.1)[2]
    assert z == float(np.float32(-1300.0 - 0.1)) and z != -1300.0 - 0.1
    x, y, z = sb.placement(types["Death_Star_Position"], (0.0, 0.0), 2000.0, extent, 90.0, 1.2, -3500.0)
    assert z == -3500.0 and (x, y) == (2400.0, pytest.approx(0.0, abs=1e-3))
    with pytest.raises(sb.BackdropRefusal, match=r"The position \(0, 4000\) lies outside the map's space extent"):
        sb.placement(types["Alderaan_Backdrop_Large"], (0.0, 0.0), 2000.0, extent, 0.0, 2.0, -1500.0)
    # The edge is inside (the kernel's inclusive test).
    assert sb.placement(types["Black_hole"], (0.0, 0.0), 2500.0, extent, 180.0, 1.0, 0.0)[1] == -2500.0


def test_preview_camera():
    table = camera_math.GameCameraTable(50.0, 55.0, 1000.0)
    camera = sb.preview_camera((150.0, -250.0), table)
    # The game camera looks toward +y (OBSERVED, E9): EditorCamera's yaw 0.
    assert (camera.pitch_deg, camera.fov_deg, camera.distance, camera.yaw_deg) == (50.0, 55.0, 1000.0, 0.0)
    assert sb.GAME_SPACE_YAW == 0.0
    assert np.array_equal(camera.target, (150.0, -250.0, 0.0))
    # The eye is on -y of the target, looking toward +y.
    assert camera.eye[1] < -250.0 and abs(camera.eye[0] - 150.0) < 1e-3
    other = sb.preview_camera((150.0, -250.0), camera_math.GameCameraTable(40.0, 60.0, 2000.0), yaw=-90.0)
    assert (other.pitch_deg, other.fov_deg, other.distance, other.yaw_deg) == (40.0, 60.0, 2000.0, -90.0)
    assert other.eye[0] > 150.0      # yaw -90 would look toward -x


EMPTY_DEPTH = (b'  <SpaceProp Name="Empty_Depth_Backdrop"><Behavior>IDLE</Behavior><In_Background>Yes</In_Background>'
               b'<Layer_Z_Adjust/></SpaceProp>'
               b'  <SpaceProp Name="Empty_Depth_Foreground"><Behavior>IDLE</Behavior><In_Background>No</In_Background>'
               b'<Layer_Z_Adjust/></SpaceProp></GameObjectFiles>')


def test_a_background_type_with_an_unknown_depth_is_counted():
    """a background type whose space facts are
    unknown (an empty Layer_Z_Adjust) is not listed but counted, so the
    dialog's note covers it; a foreground one is neither."""
    types, unknown = sb.backdrop_types(space_catalogue(SPACE_TYPES_XML.replace(b"</GameObjectFiles>", EMPTY_DEPTH)))
    names = [t.name for t in types]
    assert unknown == 1 and "Empty_Depth_Backdrop" not in names and "Empty_Depth_Foreground" not in names
    assert names == ["Alderaan_Backdrop_Large", "Coruscant_Backdrop", "Moon_Small", "Black_hole",
                     "Death_Star_Position"]
