"""Synthetic Alamo actor assets; no game files are used or bundled."""

import fnmatch
import struct

import pytest

from tededit import kernel
from tededit.cinematic_actors import CinematicActors

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)


def chunk(ident, data, container=False):
    return struct.pack("<II", ident, len(data) | (0x80000000 if container else 0)) + data


def mini(ident, fmt, *values):
    data = struct.pack("<" + fmt, *values)
    return bytes((ident, len(data))) + data


def skeleton_bytes(bone="MuzzleA_00"):
    # Parent translation must be composed before the animated muzzle transform.
    bones = []
    for name, parent, x in (("Root", 0xffffffff, 2.), (bone, 0, 1.)):
        matrix = (1., 0., 0., x, 0., 1., 0., 0., 0., 0., 1., 0.)
        bones.append(chunk(0x202, chunk(0x203, name.encode() + b"\0") +
            chunk(0x206, struct.pack("<III12f", parent, 1, 0, *matrix)), True))
    return chunk(0x200, chunk(0x201, struct.pack("<I", 2)) + b"".join(bones), True)


def animation_bytes(bone="MuzzleA_00", fps=30.):
    info = mini(1, "I", 4) + mini(2, "f", fps) + mini(3, "I", 1)
    name = bone.encode() + b"\0"
    bone_info = bytes((4, len(name))) + name + mini(5, "I", 1)
    bone_info += mini(6, "3f", 1., 0., 0.) + mini(7, "3f", 1., 1., 1.)
    translations = struct.pack("<12H", 0, 0, 0, 2, 0, 0, 4, 0, 0, 6, 0, 0)
    return chunk(0x1000, chunk(0x1001, info) + chunk(0x1002,
        chunk(0x1003, bone_info) + chunk(0x1004, translations), True), True)


class FakeGameData:
    def __init__(self, files):
        self.files = {path.upper(): data for path, data in files.items()}
        self.reads = []

    def read(self, path):
        self.reads.append(path.upper())
        try:
            return self.files[path.upper()]
        except KeyError:
            raise FileNotFoundError(path) from None

    def exists(self, path):
        return path.upper() in self.files

    def list(self, pattern):
        return sorted(path for path in self.files if fnmatch.fnmatchcase(path, pattern.upper()))


def actor_data(bone="MuzzleA_00", tags="", fps=30., model_tags=None):
    models = model_tags if model_tags is not None else "<Land_Model_Name>LAND.ALO</Land_Model_Name><Space_Model_Name>SPACE</Space_Model_Name>"
    xml = f'<Objects><Prop Name="ACTOR">{models}{tags}</Prop></Objects>'.encode()
    files = {"DATA/XML/PROPS.XML": xml}
    for stem in ("LAND", "SPACE"):
        files[f"DATA/ART/MODELS/{stem}.ALO"] = skeleton_bytes(bone)
        files[f"DATA/ART/MODELS/{stem}_CINEMATIC_00.ALA"] = animation_bytes(bone, fps)
    return FakeGameData(files)


def test_bone_pose_composes_parent_heading_scale_and_translation():
    actors = CinematicActors(actor_data(tags="<Scale_Factor>2</Scale_Factor>"))
    # At frame 1: root x=2 + muzzle x=3, scaled to 10 then rotated to +y.
    assert actors.bone_position("actor", False, 1, (10., 20., 30.), 90.) == pytest.approx((10., 30., 30.))
    assert actors.bone == "MuzzleA_00" and actors.file.endswith("LAND_CINEMATIC_00.ALA")
    assert actors.reason == ""


@pytest.mark.parametrize("bone", ["MuzzleA_01", "OtherBone"])
def test_bone_fallbacks(bone):
    actors = CinematicActors(actor_data(bone))
    expected = (3., 0., 0.) if bone == "MuzzleA_01" else (0., 0., 0.)
    assert actors.bone_position("ACTOR", False, 0, (0., 0., 0.), 0.) == expected
    assert actors.bone == (bone if bone == "MuzzleA_01" else "")
    assert bool(actors.reason) == (bone == "OtherBone")


def test_primary_muzzle_wins_when_both_exist():
    data = actor_data()
    raw = data.files["DATA/ART/MODELS/LAND.ALO"]
    # Append a second root-level muzzle with an unmistakable translation.
    second = chunk(0x202, chunk(0x203, b"MuzzleA_01\0") + chunk(0x206,
        struct.pack("<III12f", 0xffffffff, 1, 0, 1., 0., 0., 99., 0., 1., 0., 0., 0., 0., 1., 0.)), True)
    body = chunk(0x201, struct.pack("<I", 3)) + raw[20:] + second
    data.files["DATA/ART/MODELS/LAND.ALO"] = chunk(0x200, body, True)
    actors = CinematicActors(data)
    assert actors.bone_position("ACTOR", False, 0, (0., 0., 0.), 0.) == (3., 0., 0.)
    assert actors.bone == "MuzzleA_00"


@pytest.mark.parametrize("space,stem", [(False, "LAND"), (True, "SPACE")])
def test_land_and_space_models(space, stem):
    actors = CinematicActors(actor_data())
    assert actors.bone_position("ACTOR", space, 0, (0., 0., 0.), 0.) is not None
    assert actors.file.endswith(f"{stem}_CINEMATIC_00.ALA")


@pytest.mark.parametrize("space,tag", [(False, "Space_Model_Name"), (True, "Land_Model_Name")])
def test_missing_preferred_model_uses_other_tag(space, tag):
    actors = CinematicActors(actor_data(model_tags=f"<{tag}>LAND</{tag}>"))
    assert actors.bone_position("ACTOR", space, 0, (0., 0., 0.), 0.) == (3., 0., 0.)


@pytest.mark.parametrize("speed,fps,elapsed,expected", [(2., 30., .5, 5.), (.5, 30., 2., 5.), (1., 60., .5, 5.)])
def test_cinematic_speed_and_fps_conversion(speed, fps, elapsed, expected):
    actors = CinematicActors(actor_data(tags=f"<Cinematic_Anim_Speed>{speed}</Cinematic_Anim_Speed>", fps=fps))
    assert actors.attachment_position("ACTOR", False, elapsed, (0., 0., 0.), 0.) == (expected, 0., 0.)


@pytest.mark.parametrize("frame", [2., 2.01, 3.99, 4., 100.])
def test_animation_end_holds_frame_count_minus_two_and_attachment(frame):
    actors = CinematicActors(actor_data())
    assert actors.attachment_position("ACTOR", False, frame, (0., 0., 0.), 0.) == (7., 0., 0.)
    assert actors.bone_position("ACTOR", False, frame, (0., 0., 0.), 0.) == (7., 0., 0.)
    assert actors.bone == "MuzzleA_00" and actors.reason == ""


@pytest.mark.parametrize("frame_count", [0, 1, 2])
def test_short_animation_holds_frame_zero(frame_count, monkeypatch):
    from types import SimpleNamespace
    actors = CinematicActors(actor_data())
    animation = SimpleNamespace(frame_count=frame_count)
    seen = []
    parser = kernel.import_kernel_module("alamo_anim")
    def matrix(skeleton, animation, frame, bone, **kwargs):
        seen.append(frame)
        return (1., 0., 0., 3., 0., 1., 0., 0., 0., 0., 1., 0.)
    monkeypatch.setattr(parser, "bone_world_matrix", matrix)
    assert actors._position("DATA/ART/MODELS/LAND.ALO", animation, 100., 1., (0., 0., 0.), 0.) == (3., 0., 0.)
    assert seen == [0.]


def test_variant_inherits_missing_tags_and_overrides_speed_and_index():
    data = actor_data()
    data.files["DATA/XML/VARIANTS.XML"] = b'''<Objects><Prop Name="Variant">
      <Variant_Of_Existing_Type>ACTOR</Variant_Of_Existing_Type>
      <Cinematic_Anim_Index>7</Cinematic_Anim_Index><Cinematic_Anim_Speed>2</Cinematic_Anim_Speed>
      </Prop></Objects>'''
    data.files["DATA/ART/MODELS/LAND_CINEMATIC_07.ALA"] = animation_bytes()
    actors = CinematicActors(data)
    assert actors.attachment_position("Variant", False, .5, (0., 0., 0.), 0.) == (5., 0., 0.)
    assert actors.file.endswith("_07.ALA")


@pytest.mark.parametrize("path", ["DATA/ART/MODELS/LAND.ALO", "DATA/ART/MODELS/LAND_CINEMATIC_00.ALA"])
@pytest.mark.parametrize("malformed", [False, True])
def test_missing_and_malformed_files_are_optional_with_reason(path, malformed):
    data = actor_data()
    if malformed:
        data.files[path] = b"bad data"
    else:
        del data.files[path]
    actors = CinematicActors(data)
    assert actors.bone_position("ACTOR", False, 0, (0., 0., 0.), 0.) is None
    assert path in actors.reason and actors.bone == ""


@pytest.mark.parametrize("xml", [b'<Objects><Prop Name="ACTOR"/></Objects>',
    b'<Objects><Prop Name="ACTOR"><Variant_Of_Existing_Type>ACTOR</Variant_Of_Existing_Type></Prop></Objects>',
    b'<Objects><Prop Name="ACTOR"><Land_Model_Name>LAND</Land_Model_Name><Scale_Factor>oops</Scale_Factor></Prop></Objects>'])
def test_bad_or_missing_type_tags_return_reason(xml):
    data = actor_data()
    data.files["DATA/XML/PROPS.XML"] = xml
    actors = CinematicActors(data)
    assert actors.bone_position("ACTOR", False, 0, (0., 0., 0.), 0.) is None
    assert actors.reason


def test_parsed_files_cached_by_filename_with_bounded_eviction():
    data = actor_data()
    actors = CinematicActors(data, cache_size=2)
    for frame in (0., 1., 2.):
        assert actors.bone_position("ACTOR", False, frame, (0., 0., 0.), 0.) is not None
    assert data.reads.count("DATA/ART/MODELS/LAND.ALO") == 1
    assert data.reads.count("DATA/ART/MODELS/LAND_CINEMATIC_00.ALA") == 1
    actors.bone_position("ACTOR", True, 0., (0., 0., 0.), 0.)
    assert len(actors._parsed) == 2
    actors.bone_position("ACTOR", False, 0., (0., 0., 0.), 0.)
    assert data.reads.count("DATA/ART/MODELS/LAND.ALO") == 2


def test_read_exists_only_data_uses_object_manifest_and_tolerant_xml():
    data = actor_data()
    data.files["DATA/XML/GAMEOBJECTFILES.XML"] = b'<Files><File>PROPS.XML</File></Files>'
    data.files["DATA/XML/PROPS.XML"] = b'<Objects><Prop Name="ACTOR"><Land_Model_Name>LAND</land_model_name></Prop></Objects>'
    class ReadExistsOnly:
        read = data.read
        exists = data.exists
    actors = CinematicActors(ReadExistsOnly())
    assert actors.bone_position("ACTOR", False, 0, (0., 0., 0.), 0.) == (3., 0., 0.)


def test_actor_types_follow_the_object_registry():
    """GAMEOBJECTFILES.XML's files in <File> order, the first registration
    winning (definitions.parsed_xml): FIRST.XML's ACTOR (the space model on
    land) beats PROPS.XML's, and a file in no <File> entry defines nothing."""
    data = actor_data()
    data.files["DATA/XML/GAMEOBJECTFILES.XML"] = b'<Files><File>FIRST.XML</File><File>PROPS.XML</File></Files>'
    data.files["DATA/XML/FIRST.XML"] = b'<Objects><Prop Name="ACTOR"><Land_Model_Name>SPACE</Land_Model_Name></Prop></Objects>'
    data.files["DATA/XML/UNLISTED.XML"] = b'<Objects><Prop Name="LOOSE"><Land_Model_Name>LAND</Land_Model_Name></Prop></Objects>'
    actors = CinematicActors(data)
    assert actors.bone_position("ACTOR", False, 0, (0., 0., 0.), 0.) is not None
    assert actors.file.startswith("DATA/ART/MODELS/SPACE")
    assert actors.bone_position("LOOSE", False, 0, (0., 0., 0.), 0.) is None
    assert actors.reason == "Actor type not found: LOOSE"
