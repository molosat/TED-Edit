"""Sky dome resolution, placement, cameras and constants (pass43), headless."""

import math

import numpy as np
import pytest

from tededit.d3d import sky
from tededit.d3d.terrain_lighting import sph_matrices, terrain_lighting
from test_alo import sky_alo
from test_settings import settings_map  # noqa: F401  (a map with every land field)

LAND_XML = b"""<?xml version="1.0"?>
<LandPrimarySkydomes>
  <LandPrimarySkydome Name="Evening_Desert_Sky">
    <Land_Model_Name>w_sky_test.alo</Land_Model_Name>
    <Scale_Factor>1.0</Scale_Factor>
    <Layer_Z_Adjust>12.5</Layer_Z_Adjust>
    <In_Background>no</In_Background>
  </LandPrimarySkydome>
  <LandPrimarySkydome Name="Other"><Land_Model_Name>other.alo</Land_Model_Name></LandPrimarySkydome>
</LandPrimarySkydomes>"""
SPACE_XML = b"""<SpaceSecondarySkydomes>
  <SpaceSecondarySkydome Name="Star_Backdrop">
    <Space_Model_Name>w_sky_test.alo</Space_Model_Name>
    <Scale_Factor>25.0</Scale_Factor><In_Background>yes</In_Background>
    <Sort_Order_Adjust>-1</Sort_Order_Adjust>
  </SpaceSecondarySkydome>
</SpaceSecondarySkydomes>"""


class FakeGameData:
    def __init__(self, files):
        self.files = {k.upper().replace("\\", "/"): v for k, v in files.items()}

    def exists(self, path):
        return path.upper().replace("\\", "/") in self.files

    def read(self, path):
        try:
            return self.files[path.upper().replace("\\", "/")]
        except KeyError:
            raise FileNotFoundError(path) from None

    def list(self, glob="DATA/*"):
        import fnmatch
        return sorted(p for p in self.files if fnmatch.fnmatchcase(p, glob.upper()))


def game_files(**extra):
    files = {"DATA/XML/LANDPRIMARYSKYDOMES.XML": LAND_XML, "DATA/XML/MODS_SKIES.XML": SPACE_XML,
             "DATA/ART/MODELS/W_SKY_TEST.ALO": sky_alo(),
             "DATA/ART/TEXTURES/W_SKY.DDS": b"sky", "DATA/ART/TEXTURES/W_CLOUDS.TGA": b"clouds",
             "DATA/ART/TEXTURES/W_SUN.DDS": b"sun"}
    files.update(extra)
    return FakeGameData(files)


def settings(kind="land", names=("EVENING_DESERT_SKY", ""), angles=((0., 0.), (0., 0.)), clear=(.7, .73, .85)):
    return sky.SkySettings(kind, 0, names, angles, clear)


def test_dome_types_resolve_case_insensitively_with_their_fields():
    types = sky.parse_dome_types(LAND_XML, "LandPrimarySkydome", 0, "LAND_MODEL_NAME")
    dome = types["evening_desert_sky"]
    assert (dome.model, dome.scale, dome.layer_z, dome.in_background) == ("w_sky_test.alo", 1., 12.5, False)
    gamedata = game_files()
    assert sky.find_dome_type(gamedata, "land", 0, "EVENING_DESERT_SKY").name == "Evening_Desert_Sky"
    # Without a GAMEOBJECTFILES.XML every XML file counts (definitions.py's fallback).
    space = sky.find_dome_type(gamedata, "space", 1, "star_backdrop")
    assert (space.scale, space.in_background, space.sort_order) == (25., True, -1)
    assert sky.find_dome_type(gamedata, "land", 1, "EVENING_DESERT_SKY") is None


def test_assets_load_models_and_textures_and_report_failures():
    request = sky.SkyRequest("land", ("EVENING_DESERT_SKY", "NO_SUCH_SKY"))
    assets = sky.load_sky_assets(game_files(), request)
    assert assets.types[0].name == "Evening_Desert_Sky" and assets.types[1] is None
    assert set(assets.models) == {"W_SKY_TEST.ALO"}
    assert assets.textures == {"w_sky.tga": b"sky", "w_clouds.tga": b"clouds", "w_sun.tga": b"sun"}
    assert any("NO_SUCH_SKY" in f for f in assets.failures)
    gamedata = game_files()
    del gamedata.files["DATA/ART/TEXTURES/W_SUN.DDS"]
    assert any("W_Sun.tga" in f for f in sky.load_sky_assets(gamedata, request).failures)
    assert sky.load_sky_assets(gamedata, None).types == (None, None)


def test_items_place_meshes_by_bone_and_mark_billboards():
    assets = sky.load_sky_assets(game_files(), sky.SkyRequest("land", ("EVENING_DESERT_SKY", "")))
    items, failures = sky.sky_items(assets)
    assert not failures
    assert [(Path_stem(i.shader), i.billboard, i.transparent) for i in items] == [
        ("Skydome", False, False), ("MeshAdditive", True, True)]
    assert items[0].fvf == 338 and items[1].fvf == 274
    assert items[1].distance == pytest.approx(4000)
    np.testing.assert_allclose(items[0].bone[3, :3], (0, 0, 360))


def Path_stem(name):
    from pathlib import Path
    return Path(name).stem


def test_land_position_is_half_the_terrain_box_including_zero():
    heights = np.zeros((249, 249), dtype=np.float32)
    heights[3, 4], heights[5, 6] = -10., 50.5
    np.testing.assert_allclose(sky.dome_position("land", heights, 2.), (2490, 2490, 32.25))
    flat = np.full((40, 30), 7., dtype=np.float32)  # the box includes z = 0
    np.testing.assert_allclose(sky.dome_position("land", flat), (300, 400, 3.5))
    np.testing.assert_allclose(sky.dome_position("space", heights, 4.), (0, 0, 4))


def test_naboo_world_matches_the_observed_frame():
    """OBSERVED (editor trace): m_world rows (0,1,0), (-1,0,0), (0,0,1),
    translation (2490, 2490.00024, 592.256), from the GeoSphere01 bone."""
    bone = np.eye(4)
    bone[3, :3] = (0.000305175781, -1.17579084e-05, 360.493683)
    obj = sky.dome_object((2490., 2490., 231.7627), 0., 0., 1.)
    world = bone @ obj
    np.testing.assert_allclose(world[:3, :3], ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), atol=1e-12)
    np.testing.assert_allclose(world[3, :3], (2490.0000118, 2490.000305, 592.25638), atol=1e-4)


def test_rotation_order_and_degrees():
    # Ice's dome1_z 128 rotates the dome by 90 + 128 degrees (OBSERVED).
    a = math.radians(218)
    np.testing.assert_allclose(sky.dome_object((0, 0, 0), 0., 128.)[:3, :3],
                               ((math.cos(a), math.sin(a), 0), (-math.sin(a), math.cos(a), 0), (0, 0, 1)),
                               atol=1e-12)
    # Column-vector Rz(z) Rx(tilt) Rz(90): local +x goes to +y, then tilts about x.
    m = sky.dome_object((0, 0, 0), 30., 0., 2.)
    np.testing.assert_allclose(np.array((1., 0, 0)) @ m[:3, :3], (0, 2 * math.cos(math.radians(30)),
                                                                2 * math.sin(math.radians(30))), atol=1e-12)


def test_billboard_faces_the_eye_from_along_the_sun():
    eye = np.array((100., 200., 300.))
    sun = np.array((.3, -.4, .866))
    view = np.eye(4)
    view[:3, :3] = ((1, 0, 0), (0, .6, -.8), (0, .8, .6))
    world = sky.billboard_world(eye, sun, view, 4000.)
    unit = sun / np.linalg.norm(sun)
    np.testing.assert_allclose(world[1, :3], -unit)
    np.testing.assert_allclose(world[3, :3], eye + 4000 * unit)
    np.testing.assert_allclose(world[:3, :3] @ world[:3, :3].T, np.eye(3), atol=1e-12)
    assert abs(world[0, :3] @ view[:3, 1]) < 1e-12  # right is perpendicular to the view's up


def test_cube_cameras_match_the_observed_faces():
    np.testing.assert_allclose(sky.cube_projection(), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, -1.001001, -1),
                                                       (0, 0, -10.0100098, 0)), rtol=1e-6)
    views = sky.cube_views()
    looks = [-(np.linalg.inv(v)[2, :3]) for v in views]  # RH: the camera looks down -z
    np.testing.assert_allclose(looks, ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)),
                               atol=1e-12)


def test_cube_and_main_worlds():
    assets = sky.load_sky_assets(game_files(), sky.SkyRequest("land", ("EVENING_DESERT_SKY", "")))
    items, _ = sky.sky_items(assets)
    heights = np.zeros((10, 10), dtype=np.float32)
    s = settings(angles=((0., 30.), (0., 0.)))
    # The cube draws the bone transform only (DECOMPILED FUN_1401e9d90).
    np.testing.assert_allclose(sky.item_world(items[0], s, heights, cube=True), items[0].bone)
    main = sky.item_world(items[0], s, heights, np.zeros(3), np.eye(4), (0, 0, 1))
    np.testing.assert_allclose(main[3, :3], (100, 100, 360 + 12.5), atol=1e-4)
    # The cube's billboard sits around the origin.
    view = sky.cube_views()[4]
    world = sky.item_world(items[1], s, heights, None, view, (0, 0, 1), cube=True)
    np.testing.assert_allclose(world[3, :3], (0, 0, 4000))


def test_light_contexts():
    lighting = terrain_lighting(None)
    colour, intensity, direction = lighting.sun
    np.testing.assert_allclose(sky.sky_sph(lighting, "main"), lighting.constants["m_sphAll"])
    fills = [(np.asarray(c), np.asarray(d)) for c, d in lighting.fills]
    np.testing.assert_allclose(sky.sky_sph(lighting, "cube"),
                               sph_matrices(fills + [(np.asarray(colour) * .5, np.asarray(direction))],
                                            lighting.ambient), rtol=1e-6)
    np.testing.assert_allclose(sky.sky_sph(lighting, "background"),
                               sph_matrices([(np.asarray(colour) * intensity, np.asarray(direction))],
                                            lighting.ambient), rtol=1e-6)
    # The scene's own SH is the same projection with the fills and full sun.
    np.testing.assert_allclose(sph_matrices(fills + [(np.asarray(colour) * intensity, np.asarray(direction))],
                                            lighting.ambient), lighting.constants["m_sphAll"], rtol=1e-5)


def test_engine_constants_and_material_values():
    lighting = terrain_lighting(None)
    world = np.eye(4)
    world[3, :3] = (1, 2, 3)
    view, projection = np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)
    values = sky.engine_constants(world, view, projection, (4, 5, 6), 1.5, sky.sky_sph(lighting, "main"), lighting)
    np.testing.assert_allclose(values["WORLDVIEWPROJECTION"][3, :3], (1, 2, 3))
    assert values["TIME"].tolist() == [1.5] and values["LIGHT_SCALE"].tolist() == [1, 1, 1, 1]
    assert values["EYE_POSITION"].tolist() == [4, 5, 6, 1]
    np.testing.assert_allclose(values["DIR_LIGHT_VEC_0"], lighting.constants["m_light0Vector"])
    from tededit.alo import Param
    out = sky.material_values((Param("float", "CloudScale", 5.), Param("float4", "Emissive", (.5, .5, .5, 0)),
                               Param("float3", "Color", (1, 1, 1)), Param("texture", "BaseTexture", "x.tga")))
    assert [(n, k) for n, k, _ in out] == [("CloudScale", "float"), ("Emissive", "vector"), ("Color", "vector")]
    assert out[2][2].tolist() == [1, 1, 1, 0]


def test_settings_without_a_document():
    assert sky.sky_settings(None) is None
    assert settings().request == sky.SkyRequest("land", ("EVENING_DESERT_SKY", ""))


def _registry(*files):
    return b"<GameObjectFiles>" + b"".join(b"<File>%s</File>" % f for f in files) + b"</GameObjectFiles>"


def test_domes_follow_the_object_registry():
    """The editor finds a dome by name in the GameObject type manager
    (FUN_1402791f0), so the first registration wins and an unlisted file
    defines nothing (the FotR case: FoC's LandPrimarySkydomes.xml kept but
    unlisted). MODS_SKIES.XML is registered first here and its
    Evening_Desert_Sky wins over the canonical file's."""
    first = LAND_XML.replace(b"<Scale_Factor>1.0</Scale_Factor>", b"<Scale_Factor>3.0</Scale_Factor>")
    gamedata = game_files(**{"DATA/XML/MODS_SKIES.XML": first,
                             "DATA/XML/GAMEOBJECTFILES.XML": _registry(b"Mods_Skies.xml", b"LandPrimarySkydomes.xml")})
    assert sky.find_dome_type(gamedata, "land", 0, "evening_desert_sky").scale == 3.
    gamedata.files["DATA/XML/GAMEOBJECTFILES.XML"] = _registry(b"LandPrimarySkydomes.xml", b"Mods_Skies.xml")
    assert sky.find_dome_type(gamedata, "land", 0, "evening_desert_sky").scale == 1.
    # Unlisted: the canonical file is still on disk but no longer registered.
    gamedata.files["DATA/XML/GAMEOBJECTFILES.XML"] = _registry(b"Absent.xml", b"Mods_Skies.xml")
    gamedata.files["DATA/XML/MODS_SKIES.XML"] = SPACE_XML
    assert sky.find_dome_type(gamedata, "land", 0, "EVENING_DESERT_SKY") is None
    assert sky.find_dome_type(gamedata, "space", 1, "STAR_BACKDROP").scale == 25.
    assert any("not a LandPrimarySkydome" in f for f in sky.load_sky_assets(
        gamedata, sky.SkyRequest("land", ("EVENING_DESERT_SKY", ""))).failures)


def test_a_dome_name_won_by_another_category_is_no_dome():
    """The first registration of the name is a prop: the category check
    keeps it out, whatever a later file registers."""
    prop = b'<Props><Prop Name="Evening_Desert_Sky"><Land_Model_Name>p.alo</Land_Model_Name></Prop></Props>'
    gamedata = game_files(**{"DATA/XML/PROPS.XML": prop,
                             "DATA/XML/GAMEOBJECTFILES.XML": _registry(b"Props.xml", b"LandPrimarySkydomes.xml")})
    assert sky.find_dome_type(gamedata, "land", 0, "EVENING_DESERT_SKY") is None
    gamedata.files["DATA/XML/GAMEOBJECTFILES.XML"] = _registry(b"LandPrimarySkydomes.xml", b"Props.xml")
    assert sky.find_dome_type(gamedata, "land", 0, "EVENING_DESERT_SKY").name == "Evening_Desert_Sky"


def test_sky_settings_read_a_real_document(settings_map):
    """sky_settings on a MapDocument (a later change: a helper rename once broke
    it while every sky test passed a stub; the 3D view, render_capture and
    the sky scene all call it with the document)."""
    doc, _raw = settings_map
    assert doc.set_field("env.skydome_primary", {"env": 1}, "EVENING_DESERT_SKY")
    assert doc.set_field("env.dome1_tilt", {"env": 1}, -37.25)
    settings = sky.sky_settings(doc, 1)
    assert settings.kind == "land" and settings.env == 1
    assert settings.names[0] == "EVENING_DESERT_SKY"
    assert settings.angles[0][0] == -37.25
    assert sky.sky_settings(doc) is not None      # the current environment, read from the map
    assets = sky.load_sky_assets(game_files(), settings.request)
    assert assets.types[0].name == "Evening_Desert_Sky"


def test_an_earlier_file_naming_the_dome_in_a_comment_is_passed_over():
    """a registered file whose only mention of the name is a
    comment has no children; it must be read as empty, not iterated."""
    comment = b"<Props><!-- Evening_Desert_Sky is defined in LandPrimarySkydomes.xml --></Props>"
    gamedata = game_files(**{"DATA/XML/A.XML": comment,
                             "DATA/XML/GAMEOBJECTFILES.XML": _registry(b"A.xml", b"LandPrimarySkydomes.xml")})
    assert sky.find_dome_type(gamedata, "land", 0, "EVENING_DESERT_SKY").name == "Evening_Desert_Sky"


def test_dome_lookup_equals_the_shared_parse_for_every_name():
    """the dome is the shared parse's winner for every name,
    whatever the bytes look like: UTF-16, an entity in the name, non-ASCII
    case, a comment, a reference-only file, duplicates within and across
    files and a listed file that is missing."""
    from tededit import definitions as defs

    def dome(name, scale):
        return f'<LandPrimarySkydome Name="{name}"><Land_Model_Name>w_sky_test.alo</Land_Model_Name>' \
               f'<Scale_Factor>{scale}</Scale_Factor></LandPrimarySkydome>'

    utf16 = ('<?xml version="1.0" encoding="UTF-16"?><LandPrimarySkydomes>'
             + dome("Wide_Sky", 1) + dome("Été_Sky", 2) + "</LandPrimarySkydomes>").encode("utf-16")
    entity = ("<LandPrimarySkydomes>" + dome("Amp&amp;Sky", 3) + dome("Wide_Sky", 9)
              + "<!-- Late_Sky --></LandPrimarySkydomes>").encode()
    refs = (b'<Props><Prop Name="Some_Prop"><Variant_Of_Existing_Type>Late_Sky</Variant_Of_Existing_Type>'
            b'</Prop><Prop Name="Prop_Sky"/></Props>')
    late = ("<LandPrimarySkydomes>" + dome("Late_Sky", 4) + dome("été_sky", 5) + dome("Late_Sky", 6)
            + dome("Amp&amp;Sky", 7) + dome("Prop_Sky", 8) + "</LandPrimarySkydomes>").encode("cp1252")
    gamedata = game_files(**{"DATA/XML/U16.XML": utf16, "DATA/XML/ENT.XML": entity, "DATA/XML/REFS.XML": refs,
                             "DATA/XML/LATE.XML": late,
                             "DATA/XML/GAMEOBJECTFILES.XML": _registry(b"Gone.xml", b"U16.xml", b"Ent.xml",
                                                                       b"Refs.xml", b"Late.xml", b"Ent.xml")})
    parsed = defs._parse(gamedata)
    assert parsed.missing == ("DATA/XML/GONE.XML",)
    names = set(parsed.definitions) | {"NO_SUCH_SKY"}
    assert {"WIDE_SKY", "ÉTÉ_SKY", "AMP&SKY", "LATE_SKY", "PROP_SKY", "SOME_PROP"} <= names
    for name in names:
        element = parsed.definitions.get(name)
        expected = (None if element is None or element.tag != "LandPrimarySkydome"
                    else (element.attrib["Name"], float(next(c.text for c in element.children
                                                             if c.tag == "Scale_Factor"))))
        for spelling in (name, name.lower()):
            found = sky.find_dome_type(gamedata, "land", 0, spelling)
            assert (found and (found.name, found.scale)) == expected or (found is None and expected is None), name
    assert sky.find_dome_type(gamedata, "land", 0, "wide_sky").scale == 1.       # UTF-16 file first
    assert sky.find_dome_type(gamedata, "land", 0, "amp&sky").scale == 3.
    assert sky.find_dome_type(gamedata, "land", 0, "PROP_SKY") is None             # first registration a Prop


def test_both_slots_resolve_in_one_pass_that_stops_at_the_last_name():
    """load_sky_assets looks both names up in one walk of the registry, and
    the walk ends at the last name's first registration: later files are
    never read (the sky does not wait on the whole definitions parse)."""
    secondary = (b'<LandSecondarySkydomes><LandSecondarySkydome Name="Rings"><Land_Model_Name>w_sky_test.alo'
                 b'</Land_Model_Name></LandSecondarySkydome></LandSecondarySkydomes>')
    gamedata = game_files(**{"DATA/XML/SECONDARY.XML": secondary, "DATA/XML/LATER.XML": b"<Props/>",
                             "DATA/XML/GAMEOBJECTFILES.XML": _registry(b"LandPrimarySkydomes.xml", b"Secondary.xml",
                                                                       b"Later.xml")})
    reads = []
    read = gamedata.read
    gamedata.read = lambda path: reads.append(path.upper()) or read(path)
    assets = sky.load_sky_assets(gamedata, sky.SkyRequest("land", ("EVENING_DESERT_SKY", "rings")))
    assert [t.name for t in assets.types] == ["Evening_Desert_Sky", "Rings"]
    assert "DATA/XML/LATER.XML" not in reads
    assert sky.find_dome_types(gamedata, "land", ("", "RINGS"))[0] is None
