"""The game's tactical camera table (E8): TACTICALCAMERAS.XML, read strictly."""
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tededit import tactical
from tededit.tactical import LAND_BUILTIN, SPACE_BUILTIN, distance_at, pitch_at

ROOT = Path(__file__).resolve().parents[1]

# The FoC file's values (report E8), with the shipped spline texts exactly.
LAND = {
    "Pitch_Default": "50", "Pitch_Min": "50", "Pitch_Max": "50", "Pitch_Per_Mouse_Unit": "0.0",
    "Fov_Default": "55.0", "Fov_Max": "55.0", "Fov_Min": "25.0",
    "Distance_Default": "460.0", "Distance_Max": "460.0", "Distance_Min": "170.0",
    "Distance_Per_Mouse_Unit": "100.0", "Use_Splines": "yes",
    "Pitch_Spline": "   0.0,27.0, 0.35,45.0, 1.0, 55.0, 1.1,55 ",
    "Distance_Spline": "0.0 170.0, 0.3, 220.0, 1.0, 460.0 ", "Spline_Steps": "15",
    "Location_Follows_Terrain": "1", "Min_Height_Above_Terrain": "20.0",
    "Near_Clip": "10.0", "Far_Clip": "7000.0", "Object_Fade_Begin": "1100.0f",
}
SPACE = {
    "Pitch_Default": "50", "Pitch_Min": "-10.0", "Pitch_Max": "85.0",
    "Fov_Default": "55.0", "Distance_Default": "1000.0", "Distance_Max": "1900.0",
    "Distance_Min": "200.0", "Distance_Per_Mouse_Unit": "500.0",
    "Location_Follows_Terrain": "0", "Near_Clip": "10.0", "Far_Clip": "7000.0",
    "Side_Bounds_Buffer": "-300.0f",
}


def block(name, fields):
    body = "".join(f"\t\t<{key}>{value}</{key}>  <!-- was {key} -->\n" for key, value in fields.items())
    return f'\t<TacticalCamera Name="{name}">\n\t\t<Unknown_Tag>x</Unknown_Tag>\n{body}\t</TacticalCamera>\n'


def xml(land=LAND, space=SPACE):
    return ('<?xml version="1.0"?>\n<!-- Pitch = 0 looks across the world -->\n<TacticalCameras>\n'
            + block("Land_Mode", land) + block("Space_Mode", space)
            + '\t<TacticalCamera Name="Unlocked"><Distance_Max>60000</Distance_Max></TacticalCamera>\n'
            + "</TacticalCameras>\n").encode("utf-8")


def data(content):
    return SimpleNamespace(read=lambda path: content)


def test_reads_the_shipped_file():
    seen = []
    source = SimpleNamespace(read=lambda path: seen.append(path) or xml())
    land, space = tactical.table(source, False), tactical.table(source, True)
    assert seen == ["DATA/XML/TACTICALCAMERAS.XML"] * 2
    assert land.source == space.source == "TACTICALCAMERAS.XML"
    assert replace(land, source=LAND_BUILTIN.source) == LAND_BUILTIN
    assert replace(space, source=SPACE_BUILTIN.source) == SPACE_BUILTIN
    # Tags and the mode name match case-insensitively.
    lower = xml().replace(b"TacticalCamera ", b"tacticalcamera ").replace(b"</TacticalCamera>", b"</tacticalcamera>")
    assert replace(tactical.table(data(lower.replace(b"Distance_Max", b"DISTANCE_MAX")), False),
                   source=LAND_BUILTIN.source) == LAND_BUILTIN
    # The EaW file starts the pitch spline at 17.
    eaw = tactical.table(data(xml(dict(LAND, Pitch_Spline="0.0,17.0, 0.35,45.0, 1.0, 55.0, 1.1,55"))), False)
    assert eaw.source == "TACTICALCAMERAS.XML" and pitch_at(eaw, 0) == 17


def test_builtin_tables_hold_the_foc_values():
    assert LAND_BUILTIN == tactical.TacticalTable(
        "land", 55., 170., 460., ((0., 170.), (.3, 220.), (1., 460.)),
        ((0., 27.), (.35, 45.), (1., 55.), (1.1, 55.)), 100 / 290, 20., True, 10., 7000.,
        "built-in (no game data)")
    assert SPACE_BUILTIN == tactical.TacticalTable(
        "space", 55., 200., 1900., ((0., 200.), (1., 1900.)), ((0., 50.), (1., 50.)),
        500 / 1700, 0., False, 10., 7000., "built-in (no game data)")
    assert tactical.table(None, False) == LAND_BUILTIN and tactical.table(None, True) == SPACE_BUILTIN


def test_spline_ends_and_between():
    assert pitch_at(LAND_BUILTIN, 0) == 27
    assert pitch_at(LAND_BUILTIN, 1) == 55
    assert pitch_at(LAND_BUILTIN, 0.35) == pytest.approx(45)
    assert distance_at(LAND_BUILTIN, 0) == 170
    assert distance_at(LAND_BUILTIN, 0.3) == pytest.approx(220)
    assert distance_at(LAND_BUILTIN, 1) == 460
    # Piecewise linear between the points (THEORY between the observed ends).
    assert pitch_at(LAND_BUILTIN, 0.175) == pytest.approx(36)
    for low, high in ((-1, 0), (2, 1)):
        assert pitch_at(LAND_BUILTIN, low) == pitch_at(LAND_BUILTIN, high)
        assert distance_at(LAND_BUILTIN, low) == distance_at(LAND_BUILTIN, high)
    for zoom in (-1, 0, 0.25, 0.5, 1, 2):
        assert pitch_at(SPACE_BUILTIN, zoom) == 50
        assert distance_at(SPACE_BUILTIN, zoom) == pytest.approx(200 + 1700 * min(max(zoom, 0), 1))
    assert isinstance(pitch_at(LAND_BUILTIN, 0.5), float) and isinstance(distance_at(LAND_BUILTIN, 0.5), float)


def test_no_splines_means_default_pitch_and_linear_distance():
    fields = {key: value for key, value in LAND.items() if key not in ("Pitch_Spline", "Distance_Spline")}
    for flag in ("no", "0", "false"):
        t = tactical.table(data(xml(dict(fields, Use_Splines=flag, Pitch_Default="42"))), False)
        assert t.source == "TACTICALCAMERAS.XML"
        assert pitch_at(t, 0) == pitch_at(t, 1) == 42
        assert (distance_at(t, 0), distance_at(t, 0.5), distance_at(t, 1)) == (170, 315, 460)
    # The splines count only when Use_Splines says yes, true or 1.
    for flag in ("Yes", "TRUE", "1"):
        t = tactical.table(data(xml(dict(LAND, Use_Splines=flag))), False)
        assert pitch_at(t, 0) == 27


class MegError(Exception):
    """Stands for the kernel's meg_format.MegError (a plain Exception)."""


def drop(fields, key):
    return {name: value for name, value in fields.items() if name != key}


FALLBACKS = [
    # (case, space, game data, words the reason names)
    ("no game data", False, None, "no game data"),
    ("read raises OSError", False, SimpleNamespace(read=lambda path: (_ for _ in ()).throw(FileNotFoundError(path))),
     "unreadable"),
    ("not XML", True, data(b"\x00\x01 not xml <"), "not XML"),
    ("no Land_Mode", False, data(xml().replace(b"Land_Mode", b"Lund_Mode")), "no Land_Mode"),
    ("no Space_Mode", True, data(xml().replace(b"Space_Mode", b"Spice_Mode")), "no Space_Mode"),
    # Each row breaks one rule only: the odd count and the unordered zooms still cover 0 to 1.
    ("odd spline count", False, data(xml(dict(LAND, Pitch_Spline="0 27, 0.35 45, 1 55, 1.1"))), "Pitch_Spline"),
    ("zooms not ascending", False, data(xml(dict(LAND, Distance_Spline="0 170, 0.3 220, 0.2 200, 1 460"))),
     "Distance_Spline"),
    ("spline stops at 0.9", False, data(xml(dict(LAND, Pitch_Spline="0 27, 0.35 45, 0.9 55"))), "Pitch_Spline"),
    ("Distance_Min 0", True, data(xml(space=dict(SPACE, Distance_Min="0"))), "Distance_Min"),
    ("Min above Max", True, data(xml(space=dict(SPACE, Distance_Min="2000"))), "Distance_Min"),
    ("pitch 85", False, data(xml(dict(LAND, Pitch_Spline="0 27, 0.35 45, 1 85"))), "pitch"),
    ("Pitch_Default 85", True, data(xml(space=dict(SPACE, Pitch_Default="85"))), "pitch"),
    ("Fov_Default 0", False, data(xml(dict(LAND, Fov_Default="0"))), "Fov_Default"),
    ("Near above Far", True, data(xml(space=dict(SPACE, Near_Clip="8000"))), "Near_Clip"),
    ("NaN", False, data(xml(dict(LAND, Distance_Per_Mouse_Unit="nan"))), "Distance_Per_Mouse_Unit"),
    ("infinite", True, data(xml(space=dict(SPACE, Far_Clip="inf"))), "Far_Clip"),
    ("NaN in a spline", False, data(xml(dict(LAND, Distance_Spline="0 170, nan 220, 1 460"))),
     "Distance_Spline"),
    ("empty field", True, data(xml(space=dict(SPACE, Distance_Max=""))), "Distance_Max"),
    ("missing field", False, data(xml(drop(LAND, "Near_Clip"))), "Near_Clip"),
    # Any other exception is a reason too (the read runs in UI slots): an
    # unknown encoding declaration, and a read that raises something else
    # (the kernel's MegError from a truncated archive).
    ("unknown encoding", False,
     data(xml().replace(b'<?xml version="1.0"?>', b'<?xml version="1.0" encoding="x-no-such-codec"?>')),
     "unknown encoding"),
    ("read raises another error", True, SimpleNamespace(read=lambda path: (_ for _ in ()).throw(MegError("truncated"))),
     "unreadable (MegError)"),
]
WHOLE_FILE = ("read raises OSError", "not XML", "unknown encoding", "read raises another error")


@pytest.mark.parametrize("case, space, gamedata, reason", FALLBACKS, ids=[row[0] for row in FALLBACKS])
def test_strict_read_falls_back_whole(case, space, gamedata, reason):
    t = tactical.table(gamedata, space)
    builtin = SPACE_BUILTIN if space else LAND_BUILTIN
    assert replace(t, source=builtin.source) == builtin
    assert t.source.startswith("built-in (") and reason in t.source
    if gamedata is not None:
        assert t.source.startswith("built-in (TACTICALCAMERAS.XML: ")
    # A broken Land_Mode leaves a sound Space_Mode read, and the other way round.
    if gamedata is not None and case not in WHOLE_FILE:
        assert tactical.table(gamedata, not space).source == "TACTICALCAMERAS.XML"


def test_wheel_step():
    assert LAND_BUILTIN.wheel_step == 100 / 290
    assert SPACE_BUILTIN.wheel_step == 500 / 1700
    # From zoom 1, one space notch in is 1400 (the report's ku_in1).
    assert distance_at(SPACE_BUILTIN, 1 - SPACE_BUILTIN.wheel_step) == pytest.approx(1400)


def test_import_loads_no_qt():
    code = "import sys\nimport tededit.tactical, tededit.camera_math\nprint('PySide6' in sys.modules)"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


# --- The z = 0 view footprint (Decision 6, E8) ---

def _prediction():
    """the design notes, loaded by path."""
    import importlib.util
    oracle = ROOT / "docs" / "audit" / "phase8-m11-camera-facts" / "footprint.py"
    # The audit evidence is not part of every checkout.
    if not oracle.is_file():
        pytest.skip(f"footprint oracle {oracle} is not in this checkout")
    spec = importlib.util.spec_from_file_location("m11_footprint", oracle)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.footprint


def _flat(height):
    """A stand-in map: a flat terrain ``height`` above z = 0, no bounds."""
    def bounds():
        return None
    return SimpleNamespace(heights=np.full((33, 33), float(height)), height_scale=1.0, playable_bounds=bounds)


def _measure(polygon):
    """(near width, far width, depth) of a yaw-0 footprint: corners far-left,
    far-right, near-right, near-left."""
    (fl, fr, nr, nl) = polygon
    return nr[0] - nl[0], fr[0] - fl[0], fl[1] - nl[1]


@pytest.mark.parametrize("table, height, ratio", [(LAND_BUILTIN, 144., 1.75), (SPACE_BUILTIN, 0., 1.97)])
def test_footprint_matches_the_report(table, height, ratio):
    """E8: the trapezoid footprint.py predicts (vfov mode, the plane one
    terrain height below the target) within 2 %."""
    from tededit.d3d.camera import hor_plus_vertical_deg
    size = (2564, 1384)
    camera = tactical.tactical_camera(tactical.TacticalState(500., 500., 0., 1.), table, _flat(height))
    assert camera.target[2] == pytest.approx(height)
    near, far, depth = _measure(tactical.footprint_polygon(camera, *size))
    predicted = _prediction()(distance_at(table, 1.), pitch_at(table, 1.), hor_plus_vertical_deg(55.),
                              size[0] / size[1], "vfov", height)
    (near_ground, near_width), (far_ground, far_width) = predicted["near"], predicted["far"]
    assert near == pytest.approx(near_width, rel=0.02)
    assert far == pytest.approx(far_width, rel=0.02)
    assert depth == pytest.approx(far_ground - near_ground, rel=0.02)
    assert far / near == pytest.approx(ratio, abs=0.02)


def test_footprint_follows_the_viewport_width():
    camera = tactical.tactical_camera(tactical.TacticalState(0., 0., 0., 1.), SPACE_BUILTIN, _flat(0.))
    narrow = _measure(tactical.footprint_polygon(camera, 1024, 768))
    wide = _measure(tactical.footprint_polygon(camera, 2048, 768))
    assert wide[2] == pytest.approx(narrow[2])
    assert wide[0] == pytest.approx(2 * narrow[0])
    assert wide[1] == pytest.approx(2 * narrow[1])


def test_footprint_refusals():
    from tededit.d3d.camera import EditorCamera
    below = EditorCamera((0., 0., -500.), 30., 0., 100., hor_plus=True)
    level = EditorCamera((0., 0., 100.), 0., 0., 300., hor_plus=True)
    for camera, reason in ((below, "the camera is not above the plane z = 0"),
                           (level, "the view reaches the horizon")):
        with pytest.raises(tactical.FootprintError, match=reason):
            tactical.footprint_polygon(camera, 800, 600)
    assert issubclass(tactical.FootprintError, ValueError)
    # The boundary: an eye exactly on z = 0 is not above it (refused before
    # the horizon test, though a level view would also reach the horizon).
    on_plane = EditorCamera((0., 0., 0.), 0., 0., 300., hor_plus=True)
    assert on_plane.eye[2] == 0.0
    with pytest.raises(tactical.FootprintError, match="the camera is not above the plane z = 0"):
        tactical.footprint_polygon(on_plane, 800, 600)
    # view_footprint reports them and never raises.
    sunk = _flat(-2000.)
    found = tactical.view_footprint(tactical.TacticalState(0., 0., 0., 1.), LAND_BUILTIN, sunk, (800, 600))
    assert found == tactical.Footprint((), None, "the camera is not above the plane z = 0")
    flat_table = replace(LAND_BUILTIN, pitch_spline=((0., 0.), (1., 0.)), min_height=0.)
    found = tactical.view_footprint(tactical.TacticalState(0., 0., 0., 1.), flat_table, _flat(100.), (800, 600))
    assert found == tactical.Footprint((), None, "the view reaches the horizon")


def test_inside_fraction_table():
    square = ((0., 0.), (10., 0.), (10., 10.), (0., 10.))
    assert tactical.polygon_area(square) == 100.
    assert tactical.polygon_area(square[::-1]) == 100.
    cases = [
        (((-5., -5.), (20., 20.)), 1.0),       # wholly inside
        (((30., 30.), (40., 40.)), 0.0),       # wholly outside
        (((5., -5.), (20., 20.)), 0.5),        # half over an edge
        (((20., 20.), (5., -5.)), 0.5),        # reversed corners
        (((20., -5.), (5., 20.)), 0.5),        # mixed corners
    ]
    for playable, expected in cases:
        assert tactical.inside_fraction(square, playable) == pytest.approx(expected, abs=1e-9), playable
    # Through view_footprint: no bounds, a bounds read that raises, and real bounds.
    state = tactical.TacticalState(0., 0., 0., 1.)
    for document in (_flat(0.), SimpleNamespace(heights=None, height_scale=1., playable_bounds=_raises)):
        found = tactical.view_footprint(state, SPACE_BUILTIN, document, (1920, 1080))
        assert len(found.polygon) == 4
        assert found.inside is None and found.reason == "the map stores no playable bounds"
    bounded = SimpleNamespace(heights=None, height_scale=1., playable_bounds=lambda: ((0., -10000.), (10000., 10000.)))
    found = tactical.view_footprint(state, SPACE_BUILTIN, bounded, tactical.CHECK_SIZE)
    assert found.inside == pytest.approx(0.5) and found.reason == ""
    assert tactical.CHECK_SIZE == (1920, 1080) and tactical.MIN_INSIDE == 0.5


def _raises():
    raise ValueError("unreadable corner")


# minimap._clip from base ac4fbf6, recorded before the move (inputs, outputs).
CLIP_RECORDING = [
    (([(0., 1.), (3., 0.), (4., 3.), (1., 4.)], (0., 0., 4., 4.)),      # a vertex on every edge
     [(0.0, 1.0), (3.0, 0.0), (4.0, 3.0), (1.0, 4.0)]),
    (([(-2., -2.), (2., -1.), (1.5, 2.5), (-1., 1.)], (0., 0., 4., 4.)),
     [(0.0, 0.0), (1.8571428571428572, 0.0), (1.5, 2.5), (0.0, 1.6)]),
    (([(10., 10.), (12., 10.), (11., 12.)], (0., 0., 4., 4.)), []),
    (([(-1., 2.), (5., -1.), (6., 5.), (2., 6.)], (0., 0., 4., 4.)),
     [(0.5, 4.0), (0.0, 3.3333333333333335), (0.0, 1.5), (3.0, 0.0), (4.0, 0.0), (4.0, 4.0)]),
    (([(0.5, -3.), (3.5, -3.), (5., 7.), (-1., 7.)], (-1., 0., 3., 2.5)),
     [(-0.32500000000000007, 2.5), (0.04999999999999982, 0.0), (3.0, 0.0), (3.0, 2.5)]),
]


def test_clip_moved_unchanged():
    for (polygon, bounds), expected in CLIP_RECORDING:
        assert [tuple(float(v) for v in point) for point in tactical.clip_to_rect(polygon, bounds)] == expected
    text = (ROOT / "tededit" / "ui" / "minimap.py").read_text(encoding="utf-8")
    assert "def _clip" not in text and "clip_to_rect" in text
