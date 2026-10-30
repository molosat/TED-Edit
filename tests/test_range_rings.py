"""Object range rings (Phase 8 X8, M8 Decision 4), Qt-free: which objects
get a ring, in the editor's order (its object list, last first)."""

from collections import namedtuple

from tededit import range_rings
from tededit.d3d import overlay_scene

Obj = namedtuple("Obj", "objectid type_crc position")
Type = namedtuple("Type", "range_radius")

OBJECTS = (Obj(11, 0xA, (10.0, 20.0, 1.0)), Obj(12, 0xB, (30.0, 40.0, 2.0)), Obj(13, 0xA, (50.0, 60.0, 3.0)),
           Obj(14, 0xC, (70.0, 80.0, 4.0)), Obj(15, 0xD, (90.0, 95.0, 5.0)))


def test_rings_order_and_filters():
    radii = {0xA: 100.0, 0xB: 250.0, 0xC: 0.0}          # 0xD unknown, 0xC no range
    assert range_rings.rings(OBJECTS, radii) == (((50.0, 60.0, 3.0), 100.0), ((30.0, 40.0, 2.0), 250.0),
                                                 ((10.0, 20.0, 1.0), 100.0))
    assert range_rings.rings(OBJECTS, radii, hidden=frozenset({13})) == (((30.0, 40.0, 2.0), 250.0),
                                                                        ((10.0, 20.0, 1.0), 100.0))
    assert range_rings.rings(OBJECTS, radii, ids=frozenset({11, 14})) == (((10.0, 20.0, 1.0), 100.0),)
    assert range_rings.rings(OBJECTS, radii, ids=frozenset()) == ()
    assert range_rings.rings((), radii) == () and range_rings.rings(None, radii) == ()


def test_d3d_rings_unchanged():
    """overlay_scene.object_rings keeps the editor's order (the record at
    base: reversed objects, types with a positive range only)."""
    types = {0xA: Type(100.0), 0xB: Type(250.0), 0xC: Type(0.0), 0xD: None}
    assert overlay_scene.object_rings(OBJECTS, types) == (((50.0, 60.0, 3.0), 100.0), ((30.0, 40.0, 2.0), 250.0),
                                                          ((10.0, 20.0, 1.0), 100.0))
