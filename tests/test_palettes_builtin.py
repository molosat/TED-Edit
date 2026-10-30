"""The read-only built-in space palettes (Phase 8 M9 verification criteria, Decision 5; X9)."""

from tededit import palettes_builtin
from tededit.palette import WEIGHT_MAX, WEIGHT_MIN, Palette

# Decision 5's table: the EaW plus FoC shipped counts, scaled so the most
# common type is 100 and rounded.
TABLE = {
    "Asteroid rocks (built-in)": (("Asteroid Small", 42), ("Asteroid Medium", 42), ("Asteroid Large", 95),
                                  ("Asteroid Huge", 100)),
    "Asteroid fields (built-in)": (("Asteroid Field Small", 66), ("Asteroid Field Medium", 85),
                                   ("Asteroid Field Large", 100)),
    "Space junk (built-in)": (("Space_Junk_Small", 100), ("Space_Junk_Medium", 77), ("Space_Junk_Large", 95)),
    "Nebulae (built-in)": (("Nebula Small", 45), ("Nebula Medium", 77), ("Nebula Large", 100),
                           ("Nebula Huge", 81), ("Nebula Friggin Huge", 81)),
    "Ion nebulae (built-in)": (("Nebula Small Ion", 15), ("Nebula Medium Ion", 88), ("Nebula Large Ion", 100),
                               ("Nebula Huge Ion", 63), ("Nebula Friggin Huge Ion", 23)),
}


def test_table():
    assert list(palettes_builtin.BUILTINS) == list(TABLE)
    assert {name: palette.entries for name, palette in palettes_builtin.BUILTINS.items()} == TABLE
    assert palettes_builtin.names() == tuple(TABLE)
    for name, palette in palettes_builtin.BUILTINS.items():
        assert isinstance(palette, Palette), name
        assert Palette(palette.entries) == palette                  # a valid palette
        assert all(WEIGHT_MIN <= weight <= WEIGHT_MAX for _type, weight in palette.entries)
        assert max(weight for _type, weight in palette.entries) == 100
        assert Palette.from_text(palette.to_text()) == palette    # G28's text format holds it


def test_is_builtin_casefold():
    assert palettes_builtin.is_builtin("asteroid ROCKS (built-in)")
    assert not palettes_builtin.is_builtin("Asteroid rocks")
    assert not palettes_builtin.is_builtin("")
    assert palettes_builtin.get("ION NEBULAE (BUILT-IN)") is palettes_builtin.BUILTINS["Ion nebulae (built-in)"]
    assert palettes_builtin.get("Asteroid rocks") is None
    assert palettes_builtin.canonical("space JUNK (built-in)") == "Space junk (built-in)"
    assert palettes_builtin.canonical("Mine") is None
