"""Read-only built-in space palettes (Phase 8 M9 Decision 5; X9).

The weights are the EaW plus FoC shipped counts of each type, scaled so the
most common type of a palette is 100 and rounded. A built-in is never
written to QSettings: a user key that happens to carry a built-in's name is
left untouched and is never read while the built-in has that name. Qt-free.
"""

from .palette import Palette

BUILTINS: dict[str, Palette] = {
    "Asteroid rocks (built-in)": Palette((
        ("Asteroid Small", 42), ("Asteroid Medium", 42), ("Asteroid Large", 95), ("Asteroid Huge", 100))),
    "Asteroid fields (built-in)": Palette((
        ("Asteroid Field Small", 66), ("Asteroid Field Medium", 85), ("Asteroid Field Large", 100))),
    "Space junk (built-in)": Palette((
        ("Space_Junk_Small", 100), ("Space_Junk_Medium", 77), ("Space_Junk_Large", 95))),
    "Nebulae (built-in)": Palette((
        ("Nebula Small", 45), ("Nebula Medium", 77), ("Nebula Large", 100), ("Nebula Huge", 81),
        ("Nebula Friggin Huge", 81))),
    "Ion nebulae (built-in)": Palette((
        ("Nebula Small Ion", 15), ("Nebula Medium Ion", 88), ("Nebula Large Ion", 100),
        ("Nebula Huge Ion", 63), ("Nebula Friggin Huge Ion", 23))),
}

_BY_KEY = {name.casefold(): name for name in BUILTINS}


def names() -> tuple[str, ...]:
    """The built-in names, in the table's order."""
    return tuple(BUILTINS)


def canonical(name) -> str | None:
    """The built-in's own spelling of ``name`` (casefold match), or None."""
    return _BY_KEY.get(str(name).casefold())


def is_builtin(name) -> bool:
    return canonical(name) is not None


def get(name) -> Palette | None:
    key = canonical(name)
    return None if key is None else BUILTINS[key]
