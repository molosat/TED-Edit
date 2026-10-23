"""Gameplay markers (Phase 7 W6). verification criteria holds only the Team_NN name rules."""

import re

TEAM_PATTERN = re.compile(r"^Team_(\d\d)_", re.IGNORECASE)


def team_of(name):
    """The team of a ``Team_NN_<kind>`` type name (case-insensitive), or None."""
    match = TEAM_PATTERN.match(name or "")
    return int(match.group(1)) if match else None


def team_type(name, team):
    """``name`` with its Team_NN prefix renumbered to ``team``; the prefix
    keeps its original case."""
    match = TEAM_PATTERN.match(name)
    if match is None:
        raise ValueError(f"{name} is not a Team_NN type")
    if not 0 <= int(team) <= 99:
        raise ValueError("team must be 00 to 99")
    return f"{name[:match.start(1)]}{int(team):02d}{name[match.end(1):]}"
