"""Closest catalogue names for agent refusals; never resolves or writes templates."""
from __future__ import annotations

from collections.abc import Iterable
from difflib import get_close_matches

from tededit.templates import TemplateProvider

MAX_CLOSEST_TYPES = 5


def closest_types(provider: TemplateProvider, name: str, limit: int = MAX_CLOSEST_TYPES) -> list[str]:
    return closest_names((choice.name for choice in provider.choices()), name, limit)


def closest_names(catalogue: Iterable[str], name: str, limit: int = MAX_CLOSEST_TYPES) -> list[str]:
    names: dict[str, str] = {candidate.casefold(): candidate for candidate in catalogue}
    matches: list[str] = get_close_matches(name.casefold(), sorted(names),
                                         n=max(1, min(limit, MAX_CLOSEST_TYPES)), cutoff=0.)
    return [names[match] for match in matches] if limit > 0 else []
