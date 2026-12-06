"""Small metadata-only matcher shared by the palette and registry."""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .schema import Registry


@dataclass(frozen=True)
class SearchEntry:
    kind: str
    id: str
    label: str
    alias: str | None
    score: float


def fuzzy_score(query: str, text: str) -> float | None:
    """Case-insensitive subsequences, favouring word starts and adjacent runs."""
    query, text = query.strip().casefold(), text.casefold()
    if not query:
        return 0.0
    previous = {}
    for number, char in enumerate(query):
        current = {}
        best_prefix = None
        for index, candidate in enumerate(text):
            if number and index - 1 in previous:
                score = previous[index - 1] + (index - 1) * .1
                best_prefix = score if best_prefix is None else max(best_prefix, score)
            if candidate != char:
                continue
            start = index == 0 or not text[index - 1].isalnum()
            bonus = 10.0 + (12.0 if start else 0.0)
            if number == 0:
                current[index] = bonus - index * .1
            elif best_prefix is not None:
                score = best_prefix - (index - 1) * .1
                if index - 1 in previous:
                    score = max(score, previous[index - 1] + 8.0)
                current[index] = score + bonus
        if not current:
            return None
        previous = current
    return max(previous.values()) - len(text) * .01


def search_registry(registry: Registry, text: str, limit: int = 50) -> list[SearchEntry]:
    """Only labels/aliases and already-held slot names; never evaluate commands.

    Availability belongs to execution. In particular, opening or filtering a
    palette must not ask a document to serialize, stage, or read environment.
    """
    def entry(kind: str, identity: str, label: str, alias: str | None = None) -> SearchEntry | None:
        label = label.replace("&", "")
        primary = fuzzy_score(text, label)
        secondary = fuzzy_score(text, alias) if alias else None
        if primary is not None:
            return SearchEntry(kind, identity, label, alias, 1000.0 + primary)
        if secondary is not None:
            return SearchEntry(kind, identity, label, alias, secondary)
        return None

    found = [entry("command", cid, command.label, command.legacy_alias)
             for cid, (_, command) in registry.commands()]
    # Slot labels already live on the configured document. No staging, byte
    # previews, type catalogues or environment providers enter this path.
    try:
        controller, setting = registry.setting("texture.slot")
    except ValueError:
        pass
    else:
        found.extend(entry("texture", str(choice.value), choice.label)
                     for choice in setting.choice_list(controller))
    return sorted((item for item in found if item is not None),
                  key=lambda item: (-item.score, item.label.casefold(), item.id))[:max(0, limit)]
