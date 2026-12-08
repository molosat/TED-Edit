"""Group placement type names by suffix and order the offered variants.
Names only: it reads no XML and never changes the placement choice itself."""

import re
from collections.abc import Iterable

# A variant suffix is a trailing digit run, one letter after `_` or a digit, or one
# capital after a lowercase letter: TREE_03 -> TREE, Rock_A -> Rock, Rock01b -> Rock01,
# RockB -> Rock. The case change keeps names like Barracks and TREE whole.
VARIANT_SUFFIX: re.Pattern[str] = re.compile(r"[0-9]+$|(?<=[_0-9])[A-Za-z]$|(?<=[a-z])[A-Z]$")
DIGIT_RUN: re.Pattern[str] = re.compile(r"([0-9]+)")


def family_key(name: str) -> str | None:
    suffix: re.Match[str] | None = VARIANT_SUFFIX.search(name)
    if suffix is None:
        return None
    return name[:suffix.start()].removesuffix("_") or None


def family_members(name: str, candidates: Iterable[str]) -> tuple[str, ...]:
    family: str | None = family_key(name)
    if family is None:
        return ()
    matches: list[str] = [candidate for candidate in candidates if family_key(candidate) == family]
    # Natural order compares digit runs as numbers, so TREE_2 comes before TREE_10.
    return tuple(sorted(matches, key=lambda candidate: tuple(
        int(part) if index % 2 else part for index, part in enumerate(DIGIT_RUN.split(candidate))
    )))
