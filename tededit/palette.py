"""A weighted list of object types (W5 palette, shared by W3 spline placement).

Weights are integers 1-100. A pick follows the kernel's
``ted_populate.weighted_choice`` rule on the same uniform draw: walk the
uppercased names in sorted order, accumulating weights, and take the first
whose running total strictly exceeds ``u * total``."""

from dataclasses import dataclass

WEIGHT_MIN, WEIGHT_MAX = 1, 100
DEFAULT_WEIGHT = 50


def _check(entries):
    seen = set()
    for name, weight in entries:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A palette entry needs a type name")
        if isinstance(weight, bool) or not isinstance(weight, int) or not WEIGHT_MIN <= weight <= WEIGHT_MAX:
            raise ValueError(f"Palette weights are whole numbers from {WEIGHT_MIN} to {WEIGHT_MAX}")
        key = name.upper()
        if key in seen:
            raise ValueError(f"{name} is in the palette twice")
        seen.add(key)


@dataclass(frozen=True)
class Palette:
    entries: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        entries = tuple((name, weight) for name, weight in self.entries)
        _check(entries)
        object.__setattr__(self, "entries", entries)
        # The kernel's walk order: uppercased names, sorted.
        order = sorted(entries, key=lambda entry: entry[0].upper())
        object.__setattr__(self, "_order", tuple(order))
        object.__setattr__(self, "_total", sum(weight for _name, weight in order))

    def __bool__(self):
        return bool(self.entries)

    def __len__(self):
        return len(self.entries)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _weight in self.entries)

    def pick(self, u: float) -> str:
        if not self._order:
            raise ValueError("The palette is empty")
        threshold = u * self._total
        cumulative = 0
        for name, weight in self._order:
            cumulative += weight
            if cumulative > threshold:
                return name
        return self._order[-1][0]

    def choose(self, rng, n: int) -> list[str]:
        """n names, one uniform draw from ``rng`` each."""
        if n <= 0:
            return []
        if not self._order:
            raise ValueError("The palette is empty")
        return [self.pick(float(u)) for u in rng.random(int(n))]

    def _index(self, name):
        key = name.upper()
        return next((n for n, (entry, _w) in enumerate(self.entries) if entry.upper() == key), None)

    def add(self, name: str, weight: int = DEFAULT_WEIGHT) -> "Palette":
        """The palette with ``name`` added, or its weight set when it is there."""
        index = self._index(name)
        if index is None:
            return Palette(self.entries + ((name, weight),))
        return self.with_weight(name, weight)

    def with_weight(self, name: str, weight: int) -> "Palette":
        index = self._index(name)
        if index is None:
            raise KeyError(name)
        entries = list(self.entries)
        entries[index] = (entries[index][0], weight)
        return Palette(tuple(entries))

    def remove(self, name: str) -> "Palette":
        key = name.upper()
        return Palette(tuple(entry for entry in self.entries if entry[0].upper() != key))

    def contains(self, name: str) -> bool:
        return self._index(name) is not None

    def to_text(self) -> str:
        return ";".join(f"{name}={weight}" for name, weight in self.entries)

    @classmethod
    def from_text(cls, text) -> "Palette":
        """Read ``to_text``'s form; entries that do not parse are dropped."""
        palette = cls(())
        for part in str(text or "").split(";"):
            name, sep, weight = part.rpartition("=")
            name = name.strip()
            try:
                value = int(weight)
            except ValueError:
                continue
            if sep and name and WEIGHT_MIN <= value <= WEIGHT_MAX and not palette.contains(name):
                palette = palette.add(name, value)
        return palette
