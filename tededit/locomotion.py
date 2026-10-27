"""The locomotor legend for passability codes (Phase 8 X2), Qt-free.

The blocked classes per code come from the kernel's measured movement
matrix (``ted_movement_evidence.BLOCKED_BY_LOCOMOTOR``), labelled as the
kernel labels them (P8-D9). Air is not measured. Code 0x4 is unresolved as
a painted code; the runtime Obstacle cells the 3D Passability overlay draws
are described on their own row."""

from dataclasses import dataclass
from functools import lru_cache

from . import kernel
from .balance import CLASS_NAMES, CLASSES, MATRIX_NOTE
from .raster import PASSABILITY_NAMES

OBSTACLE = 0x4
HEADING = f"Passability (blocks, {MATRIX_NOTE})"
AIR = "Air: not measured"
RUNTIME = ("Runtime Obstacle cells: the 3D Passability overlay draws the cells objects occupy at runtime "
           "as Obstacle (0x4); they are not painted codes")


@dataclass(frozen=True)
class LegendRow:
    code: int | None
    text: str
    tooltip: str


def _matrix():
    return kernel.import_kernel_module("ted_movement_evidence").BLOCKED_BY_LOCOMOTOR


def blocked_classes(code):
    """The classes (balance.CLASSES order) the measured matrix blocks at ``code``."""
    matrix = _matrix()
    return tuple(cls for cls in CLASSES if code in matrix.get(cls, ()))


@lru_cache(maxsize=1)
def legend_rows():
    rows = [LegendRow(None, HEADING, f"Which unit classes each code blocks, {MATRIX_NOTE}")]
    for code, name in PASSABILITY_NAMES.items():
        classes = blocked_classes(code)
        blocks = ", ".join(CLASS_NAMES[c] for c in classes) or "none"
        text = f"0x{code:X}: {name}: blocks {blocks}"
        if code == OBSTACLE:
            text += "; unresolved as a painted code"
        rows.append(LegendRow(code, text, f"{text} ({MATRIX_NOTE})"))
    rows.append(LegendRow(None, AIR, "Air units were not part of the passability measurements"))
    rows.append(LegendRow(None, RUNTIME, RUNTIME))
    return tuple(rows)
