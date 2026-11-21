"""Original editor masks and brush arithmetic; the stroke controller owns cadence.
Mask rows are the executable bytes transcribed in ui-inventory section 8.1.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .original_limits import HEIGHT_TABLE_LIMIT_WORLD_UNITS as HEIGHT_TABLE_LIMIT_WORLD_UNITS

if TYPE_CHECKING:
    from .brushes import Brush
    from .document import MapDocument

TED_EDIT_STYLE = "TED-Edit"
LEVELING_STYLE = "Leveling Code Brush"
PASSABILITY_STYLE = "Passability Code Brush"
CELL_WORLD_UNITS = 20.0
MASK_SIDE_CELLS = 8
MASK_OFFSET_CELLS = MASK_SIDE_CELLS // 2
REPEAT_INTERVAL_MS = 100
TEXTURE_MOVE_WORLD_UNITS = 1.0
CODE_STYLES = ("Additive Code Brush", LEVELING_STYLE, PASSABILITY_STYLE)
MASK_NAMES = ("Point Brush", "Noise Brush", "Tiny Brush", "Small Brush", "Circle Brush",
              "Square Brush", "Big Square Brush", "Hollow Square Brush", "Hollow Circle Brush", "Patch Brush")
MASK_COLUMNS = (
    "........ ....#.#. ........ ........ ...##... ........ ######## ........ ....#... ##....##",
    "........ .#...... ........ ........ ..####.. .######. ######## .######. ...#.#.. ##....##",
    "........ ...#..#. ........ ..####.. .######. .######. ######## .#....#. ..#...#. ........",
    "...#.... ........ ...##... ..####.. .######. .######. ######## .#....#. .#.....# ...##...",
    "........ #....#.. ...##... ..####.. .######. .######. ######## .#....#. .#.....# ...##...",
    "........ ..#....# ........ ..####.. .######. .######. ######## .#....#. ..#...#. ........",
    "........ ....#... ........ ........ ..####.. .######. ######## .######. ...#.#.. ##....##",
    "........ ..#...#. ........ ........ ...##... ........ ######## ........ ....#... ##....##",
)
MASK_ROWS: dict[str, tuple[str, ...]] = {
    name: tuple(row.split()[index] for row in MASK_COLUMNS) for index, name in enumerate(MASK_NAMES)
}
STYLES = (*CODE_STYLES, *MASK_NAMES)
STYLE_CHOICES = ((TED_EDIT_STYLE, "TED-Edit brushes"), *((name, name) for name in STYLES))


def mask_weights(style: str, centre_world: tuple[float, float], width: int,
                 height: int) -> tuple[slice, slice, np.ndarray]:
    # Floor agrees with Texture Sample's world-to-cell converter; fractional hits need a capture.
    x_cell, y_cell = (math.floor(value / CELL_WORLD_UNITS) for value in centre_world)
    left, bottom = x_cell - MASK_OFFSET_CELLS, y_cell - MASK_OFFSET_CELLS
    first_column, last_column = max(0, min(width, left)), max(0, min(width, left + MASK_SIDE_CELLS))
    first_row, last_row = max(0, min(height, bottom)), max(0, min(height, bottom + MASK_SIDE_CELLS))
    mask: np.ndarray = np.array([[cell == "#" for cell in row] for row in MASK_ROWS[style]], dtype=np.float32)
    return (slice(first_row, last_row), slice(first_column, last_column),
            mask[first_row-bottom:last_row-bottom, first_column-left:last_column-left])


def _neighbour_mean(heights: np.ndarray, row: int, column: int) -> float:
    neighbours: list[float] = []
    height: int
    width: int
    height, width = heights.shape
    for other_row in range(max(0, row-1), min(height, row+2)):
        for other_column in range(max(0, column-1), min(width, column+2)):
            # Preserve the original typo: neighbour y is compared to centre x.
            if other_column == column and other_row == column:
                continue
            neighbours.append(float(heights[other_row, other_column]))
    return sum(neighbours) / len(neighbours) if neighbours else float(heights[row, column])


def smooth(document: MapDocument, brush: Brush, centre_world: tuple[float, float], *,
           window: tuple[slice, slice, np.ndarray] | None = None) -> int:
    from . import brushes
    rows, columns, weight = brushes.weights(brush, centre_world, document.width, document.height) if window is None else window
    old: np.ndarray = document.heights.astype(np.float64)
    target: np.ndarray = old[rows, columns].copy()
    for local_row, row in enumerate(range(rows.start, rows.stop)):
        for local_column, column in enumerate(range(columns.start, columns.stop)):
            if weight[local_row, local_column] == 0:
                continue
            mean: float = _neighbour_mean(old, row, column)
            target[local_row, local_column] += (mean-old[row, column]) * weight[local_row, local_column] * brush.strength
    return brushes._height_step(document, brush, rows, columns, weight, target, "Smooth")
