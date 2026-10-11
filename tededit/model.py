"""The viewer's kernel-independent document snapshot."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ObjectInfo:
    objectid: int
    type_crc: int
    position: tuple[float, float, float]
    rotation: tuple[float, float, float]
    has_team_entry: bool


@dataclass(frozen=True)
class MapModel:
    path: Path
    width: int
    height: int
    heights: NDArray[np.float32] | None
    layers: NDArray[np.uint8] | None
    light: NDArray[np.uint8] | None
    passability: NDArray[np.uint16] | None
    layer_names: tuple[str, ...] = ("",) * 16
    objects: tuple[ObjectInfo, ...] = ()
    errors: dict[str, str] = field(default_factory=dict)
    kind: str = "land"
