"""Graphics quality requests shared by the shells and the D3D scenes.
The native device reports effective levels after capability and preset gates.
"""
from __future__ import annotations
from dataclasses import dataclass, replace

SHADER_LEVEL_MAX = 3
WATER_LEVEL_MAX = 2
WATER_LOD_LOW = 0
WATER_LOD_MEDIUM = 1
WATER_LOD_HIGH = WATER_LEVEL_MAX
DETAIL_CHOICES = tuple((level, str(level)) for level in range(SHADER_LEVEL_MAX + 1))
DETAIL_POST_EFFECTS_MIN = 2
LOW_MESH_DETAIL_RATIO = 0.6
FULL_DETAIL_RATIO = 1.0
SHADER_CHOICES = ((3, "DX9"), (2, "DX8 - ATI"), (1, "DX8"), (0, "Fixed Function"))
WATER_CHOICES = ((WATER_LOD_HIGH, "High"), (WATER_LOD_MEDIUM, "Medium"), (WATER_LOD_LOW, "Low"))


@dataclass(frozen=True)
class GraphicsQuality:
    requested_shader: int = SHADER_LEVEL_MAX
    requested_water: int = WATER_LEVEL_MAX
    shader_limit: int = SHADER_LEVEL_MAX
    mesh_detail_ratio: float = FULL_DETAIL_RATIO
    detail: int = SHADER_LEVEL_MAX

    def select_shader(self, level: int) -> GraphicsQuality:
        return replace(self, requested_shader=level, shader_limit=SHADER_LEVEL_MAX)


def detail_preset(level: int) -> GraphicsQuality:
    # Detail 1 invokes Detail 0 in the original. pass50 observed fixed-function
    # draws at 0/1 despite the table's requested shader=3; the effective gate is inferred.
    applied: int = 0 if level == 1 else level
    return GraphicsQuality(shader_limit=0 if applied == 0 else SHADER_LEVEL_MAX,
                           mesh_detail_ratio=LOW_MESH_DETAIL_RATIO if applied < SHADER_LEVEL_MAX else FULL_DETAIL_RATIO,
                           detail=applied)
