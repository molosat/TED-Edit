"""W8 rim scenery: allow_outside_playable keeps props and their models inside the terrain rectangle.
Synthetic map; model extents are faked so no game data is read."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tededit import placement_tools, scatter
from tededit.agent import AgentContext, tools_objects
from tededit.agent.tools_objects import ScatterPreview, compute_scatter
from test_agent_objects import object_context as object_context, SCATTER_ARGUMENTS

MODEL_SIDE_WORLD = 100.0
MODEL_REACH_WORLD = float(np.hypot(MODEL_SIDE_WORLD, MODEL_SIDE_WORLD)) / 2
RIM_DENSITY_PER_HECTARE = 6.0


def _fake_extent(*_: object) -> placement_tools.ModelExtent:
    return placement_tools.ModelExtent(MODEL_SIDE_WORLD, MODEL_SIDE_WORLD, 0.0, 0.0, MODEL_SIDE_WORLD, MODEL_SIDE_WORLD)


@pytest.mark.parametrize("allow_rim", [True, False])
def test_rim_scenery_keeps_models_inside_the_terrain_edge(
    object_context: AgentContext, monkeypatch: pytest.MonkeyPatch, allow_rim: bool,
) -> None:
    monkeypatch.setattr(placement_tools, "measure_model_extent", _fake_extent)
    monkeypatch.setattr(object_context.document, "playable_bounds", lambda: None)
    context: AgentContext = AgentContext(object_context.document, SimpleNamespace(data=None, catalogue=None),
                                         object_context.provider)
    xmin, ymin, xmax, ymax = scatter.Ground.of(context.document).extent
    whole_map: list[list[float]] = [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]
    preview: ScatterPreview = compute_scatter(context, {**SCATTER_ARGUMENTS, "polygon": whole_map, "min_spacing": 0.,
        "density_per_hectare": RIM_DENSITY_PER_HECTARE, "allow_outside_playable": allow_rim})
    points: np.ndarray = np.asarray(preview.positions)
    edge_distances_world: np.ndarray = np.minimum.reduce(
        (points[:, 0] - xmin, points[:, 1] - ymin, xmax - points[:, 0], ymax - points[:, 1]))
    assert preview.overhanging_count == int(np.count_nonzero(edge_distances_world < MODEL_REACH_WORLD))
    if allow_rim:
        assert edge_distances_world.min() >= tools_objects.RIM_INSET_WORLD + MODEL_REACH_WORLD
        assert preview.overhanging_count == 0 and preview.rim_clipped_count > 0
    else:
        assert preview.overhanging_count > 0 and preview.rim_clipped_count == 0
