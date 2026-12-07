"""generate_canyon sizes its default depth by the planet reference's relief, measured in its prepare hook, and reports
the canyon's size. Synthetic maps in tmp_path; the reference is patched in, no game install."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_canyon_generator import SEED, SIDE_VERTICES, bent_main_points, make_context, make_parent

from tededit.agent.authoring import canyon_generator, canyon_measurements
from tededit.agent import AgentContext, reference, run_tool, tools_canyon
from tededit.document import MapDocument

LANDFORM_CLASS = "stepped_canyon"
# A gentle reference ramp whose relief caps the class's default depth well below its prior.
REFERENCE_RAMP_RISE_WORLD = 60.0


def _generate(context: AgentContext) -> dict[str, object]:
    return run_tool(context, "generate_canyon",
                    {"landform_class": LANDFORM_CLASS, "points": bent_main_points().tolist(), "seed": SEED}).data


def test_without_reference_the_class_prior_depth_is_kept(tmp_path: Path) -> None:
    outcome: dict[str, object] = _generate(make_context(tmp_path))
    assert outcome["parameters"]["depth_world"] == canyon_generator.CLASS_DEFAULTS[LANDFORM_CLASS].depth_world
    assert outcome["size"]["footprint_share_of_play_ratio"] > 0


def test_reference_relief_caps_default_depth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ramp_world: np.ndarray = make_parent() + np.linspace(0, REFERENCE_RAMP_RISE_WORLD, SIDE_VERTICES)[None, :]
    reference_document: MapDocument = make_context(tmp_path / "reference", ramp_world).document
    monkeypatch.setattr(tools_canyon, "_open_canyon_paint_reference", lambda context: reference_document)
    range_world: float = canyon_measurements.measure_playable_height_range_world(
        reference_document.heights * reference_document.height_scale,
        reference.build_playable_mask(reference_document))
    outcome: dict[str, object] = _generate(make_context(tmp_path))
    expected: float = canyon_generator.choose_class_parameters(LANDFORM_CLASS, range_world).depth_world
    assert expected < canyon_generator.CLASS_DEFAULTS[LANDFORM_CLASS].depth_world
    assert outcome["parameters"]["depth_world"] == pytest.approx(expected)
