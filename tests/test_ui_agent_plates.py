"""Live bridge paint protection and override regressions with isolated editor settings.
Both shells use the same agent document transaction and snapshot worker."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from tededit.agent.live import LiveSession
from tededit.agent.results import ToolResult
from tededit.agent.tools_paint import protected_plate_mask, record_base_plate_area
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from test_ui_agent_bridge import (
    app, bridge_window, client, fake_3d, finish, make_window, worker,  # noqa: F401
)

LIVE_PLATE: tuple[tuple[float, float], ...] = ((80.0, 80.0), (160.0, 80.0), (160.0, 160.0), (80.0, 160.0))


@pytest.mark.parametrize("tool", ["paint_texture", "auto_paint"])
def test_live_paint_preserves_plate_and_override_is_one_undo_step(
    app: QApplication, bridge_window: MainWindow, client: LiveSession, worker: ThreadPoolExecutor, tool: str,
) -> None:
    document: MapDocument = bridge_window.document
    document.set_field("terrain.layer_color", {"slot": 0}, "grass")
    document.set_field("terrain.layer_color", {"slot": 1}, "sand")
    with document.agent_step("Record live plate"):
        record_base_plate_area(document, LIVE_PLATE)
    protected: np.ndarray = protected_plate_mask(document)
    before: np.ndarray = document.layers.copy()
    arguments: dict[str, object] = ({"slot": 1, "centre": [100.0, 100.0], "radius": 500.0}
                                    if tool == "paint_texture" else {"rules": [{"texture": "sand"}]})
    result: ToolResult = finish(app, worker.submit(client.call, tool, arguments))
    assert result.data["protected_vertices_skipped"] == int(protected.sum())
    np.testing.assert_array_equal(document.layers[protected], before[protected])
    steps_before: int = len(document.history.entries()[0])
    before_override: bytes = document.preview_bytes
    result = finish(app, worker.submit(client.call, tool, {**arguments, "include_protected": True}))
    assert result.data["protected_vertices_skipped"] == 0
    assert np.all(document.layers[protected] == 1)
    assert len(document.history.entries()[0]) == steps_before + 1
    assert document.undo() and document.preview_bytes == before_override
