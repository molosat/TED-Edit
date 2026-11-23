"""A journey step's still and its compare regions: the client area composed as the M0 spikes
did (docs/testing/journeys-spikes.md, "Deterministic stills"), and the Modern regions measured
from the widgets at that moment. It freezes nothing (scene_freeze.py does) and compares
nothing (compare_regions.py does)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRect
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QWidget

from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui.main_window import MainWindow
from tededit.ui.shells import Shell
from tededit.ui.shells.modern import ModernShell

from .compare_regions import REGION_NAMES

REGIONS_FILE_SUFFIX = ".regions.json"
OPAQUE_ALPHA = 255
RGBA_CHANNELS = 4


def compose_still(window: MainWindow) -> QImage:
    """The client area: a grab, the D3D view's own capture painted over its rectangle (a
    grab cannot read a D3D surface), then the overlay groups on top of that."""
    still: QImage = window.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
    painter = QPainter(still)
    view: QWidget | None = window.terrain_view
    if isinstance(view, D3DTerrainView) and view.isVisible():
        painter.drawImage(view.mapTo(window, QPoint(0, 0)), capture_view_without_particles(view))
    for overlay in getattr(window.shell, "overlay_groups", ()):  # Legacy has no overlay groups
        if overlay.isVisible():
            painter.drawPixmap(overlay.mapTo(window, QPoint(0, 0)), overlay.grab())
    painter.end()
    return still


def capture_view_without_particles(view: D3DTerrainView) -> QImage:
    """The view's scene at its own size with its editing overlays. Particles are left out:
    their state depends on how long the session ran, so they differ between runs."""
    width_px, height_px = view._pixel_size()
    saved_leaves_out_particles: bool = getattr(view, "_capture_leaves_out_particles", False)
    view._capture_leaves_out_particles = True
    try:
        view._sync_scene(view.renderer, advance_particles=False)
        rgba: np.ndarray = view.renderer.capture(width_px, height_px, view._scene_draws(editing=True),
                                                 view.clear_colour)
    finally:
        view._capture_leaves_out_particles = saved_leaves_out_particles
        view.request_frame()
    rgba[..., -1] = OPAQUE_ALPHA
    image = QImage(rgba.data, width_px, height_px, width_px * RGBA_CHANNELS, QImage.Format.Format_RGBA8888)
    return image.copy()


def measure_regions(window: MainWindow) -> dict[str, QRect]:
    """The compare regions in window coordinates, from the Modern shell's widgets (spikes
    doc, "Recipe, regions and tolerances"). Legacy's region map was never measured."""
    shell: Shell = window.shell
    if not isinstance(shell, ModernShell):
        raise NotImplementedError(f"no region map for the {shell.name} interface")
    top_y: int = shell.top.mapTo(window, QPoint(0, 0)).y()
    status_y: int = shell.status.mapTo(window, QPoint(0, 0)).y()
    viewport: QWidget = window.terrain_view if window.view_host.three_d_active() else window.view
    regions: dict[str, QRect] = {
        "menu_bar": QRect(0, 0, window.width(), top_y),
        "context_bar": widget_rect(window, shell.top),
        "left_rail": widget_rect(window, shell.rail),
        "viewport": widget_rect(window, viewport),
        "right_panel": widget_rect(window, shell.right_panel),
        "bottom_panel": widget_rect(window, shell.browser),
        "status": QRect(0, status_y, window.width(), shell.status.height()),
    }
    assert tuple(regions) == REGION_NAMES, "the region map and compare_regions.REGION_NAMES disagree"
    return regions


def widget_rect(window: MainWindow, widget: QWidget) -> QRect:
    return QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())


def write_regions(window: MainWindow, still_path: Path) -> Path:
    """The still's regions beside it, so the report can compare without the window."""
    regions: dict[str, list[int]] = {name: [rect.x(), rect.y(), rect.width(), rect.height()]
                                     for name, rect in measure_regions(window).items()}
    regions_path: Path = still_path.with_suffix(REGIONS_FILE_SUFFIX)
    regions_path.write_text(json.dumps(regions) + "\n", encoding="utf-8")
    return regions_path
