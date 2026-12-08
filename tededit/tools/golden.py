"""Deterministic Modern chrome references, kept outside the checkout.

Run ``python -m tededit.tools.golden --update`` on the reference machine.
The manifest travels with source; PNGs and diagnostic diffs stay local.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from unittest.mock import patch
import zlib
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication, QFrame, QWidget

from .ui_font import FontUnavailable, real_ui_font

if TYPE_CHECKING:
    from tededit.ui.main_window import MainWindow
    from tededit.ui.shells.modern import ModernShell

MANIFEST = Path(__file__).resolve().parents[2] / "tests" / "golden" / "modern_shell.json"
OBJECT_SCENES = ("objects_select", "objects_place", "objects_scatter", "browser_grid", "browser_list",
                 "selection_mixed", "outliner", "history", "asset_preview", "objects_dock_categories",
                 "objects_details")
TOOL_SCENES = ("decals_bar", "tracks_pending", "zones_details", "cinematics_details_pinned",
               "cinematics_bar_options", "cinematics_playback", "cinematics_capture_details",
               "events_details", "environment_details", "water_lava_labels", "environment_map_group",
               "zones_bar", "environment_bar", "texture_details", "passability_details", "decals_details",
               "tracks_details")
# The full set (the recorded test results, Phase 5 M4): every rail tool's bar
# (height, texture, passability, water, objects_select, decals_bar,
# tracks_pending, zones_bar, cinematics_bar_options, environment_bar), each
# Tool Details page (height_details_*, texture_details, passability_details,
# water_lava_labels, objects_details, decals_details, tracks_details,
# zones_details, cinematics_details_pinned, environment_details) plus Events,
# the palette, the browser grid and list, the hint, a toast, the banner, the
# minimap and chips; each in both variants ("<scene>" dark, "<scene>@light").
BASE_SCENES = ("height", "texture", "passability", "water", "height_details_unpinned",
               "height_details_pinned", "palette_over", "chips_minimap", "hint", "toast", "banner",
               "minimum_overflow", *OBJECT_SCENES, *TOOL_SCENES)
LIGHT_SUFFIX = "@light"
RESCROLLED_SCENES = ("cinematics_capture_details", "water_lava_labels", "environment_map_group")
SCENES = (*BASE_SCENES, *(name + LIGHT_SUFFIX for name in BASE_SCENES))


def base_name(name):
    """The scene without its variant suffix."""
    return name[:-len(LIGHT_SUFFIX)] if name.endswith(LIGHT_SUFFIX) else name


def scene_variant(name):
    return "light" if name.endswith(LIGHT_SUFFIX) else "dark"
UPDATE_MESSAGE = "run tededit.tools.golden --update"


class SceneUnavailable(RuntimeError):
    """A scene's synthetic inputs (the kernel's fixture builders) are missing."""


def reference_dir() -> Path:
    override = os.environ.get("TEDEDIT_GOLDEN_DIR")
    if override:
        return Path(override)
    root = os.environ.get("LOCALAPPDATA")
    if not root:
        raise RuntimeError("LOCALAPPDATA is required for local golden references")
    return Path(root) / "TED-Edit" / "golden"


def capture(widget: QWidget) -> QImage:
    """Capture chrome plus visible, externally owned popups in widget coordinates."""
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    painter = QPainter(image)
    origin = widget.mapToGlobal(QPoint())
    for popup in QApplication.topLevelWidgets():
        owner = popup.parent()
        while owner is not None and owner is not widget:
            owner = owner.parent()
        if popup is widget or not popup.isVisible() or owner is None:
            continue
        position = popup.mapToGlobal(QPoint()) - origin
        painter.drawImage(position, popup.grab().toImage())
    painter.end()
    return image


def rgba_pixels(image: QImage) -> np.ndarray:
    """A height x width x 4 uint8 copy of the image's RGBA pixels; the image is not changed."""
    converted = image.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(converted.constBits(), np.uint8).reshape(
        converted.height(), converted.bytesPerLine())[:, :converted.width()*4].reshape(
            converted.height(), converted.width(), 4).copy()


def compare(image: QImage, reference: QImage, *, channel_tolerance: int = 8,
            max_fraction: float = .005) -> tuple[bool, float]:
    """Fraction of pixels with any channel outside tolerance (including alpha)."""
    if not 0 <= channel_tolerance <= 255 or not 0 <= max_fraction <= 1:
        raise ValueError("Invalid image comparison tolerance")
    if image.isNull() or reference.isNull() or image.size() != reference.size():
        return False, 1.
    difference = np.abs(rgba_pixels(image).astype(np.int16)-rgba_pixels(reference).astype(np.int16))
    fraction = float(np.mean(np.any(difference > channel_tolerance, axis=2)))
    return fraction <= max_fraction, fraction


def _block_stats(values: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each block, keeping partial edge blocks."""
    starts_y, starts_x = np.arange(0, values.shape[0], block), np.arange(0, values.shape[1], block)
    def sums(array):
        return np.add.reduceat(np.add.reduceat(array, starts_y, axis=0), starts_x, axis=1)
    counts = np.outer(np.diff(np.append(starts_y, values.shape[0])), np.diff(np.append(starts_x, values.shape[1])))
    mean = sums(values) / counts
    return mean, np.sqrt(np.maximum(sums(values*values) / counts - mean*mean, 0))


def overlay_compare(actual: QImage, expected: QImage, *, block: int = 4, tolerance: float = 10,
                    texture: float = 8, shift: int = 1, max_line: float = .75,
                    max_fraction: float = .15) -> tuple[bool, float]:
    """Compare a native overlay's screen grab with its own render.

    Windows draws on-screen text with ClearType and its own glyph rasterization
    at fractional scales, grab() draws greyscale glyphs, and a native child at
    a fractional device offset can sit half a pixel away from its render, so
    per-pixel comparison flags every text edge. This compares 4x4 device-pixel
    blocks at the single best whole-image offset within one pixel. A block
    differs when its mean luminance moves by ``tolerance`` or its luminance
    deviation moves by ``texture`` and by over half its own deviation (smooth
    minimap shading replaced by textured terrain keeps a similar mean).
    Rasterization noise is scattered; covering or losing part of a group
    differs along whole block rows or columns. It fails when any interior row
    or column of blocks (edge blocks may lose a device row at 125-150%) differs
    in ``max_line`` of its blocks, or when ``max_fraction`` of all blocks
    differ. Returns (passed, worst line fraction). Over 128 real groups at
    100-200% the worst line was 0.55 (dense toast text at 150%); 12-pixel and
    quarter covers and missing groups, flat or textured, failed on every
    group with visible content and on smooth minimap-like content. Placement
    is not judged here: compare window rectangles for that."""
    if actual.isNull() or expected.isNull() or actual.size() != expected.size():
        return False, 1.
    def luminance(image):
        return rgba_pixels(image).astype(float)[..., :3] @ np.array((.299, .587, .114))
    values, reference = luminance(actual), luminance(expected)
    height, width = values.shape
    if height <= 2*shift or width <= 2*shift:
        return False, 1.
    reference_mean, reference_deviation = _block_stats(reference[shift:height-shift, shift:width-shift], block)
    best = None
    for dy in range(-shift, shift+1):
        for dx in range(-shift, shift+1):
            mean, deviation = _block_stats(values[shift+dy:height-shift+dy, shift+dx:width-shift+dx], block)
            moved = np.abs(deviation-reference_deviation)
            differs = ((np.abs(mean-reference_mean) > tolerance) |
                       ((moved > texture) & (moved > .5*np.maximum(deviation, reference_deviation))))
            if best is None or differs.mean() < best.mean():
                best = differs
    interior = best[1:-1, 1:-1] if min(best.shape) > 2 else best
    line = float(max(interior.mean(axis=1).max(), interior.mean(axis=0).max())) if interior.size else 0.
    return line < max_line and float(best.mean()) <= max_fraction, line


def reference_image(name: str, entry: dict, directory: Path | None = None) -> QImage:
    """A missing reference is distinct from a stale/corrupt one."""
    if directory is None:
        try:
            directory = reference_dir()
        except RuntimeError as exc:
            raise FileNotFoundError(UPDATE_MESSAGE) from exc
    path = directory / (name+".png")
    if not path.is_file():
        raise FileNotFoundError(UPDATE_MESSAGE)
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"{name}: reference SHA-256 mismatch; {UPDATE_MESSAGE}")
    image = QImage(str(path))
    if image.isNull() or [image.width(), image.height()] != entry["size"]:
        raise ValueError(f"{name}: reference size mismatch; {UPDATE_MESSAGE}")
    return image


class _Viewport(QFrame):
    """No graphics context, asset IO or first-present timing in golden scenes."""
    failed = Signal(str)
    first_presented = Signal(float)
    native_window_replaced = Signal(int)
    native_window_generation = 0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background: #252d32;")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.rendering_suspended = False
        self.camera = None

    def __getattr__(self, name):
        if name.startswith("set_"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)

    def editing_capabilities(self):
        # Recovery refuses Modern unless the view offers every delivered capability.
        from ..ui.recovery import DELIVERED_EDITING
        return DELIVERED_EDITING

    def expect_first_present(self):
        from ..ui.timers import call_later
        call_later(0, self, self._present)

    def _present(self):
        self.first_presented.emit(0.)

    def suspend_rendering(self):
        self.rendering_suspended = True

    def resume_rendering(self):
        self.rendering_suspended = False

    def cancel_gestures(self):
        pass

    def cleanup(self):
        pass


def _fixtures():
    from .. import kernel
    try:
        tools = kernel.locate_kernel()
    except kernel.KernelNotFound as exc:
        raise SceneUnavailable(f"KERNEL_UNAVAILABLE: {exc}") from exc
    location = str(tools / "tests")
    if location not in sys.path:
        sys.path.insert(0, location)
    try:
        import ted_fixtures
    except ImportError as exc:
        raise SceneUnavailable(f"KERNEL_UNAVAILABLE: no ted_fixtures under {location}") from exc
    return kernel, ted_fixtures


def object_document():
    """Six synthetic props of two types on a 33 x 33 land map (kernel fixture
    bytes, like tests/editing_helpers.object_map); no game or map data."""
    from ..document import MapDocument
    kernel, fx = _fixtures()
    crc = kernel.import_kernel_module("crc").eaw_crc32
    records = []
    for i in range(6):
        record = fx.modern_object_record(11+i, crc("PROP_A" if i < 3 else "PROP_B"),
                                         (40+i*20, 60, i*5), (3, 4, 15))
        _tree, node = kernel.import_kernel_module("ted_templates").parse_record(record)
        minis = kernel._modules().objects._transform_minis(node)
        payload = b"".join(fx.mini(m.mini_id, bytes(m.payload)) for m in minis)
        extra = (fx.mini(2, struct.pack("<I", i % 2)) + fx.mini(3, struct.pack("<f", 1.0))
                 + fx.mini(0x0B, b"\0") + fx.mini(0x28, b"\1") + fx.mini(0x29, b"\0") + fx.mini(0x34, b"\0"))
        records.append(fx.chunk(0x44C, fx.chunk(0x454, fx.mini(0, b"\0"*8) + fx.mini(1, b"\0"*8))
                                + fx.chunk(0x459, fx.chunk(0x4B0, payload+extra), container_bit=True),
                                container_bit=True))
    raw = fx.land_map(*records, grid=fx.height_grid(33, 33, cells=[0]*1089,
                      layers=fx.layer_list(fx.retail_like_names())), extra_terrain=fx.passability_chunk([1]*1089))
    return MapDocument.from_bytes(raw, Path("objects.ted"))


def object_provider(document):
    """Map types plus index-only types, so the browser has cards absent from the map."""
    from ..templates import TemplateProvider
    kernel, fx = _fixtures()
    crc = kernel.import_kernel_module("crc").eaw_crc32
    module = kernel.import_kernel_module("ted_templates")
    provider = TemplateProvider(document, {crc(n): n for n in ("PROP_A", "PROP_B")})
    index = {}
    for number, name in enumerate(("INDEX_ONLY", "INDEX_BARREL", "INDEX_CRATE", "INDEX_TOWER"), 1):
        record = module.normalize_record(fx.modern_object_record(number, crc(name), (0, 0, 0), (0, 0, 0)))
        index[name] = module.Template(name, document.kind, record, False)
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, index)
    return provider


def _field_payload(spec):
    """tests/test_settings.initial_payload: one value per field codec."""
    codec = spec.codec_name
    if codec.startswith("f32"):
        return struct.pack("<f", max(0.25, spec.constraints.get("range", (0, 1))[0]))
    if codec.startswith("vec3"):
        return struct.pack("<3f", .25, .5, .75)
    if codec == "u8":
        return b"\x00"
    if codec in ("u32", "u32_enum"):
        return struct.pack("<I", 0)
    if codec == "utf16z":
        return "Fixture".encode("utf-16-le") + b"\x00\x00"
    return b"FIXTURE\x00"


def feature_document(directory: Path):
    """tests/test_settings.settings_map (every land field, two environments)
    with tests/test_features.build_feature_map's decal, track and zone."""
    import math
    from ..document import MapDocument
    kernel, fx = _fixtures()
    tools = str(kernel.locate_kernel())
    if tools not in sys.path:
        sys.path.insert(0, tools)   # the kernel's track and zone test helpers import eaw_formats
    import test_ted_hint_zones as zones
    import test_ted_tracks as tracks
    fmt, decals = kernel.import_kernel_module("ted_format"), kernel.import_kernel_module("ted_decals")
    grouped = {}
    for spec in kernel.import_kernel_module("ted_fields").REGISTRY.values():
        if spec.name.startswith("object.") or spec.codec_name.startswith("grid_") or spec.applicability == "space":
            continue
        if spec.mini_id is not None:
            grouped.setdefault(spec.paths[0].path, {})[spec.mini_id] = _field_payload(spec)

    def minis(path):
        return b"".join(fx.mini(i, value) for i, value in grouped[path].items())
    header_path = (("c", 0),)
    grouped[header_path].update({0: struct.pack("<I", 513), 1: struct.pack("<I", 1), 4: struct.pack("<I", 1)})
    props_path = (("c", 1), ("c", 0x101), ("c", 0))
    grouped[props_path].update({0: struct.pack("<I", 4), 1: struct.pack("<I", 4), 4: struct.pack("<I", 16),
                                5: struct.pack("<I", 64), 0xF: struct.pack("<f", .25),
                                0x10: struct.pack("<3f", .25, 0, 0)})
    layers = fx.chunk(2, fx.chunk(3, minis((("c", 1), ("c", 0x101), ("c", 2), ("c", 3)))) * 64)
    bank = bytes.fromhex("cd5ba40a18000000") + b"".join(fx.mini(i, struct.pack("<f", .25)) for i in range(4))
    grid = fx.chunk(0x101, fx.chunk(0, minis(props_path)) + layers + fx.chunk(5, struct.pack("<16I", *([0] * 16)))
                    + fx.chunk(7, bank) + fx.chunk(8, bank))
    env_path = (("c", 1), ("c", 0x100), ("c", 4), ("c", 6))
    env = fx.chunk(0x100, fx.env_body(minis(env_path), minis(env_path), global_37=fx.fog_blob()))
    raw = fx.properties_chunk(minis(header_path)) + fx.land_map(
        fx.modern_object_record(11, 1234, (20, 20, 0), (0, 0, 0)), grid=grid,
        extra_terrain=fx.passability_chunk([1] * 16) + env + fx.chunk(0x10C, fx.camera_stream())
        + fx.land_bounds())[14:]
    tree = fmt.parse(raw)
    terrain = tree.find_all((("c", 1), ("c", 0x101)))[0]
    decal = decals.new_decal((20, 40, 0), angle=math.pi/4, scale=(30, 15), picker=(1, 2))
    for ident, payload in ((6, decal.to_bytes()), (9, tracks.track_bytes(extras=True))):
        terrain.body.children.extend(fmt.parse(fx.chunk(ident, payload, container_bit=True)).roots)
    zone = zones.zone(zones.properties(1234, "Alpha", [("Base", 2.), ("Retreat", 4.)], id_width=8),
                      connections=[(5678, 32)], cells=[(1, 2, 0), (2, 2, 1)], connection_width=8)
    tree.find_all((("c", 1),))[0].body.children.extend(fmt.parse(fx.chunk(0x10B, zone, container_bit=True)).roots)
    path = directory / "features.ted"
    path.write_bytes(tree.to_bytes(use_cache=False))
    return MapDocument(path)


def _scroll_to_scene_editor(name: str, shell: ModernShell) -> None:
    panel = shell.right_panel
    if name == "cinematics_capture_details":
        panel.reveal_editor(panel.controls["cinematics.keys"].capture_progress)
    elif name == "water_lava_labels":
        panel.focus_details("water", "water.color_1")
    elif name == "environment_map_group":
        panel.controls["environment.fields"].show_group("Map")


def _tool_scene(name: str, window: MainWindow, shell: ModernShell, temporary: str) -> None:
    hub = window.controllers
    window.show_document(feature_document(Path(temporary)))
    panel = shell.right_panel
    if name == "decals_bar":
        shell.activate_entry("Decals")
        hub.decals.select_record(0)
    elif name == "tracks_pending":
        shell.activate_entry("Tracks")
        if not hub.tracks.start_at(10, 10):
            raise RuntimeError(f"{name}: no pending track")
    elif name == "zones_details":
        shell.activate_entry("AI Zones")
        hub.zones.select_record(0)
        panel.focus_details("zones")
    elif name == "cinematics_details_pinned":
        shell.activate_entry("Cinematics")
        hub.registry.run("cinematic.new")
        hub.registry.run("cinematic.add_key")
        panel.focus_details("cinematics")
        panel.pin(True)
        shell.activate_entry("Height")   # the pin keeps the page while another tool is active
    elif name == "cinematics_bar_options":
        # Phase 5 M1: the bar's Auto Key Frame and Preserve Z (I17) with a seeded path.
        shell.activate_entry("Cinematics")
        hub.registry.run("cinematic.new")
        if not hub.cinematics.seed_at(200., 200., 0.):
            raise RuntimeError(f"{name}: no seeded path")
        hub.cinematics.set("auto_key", True)
    elif name == "cinematics_playback":
        # Phase 5 M2: the bar's Play, Pause and Stop (I4) with a paused clock at frame 40.
        shell.activate_entry("Cinematics")
        hub.registry.run("cinematic.new")
        if not hub.cinematics.seed_at(200., 200., 0.):
            raise RuntimeError(f"{name}: no seeded path")
        if not hub.cinematics.clock.play():
            raise RuntimeError(f"{name}: playback refused")
        hub.cinematics.clock._timer.stop()           # a still frame: the clock is driven, not timed
        hub.cinematics.set("frame", 40)
        hub.cinematics.clock.pause()
    elif name == "cinematics_capture_details":
        # Phase 5 M2: the Tool Details Capture group (I9) with a folder chosen.
        shell.activate_entry("Cinematics")
        hub.registry.run("cinematic.new")
        hub.cinematics.set("capture_folder", "captures")   # a fixed name: the hash never sees a temp path
        panel.focus_details("cinematics", "cinematics.keys")
        editor = panel.controls["cinematics.keys"]
        editor.capture_progress.setText("Capturing 0 / 601")   # the row below the buttons, so they show
        panel.reveal_editor(editor.capture_progress)
    elif name == "events_details":
        shell.activate_entry("Cinematics")
        hub.registry.run("tool.events")
    elif name == "water_lava_labels":
        # Phase 5 M3 (F27, Decision 11): the Water page relabelled for Render Mode Lava.
        shell.activate_entry("Water")
        if not hub.water.set("render_mode", "Lava"):
            raise RuntimeError(f"{name}: Render Mode Lava refused")
        panel.focus_details("water", "water.color_1")   # scrolled to the relabelled fields
    elif name == "environment_map_group":
        # Phase 5 M3 (J1): Ctrl+M's destination, the flat Environment page scrolled to its Map group.
        shell.activate_entry("Environment")
        panel.focus_details("environment", "environment.fields")
        if not panel.controls["environment.fields"].show_group("Map"):
            raise RuntimeError(f"{name}: no Map group")
    elif name == "zones_bar":
        shell.activate_entry("AI Zones")
    elif name == "environment_bar":
        shell.activate_entry("Environment")
    elif name in ("texture_details", "passability_details", "tracks_details"):
        entry = {"texture_details": "Texture", "passability_details": "Passability", "tracks_details": "Tracks"}[name]
        shell.activate_entry(entry)
        panel.focus_details(name[:-len("_details")])
    elif name == "decals_details":
        shell.activate_entry("Decals")
        hub.decals.select_record(0)
        panel.focus_details("decals")
    else:
        shell.activate_entry("Environment")
        panel.focus_details("environment")


def fake_thumbnail(name: str, path: Path) -> Path:
    """A deterministic 96 px card image derived from the type name."""
    seed = zlib.crc32(name.encode("utf-8"))
    image = QImage(96, 96, QImage.Format.Format_RGBA8888)
    image.fill(QColor(30 + seed % 40, 36 + (seed >> 8) % 40, 44 + (seed >> 16) % 40))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(90 + seed % 150, 90 + (seed >> 5) % 150, 90 + (seed >> 11) % 150))
    painter.drawRoundedRect(18, 30 + seed % 12, 60, 44, 8, 8)
    painter.setBrush(QColor(200, 210, 220))
    painter.drawEllipse(36 + (seed >> 3) % 16, 16, 22, 22)
    painter.end()
    if not image.save(str(path), "PNG"):
        raise OSError(f"Unable to save fake thumbnail {path}")
    return path


def _fake_paths(directory: Path):
    """manager.path for the scene: a fake image for every object card."""
    directory.mkdir(parents=True, exist_ok=True)
    def path(type_name, kind):
        target = directory / f"{type_name}-{kind}.png"
        return target if target.is_file() else fake_thumbnail(type_name, target)
    return path


def _object_scene(name: str, window: MainWindow, shell: ModernShell, temporary: str) -> None:
    document = object_document()
    window.show_document(document)
    provider = object_provider(document)
    window.template_provider = provider
    window.type_names = provider.names
    window.controllers.objects.provider = provider
    # Instance overrides, not signals: the asset browser reads cached thumbnail paths
    # through shown_path, the other card readers through path.
    window.thumbnail_manager.path = window.thumbnail_manager.shown_path = _fake_paths(Path(temporary) / "thumbnails")
    objects = window.controllers.objects
    if not shell.activate_entry("Objects"):
        raise RuntimeError(f"{name}: the Objects tool did not activate")
    choices = objects.placement_choices()
    objects.set("placement_type", choices[0].value)
    objects.set("mode", {"objects_place": "Place", "objects_scatter": "Scatter"}.get(name, "Select"))
    if name == "objects_scatter":
        assert objects.set("scatter_fill", "Density")
        assert objects.set("scatter_shape", "Ring")
        assert objects.palette_add()
    browser, panel = shell.browser, shell.right_panel
    browser.set_collapsed(False)
    browser.set_chip("Props")
    if name == "browser_list":
        browser.toggle_mode()
    if name in ("selection_mixed", "history"):
        objects.select([11])
        objects.set_field("health", 10)
    if name == "history":
        objects.select([12])
        objects.set_field("angle_z", 90)
        panel.tabs.setCurrentWidget(panel.history)
    if name == "selection_mixed":
        objects.select([11, 12, 14])
        panel.tabs.setCurrentWidget(panel.selection)
    if name == "outliner":
        objects.select([12])
        panel.tabs.setCurrentWidget(panel.outliner)
    if name == "objects_dock_categories":
        # Phase 5 M3 (G20): the Outliner's category tree narrowed by a search, Modern's
        # counterpart of the Legacy Objects dock's Category column and filter.
        panel.tabs.setCurrentWidget(panel.outliner)
        panel.outliner.search.setText("PROP")
    if name == "objects_details":
        objects.select([12])
        panel.focus_details("objects")
    browser.flush()


def _settle_object_scene(name, window, shell):
    browser = shell.browser
    browser.flush()
    if name == "asset_preview":
        browser.open_preview(browser.proxy.index(0, 0))
        preview = browser.preview
        preview.timer.stop()  # the first still, not a turntable frame
        QApplication.processEvents()
        preview.move(window.mapToGlobal(window.rect().center()) - preview.rect().center())
        assert preview.isVisible() and preview.card is not None
    if name.startswith("browser_"):
        assert browser.list_mode == (name == "browser_list") and browser.proxy.rowCount()
    panel = shell.right_panel
    if name in ("outliner", "objects_dock_categories"):
        QApplication.processEvents()  # a shown Outliner builds its rows on the next turn
        panel.outliner.tree.expandAll()
        assert panel.outliner.model.rowCount()
        if name == "objects_dock_categories":
            assert panel.outliner.proxy.rowCount()
    if name == "history":
        assert panel.history.entries.count() == 3
    QApplication.processEvents()


@contextmanager
def scene(name: str):
    """Build each scene from fresh settings; no dependence on prior captures.

    Empty-document chrome is intentional: it needs no local game or map data.
    Object scenes use synthetic kernel fixture bytes and fake thumbnails.
    The minimap uses a fixed swatch in place of its asynchronous worker result.
    """
    if name not in SCENES:
        raise ValueError(f"Unknown golden scene: {name}")
    variant, name = scene_variant(name), base_name(name)
    from tededit.ui import main_window
    from tededit.ui.hints import HINTS
    app = QApplication.instance() or QApplication([])
    with real_ui_font() as font, tempfile.TemporaryDirectory(prefix="tededit-golden-") as temporary:
        settings = QSettings(str(Path(temporary)/"settings.ini"), QSettings.Format.IniFormat)
        settings.setValue("terrainRenderer", "OpenGL")
        with patch.object(main_window, "QSettings", lambda *args: settings), \
                patch.object(main_window, "find_game_roots", lambda: []), \
                patch.object(main_window, "create_terrain_view", _Viewport), \
                patch.dict(os.environ, {"TEDEDIT_AUTOSAVE_DIR": str(Path(temporary)/"autosave"),
                                        "TEDEDIT_USER_LIBRARY": str(Path(temporary)/"library")}):
            window = main_window.MainWindow()
            try:
                window.setFont(font)
                window.setWindowTitle("TED-Edit golden")
                window.resize(1024 if name == "minimum_overflow" else 1280,
                              768 if name == "minimum_overflow" else 800)
                window.show()
                if name != "banner":   # fresh settings would show the first-run banner in every scene
                    window.settings.setValue("modern/bannerSeen", True)
                window.controllers.session_controller.set("theme", variant)   # Modern builds in this variant
                window._replace_shell("modern")
                shell = window.shell
                if shell.name != "modern":
                    raise RuntimeError(f"{name}: Modern was refused: {window.statusBar().currentMessage()}")
                if name in OBJECT_SCENES:
                    _object_scene(name, window, shell, temporary)
                elif name in TOOL_SCENES:
                    _tool_scene(name, window, shell, temporary)
                else:
                    tool = name if name in ("height", "texture", "passability", "water") else "height"
                    shell.show_entry(tool.title())
                shell.hint.close_hint()
                shell.minimap.debounce.stop()
                shell.minimap._cancel()
                shell.minimap.image = QImage(256, 256, QImage.Format.Format_RGBA8888)
                shell.minimap.image.fill(QColor("#57664f"))
                if name.startswith("height_details"):
                    shell.right_panel.focus_details("height")
                    shell.right_panel.pin(name.endswith("_pinned"))
                if name == "palette_over":
                    window.controllers.registry.run("palette.open")
                    window.command_palette.query.setText("over")
                if name == "hint":
                    shell.hint.book.reset()
                    shell.hint.activate("Height")
                    assert shell.hint.message.text() == HINTS["Height"]
                if name == "toast":
                    shell.toasts.show_status("warning", "Height: the stroke left the map")
                    shell.toasts.expiry.stop()                # a still toast, not a timed one
                    # The app raises a newly shown group at the next presented
                    # frame (ViewportOverlays._raise_groups); the substitute
                    # viewport never presents, so raise it here.
                    shell.toasts.raise_()
                    assert shell.toasts.messages
                if name == "banner":
                    assert shell.banner.isVisible()
                assert shell.variant == variant
                window.statusBar().clearMessage()
                shell.status.set_segment("message", "Ready")
                for _ in range(3):
                    app.processEvents()
                shell.context_bar._fit_to_width()
                for widget in (window, *window.findChildren(QWidget)):
                    widget.setFont(font)
                    widget.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
                    widget.setAttribute(Qt.WidgetAttribute.WA_AlwaysShowToolTips, False)
                    if widget.hasFocus():
                        widget.clearFocus()
                app.processEvents()
                size = (1024, 768) if name == "minimum_overflow" else (1280, 800)
                window.resize(*size)
                app.processEvents()
                assert (window.width(), window.height()) == size
                assert window.shell is shell and window.shell.name == "modern"
                if name in RESCROLLED_SCENES:
                    # The font pass and the resize re-lay the page, so scroll to the scene's
                    # editor last, from the top, whatever height the page had while staged.
                    shell.right_panel.scroll.verticalScrollBar().setValue(0)
                    _scroll_to_scene_editor(name, shell)
                    app.processEvents()
                if name == "palette_over":
                    palette = window.command_palette
                    palette.move(window.mapToGlobal(window.rect().center())-palette.rect().center())
                    assert palette.isVisible() and palette.query.text() == "over"
                if name == "hint":
                    assert shell.hint.isVisible()
                if name in OBJECT_SCENES:
                    _settle_object_scene(name, window, shell)
                # Overflow hides holders; let the bar's layout settle on the
                # final widths before capture, or segments render squeezed.
                for _ in range(2):
                    shell.context_bar._fit_to_width()
                    app.processEvents()
                yield window
            finally:
                for controller in (window.controllers.cinematics, window.controllers.events):
                    controller.prompts.ask = lambda *args, **kwargs: "Discard"   # scenes never save
                window._detach_tasks()
                window._detach_document()
                window.autosave.close()
                window.close()
                window.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                app.processEvents()
                from tededit.ui.theme import set_default_variant
                set_default_variant("dark")   # a light scene must not theme the next test's trees


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--update", nargs="*", choices=SCENES, metavar="NAME",
                        help="Regenerate the named scenes, or all scenes if no names are supplied")
    action.add_argument("--diff", choices=SCENES, metavar="NAME")
    args = parser.parse_args(argv)
    directory = reference_dir()
    directory.mkdir(parents=True, exist_ok=True)
    if args.update is not None:
        names: list[str] | tuple[str, ...] = args.update or SCENES
        entries: dict[str, dict[str, str | list[int]]] = (
            json.loads(MANIFEST.read_text(encoding="utf-8")) if args.update else {}
        )
        for name in names:
            with scene(name) as window:
                image = capture(window)
            path = directory/(name+".png")
            if not image.save(str(path), "PNG"):
                raise OSError(f"Unable to save golden scene {name}")
            entries[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "size": [image.width(), image.height()]}
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(entries, indent=2)+"\n", encoding="utf-8")
        print(f"Updated {len(names)} golden scenes")
    else:
        entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
        reference = reference_image(args.diff, entries[args.diff])
        with scene(args.diff) as window:
            actual = capture(window)
        if actual.size() != reference.size():
            raise ValueError("Cannot diff images with different sizes")
        pixels = np.abs(rgba_pixels(actual).astype(np.int16)-rgba_pixels(reference).astype(np.int16)).astype(np.uint8)
        pixels[:, :, 3] = 255
        diff = QImage(pixels.data, actual.width(), actual.height(), pixels.strides[0],
                      QImage.Format.Format_RGBA8888).copy()
        if not diff.save(str(directory/(args.diff+"-diff.png")), "PNG"):
            raise OSError("Unable to save diff image")
        print(f"Diff written for {args.diff}; changed fraction {compare(actual, reference)[1]:.6f}")
    return 0


def main(argv=None) -> int:
    try:
        return _main(argv)
    except (FontUnavailable, SceneUnavailable) as exc:
        print(f"Skipped golden capture: {exc}")
        return 0


if __name__ == "__main__":
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_SCALE_FACTOR"] = "1"
    raise SystemExit(main())
