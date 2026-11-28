"""Local references are optional; stale references are an error, never a skip."""
import hashlib
import json

import numpy as np
import pytest
from PySide6.QtGui import QColor, QFontDatabase, QFontMetrics, QImage, QPainter
from PySide6.QtWidgets import QApplication, QPushButton
from tededit.ui.settings_dock import EnvironmentEditor
from tededit.tools import golden
from tededit.tools import ui_font
from test_ui_shells import app  # noqa: F401
from test_ui_modern_scaling import readable_control_errors


@pytest.mark.parametrize("name", golden.SCENES)
def test_modern_golden(name, app):
    manifest = json.loads(golden.MANIFEST.read_text(encoding="utf-8"))
    assert set(manifest) == set(golden.SCENES)
    try:
        reference = golden.reference_image(name, manifest[name])
    except FileNotFoundError:
        pytest.skip(golden.UPDATE_MESSAGE)
    try:
        with golden.scene(name) as window:
            ok, fraction = golden.compare(golden.capture(window), reference)
    except (golden.FontUnavailable, golden.SceneUnavailable) as exc:
        pytest.skip(str(exc))
    assert ok, f"{name}: {fraction:.3%} changed; use --diff {name}"


TABS = {"selection_mixed": "Selection", "outliner": "Outliner", "history": "History",
        "objects_dock_categories": "Outliner", "objects_details": "Tool Details", "objects_scatter": "Tool Details"}
TOOL_STATES = {"decals_bar": ("Decals", "decals"), "tracks_pending": ("Tracks", "tracks"),
               "zones_details": ("AI Zones", "zones"), "cinematics_details_pinned": ("Height", "cinematics"),
               "cinematics_bar_options": ("Cinematics", "cinematics"),
               "cinematics_playback": ("Cinematics", "cinematics"),
               "cinematics_capture_details": ("Cinematics", "cinematics"),
               "events_details": ("Cinematics", "events"), "environment_details": ("Environment", "environment"),
               "water_lava_labels": ("Water", "water"), "environment_map_group": ("Environment", "environment"),
               "zones_bar": ("AI Zones", "zones"), "environment_bar": ("Environment", "environment"),
               "texture_details": ("Texture", "texture"), "passability_details": ("Passability", "passability"),
               "decals_details": ("Decals", "decals"), "tracks_details": ("Tracks", "tracks")}
BAR_SCENES = ("decals_bar", "tracks_pending", "cinematics_bar_options", "cinematics_playback", "zones_bar",
              "environment_bar")


@pytest.mark.parametrize("name", golden.SCENES)
def test_every_scene_builds_its_modern_state(name: str, app: QApplication) -> None:
    """Without local references the comparison above skips, so build each scene
    here: a refused Modern swap or a missing Phase 3 surface fails, never skips."""
    variant, name = golden.scene_variant(name), golden.base_name(name)
    try:
        with golden.scene(name if variant == "dark" else name + golden.LIGHT_SUFFIX) as window:
            shell = window.shell
            assert shell.name == "modern" and window.size().toTuple() in ((1280, 800), (1024, 768))
            assert shell.variant == variant and shell.root.property("tedThemeVariant") == variant
            assert shell.banner.isVisible() == (name == "banner")
            assert not readable_control_errors(shell.context_bar), name
            if name == "toast":
                assert shell.toasts.messages and shell.toasts.isVisible()
            if name in golden.TOOL_SCENES:
                entry, page = TOOL_STATES[name]
                panel = shell.right_panel
                assert shell.entry == entry and panel.controller_id == page, (shell.entry, panel.controller_id)
                assert panel.pinned == (name == "cinematics_details_pinned")
                if name not in BAR_SCENES:
                    assert panel.current_tab() == "Tool Details"   # the others are bar scenes
                if name == "cinematics_playback":
                    hub = window.controllers
                    assert hub.cinematics.clock.state == "paused" and hub.cinematics.get("frame") == 40
                    assert shell.context_bar.findChild(QPushButton, "cinematic.play").isVisible()
                if name == "cinematics_capture_details":
                    editor = shell.right_panel.controls["cinematics.keys"]
                    assert editor.capture_folder.text().endswith("captures") and editor.capture_button.isVisible()
                if name == "tracks_pending":
                    assert window.controllers.tracks.pending.active
                    assert shell.context_bar.findChild(QPushButton, "tracks.finish_track").isVisible()
                if name == "water_lava_labels":
                    assert window.controllers.water.render_mode() == "Lava"
                    assert panel.labels["water"]["water.color_1"].text() == "Crust Specular"
                if name == "environment_map_group":
                    editor: EnvironmentEditor = panel.controls["environment.fields"]
                    assert editor.tabs is None
                    assert not editor.groups["Map"].visibleRegion().isEmpty()
                return
            if name not in golden.OBJECT_SCENES:
                return
            objects = window.controllers.objects
            assert shell.entry == "Objects" and shell.context_bar.controller_id == "objects"
            assert objects.get("mode") == {"objects_place": "Place", "objects_scatter": "Scatter"}.get(name, "Select")
            browser = shell.browser
            assert not browser.collapsed and browser.isVisible() and browser.proxy.rowCount() >= 6
            assert all(card.path for card in browser.model.cards if card.choice is not None)
            assert browser.list_mode == (name == "browser_list")
            assert browser.preview.isVisible() == (name == "asset_preview")
            panel = shell.right_panel
            assert panel.current_tab() == TABS.get(name, "Selection")
            if name == "objects_scatter":
                assert objects.get("scatter_fill") == "Density" and objects.get("scatter_shape") == "Ring"
                assert panel.controller_id == "objects"
                for setting in ("scatter_shape", "scatter_ring_outer_radius", "scatter_ring_inner_radius", "palette"):
                    assert panel.controls[f"objects.{setting}"].isVisible()
                assert panel.controls["objects.palette"].rowCount() == 1
            if name == "selection_mixed":
                assert window.session.selection == (11, 12, 14)
                assert panel.selection.editor.editors["health"].lineEdit().placeholderText() == "Mixed"
            assert window.document.history.labels == (
                ("Edit Initial Health", "Edit Z Angle") if name == "history"
                else ("Edit Initial Health",) if name == "selection_mixed" else ())
    except (golden.FontUnavailable, golden.SceneUnavailable) as exc:
        pytest.skip(str(exc))


def test_compare_pixel_fraction_channel_threshold_and_size():
    reference = QImage(100, 100, QImage.Format_RGBA8888); reference.fill(0xff000000)
    actual = reference.copy(); actual.setPixel(0, 0, 0xff080000)
    assert golden.compare(actual, reference) == (True, 0)
    actual.setPixel(0, 0, 0xff090000)
    assert golden.compare(actual, reference) == (True, .0001)
    assert golden.compare(actual, reference, max_fraction=0) == (False, .0001)
    assert golden.compare(QImage(), reference) == (False, 1)
    assert golden.compare(QImage(2, 2, QImage.Format_RGBA8888), reference) == (False, 1)


def test_missing_stale_and_wrong_size_references(tmp_path):
    entry = {"sha256": "0"*64, "size": [2, 2]}
    with pytest.raises(FileNotFoundError, match=golden.UPDATE_MESSAGE):
        golden.reference_image("test", entry, tmp_path)
    image = QImage(2, 2, QImage.Format_RGBA8888); image.fill(0xffabcdef)
    path = tmp_path/"test.png"; assert image.save(str(path))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        golden.reference_image("test", entry, tmp_path)
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert golden.reference_image("test", entry, tmp_path).size() == image.size()
    entry["size"] = [3, 2]
    with pytest.raises(ValueError, match="size mismatch"):
        golden.reference_image("test", entry, tmp_path)


def test_real_font_is_scoped_even_when_capture_fails(app):
    previous = app.font()
    families = QFontDatabase.families()
    try:
        with ui_font.real_ui_font() as font:
            assert QFontDatabase.families()
            assert app.font().family() == font.family()
            assert all(QFontMetrics(font).inFont(c) for c in "Brush Height Map")
            raise RuntimeError("capture failed")
    except ui_font.FontUnavailable as exc:
        pytest.skip(str(exc))
    except RuntimeError as exc:
        assert str(exc) == "capture failed"
    assert app.font() == previous
    assert QFontDatabase.families() == families


def test_missing_font_has_clear_reason_and_cli_skips(monkeypatch, app, capsys):
    monkeypatch.setattr(ui_font.sys, "platform", "win32")
    monkeypatch.delenv("WINDIR", raising=False)
    with pytest.raises(ui_font.FontUnavailable, match="WINDIR/Fonts/segoeui.ttf"):
        with ui_font.real_ui_font():
            pytest.fail("unavailable font must not produce box-glyph captures")
    # Fail before output-directory creation, without touching local references.
    def unavailable():
        raise ui_font.FontUnavailable("FONT_UNAVAILABLE: no font file")
    monkeypatch.setattr(golden, "reference_dir", unavailable)
    assert golden.main(["--update"]) == 0
    assert "Skipped golden capture: FONT_UNAVAILABLE" in capsys.readouterr().out


def _overlay_like(width=294, height=35):
    """A chip-row stand-in: dark ground, outlined chips and thin text strokes."""
    image = QImage(width, height, QImage.Format.Format_RGBA8888)
    image.fill(QColor(22, 25, 29))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for i, x in enumerate(range(4, width-40, 58)):
        painter.setPen(QColor(90, 100, 110)); painter.setBrush(QColor(38, 44, 50) if i % 2 else QColor(52, 60, 68))
        painter.drawRoundedRect(x, 5, 50, height-10, 6, 6)
        painter.setPen(QColor(220, 225, 230))
        for k in range(6):
            painter.drawLine(x+6+7*k, 11, x+9+7*k, height-12)
    painter.end()
    return image


def _modified(image, change):
    pixels = golden.rgba_pixels(image).copy()
    change(pixels)
    out = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.shape[1]*4, QImage.Format.Format_RGBA8888)
    return out.copy()


def test_overlay_compare_tolerates_rasterization_noise_and_rejects_cover_and_loss(app):
    expected = _overlay_like()
    rng = np.random.default_rng(3)
    def scatter(p):
        # ClearType-like fringes: scattered single-pixel colour errors.
        mask = rng.random(p.shape[:2]) < .05
        p[mask, :3] = np.clip(p[mask, :3].astype(int)+rng.integers(-40, 40, (mask.sum(), 3)), 0, 255)
    def nudge(p):
        p[:, 1:] = p[:, :-1].copy()
    assert golden.overlay_compare(expected, expected)[0]
    assert golden.overlay_compare(_modified(expected, scatter), expected)[0]
    assert golden.overlay_compare(_modified(expected, nudge), expected)[0]
    def cover(colour):
        def change(p):
            p[-12:, :, :3] = colour(p[-12:].shape[:2])
        return change
    terrain = lambda shape: rng.integers(60, 160, (*shape, 3))  # noqa: E731
    flat = lambda shape: np.array((40, 60, 50))  # noqa: E731
    for change in (cover(terrain), cover(flat)):
        assert not golden.overlay_compare(_modified(expected, change), expected)[0]
    def quarter(p):
        p[:, -p.shape[1]//4:, :3] = (40, 60, 50)
    def missing(p):
        p[..., :3] = (40, 60, 50)
    for change in (quarter, missing):
        assert not golden.overlay_compare(_modified(expected, change), expected)[0]
    assert golden.overlay_compare(QImage(), expected) == (False, 1.)
    assert not golden.overlay_compare(_overlay_like(290, 35), expected)[0]


def _minimap_like():
    """Real minimap shading of a gently sloped heightfield: smooth, mid-grey
    content whose block means a textured terrain cover nearly matches."""
    from tededit.ui.minimap import MinimapSnapshot, render_minimap
    y, x = np.mgrid[0:33, 0:33]
    heights = (x*3 + 4*np.sin(y/3)).astype(np.float32)
    rgba = render_minimap(MinimapSnapshot(1, 0, (0., 0., 640., 640.), heights, None, None, "land"), lambda: False)
    return QImage(np.ascontiguousarray(rgba).data, 256, 256, 256*4, QImage.Format.Format_RGBA8888).copy()


def test_overlay_compare_rejects_textured_covers_on_smooth_minimap_shading(app):
    expected = _minimap_like()
    rng = np.random.default_rng(5)
    def nudge(p):
        p[1:] = p[:-1].copy()
    assert golden.overlay_compare(expected, expected)[0]
    assert golden.overlay_compare(_modified(expected, nudge), expected)[0]
    def textured(rows=slice(None), cols=slice(None)):
        def change(p):
            region = p[rows, cols, :3]
            region[...] = rng.integers(60, 160, region.shape)
        return change
    for change in (textured(rows=slice(-12, None)), textured(cols=slice(-64, None)), textured()):
        assert not golden.overlay_compare(_modified(expected, change), expected)[0]


def test_scenes_read_no_user_prefab_library(app):
    # The reference machine's own prefabs never reach a scene: the Prefabs
    # panel reads the scene's temporary folder (X5).
    from tededit import prefabs
    try:
        with golden.scene("hint"):
            folder = prefabs.library_dir()
    except (golden.FontUnavailable, golden.SceneUnavailable) as exc:
        pytest.skip(str(exc))
    assert "tededit-golden-" in str(folder), folder
