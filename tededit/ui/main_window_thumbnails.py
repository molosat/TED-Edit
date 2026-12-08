# MainWindow's thumbnails: starting, parking and resuming the type thumbnail work, its results, the slot
# and prefab thumbnails and the thumbnail settings. Does not render or cache them (ui/thumbnails.py).

from functools import partial
from itertools import chain
from typing import Any
from PySide6.QtWidgets import QDialog, QMessageBox
from .background import load_slot_thumbnails
from .main_window_loading import TaskKind
# Names tests patch on main_window are read as main_window.NAME so the patch reaches this code.
# Import main_window first; this module is its mixin.
from . import main_window


class MainWindowThumbnails:
    """The thumbnails half of MainWindow; mixed into MainWindow, never used alone."""

    def prefab_thumbnail(self, ids):
        """PNG bytes of the 2D map over the objects ``ids`` (their box grown
        by 40 world units, squared), THUMBNAIL pixels square; None without a
        2D view."""
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF
        from PySide6.QtGui import QImage, QPainter
        from ..prefabs import THUMBNAIL
        view, document = getattr(self, "view", None), self.document
        if view is None or document is None or not ids or view.scene() is None:
            return None
        objects = [document.object(oid) for oid in ids]
        xs = [o.position[0] for o in objects]
        ys = [o.position[1] for o in objects]
        side = max(max(xs) - min(xs), max(ys) - min(ys)) + 80.0
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        source = QRectF((cx - side / 2) / 20, -(cy + side / 2) / 20, side / 20, side / 20)
        image = QImage(THUMBNAIL, THUMBNAIL, QImage.Format.Format_ARGB32)
        image.fill(0xff1d232c)
        painter = QPainter(image)
        view.scene().render(painter, QRectF(0, 0, THUMBNAIL, THUMBNAIL), source)
        painter.end()
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, "PNG")
        buffer.close()
        return bytes(data)

    def _thumbnail_progress_changed(self, done: int, total: int) -> None:
        self.thumbnail_progress = done, total
        if self.shell.name == "legacy" and done < total:
            self.shell.status.show_progress(f"Thumbnails: {done} / {total}")

    def open_thumbnail_settings(self):
        from PySide6.QtWidgets import QVBoxLayout
        from .settings_thumbnails import ThumbnailSettingsPage
        if not hasattr(self, "thumbnail_settings_dialog"):
            self.thumbnail_settings_dialog = QDialog(self)
            self.thumbnail_settings_dialog.setWindowTitle("Settings > Thumbnails")
            self.thumbnail_settings_page = ThumbnailSettingsPage(self, self.thumbnail_settings_dialog)
            layout = QVBoxLayout(self.thumbnail_settings_dialog)
            layout.addWidget(self.thumbnail_settings_page)
            self.thumbnail_settings_dialog.resize(640, 360)
            from .theme import apply_theme
            apply_theme(self.thumbnail_settings_dialog)
        else:
            from .theme import apply_theme, default_variant
            if self.thumbnail_settings_dialog.property("tedThemeVariant") != default_variant():
                apply_theme(self.thumbnail_settings_dialog, default_variant(), independent=True)   # re-shown after a theme change made from Legacy
        self.thumbnail_settings_page.refresh()
        self.thumbnail_settings_dialog.show()
        self.thumbnail_settings_dialog.raise_()
        return True

    def rebuild_thumbnails(self):
        if QMessageBox.question(self, "Rebuild Thumbnails",
                "Regenerate every thumbnail, including successful and failed cards?") != QMessageBox.Yes:
            return False
        self.thumbnail_manager.rebuild()
        return True

    def _on_thumbnail_hold_timer_timeout(self) -> None:
        # An orbit or pan held past the hold keeps the thumbnails paused too.
        if self._user_gesture():
            self._thumbnail_hold_timer.start(main_window.THUMBNAIL_RESUME_AFTER_GESTURE_MS)
            return
        self.thumbnail_manager.set_paused(False)

    def _apply_thumbnails_result(self, key: tuple[Any, ...], result: Any) -> None:
        self.thumbnail_manager.accept_fingerprints(key[2], result)

    def _apply_thumbnail_sources_result(self, key: tuple[Any, ...], result: Any) -> None:
        if key[2] != self.thumbnail_manager.generation:
            return
        if isinstance(result, Exception):
            self.thumbnail_manager.drop_last_session_cards()
            self.statusBar().showMessage(f'Thumbnails unavailable. {result}')
        elif self._map_loading():
            # Fingerprinting is seconds of background Python: started now
            # it would share the GIL with the map's own asset uploads. It
            # starts when the load ends (_load_progressed), or after the
            # fallback delay should the 3D view stop presenting first.
            self._thumbnails_parked = (key[2], result)
            self._thumbnail_resume_timer.start(main_window.LOAD_RESUME_FALLBACK_MS)
        else:
            self._launch_thumbnails(key[2], result)

    def _apply_slot_thumbnails_result(self, key: tuple[Any, ...], result: Any) -> None:
        # Only the latest request: an older one (other slot names)
        # delivered late must not replace the newer thumbnails.
        if key != self._slot_thumbnails_requested or key[2] != self._map_generation:
            return
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"Slot thumbnails unavailable. {result}")
            return
        images, _failures = result
        self.controllers.texture.set_thumbnails(key[3], images)

    def _start_thumbnail_task(self, generation, operation):
        self._start_task((TaskKind.THUMBNAILS, self._game_generation, generation), operation)

    def _start_thumbnails(self, catalogue):
        from .background import thumbnail_sources
        if self.game_data is None:
            return
        self._thumbnails_parked = None
        self._thumbnail_resume_timer.stop()
        # Resolver construction and fingerprinting both stay on the task pool.
        # The asset browser shows the open map's kind: index those types first.
        shown = getattr(self.session.map_document, 'kind', 'land')
        kinds = sorted(('land', 'space'), key=lambda kind: kind != shown)
        # The asset browser also shows the game's template index (types the Add Object catalogue
        # leaves out, such as skydomes); each card needs a render job or a failure to resolve.
        # The index is applied before the catalogue is built (_apply_templates_result).
        game_templates: dict[str, Any] = self.template_provider.game   # kind -> kernel TemplateIndex
        choices: list[tuple[str, str]] = []
        for kind in kinds:
            game_names: tuple[str, ...] = game_templates[kind].templates if kind in game_templates else ()
            choices.extend((name, kind) for name in dict.fromkeys(chain(catalogue.offered[kind], game_names)))
        manager = self.thumbnail_manager
        manager.stop()
        data = self.game_data
        root, mods, cache_root = data.root, tuple(getattr(data, 'mods', ()) or ()), getattr(data, 'cache_root', None)
        def prepare():
            assets, xml = thumbnail_sources(root, mods, cache_root)
            return assets, xml, choices
        self._start_task((TaskKind.THUMBNAIL_SOURCES, self._game_generation, manager.generation), prepare)

    def _launch_thumbnails(self, generation, sources):
        self._thumbnails_parked = None
        self._thumbnail_resume_timer.stop()
        if generation != self.thumbnail_manager.generation or self.game_data is None:
            return   # stopped (a game change) since the sources were prepared
        assets, xml, choices = sources
        try:
            self.thumbnail_manager.start(assets, xml, choices)
        except Exception as exc:  # thumbnails never break a game load (§6)
            self.thumbnail_manager.stop()
            self.thumbnail_manager.drop_last_session_cards()
            self.statusBar().showMessage(f'Thumbnails unavailable. {exc}')

    def _launch_parked_thumbnails(self):
        if self._thumbnails_parked is not None:
            self._launch_thumbnails(*self._thumbnails_parked)

    def _resume_thumbnails(self):
        """Start the thumbnails parked behind a map load once it is over."""
        if self._thumbnails_parked is not None and not self._map_loading():
            self._launch_thumbnails(*self._thumbnails_parked)

    def _request_slot_thumbnails(self):
        """The slot pickers' thumbnails (X2): every named slot's texture,
        downscaled off the GUI thread. Queued after the map-load tasks (it is
        not one of them); needs game data and an editable land map."""
        doc = self.document
        if (self.game_data is None or doc is None or not getattr(doc, "editable", False)
                or getattr(doc, "kind", None) != "land" or getattr(doc, "layers", None) is None):
            return      # unknown: never request
        root = getattr(self.game_data, "root", None)
        if root is None:
            return
        names = tuple(doc.layer_names)
        key = (TaskKind.SLOT_THUMBNAILS, self._game_generation, self._map_generation, names)
        if self._slot_thumbnails_requested == key:
            return
        self._slot_thumbnails_requested = key
        options = {"mods": self._mods} if self._mods else {}
        self._start_task(key, partial(load_slot_thumbnails, root, names, **options))
