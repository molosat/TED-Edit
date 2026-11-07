"""Classic texture requests reuse the asset browser's archive snapshots and workers.
Only queued results and QImages belong here; no document or global cache is mutated.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QThreadPool, Signal
from PySide6.QtGui import QImage

from ..asset_browser import AssetCard, _TextureJob, _TextureSources
from ..bindings import Links
from ..timers import call_later

if TYPE_CHECKING:
    from ...gamedata import GameData
    from ..shells.legacy import LegacyShell


class TextureLoader(QObject):
    # Worker completions are coalesced before the slot grid or decal picker repaints.
    textures_loaded = Signal()

    def __init__(self, shell: LegacyShell, parent: QObject, *, opaque: bool = False) -> None:
        super().__init__(parent)
        self.shell: LegacyShell = shell
        self._opaque: bool = opaque
        self._game: GameData | None = None
        self._names: tuple[str, ...] = ()
        self._cards: dict[str, AssetCard] = {}
        self._jobs: dict[AssetCard, _TextureJob] = {}
        self.images: dict[str, QImage] = {}
        self.reasons: dict[str, str] = {}
        self._job_links: dict[AssetCard, Links] = {}
        self._scheduled = False
        self._released = False
        self._needs_flush = False

    def request(self, names: tuple[str, ...]) -> None:
        game: GameData | None = self.shell.window.game_data
        if game is self._game and names == self._names:
            if self._needs_flush:
                self.schedule()
            return
        self._names = names
        if game is not self._game:
            self._game = game
            self._cards.clear()
            self.images.clear()
            self.reasons.clear()
        self._cards = {name: self._cards.get(name) or AssetCard(name, "texture") for name in names if name}
        self.schedule()

    def schedule(self) -> None:
        if not self._scheduled and not self._released:
            self._needs_flush = True
            self._scheduled = True
            call_later(0, self, self._flush)

    def _flush(self) -> None:
        self._scheduled = False
        if self._released:
            return
        # Keep blocked work dirty so the next page refresh can reschedule it without polling a swap.
        if self.shell._parked or self.shell.window.interface_switcher.pending is not None:
            return
        self._needs_flush = False
        if self._game is not None:
            sources: _TextureSources = _TextureSources(self._game)
            for name, card in self._cards.items():
                was_requested: bool = name in self.images or name in self.reasons or card in self._jobs
                if was_requested:
                    continue
                job: _TextureJob = _TextureJob(card, sources, opaque=self._opaque)
                self._jobs[card] = job
                self._register_handlers(job)
                QThreadPool.globalInstance().start(job)
        self.textures_loaded.emit()

    def _register_handlers(self, job: _TextureJob) -> None:
        links: Links = Links()
        links.connect(job.signals.ready, self._on_job_texture_ready)
        self._job_links[job.card] = links

    def _on_job_texture_ready(self, card: AssetCard, image: QImage, reason: str) -> None:
        self._jobs.pop(card, None)
        links: Links | None = self._job_links.pop(card, None)
        if links is not None:
            links.release()
        # A replacement map, slot name or game can reuse a name while old work runs.
        if self._released or self._cards.get(card.name) is not card:
            return
        if not image.isNull():
            self.images[card.name] = image
        self.reasons[card.name] = reason
        self.schedule()

    def release(self) -> None:
        self._released = True
        for links in self._job_links.values():
            links.release()
        self._job_links.clear()
