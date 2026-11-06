"""Classic decal cells retain the shared picker gestures and painting.
The atlas is decoded by the asset browser worker rather than on page construction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QWidget

from ...controllers.features import ATLAS_MISSING
from ..feature_editors import DecalPicker
from .texture_loader import TextureLoader

if TYPE_CHECKING:
    from ..shells.legacy import LegacyShell

ATLAS_NAME = "D_MASTER_DECAL"


class ClassicDecalPicker(DecalPicker):
    def __init__(self, shell: LegacyShell, parent: QWidget) -> None:
        self.shell: LegacyShell = shell
        super().__init__(shell.window.controllers.decals, parent)
        self.loader: TextureLoader = TextureLoader(shell, self)
        self._register_handlers()
        self.refresh()

    def _register_handlers(self) -> None:
        self._links.connect(self.loader.textures_loaded, self._on_loader_textures_loaded)
        self._links.connect(self.shell.window.controllers.objects.types_changed, self.refresh)

    def _load_atlas(self) -> None:
        # The shared picker calls this during construction and atlas notifications.
        # Classic always uses its worker result, including after a game switch.
        self._image = None
        self.setToolTip(ATLAS_MISSING)
        self.update()
        if hasattr(self, "loader"):
            self.refresh()

    def refresh(self) -> None:
        self.loader.request((ATLAS_NAME,))

    def _on_loader_textures_loaded(self) -> None:
        self._image = self.loader.images.get(ATLAS_NAME)
        reason: str = self.loader.reasons.get(ATLAS_NAME, "")
        self.setToolTip("Click a cell to choose the decal texture" if self._image is not None
                        else ATLAS_MISSING + (f"\n{reason}" if reason else ""))
        self.update()

    def release(self) -> None:
        self.loader.release()
        super().release()
