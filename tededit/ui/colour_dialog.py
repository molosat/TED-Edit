"""A non-modal colour dialog that previews while it is open (I11, Decision
12's neighbour in the Phase 5 plan, verification criteria).

The dialog emits ``previewed(rgb)`` on every colour change, ``accepted_colour
(rgb)`` on OK and ``cancelled()`` on Cancel or close. The swatch that opens it
routes previews of an OVERRIDABLE field to its controller (which hands the
override to the 3D view); any other colour previews the swatch alone.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QColorDialog, QWidget

if TYPE_CHECKING:
    from ..controllers.base import ToolController

RGB = tuple[float, float, float]

# The colours the D3D9 renderer reads directly (terrain_lighting and water):
# the sun's diffuse, ambient and specular, the shadow colour, the two fill
# lights' diffuse, the fog colour and the two water colours. The OpenGL path
# reads none of them (Q5), so there the swatch alone previews.
OVERRIDABLE = frozenset({
    "env.sun_diffuse", "env.sun_ambient", "env.sun_specular", "env.shadow_color",
    "env.fill1_diffuse", "env.fill2_diffuse", "env.fog_color",
    "terrain.water_color_1", "terrain.water_color_2",
})


def rgb_of(colour):
    return (colour.redF(), colour.greenF(), colour.blueF())


class LiveColourDialog(QColorDialog):
    previewed = Signal(object)        # (r, g, b) floats in [0, 1]
    accepted_colour = Signal(object)
    cancelled = Signal()

    def __init__(self, rgb, parent=None, title=""):
        super().__init__(QColor.fromRgbF(*(rgb or (0., 0., 0.))), parent)
        if title:
            self.setWindowTitle(title)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.currentColorChanged.connect(self._preview)
        self.accepted.connect(self._accept)
        self.rejected.connect(self.cancelled)

    def _preview(self, colour):
        if colour.isValid():
            self.previewed.emit(rgb_of(colour))

    def _accept(self):
        self.accepted_colour.emit(rgb_of(self.currentColor()))


class ColourPreviewer:
    """One swatch's open dialog and its routing: previews go to the controller
    when the field is OVERRIDABLE, the swatch paints every preview, OK commits
    through ``commit`` (one entry) and Cancel restores through ``restore``.
    The controller's ``colour_preview_cancelled`` (a shell swap, a map
    replacement) closes the dialog."""

    def __init__(self, owner: QWidget, controller: "ToolController | None", field: str, *,
                 paint: Callable[[RGB], None], commit: Callable[[RGB], None], restore: Callable[[], None],
                 preserve_unchanged: bool = False) -> None:
        self.owner, self.controller, self.field = owner, controller, field
        self.paint, self.commit, self.restore = paint, commit, restore
        self.dialog: LiveColourDialog | None = None
        self._preserve_unchanged: bool = preserve_unchanged
        self._opened_colour: str = ""

    @property
    def routed(self):
        return self.controller is not None and self.field in OVERRIDABLE

    def open(self, rgb: RGB, title: str = "") -> LiveColourDialog:
        self.close()
        dialog = LiveColourDialog(rgb, self.owner, title)
        dialog.previewed.connect(self._previewed)
        dialog.accepted_colour.connect(self._accepted)
        dialog.cancelled.connect(self._cancelled)
        if self.controller is not None:
            self.controller.colour_preview_cancelled.connect(self._externally_cancelled)
            self.controller.colour_dialog_opened()     # a swap or a map replacement closes an unrouted dialog too
        self.dialog = dialog
        self._opened_colour = dialog.currentColor().name()
        dialog.show()        # show(), not open(): open() forces window modality
        return dialog

    def _previewed(self, rgb):
        self.paint(rgb)
        if self.routed:
            self.controller.preview_colour(self.field, rgb)

    def _accepted(self, rgb: RGB) -> None:
        # QColorDialog shows quantized channels. Reaccepting that colour must keep the stored floats.
        unchanged: bool = self._preserve_unchanged and QColor.fromRgbF(*rgb).name() == self._opened_colour
        self._release()
        if unchanged:
            self.restore()
        else:
            self.commit(rgb)
        if self.controller is not None:
            self.controller.end_colour_preview()

    def _cancelled(self):
        if self.dialog is None:
            return
        self._release()
        if self.controller is not None:
            self.controller.cancel_colour_preview()
        self.restore()

    def _externally_cancelled(self):
        dialog = self.dialog
        if dialog is None:
            return
        self._release()
        dialog.reject()
        self.restore()

    def _release(self):
        dialog, self.dialog = self.dialog, None
        if self.controller is not None:
            self.controller.colour_dialog_closed()
            try:
                self.controller.colour_preview_cancelled.disconnect(self._externally_cancelled)
            except (RuntimeError, TypeError):
                pass
        if dialog is not None:
            dialog.deleteLater()

    def close(self):
        dialog = self.dialog
        if dialog is not None:
            self._release()
            dialog.reject()
