"""The Classic five-column texture-slot picker changes only the brush selection.
TextureLoader supplies asynchronous images; the palette remains the fallback.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QModelIndex, QRect, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QResizeEvent, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QCompleter, QLineEdit, QListView, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QWidget

from ...controllers.schema import Choice
from ...raster import slot_palette
from ..bindings import Links
from ..timers import call_later
from .texture_loader import TextureLoader

if TYPE_CHECKING:
    from ...document import MapDocument
    from ..bindings import _BindingScope
    from ..shells.legacy import LegacyShell

COLUMN_COUNT = 5
CELL_SIZE_PX = 40
GRID_HEIGHT_PX = 180
CELL_INSET_PX = 3
SELECTION_WIDTH_PX = 2
NO_GAME_REASON = "No game data; showing slot colours and numbers"


class SlotDelegate(QStyledItemDelegate):
    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        grid: SlotGrid = self.parent()
        slot: int = index.data(Qt.ItemDataRole.UserRole)
        name: str = grid.texture_name(slot)
        rect: QRect = option.rect.adjusted(CELL_INSET_PX, CELL_INSET_PX, -CELL_INSET_PX, -CELL_INSET_PX)
        painter.save()
        painter.fillRect(rect, grid.colours[slot])
        image: QImage | None = grid.loader.images.get(name)
        if image is not None:
            painter.drawImage(rect, image)
        painter.fillRect(rect.left(), rect.bottom() - option.fontMetrics.height(),
                         rect.width(), option.fontMetrics.height(), QColor("white"))
        painter.setPen(QColor("black"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter, str(slot))
        if option.state & QStyle.StateFlag.State_Selected:
            painter.setPen(QPen(option.palette.highlight().color(), SELECTION_WIDTH_PX))
            painter.drawRect(rect)
        painter.restore()


class SlotGrid(QListView):
    # Mouse/keyboard selection announces a brush slot to the schema binder.
    slot_selected = Signal()

    def __init__(self, shell: LegacyShell, scope: _BindingScope, parent: QWidget) -> None:
        super().__init__(parent)
        self.shell: LegacyShell = shell
        self._choices: tuple[Choice, ...] = ()
        # Slot colours are format constants; each painted cell reuses the same palette.
        self.colours: tuple[QColor, ...] = tuple(QColor(*map(int, colour)) for colour in slot_palette())
        self._links: Links = Links()
        self.loader: TextureLoader = TextureLoader(shell, self)
        self.setModel(QStandardItemModel(self))
        self.setItemDelegate(SlotDelegate(self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setWrapping(True)
        self.setUniformItemSizes(True)
        self.setGridSize(QSize(CELL_SIZE_PX, CELL_SIZE_PX))
        self.setFixedHeight(GRID_HEIGHT_PX)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._register_handlers()
        scope.bind(self, "texture.slot", signal=self.slot_selected)

    def _register_handlers(self) -> None:
        self._links.connect(self.selectionModel().currentChanged, self._on_selection_current_changed)
        self._links.connect(self.loader.textures_loaded, self._on_loader_textures_loaded)

    def texture_name(self, slot: int) -> str:
        document: MapDocument | None = self.shell.window.session.map_document
        return document.layer_names[slot] if document is not None else ""

    def replace_choices(self, choices: tuple[Choice, ...], current: object) -> None:
        blocker: QSignalBlocker = QSignalBlocker(self)
        self._choices = choices
        self.model().clear()
        for choice in choices:
            item: QStandardItem = QStandardItem(choice.label)
            item.setData(choice.value, Qt.ItemDataRole.UserRole)
            item.setEditable(False)
            item.setEnabled(choice.enabled)
            item.setToolTip(choice.reason or choice.label)
            self.model().appendRow(item)
        self.set_binding_value(current)
        blocker.unblock()
        self.refresh()

    def choice_items(self) -> tuple[Choice, ...]:
        return self._choices

    def binding_value(self) -> int | None:
        return self.currentIndex().data(Qt.ItemDataRole.UserRole)

    # bindings.display_matches calls value() when checking unchanged pending edits.
    value = binding_value

    def set_binding_value(self, value: object) -> None:
        index: QModelIndex = next((self.model().index(row, 0) for row, choice in enumerate(self._choices)
                                  if choice.value == value), QModelIndex())
        self.setCurrentIndex(index)

    def _on_selection_current_changed(self, _current: QModelIndex, _previous: QModelIndex) -> None:
        if self.currentIndex().isValid():
            self.slot_selected.emit()

    def refresh(self) -> None:
        self.loader.request(tuple(self.texture_name(choice.value) for choice in self._choices))

    def _on_loader_textures_loaded(self) -> None:
        for row, choice in enumerate(self._choices):
            reason: str = self.loader.reasons.get(self.texture_name(choice.value), "")
            tooltip: str = reason or (NO_GAME_REASON if self.loader._game is None else choice.label)
            item: QStandardItem = self.model().item(row)
            if item.toolTip() != tooltip:
                item.setToolTip(tooltip)
        self.viewport().update()

    def resizeEvent(self, event: QResizeEvent) -> None:
        width_px: int = max(1, self.viewport().width() // COLUMN_COUNT)
        self.setGridSize(QSize(width_px, CELL_SIZE_PX))
        super().resizeEvent(event)

    def release(self) -> None:
        self._links.release()
        self.loader.release()


class ClassicSlotSearch(QLineEdit):
    def __init__(self, grid: SlotGrid, parent: QWidget) -> None:
        super().__init__(parent)
        self.grid: SlotGrid = grid
        completer: QCompleter = QCompleter(grid.model(), self)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.setCompleter(completer)
        self.setPlaceholderText("Search slots…")
        self.setClearButtonEnabled(True)
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.completer().activated[str].connect(self._on_completer_activated)
        self.returnPressed.connect(self._on_search_return_pressed)

    def _on_completer_activated(self, text: str) -> None:
        matches: list[QModelIndex] = self.grid.model().match(
            self.grid.model().index(0, 0), Qt.ItemDataRole.DisplayRole, text, 1, Qt.MatchFlag.MatchExactly)
        if matches and self.grid.isEnabled():
            self.grid.setCurrentIndex(matches[0])
            call_later(0, self, self._clear_search)

    def _on_search_return_pressed(self) -> None:
        self.completer().setCompletionPrefix(self.text())
        if self.text() and self.completer().completionCount():
            self._on_completer_activated(self.completer().currentCompletion())

    def _clear_search(self) -> None:
        self.clear()
