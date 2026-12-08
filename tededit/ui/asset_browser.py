"""Virtual asset catalogue. Only painted cards request images."""
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from itertools import chain
from pathlib import Path

from PySide6.QtCore import (QAbstractListModel, QEvent, QModelIndex, QObject, QPoint, QPointF, QRect, QRectF,
                            QRunnable, QSize, QSortFilterProxyModel, Qt, QThreadPool, QTimer, Signal)
from PySide6.QtGui import QAction, QColor, QImage, QPaintEvent, QPainter, QPixmap, QPolygonF, QRegion
from PySide6.QtWidgets import (QAbstractButton, QApplication, QButtonGroup, QComboBox, QDialog, QHBoxLayout, QLabel,
                               QLineEdit, QListView,
                               QMenu, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QStyledItemDelegate,
                               QStyleOptionViewItem, QVBoxLayout, QWidget)

from .. import kernel
from ..document import MapDocument
from ..object_categories import CHIPS, OTHER_PROPS, UNCATEGORISED
from ..templates import BROWSER_SOURCE_PREFERENCE, TemplateChoice
from .bindings import Links
from .object_menu import add_set_category_action
from .theme import apply_theme
from .theme.tokens import PANEL_INSET_PX, PANEL_ROW_GAP_PX
from .timers import call_later

LIST_THUMBNAIL_SIZE_PX = 24
GRID_THUMBNAIL_SIZE_PX = 96
CARD_HORIZONTAL_INSET_PX = 8
CARD_VERTICAL_INSET_PX = 4
LIST_THUMBNAIL_LABEL_GAP_PX = 8
GRID_THUMBNAIL_LABEL_GAP_PX = 2
PLACEHOLDER_STROKE_INSET_PX = 0.5
PLACEHOLDER_CORNER_RADIUS_PX = 3
PLACEHOLDER_DIAMOND_RADIUS_RATIO = 1 / 16
GRID_CARD_WIDTH_PX = 112
GRID_CARD_HEIGHT_PX = 122
LIST_CARD_WIDTH_PX = 340
LIST_CARD_HEIGHT_PX = 30
BROWSER_COLLAPSED_HEIGHT_PX = 30
# Keep a full row of grid cards below the category strip's scrollbar.
BROWSER_EXPANDED_HEIGHT_PX = 212
DEFAULT_ASSET_CHIP = OTHER_PROPS
PREVIEW_UNAVAILABLE = "Preview unavailable"


def calculate_thumbnail_rect(card_rect: QRect, list_mode: bool) -> QRect:
    size_px: int = LIST_THUMBNAIL_SIZE_PX if list_mode else GRID_THUMBNAIL_SIZE_PX
    return QRect(card_rect.x() + CARD_HORIZONTAL_INSET_PX, card_rect.y() + CARD_VERTICAL_INSET_PX,
                 size_px, size_px)


@dataclass(eq=False)
class AssetCard:
    name: str
    kind: str
    choice: TemplateChoice | None = None
    category: str = "Unknown"
    source: str = ""
    chip: str = DEFAULT_ASSET_CHIP
    path: str = ""
    failure: str = ""
    feature: object = None   # a decal card's (column, row) or a track card's texture name
    origin: str = ""         # where the type's XML definition was read from (QOL 3.11); "" unknown

    def asset_id(self) -> str:
        assert self.choice is not None
        crc: int | None = self.choice.type_crc
        if crc is None:
            crc = kernel.import_kernel_module("crc").eaw_crc32(self.choice.name)
        return f"0x{crc:08X}"


def origin_text(card):
    """The tooltip line naming where a type's definition comes from."""
    return f"Defined by: {card.origin}" if card.origin else ""


def _pixmap(pixels):
    """An RGBA array (a decal atlas cell or a track texture) as a pixmap."""
    import numpy as np
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    if pixels.ndim != 3 or pixels.shape[2] != 4 or not pixels.size:
        return QPixmap()
    image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(image.copy())


class _ImageSignals(QObject):
    ready = Signal(object, object, str)


class _TextureSources:
    """Borrow the install worker's archive tables; scrolling never indexes a MEG."""
    def __init__(self, game):
        self.layers = tuple((loose, tuple(game._archives[path] for path in megs if path in game._archives))
                            for loose, megs in getattr(game, "_layers", ()))

    def read(self, name):
        basename = name.replace("\\", "/").rsplit("/", 1)[-1]
        stem = Path(basename).stem
        for candidate in (f"DATA/ART/TEXTURES/{stem}.DDS", f"DATA/ART/TEXTURES/{stem}.TGA",
                          f"DATA/ART/TEXTURES/{basename}", name):
            key = candidate.replace("\\", "/").upper()
            for loose, archives in reversed(self.layers):
                if key in loose:
                    return key, loose[key].read_bytes()
                for archive in reversed(archives):
                    entry = archive.table().get(key)
                    if entry is not None:
                        return key, archive.read(entry)
        raise ValueError("Texture is unavailable; reindex the game folder")


TEXTURE_PREVIEW_SIZE_PX = 192


class _TextureJob(QRunnable):
    def __init__(self, card: AssetCard, sources: _TextureSources, *, opaque: bool = False) -> None:
        super().__init__()
        self.card, self.sources = card, sources
        self.opaque: bool = opaque
        self.signals = _ImageSignals()

    def run(self) -> None:
        try:
            from ..dds import decode_dds, decode_tga
            path, raw = self.sources.read(self.card.name)
            pixels = (decode_dds if path.lower().endswith(".dds") else decode_tga)(raw)
            pixels = pixels.copy(order="C")
            image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0],
                           QImage.Format_RGBA8888).copy()
            if self.opaque:
                # Smooth scaling premultiplies alpha and would discard material RGB at alpha zero.
                image = image.convertToFormat(QImage.Format.Format_RGB32)
            image = image.scaled(TEXTURE_PREVIEW_SIZE_PX, TEXTURE_PREVIEW_SIZE_PX,
                                 Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.signals.ready.emit(self.card, image, "")
        except Exception as exc:
            self.signals.ready.emit(self.card, QImage(), str(exc))


class AssetModel(QAbstractListModel):
    def __init__(self, browser):
        super().__init__(browser)
        self.browser = browser
        self.cards = []
        self.rows = {}
        self.images = OrderedDict()
        self.loading: set[AssetCard] = set()
        self.generic = QPixmap(96, 96)
        self.generic.fill(QColor("#333c48"))
        painter = QPainter(self.generic)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor("#9aa8ba"))
        # A drawn diamond, not the "◇" glyph: the glyph's font fallback costs
        # 120-230 ms natively the first time, inside the first Modern swap.
        painter.drawPolygon(QPolygonF([QPointF(48, 42), QPointF(54, 48), QPointF(48, 54), QPointF(42, 48)]))
        painter.end()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.cards)

    def replace(self, cards):
        self.beginResetModel()
        self.cards = cards
        self.rows = {(c.name, c.kind): i for i, c in enumerate(cards)}
        self.images.clear()
        self.loading.clear()
        self.endResetModel()

    def update(self, cards, *, keep_features=False):
        """Show ``cards`` as replace would, changing only the rows that
        differ when the list keeps its keys in order, or moves one key (a
        type that enters or leaves the map moves its card between the map
        and game sections). A kept card is the shown card object with every
        field equal, so its image entry stands; a feature card (a decal cell
        or track texture, whose image comes from controller state) is kept
        so only with ``keep_features`` (that state unchanged since the shown
        cards were made). Anything else resets the model. The caller decides
        that the other image sources are the ones the shown cards were made
        with."""
        old = self.cards
        rows = {(c.name, c.kind): i for i, c in enumerate(cards)}
        if not old or len(old) != len(cards) or len(rows) != len(cards):
            return self.replace(cards)
        moved = [i for i, (a, b) in enumerate(zip(old, cards)) if a.name != b.name or a.kind != b.kind]
        if moved:
            lo, hi = moved[0], moved[-1]
            shown = [(c.name, c.kind) for c in old[lo:hi + 1]]
            keys = [(c.name, c.kind) for c in cards[lo:hi + 1]]
            if shown[1:] == keys[:-1] and shown[0] == keys[-1]:
                source, target = lo, hi            # one card moved down
            elif shown[:-1] == keys[1:] and shown[-1] == keys[0]:
                source, target = hi, lo            # one card moved up
            else:
                return self.replace(cards)
            self.beginRemoveRows(QModelIndex(), source, source)
            gone = old.pop(source)
            self.loading.discard(gone)
            self.images.pop((id(gone), gone.path), None)
            self.endRemoveRows()
            self.beginInsertRows(QModelIndex(), target, target)
            old.insert(target, cards[target])
            self.rows = rows
            self.endInsertRows()
        changed = []
        for row, (now, card) in enumerate(zip(old, cards)):
            # Every field equal (AssetCard keeps its fields in __dict__).
            if now is card or ((keep_features or card.feature is None) and now.__dict__ == card.__dict__):
                continue
            self.loading.discard(now)
            self.images.pop((id(now), now.path), None)
            old[row] = card
            changed.append(row)
        self.rows = rows
        if changed:
            self.notify_rows(changed, roles=[])

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self.cards):
            return None
        card = self.cards[index.row()]
        if role == Qt.DisplayRole:
            return card.name
        if role == Qt.UserRole:
            return card
        if role == Qt.ToolTipRole:
            availability = PREVIEW_UNAVAILABLE if card.failure else ""
            return "\n".join(filter(None, (card.name, card.category, card.source, origin_text(card),
                                             availability, card.failure)))
        if role == Qt.DecorationRole:
            return self.load_image(card)
        return None

    def load_image(self, card):
        key = (id(card), card.path)
        if key in self.images:
            self.images.move_to_end(key)
            return self.images[key]
        if card.feature is not None:
            image = self._feature_image(card)
            return self._remember(key, image) if not image.isNull() else self.generic
        image = QPixmap(card.path) if card.path else QPixmap()
        if image.isNull() and card.chip == "Textures" and not card.failure and card not in self.loading:
            sources = self.browser.texture_sources
            if sources is not None:
                self.loading.add(card)
                job = _TextureJob(card, sources)
                job.signals.ready.connect(self.texture_ready)
                QThreadPool.globalInstance().start(job)
        if image.isNull():
            return self.generic
        return self._remember(key, image)

    def _feature_image(self, card):
        hub = self.browser.window.controllers
        if card.kind == "decal":
            cell = hub.decals.atlas_cell(*card.feature)
            return _pixmap(cell) if cell is not None else QPixmap()
        image = hub.tracks.texture_images.get(str(card.feature).lower())
        return _pixmap(image) if image is not None else QPixmap()

    def _remember(self, key, image):
        self.images[key] = image
        if len(self.images) > 256:
            self.images.popitem(last=False)
        return image

    def texture_ready(self, card, image, reason):
        self.loading.discard(card)
        row = self.rows.get((card.name, card.kind))
        if row is None or self.cards[row] is not card:
            return
        card.failure = reason
        if not image.isNull():
            self._remember((id(card), card.path), QPixmap.fromImage(image))
        self.dataChanged.emit(self.index(row), self.index(row), [Qt.DecorationRole, Qt.ToolTipRole])
        self.browser.refresh_card_preview(card.name, card.kind)

    def update_card(self, name, kind, *, path="", reason=""):
        """Update one card in place and return its row; the caller repaints it."""
        row = self.rows.get((name, kind))
        if row is None:
            return None
        card = self.cards[row]
        # Images are keyed by card and path, so only this card's entries go.
        self.images.pop((id(card), card.path), None)
        card.path, card.failure = path, reason
        self.images.pop((id(card), card.path), None)
        return row

    def notify_rows(self, rows, roles=None):
        """Emit one dataChanged per run of adjacent changed rows (``roles``
        [] for every role)."""
        roles = [Qt.DecorationRole, Qt.ToolTipRole] if roles is None else roles
        start = previous = None
        for row in sorted(row for row in rows if 0 <= row < len(self.cards)):
            if start is not None and row == previous + 1:
                previous = row
                continue
            if start is not None:
                self.dataChanged.emit(self.index(start), self.index(previous), roles)
            start = previous = row
        if start is not None:
            self.dataChanged.emit(self.index(start), self.index(previous), roles)


def _no_origin(_name):
    return ""


def _card_fields(card):
    return (card.name, card.kind, card.choice, card.category, card.source, card.chip, card.path,
            card.failure, card.feature, card.origin)


# Scrolling and typing change what is in view many times a second.
PRIORITY_DELAY_MS = 50

FAVOURITES = "Favourites"      # the chip of the pinned types (Phase 8 X8)


class _AssetFilter(QSortFilterProxyModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.query, self.chip = "", DEFAULT_ASSET_CHIP
        self.favourites = frozenset()     # (casefolded name, kind) of the pinned types

    def filterAcceptsRow(self, row, parent):
        return self.accepts(self.sourceModel().cards[row])

    def accepts(self, card):
        if self.chip == FAVOURITES:
            return ((card.name.casefold(), card.kind) in self.favourites and card.choice is not None
                    and self.query in card.name.casefold())
        return card.chip == self.chip and self.query in card.name.casefold()

    def set_favourites(self, pinned):
        pinned = frozenset(pinned)
        if pinned == self.favourites:
            return
        if self.chip != FAVOURITES:
            self.favourites = pinned
            return
        self.beginFilterChange()
        self.favourites = pinned
        self.endFilterChange(QSortFilterProxyModel.Direction.Rows)

    def refilter(self, query: str, chip: str) -> None:
        query = query.casefold().strip()
        if (query, chip) == (self.query, self.chip):
            return
        self.beginFilterChange()
        self.query, self.chip = query, chip
        self.endFilterChange(QSortFilterProxyModel.Direction.Rows)


class _AssetView(QListView):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.paint_region: QRegion = QRegion()

    def paintEvent(self, event: QPaintEvent) -> None:
        # Qt's system clip is not exposed by QPainter.clipRegion().
        previous_region: QRegion = self.paint_region
        self.paint_region = event.region()
        try:
            super().paintEvent(event)
        finally:
            self.paint_region = previous_region


class _AssetDelegate(QStyledItemDelegate):
    def __init__(self, browser):
        super().__init__(browser.view)
        self.browser = browser

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        if self.browser.list_mode:
            return QSize(LIST_CARD_WIDTH_PX, LIST_CARD_HEIGHT_PX)
        return QSize(GRID_CARD_WIDTH_PX, GRID_CARD_HEIGHT_PX)

    def _palette(self) -> "Palette":
        from .theme import tokens as tk
        return tk.tokens(self.browser.property("tedThemeVariant") or "dark").palette

    def _draw_thumbnail(self, painter: QPainter, image: QPixmap, card: AssetCard, rect: QRect) -> None:
        """The card's thumbnail; a card still waiting for one shows the theme's
        placeholder (a raised tile and a diamond), in either variant."""
        if image is not self.browser.model.generic:
            painter.drawPixmap(rect, image)
            view: _AssetView = self.browser.view
            has_type_image: bool = card.choice is not None and bool(card.path) and not image.isNull()
            if has_type_image and view.isVisible() and view.paint_region.intersects(rect):
                self.browser.type_thumbnail_painted.emit(card.name, card.kind, card.path)
            return
        p = self._palette()
        inset_px: float = PLACEHOLDER_STROKE_INSET_PX
        outline: QRectF = QRectF(rect).adjusted(inset_px, inset_px, -inset_px, -inset_px)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(p.border))
        painter.setBrush(QColor(p.surface_raised))
        painter.drawRoundedRect(outline, PLACEHOLDER_CORNER_RADIUS_PX, PLACEHOLDER_CORNER_RADIUS_PX)
        painter.setPen(QColor(p.text_muted))
        if card.failure and not self.browser.list_mode:
            flags: int = int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap)
            painter.drawText(outline, flags, PREVIEW_UNAVAILABLE)
            return
        painter.setBrush(Qt.BrushStyle.NoBrush)
        center: QPointF = outline.center()
        radius_px: float = rect.width() * PLACEHOLDER_DIAMOND_RADIUS_RATIO
        painter.drawPolygon(QPolygonF([center + QPointF(0, -radius_px), center + QPointF(radius_px, 0),
                                       center + QPointF(0, radius_px), center + QPointF(-radius_px, 0)]))

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        card: AssetCard = index.data(Qt.UserRole)
        image: QPixmap = self.browser.model.load_image(card)
        painter.save()
        from PySide6.QtWidgets import QStyle
        if option.state & QStyle.State_Selected:
            painter.fillRect(option.rect, QColor(self._palette().rail_active))
        text_rect: QRect = option.rect.adjusted(CARD_HORIZONTAL_INSET_PX, CARD_VERTICAL_INSET_PX,
                                                -CARD_HORIZONTAL_INSET_PX, -CARD_VERTICAL_INSET_PX)
        image_rect: QRect = calculate_thumbnail_rect(option.rect, self.browser.list_mode)
        self._draw_thumbnail(painter, image, card, image_rect)
        painter.setPen(option.palette.text().color())
        if self.browser.list_mode:
            availability: str = f"   ·   {PREVIEW_UNAVAILABLE}" if card.failure else ""
            text: str = f"{card.name}{availability}   ·   {card.category}   ·   {card.source}"
            if card.origin:
                text += f"   ·   {card.origin}"
            text_rect.adjust(image_rect.width() + LIST_THUMBNAIL_LABEL_GAP_PX, 0, 0, 0)
        else:
            badge: str = self.browser.badge_text(card)
            if badge:
                self._badge(painter, image_rect.x(), image_rect.y(), image_rect.width(), badge)
            text_rect.adjust(0, image_rect.height() + GRID_THUMBNAIL_LABEL_GAP_PX, 0, 0)
            text = card.name
        painter.drawText(text_rect, Qt.AlignVCenter,
                         painter.fontMetrics().elidedText(text, Qt.ElideRight, text_rect.width()))
        painter.restore()

    @staticmethod
    def _badge(painter, x, y, width, text):
        """The source-mod badge (QOL 3.11): the origin, elided, on a dark
        strip along the thumbnail's top edge."""
        font = painter.font()
        font.setPointSizeF(max(6.0, font.pointSizeF() * .8))
        painter.save()
        painter.setFont(font)
        metrics = painter.fontMetrics()
        label = metrics.elidedText(text, Qt.ElideRight, width - 6)
        strip = QRect(x, y, min(width, metrics.horizontalAdvance(label) + 6), metrics.height() + 2)
        painter.fillRect(strip, QColor(20, 26, 34, 200))
        painter.setPen(QColor("#e4ebf3"))
        painter.drawText(strip, Qt.AlignCenter, label)
        painter.restore()


def _describe(card):
    """The preview's description: the name, then the category, catalogue
    source and (when known) where the definition was read from."""
    return f"{card.name}\n" + " · ".join(filter(None, (card.category, card.source, card.origin)))


class AssetPreview(QDialog):
    def __init__(self, browser):
        super().__init__(browser)
        self.browser = browser
        self.setWindowTitle("Asset preview")
        self.setModal(False)
        self.card = None
        self.yaw = 0
        self.timer = QTimer(self)
        self.timer.setInterval(600)
        self.timer.timeout.connect(self.advance)
        layout = QVBoxLayout(self)
        self.image = QLabel(self)
        self.image.setFixedSize(256, 256)
        self.description = QLabel(self)
        self.description.setWordWrap(True)
        self.description.setTextFormat(Qt.TextFormat.PlainText)
        self.description.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.layer_picker = QComboBox(self)
        self.assign = QPushButton("Assign to layer", self)
        self.assign.clicked.connect(self.assign_texture)
        for widget in (self.image, self.description, self.layer_picker, self.assign):
            layout.addWidget(widget)
        apply_theme(self)

    def present(self, card):
        self.card, self.yaw = card, 0
        texture = card.chip == "Textures"
        self.layer_picker.setVisible(texture)
        self.assign.setVisible(texture)
        self.layer_picker.clear()
        for slot in self.browser.window.controllers.texture.choices("slot"):
            self.layer_picker.addItem(slot.label, slot.value)
        self.draw_still()
        self.show()
        self.raise_()

    def draw_still(self) -> None:
        if self.card is None:
            return
        model: AssetModel = self.browser.model
        path: Path | None = Path(self.card.path) if self.card.path else None
        still: Path | None = path.with_name(f"{path.stem}-{self.yaw}.png") if path else None
        image: QPixmap = QPixmap(str(still)) if still and still.is_file() else model.load_image(self.card)
        self.image.setPixmap(image.scaled(256, 256, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        description: str = _describe(self.card)
        if image is model.generic and self.card in model.loading:
            description += "\nLoading preview…"
        elif image.isNull() or image is model.generic:
            description += f"\n{PREVIEW_UNAVAILABLE}"
            if self.card.failure:
                description += f"\n{self.card.failure}"
        self.description.setText(description)

    def advance(self):
        self.yaw = (self.yaw + 90) % 360
        self.draw_still()

    def assign_texture(self):
        if self.card and self.card.chip == "Textures":
            controller = self.browser.window.controllers.texture
            slot = self.layer_picker.currentData()
            if self.browser.window.controllers.session_controller.choose_texture() is not False and controller.set("slot", slot):
                environment = controller.hub.environment
                self._assignment_reason = ""
                environment.status.connect(self._assignment_status)
                try:
                    accepted = controller.commit_material("terrain.layer_color", self.card.name)
                finally:
                    environment.status.disconnect(self._assignment_status)
                if not accepted:
                    controller.report("warning", f"Texture assignment refused: {self._assignment_reason or 'The layer cannot be edited'}")
                return accepted
        return False

    def _assignment_status(self, level, text):
        if level in ("notice", "warning", "error") and text:
            self._assignment_reason = text

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)


class AssetBrowser(QWidget):
    # The delegate emits after drawing a visible object thumbnail. The native startup gate observes it.
    type_thumbnail_painted = Signal(str, str, str)

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.window = window
        self.controller = window.controllers.objects
        self.links = Links()
        self.collapsed = False
        self.list_mode = False
        self.setObjectName("thumbnailBrowser")
        self.layout_root = QVBoxLayout(self)
        self.layout_root.setContentsMargins(4, 0, 4, 0)
        self.layout_root.setSpacing(2)
        header = QHBoxLayout()
        self.collapse = QPushButton("Assets ▾", self)
        self.collapse.setObjectName("assetBrowserCollapse")
        self.collapse.clicked.connect(self.toggle_collapsed)
        self.search = QLineEdit(self)
        self.search.setObjectName("assetSearch")
        self.search.setPlaceholderText("Search assets…")
        self.search.textChanged.connect(self.refilter)
        self.grid_button = QPushButton("Grid", self)
        self.grid_button.setObjectName("assetGridView")
        self.list_button = QPushButton("List", self)
        self.list_button.setObjectName("assetListView")
        self.view_modes = QButtonGroup(self)
        for button in (self.grid_button, self.list_button):
            button.setCheckable(True)
            button.setProperty("assetChoice", True)
            self.view_modes.addButton(button)
        self.view_modes.buttonClicked.connect(self._on_view_mode_clicked)
        for widget in (self.collapse, self.search, self.grid_button, self.list_button):
            header.addWidget(widget)
        self.layout_root.addLayout(header)
        self.body = QWidget(self)
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        chip_row = QWidget(self.body)
        chips = QHBoxLayout(chip_row)
        chips.setContentsMargins(0, 0, 0, 0)
        chips.setSpacing(2)
        self.chips: dict[str, QPushButton] = {}
        for chip in (*CHIPS, "Textures", "Decals", "Tracks", "Prefabs", FAVOURITES):
            # A lone & marks a mnemonic and vanishes ("Lights & lamps" showed as "Lights _lamps").
            button = QPushButton(chip.replace("&", "&&"), chip_row)
            button.setObjectName(f"assetChip.{chip}")
            button.setCheckable(True)
            button.setProperty("assetChoice", True)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.setProperty("assetChip", chip)
            button.clicked.connect(self.chip_clicked)
            self.chips[chip] = button
            chips.addWidget(button)
        chips.addStretch()
        chip_scroll = QScrollArea(self.body)
        chip_scroll.setContentsMargins(0, 0, 0, 0)
        chip_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        chip_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        chip_scroll.setWidgetResizable(True)
        chip_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        chip_scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        chip_scroll.setWidget(chip_row)
        chip_scroll.setFixedHeight(chip_row.sizeHint().height() + chip_scroll.horizontalScrollBar().sizeHint().height())
        self.chip_scroll = chip_scroll
        body.addWidget(chip_scroll)
        self.view: _AssetView = _AssetView(self.body)
        self.view.setObjectName("thumbnailCards")
        self.view.setUniformItemSizes(True)
        self.view.setResizeMode(QListView.Adjust)
        self.view.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.model = AssetModel(self)
        self.proxy = _AssetFilter(self)
        self.proxy.setSourceModel(self.model)
        self.view.setModel(self.proxy)
        self.view.setItemDelegate(_AssetDelegate(self))
        self.view.clicked.connect(self.select_card)
        self.view.activated.connect(self.select_card)
        self.view.doubleClicked.connect(self.open_preview)
        self.view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self.context_menu)
        self.view.installEventFilter(self)
        self.view.verticalScrollBar().valueChanged.connect(self._schedule_priority)
        # The Prefabs chip (X5) shows the prefab panel in place of the cards.
        # The panel is built when the chip is first chosen: hidden, it would
        # still be walked and re-polished by every theme switch (D10).
        self.stack = QStackedWidget(self.body)
        self.stack.installEventFilter(self)
        self.stack.addWidget(self.view)
        self.empty_state = QWidget(self.stack)
        empty_layout = QVBoxLayout(self.empty_state)
        empty_layout.setContentsMargins(PANEL_INSET_PX, PANEL_INSET_PX, PANEL_INSET_PX, PANEL_INSET_PX)
        empty_layout.setSpacing(PANEL_ROW_GAP_PX)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_text = QLabel(self.empty_state)
        self.empty_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clear_search = QPushButton("Clear search", self.empty_state)
        self.clear_search.setObjectName("clearAssetSearch")
        self.clear_search.clicked.connect(self._on_clear_search_clicked)
        empty_layout.addWidget(self.empty_text)
        empty_layout.addWidget(self.clear_search, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.stack.addWidget(self.empty_state)
        self.prefab_panel = None
        self.prefab_binding = None      # the shell's binder hook, called with the panel once built
        body.addWidget(self.stack)
        self.layout_root.addWidget(self.body)
        self.preview = AssetPreview(self)
        self.links.connect(self.controller.types_changed, self.catalogue_stale)
        self.links.connect(window.session.document_replaced, self.document_replaced)
        self.links.connect(self.controller.availability_changed, self.catalogue_changed)
        self.links.connect(window.controllers.decals.changed, self._feature_changed)
        self.links.connect(window.controllers.tracks.changed, self._feature_changed)
        self.links.connect(window.thumbnail_manager.card_ready, self.card_ready)
        self.links.connect(window.thumbnail_manager.card_failed, self.card_failed)
        self.links.connect(window.thumbnail_manager.progress, self.progress_changed)
        self.links.connect(window.thumbnail_manager.last_session_cards_loaded,
                           self._on_thumbnail_manager_last_session_cards_loaded)
        self.links.connect(window.thumbnail_manager.card_outdated, self._on_thumbnail_manager_card_outdated)
        self.links.connect(window.controllers.favourites.library_changed, self.favourites_changed)
        self.links.connect(window.session.document_replaced, self.favourites_changed)
        self._catalogue_signature = None
        # (document, game data) the shown cards' images were read with, and
        # the feature generation (decal atlas, track textures) they show.
        self._card_sources = None
        self._feature_generation = 0
        self._card_features = None
        self.texture_sources = None
        self._selected_key = None
        self._preview_key = None
        # A hidden or collapsed browser only records what changed. The cards
        # refresh once when the view is shown, and at most once per event-loop
        # turn while it is visible.
        self._catalogue_dirty = True
        self._paths_dirty = False
        self._dirty_rows = set()
        self._flush_scheduled = False
        self._priority_scheduled = False
        self._base_game_chips: set[str] = set()
        self._arrange_mode()
        self.set_chip(DEFAULT_ASSET_CHIP)
        self.set_collapsed(False)
        self.favourites_changed()       # the Favourites chip (X8) shows only while a type is pinned
        apply_theme(self)

    def favourites_changed(self, *_):
        """The pinned types of the shown map's kind (X8): the chip shows
        while there is one, and a chosen chip whose list empties goes back
        to Props."""
        favourites = self.window.controllers.favourites
        kind = favourites.kind()
        names = favourites.names(kind) if kind is not None else ()
        self.proxy.set_favourites((name.casefold(), kind) for name in names)
        # Hidden and disabled together: an enabled chip is one the keyboard and set_chip reach.
        self.chips[FAVOURITES].setVisible(bool(names))
        self.chips[FAVOURITES].setEnabled(bool(names))
        if not names and self.proxy.chip == FAVOURITES:
            self.set_chip(self._default_chip())
        self._sync_empty_state()

    def _default_chip(self) -> str:
        populated = {card.chip for card in self.model.cards if card.choice is not None}
        if DEFAULT_ASSET_CHIP in populated:
            return DEFAULT_ASSET_CHIP
        return next((category for category in CHIPS if category in populated), DEFAULT_ASSET_CHIP)

    def _provider_signature(self):
        provider = self.controller.provider
        return (id(provider), id(getattr(provider, "xml", None)), id(getattr(provider, "index", None)),
                id(getattr(provider, "game", None)), id(getattr(provider, "names", None)),
                id(getattr(provider, "category_overrides", None)))

    def catalogue_changed(self, *_):
        signature = self._provider_signature()
        if signature != self._catalogue_signature:
            self._catalogue_signature = signature
            self.catalogue_stale()

    def _feature_changed(self, name):
        if name in ("atlas", "texture_names", "texture_images"):
            self._feature_generation += 1    # the feature cards' images changed
            self.catalogue_stale()

    def document_replaced(self, kind: str, _document: MapDocument | None = None) -> None:
        if kind == "map":
            self._sync_empty_state()
            self.catalogue_stale()

    def catalogue_stale(self, *_):
        self._catalogue_dirty = True
        self._schedule_flush()

    def eventFilter(self, watched, event):
        if watched in (self.stack, self.view) and event.type() == QEvent.Type.Show:
            # Catch up after the shell's first frame, not inside the swap.
            self._schedule_flush()
        if watched is self.view and event.type() in (QEvent.Type.Show, QEvent.Type.Resize):
            self._schedule_priority()
        return super().eventFilter(watched, event)

    def _shows_cards(self) -> bool:
        # An open preview shows a card even while the browser is collapsed.
        is_catalogue_visible: bool = self.stack.isVisible() and self.stack.currentWidget() is not self.prefab_panel
        return is_catalogue_visible or (self.preview is not None and self.preview.isVisible())

    def _schedule_flush(self):
        if not self._flush_scheduled and self._shows_cards():
            self._flush_scheduled = True
            call_later(0, self, self._scheduled_flush)

    def _scheduled_flush(self):
        self._flush_scheduled = False
        if self._shows_cards():
            self.flush()

    def flush(self):
        """Apply the recorded catalogue, path and card changes to the view."""
        self.sync_catalogue()
        if self._dirty_rows and self.view.isVisible():
            rows, self._dirty_rows = self._dirty_rows, set()
            self.model.notify_rows(rows)

    def sync_catalogue(self):
        """Bring the cards up to date now, for readers such as the palette."""
        if self._catalogue_dirty:
            self.refresh_catalogue()
        elif self._paths_dirty:
            self._refresh_paths()

    def refresh_catalogue(self, *_):
        self._catalogue_dirty = self._paths_dirty = False
        self._dirty_rows.clear()
        self._catalogue_signature = self._provider_signature()
        doc, provider = self.window.session.map_document, self.controller.provider
        selected = self.view.currentIndex().data(Qt.UserRole)
        if selected is not None:
            self._selected_key = selected.name, selected.kind
        if self.preview and self.preview.card is not None:
            self._preview_key = self.preview.card.name, self.preview.card.kind
        if doc is None:
            self.model.replace([])
            self._card_sources = None
            self._restore_cards()
            self._sync_empty_state()
            return
        game = self.window.game_data
        # The image sources: a card's image is read from its path, the game
        # (textures) or the controllers (feature cards: their generation).
        sources = (doc, game)
        incremental = self._card_sources is not None and all(a is b for a, b in zip(self._card_sources, sources))
        keep_features = incremental and self._card_features == self._feature_generation
        card = self._card_maker(incremental, keep_features)
        cards = []
        if provider is not None:
            manager = self.window.thumbnail_manager
            failures = manager.cache.failures()
            # Metadata only. No type resolution, synthesis, asset read or image decode.
            choices = {}
            for choice in sorted(provider.choices(), key=lambda c: BROWSER_SOURCE_PREFERENCE.index(c.source)):
                choices.setdefault(choice.name, choice)
            values = list(choices.values())
            meta = provider.categories_and_chips(values)
            kind = doc.kind
            # Where each definition was read from (QOL 3.11): kept on the
            # catalogue, built on its worker, so no disk read here.
            origin = getattr(provider, "definition_source", None) or _no_origin
            cards = [card(c.name, kind, c, category, c.source, chip,
                          str(manager.shown_path(c.name, kind) or ""), failures.get((c.name, kind), ""),
                          origin=origin(c.name))
                     for c, (category, chip) in zip(values, meta)]
        if doc.kind == "land":
            cards.extend(self._feature_cards(card))
        textures = set(filter(None, doc.layer_names))
        self.texture_sources = _TextureSources(game) if game is not None else None
        textures.update(getattr(game, "texture_catalog", ()) or ())
        cards.extend(card(name, "texture", category="Texture", source="Material / game", chip="Textures")
                     for name in sorted(textures))
        self._base_game_chips = {card.chip for card in cards if card.origin == "Base game"}
        if incremental:
            self.model.update(cards, keep_features=keep_features)
        else:
            self.model.replace(cards)
        self._card_sources, self._card_features = sources, self._feature_generation
        is_default = self.proxy.chip in (DEFAULT_ASSET_CHIP, UNCATEGORISED)
        has_current_chip = any(card.chip == self.proxy.chip for card in cards)
        if is_default and not has_current_chip and self._selected_key is None:
            self.set_chip(self._default_chip())
        self._restore_cards()
        self._sync_empty_state()
        self._schedule_priority()

    def badge_text(self, card: AssetCard) -> str:
        # Expansion XML often supplies the entire category; repeating that
        # baseline adds no distinction. Full provenance stays in the tooltip.
        if card.origin == "Base game":
            return ""
        if card.origin == "Expansion" and card.chip not in self._base_game_chips:
            return ""
        return card.origin

    def _schedule_priority(self, *_: object) -> None:
        if not self._priority_scheduled:
            self._priority_scheduled = True
            call_later(PRIORITY_DELAY_MS, self, self._send_priority)

    def _send_priority(self) -> None:
        """Put intersecting cards ahead of the filter and background catalogue."""
        self._priority_scheduled = False
        cards: list[AssetCard] = [card for card in self.model.cards if card.choice is not None]
        # Filtering Python cards avoids a Qt model round trip for every catalogue row.
        shown: list[AssetCard] = [card for card in cards if self.proxy.accepts(card)]
        visible: list[AssetCard] = []
        viewport: QRect = self.view.viewport().rect()
        first_row = 0
        last_row = 0
        if self.view.isVisible():
            # Rectangle tops and bottoms are monotonic in this flow layout.
            # Search both edges so spacing and partial rows keep their priority.
            lower = 0
            upper: int = self.proxy.rowCount()
            while lower < upper:
                middle: int = (lower + upper) // 2
                if self.view.visualRect(self.proxy.index(middle, 0)).bottom() < viewport.top():
                    lower = middle + 1
                else:
                    upper = middle
            first_row = lower
            upper = self.proxy.rowCount()
            while lower < upper:
                middle = (lower + upper) // 2
                if self.view.visualRect(self.proxy.index(middle, 0)).top() <= viewport.bottom():
                    lower = middle + 1
                else:
                    upper = middle
            last_row = lower
        for row in range(first_row, last_row):
            index: QModelIndex = self.proxy.index(row, 0)
            card: AssetCard = index.data(Qt.UserRole)
            if card.choice is None:
                continue
            if self.view.visualRect(index).intersects(viewport):
                visible.append(card)
        order: dict[AssetCard, None] = dict.fromkeys(chain(visible, shown, cards))
        self.window.thumbnail_manager.prioritize((card.name, card.kind) for card in order)

    def _feature_cards(self, card=AssetCard):
        """Sixteen decal atlas cells and one card per track texture (§3.2)."""
        from ..controllers.features import ATLAS_CELLS, ATLAS_MISSING
        hub = self.window.controllers
        missing = "" if hub.decals.atlas() is not None else ATLAS_MISSING
        cards = [card(f"Decal {column},{row}", "decal", category="Decal", source="D_MASTER_DECAL",
                      chip="Decals", failure=missing, feature=(column, row))
                 for row in range(ATLAS_CELLS) for column in range(ATLAS_CELLS)]
        cards.extend(card(name, "track_texture", category="Track texture", source="Game textures",
                          chip="Tracks", feature=name)
                     for name in hub.tracks.texture_names())
        return cards

    def _card_maker(self, incremental, keep_features):
        """AssetCard(...), or the shown card of that key when every field is
        equal and AssetModel.update would keep it anyway (``incremental``:
        the same image sources; a feature card only with ``keep_features``):
        the update then skips it by identity."""
        if not incremental:
            return AssetCard
        shown, rows = self.model.cards, self.model.rows

        def card(name, kind, choice=None, category="Unknown", source="", chip=DEFAULT_ASSET_CHIP, path="", failure="",
                 feature=None, origin=""):
            row = rows.get((name, kind))
            if row is not None and (keep_features or feature is None):
                old = shown[row]
                if (old.name == name and old.kind == kind and old.choice == choice and old.category == category
                        and old.source == source and old.chip == chip and old.path == path
                        and old.failure == failure and old.feature == feature and old.origin == origin):
                    return old
            return AssetCard(name, kind, choice, category, source, chip, path, failure, feature, origin)
        return card

    def _restore_cards(self):
        if self._selected_key:
            row = self.model.rows.get(self._selected_key)
            if row is not None:
                index = self.proxy.mapFromSource(self.model.index(row))
                self.view.setCurrentIndex(index)
                if index.isValid():
                    self.view.scrollTo(index)
        if self.preview and self._preview_key:
            row = self.model.rows.get(self._preview_key)
            self.preview.card = self.model.cards[row] if row is not None else None
            if self.preview.card is None:
                self.preview.image.clear()
                self.preview.description.setText("Asset is unavailable while the catalogue refreshes")
            elif self.preview.isVisible():
                self.preview.draw_still()

    def refilter(self, *_: object) -> None:
        self.proxy.refilter(self.search.text(), self.proxy.chip)
        self._sync_empty_state()
        self._schedule_priority()

    def _sync_empty_state(self) -> None:
        has_document: bool = self.window.session.map_document is not None
        if has_document and self.chips["Prefabs"].isChecked():
            self.stack.setCurrentWidget(self.ensure_prefab_panel())
            return
        if has_document and self.proxy.rowCount():
            self.stack.setCurrentWidget(self.view)
            return
        can_clear: bool = bool(self.search.text() or self.model.rowCount())
        self.empty_text.setText("No matches" if has_document else "Open a map to browse assets")
        self.clear_search.setVisible(has_document)
        if self.clear_search.testAttribute(Qt.WidgetAttribute.WA_ForceDisabled) == can_clear:
            self.clear_search.setEnabled(can_clear)
        self.clear_search.setToolTip("" if can_clear else "No assets are available to search")
        self.stack.setCurrentWidget(self.empty_state)

    def _on_clear_search_clicked(self) -> None:
        self.search.clear()
        # If the active category is empty even without a search, jump to the first category with items.
        if not self.proxy.rowCount() and self.model.rowCount():
            populated: set[str] = {card.chip for card in self.model.cards}
            category: str = next(chip for chip in self.chips if chip in populated)
            self.set_chip(category)
        self.search.setFocus()

    def chip_clicked(self):
        self.set_chip(self.sender().property("assetChip"))

    def set_chip(self, chip: str) -> None:
        if chip not in self.chips or not self.chips[chip].isEnabled():
            return
        for name, button in self.chips.items():
            button.setChecked(name == chip)
        self.chip_scroll.ensureWidgetVisible(self.chips[chip], 0, 0)
        if chip != "Prefabs":
            self.proxy.refilter(self.search.text(), chip)
        self._sync_empty_state()
        if chip != "Prefabs":
            self._schedule_flush()
            self._schedule_priority()

    def select_card(self, index):
        card = index.data(Qt.UserRole)
        if card is None:
            return False
        self._selected_key = card.name, card.kind
        if card.chip == "Textures":
            self.open_preview(index)
            return True
        if card.feature is not None:
            return self.choose_feature(card)
        if self.controller.set("placement_type", card.choice):
            self.window.shell.activate_entry("Objects")
            return True
        return False

    def choose_feature(self, card):
        """A decal cell or track texture becomes the tool's pending choice and
        its settings show; the document is never edited (§3.2)."""
        hub = self.window.controllers
        if card.kind == "decal":
            column, row = card.feature
            chosen = hub.decals.set("column", column) and hub.decals.set("row", row)
            entry = "Decals"
        else:
            chosen = hub.tracks.set("texture", card.feature)
            entry = "Tracks"
        if not chosen:
            return False
        activate = getattr(self.window.shell, "activate_entry", None)
        if callable(activate):
            activate(entry)
        return True

    def open_preview(self, index):
        card = index.data(Qt.UserRole)
        if card:
            self.restore_preview()
            self._preview_key = card.name, card.kind
            self.preview.present(card)

    def place_at_centre(self, index):
        return self._place_card(index.data(Qt.UserRole))

    def _place_card(self, card):
        if card is not None and card.kind == "decal":
            column, row = card.feature
            controller = self.window.controllers.decals
            if not (controller.set("column", column) and controller.set("row", row)):
                return False
            return self.window.command_dispatcher.dispatch("decals.place_centre", parent=self)
        if card is None or card.choice is None:
            self.controller.report("warning", "This asset cannot be placed at view centre")
            return False
        self.controller.set("placement_type", card.choice)
        return self.window.command_dispatcher.dispatch("objects.place_at_centre", parent=self)

    def context_menu(self, pos):
        index = self.view.indexAt(pos)
        if not index.isValid():
            return
        menu = self.card_menu(index.data(Qt.UserRole))
        menu.exec(self.view.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def card_menu(self, card: AssetCard) -> QMenu:
        """A card's context menu: Place at view centre, and for a type card
        Pin to or Unpin from Favourites (X8)."""
        # The catalogue can refresh while the menu runs; keep the card's
        # identity, not the index.
        self._menu_key = card.name, card.kind
        menu = QMenu(self)
        action = menu.addAction("Place at view centre")
        action.setEnabled(card.choice is not None or card.kind == "decal")
        action.triggered.connect(self._menu_place)
        favourites = self.window.controllers.favourites
        if card.choice is not None and card.kind in ("land", "space"):
            add_set_category_action(menu, self.window, card.choice.name)
            copy_id: QAction = menu.addAction("Copy asset ID")
            copy_id.triggered.connect(partial(self._copy_asset_id, card))
            pinned = favourites.is_pinned(card.name, card.kind)
            action = menu.addAction("Unpin from Favourites" if pinned else "Pin to Favourites")
            library = favourites.known_library()
            action.setEnabled(library.writable)
            action.setToolTip(library.reason)
            action.triggered.connect(self._menu_unpin if pinned else self._menu_pin)
        apply_theme(menu)
        return menu

    def _copy_asset_id(self, card: AssetCard) -> None:
        QApplication.clipboard().setText(card.asset_id())

    def _menu_pin(self):
        self.window.controllers.favourites.pin(*self._menu_key)

    def _menu_unpin(self):
        self.window.controllers.favourites.unpin(*self._menu_key)

    def _menu_place(self):
        row = self.model.rows.get(self._menu_key)
        self._place_card(self.model.cards[row] if row is not None else None)

    def focus_card(self, name, kind=None, *, select=True):
        kind = kind or getattr(self.window.session.map_document, "kind", "land")
        self.sync_catalogue()
        row = self.model.rows.get((name, kind))
        if row is None:
            return False
        self.set_collapsed(False)
        self.search.clear()
        card = self.model.cards[row]
        self.set_chip(card.chip)
        index = self.proxy.mapFromSource(self.model.index(row))
        self.view.setCurrentIndex(index)
        self.view.scrollTo(index)
        self.view.setFocus()
        return self.select_card(index) if select else True

    def _card_changed(self, row: int | None) -> None:
        # Keep changed rows until the view can repaint. Qt may reuse its
        # backing store when the browser is collapsed and reopened.
        if row is None:
            return
        self._dirty_rows.add(row)
        if self.view.isVisible():
            self._schedule_flush()

    def card_ready(self, name: str, kind: str, path: str) -> None:
        self._card_changed(self.model.update_card(name, kind, path=path))
        self.refresh_card_preview(name, kind)

    def card_failed(self, name: str, kind: str, reason: str) -> None:
        self._card_changed(self.model.update_card(name, kind, reason=reason))
        self.refresh_card_preview(name, kind)

    def _on_thumbnail_manager_card_outdated(self, name: str, kind: str) -> None:
        self._card_changed(self.model.update_card(name, kind))
        self.refresh_card_preview(name, kind)

    def refresh_card_preview(self, name: str, kind: str) -> None:
        preview: AssetPreview | None = self.preview
        if preview is None or not preview.isVisible():
            return
        card: AssetCard | None = preview.card
        if card is not None and (card.name, card.kind) == (name, kind):
            preview.draw_still()

    def _on_thumbnail_manager_last_session_cards_loaded(self) -> None:
        self._paths_dirty = True
        if self._shows_cards():
            self.sync_catalogue()

    def progress_changed(self, done, total):
        if done != 0:
            return
        # Invalidate paths in place on reindex/rebuild; never decode here.
        self._paths_dirty = True
        if self._shows_cards():
            self.sync_catalogue()
            if self.preview is not None and self.preview.isVisible() and self.preview.card is not None:
                self.preview.draw_still()

    def _refresh_paths(self):
        self._paths_dirty = False
        manager = self.window.thumbnail_manager
        for card in self.model.cards:
            if card.choice is not None:
                path = str(manager.shown_path(card.name, card.kind) or "")
                if path != card.path:
                    self._card_changed(self.model.update_card(card.name, card.kind, path=path))

    def focus_current(self):
        self.view.setFocus(Qt.ShortcutFocusReason)

    def _on_view_mode_clicked(self, button: QAbstractButton) -> None:
        self.list_mode = button is self.list_button
        self._arrange_mode()

    def toggle_mode(self) -> None:
        self.list_mode = not self.list_mode
        self._arrange_mode()

    def _arrange_mode(self) -> None:
        self.view.setViewMode(QListView.ListMode if self.list_mode else QListView.IconMode)
        self.view.setFlow(QListView.TopToBottom if self.list_mode else QListView.LeftToRight)
        self.view.setWrapping(not self.list_mode)
        self.view.setGridSize(QSize() if self.list_mode else QSize(GRID_CARD_WIDTH_PX, GRID_CARD_HEIGHT_PX))
        self.grid_button.setChecked(not self.list_mode)
        self.list_button.setChecked(self.list_mode)

    def toggle_collapsed(self):
        self.set_collapsed(not self.collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        reopening = self.collapsed and not collapsed
        self.collapsed = collapsed
        self.body.setVisible(not collapsed)
        self.search.setVisible(not collapsed)
        self.grid_button.setVisible(not collapsed)
        self.list_button.setVisible(not collapsed)
        self.collapse.setText("Assets ▸" if collapsed else "Assets ▾")
        self.setFixedHeight(BROWSER_COLLAPSED_HEIGHT_PX if collapsed else BROWSER_EXPANDED_HEIGHT_PX)
        if reopening:
            self._schedule_flush()

    def delete_preview(self):
        if self.preview is not None:
            self.preview.close()
            self.preview.deleteLater()
            self.preview = None

    def restore_preview(self):
        if self.preview is None:
            self.preview = AssetPreview(self)

    def ensure_prefab_panel(self):
        """The prefab panel, built and bound on first use."""
        if self.prefab_panel is None:
            from .prefab_panel import PrefabPanel
            self.prefab_panel = PrefabPanel(self.window.controllers.prefabs, self.stack)
            self.stack.addWidget(self.prefab_panel)
            apply_theme(self.prefab_panel)      # under the stack: inherits the browser's sheet
            if self.prefab_binding is not None:
                self.prefab_binding(self.prefab_panel)
        return self.prefab_panel

    def release(self):
        self.prefab_binding = None
        self.delete_preview()
        self.links.release()
