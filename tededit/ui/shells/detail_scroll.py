"""Fit Modern Tool Details tables and lists to their rows; the panel owns vertical scrolling.
Legacy views and the Cinematics page retain their own scrolling policy.
"""

from PySide6.QtCore import QAbstractItemModel, QObject, Qt, SignalInstance
from shiboken6 import isValid
from PySide6.QtWidgets import QListWidget, QTableView, QWidget

from ..timers import call_later


FRAME_EDGE_COUNT = 2
CONTENT_RESIZE_DELAY_MS = 0


class DetailContentHeight(QObject):
    def __init__(self, table: QTableView | QListWidget) -> None:
        super().__init__(table)
        self.table: QTableView | QListWidget = table
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._sizing_pending = False
        self.register_handlers()
        self._fit_content_height()

    def register_handlers(self) -> None:
        table: QTableView | QListWidget = self.table
        model: QAbstractItemModel = table.model()
        signal: SignalInstance
        for signal in (model.rowsInserted, model.rowsRemoved, model.modelReset, model.layoutChanged,
                       model.dataChanged, table.horizontalScrollBar().rangeChanged):
            signal.connect(self._on_table_rows_changed)
        if isinstance(table, QTableView):
            table.verticalHeader().sectionResized.connect(self._on_table_rows_changed)

    def _on_table_rows_changed(self, *_: object) -> None:
        if not self._sizing_pending:
            self._sizing_pending = True
            call_later(CONTENT_RESIZE_DELAY_MS, self, self._fit_content_height)

    def _fit_content_height(self) -> None:
        self._sizing_pending = False
        table: QTableView | QListWidget = self.table
        # Qt can emit a final header resize while destroying the parent table.
        if not isValid(table):
            return
        if isinstance(table, QTableView):
            rows_height_px: int = table.verticalHeader().length()
            header_height_px: int = table.horizontalHeader().sizeHint().height()
        elif table.uniformItemSizes():
            row_height_px: int = table.sizeHintForRow(0) if table.count() else 0
            rows_height_px = table.count() * (row_height_px + table.spacing() * FRAME_EDGE_COUNT)
            header_height_px = 0
        else:
            rows_height_px = sum(table.sizeHintForRow(row) + table.spacing() * FRAME_EDGE_COUNT
                                 for row in range(table.count()))
            header_height_px = 0
        frame_height_px: int = table.frameWidth() * FRAME_EDGE_COUNT
        horizontal_height_px: int = (table.horizontalScrollBar().sizeHint().height()
                                     if table.horizontalScrollBar().maximum() else 0)
        table.setFixedHeight(rows_height_px + header_height_px + frame_height_px + horizontal_height_px)

    @staticmethod
    def fit_descendants(page: QWidget) -> None:
        view_type: type[QTableView] | type[QListWidget]
        table: QTableView | QListWidget
        for view_type in (QTableView, QListWidget):
            for table in page.findChildren(view_type):
                DetailContentHeight(table)
