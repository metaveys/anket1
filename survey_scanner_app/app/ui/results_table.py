from __future__ import annotations

from typing import Callable, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QBrush
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.models.answer import AnswerStatus
from app.models.survey_result import FormReadingStatus, SurveyResult


def _status_label(r: SurveyResult) -> str:
    parts = [r.form_status.value]
    if r.duplicate_warning:
        parts.append("mükerrer?")
    for var, cell in r.readings.items():
        if cell.status == AnswerStatus.SUSPICIOUS:
            parts.append(f"{var}:şüphe")
        elif cell.status == AnswerStatus.MULTI:
            parts.append(f"{var}:çoklu")
        elif cell.status == AnswerStatus.EMPTY:
            parts.append(f"{var}:boş")
    return " | ".join(parts[:6]) + ("…" if len(parts) > 6 else "")


class ResultsTableWidget(QWidget):
    """Manuel kontrol tablosu: renkli hücreler, sayfa, güven, filtre."""

    variable_focused = Signal(object, str)  # SurveyResult, variable_name
    results_changed = Signal()
    manual_correction = Signal(dict)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._variables: List[str] = []
        self._results: List[SurveyResult] = []
        self._all_results: List[SurveyResult] = []
        self._table = QTableWidget(0, 0)
        self._table.setSelectionBehavior(QAbstractItemView.SelectItems)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.itemSelectionChanged.connect(self._on_selection)
        self._table.cellDoubleClicked.connect(self._on_double_click)

        self._filter = QComboBox()
        self._filter.addItems(["Tümü", "İnceleme gerekli", "Düşük güven", "Şüpheli/çoklu"])
        self._filter.currentIndexChanged.connect(self._apply_filter)

        top = QHBoxLayout()
        top.addWidget(QLabel("Filtre:"))
        top.addWidget(self._filter)
        top.addStretch()

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(
            QLabel("Şüpheli: sarı, çoklu: kırmızı, boş: gri. Çift tıkla düzenle. Elle düzeltilen hücreler kaydedilir.")
        )
        layout.addWidget(self._table)

    @property
    def table_widget(self) -> QTableWidget:
        return self._table

    def _base_cols(self) -> int:
        return 4  # id, file, page, confidence

    def set_data(self, results: List[SurveyResult], variables: List[str]) -> None:
        self._all_results = list(results)
        self._variables = variables
        self._apply_filter()

    def _apply_filter(self) -> None:
        mode = self._filter.currentIndex()
        rows = list(self._all_results)
        if mode == 1:
            rows = [r for r in rows if r.form_status == FormReadingStatus.NEEDS_REVIEW]
        elif mode == 2:
            rows = [r for r in rows if r.average_confidence < r.confidence_review_threshold]
        elif mode == 3:
            rows = [
                r
                for r in rows
                if any(c.status in (AnswerStatus.SUSPICIOUS, AnswerStatus.MULTI) for c in r.readings.values())
            ]
        self._results = rows
        self._rebuild()

    def _rebuild(self) -> None:
        b = self._base_cols()
        cols = ["Katılımcı No", "Dosya adı", "Sayfa", "Güven %"] + self._variables + ["Durum"]
        self._table.clear()
        self._table.setRowCount(len(self._results))
        self._table.setColumnCount(len(cols))
        self._table.setHorizontalHeaderLabels(cols)
        for row, res in enumerate(self._results):
            self._table.setItem(row, 0, self._readonly_item(str(res.participant_id)))
            self._table.setItem(row, 1, self._readonly_item(res.file_name))
            self._table.setItem(row, 2, self._readonly_item(str(res.page_index)))
            pct = round(100.0 * res.average_confidence, 1) if res.average_confidence else ""
            self._table.setItem(row, 3, self._readonly_item(str(pct)))
            for j, var in enumerate(self._variables):
                cell = res.readings.get(var)
                val = "" if not cell or cell.value is None else str(cell.value)
                it = QTableWidgetItem(val)
                it.setTextAlignment(Qt.AlignCenter)
                it.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                st = cell.status if cell else AnswerStatus.EMPTY
                if cell and cell.manually_edited and st == AnswerStatus.OK:
                    it.setBackground(QBrush(QColor(200, 230, 255)))
                else:
                    self._apply_cell_style(it, st)
                self._table.setItem(row, b + j, it)
            self._table.setItem(row, len(cols) - 1, self._readonly_item(_status_label(res)))
        self._table.resizeColumnsToContents()

    @staticmethod
    def _readonly_item(text: str) -> QTableWidgetItem:
        it = QTableWidgetItem(text)
        it.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
        return it

    @staticmethod
    def _apply_cell_style(item: QTableWidgetItem, status: AnswerStatus) -> None:
        if status == AnswerStatus.SUSPICIOUS:
            item.setBackground(QBrush(QColor(255, 235, 120)))
        elif status == AnswerStatus.MULTI:
            item.setBackground(QBrush(QColor(255, 160, 160)))
        elif status == AnswerStatus.EMPTY:
            item.setBackground(QBrush(QColor(240, 240, 240)))
        else:
            item.setBackground(QBrush(QColor(255, 255, 255)))

    def _on_selection(self) -> None:
        items = self._table.selectedItems()
        if not items:
            return
        row = items[0].row()
        col = items[0].column()
        b = self._base_cols()
        if b <= col < b + len(self._variables):
            var = self._variables[col - b]
            if 0 <= row < len(self._results):
                self.variable_focused.emit(self._results[row], var)

    def _on_double_click(self, row: int, col: int) -> None:
        b = self._base_cols()
        if not (b <= col < b + len(self._variables)):
            return
        var = self._variables[col - b]
        res = self._results[row]
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Düzenle — {var}")
        form = QFormLayout(dlg)
        combo = QComboBox()
        combo.addItem("(Boş)", None)
        for v in range(1, 6):
            combo.addItem(str(v), v)
        cell = res.readings.get(var)
        if cell and cell.value is not None:
            idx = combo.findData(cell.value)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow("Cevap:", combo)
        form.addRow(buttons)
        if dlg.exec() != QDialog.Accepted:
            return
        val = combo.currentData()
        snap = res.set_manual_value(var, val)
        if snap is not None:
            self.manual_correction.emit(snap)
        self._rebuild()
        self.results_changed.emit()


def open_review_window(
    parent: QWidget,
    results: List[SurveyResult],
    variables: List[str],
    image_resolver: Callable[[SurveyResult], Optional[str]],
    template,
) -> None:
    from app.ui.image_review import ImageReviewWidget

    dlg = QDialog(parent)
    dlg.setWindowTitle("Manuel kontrol")
    dlg.resize(1200, 700)
    table = ResultsTableWidget()
    img = ImageReviewWidget()

    def on_focus(res: object, var: str) -> None:
        path = image_resolver(res)
        if path:
            from pathlib import Path

            r = res  # type: ignore[assignment]
            cell = r.readings.get(var) if hasattr(r, "readings") else None
            img.set_image(Path(path), template, getattr(r, "page_index", 1))
            img.focus_variable(var, getattr(r, "page_index", 1), cell)

    table.variable_focused.connect(on_focus)
    table.set_data(results, variables)

    lay = QHBoxLayout(dlg)
    lay.addWidget(table, stretch=3)
    lay.addWidget(img, stretch=2)
    dlg.exec()
