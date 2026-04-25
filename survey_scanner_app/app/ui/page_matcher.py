from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.core.project_manager import ProjectState


class PageMatcherDialog(QDialog):
    """Fotoğraflar için katılımcı ve sayfa indeksini manuel düzenleme."""

    def __init__(self, state: ProjectState, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Katılımcı ve sayfa eşleştirme")
        self.resize(720, 420)
        self._state = state
        self._table = QTableWidget()
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["Dosya", "Katılımcı No", "Sayfa", "Hash (kısa)"])
        self._table.setRowCount(len(state.photos))
        for i, ph in enumerate(state.photos):
            self._table.setItem(i, 0, QTableWidgetItem(ph.relative_path.split("/")[-1]))
            self._table.setCellWidget(i, 1, self._spin_pid(ph.participant_id))
            self._table.setCellWidget(i, 2, self._spin_page(ph.page_index))
            short_h = (ph.content_hash[:10] + "…") if ph.content_hash else ""
            self._table.setItem(i, 3, QTableWidgetItem(short_h))

        btn = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        btn.accepted.connect(self._save)
        btn.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Dosya adından otomatik çıkarılamayan kayıtları buradan düzeltin."))
        lay.addWidget(self._table)
        lay.addWidget(btn)

    @staticmethod
    def _spin_pid(val: int) -> QSpinBox:
        s = QSpinBox()
        s.setRange(1, 999999)
        s.setValue(int(val))
        return s

    @staticmethod
    def _spin_page(val: int) -> QSpinBox:
        s = QSpinBox()
        s.setRange(1, 50)
        s.setValue(int(val))
        return s

    def _save(self) -> None:
        for i, ph in enumerate(self._state.photos):
            w1 = self._table.cellWidget(i, 1)
            w2 = self._table.cellWidget(i, 2)
            if isinstance(w1, QSpinBox) and isinstance(w2, QSpinBox):
                ph.participant_id = w1.value()
                ph.page_index = w2.value()
        self.accept()


def open_page_matcher(state: ProjectState, parent) -> bool:
    dlg = PageMatcherDialog(state, parent)
    return dlg.exec() == QDialog.Accepted
