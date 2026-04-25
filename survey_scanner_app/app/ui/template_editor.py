from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.form_template import FormTemplate, likert_template_from_rects
from app.models.question import OptionBox


class EditorGraphicsView(QGraphicsView):
    """Boş form üzerinde dikdörtgen çizmek için."""

    rect_drawn = Signal(QRectF)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setDragMode(QGraphicsView.NoDrag)
        self._rubber_origin = QPointF()
        self._rubber_rect: Optional[QRectF] = None
        self._temp_item: Optional[QGraphicsRectItem] = None
        self.setMouseTracking(True)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._rubber_origin = self.mapToScene(event.position().toPoint())
            self._rubber_rect = QRectF(self._rubber_origin, self._rubber_origin)
            if self._temp_item is None:
                self._temp_item = QGraphicsRectItem()
                self._temp_item.setPen(QPen(QColor(0, 120, 215), 2, Qt.DashLine))
                self.scene().addItem(self._temp_item)
            self._temp_item.setRect(self._rubber_rect)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.LeftButton and self._rubber_rect is not None:
            p = self.mapToScene(event.position().toPoint())
            self._rubber_rect = QRectF(self._rubber_origin, p).normalized()
            if self._temp_item:
                self._temp_item.setRect(self._rubber_rect)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._rubber_rect is not None:
            r = self._rubber_rect
            if r.width() >= 4 and r.height() >= 4:
                self.rect_drawn.emit(r)
            if self._temp_item and self.scene():
                self.scene().removeItem(self._temp_item)
                self._temp_item = None
            self._rubber_rect = None
        super().mouseReleaseEvent(event)


class TemplateEditorDialog(QDialog):
    """Likert kutularını fare ile işaretleyerek şablon oluşturma."""

    template_saved = Signal(object)

    def __init__(
        self,
        image_path: Path,
        template_name: str = "likert_form",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Şablon Düzenleyici — Cevap Alanlarını Tanımlayın")
        self.resize(1100, 720)

        self._template_name = template_name
        self._pixmap = QPixmap(str(image_path))
        if self._pixmap.isNull():
            raise ValueError("Şablon düzenleyici için görsel yüklenemedi.")

        self._page_w = self._pixmap.width()
        self._page_h = self._pixmap.height()

        self._scene = QGraphicsScene(self)
        self._pix_item = QGraphicsPixmapItem(self._pixmap)
        self._scene.addItem(self._pix_item)

        self._view = EditorGraphicsView()
        self._view.setScene(self._scene)
        self._view.rect_drawn.connect(self._on_rect_drawn)

        self._question_rects: List[List[OptionBox]] = []
        self._current_boxes: List[OptionBox] = []
        self._fixed_items: List[QGraphicsRectItem] = []
        self._meta_overrides: Dict[int, Dict[str, object]] = {}
        self._drawing_active = False
        self._target_option_count = 5

        self._status = QLabel(
            "'Yeni soru başlat' deyin; ardından bu soru için sırayla seçenek kutularını sürükleyerek çizin."
        )
        self._status.setWordWrap(True)

        self._list = QListWidget()
        self._list.currentRowChanged.connect(self._on_list_row)

        self._chk_reverse = QCheckBox("Seçili soru ters kodlu")
        self._opt_count = QSpinBox()
        self._opt_count.setRange(2, 10)
        self._opt_count.setValue(5)
        self._opt_count.setToolTip("Her yeni soru için seçenek sayısı (2-10).")
        self._dim_edit = QLineEdit()
        self._dim_edit.setPlaceholderText("Alt boyut adı (isteğe bağlı)")
        btn_apply_meta = QPushButton("Meta bilgiyi uygula")
        btn_apply_meta.clicked.connect(self._apply_metadata_to_selected)

        meta_row = QHBoxLayout()
        meta_row.addWidget(self._chk_reverse)
        meta_row.addWidget(QLabel("Seçenek sayısı:"))
        meta_row.addWidget(self._opt_count)
        meta_row.addWidget(QLabel("Alt boyut:"))
        meta_row.addWidget(self._dim_edit)
        meta_row.addWidget(btn_apply_meta)
        meta_row.addStretch()

        btn_new_q = QPushButton("Yeni soru başlat")
        btn_new_q.clicked.connect(self._start_new_question)
        btn_undo = QPushButton("Son kutuyu geri al")
        btn_undo.clicked.connect(self._undo_last_box)
        btn_clear_q = QPushButton("Bu soruyu sıfırla")
        btn_clear_q.clicked.connect(self._reset_current_question)
        btn_save = QPushButton("Şablonu kaydet")
        btn_save.clicked.connect(self._save)
        btn_cancel = QPushButton("Kapat")
        btn_cancel.clicked.connect(self.reject)

        bottom = QHBoxLayout()
        bottom.addWidget(btn_new_q)
        bottom.addWidget(btn_undo)
        bottom.addWidget(btn_clear_q)
        bottom.addStretch()
        bottom.addWidget(btn_save)
        bottom.addWidget(btn_cancel)

        left = QVBoxLayout()
        left.addLayout(meta_row)
        left.addWidget(self._status)
        left.addWidget(self._view, stretch=1)
        left.addLayout(bottom)

        right = QVBoxLayout()
        right.addWidget(QLabel("Tamamlanan sorular"))
        right.addWidget(self._list, stretch=1)

        main = QHBoxLayout(self)
        main.addLayout(left, stretch=3)
        main.addLayout(right, stretch=1)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._view.fitInView(self._pix_item, Qt.KeepAspectRatio)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._view.fitInView(self._pix_item, Qt.KeepAspectRatio)

    def _refresh_status(self) -> None:
        k = len(self._current_boxes)
        target = int(self._target_option_count)
        if k > 0:
            self._status.setText(
                f"Aktif soru: {k}/{target} kutu çizildi. Sıradaki seçenek değeri: {k + 1}."
            )
        elif self._drawing_active:
            self._status.setText(f"İlk kutudan başlayın; bu soru için toplam {target} kutu çizin.")
        elif self._question_rects:
            self._status.setText(
                f"{len(self._question_rects)} soru tanımlı. Yeni soru için 'Yeni soru başlat' deyin."
            )
        else:
            self._status.setText(
                "Başlamak için 'Yeni soru başlat' deyin; ardından seçtiğiniz seçenek sayısı kadar kutu çizin."
            )

    def _start_new_question(self) -> None:
        if self._current_boxes:
            QMessageBox.warning(
                self,
                "Uyarı",
                f"Önce devam eden soruyu tamamlayın ({self._target_option_count} kutu) veya 'Bu soruyu sıfırla' ile iptal edin.",
            )
            return
        self._target_option_count = int(self._opt_count.value())
        self._drawing_active = True
        self._refresh_status()

    def _on_rect_drawn(self, rect: QRectF) -> None:
        if not self._drawing_active:
            QMessageBox.information(
                self,
                "Bilgi",
                "Kutu çizmeden önce 'Yeni soru başlat' düğmesine basın.",
            )
            return

        if len(self._current_boxes) >= self._target_option_count:
            QMessageBox.information(
                self,
                "Bilgi",
                f"Bu soru için {self._target_option_count} kutu zaten tamamlandı. 'Yeni soru başlat' deyin.",
            )
            return

        idx = len(self._current_boxes) + 1
        ob = OptionBox(
            value=idx,
            x=int(rect.left()),
            y=int(rect.top()),
            w=int(rect.width()),
            h=int(rect.height()),
            reference_roi_path="",
        )
        self._current_boxes.append(ob)
        item = QGraphicsRectItem(rect)
        item.setPen(QPen(QColor(200, 60, 60), 2))
        self._scene.addItem(item)
        self._fixed_items.append(item)

        if len(self._current_boxes) == self._target_option_count:
            self._question_rects.append(list(self._current_boxes))
            self._current_boxes.clear()
            self._drawing_active = False
            self._list.addItem(
                QListWidgetItem(
                    f"Soru {len(self._question_rects)} (S{len(self._question_rects)}) - {self._target_option_count} seçenek"
                )
            )
            self._list.setCurrentRow(self._list.count() - 1)

        self._refresh_status()

    def _undo_last_box(self) -> None:
        if not self._current_boxes:
            return
        self._current_boxes.pop()
        item = self._fixed_items.pop()
        self._scene.removeItem(item)
        self._refresh_status()

    def _reset_current_question(self) -> None:
        while self._current_boxes:
            self._undo_last_box()

    def _on_list_row(self, row: int) -> None:
        if row < 0:
            self._chk_reverse.setChecked(False)
            self._dim_edit.clear()
            return
        meta = self._meta_overrides.get(row, {})
        self._chk_reverse.setChecked(bool(meta.get("reverse_coded", False)))
        self._dim_edit.setText(str(meta.get("dimension", "")))

    def _apply_metadata_to_selected(self) -> None:
        row = self._list.currentRow()
        if row < 0 or row >= len(self._question_rects):
            QMessageBox.information(self, "Bilgi", "Listeden tamamlanmış bir soru seçin.")
            return
        self._meta_overrides[row] = {
            "reverse_coded": self._chk_reverse.isChecked(),
            "dimension": self._dim_edit.text().strip(),
        }
        QMessageBox.information(self, "Tamam", "Meta bilgi bu soru için uygulandı.")

    def _build_template(self) -> FormTemplate:
        if self._current_boxes:
            left = self._target_option_count - len(self._current_boxes)
            raise ValueError(f"Tamamlanmamış soru var ({left} kutu eksik).")
        if not self._question_rects:
            raise ValueError("Hiç soru tanımlanmadı.")
        ft = likert_template_from_rects(
            self._template_name,
            self._page_w,
            self._page_h,
            self._question_rects,
        )
        if not ft.pages:
            raise ValueError("Şablon sayfası oluşturulamadı.")
        for i, q in enumerate(ft.pages[0].questions):
            meta = self._meta_overrides.get(i, {})
            q.reverse_coded = bool(meta.get("reverse_coded", False))
            q.dimension = str(meta.get("dimension", "") or "")
        return ft

    def _save(self) -> None:
        try:
            ft = self._build_template()
        except ValueError as e:
            QMessageBox.warning(self, "Şablon kaydedilemedi", str(e))
            return
        errs = ft.validate()
        if errs:
            QMessageBox.warning(self, "Şablon hatası", "\n".join(errs))
            return
        self.template_saved.emit(ft)
        self.accept()

    def load_existing(self, template: FormTemplate) -> None:
        """Var olan şablonu düzenlemek için sahneyi doldurur."""
        self._template_name = template.template_name
        self._drawing_active = False
        self._question_rects = []
        self._meta_overrides.clear()
        for item in self._fixed_items:
            self._scene.removeItem(item)
        self._fixed_items.clear()
        self._list.clear()
        for idx, q in enumerate(template.questions):
            opts = [
                OptionBox(o.value, o.x, o.y, o.w, o.h, getattr(o, "reference_roi_path", "") or "")
                for o in sorted(q.options, key=lambda x: x.value)
            ]
            self._question_rects.append(opts)
            self._list.addItem(QListWidgetItem(f"Soru {q.question_id} ({q.variable_name})"))
            for o in opts:
                r = QRectF(o.x, o.y, o.w, o.h)
                item = QGraphicsRectItem(r)
                item.setPen(QPen(QColor(200, 60, 60), 2))
                self._scene.addItem(item)
                self._fixed_items.append(item)
            self._meta_overrides[idx] = {
                "reverse_coded": q.reverse_coded,
                "dimension": q.dimension,
            }
        self._refresh_status()
