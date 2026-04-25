from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.template_subtraction import detect_mark_by_template_subtraction

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.form_template import FormTemplate
from app.core.image_processor import imread_unicode
from app.core.omr_reader import detect_any_mark, mark_config_from_dict
from app.models.answer import AnswerStatus, CellReading


def _gray_np_to_pixmap(gray: np.ndarray, size: int = 44) -> QPixmap:
    if gray is None or gray.size < 2:
        return QPixmap()
    g = np.ascontiguousarray(gray)
    h, w = g.shape[:2]
    if h < 1 or w < 1:
        return QPixmap()
    qimg = QImage(g.data, w, h, w, QImage.Format_Grayscale8).copy()
    return QPixmap.fromImage(qimg).scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def _border_for_tile(
    opt_val: int,
    cell: Optional[CellReading],
    detail: Dict[str, Any],
) -> str:
    """Yeşil: seçilen cevap; sarı: şüpheli; kırmızı: çoklu işaret / ek işaretli kutu; gri: boş."""
    marked = bool(detail.get("marked"))
    if cell is None:
        return "#888888"
    st = cell.status
    chosen = cell.value == opt_val
    if st == AnswerStatus.MULTI:
        if chosen:
            return "#22aa22"
        if marked:
            return "#cc3333"
        return "#bbbbbb"
    if st == AnswerStatus.SUSPICIOUS:
        return "#e6c200"
    if st == AnswerStatus.OK and chosen:
        return "#22aa22"
    if st == AnswerStatus.EMPTY or not marked:
        return "#bbbbbb"
    return "#888888"


class ImageReviewWidget(QWidget):
    """Sağ panel: tam görsel, seçenek ROI önizlemeleri, kenar/merkez debug görüntüleri."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._full = QLabel()
        self._full.setAlignment(Qt.AlignCenter)
        self._tiles_row = QWidget()
        self._tiles_layout = QHBoxLayout(self._tiles_row)
        self._tiles_layout.setContentsMargins(0, 0, 0, 0)
        self._debug_strip_scroll = QScrollArea()
        self._debug_strip_scroll.setWidgetResizable(True)
        self._debug_strip_scroll.setMinimumHeight(120)
        self._debug_strip_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._debug_strip_inner = QWidget()
        self._debug_strip_layout = QHBoxLayout(self._debug_strip_inner)
        self._debug_strip_layout.setContentsMargins(0, 0, 0, 0)
        self._debug_strip_scroll.setWidget(self._debug_strip_inner)
        self._zoom = QLabel()
        self._zoom.setAlignment(Qt.AlignCenter)
        self._zoom.setMinimumHeight(160)
        self._debug = QTextEdit()
        self._debug.setReadOnly(True)
        self._debug.setMaximumHeight(220)
        self._debug.setPlaceholderText("Seçenek metrikleri ve reason (border_only, user_mark, …) burada.")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._full)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Anket görseli"), alignment=Qt.AlignLeft)
        layout.addWidget(scroll, stretch=2)
        layout.addWidget(QLabel("Seçenek bölgeleri"), alignment=Qt.AlignLeft)
        layout.addWidget(self._tiles_row)
        layout.addWidget(
            QLabel("Debug: şablonda referans varsa Ref | Dolu | Fark; yoksa iç ROI analizi"),
            alignment=Qt.AlignLeft,
        )
        layout.addWidget(self._debug_strip_scroll)
        layout.addWidget(QLabel("Soru alanı"), alignment=Qt.AlignLeft)
        layout.addWidget(self._zoom, stretch=1)
        layout.addWidget(self._debug)

        self._template: Optional[FormTemplate] = None
        self._image_path: Optional[Path] = None
        self._page_index: int = 1
        self._reading_options: Dict[str, Any] = {}
        self._project_root: Optional[Path] = None

    def set_reading_options(self, options: Optional[Dict[str, Any]]) -> None:
        self._reading_options = dict(options or {})

    def set_project_root(self, root: Optional[Path]) -> None:
        self._project_root = root

    def clear(self) -> None:
        self._template = None
        self._image_path = None
        self._full.clear()
        self._zoom.clear()
        self._debug.clear()
        self._clear_tiles()
        self._clear_debug_strip()

    def _clear_tiles(self) -> None:
        while self._tiles_layout.count():
            item = self._tiles_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _clear_debug_strip(self) -> None:
        while self._debug_strip_layout.count():
            item = self._debug_strip_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def set_image(self, path: Path, template: Optional[FormTemplate] = None, page_index: int = 1) -> None:
        self._image_path = path
        self._template = template
        self._page_index = page_index
        if not path.is_file():
            self.clear()
            return
        img = QImage(str(path))
        if img.isNull():
            self._full.setText("Görsel yüklenemedi.")
            return
        self._full.setPixmap(QPixmap.fromImage(img).scaled(720, 960, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self._zoom.clear()
        self._clear_tiles()
        self._clear_debug_strip()
        self._debug.clear()

    def focus_variable(
        self,
        variable_name: Optional[str],
        page_index: Optional[int] = None,
        cell: Optional[CellReading] = None,
    ) -> None:
        self._clear_tiles()
        self._clear_debug_strip()
        self._debug.clear()
        if not self._image_path or not self._image_path.is_file() or not self._template or not variable_name:
            self._zoom.clear()
            return
        pidx = page_index if page_index is not None else self._page_index
        page = self._template.get_page(pidx)
        if not page:
            page = self._template.pages[0] if self._template.pages else None
        if not page:
            self._zoom.clear()
            return
        q = next((qq for qq in page.questions if qq.variable_name == variable_name), None)
        if not q or not q.options:
            self._zoom.clear()
            return

        img = QImage(str(self._image_path))
        if img.isNull():
            return

        metrics_list: List[Dict[str, Any]] = list(cell.option_mark_metrics) if cell and cell.option_mark_metrics else []
        metrics_by_val = {int(m.get("value", -1)): m for m in metrics_list if m.get("value") is not None}
        opts_sorted = sorted(q.options, key=lambda o: o.value)
        option_shape = getattr(q, "option_shape", "square") or "square"

        mark_cfg = mark_config_from_dict(self._reading_options)

        bgr = imread_unicode(self._image_path, cv2.IMREAD_COLOR)

        for o in opts_sorted:
            crop = img.copy(o.x, o.y, o.w, o.h)
            pm = QPixmap.fromImage(crop).scaled(72, 72, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            fr = QFrame()
            fr.setFrameShape(QFrame.Box)
            detail: Dict[str, Any] = dict(metrics_by_val.get(o.value, {}))
            color = _border_for_tile(o.value, cell, detail)
            fr.setStyleSheet(f"QFrame {{ border: 3px solid {color}; border-radius: 4px; }}")
            tip = (
                f"Seçenek {o.value}\n"
                f"işaretli={detail.get('marked', False)} decision={detail.get('decision_reason', detail.get('reason', ''))} güven={float(detail.get('confidence', 0)):.3f}\n"
                f"c_dark={float(detail.get('center_dark_ratio', 0)):.4f} core_nw={float(detail.get('core_non_white_ratio', 0)):.4f}\n"
                f"edge={float(detail.get('center_edge_density', 0)):.4f}"
            )
            fr.setToolTip(tip)
            lay = QVBoxLayout(fr)
            lab = QLabel()
            lab.setPixmap(pm)
            lab.setAlignment(Qt.AlignCenter)
            lab.setToolTip(tip)
            lay.addWidget(lab)
            cap = QLabel(f"{o.value}")
            cap.setAlignment(Qt.AlignCenter)
            lay.addWidget(cap)
            self._tiles_layout.addWidget(fr)

            col = QFrame()
            col.setFrameShape(QFrame.StyledPanel)
            col.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Minimum)
            col_l = QVBoxLayout(col)
            col_l.addWidget(QLabel(f"#{o.value}"), alignment=Qt.AlignHCenter)
            if bgr is not None and bgr.size > 0:
                h_img, w_img = bgr.shape[:2]
                x0, y0, ww, hh = max(0, o.x), max(0, o.y), o.w, o.h
                x1, y1 = min(w_img, x0 + ww), min(h_img, y0 + hh)
                if x1 > x0 and y1 > y0:
                    patch = bgr[y0:y1, x0:x1]
                    if len(patch.shape) == 3:
                        gpatch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                    else:
                        gpatch = patch
                    row = QHBoxLayout()
                    ref_path = getattr(o, "reference_roi_path", "") or ""
                    use_sub = bool(self._project_root and ref_path)
                    ref_gray = None
                    if use_sub:
                        rp = self._project_root / ref_path
                        if rp.is_file():
                            ref_gray = imread_unicode(rp, cv2.IMREAD_GRAYSCALE)
                    if ref_gray is not None and ref_gray.size > 0:
                        dbg = detect_mark_by_template_subtraction(
                            ref_gray, gpatch, mark_cfg, include_debug=True
                        )
                        for k, tip in (
                            ("debug_reference_sub", "reference_roi (boş)"),
                            ("debug_filled_aligned", "filled_roi (dolu, hizalı)"),
                            ("debug_diff", "difference_roi (fark)"),
                        ):
                            arr = dbg.get(k)
                            if isinstance(arr, np.ndarray) and arr.size > 0:
                                pl = QLabel()
                                pl.setPixmap(_gray_np_to_pixmap(arr, 40))
                                pl.setToolTip(tip)
                                row.addWidget(pl)
                            else:
                                row.addWidget(QLabel("—"))
                        ref_arr = dbg.get("debug_reference_sub")
                        fil_arr = dbg.get("debug_filled_aligned")
                        if isinstance(ref_arr, np.ndarray) and isinstance(fil_arr, np.ndarray) and ref_arr.size > 0 and fil_arr.size > 0:
                            ov = cv2.addWeighted(ref_arr, 0.5, fil_arr, 0.5, 0.0)
                            pl = QLabel()
                            pl.setPixmap(_gray_np_to_pixmap(ov, 40))
                            pl.setToolTip("overlay(ref+filled)")
                            row.addWidget(pl)
                        wwrap = QWidget()
                        wwrap.setLayout(row)
                        col_l.addWidget(wwrap)
                        col_l.addWidget(
                            QLabel(
                                f"m={dbg.get('marked')} {dbg.get('method', '')}\n"
                                f"decision_reason:\n{dbg.get('decision_reason', '')}\n"
                                f"dp={float(dbg.get('diff_pixel_ratio', 0)):.4f} corr={float(dbg.get('alignment_correlation', 0)):.3f} "
                                f"güven={float(dbg.get('confidence', 0)):.3f}"
                            )
                        )
                    else:
                        dbg = detect_any_mark(
                            gpatch, mark_cfg, option_shape=option_shape, include_debug_visuals=True
                        )
                        keys = [
                            ("debug_original", "O"),
                            ("debug_inner", "İç"),
                            ("debug_border", "Kenar"),
                            ("debug_center", "Mrkz"),
                            ("debug_core", "Çekirdek"),
                        ]
                        for k, short in keys:
                            arr = dbg.get(k)
                            if isinstance(arr, np.ndarray) and arr.size > 0:
                                pl = QLabel()
                                pl.setPixmap(_gray_np_to_pixmap(arr, 40))
                                pl.setToolTip(k)
                                row.addWidget(pl)
                            else:
                                row.addWidget(QLabel("—"))
                        wwrap = QWidget()
                        wwrap.setLayout(row)
                        col_l.addWidget(wwrap)
                        col_l.addWidget(
                            QLabel(
                                f"m={dbg.get('marked')} (yerel ROI)\n"
                                f"decision_reason:\n{dbg.get('decision_reason', dbg.get('reason', ''))}\n"
                                f"cd={float(dbg.get('center_dark_ratio', 0)):.3f} cnw={float(dbg.get('core_non_white_ratio', 0)):.3f}"
                            )
                        )
            self._debug_strip_layout.addWidget(col)

        xs = [o.x for o in q.options]
        ys = [o.y for o in q.options]
        xe = [o.x + o.w for o in q.options]
        ye = [o.y + o.h for o in q.options]
        margin = 24
        x0 = max(0, min(xs) - margin)
        y0 = max(0, min(ys) - margin)
        x1 = min(page.page_width, max(xe) + margin)
        y1 = min(page.page_height, max(ye) + margin)
        crop2 = img.copy(int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        self._zoom.setPixmap(QPixmap.fromImage(crop2).scaled(480, 280, Qt.KeepAspectRatio, Qt.SmoothTransformation))

        if cell and metrics_list:
            lines = [
                f"Durum: {cell.status.value} | Cevap: {cell.value} | Soru güveni: {cell.confidence_score:.3f}",
                "--- Soru bazlı karar ---",
            ]
            qd = getattr(cell, "question_decision", None) or {}
            if isinstance(qd, dict) and qd:
                mode_str = qd.get("mode", "?")
                ref_str = "referanslı" if qd.get("has_any_ref") else "referanssız(inner-only)"
                lines.append(
                    f"mod={mode_str} | {ref_str} | "
                    f"best={qd.get('best_option')} score={float(qd.get('best_score', 0)):.3f} | "
                    f"2nd={qd.get('second_option')} {float(qd.get('second_score', 0)):.3f} | "
                    f"gap={float(qd.get('score_gap', 0)):.3f} | std={float(qd.get('score_std', 0)):.3f}"
                )
                lines.append(f"reason: {qd.get('reason', '')}")
                scores = qd.get("scores") if isinstance(qd.get("scores"), list) else []
                if scores:
                    lines.append("scores: " + ", ".join(f"{float(s):.3f}" for s in scores))
                for row in qd.get("option_scores") or []:
                    if isinstance(row, dict):
                        lines.append(
                            f"  #{row.get('value')}: total={float(row.get('total_score', 0)):.3f} "
                            f"tpl={float(row.get('template_diff_score', 0)):.3f} "
                            f"inner={float(row.get('inner_mark_score', 0)):.3f} "
                            f"raw_conf={float(row.get('raw_inner_conf', 0)):.3f} "
                            f"dark={float(row.get('interior_darkness', 0)):.3f} "
                            f"cross={float(row.get('cross_excess', 0)):.4f} "
                            f"rel={float(row.get('relative_score', 0)):.3f}"
                        )
            lines.append("--- Kayıtlı okuma (option_mark_metrics) ---")
            for m in sorted(metrics_list, key=lambda x: x.get("value", 0)):
                meth = m.get("method", "")
                if meth and meth.startswith("question_"):
                    bbox = m.get("original_bbox")
                    lines.append(
                        f"Değer {m.get('value')}: ensemble={float(m.get('ensemble_score', 0)):.3f} "
                        f"[{meth}]\n"
                        f"  tpl={float(m.get('template_diff_score', 0)):.3f} "
                        f"inner={float(m.get('inner_mark_score', 0)):.3f} "
                        f"rel={float(m.get('relative_score', 0)):.3f}"
                        + (f"\n  bbox={bbox}" if bbox else "")
                    )
                elif meth == "template_subtraction":
                    lines.append(
                        f"Değer {m.get('value')}: işaretli={m.get('marked')} method={meth}\n"
                        f"  decision_reason: {m.get('decision_reason', m.get('reason', ''))}\n"
                        f"  güven={m.get('confidence', 0):.3f} diff_p={m.get('diff_pixel_ratio', 0):.4f} "
                        f"diff_area={m.get('diff_contour_area', 0):.1f} diff_stroke={m.get('diff_stroke_density', 0):.4f}"
                    )
                else:
                    lines.append(
                        f"Değer {m.get('value')}: işaretli={m.get('marked')} method={meth}\n"
                        f"  decision_reason: {m.get('decision_reason', m.get('reason', ''))}\n"
                        f"  güven={m.get('confidence', 0):.3f}\n"
                        f"  c_dark={m.get('center_dark_ratio', 0):.4f} c_nw={m.get('center_non_white_ratio', 0):.4f} "
                        f"c_edge={m.get('center_edge_density', 0):.4f} core_nw={m.get('core_non_white_ratio', 0):.4f}\n"
                        f"  border_dark={m.get('border_dark_ratio', 0):.4f} pre_c_dark={m.get('pre_center_dark_ratio', 0):.4f}"
                    )
            self._debug.setPlainText("\n".join(lines))
