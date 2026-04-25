from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.omr_reader import MarkDetectionConfig


class SettingsDialog(QDialog):
    """Okuma, kalite ve işaret algılama (insan işareti) ayarları."""

    def __init__(
        self,
        settings: QSettings,
        reading_options: Dict[str, Any],
        omr_threshold: float,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Okuma Ayarları")
        self.setMinimumWidth(520)
        self._settings = settings
        self._reading_options = dict(reading_options)
        self._mark_base = MarkDetectionConfig()

        form = QFormLayout()
        self._thr = QDoubleSpinBox()
        self._thr.setRange(0.05, 0.6)
        self._thr.setSingleStep(0.01)
        self._thr.setDecimals(3)
        self._thr.setValue(float(omr_threshold))
        self._thr.setToolTip("Eski doluluk tabanlı yardımcı eşik; yeni işaret motoru çoğunlukla metrik tabanlıdır.")
        form.addRow("İşaret eşiği (doluluk, geriye dönük):", self._thr)

        self._min_ans_score = QDoubleSpinBox()
        self._min_ans_score.setRange(0.01, 0.45)
        self._min_ans_score.setSingleStep(0.005)
        self._min_ans_score.setDecimals(3)
        self._min_ans_score.setValue(float(reading_options.get("minimum_answer_score", 0.04)))
        self._min_ans_score.setToolTip("Soru bazlı toplam skor; altında genelde boş, göreli kazanan varsa kurtarma devreye girer.")
        form.addRow("Soru: minimum cevap skoru:", self._min_ans_score)

        self._clear_gap = QDoubleSpinBox()
        self._clear_gap.setRange(0.02, 0.25)
        self._clear_gap.setSingleStep(0.01)
        self._clear_gap.setDecimals(3)
        self._clear_gap.setValue(float(reading_options.get("clear_gap_threshold", 0.06)))
        form.addRow("Soru: net ayrım (best−second) eşiği:", self._clear_gap)

        self._multi_gap = QDoubleSpinBox()
        self._multi_gap.setRange(0.005, 0.2)
        self._multi_gap.setSingleStep(0.01)
        self._multi_gap.setDecimals(3)
        self._multi_gap.setValue(float(reading_options.get("multi_gap_threshold", 0.02)))
        form.addRow("Soru: çoklu işaret (yakın iki yüksek skor):", self._multi_gap)

        self._min_conf = QDoubleSpinBox()
        self._min_conf.setRange(0.3, 1.0)
        self._min_conf.setSingleStep(0.05)
        self._min_conf.setDecimals(2)
        self._min_conf.setValue(float(reading_options.get("min_confidence_review", 0.8)))
        form.addRow("Manuel kontrol için min. güven (soru ortalaması):", self._min_conf)

        self._blur = QDoubleSpinBox()
        self._blur.setRange(10.0, 300.0)
        self._blur.setValue(float(reading_options.get("blur_warn_below", 80.0)))
        form.addRow("Bulanıklık uyarı eşiği (Laplacian):", self._blur)

        self._auto_rot = QCheckBox("Otomatik döndürme (EXIF + açı tahmini)")
        self._auto_rot.setChecked(bool(reading_options.get("auto_rotate", True)))
        self._auto_persp = QCheckBox("Otomatik perspektif / köşe hizalama")
        self._auto_persp.setChecked(bool(reading_options.get("auto_perspective", True)))
        self._empty_rev = QCheckBox("Boş cevapları manuel kontrole gönder")
        self._empty_rev.setChecked(bool(reading_options.get("empty_to_manual_review", True)))
        self._multi_rev = QCheckBox("Çoklu işaretleri manuel kontrole gönder")
        self._multi_rev.setChecked(bool(reading_options.get("multi_to_manual_review", True)))

        grp = QGroupBox("Davranış")
        gv = QVBoxLayout(grp)
        gv.addWidget(self._auto_rot)
        gv.addWidget(self._auto_persp)
        gv.addWidget(self._empty_rev)
        gv.addWidget(self._multi_rev)

        # --- İşaret algılama (ROI içi metrikler) ---
        mark_form = QFormLayout()
        self._sens = QSlider(Qt.Horizontal)
        self._sens.setRange(0, 100)
        self._sens.setValue(int(reading_options.get("mark_sensitivity", 50)))
        self._sens_label = QLabel()
        self._sens_row = QHBoxLayout()
        self._sens_row.addWidget(self._sens, stretch=1)
        self._sens_row.addWidget(self._sens_label)
        self._update_sens_label()
        self._sens.valueChanged.connect(self._on_sensitivity_moved)

        sens_wrap = QWidget()
        sens_l = QVBoxLayout(sens_wrap)
        sens_l.setContentsMargins(0, 0, 0, 0)
        sens_l.addLayout(self._sens_row)
        sens_hint = QLabel(
            "Kaydırıcı: düşük = daha seçici (daha az işaret), yüksek = daha hassas. "
            "Kaydırınca aşağıdaki eşikler güncellenir; gerekirse tek tek ince ayar yapın."
        )
        sens_hint.setWordWrap(True)
        sens_l.addWidget(sens_hint)
        mark_form.addRow("İşaret hassasiyeti:", sens_wrap)

        self._inner_n = QDoubleSpinBox()
        self._inner_n.setRange(0.12, 0.45)
        self._inner_n.setSingleStep(0.01)
        self._inner_n.setDecimals(3)
        self._inner_n.setValue(
            float(
                reading_options.get(
                    "inner_margin_ratio",
                    reading_options.get("inner_margin_normal", self._mark_base.inner_margin_ratio),
                )
            )
        )
        mark_form.addRow("İç margin oranı (kenar yok say, önerilen 0.25):", self._inner_n)

        self._min_inner_px = QSpinBox()
        self._min_inner_px.setRange(2, 16)
        self._min_inner_px.setValue(int(reading_options.get("min_inner_margin", self._mark_base.min_inner_margin)))
        mark_form.addRow("İç margin minimum (piksel):", self._min_inner_px)

        self._roi_shift = QSpinBox()
        self._roi_shift.setRange(0, 8)
        self._roi_shift.setValue(int(reading_options.get("roi_align_max_shift", getattr(self._mark_base, "roi_align_max_shift", 4))))
        mark_form.addRow("ROI hizalama max kaydırma (px):", self._roi_shift)

        self._bd_thr = QDoubleSpinBox()
        self._bd_thr.setRange(0.01, 0.2)
        self._bd_thr.setDecimals(4)
        self._bd_thr.setSingleStep(0.005)
        self._bd_thr.setValue(float(reading_options.get("border_dark_threshold", self._mark_base.border_dark_threshold)))
        mark_form.addRow("Kenar-only: kenar koyu oranı eşiği:", self._bd_thr)

        self._boc_thr = QDoubleSpinBox()
        self._boc_thr.setRange(0.002, 0.08)
        self._boc_thr.setDecimals(4)
        self._boc_thr.setSingleStep(0.002)
        self._boc_thr.setValue(
            float(reading_options.get("border_only_center_threshold", self._mark_base.border_only_center_threshold))
        )
        mark_form.addRow("Kenar-only: merkez üst sınır (altında kenar-only):", self._boc_thr)

        self._core_ratio = QDoubleSpinBox()
        self._core_ratio.setRange(0.10, 0.40)
        self._core_ratio.setDecimals(3)
        self._core_ratio.setSingleStep(0.02)
        self._core_ratio.setValue(float(reading_options.get("core_region_ratio", self._mark_base.core_region_ratio)))
        mark_form.addRow("Merkez çekirdek oranı (ROI kısa kenara göre):", self._core_ratio)

        self._inner_s = QDoubleSpinBox()
        self._inner_s.setRange(0.05, 0.30)
        self._inner_s.setSingleStep(0.01)
        self._inner_s.setDecimals(3)
        self._inner_s.setValue(float(reading_options.get("inner_margin_small", self._mark_base.inner_margin_small)))
        mark_form.addRow("İç margin (küçük ROI):", self._inner_s)

        self._small_roi = QSpinBox()
        self._small_roi.setRange(12, 120)
        self._small_roi.setValue(int(reading_options.get("small_roi_px", self._mark_base.small_roi_px)))
        mark_form.addRow("Küçük ROI eşiği (px, kısa kenar):", self._small_roi)

        self._thr_dark = QDoubleSpinBox()
        self._thr_dark.setRange(0.001, 0.15)
        self._thr_dark.setDecimals(4)
        self._thr_dark.setSingleStep(0.002)
        self._thr_dark.setValue(
            float(reading_options.get("center_dark_threshold", reading_options.get("thr_dark", self._mark_base.thr_dark)))
        )
        mark_form.addRow("İç ROI koyu piksel oranı eşiği (merkez karar):", self._thr_dark)

        self._thr_nw = QDoubleSpinBox()
        self._thr_nw.setRange(0.001, 0.2)
        self._thr_nw.setDecimals(4)
        self._thr_nw.setSingleStep(0.002)
        self._thr_nw.setValue(
            float(reading_options.get("center_non_white_threshold", reading_options.get("thr_non_white", self._mark_base.thr_non_white)))
        )
        mark_form.addRow("İç ROI beyaz dışı oran eşiği:", self._thr_nw)

        self._thr_edge = QDoubleSpinBox()
        self._thr_edge.setRange(0.001, 0.08)
        self._thr_edge.setDecimals(4)
        self._thr_edge.setSingleStep(0.001)
        self._thr_edge.setValue(
            float(reading_options.get("center_edge_threshold", reading_options.get("thr_edge", self._mark_base.thr_edge)))
        )
        mark_form.addRow("İç ROI Canny yoğunluk eşiği:", self._thr_edge)

        self._thr_lap = QDoubleSpinBox()
        self._thr_lap.setRange(1.0, 200.0)
        self._thr_lap.setDecimals(1)
        self._thr_lap.setSingleStep(2.0)
        self._thr_lap.setValue(float(reading_options.get("thr_laplacian", self._mark_base.thr_laplacian)))
        mark_form.addRow("Laplacian varyans eşiği:", self._thr_lap)

        self._thr_stroke = QDoubleSpinBox()
        self._thr_stroke.setRange(0.001, 0.08)
        self._thr_stroke.setDecimals(4)
        self._thr_stroke.setSingleStep(0.001)
        self._thr_stroke.setValue(
            float(reading_options.get("center_stroke_threshold", reading_options.get("thr_stroke", self._mark_base.thr_stroke)))
        )
        mark_form.addRow("İç ROI gradyan (ince çizgi) eşiği:", self._thr_stroke)

        self._thr_center = QDoubleSpinBox()
        self._thr_center.setRange(0.01, 0.3)
        self._thr_center.setDecimals(3)
        self._thr_center.setSingleStep(0.01)
        self._thr_center.setValue(float(reading_options.get("thr_center", self._mark_base.thr_center)))
        mark_form.addRow("Merkez koyulaşma eşiği:", self._thr_center)

        self._min_mark_conf = QDoubleSpinBox()
        self._min_mark_conf.setRange(0.02, 0.6)
        self._min_mark_conf.setDecimals(3)
        self._min_mark_conf.setSingleStep(0.02)
        self._min_mark_conf.setValue(
            float(reading_options.get("min_mark_confidence", reading_options.get("minimum_confidence", self._mark_base.min_mark_confidence)))
        )
        mark_form.addRow("Minimum kutu güveni (altında boş say):", self._min_mark_conf)

        self._strong_floor = QDoubleSpinBox()
        self._strong_floor.setRange(0.05, 0.8)
        self._strong_floor.setDecimals(3)
        self._strong_floor.setSingleStep(0.02)
        self._strong_floor.setValue(float(reading_options.get("strong_confidence_floor", self._mark_base.strong_confidence_floor)))
        mark_form.addRow("Güçlü güven tabanı (metrik zayıf olsa bile):", self._strong_floor)

        self._adapt_bs = QSpinBox()
        self._adapt_bs.setRange(3, 51)
        self._adapt_bs.setSingleStep(2)
        vbs = int(reading_options.get("adaptive_block_size", self._mark_base.adaptive_block_size))
        if vbs % 2 == 0:
            vbs += 1
        self._adapt_bs.setValue(vbs)
        mark_form.addRow("Adaptive threshold blok boyutu (tek sayı):", self._adapt_bs)

        mark_grp = QGroupBox("İşaret algılama (kenar yok say, merkez / çekirdek zorunlu)")
        mark_grp.setLayout(mark_form)

        top = QWidget()
        top_l = QVBoxLayout(top)
        top_l.addLayout(form)
        top_l.addWidget(grp)
        top_l.addWidget(mark_grp)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(top)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        root = QVBoxLayout(self)
        root.addWidget(scroll)
        root.addWidget(buttons)

    def _sensitivity_factor(self) -> float:
        """0 = daha seçici (yüksek eşik), 100 = daha hassas (düşük eşik)."""
        s = float(self._sens.value())
        return 1.42 - 0.84 * (s / 100.0)

    def _update_sens_label(self) -> None:
        self._sens_label.setText(f"{self._sens.value()} → ×{self._sensitivity_factor():.2f}")

    def _on_sensitivity_moved(self, _v: int) -> None:
        self._update_sens_label()
        b = self._mark_base
        f = self._sensitivity_factor()
        self._thr_dark.setValue(round(b.thr_dark * f, 4))
        self._thr_nw.setValue(round(b.thr_non_white * f, 4))
        self._thr_edge.setValue(round(b.thr_edge * f, 4))
        self._thr_lap.setValue(round(b.thr_laplacian * f, 1))
        self._thr_stroke.setValue(round(b.thr_stroke * f, 4))
        self._thr_center.setValue(round(b.thr_center * f, 3))
        self._min_mark_conf.setValue(round(max(0.05, min(0.5, b.min_mark_confidence * (f * 0.92))), 3))
        self._strong_floor.setValue(round(max(0.12, min(0.45, b.strong_confidence_floor * (f * 0.95))), 3))
        self._bd_thr.setValue(round(max(0.02, min(0.15, b.border_dark_threshold * f)), 4))
        self._boc_thr.setValue(round(max(0.005, min(0.04, b.border_only_center_threshold * f)), 4))
        self._core_ratio.setValue(round(max(0.12, min(0.35, b.core_region_ratio * (2.0 - f))), 3))

    def omr_threshold(self) -> float:
        return float(self._thr.value())

    def reading_options(self) -> Dict[str, Any]:
        out = dict(self._reading_options)
        bs = int(self._adapt_bs.value())
        if bs % 2 == 0:
            bs += 1
        out.update(
            {
                "auto_rotate": self._auto_rot.isChecked(),
                "auto_perspective": self._auto_persp.isChecked(),
                "blur_warn_below": float(self._blur.value()),
                "min_confidence_review": float(self._min_conf.value()),
                "minimum_answer_score": float(self._min_ans_score.value()),
                "clear_gap_threshold": float(self._clear_gap.value()),
                "multi_gap_threshold": float(self._multi_gap.value()),
                "empty_to_manual_review": self._empty_rev.isChecked(),
                "multi_to_manual_review": self._multi_rev.isChecked(),
                "mark_sensitivity": int(self._sens.value()),
                "inner_margin_ratio": float(self._inner_n.value()),
                "inner_margin_normal": float(self._inner_n.value()),
                "min_inner_margin": int(self._min_inner_px.value()),
                "roi_align_max_shift": int(self._roi_shift.value()),
                "inner_margin_small": float(self._inner_s.value()),
                "small_roi_px": int(self._small_roi.value()),
                "border_dark_threshold": float(self._bd_thr.value()),
                "border_only_center_threshold": float(self._boc_thr.value()),
                "core_region_ratio": float(self._core_ratio.value()),
                "center_dark_threshold": float(self._thr_dark.value()),
                "center_non_white_threshold": float(self._thr_nw.value()),
                "center_edge_threshold": float(self._thr_edge.value()),
                "center_stroke_threshold": float(self._thr_stroke.value()),
                "core_dark_threshold": float(self._thr_dark.value()) * 0.5,
                "core_non_white_threshold": float(self._thr_nw.value()),
                "core_edge_threshold": float(self._thr_edge.value()) * 0.75,
                "core_stroke_threshold": float(self._thr_stroke.value()) * 0.75,
                "thr_dark": float(self._thr_dark.value()),
                "thr_non_white": float(self._thr_nw.value()),
                "thr_edge": float(self._thr_edge.value()),
                "thr_laplacian": float(self._thr_lap.value()),
                "thr_stroke": float(self._thr_stroke.value()),
                "thr_center": float(self._thr_center.value()),
                "min_mark_confidence": float(self._min_mark_conf.value()),
                "minimum_confidence": float(self._min_mark_conf.value()),
                "strong_confidence_floor": float(self._strong_floor.value()),
                "adaptive_block_size": bs,
            }
        )
        return out
