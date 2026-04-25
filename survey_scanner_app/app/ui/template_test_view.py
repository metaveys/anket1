"""Şablon doğrulama: örnek dolu formlar ve kalibrasyon önerileri."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from app.core.omr_calibration import merge_suggestions_into_reading_options, suggest_thresholds_from_readings
from app.core.omr_reader import load_bgr, read_pipeline_options_from_dict, read_survey_page

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

    from app.core.project_manager import ProjectManager


def open_template_test_dialog(parent: "QWidget", pm: "ProjectManager") -> None:
    if not pm.state:
        QMessageBox.warning(parent, "Uyarı", "Önce bir proje açın.")
        return
    tpl = pm.load_template()
    if not tpl or not tpl.pages:
        QMessageBox.warning(parent, "Uyarı", "Şablon yok.")
        return

    dlg = QDialog(parent)
    dlg.setWindowTitle("Şablon testi ve kalibrasyon")
    dlg.resize(760, 520)
    out = QTextEdit()
    out.setReadOnly(True)
    ro = dict(pm.state.reading_options)
    thr = float(pm.state.omr_threshold)

    def run_test_one(path: Path) -> None:
        page = tpl.pages[0]
        try:
            img = load_bgr(str(path))
        except Exception as exc:
            QMessageBox.warning(parent, "Hata", str(exc))
            return
        opts = read_pipeline_options_from_dict(ro, thr, pm.state.root_dir)
        res = read_survey_page(img, page, opts, 0, path.name, str(path), page_index=page.page_index)
        lines: List[str] = []
        for k, v in res.readings.items():
            qd = getattr(v, "question_decision", None) or {}
            lines.append(
                f"{k}: değer={v.value}, güven={v.confidence_score:.2f}, durum={v.status.value}\n"
                f"   best={qd.get('best_score')} second={qd.get('second_score')} gap={qd.get('score_gap')} → {qd.get('reason', '')}"
            )
        out.setPlainText("\n".join(lines[:50]) + ("\n…" if len(lines) > 50 else ""))

    def calibrate() -> None:
        files, _ = QFileDialog.getOpenFileNames(
            parent,
            "5–10 örnek dolu form seçin",
            str(pm.state.root_dir / "photos"),
            "Görseller (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;Tümü (*.*)",
        )
        if not files:
            return
        page = tpl.pages[0]
        opts = read_pipeline_options_from_dict(ro, thr, pm.state.root_dir)
        per_form: List[dict] = []
        for fp in files[:12]:
            p = Path(fp)
            try:
                img = load_bgr(str(p))
            except Exception:
                continue
            res = read_survey_page(img, page, opts, 0, p.name, str(p), page_index=page.page_index)
            per_form.append(dict(res.readings))
        if not per_form:
            QMessageBox.warning(parent, "Kalibrasyon", "Hiçbir görsel okunamadı.")
            return
        sug = suggest_thresholds_from_readings(per_form)
        txt = "Önerilen eşikler (reading_options):\n" + "\n".join(f"  {k}: {v}" for k, v in sug.items())
        out.setPlainText(txt)
        if (
            QMessageBox.question(
                parent,
                "Kalibrasyon",
                "Bu değerleri proje okuma ayarlarına uygulamak ister misiniz?",
            )
            == QMessageBox.StandardButton.Yes
        ):
            merged = merge_suggestions_into_reading_options(ro, sug)
            pm.state.reading_options = merged
            pm.save()
            QMessageBox.information(parent, "Kalibrasyon", "Okuma ayarları güncellendi ve kaydedildi.")

    btn_one = QPushButton("Tek görsel test et…")
    btn_cal = QPushButton("Kalibrasyon (çoklu örnek)…")

    def pick_one() -> None:
        f, _ = QFileDialog.getOpenFileName(
            parent,
            "Örnek dolu form",
            str(pm.state.root_dir / "photos"),
            "Görseller (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;Tümü (*.*)",
        )
        if f:
            run_test_one(Path(f))

    btn_one.clicked.connect(pick_one)
    btn_cal.clicked.connect(calibrate)

    row = QHBoxLayout()
    row.addWidget(btn_one)
    row.addWidget(btn_cal)
    lay = QVBoxLayout(dlg)
    lay.addLayout(row)
    lay.addWidget(out)
    bb = QDialogButtonBox(QDialogButtonBox.Close)
    bb.rejected.connect(dlg.reject)
    lay.addWidget(bb)
    dlg.exec()
