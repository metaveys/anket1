from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import cv2
from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QProgressDialog,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.data_exporter import (
    compute_variable_stats,
    export_csv,
    export_excel,
    suggest_export_path,
)
from app.core.form_template import FormTemplate
from app.core.image_processor import imread_unicode
from app.core.multi_page_manager import guess_page_index
from app.core.learning_store import append_learning_sample
from app.core.omr_reader import load_bgr, read_pipeline_options_from_dict, read_survey_page
from app.core.project_manager import ProjectManager
from app.core.template_reference import attach_reference_rois_to_template
from app.models.page_template import PageTemplate
from app.models.survey_result import SurveyResult
from app.ui.image_review import ImageReviewWidget
from app.ui.page_matcher import open_page_matcher
from app.ui.results_table import ResultsTableWidget
from app.ui.settings_dialog import SettingsDialog
from app.ui.template_editor import TemplateEditorDialog
from app.ui.user_guide_dialog import UserGuideDialog


class WelcomeWidget(QWidget):
    open_guide_clicked = Signal()

    def __init__(self) -> None:
        super().__init__()
        text = QLabel(
            "<h2>Anket Optik Okuma</h2>"
            "<p>Yeni proje oluşturun, boş form görseli yükleyin, şablonu tanımlayın, "
            "işaretli fotoğrafları ekleyin ve otomatik okutun.</p>"
            "<p>Menü ve araç çubuğundaki adımları sırayla kullanmanız yeterlidir.</p>"
        )
        text.setWordWrap(True)
        text.setAlignment(Qt.AlignTop)
        btn_guide = QPushButton("Kullanım kılavuzunu aç")
        btn_guide.clicked.connect(self.open_guide_clicked.emit)
        lay = QVBoxLayout(self)
        lay.addWidget(text)
        lay.addWidget(btn_guide, alignment=Qt.AlignLeft)
        lay.addStretch()


class StatsDialog(QDialog):
    def __init__(self, results: List[SurveyResult], variables: List[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Özet İstatistik")
        self.resize(720, 480)
        table = QTableWidget()
        headers = ["Değişken", "N", "Ortalama", "Std", "Boş", "f1", "f2", "f3", "f4", "f5"]
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setRowCount(len(variables))
        for i, var in enumerate(variables):
            freq, mean, std, empty = compute_variable_stats(results, var)
            n = sum(freq.values())
            table.setItem(i, 0, QTableWidgetItem(var))
            table.setItem(i, 1, QTableWidgetItem(str(n)))
            mean_s = "" if mean is None else f"{mean:.3f}"
            if n <= 1:
                std_s = "—" if n == 0 else "0.000"
            else:
                std_nan = isinstance(std, float) and std != std
                std_s = "" if std is None or std_nan else f"{std:.3f}"
            table.setItem(i, 2, QTableWidgetItem(mean_s))
            table.setItem(i, 3, QTableWidgetItem(std_s))
            table.setItem(i, 4, QTableWidgetItem(str(empty)))
            for k in range(1, 6):
                table.setItem(i, 4 + k, QTableWidgetItem(str(freq.get(k, 0))))
        table.resizeColumnsToContents()
        lay = QVBoxLayout(self)
        lay.addWidget(table)


class MainWindow(QMainWindow):
    def __init__(self, projects_root: Path) -> None:
        super().__init__()
        self.setWindowTitle("Fotoğraftan Anket Okuma ve Veri Hazırlama")
        self.resize(1280, 800)
        self._settings = QSettings("SurveyScanner", "SurveyScannerApp")
        self._pm = ProjectManager(projects_root)

        self._stack = QWidget()
        self._welcome = WelcomeWidget()
        self._welcome.open_guide_clicked.connect(self.open_user_guide)
        self._split = QSplitter(Qt.Horizontal)
        self._results = ResultsTableWidget()
        self._image_review = ImageReviewWidget()
        self._split.addWidget(self._results)
        self._split.addWidget(self._image_review)
        self._split.setStretchFactor(0, 3)
        self._split.setStretchFactor(1, 2)

        outer = QVBoxLayout()
        outer.addWidget(self._welcome)
        outer.addWidget(self._split)
        self._split.hide()
        self._welcome.show()
        cw = QWidget()
        cw.setLayout(outer)
        self.setCentralWidget(cw)

        self._results.variable_focused.connect(self._on_variable_focus)
        self._results.results_changed.connect(self._on_results_changed)
        self._results.manual_correction.connect(self._on_manual_correction)

        self._build_menus()
        self._build_toolbar()
        self._update_actions()

    # --- paths ---
    def _resolve_image_path(self, res: SurveyResult) -> Path:
        if not self._pm.state:
            return Path(res.image_path)
        p = Path(res.image_path)
        if p.is_absolute():
            return p
        return self._pm.state.root_dir / p

    def _normalize_result_paths(self) -> None:
        if not self._pm.state:
            return
        root = self._pm.state.root_dir.resolve()
        for r in self._pm.state.results:
            p = Path(r.image_path)
            full = (root / p).resolve() if not p.is_absolute() else p.resolve()
            try:
                r.image_path = str(full.relative_to(root))
            except ValueError:
                r.image_path = str(p)

    # --- UI events ---
    def _on_variable_focus(self, res: SurveyResult, var: str) -> None:
        if not self._pm.state:
            return
        path = self._resolve_image_path(res)
        tpl = self._pm.load_template()
        self._image_review.set_reading_options(dict(self._pm.state.reading_options))
        self._image_review.set_project_root(self._pm.state.root_dir)
        self._image_review.set_image(path, tpl, res.page_index)
        cell = res.readings.get(var)
        self._image_review.focus_variable(var, res.page_index, cell)

    def _on_results_changed(self) -> None:
        self._normalize_result_paths()
        self._pm.save()

    def _on_manual_correction(self, payload: dict) -> None:
        if not self._pm.state:
            return
        try:
            append_learning_sample(self._pm.state.root_dir, payload)
        except OSError:
            pass

    def _show_results_view(self) -> None:
        self._welcome.hide()
        self._split.show()

    def _show_welcome(self) -> None:
        self._split.hide()
        self._welcome.show()

    def _refresh_results_table(self) -> None:
        if not self._pm.state:
            return
        tpl = self._pm.load_template()
        variables = tpl.all_variable_names() if tpl else []
        self._results.set_data(self._pm.state.results, variables)
        if self._pm.state.results:
            first = self._pm.state.results[0]
            self._image_review.set_reading_options(dict(self._pm.state.reading_options))
            self._image_review.set_project_root(self._pm.state.root_dir)
            self._image_review.set_image(self._resolve_image_path(first), tpl, first.page_index)

    # --- menus ---
    def _build_menus(self) -> None:
        bar = self.menuBar()
        m_file = bar.addMenu("Dosya")
        self.act_new = QAction("Yeni Proje", self)
        self.act_new.triggered.connect(self.new_project)
        m_file.addAction(self.act_new)
        self.act_open = QAction("Proje Aç", self)
        self.act_open.triggered.connect(self.open_project)
        m_file.addAction(self.act_open)
        self.act_save = QAction("Projeyi Kaydet", self)
        self.act_save.triggered.connect(self.save_project)
        m_file.addAction(self.act_save)
        m_file.addSeparator()
        self.act_export = QAction("Dışa Aktar…", self)
        self.act_export.triggered.connect(self.export_menu)
        m_file.addAction(self.act_export)

        m_tpl = bar.addMenu("Şablon")
        self.act_blank = QAction("Boş Form Yükle", self)
        self.act_blank.triggered.connect(self.load_blank_form)
        m_tpl.addAction(self.act_blank)
        self.act_edit_tpl = QAction("Şablon Düzenle", self)
        self.act_edit_tpl.triggered.connect(self.edit_template)
        m_tpl.addAction(self.act_edit_tpl)
        self.act_page_count = QAction("Sayfa sayısı…", self)
        self.act_page_count.triggered.connect(self.set_page_count)
        m_tpl.addAction(self.act_page_count)
        self.act_match = QAction("Katılımcı / sayfa eşleştir…", self)
        self.act_match.triggered.connect(self.open_page_match_dialog)
        m_tpl.addAction(self.act_match)
        self.act_tpl_test = QAction("Şablon testi ve kalibrasyon…", self)
        self.act_tpl_test.triggered.connect(self.open_template_test_dialog)
        m_tpl.addAction(self.act_tpl_test)

        m_proc = bar.addMenu("İşlem")
        self.act_photos = QAction("Anket Fotoğrafları Yükle", self)
        self.act_photos.triggered.connect(self.load_photos)
        m_proc.addAction(self.act_photos)
        self.act_read = QAction("Otomatik Oku", self)
        self.act_read.triggered.connect(self.run_omr)
        m_proc.addAction(self.act_read)
        self.act_review = QAction("Manuel Kontrol", self)
        self.act_review.triggered.connect(self.open_review)
        m_proc.addAction(self.act_review)

        m_rep = bar.addMenu("Raporlar")
        self.act_data = QAction("Veri Seti", self)
        self.act_data.triggered.connect(self.open_review)
        m_rep.addAction(self.act_data)
        self.act_stats = QAction("Özet İstatistik", self)
        self.act_stats.triggered.connect(self.open_stats)
        m_rep.addAction(self.act_stats)

        m_set = bar.addMenu("Ayarlar")
        self.act_settings = QAction("Okuma Ayarları…", self)
        self.act_settings.triggered.connect(self.open_settings)
        m_set.addAction(self.act_settings)

        m_demo = bar.addMenu("Yardım")
        self.act_guide = QAction("Kullanım kılavuzu…", self)
        self.act_guide.triggered.connect(self.open_user_guide)
        m_demo.addAction(self.act_guide)
        m_demo.addSeparator()
        act_demo = QAction("Örnek demo proje oluştur", self)
        act_demo.triggered.connect(self.create_demo_project)
        m_demo.addAction(act_demo)

    def _build_toolbar(self) -> None:
        tb = self.addToolBar("Ana")
        tb.setMovable(False)

        def add(name, slot):
            a = QAction(name, self)
            a.triggered.connect(slot)
            tb.addAction(a)
            return a

        self.tb_new = add("Yeni Proje", self.new_project)
        self.tb_blank = add("Boş Form Yükle", self.load_blank_form)
        self.tb_tpl = add("Cevap Alanlarını Tanımla", self.edit_template)
        self.tb_photos = add("Fotoğraf Yükle", self.load_photos)
        self.tb_read = add("Anketleri Oku", self.run_omr)
        self.tb_review = add("Sonuçları Kontrol Et", self.open_review)
        self.tb_xlsx = add("Excel’e Aktar", self.export_xlsx)
        self.tb_csv = add("CSV’ye Aktar", self.export_csv)

    def _update_actions(self) -> None:
        has = self._pm.has_project
        for a in (
            self.act_save,
            self.act_blank,
            self.act_edit_tpl,
            self.act_page_count,
            self.act_match,
            self.act_tpl_test,
            self.act_photos,
            self.act_read,
            self.act_review,
            self.act_data,
            self.act_export,
            self.tb_blank,
            self.tb_tpl,
            self.tb_photos,
            self.tb_read,
            self.tb_review,
            self.tb_xlsx,
            self.tb_csv,
        ):
            a.setEnabled(has)

    # --- slots ---
    def new_project(self) -> None:
        name, ok = QInputDialog.getText(self, "Yeni Proje", "Proje adı:")
        if not ok or not name.strip():
            return
        root = self._pm.create_new(name.strip())
        thr = float(self._settings.value("omr_threshold", 0.18))
        self._pm.set_threshold(thr)
        self._results.set_data([], [])
        self._image_review.clear()
        self._show_welcome()
        self._update_actions()
        QMessageBox.information(self, "Proje", f"Proje oluşturuldu:\n{root}")

    def open_project(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Proje klasörünü seçin", str(self._pm.projects_root))
        if not path:
            return
        root = Path(path)
        if not (root / "project.json").is_file():
            QMessageBox.warning(self, "Hata", "Seçilen klasörde project.json bulunamadı.")
            return
        try:
            self._pm.load(root)
        except Exception as exc:
            QMessageBox.critical(self, "Hata", f"Proje yüklenemedi:\n{exc}")
            return
        for r in self._pm.state.results:
            p = Path(r.image_path)
            if not p.is_absolute():
                r.image_path = str(self._pm.state.root_dir / p)
        self._refresh_results_table()
        self._show_results_view()
        self._update_actions()

    def save_project(self) -> None:
        if not self._pm.has_project:
            QMessageBox.warning(self, "Uyarı", "Kaydedilecek proje yok.")
            return
        self._normalize_result_paths()
        self._pm.save()
        QMessageBox.information(self, "Kayıt", "Proje kaydedildi.")

    def load_blank_form(self) -> None:
        if not self._pm.has_project:
            QMessageBox.warning(self, "Uyarı", "Önce bir proje oluşturun veya açın.")
            return
        pc = max(1, self._pm.state.page_count)
        page_num, ok = QInputDialog.getInt(self, "Sayfa", "Boş form hangi sayfa için? (1 = ilk sayfa)", 1, 1, pc)
        if not ok:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Boş form görseli seçin",
            "",
            "Görseller (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)",
        )
        if not path:
            return
        src = Path(path)
        suf = src.suffix.lower()
        if suf not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
            QMessageBox.warning(self, "Uyarı", "Desteklenmeyen dosya tipi.")
            return
        dest = self._pm.state.root_dir / f"blank_form_sayfa{page_num}{src.suffix}"
        try:
            dest.write_bytes(src.read_bytes())
        except OSError as exc:
            QMessageBox.warning(self, "Hata", f"Görsel kopyalanamadı:\n{exc}")
            return
        self._pm.set_blank_form(dest.name, page_index=page_num)
        self._pm.save()
        QMessageBox.information(self, "Tamam", f"Boş form sayfa {page_num} olarak kaydedildi.")

    def edit_template(self) -> None:
        if not self._pm.has_project:
            QMessageBox.warning(self, "Uyarı", "Önce bir proje oluşturun veya açın.")
            return
        pc = max(1, self._pm.state.page_count)
        page_num, ok = QInputDialog.getInt(self, "Şablon", "Hangi sayfa şablonunu düzenliyorsunuz?", 1, 1, pc)
        if not ok:
            return
        bp = self._pm.state.blank_form_path_for_page(page_num)
        if not bp or not bp.is_file():
            QMessageBox.warning(self, "Uyarı", f"Sayfa {page_num} için boş form yükleyin.")
            return
        try:
            dlg = TemplateEditorDialog(bp, template_name=self._pm.state.project_name, parent=self)
        except ValueError as exc:
            QMessageBox.warning(self, "Hata", str(exc))
            return
        existing = self._pm.load_template()
        if existing and existing.pages and page_num <= len(existing.pages):
            sp = existing.pages[page_num - 1]
            dlg.load_existing(FormTemplate(template_name=existing.template_name, pages=[sp]))

        def _empty_page(idx: int, w: int, h: int) -> PageTemplate:
            return PageTemplate(
                page_index=idx,
                page_name=f"Sayfa {idx}",
                page_width=w,
                page_height=h,
                questions=[],
            )

        def on_saved(tpl: FormTemplate) -> None:
            new_p = tpl.pages[0]
            new_p.page_index = page_num
            new_p.page_name = f"Sayfa {page_num}"
            full = self._pm.load_template()
            pages = list(full.pages) if full and full.pages else []
            name = tpl.template_name if tpl.template_name else (full.template_name if full else "anket")
            if page_num - 1 < len(pages):
                pages[page_num - 1] = new_p
            else:
                while len(pages) < page_num - 1:
                    pages.append(_empty_page(len(pages) + 1, new_p.page_width, new_p.page_height))
                pages.append(new_p)
            merged = FormTemplate(template_name=name, pages=pages)
            blank_bgr = imread_unicode(bp, cv2.IMREAD_COLOR)
            if blank_bgr is None:
                QMessageBox.warning(self, "Hata", "Boş form görseli okunamadı; referans ROI oluşturulamadı.")
                self._pm.save_template(merged)
            else:
                merged = attach_reference_rois_to_template(self._pm.state.root_dir, merged, page_num, blank_bgr)
                self._pm.save_template(merged)
            QMessageBox.information(
                self,
                "Şablon",
                "Şablon kaydedildi. Boş formdan referans cevap alanı görselleri (template_refs) güncellendi.",
            )

        dlg.template_saved.connect(on_saved)
        dlg.exec()
        self._refresh_results_table()

    def load_photos(self) -> None:
        if not self._pm.has_project:
            QMessageBox.warning(self, "Uyarı", "Önce bir proje oluşturun veya açın.")
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Anket fotoğraflarını seçin",
            "",
            "Görseller (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)",
        )
        if not files:
            QMessageBox.warning(self, "Uyarı", "Hiç fotoğraf seçilmedi.")
            return
        warns = self._pm.add_photos([Path(f) for f in files])
        for w in warns:
            QMessageBox.warning(self, "Uyarı", w)
        self._pm.save()
        QMessageBox.information(self, "Tamam", f"{len(files)} dosya işlendi (uyarılar varsa gösterildi).")

    def run_omr(self) -> None:
        if not self._pm.has_project:
            QMessageBox.warning(self, "Uyarı", "Önce bir proje oluşturun veya açın.")
            return
        tpl = self._pm.load_template()
        if not tpl:
            QMessageBox.warning(self, "Uyarı", "Şablon tanımlanmadan okuma yapılamaz. Önce şablon oluşturun.")
            return
        errs = tpl.validate()
        if errs:
            QMessageBox.warning(self, "Şablon hatası", "\n".join(errs))
            return
        if not self._pm.state.photos:
            QMessageBox.warning(self, "Uyarı", "Hiç fotoğraf yüklenmemiş.")
            return
        ro = dict(self._pm.state.reading_options)
        thr = float(self._pm.state.omr_threshold)
        opts = read_pipeline_options_from_dict(ro, thr, self._pm.state.root_dir)
        hash_counts: dict[str, int] = {}
        for ph in self._pm.state.photos:
            if ph.content_hash:
                hash_counts[ph.content_hash] = hash_counts.get(ph.content_hash, 0) + 1

        results: List[SurveyResult] = []
        n = len(self._pm.state.photos)
        prog = QProgressDialog("Anket fotoğrafları okunuyor…", "İptal", 0, n, self)
        prog.setMinimumDuration(0)
        quality_msgs: List[str] = []
        for i, ph in enumerate(self._pm.state.photos):
            prog.setValue(i)
            QApplication.processEvents()
            if prog.wasCanceled():
                break
            full_path = self._pm.state.root_dir / ph.relative_path
            try:
                img = load_bgr(str(full_path))
            except Exception as exc:
                QMessageBox.warning(self, "Görsel", f"Görsel okunamadı ({ph.relative_path}):\n{exc}")
                continue
            pidx = ph.page_index
            page = tpl.get_page(pidx)
            if page is None and tpl.pages:
                hh, ww = img.shape[:2]
                pidx = guess_page_index(ww, hh, tpl.pages)
                page = tpl.get_page(pidx) or tpl.pages[0]
            if page is None:
                QMessageBox.warning(self, "Şablon", f"Sayfa şablonu yok: {ph.relative_path}")
                continue
            dup = bool(ph.content_hash and hash_counts.get(ph.content_hash, 0) > 1)
            try:
                res = read_survey_page(
                    img,
                    page,
                    opts,
                    ph.participant_id,
                    Path(ph.relative_path).name,
                    str(Path(ph.relative_path).as_posix()),
                    page_index=pidx,
                    duplicate_warning=dup,
                )
                results.append(res)
                wq = res.image_quality.get("warnings", [])
                if isinstance(wq, list) and wq:
                    quality_msgs.append(f"{ph.relative_path}: " + "; ".join(wq[:2]))
            except Exception as exc:
                QMessageBox.warning(self, "Okuma", f"Okuma hatası ({ph.relative_path}):\n{exc}")
        prog.setValue(n)
        self._pm.replace_results(results)
        self._refresh_results_table()
        self._show_results_view()
        msg = f"{len(results)} form okundu."
        if quality_msgs:
            msg += "\n\nKalite uyarıları (ilk birkaç):\n" + "\n".join(quality_msgs[:8])
            if len(quality_msgs) > 8:
                msg += "\n…"
        QMessageBox.information(self, "Tamam", msg)

    def open_review(self) -> None:
        if not self._pm.has_project or not self._pm.state.results:
            QMessageBox.information(self, "Bilgi", "Gösterilecek sonuç yok. Önce okuma yapın.")
            return
        self._refresh_results_table()
        self._show_results_view()

    def open_stats(self) -> None:
        if not self._pm.has_project or not self._pm.state.results:
            QMessageBox.information(self, "Bilgi", "İstatistik için önce sonuç üretin.")
            return
        tpl = self._pm.load_template()
        variables = tpl.all_variable_names() if tpl else []
        StatsDialog(self._pm.state.results, variables, self).exec()

    def open_user_guide(self) -> None:
        UserGuideDialog(self).exec()

    def open_settings(self) -> None:
        if not self._pm.has_project:
            QMessageBox.warning(self, "Uyarı", "Önce bir proje açın.")
            return
        dlg = SettingsDialog(
            self._settings,
            self._pm.state.reading_options,
            self._pm.state.omr_threshold,
            self,
        )
        if dlg.exec() != QDialog.Accepted:
            return
        self._pm.set_threshold(dlg.omr_threshold())
        if self._pm.state:
            self._pm.state.reading_options.update(dlg.reading_options())
        self._settings.setValue("omr_threshold", dlg.omr_threshold())
        self._pm.save()

    def set_page_count(self) -> None:
        if not self._pm.has_project:
            return
        n, ok = QInputDialog.getInt(self, "Sayfa sayısı", "Anket kaç sayfa?", self._pm.state.page_count, 1, 20)
        if ok:
            self._pm.set_page_count(n)
            QMessageBox.information(self, "Tamam", f"Sayfa sayısı {n} olarak ayarlandı.")

    def open_template_test_dialog(self) -> None:
        from app.ui.template_test_view import open_template_test_dialog

        open_template_test_dialog(self, self._pm)

    def open_page_match_dialog(self) -> None:
        if not self._pm.has_project or not self._pm.state.photos:
            QMessageBox.information(self, "Bilgi", "Önce fotoğraf yükleyin.")
            return
        if open_page_matcher(self._pm.state, self):
            self._pm.save()
            QMessageBox.information(self, "Tamam", "Eşleştirme kaydedildi.")

    def export_menu(self) -> None:
        self.export_xlsx()

    def export_xlsx(self) -> None:
        self._export_common("xlsx")

    def export_csv(self) -> None:
        self._export_common("csv")

    def _export_common(self, kind: str) -> None:
        if not self._pm.has_project or not self._pm.state.results:
            QMessageBox.warning(self, "Uyarı", "Dışa aktarılacak sonuç yok.")
            return
        tpl = self._pm.load_template()
        variables = tpl.all_variable_names() if tpl else []
        if kind == "xlsx":
            path, _ = QFileDialog.getSaveFileName(self, "Excel kaydet", "", "Excel (*.xlsx)")
            if not path:
                return
            out = Path(path)
            if out.suffix.lower() != ".xlsx":
                out = out.with_suffix(".xlsx")
            try:
                export_excel(self._pm.state.results, tpl, variables, out)
            except PermissionError:
                alt = suggest_export_path(out)
                QMessageBox.warning(
                    self,
                    "Dosya kilitli",
                    f"Excel dosyası yazılamadı (dosya açık olabilir).\nAlternatif: {alt}",
                )
                return
            except Exception as exc:
                QMessageBox.critical(self, "Hata", f"Dışa aktarma başarısız:\n{exc}")
                return
            self._pm.record_export("xlsx", str(out))
        else:
            path, _ = QFileDialog.getSaveFileName(self, "CSV kaydet", "", "CSV (*.csv)")
            if not path:
                return
            out = Path(path)
            if out.suffix.lower() != ".csv":
                out = out.with_suffix(".csv")
            try:
                export_csv(self._pm.state.results, variables, out)
            except PermissionError:
                QMessageBox.warning(
                    self,
                    "Dosya kilitli",
                    "CSV dosyası yazılamadı. Dosya başka bir programda açıksa kapatıp tekrar deneyin.",
                )
                return
            except Exception as exc:
                QMessageBox.critical(self, "Hata", f"Dışa aktarma başarısız:\n{exc}")
                return
            self._pm.record_export("csv", str(out))
        self._pm.save()
        QMessageBox.information(self, "Tamam", f"Dışa aktarma tamamlandı:\n{out}")

    def create_demo_project(self) -> None:
        """Küçük bir demo proje ve örnek şablon oluşturur."""
        from PIL import Image, ImageDraw

        name = "demo_ornek"
        root = self._pm.projects_root / name
        if root.exists():
            root = self._pm.projects_root / f"{name}_yeni"
        root.mkdir(parents=True, exist_ok=True)
        (root / "photos").mkdir(exist_ok=True)

        w, h = 900, 600
        img = Image.new("RGB", (w, h), "white")
        dr = ImageDraw.Draw(img)
        for row in range(3):
            y = 80 + row * 140
            dr.text((40, y - 40), f"Soru {row + 1}", fill="black")
            for opt in range(5):
                x = 80 + opt * 140
                dr.rectangle([x, y, x + 80, y + 80], outline="black", width=2)
                dr.text((x + 35, y + 30), str(opt + 1), fill="gray")
        blank = root / "blank_form.png"
        img.save(blank)

        questions = []
        for row in range(3):
            y = 80 + row * 140
            opts = []
            for opt in range(5):
                x = 80 + opt * 140
                opts.append({"value": opt + 1, "x": x, "y": y, "w": 80, "h": 80})
            questions.append(
                {
                    "question_id": row + 1,
                    "variable_name": f"S{row + 1}",
                    "type": "likert_5",
                    "orientation": "horizontal",
                    "option_shape": "square",
                    "options": opts,
                    "reverse_coded": False,
                    "dimension": "Genel",
                }
            )
        tpl_dict = {
            "template_name": "demo_likert",
            "page_count": 1,
            "pages": [
                {
                    "page_index": 1,
                    "page_name": "Sayfa 1",
                    "page_width": w,
                    "page_height": h,
                    "questions": questions,
                }
            ],
        }
        (root / "template.json").write_text(json.dumps(tpl_dict, ensure_ascii=False, indent=2), encoding="utf-8")

        proj = {
            "project_name": "Demo Örnek",
            "template_relative": "template.json",
            "blank_form_relative": blank.name,
            "blank_forms": {"1": blank.name},
            "page_count": 1,
            "photos": [],
            "results": [],
            "export_history": [],
            "omr_threshold": 0.18,
            "reading_options": {
                "auto_rotate": True,
                "auto_perspective": True,
                "blur_warn_below": 80.0,
                "min_confidence_review": 0.8,
                "empty_to_manual_review": True,
                "multi_to_manual_review": True,
            },
            "updated_at": "",
        }
        (root / "project.json").write_text(json.dumps(proj, ensure_ascii=False, indent=2), encoding="utf-8")

        QMessageBox.information(
            self,
            "Demo",
            f"Örnek proje oluşturuldu:\n{root}\n\n'Dosya > Proje Aç' ile bu klasörü açabilirsiniz.",
        )
