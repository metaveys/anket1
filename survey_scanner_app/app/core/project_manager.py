from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.duplicate_detector import file_content_hash
from app.core.form_template import FormTemplate
from app.core.multi_page_manager import parse_participant_and_page
from app.models.survey_result import SurveyResult


PROJECT_FILE = "project.json"
TEMPLATE_FILE = "template.json"
PHOTOS_DIR = "photos"


def _default_reading_options() -> Dict[str, Any]:
    return {
        "auto_rotate": True,
        "auto_perspective": True,
        "blur_warn_below": 80.0,
        "min_confidence_review": 0.8,
        "empty_to_manual_review": True,
        "multi_to_manual_review": True,
        "mark_sensitivity": 50,
        "inner_margin_ratio": 0.25,
        "min_inner_margin": 4,
        "inner_margin_normal": 0.25,
        "inner_margin_small": 0.10,
        "small_roi_px": 30,
        "center_dark_threshold": 0.012,
        "center_non_white_threshold": 0.02,
        "center_edge_threshold": 0.008,
        "center_stroke_threshold": 0.006,
        "border_dark_threshold": 0.05,
        "border_only_center_threshold": 0.015,
        "core_region_ratio": 0.22,
        "core_dark_threshold": 0.006,
        "core_non_white_threshold": 0.02,
        "core_edge_threshold": 0.006,
        "core_stroke_threshold": 0.005,
        "thr_dark": 0.012,
        "thr_non_white": 0.02,
        "thr_edge": 0.008,
        "thr_laplacian": 20.0,
        "thr_stroke": 0.006,
        "thr_center": 0.04,
        "min_mark_confidence": 0.12,
        "minimum_confidence": 0.12,
        "strong_confidence_floor": 0.22,
        "adaptive_block_size": 11,
        "subtract_inner_margin": 0.15,
        "diff_pixel_ratio_threshold": 0.015,
        "diff_contour_area_threshold": 8.0,
        "diff_stroke_density_threshold": 0.01,
        "subtraction_core_margin_ratio": 0.38,
        "subtraction_core_min_diff_ratio": 0.004,
        "subtraction_border_only_max_diff_ratio": 0.048,
        "roi_align_max_shift": 4,
        "minimum_answer_score": 0.04,
        "clear_gap_threshold": 0.06,
        "multi_gap_threshold": 0.02,
        "noise_std_threshold": 0.008,
        "score_w_template": 0.45,
        "score_w_inner": 0.30,
        "score_w_relative": 0.25,
    }


@dataclass
class PhotoEntry:
    relative_path: str
    participant_id: int
    page_index: int = 1
    content_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "relative_path": self.relative_path,
            "participant_id": self.participant_id,
            "page_index": self.page_index,
        }
        if self.content_hash:
            d["content_hash"] = self.content_hash
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PhotoEntry":
        return cls(
            relative_path=str(d["relative_path"]),
            participant_id=int(d["participant_id"]),
            page_index=int(d.get("page_index", 1)),
            content_hash=str(d.get("content_hash", "")),
        )


@dataclass
class ProjectState:
    project_name: str
    root_dir: Path
    template_relative: Optional[str] = None
    blank_form_relative: Optional[str] = None
    blank_forms: Dict[str, str] = field(default_factory=dict)
    page_count: int = 1
    photos: List[PhotoEntry] = field(default_factory=list)
    results: List[SurveyResult] = field(default_factory=list)
    export_history: List[Dict[str, Any]] = field(default_factory=list)
    omr_threshold: float = 0.18
    reading_options: Dict[str, Any] = field(default_factory=_default_reading_options)

    def template_path(self) -> Optional[Path]:
        if not self.template_relative:
            return None
        return self.root_dir / self.template_relative

    def blank_form_path_for_page(self, page_index: int = 1) -> Optional[Path]:
        key = str(page_index)
        rel = self.blank_forms.get(key) or self.blank_forms.get("1")
        if not rel and self.blank_form_relative:
            rel = self.blank_form_relative
        if not rel:
            return None
        return self.root_dir / rel

    def legacy_blank_form_path(self) -> Optional[Path]:
        return self.blank_form_path_for_page(1)


class ProjectManager:
    """Projeleri JSON ile /projects altında yönetir."""

    def __init__(self, projects_root: Path):
        self.projects_root = projects_root
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self.state: Optional[ProjectState] = None

    @property
    def has_project(self) -> bool:
        return self.state is not None

    def create_new(self, project_name: str) -> Path:
        safe = "".join(c if c.isalnum() or c in ("-", "_", " ") else "_" for c in project_name).strip()
        if not safe:
            safe = "proje"
        root = self.projects_root / safe
        n = 1
        while root.exists():
            root = self.projects_root / f"{safe}_{n}"
            n += 1
        root.mkdir(parents=True, exist_ok=True)
        (root / PHOTOS_DIR).mkdir(exist_ok=True)
        self.state = ProjectState(project_name=project_name, root_dir=root, reading_options=_default_reading_options())
        self.save()
        return root

    def load(self, root: Path) -> None:
        data = self._read_json(root / PROJECT_FILE)
        photos = [PhotoEntry.from_dict(p) for p in data.get("photos", [])]
        results = [SurveyResult.from_serializable(r) for r in data.get("results", [])]
        blank_forms = dict(data.get("blank_forms", {}))
        blank_rel = data.get("blank_form_relative")
        if blank_rel and not blank_forms:
            blank_forms["1"] = str(blank_rel)
        ro = dict(_default_reading_options())
        ro.update(data.get("reading_options", {}))
        self.state = ProjectState(
            project_name=str(data.get("project_name", root.name)),
            root_dir=root,
            template_relative=data.get("template_relative"),
            blank_form_relative=data.get("blank_form_relative"),
            blank_forms=blank_forms,
            page_count=int(data.get("page_count", max(1, len(blank_forms) or 1))),
            photos=photos,
            results=results,
            export_history=list(data.get("export_history", [])),
            omr_threshold=float(data.get("omr_threshold", 0.18)),
            reading_options=ro,
        )

    def save(self) -> None:
        if not self.state:
            return
        root = self.state.root_dir
        st = self.state
        payload = {
            "project_name": st.project_name,
            "template_relative": st.template_relative,
            "blank_form_relative": st.blank_form_relative,
            "blank_forms": dict(st.blank_forms),
            "page_count": st.page_count,
            "photos": [p.to_dict() for p in st.photos],
            "results": [r.to_serializable() for r in st.results],
            "export_history": st.export_history,
            "omr_threshold": st.omr_threshold,
            "reading_options": dict(st.reading_options),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._write_json(root / PROJECT_FILE, payload)

    def set_template_path(self, relative: str) -> None:
        if self.state:
            self.state.template_relative = relative
            self.save()

    def set_blank_form(self, relative: str, page_index: int = 1) -> None:
        if self.state:
            self.state.blank_forms[str(page_index)] = relative
            if page_index == 1:
                self.state.blank_form_relative = relative
            self.save()

    def set_page_count(self, n: int) -> None:
        if self.state and n >= 1:
            self.state.page_count = n
            self.save()

    def set_reading_option(self, key: str, value: Any) -> None:
        if self.state:
            self.state.reading_options[key] = value
            self.save()

    def set_threshold(self, value: float) -> None:
        if self.state:
            self.state.omr_threshold = value
            self.save()

    def add_photos(self, file_paths: List[Path]) -> List[str]:
        warnings: List[str] = []
        if not self.state:
            return ["Önce bir proje açın veya oluşturun."]
        dest_dir = self.state.root_dir / PHOTOS_DIR
        dest_dir.mkdir(exist_ok=True)
        allowed = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        known_hashes = {p.content_hash for p in self.state.photos if p.content_hash}
        next_pid = max((p.participant_id for p in self.state.photos), default=0) + 1

        for src in file_paths:
            suf = src.suffix.lower()
            if suf not in allowed:
                warnings.append(f"Desteklenmeyen dosya tipi: {src.name}")
                continue
            if not src.is_file():
                warnings.append(f"Dosya bulunamadı: {src}")
                continue
            try:
                chash = file_content_hash(src)
            except OSError as exc:
                warnings.append(f"Hash hesaplanamadı ({src.name}): {exc}")
                continue
            if chash in known_hashes:
                warnings.append(
                    f"Aynı içerikli görsel daha önce eklendi: {src.name} (yine de eklenebilir; dikkat)."
                )
            known_hashes.add(chash)

            pid_guess, page_guess = parse_participant_and_page(src.name)
            pid = int(pid_guess) if pid_guess is not None else next_pid
            if pid_guess is None:
                next_pid += 1
            page_idx = int(page_guess) if page_guess is not None else 1

            unique = src.name
            dst = dest_dir / unique
            if dst.exists():
                stem, ext = src.stem, src.suffix
                k = 1
                while (dest_dir / f"{stem}_{k}{ext}").exists():
                    k += 1
                unique = f"{stem}_{k}{ext}"
                dst = dest_dir / unique
            shutil.copy2(src, dst)
            rel = f"{PHOTOS_DIR}/{unique}"
            self.state.photos.append(
                PhotoEntry(relative_path=rel, participant_id=pid, page_index=page_idx, content_hash=chash)
            )
        self.save()
        return warnings

    def load_template(self) -> Optional[FormTemplate]:
        if not self.state:
            return None
        tp = self.state.template_path()
        if not tp or not tp.is_file():
            return None
        return FormTemplate.load_json(tp)

    def save_template(self, template: FormTemplate) -> None:
        if not self.state:
            return
        path = self.state.root_dir / TEMPLATE_FILE
        template.save_json(path)
        self.state.template_relative = TEMPLATE_FILE
        if template.page_count:
            self.state.page_count = template.page_count
        self.save()

    def replace_results(self, results: List[SurveyResult]) -> None:
        if self.state:
            self.state.results = results
            self.save()

    def record_export(self, kind: str, path: str) -> None:
        if not self.state:
            return
        self.state.export_history.append(
            {
                "kind": kind,
                "path": path,
                "at": datetime.now(timezone.utc).isoformat(),
            }
        )
        self.save()

    @staticmethod
    def _read_json(path: Path) -> Dict[str, Any]:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _write_json(path: Path, data: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
