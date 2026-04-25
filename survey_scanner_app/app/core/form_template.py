from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.models.page_template import PageTemplate
from app.models.question import OptionBox, Question


def _migrate_legacy_template(data: Dict[str, Any]) -> Dict[str, Any]:
    """Eski tek sayfa JSON -> pages yapısı."""
    if "pages" in data and isinstance(data["pages"], list) and data["pages"]:
        return data
    page = {
        "page_index": 1,
        "page_name": "Sayfa 1",
        "page_width": int(data.get("page_width", 0)),
        "page_height": int(data.get("page_height", 0)),
        "questions": data.get("questions", []),
    }
    return {
        "template_name": data.get("template_name", "untitled"),
        "page_count": 1,
        "pages": [page],
    }


@dataclass
class FormTemplate:
    """Çok sayfalı şablon; JSON ile yüklenir/kaydedilir."""

    template_name: str
    pages: List[PageTemplate] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def page_width(self) -> int:
        return self.pages[0].page_width if self.pages else 0

    @property
    def page_height(self) -> int:
        return self.pages[0].page_height if self.pages else 0

    @property
    def questions(self) -> List[Question]:
        """Geriye dönük uyumluluk: tüm sayfalardaki sorular düz liste."""
        out: List[Question] = []
        for p in self.pages:
            out.extend(p.questions)
        return out

    def get_page(self, page_index: int) -> Optional[PageTemplate]:
        for p in self.pages:
            if p.page_index == page_index:
                return p
        return None

    def all_variable_names(self) -> List[str]:
        names: List[str] = []
        for p in self.pages:
            for q in p.questions:
                names.append(q.variable_name)
        return names

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not self.pages:
            errors.append("Şablonda tanımlı sayfa yok.")
        seen_vars: set[str] = set()
        for p in self.pages:
            if p.page_width <= 0 or p.page_height <= 0:
                errors.append(f"Sayfa {p.page_index}: genişlik/yükseklik geçersiz.")
            if not p.questions:
                errors.append(f"Sayfa {p.page_index}: soru yok.")
            for q in p.questions:
                if q.variable_name in seen_vars:
                    errors.append(f"Değişken adı tekrarlı: {q.variable_name}")
                seen_vars.add(q.variable_name)
                nt = q.normalized_type()
                if nt == "likert_5":
                    if len(q.options) != 5:
                        errors.append(
                            f"'{q.variable_name}': likert_5 için 5 kutu gerekir ({len(q.options)} var)."
                        )
                elif nt == "yes_no":
                    if len(q.options) != 2:
                        errors.append(f"'{q.variable_name}': yes_no için 2 kutu gerekir.")
                elif nt == "multiple_choice":
                    if len(q.options) < 2:
                        errors.append(f"'{q.variable_name}': multiple_choice için en az 2 seçenek gerekir.")
                elif nt in ("numeric_manual", "text_manual"):
                    pass
                else:
                    errors.append(f"'{q.variable_name}': bilinmeyen soru tipi: {q.type}")
                for o in q.options:
                    if o.w <= 0 or o.h <= 0:
                        errors.append(f"'{q.variable_name}' kutusu boyutu geçersiz (değer {o.value}).")
        return errors

    def to_dict(self) -> Dict[str, Any]:
        return {
            "template_name": self.template_name,
            "page_count": len(self.pages),
            "pages": [p.to_dict() for p in sorted(self.pages, key=lambda x: x.page_index)],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FormTemplate":
        raw = dict(d)
        raw = _migrate_legacy_template(raw)
        pages = [PageTemplate.from_dict(p) for p in raw.get("pages", [])]
        return cls(template_name=str(raw.get("template_name", "untitled")), pages=pages)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load_json(cls, path: Path) -> "FormTemplate":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


def likert_template_from_rects(
    template_name: str,
    page_width: int,
    page_height: int,
    question_rects: List[List[OptionBox]],
    page_index: int = 1,
    page_name: str = "Sayfa 1",
) -> FormTemplate:
    """Tek sayfa için değişken seçenek sayılı soru listesi üretir."""
    questions: List[Question] = []
    for i, opts in enumerate(question_rects, start=1):
        n_opts = len(opts)
        if n_opts == 2:
            q_type = "yes_no"
        elif n_opts == 5:
            q_type = "likert_5"
        else:
            q_type = "multiple_choice"
        questions.append(
            Question(
                question_id=i,
                variable_name=f"S{i}",
                type=q_type,
                options=sorted(opts, key=lambda o: o.value),
                reverse_coded=False,
                dimension="",
                orientation="horizontal",
                option_shape="square",
            )
        )
    page = PageTemplate(
        page_index=page_index,
        page_name=page_name,
        page_width=page_width,
        page_height=page_height,
        questions=questions,
        reference_corners=None,
    )
    return FormTemplate(template_name=template_name, pages=[page])


def merge_page_templates(template_name: str, pages: List[PageTemplate]) -> FormTemplate:
    """Birden fazla sayfa şablonunu birleştirir."""
    return FormTemplate(template_name=template_name, pages=list(pages))
