"""Boş formdan cevap alanı referans PNG üretimi ve şablona bağlama."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.core.form_template import FormTemplate
from app.models.page_template import PageTemplate
from app.models.question import OptionBox, Question

REF_DIR = "template_refs"


def attach_reference_rois_to_template(
    project_root: Path,
    template: FormTemplate,
    page_index: int,
    blank_bgr: np.ndarray,
) -> FormTemplate:
    """
    Verilen sayfa için tüm seçenek kutularının boş form kırpımlarını PNG olarak yazar;
    `reference_roi_path` alanlarını günceller.
    """
    gray = cv2.cvtColor(blank_bgr, cv2.COLOR_BGR2GRAY) if len(blank_bgr.shape) == 3 else blank_bgr
    h_img, w_img = gray.shape[:2]
    page = template.get_page(page_index)
    if page is None:
        return template
    ref_dir = project_root / REF_DIR
    ref_dir.mkdir(parents=True, exist_ok=True)

    new_questions: list[Question] = []
    for q in page.questions:
        nt = q.normalized_type()
        if nt in ("numeric_manual", "text_manual"):
            new_questions.append(q)
            continue
        new_opts: list[OptionBox] = []
        for o in sorted(q.options, key=lambda x: x.value):
            x0, y0 = max(0, o.x), max(0, o.y)
            x1, y1 = min(w_img, x0 + o.w), min(h_img, y0 + o.h)
            crop = gray[y0:y1, x0:x1]
            rel = ""
            if crop.size > 0:
                fname = f"p{page_index}_{q.variable_name}_v{o.value}.png"
                rel = f"{REF_DIR}/{fname}"
                cv2.imwrite(str(project_root / rel), crop)
            new_opts.append(
                OptionBox(
                    value=o.value,
                    x=o.x,
                    y=o.y,
                    w=o.w,
                    h=o.h,
                    reference_roi_path=rel,
                )
            )
        new_questions.append(
            Question(
                question_id=q.question_id,
                variable_name=q.variable_name,
                type=q.type,
                options=new_opts,
                reverse_coded=q.reverse_coded,
                dimension=q.dimension,
                orientation=q.orientation,
                option_shape=q.option_shape,
            )
        )

    new_pages: list[PageTemplate] = []
    for p in template.pages:
        if p.page_index != page_index:
            new_pages.append(p)
        else:
            new_pages.append(
                PageTemplate(
                    page_index=p.page_index,
                    page_name=p.page_name,
                    page_width=p.page_width,
                    page_height=p.page_height,
                    questions=new_questions,
                    reference_corners=p.reference_corners,
                )
            )
    return FormTemplate(template_name=template.template_name, pages=new_pages)
