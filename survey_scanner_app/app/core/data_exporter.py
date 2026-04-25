from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

from app.core.form_template import FormTemplate
from app.core.multi_page_manager import group_results_by_participant
from app.models.answer import AnswerStatus
from app.models.survey_result import SurveyResult


def _aggregate_report(
    results: List[SurveyResult],
    variables: List[str],
) -> Dict[str, Any]:
    total = len(results)
    successful = sum(1 for r in results if all(v.status == AnswerStatus.OK for v in r.readings.values()))
    suspicious = 0
    empty = 0
    multi = 0
    duplicate_warn = sum(1 for r in results if r.duplicate_warning)
    for r in results:
        for var in variables:
            cell = r.readings.get(var)
            if not cell:
                continue
            if cell.status == AnswerStatus.SUSPICIOUS:
                suspicious += 1
            elif cell.status == AnswerStatus.EMPTY:
                empty += 1
            elif cell.status == AnswerStatus.MULTI:
                multi += 1
    return {
        "total_forms": total,
        "successful_forms": successful,
        "suspicious_answers": suspicious,
        "empty_answers": empty,
        "multi_marked_answers": multi,
        "duplicate_warning": duplicate_warn,
    }


def build_merged_dataset_rows(
    results: List[SurveyResult],
    variables: List[str],
) -> List[Dict[str, Any]]:
    """Çok sayfalı: aynı participant_id tek satırda birleştirilir."""
    groups = group_results_by_participant(results)
    rows: List[Dict[str, Any]] = []
    for pid in sorted(groups.keys()):
        lst = groups[pid]
        names = " | ".join(sorted({r.file_name for r in lst}))
        row: Dict[str, Any] = {
            "participant_id": pid,
            "file_name": names,
            "sayfa_sayisi": len(lst),
        }
        merged: Dict[str, Any] = {}
        for r in lst:
            for vk, cell in r.readings.items():
                merged[vk] = cell.value
        for v in variables:
            row[v] = merged.get(v)
        confs = [r.average_confidence for r in lst if r.average_confidence is not None]
        row["ortalama_guven_pct"] = round(100.0 * (sum(confs) / len(confs)), 1) if confs else None
        rows.append(row)
    return rows


def export_csv(results: List[SurveyResult], variables: List[str], path: Path) -> None:
    rows = build_merged_dataset_rows(results, variables)
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def export_excel(
    results: List[SurveyResult],
    template: Optional[FormTemplate],
    variables: List[str],
    path: Path,
) -> None:
    """Veri seti (birleşik), kod kitabı, raporlar ve detay sayfaları."""
    wb = Workbook()
    merged = build_merged_dataset_rows(results, variables)

    ws_data = wb.active
    ws_data.title = "Veri Seti"
    headers = ["participant_id", "file_name", "sayfa_sayisi", "ortalama_guven_pct"] + variables
    ws_data.append(headers)
    for cell in ws_data[1]:
        cell.font = Font(bold=True)
    for row in merged:
        ws_data.append([row.get(h) for h in headers])

    ws_code = wb.create_sheet("Kod Kitabı")
    ws_code.append(
        ["variable_name", "question_id", "sayfa", "type", "options", "orientation", "reverse_coded", "dimension"]
    )
    for c in ws_code[1]:
        c.font = Font(bold=True)
    if template:
        for p in sorted(template.pages, key=lambda x: x.page_index):
            for q in p.questions:
                opts = ",".join(str(o.value) for o in sorted(q.options, key=lambda x: x.value))
                ws_code.append(
                    [
                        q.variable_name,
                        q.question_id,
                        p.page_index,
                        q.type,
                        opts,
                        q.orientation,
                        q.reverse_coded,
                        q.dimension or "",
                    ]
                )
    else:
        for v in variables:
            ws_code.append([v, "", "", "", "", "", False, ""])

    ws_rep = wb.create_sheet("Okuma Raporu")
    rep = _aggregate_report(results, variables)
    for k, v in rep.items():
        ws_rep.append([k, v])

    ws_susp = wb.create_sheet("Şüpheli Cevaplar")
    ws_susp.append(["participant_id", "dosya", "sayfa", "degisken", "durum", "deger", "guven"])
    for c in ws_susp[1]:
        c.font = Font(bold=True)
    for r in results:
        for var, cell in r.readings.items():
            if cell.status in (AnswerStatus.SUSPICIOUS, AnswerStatus.MULTI):
                ws_susp.append(
                    [
                        r.participant_id,
                        r.file_name,
                        r.page_index,
                        var,
                        cell.status.value,
                        cell.value,
                        round(cell.confidence_score, 3),
                    ]
                )

    ws_man = wb.create_sheet("Manuel Düzeltmeler")
    ws_man.append(["participant_id", "dosya", "sayfa", "degisken", "yeni_deger"])
    for c in ws_man[1]:
        c.font = Font(bold=True)
    for r in results:
        for var, cell in r.readings.items():
            if cell.manually_edited:
                ws_man.append([r.participant_id, r.file_name, r.page_index, var, cell.value])

    ws_q = wb.create_sheet("Fotoğraf Kalite Raporu")
    ws_q.append(["participant_id", "dosya", "sayfa", "blur", "parlaklik", "kontrast", "uyarilar"])
    for c in ws_q[1]:
        c.font = Font(bold=True)
    for r in results:
        iq = r.image_quality
        warns = "; ".join(iq.get("warnings", [])) if isinstance(iq.get("warnings"), list) else ""
        ws_q.append(
            [
                r.participant_id,
                r.file_name,
                r.page_index,
                iq.get("blur_score", ""),
                iq.get("brightness", ""),
                iq.get("contrast", ""),
                warns,
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def compute_variable_stats(
    results: List[SurveyResult],
    variable: str,
) -> Tuple[Dict[int, int], Optional[float], Optional[float], int]:
    """Frekans (1..5), ortalama, std, boş sayısı — düz sonuç listesi üzerinden."""
    values: List[int] = []
    empty = 0
    for r in results:
        cell = r.readings.get(variable)
        if not cell or cell.value is None:
            empty += 1
        else:
            values.append(int(cell.value))
    freq = Counter(values)
    freq_dict = {k: freq.get(k, 0) for k in range(1, 6)}
    if values:
        s = pd.Series(values, dtype="float")
        return freq_dict, float(s.mean()), float(s.std(ddof=0)), empty
    return freq_dict, None, None, empty


def suggest_export_path(path: Path) -> Path:
    """Dosya kilitliyse alternatif ad öner."""
    stem = path.stem
    suf = path.suffix
    parent = path.parent
    for i in range(1, 20):
        alt = parent / f"{stem}_kopya{i}{suf}"
        if not alt.exists():
            return alt
    return parent / f"{stem}_yeni{suf}"
