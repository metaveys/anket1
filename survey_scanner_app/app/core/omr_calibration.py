"""Örnek dolu formlardan okuma skorlarına göre eşik önerileri."""

from __future__ import annotations

import statistics
from typing import Any, Dict, List

from app.models.answer import CellReading


def suggest_thresholds_from_readings(readings_per_form: List[Dict[str, CellReading]]) -> Dict[str, float]:
    """
    Her form: variable_name -> CellReading.
    question_decision içindeki best_score / score_gap dağılımından öneri.
    """
    best_scores: List[float] = []
    gaps: List[float] = []
    for readings in readings_per_form:
        for cell in readings.values():
            qd = getattr(cell, "question_decision", None) or {}
            if not isinstance(qd, dict):
                continue
            bs = qd.get("best_score")
            sg = qd.get("score_gap")
            if isinstance(bs, (int, float)):
                best_scores.append(float(bs))
            if isinstance(sg, (int, float)):
                gaps.append(float(sg))
    out: Dict[str, float] = {}
    if best_scores:
        if len(best_scores) >= 4:
            p25 = float(statistics.quantiles(best_scores, n=4)[0])
        else:
            p25 = float(min(best_scores))
        out["minimum_answer_score"] = round(max(0.10, min(0.26, p25 * 0.85)), 3)
    if gaps:
        med = float(statistics.median(gaps))
        out["clear_gap_threshold"] = round(max(0.06, min(0.14, med * 0.85)), 3)
        out["multi_gap_threshold"] = round(max(0.03, min(0.08, med * 0.4)), 3)
    return out


def merge_suggestions_into_reading_options(
    reading_options: Dict[str, Any], suggestions: Dict[str, float]
) -> Dict[str, Any]:
    ro = dict(reading_options)
    if "minimum_answer_score" in suggestions:
        ro["minimum_answer_score"] = suggestions["minimum_answer_score"]
    if "clear_gap_threshold" in suggestions:
        ro["clear_gap_threshold"] = suggestions["clear_gap_threshold"]
    if "multi_gap_threshold" in suggestions:
        ro["multi_gap_threshold"] = suggestions["multi_gap_threshold"]
    return ro
