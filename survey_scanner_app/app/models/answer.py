from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


def _sanitize_option_metric_row(m: Dict[str, Any]) -> Dict[str, Any]:
    """JSON / kayıt: debug ndarray ve benzeri tipleri at."""
    out: Dict[str, Any] = {}
    for k, v in m.items():
        if k.startswith("debug_") or k in ("debug_reference_sub", "debug_filled_aligned", "debug_difference_roi"):
            continue
        if hasattr(v, "shape") and hasattr(v, "dtype"):
            continue
        out[k] = v
    return out


class AnswerStatus(str, Enum):
    """Tek bir soru/cevap hücresinin okuma durumu."""

    OK = "ok"
    EMPTY = "empty"
    MULTI = "multi"
    SUSPICIOUS = "suspicious"


@dataclass
class CellReading:
    """Bir soru için okuma sonucu."""

    value: Optional[int]
    fill_ratios: List[float] = field(default_factory=list)
    status: AnswerStatus = AnswerStatus.EMPTY
    confidence_score: float = 0.0
    manually_edited: bool = False
    stroke_densities: List[float] = field(default_factory=list)
    option_mark_metrics: List[Dict[str, Any]] = field(default_factory=list)
    question_decision: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "value": self.value,
            "fill_ratios": self.fill_ratios,
            "status": self.status.value,
            "confidence_score": self.confidence_score,
            "manually_edited": self.manually_edited,
            "stroke_densities": self.stroke_densities,
        }
        if self.option_mark_metrics:
            d["option_mark_metrics"] = [_sanitize_option_metric_row(mm) for mm in self.option_mark_metrics]
        if self.question_decision is not None:
            d["question_decision"] = dict(self.question_decision)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CellReading":
        return cls(
            value=d.get("value"),
            fill_ratios=list(d.get("fill_ratios", [])),
            status=AnswerStatus(str(d.get("status", AnswerStatus.EMPTY.value))),
            confidence_score=float(d.get("confidence_score", 0.0)),
            manually_edited=bool(d.get("manually_edited", False)),
            stroke_densities=list(d.get("stroke_densities", [])),
            option_mark_metrics=list(d.get("option_mark_metrics", [])),
            question_decision=d.get("question_decision"),
        )
