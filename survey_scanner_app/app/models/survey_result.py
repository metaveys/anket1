from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from .answer import AnswerStatus, CellReading, _sanitize_option_metric_row


class FormReadingStatus(str, Enum):
    """Tek bir formun genel durumu."""

    OK = "ok"
    NEEDS_REVIEW = "needs_review"
    ERROR = "error"


@dataclass
class SurveyResult:
    participant_id: int
    file_name: str
    image_path: str
    readings: Dict[str, CellReading] = field(default_factory=dict)
    form_status: FormReadingStatus = FormReadingStatus.OK
    page_index: int = 1
    image_quality: Dict[str, Any] = field(default_factory=dict)
    average_confidence: float = 1.0
    duplicate_warning: bool = False
    confidence_review_threshold: float = 0.8

    def get_value(self, variable_name: str) -> Optional[int]:
        r = self.readings.get(variable_name)
        return r.value if r else None

    def set_manual_value(self, variable_name: str, value: Optional[int]) -> Optional[Dict[str, Any]]:
        """Elle düzeltme sonrası öğrenme için önceki okuma anı dönebilir."""
        prev = self.readings.get(variable_name)
        snapshot: Optional[Dict[str, Any]] = None
        if prev is not None and getattr(prev, "question_decision", None):
            snapshot = {
                "participant_id": self.participant_id,
                "file_name": self.file_name,
                "page_index": self.page_index,
                "variable_name": variable_name,
                "previous_value": prev.value,
                "new_value": value,
                "question_decision": dict(prev.question_decision),
                "option_mark_metrics": [_sanitize_option_metric_row(m) for m in prev.option_mark_metrics],
            }
        if variable_name not in self.readings:
            st = AnswerStatus.EMPTY if value is None else AnswerStatus.OK
            self.readings[variable_name] = CellReading(
                value=value,
                fill_ratios=[],
                status=st,
                manually_edited=True,
            )
        else:
            self.readings[variable_name].value = value
            self.readings[variable_name].status = AnswerStatus.EMPTY if value is None else AnswerStatus.OK
            self.readings[variable_name].manually_edited = True
        self._recompute_form_status()
        return snapshot

    def _recompute_form_status(self) -> None:
        any_bad = any(
            r.status in (AnswerStatus.MULTI, AnswerStatus.SUSPICIOUS, AnswerStatus.EMPTY)
            for r in self.readings.values()
        )
        low_conf = (
            self.average_confidence > 0
            and self.average_confidence < self.confidence_review_threshold
        )
        self.form_status = (
            FormReadingStatus.NEEDS_REVIEW if (any_bad or low_conf) else FormReadingStatus.OK
        )

    def to_serializable(self) -> Dict[str, Any]:
        return {
            "participant_id": self.participant_id,
            "file_name": self.file_name,
            "image_path": self.image_path,
            "form_status": self.form_status.value,
            "page_index": self.page_index,
            "image_quality": dict(self.image_quality),
            "average_confidence": self.average_confidence,
            "duplicate_warning": self.duplicate_warning,
            "confidence_review_threshold": self.confidence_review_threshold,
            "readings": {k: v.to_dict() for k, v in self.readings.items()},
        }

    @classmethod
    def from_serializable(cls, d: Dict[str, Any]) -> "SurveyResult":
        readings: Dict[str, CellReading] = {}
        for k, v in d.get("readings", {}).items():
            if isinstance(v, dict) and "status" in v:
                readings[k] = CellReading.from_dict(v)
            else:
                readings[k] = CellReading(
                    value=v.get("value"),
                    fill_ratios=list(v.get("fill_ratios", [])),
                    status=AnswerStatus(v.get("status", AnswerStatus.EMPTY.value)),
                )
        obj = cls(
            participant_id=int(d["participant_id"]),
            file_name=str(d["file_name"]),
            image_path=str(d["image_path"]),
            readings=readings,
            form_status=FormReadingStatus(d.get("form_status", FormReadingStatus.OK.value)),
            page_index=int(d.get("page_index", 1)),
            image_quality=dict(d.get("image_quality", {})),
            average_confidence=float(d.get("average_confidence", 1.0)),
            duplicate_warning=bool(d.get("duplicate_warning", False)),
            confidence_review_threshold=float(d.get("confidence_review_threshold", 0.8)),
        )
        obj._recompute_form_status()
        return obj
