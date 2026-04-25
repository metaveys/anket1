from __future__ import annotations

from dataclasses import dataclass
from typing import List

from app.models.survey_result import SurveyResult


@dataclass
class ParticipantRecord:
    """Dışa aktarımda tek satırda birleştirilen katılımcı özeti."""

    participant_id: int
    page_results: List[SurveyResult]

    def merged_file_names(self) -> str:
        return " | ".join(sorted({r.file_name for r in self.page_results}))
