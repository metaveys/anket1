from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.models.question import Question


@dataclass
class PageTemplate:
    """Tek anket sayfasının şablonu (sorular + boyutlar + isteğe bağlı hizalama köşeleri)."""

    page_index: int
    page_name: str
    page_width: int
    page_height: int
    questions: List[Question] = field(default_factory=list)
    # Şablonda TL, TR, BR, BL sırasıyla piksel köşeleri (perspektif hedefi)
    reference_corners: Optional[List[Dict[str, int]]] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "page_index": self.page_index,
            "page_name": self.page_name,
            "page_width": self.page_width,
            "page_height": self.page_height,
            "questions": [q.to_dict() for q in self.questions],
        }
        if self.reference_corners:
            d["reference_corners"] = list(self.reference_corners)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PageTemplate":
        corners = d.get("reference_corners")
        if corners:
            corners = [{"x": int(c["x"]), "y": int(c["y"])} for c in corners]
        return cls(
            page_index=int(d["page_index"]),
            page_name=str(d.get("page_name", f"Sayfa {d['page_index']}")),
            page_width=int(d["page_width"]),
            page_height=int(d["page_height"]),
            questions=[Question.from_dict(q) for q in d.get("questions", [])],
            reference_corners=corners,
        )
