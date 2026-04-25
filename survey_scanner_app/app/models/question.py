from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class OptionBox:
    value: int
    x: int
    y: int
    w: int
    h: int
    reference_roi_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"value": self.value, "x": self.x, "y": self.y, "w": self.w, "h": self.h}
        if self.reference_roi_path:
            d["reference_roi_path"] = self.reference_roi_path
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OptionBox":
        return cls(
            value=int(d["value"]),
            x=int(d["x"]),
            y=int(d["y"]),
            w=int(d["w"]),
            h=int(d["h"]),
            reference_roi_path=str(d.get("reference_roi_path", "")),
        )


@dataclass
class Question:
    question_id: int
    variable_name: str
    type: str  # likert_5, likert, multiple_choice, yes_no, numeric_manual, text_manual
    options: List[OptionBox]
    reverse_coded: bool = False
    dimension: str = ""
    orientation: str = "horizontal"  # horizontal, vertical, grid, custom
    option_shape: str = "square"  # square, circle, oval, text_line, custom_roi

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "variable_name": self.variable_name,
            "type": self.type,
            "options": [o.to_dict() for o in self.options],
            "reverse_coded": self.reverse_coded,
            "dimension": self.dimension or "",
            "orientation": self.orientation,
            "option_shape": self.option_shape,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Question":
        return cls(
            question_id=int(d["question_id"]),
            variable_name=str(d["variable_name"]),
            type=str(d.get("type", "likert_5")),
            options=[OptionBox.from_dict(o) for o in d["options"]],
            reverse_coded=bool(d.get("reverse_coded", False)),
            dimension=str(d.get("dimension", "")),
            orientation=str(d.get("orientation", "horizontal")),
            option_shape=str(d.get("option_shape", d.get("roi_kind", "square"))),
        )

    def normalized_type(self) -> str:
        t = self.type
        if t == "likert":
            return "likert_5"
        return t
