from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class ImageQualityResult:
    blur_score: float
    brightness: float
    contrast: float
    min_dimension: int
    warnings: list[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "blur_score": self.blur_score,
            "brightness": self.brightness,
            "contrast": self.contrast,
            "min_dimension": self.min_dimension,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ImageQualityResult":
        return cls(
            blur_score=float(d.get("blur_score", 0.0)),
            brightness=float(d.get("brightness", 0.0)),
            contrast=float(d.get("contrast", 0.0)),
            min_dimension=int(d.get("min_dimension", 0)),
            warnings=list(d.get("warnings", [])),
        )
