from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ReadConfidence:
    """Tek okuma birimi için güven özeti (0–1)."""

    fill_ratio: float
    stroke_density: float
    score: float
