"""Gelecek sürüm: 4 köşe tıklayarak perspektif kaynağı seçimi."""

from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6.QtWidgets import QMessageBox, QWidget


def prompt_manual_corners(parent: QWidget, image_path: str) -> Optional[List[Tuple[float, float]]]:
    """Şimdilik yer tutucu; tam etkileşimli seçici sonraki iterasyonda."""
    QMessageBox.information(
        parent,
        "Köşe seçimi",
        "Manuel köşe seçimi bu sürümde şablondaki reference_corners veya otomatik tespit ile yapılır.\n"
        "İleri sürümde fotoğraf üzerinde 4 tıklama eklenecek.",
    )
    return None
