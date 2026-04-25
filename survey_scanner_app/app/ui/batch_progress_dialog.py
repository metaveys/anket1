"""Toplu okuma için ilerleme çubuğu — ana pencerede QProgressDialog kullanılabilir."""

from __future__ import annotations

from PySide6.QtWidgets import QProgressDialog


def create_omr_progress(parent, title: str, total: int) -> QProgressDialog:
    dlg = QProgressDialog(title, "İptal", 0, total, parent)
    dlg.setWindowTitle("Okuma")
    dlg.setMinimumDuration(0)
    dlg.setValue(0)
    return dlg
