from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from PySide6.QtWidgets import QApplication

    from app.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Anket Optik Okuma")
    projects = root / "projects"
    win = MainWindow(projects)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
