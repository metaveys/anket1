from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    app_main = Path(__file__).resolve().parent / "survey_scanner_app" / "main.py"
    runpy.run_path(str(app_main), run_name="__main__")


if __name__ == "__main__":
    main()
