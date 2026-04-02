"""Entry point for 2D Grid Flow Desktop."""

from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication

from grid_flow.window import GridDesktopWindow


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    app = QApplication(sys.argv)
    window = GridDesktopWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
