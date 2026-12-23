# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""GUI application entry point."""

import sys

from PySide6.QtWidgets import QApplication

from pysimplemask.gui.control.main_window import SimpleMaskGUI
from pysimplemask.gui.view.theme import apply_theme


def main_gui(path=None):
    app = QApplication(sys.argv)
    app.setApplicationName("pySimpleMask")
    apply_theme(app)    # the same look on every platform (the window would do it too)
    window = SimpleMaskGUI(path)  # noqa: F841 (kept alive by the event loop)
    app.exec()


if __name__ == "__main__":
    main_gui()
