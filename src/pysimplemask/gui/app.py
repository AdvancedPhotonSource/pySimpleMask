# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""GUI application entry point."""

import sys

from PySide6.QtWidgets import QApplication

from pysimplemask.gui.control.main_window import SimpleMaskGUI
from pysimplemask.gui.view.theme import apply_theme


def main_gui(path=None, agent=True, agent_indicator=True):
    """Run the desktop app. With ``agent`` the window takes the commands of an
    LLM client (``pysimplemask mcp``), unless its saved settings say not to.
    Without ``agent_indicator`` the top bar does not show the agent's state:
    for a build that has no agent control at all (the packaged apps)."""
    app = QApplication(sys.argv)
    app.setApplicationName("pySimpleMask")
    apply_theme(app)    # the same look on every platform (the window would do it too)
    window = SimpleMaskGUI(path)
    if not agent_indicator:
        window.btn_agent.hide()
    if agent and window.agent_control:
        window.start_agent_server()
    app.exec()


if __name__ == "__main__":
    main_gui()
