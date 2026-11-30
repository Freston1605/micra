"""Entry point: python -m polyx.gui.viewer"""

import sys

from PySide6.QtWidgets import QApplication

from polyx.gui import marca

from .window import ViewerWindow


def main():
    """Starts the Viewer application.

    Reuses a running ``QApplication`` when there is one, gives the process its
    taskbar identity before any window exists — the button takes whatever
    identity is present when it is created — then shows the window and runs
    the Qt event loop to completion.
    """
    app = QApplication.instance() or QApplication(sys.argv)
    # Before the first show(): the taskbar button is created
    # with whatever identity exists at that moment.
    marca.identify(app, "visor")
    w = ViewerWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
