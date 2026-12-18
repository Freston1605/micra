"""Enables `python -m polyx.gui.detector`."""

import sys

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QApplication

from polyx.gui import marca

from .window import DetectorWindow


def main():
    """Shows the detector window inside a QApplication and runs the Qt event loop.

    The shared OpenGL context attribute is set before the application exists
    because the report export loads QtWebEngine, and the window identity is
    applied before the first ``show()`` because the taskbar button keeps the
    identity it had when it was created. An existing application instance is
    reused when one is present. Never returns: it exits with the event loop's
    code.
    """
    # QtWebEngine requirement (PDF export of the report): it must be set
    # before building the QApplication.
    QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication.instance() or QApplication(sys.argv)
    # Before the first show(): the taskbar button is created
    # with whatever identity exists at that moment.
    marca.identify(app, "detector")
    w = DetectorWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
