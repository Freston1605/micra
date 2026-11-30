"""Enables `python -m polyx.gui.trainer`."""

import sys

from PySide6.QtWidgets import QApplication

from polyx.gui import marca

from .window import TrainerWindow


def main():
    """Starts the Trainer window and runs the Qt event loop until it closes.

    An existing `QApplication` is reused when the process already has one, so
    the entry point is safe to call from a harness that created it first. The
    window identity is registered before the first `show()`: the taskbar button
    is created with whatever identity exists at that moment.
    """
    app = QApplication.instance() or QApplication(sys.argv)
    # Before the first show(): the taskbar button is created
    # with whatever identity exists at that moment.
    marca.identify(app, "entrenador")
    w = TrainerWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
