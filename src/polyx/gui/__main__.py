"""Enables ``python -m polyx.gui``: runs the launcher.

This is the modern entry point of the GUI package. The historic entry
point ``python -m polyx.launcher`` keeps working through the Qt-free
shim ``polyx/launcher.py``.
"""

from polyx.gui.qt import require_qt


def main() -> None:
    """Runs the GUI launcher behind the ``python -m polyx.gui`` entry point.

    ``require_qt`` runs first so a machine without PySide6 gets its readable
    message instead of an import traceback, and the launcher itself is imported
    after that gate. The historic ``python -m polyx.launcher`` shim reaches the
    same function.
    """
    require_qt()
    # Imported lazily so the readable gate above fires before Qt modules load.
    from polyx.gui.launcher import main as _launcher_main

    _launcher_main()


if __name__ == "__main__":
    main()
