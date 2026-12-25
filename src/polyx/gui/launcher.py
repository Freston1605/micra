"""Module 1 — Launcher (main menu). Reproduces Figure 1 of the manual.

Hero with kicker, 'Poly-X analytics' title, subtitle, 4 KPI chips,
and 4 large module cards (Detector, Trainer, Labeler, Viewer).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import (
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from polyx import __version__
from polyx.core.i18n import _
from polyx.core.paths import ROOT
from polyx.core.platform import open_in_system
from polyx.gui import i18n_qt, iconos, marca
from polyx.gui import theme as T
from polyx.gui.microscope_panel import MicroscopePanel
from polyx.gui.preferencias import PreferencesDialog
from polyx.gui.widgets import HLine, LogoBadge, reset_central_widget

# ──────────────────────────────────────────────────────────────────────
# Instrumented startup: the launcher leaves a JSONL trace in `app.jsonl`.
# The observability imports are lazy, inside the functions,
# so that a failure in them neither blocks nor delays the window launch.
# ──────────────────────────────────────────────────────────────────────


def _register_boot() -> None:
    """Emits ``bootstrap.finish`` with version, python and system onto app.jsonl.

    Never blocks the launch: if HOME is read-only or the log directory
    cannot be created, the launcher opens as usual anyway.
    Observability must never be worse than having none.
    """
    try:
        from polyx.core import observability
        from polyx.core.platform import name_system

        log = observability.logger_for("app")
        observability.event(
            log,
            "bootstrap.finish",
            version=__version__,
            python=sys.version.split()[0],
            system=name_system(),
        )
    except Exception:  # noqa: BLE001, S110
        pass


def _spawn_module(dotted: str) -> bool:
    """Spawns the module in a separate process; True if it started, False if not.

    Returns instead of raising: that way the window decides how to warn
    the user and the observability drag (module.launch /
    module.launch.error in app.jsonl) cannot turn into a crash of the
    interface.
    """
    try:
        import importlib.util

        spec = importlib.util.find_spec(dotted)
        if spec is None:
            return False
        env = dict(os.environ)
        # The PYTHONPATH bootstrap stays hand-derived ON PURPOSE: it exists to
        # make `import polyx` possible from a source checkout before the
        # package is importable — paths.ROOT cannot be asked yet (chicken
        # and egg). Under an installed launcher the directory simply does
        # not exist and the subprocess falls back to the installed package.
        src_dir = str(Path(__file__).resolve().parents[3] / "src")
        env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.Popen(  # noqa: S603
            [sys.executable, "-m", dotted],
            cwd=str(ROOT),
            env=env,
        )
    except Exception as e:  # noqa: BLE001
        try:
            from polyx.core import observability

            observability.event(
                observability.logger_for("app"),
                "module.launch.error",
                level=logging.WARNING,
                module=dotted,
                error=str(e),
            )
        except Exception:  # noqa: BLE001, S110
            pass
        return False
    try:
        from polyx.core import observability

        observability.event(observability.logger_for("app"), "module.launch", module=dotted)
    except Exception:  # noqa: BLE001, S110
        pass
    return True


# ──────────────────────────────────────────────────────────────────────
# Hero panel: a microscope field with a detection in progress
# ──────────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────────
# Top KPI chips (`3 / POLÍMEROS / PET·PP·LDPE`)
# ──────────────────────────────────────────────────────────────────────
class StatChip(QFrame):
    """Renders one hero figure as a chip: big value, capitalised label and footnote.

    The card keeps the ``BG`` surface and ``RULE`` border so the four chips read as
    one row, while only the big figure takes ``color``; the label is upper-cased and
    letter-spaced to sit above the footnote as a caption. ``sub`` wraps because the
    unit text grows when translated.
    """

    def __init__(self, big: str, label: str, sub: str, color: str):
        super().__init__()
        self.setStyleSheet(
            f"QFrame {{ background: {T.BG}; border: 1px solid {T.RULE}; border-radius: 8px; }}"
        )
        self.setMinimumHeight(96)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(2)

        l_big = QLabel(big)
        l_big.setStyleSheet(f"color: {color}; font-size: 26pt; font-weight: 700; border: none;")
        l_label = QLabel(label.upper())
        l_label.setStyleSheet(
            f"color: {T.INK2}; font-size: 8.5pt; font-weight: 700; "
            f"letter-spacing: 1.5px; border: none;"
        )
        l_sub = QLabel(sub)
        l_sub.setStyleSheet(f"color: {T.INK3}; font-size: 9pt; border: none;")
        l_sub.setWordWrap(True)

        lay.addWidget(l_big)
        lay.addWidget(l_label)
        lay.addWidget(l_sub)


# ──────────────────────────────────────────────────────────────────────
# Module card
# ──────────────────────────────────────────────────────────────────────
class ModuleCard(QFrame):
    """Card of a module: icon, title, description and open action.

    The whole card is the click area, not just the button. That is why
    it needs to say it is pressable — accent border and elevation on
    hover — and be reachable with the keyboard: without ``StrongFocus``
    the module grid was out of the Tab walk and existed only for the
    mouse.
    """

    def __init__(
        self,
        number: int,
        icon_name: str,
        title: str,
        description: str,
        accent: str,
        on_open,
        shortcut: str = "",
    ):
        super().__init__()
        self._on_open = on_open
        self._accent = accent
        self.setStyleSheet(self._qss(active_2=False))
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName(title)
        self.setMinimumHeight(170)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(8)

        top = QHBoxLayout()
        tag = QLabel(f"{_('MODULE')} 0{number}")
        tag.setStyleSheet(
            f"color: white; background: {accent}; padding: 3px 8px; "
            f"border-radius: 4px; font-size: 8.5pt; font-weight: 700; "
            f"letter-spacing: 1.2px; border: none;"
        )
        tag.setFixedHeight(20)
        tag.setAlignment(Qt.AlignCenter)
        top.addWidget(tag, 0, Qt.AlignLeft | Qt.AlignVCenter)
        top.addStretch(1)
        self._btn_open = QPushButton(_("Open  →"))
        self._btn_open.setCursor(Qt.PointingHandCursor)
        self._btn_open.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {accent}; "
            f"border: none; font-weight: 600; padding: 4px 0; }}"
            f"QPushButton:hover {{ color: {T.ACCENT_D_TX}; }}"
        )
        self._btn_open.clicked.connect(self._open)
        top.addWidget(self._btn_open)
        lay.addLayout(top)

        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(iconos.pixmap(icon_name, 30, accent, 1.85))
        icon_lbl.setStyleSheet("border: none;")
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(f"color: {T.INK}; font-size: 17pt; font-weight: 600; border: none;")
        title_row.addWidget(icon_lbl)
        title_row.addWidget(title_lbl)
        title_row.addStretch(1)
        lay.addLayout(title_row)

        desc = QLabel(description)
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {T.INK3}; font-size: 10pt; border: none;")
        lay.addWidget(desc)
        lay.addStretch(1)

        self.setCursor(Qt.PointingHandCursor)
        if shortcut:
            self.setToolTip(f"{title}  ·  {shortcut}")

    # ── Visual state ───────────────────────────────────────────
    def _qss(self, active_2: bool) -> str:
        edge = self._accent if active_2 else T.RULE
        background = T.on_background(self._accent, 0.05) if active_2 else T.BG
        return (
            f"ModuleCard {{ background: {background}; border: 1px solid {edge};"
            f" border-radius: 10px; }}"
        )

    def enterEvent(self, ev):
        """Switches the card to its hover look when the pointer enters it.

        The whole card is the click area, so the entire surface takes the accent
        border and the faint accent tint built by ``_qss(active_2=True)``; without
        it a clickable card gave no signal of being clickable.
        """
        # Without this, a whole clickable card gave no signal of being clickable.
        self.setStyleSheet(self._qss(active_2=True))
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        """Returns the card to the resting border and surface once the pointer leaves."""
        self.setStyleSheet(self._qss(active_2=False))
        super().leaveEvent(ev)

    def focusInEvent(self, ev):
        """Gives the card the same accent border as hover when it takes keyboard focus.

        ``StrongFocus`` puts the card in the Tab walk, and a focus ring on a frame
        with a custom stylesheet is invisible in some platforms, so the shared
        active look is what tells a keyboard user where they are.
        """
        self.setStyleSheet(self._qss(active_2=True))
        super().focusInEvent(ev)

    def focusOutEvent(self, ev):
        """Drops the card back to the resting look when keyboard focus moves away."""
        self.setStyleSheet(self._qss(active_2=False))
        super().focusOutEvent(ev)

    # ── Action ──────────────────────────────────────────────────
    def _open(self):
        """Opens the module and announces that it is opening.

        A module takes two or three seconds to appear, because its
        process imports torch before drawing anything. Without the
        signal, that silence reads as a click that did not land and
        people click again, so two windows end up open.
        """
        self._btn_open.setEnabled(False)
        self._btn_open.setText(_("Opening…"))
        QTimer.singleShot(3200, self._restore_button)
        self._on_open()

    def _restore_button(self):
        self._btn_open.setEnabled(True)
        self._btn_open.setText(_("Open  →"))

    def mousePressEvent(self, ev):
        """Opens the module on a left click anywhere over the card.

        Only the left button is intercepted: a right click or a middle click goes
        to the base class so the card does not behave differently under the
        platform's context-menu conventions.
        """
        if ev.button() == Qt.LeftButton:
            self._open()
        super().mousePressEvent(ev)

    def keyPressEvent(self, ev):
        """Opens the module on Return, Enter or Space and passes every other key on.

        The card is focusable, so a keyboard user should not have to Tab twice —
        once to the card and once to its button — to reach the same action.
        """
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self._open()
            return
        super().keyPressEvent(ev)


# ──────────────────────────────────────────────────────────────────────
# Main Launcher window
# ──────────────────────────────────────────────────────────────────────
class LauncherWindow(i18n_qt.RetranslateOnLanguageChange, QMainWindow):
    """Main menu: hero block, four module cards and the way into preferences.

    Every card opens its module as a separate process, so a Trainer importing
    torch never freezes this window. Colors and text are embedded in each
    widget's stylesheet at build time, which is why ``_build_ui`` can be called
    again on a theme or language change instead of repainting in place.
    """

    def __init__(self):
        super().__init__()
        i18n_qt.activate()
        marca.titular(self, "launcher")
        self.resize(1180, 820)

        self._build_ui()
        self._install_shortcuts()

    # ── Language ───────────────────────────────────────────────
    def retranslate(self) -> None:
        """Rebuild the window so every text is read from the new catalog."""
        if not i18n_qt.is_alive(self):
            return
        self._build_ui()
        marca.titular(self, "launcher")

    def _install_shortcuts(self) -> None:
        # Built once: a rebuild replaces the central widget, not the window,
        # so re-adding them on every language change would duplicate them.
        for tecla, action in (
            ("Alt+1", self.open_detector),
            ("Alt+2", self.open_trainer),
            ("Alt+3", self.open_labeler),
            ("Alt+4", self.open_viewer),
            ("Ctrl+,", self._open_preferences),
        ):
            shortcut = QShortcut(QKeySequence(tecla), self)
            shortcut.activated.connect(action)

    def _build_ui(self):
        """Builds the whole window with the active palette.

        Rebuilding it is the simple way to apply a theme hot: the colors
        live embedded in each widget's stylesheet, so there is no way to
        repaint them without recreating them. In a window with four
        cards it costs milliseconds and no flicker is seen.
        """
        self.setStyleSheet(T.GLOBAL_QSS + f"QMainWindow {{ background: {T.BG}; }}")

        central = reset_central_widget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Topbar ──
        topbar = QFrame()
        topbar.setStyleSheet(f"background: {T.BG}; border-bottom: 1px solid {T.RULE};")
        topbar.setFixedHeight(58)
        tb = QHBoxLayout(topbar)
        tb.setContentsMargins(24, 0, 24, 0)
        tb.setSpacing(12)
        tb.addWidget(LogoBadge("POLY-X", _("Microplastics analytics suite")))
        tb.addStretch(1)

        # Preferences. The language used to live here as a loose dropdown; now
        # it shares a dialog with the theme and motion, which are the same
        # decision —how the program looks and behaves— and not three
        # controls scattered across the bar.
        self.btn_prefs = QPushButton()
        self.btn_prefs.setIcon(iconos.icon("ajustes", 18, T.INK2, 2.0))
        self.btn_prefs.setIconSize(QSize(18, 18))
        self.btn_prefs.setText(_("Preferences"))
        self.btn_prefs.setCursor(Qt.PointingHandCursor)
        self.btn_prefs.setToolTip(_("Theme, language and motion"))
        self.btn_prefs.clicked.connect(self._open_preferences)
        tb.addWidget(self.btn_prefs)

        version_lbl = QLabel(f"v{__version__}")
        version_lbl.setStyleSheet(f"color: {T.INK3}; font-size: 9pt;")
        tb.addWidget(version_lbl)
        root.addWidget(topbar)

        # ── Central scroll ──
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; }")
        root.addWidget(scroll, 1)

        page = QWidget()
        scroll.setWidget(page)
        body = QVBoxLayout(page)
        body.setContentsMargins(48, 32, 48, 40)
        body.setSpacing(28)

        # ── Hero ──
        hero = QHBoxLayout()
        hero.setSpacing(36)

        left = QVBoxLayout()
        left.setSpacing(10)
        kicker = QLabel(_("● ANALYSIS PLATFORM"))
        kicker.setStyleSheet(
            f"color: {T.ACCENT_D_TX}; font-size: 9pt; font-weight: 700; "
            f"letter-spacing: 1.8px; border: none;"
        )
        left.addWidget(kicker)

        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        t1 = QLabel(_("MICRA"))
        t1.setStyleSheet(f"color: {T.INK}; font-size: 38pt; font-weight: 700; border: none;")
        t2 = QLabel(_("analytics"))
        t2.setStyleSheet(f"color: {T.ACCENT_TX}; font-size: 38pt; font-weight: 300; border: none;")
        title_row.addWidget(t1)
        title_row.addWidget(t2)
        title_row.addStretch(1)
        left.addLayout(title_row)

        subtitle = QLabel(_("Detection and classification platform for microplastics"))
        subtitle.setStyleSheet(f"color: {T.INK2}; font-size: 13pt; font-weight: 500; border: none;")
        left.addWidget(subtitle)

        descr = QLabel(
            _(
                "Automated detection of PET, PP and LDPE by Nile Red fluorescence (254 nm) and machine learning. Training, labeling, detection and reporting in a single workflow."
            )
        )
        descr.setWordWrap(True)
        descr.setStyleSheet(f"color: {T.INK3}; font-size: 10.5pt; border: none;")
        left.addWidget(descr)

        # Authorship credit (just below the descriptor)
        author = QLabel(
            _("Designed and developed by <b>Cristofher Ferrada</b> · PhD (c) in Chemistry, 2026")
        )
        author.setTextFormat(Qt.RichText)
        author.setStyleSheet(
            f"color: {T.ACCENT_D_TX}; font-size: 9.5pt; border: none; "
            f"background: {T.BG_SOFT}; padding: 6px 10px; border-radius: 4px;"
        )
        left.addWidget(author)
        left.addSpacing(4)

        # 4 chips
        chips = QHBoxLayout()
        chips.setSpacing(12)
        chips.addWidget(StatChip("3", _("Polymers"), "PET · PP · LDPE", T.ACCENT))
        chips.addWidget(StatChip("254", "nm", _("Nile Red fluorescence"), T.OK))
        chips.addWidget(StatChip("YOLO", "v8 / v11", "deep learning", T.VIO))
        chips.addWidget(StatChip("μm", _("measurement"), _("per-pixel calibration"), T.WARN))
        left.addLayout(chips)

        hero.addLayout(left, 3)
        hero.addWidget(MicroscopePanel(), 0, Qt.AlignTop)
        body.addLayout(hero)

        # ── `MÓDULOS` section ──
        mod_kicker = QLabel(_("MODULES"))
        mod_kicker.setStyleSheet(
            f"color: {T.INK2}; font-size: 9pt; font-weight: 700; "
            f"letter-spacing: 1.8px; border: none;"
        )
        body.addWidget(mod_kicker)

        grid = QGridLayout()
        grid.setSpacing(16)
        grid.addWidget(
            ModuleCard(
                1,
                "detector",
                _("Detector"),
                _(
                    "Analyzes images with a trained .pt model. Produces annotated output, a CSV of centroids and diameters, global metrics and an HTML detection report."
                ),
                T.ACCENT,
                self.open_detector,
                "Alt+1",
            ),
            0,
            0,
        )
        grid.addWidget(
            ModuleCard(
                2,
                "entrenador",
                _("Trainer"),
                _(
                    "Trains YOLO v8 / v11 models. Live curves, automatic quality recommendations and comparison against earlier runs."
                ),
                T.OK,
                self.open_trainer,
                "Alt+2",
            ),
            0,
            1,
        )
        grid.addWidget(
            ModuleCard(
                3,
                "etiquetador",
                _("Labeler"),
                _(
                    "Annotates images in YOLO format. Supports pre-annotation with an existing model plus keyboard shortcuts, saving ~80% of the manual time."
                ),
                T.WARN,
                self.open_labeler,
                "Alt+3",
            ),
            1,
            0,
        )
        grid.addWidget(
            ModuleCard(
                4,
                "visor",
                _("Viewer"),
                _(
                    "Inspects one image at a time with interactive μm/pixel calibration (line or circle) and precise per-particle measurement."
                ),
                T.VIO,
                self.open_viewer,
                "Alt+4",
            ),
            1,
            1,
        )
        body.addLayout(grid)

        # ── Footer ──
        body.addStretch(1)
        body.addWidget(HLine())
        foot = QHBoxLayout()
        st = QLabel(_("● Ready"))
        st.setStyleSheet(f"color: {T.OK_TX}; font-size: 9.5pt; font-weight: 600;")
        foot.addWidget(st)
        foot.addSpacing(20)
        copyr = QLabel(_("© Cristofher Ferrada · MICRA v%(version)s") % {"version": __version__})
        copyr.setStyleSheet(f"color: {T.INK3}; font-size: 9pt;")
        foot.addWidget(copyr)
        foot.addStretch(1)
        readme_btn = QPushButton(_("README"))
        readme_btn.setIcon(iconos.icon("texto", 15, T.INK2, 2.0))
        readme_btn.setCursor(Qt.PointingHandCursor)
        readme_btn.clicked.connect(self.open_readme)
        foot.addWidget(readme_btn)
        body.addLayout(foot)

    # ── Preferences ────────────────────────────────────────────
    def _open_preferences(self):
        dlg = PreferencesDialog(self)
        dlg.theme_changed.connect(lambda _unused: self._build_ui())
        dlg.exec()

    # ── Launchers ──────────────────────────────────────────────
    def open_detector(self):
        """Starts the Detector module, bound to ``Alt+1`` on the card and the shortcut.

        The failure path is the toast raised by ``_launch_module``: a missing module
        or a process that refuses to start leaves this window open with a message
        instead of an exception.
        """
        self._launch_module("polyx.gui.detector")

    def open_trainer(self):
        """Starts the Trainer module, also reachable with ``Alt+2``."""
        self._launch_module("polyx.gui.trainer")

    def open_labeler(self):
        """Starts the Labeler module, also reachable with ``Alt+3``."""
        self._launch_module("polyx.gui.labeler")

    def open_viewer(self):
        """Starts the Viewer module, also reachable with ``Alt+4``."""
        self._launch_module("polyx.gui.viewer")

    def _launch_module(self, dotted: str, fallback: str = ""):
        """Spawns the module in a separate process so the launcher does not block.

        Delegates to _spawn_module, which does not raise: False means
        the module does not exist or that its process failed to start,
        and here the user has to be warned.
        """
        if not _spawn_module(dotted):
            self._toast(fallback or _("Could not open the module %(module)s") % {"module": dotted})

    def open_readme(self):
        """Hands ``README.md`` at the project root to the system's default handler.

        A source checkout carries the file and an installed build may not, so a
        missing README reports itself in a message box instead of opening a file
        dialog on nothing.
        """
        readme = ROOT / "README.md"
        if readme.exists():
            open_in_system(str(readme))
        else:
            self._toast(_("README.md not found"))

    def _toast(self, msg: str):
        QMessageBox.information(self, _("MICRA"), msg)


def main():
    """Opens the launcher window and runs the Qt event loop until it closes.

    The identity is set before the first ``show()`` because the taskbar button is
    created with whatever identity exists at that moment, and the boot trace is
    written before the window so ``app.jsonl`` records a version even for a launch
    that fails later. ``_register_boot`` swallows its own errors on purpose.
    """
    app = QApplication.instance() or QApplication(sys.argv)
    # Before the first `show()`: the taskbar button is created
    # with whatever identity exists at that moment.
    marca.identify(app, "launcher")
    # Startup JSONL trace (`app.jsonl`); it never prevents the window from opening.
    _register_boot()
    w = LauncherWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
