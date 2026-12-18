"""Page 1 — `Modelos`. Up to 3 .pt slots + quick load."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from polyx.core.detection_run import generated_alias, sanitize_alias
from polyx.core.i18n import _, lazy
from polyx.core.paths import DEFAULT_MODEL
from polyx.gui import iconos
from polyx.gui import theme as T

from ._base import DetectorPage


class _ModelSlotCard(QFrame):
    def __init__(self, idx: int, on_path_changed):
        super().__init__()
        self.idx = idx
        self._on_change = on_path_changed
        self.setAcceptDrops(True)
        self.setStyleSheet(
            f"QFrame {{ background: {T.BG}; border: 1px solid {T.RULE}; border-radius: 8px; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 16)
        lay.setSpacing(12)

        # Model header
        head = QHBoxLayout()
        head.setSpacing(8)
        head_icon = QLabel()
        head_icon.setPixmap(iconos.pixmap("modelo", 17, T.INK2, 1.85))
        head_icon.setStyleSheet("font-size: 14pt; border: none;")
        head_title = QLabel(_("Model %(n)s") % {"n": idx + 1})
        head_title.setStyleSheet(
            f"color: {T.INK}; font-size: 12.5pt; font-weight: 600; border: none;"
        )
        head.addWidget(head_icon)
        head.addWidget(head_title)
        head.addStretch(1)
        # Loading indicator
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet(f"color: {T.INK3}; font-size: 9pt; border: none;")
        head.addWidget(self.lbl_status)
        lay.addLayout(head)

        # Alias
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        lbl1 = QLabel(_("Alias:"))
        lbl1.setStyleSheet(f"color: {T.INK2}; border: none; min-width: 40px;")
        self.ed_alias = QLineEdit(generated_alias(idx))
        self.ed_alias.setMaximumWidth(220)
        self.ed_alias.editingFinished.connect(self._emit_change)
        row1.addWidget(lbl1)
        row1.addWidget(self.ed_alias)
        row1.addStretch(1)
        lay.addLayout(row1)

        # Path .pt
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        lbl2 = QLabel(_(".pt:"))
        lbl2.setStyleSheet(f"color: {T.INK2}; border: none; min-width: 40px;")
        self.ed_path = QLineEdit("")
        self.ed_path.setPlaceholderText(_("Path to the trained model's .pt file…"))
        self.ed_path.editingFinished.connect(self._emit_change)
        btn_browse = QPushButton("...")
        btn_browse.setFixedWidth(36)
        btn_browse.clicked.connect(self._browse)
        btn_clear = QPushButton("✕")
        btn_clear.setFixedWidth(36)
        btn_clear.clicked.connect(self._clear)
        row2.addWidget(lbl2)
        row2.addWidget(self.ed_path, 1)
        row2.addWidget(btn_browse)
        row2.addWidget(btn_clear)
        lay.addLayout(row2)

    def _browse(self):
        f, _unused = QFileDialog.getOpenFileName(
            self,
            _("Select a YOLO model (.pt)"),
            "",
            _("PyTorch weights (*.pt);;All files (*.*)"),
        )
        if f:
            self.ed_path.setText(f)
            self._emit_change()

    # ── Drag & Drop ──────────────────────────────────────────
    def dragEnterEvent(self, ev: QDragEnterEvent):
        if ev.mimeData().hasUrls():
            urls = ev.mimeData().urls()
            if any(u.toLocalFile().lower().endswith(".pt") for u in urls):
                ev.acceptProposedAction()
                self.setStyleSheet(
                    f"QFrame {{ background: #ddf4ff; border: 2px solid {T.ACCENT}; "
                    f"border-radius: 8px; }}"
                )
                return
        ev.ignore()

    def dragLeaveEvent(self, ev):
        self.setStyleSheet(
            f"QFrame {{ background: {T.BG}; border: 1px solid {T.RULE}; border-radius: 8px; }}"
        )

    def dropEvent(self, ev: QDropEvent):
        self.setStyleSheet(
            f"QFrame {{ background: {T.BG}; border: 1px solid {T.RULE}; border-radius: 8px; }}"
        )
        for url in ev.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith(".pt"):
                self.ed_path.setText(path)
                self._emit_change()
                break
        ev.acceptProposedAction()

    def _clear(self):
        self.ed_path.setText("")
        self._emit_change()

    def _emit_change(self):
        self._on_change(self.idx, self.ed_alias.text().strip(), self.ed_path.text().strip())

    def set_loaded_status(self, text: str, color: str):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {color}; font-size: 9pt; border: none;")

    def set_slot(self, slot) -> None:
        """Show a slot's persisted alias and path after a rebuild."""
        self.ed_alias.setText(slot.alias)
        self.ed_path.setText(str(slot.path) if slot.path else "")
        if slot.path is not None:
            self.set_loaded_status(_("✓ valid file"), T.OK)
        else:
            self.set_loaded_status("", T.INK3)


class ModelsPage(DetectorPage):
    """Step 1 page: three ``.pt`` slots, each with an alias and a weights path.

    Each card reports its alias and path when the field editing finishes or
    after a browse, drop or clear, and the page copies them into the matching
    ``ModelSlot``: the alias is sanitised, and an empty value or the generated
    placeholder keeps ``alias_generated`` set so the display can translate it. A
    path that does not exist or does not end in ``.pt`` is stored as empty and
    the card says so; a stored path is not loaded yet, the runner does that on
    the first run. Every change emits ``models_changed``. The quick-load card
    fills slot 1 with ``bestdetectormedium.pt`` from the per-user models
    directory when that file is present.
    """

    STEP_N = 1
    STEP_TITLE = lazy("Models")
    STEP_DESCRIPTION = lazy(
        "Load up to 3 trained .pt models for microplastics detection. If you load more than one, they are compared automatically in the final report."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)

        # 3 slots
        self.slot_cards: list[_ModelSlotCard] = []
        for i in range(3):
            c = _ModelSlotCard(i, self._on_slot_changed)
            self.body.addWidget(c)
            self.slot_cards.append(c)

        # Quick load
        qf, qfl = self.card(_("Quick load"), "rayo")
        info = QLabel(
            _("If you have the model trained by the author, use it as Model 1 in one click.")
        )
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {T.INK3}; font-size: 10pt; border: none;")
        qfl.addWidget(info)

        row = QHBoxLayout()
        row.setSpacing(8)
        btn_default = QPushButton(_("Use bestdetectormedium.pt"))
        btn_default.setStyleSheet(
            f"background: {T.ACCENT}; color: white; border: none; "
            f"border-radius: 6px; padding: 8px 16px; font-weight: 600;"
        )
        btn_default.setCursor(Qt.PointingHandCursor)
        btn_default.clicked.connect(self._load_default)
        row.addWidget(btn_default)

        self.lbl_default = QLabel("")
        self.lbl_default.setStyleSheet(f"color: {T.INK3}; font-size: 9pt; border: none;")
        row.addWidget(self.lbl_default)
        row.addStretch(1)
        qfl.addLayout(row)
        self.body.addWidget(qf)

        # Initial state
        if DEFAULT_MODEL.exists():
            self.lbl_default.setText(_("Found in %(name)s") % {"name": DEFAULT_MODEL.name})
        else:
            self.lbl_default.setText(_("Not found in the project root."))

        self.refresh()

    def refresh(self) -> None:
        """Re-read the slots from the state (used after a language change).

        The alias is a folder key: it never follows the language, so only the
        card's own labels are rebuilt. Writing the translated label here is what
        used to move the same weights to a different ``run/`` folder.
        """
        for i, card in enumerate(self.slot_cards):
            card.set_slot(self.state.model_slots[i])

    # ──────────────────────────────────────────
    def _on_slot_changed(self, idx: int, alias: str, path_str: str):
        slot = self.state.model_slots[idx]
        default_alias = generated_alias(idx)
        slot.alias = sanitize_alias(alias) or default_alias
        # Empty or the untouched placeholder still means "generated"; anything
        # else is a name the user chose and must be shown exactly as written.
        slot.alias_generated = not alias.strip() or slot.alias == default_alias
        self.slot_cards[idx].ed_alias.setText(slot.alias)
        if path_str:
            p = Path(path_str)
            if p.exists() and p.suffix.lower() == ".pt":
                slot.path = p
                slot.loaded = None  # it will be loaded lazily on run
                self.slot_cards[idx].set_loaded_status(_("✓ valid file"), T.OK)
            else:
                slot.path = None
                slot.loaded = None
                self.slot_cards[idx].set_loaded_status(_("✗ file not found"), T.ERR)
        else:
            slot.path = None
            slot.loaded = None
            self.slot_cards[idx].set_loaded_status("", T.INK3)
        self.state.models_changed.emit()

    def _load_default(self):
        if not DEFAULT_MODEL.exists():
            QMessageBox.warning(
                self,
                _("Not found"),
                _("Could not find %(model)s.\nCopy it to the project root and try again.")
                % {"model": DEFAULT_MODEL},
            )
            return
        # Load into slot 1
        card = self.slot_cards[0]
        card.ed_alias.setText(_("bestdetectormedium"))
        card.ed_path.setText(str(DEFAULT_MODEL))
        card._emit_change()
