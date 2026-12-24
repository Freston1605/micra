"""Page 7 — `Errores` (False Positives / False Negatives / Misclassified).

Filterable list + preview. Internally the short codes FP/FN/MISCLS are still
used for the logic; the user is shown the full names.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
)

from polyx.core.detection_run import display_name
from polyx.core.i18n import _, lazy, ngettext
from polyx.core.platform import open_in_system
from polyx.core.quality.metrics import LABEL_FN, LABEL_FP, LABEL_MISCLS
from polyx.gui import theme as T

from ._base import DetectorPage


class ErrorsPage(DetectorPage):
    """Step 7 page: the boxes of a run that went wrong, filterable by type and model.

    Two combos narrow the table: the error type holds the short code (``FP``,
    ``FN``, ``MISCLS``) as item data while showing the full name, and the model
    combo holds the dense model index. The table lists one row per offending
    box with its GT class, predicted class and confidence, and a double click
    opens that image's annotated crop through ``open_in_system``. Only images
    with ground truth contribute, because the other three categories are
    relative to a reference.
    """

    STEP_N = 7
    STEP_TITLE = lazy("Errors")
    STEP_DESCRIPTION = lazy(
        "List of problematic boxes (only with Ground Truth). False Positives: detection with no nearby GT. False Negatives: GT not detected. Misclassified: located correctly, wrong class."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)

        # ── Filters ──
        c1, l1 = self.card(_("Filters"), "buscar")
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(QLabel(_("Type:")))
        self.combo_type = QComboBox()
        # Displayed text (full name) + internal data (short code)
        self.combo_type.addItem(_("All"), "ALL")
        self.combo_type.addItem(str(LABEL_FP), "FP")
        self.combo_type.addItem(str(LABEL_FN), "FN")
        self.combo_type.addItem(str(LABEL_MISCLS), "MISCLS")
        self.combo_type.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.combo_type)

        row.addWidget(QLabel(_("Model:")))
        self.combo_model = QComboBox()
        self.combo_model.addItem(_("All"), -1)
        self.combo_model.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.combo_model)

        row.addStretch(1)
        self.lbl_count = QLabel(_("0 errors"))
        self.lbl_count.setStyleSheet(f"color: {T.INK3}; font-size: 9.5pt; border: none;")
        row.addWidget(self.lbl_count)
        l1.addLayout(row)
        self.body.addWidget(c1)

        # ── Error table ──
        c2, l2 = self.card(_("Boxes with errors"), "errores")
        # Counts without an identity are not an empty list: the folder kept how
        # many errors there were but not which box produced them.
        self.lbl_identity = QLabel("")
        self.lbl_identity.setWordWrap(True)
        self.lbl_identity.setStyleSheet(f"color: {T.INK3}; font-size: 9.5pt; border: none;")
        l2.addWidget(self.lbl_identity)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            [
                _("Model"),
                _("Image"),
                _("Type"),
                _("GT class"),
                _("Pred class"),
                _("Conf"),
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(280)
        self.table.cellDoubleClicked.connect(self._open_image)
        l2.addWidget(self.table)
        self.body.addWidget(c2)

        # Connect
        self.state.run_finished.connect(self._refresh_model_combo)
        self.state.run_aborted.connect(self._refresh_model_combo)
        self.state.run_failed.connect(self._refresh_model_combo)
        self.state.models_changed.connect(self._refresh_model_combo)
        self._refresh_model_combo()

    def _refresh_model_combo(self):
        """Offer the models whose errors the page can show.

        The source follows the run's lifecycle: a published run record decides
        which models ran and what they are called; a run that streamed results
        but never published one is labelled from its run-start snapshot; only
        before any run are the loaded slots offered. A Models-tab change
        afterwards therefore cannot invent an entry for a model that did not
        run. Entries from the run are keyed by their dense model index, which is
        also the key of the results they filter; entries from the pre-run slots
        keep the slot index.
        """
        state = self.state
        run = state.run_result
        if run is not None and run.models:
            entries = list(enumerate(run.models))
        elif state.model_snapshot:
            entries = list(enumerate(state.model_snapshot))
        else:
            entries = [
                (slot_idx, slot)
                for slot_idx, slot in enumerate(state.model_slots)
                if slot.path is not None
            ]
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self.combo_model.addItem(_("All"), -1)
        for index, model in entries:
            self.combo_model.addItem(display_name(model.alias, model.alias_generated, index), index)
        self.combo_model.setCurrentIndex(0)
        self.combo_model.blockSignals(False)
        self.refresh()

    def refresh(self):
        """Rebuilds the error table from the current filter values.

        Each row is taken from the match the run already computed instead of
        re-matching the boxes here: applying a different rule (box IoU on a run
        that matched masks, for instance) would list errors the run never
        counted. An image whose match carries no identity but records error counts
        cannot be listed, so the page counts it separately and explains the gap
        above the table, rather than showing an empty table for a run that did
        find errors.
        """
        state = self.state
        # currentData() returns the internal code (ALL/FP/FN/MISCLS), not the text
        type_code = self.combo_type.currentData()
        if type_code is None:
            type_code = "ALL"
        model_filter = self.combo_model.currentData()
        rows = []
        without_identity = 0

        for mi, rs in state.results.items():
            if model_filter is not None and model_filter != -1 and mi != model_filter:
                continue
            model = state.model_at(mi)
            label = display_name(model.alias, model.alias_generated, mi)
            alias = model.alias
            for r in rs:
                # The run's own decision: re-matching here would let the page
                # apply a rule the run did not use (box IoU on a mask-matched
                # run) and show errors that were never counted.
                m = r.match
                if not r.has_gt:
                    continue
                if m is None or not m.has_identity:
                    # The counters survive without the pairs; listing nothing
                    # would read as "no errors" for an image that had some.
                    if r.tp or r.fp or r.fn or r.miscls:
                        without_identity += 1
                    continue
                # False Positives
                if type_code in ("ALL", "FP"):
                    for pi in m.fp_idx:
                        d = r.predictions[pi]
                        rows.append(
                            (
                                label,
                                alias,
                                r.image_path,
                                r.annotated_path,
                                "FP",
                                "—",
                                d.class_name,
                                f"{d.conf:.2f}",
                            )
                        )
                # False Negatives
                if type_code in ("ALL", "FN"):
                    for gi in m.fn_idx:
                        d = r.gt[gi]
                        rows.append(
                            (
                                label,
                                alias,
                                r.image_path,
                                r.annotated_path,
                                "FN",
                                d.class_name,
                                "—",
                                "—",
                            )
                        )
                # Misclassified
                if type_code in ("ALL", "MISCLS"):
                    for pi, gi in m.miscls_pairs:
                        rows.append(
                            (
                                label,
                                alias,
                                r.image_path,
                                r.annotated_path,
                                "MISCLS",
                                r.gt[gi].class_name,
                                r.predictions[pi].class_name,
                                f"{r.predictions[pi].conf:.2f}",
                            )
                        )

        self.lbl_count.setText(
            ngettext("%(count)d error", "%(count)d errors", len(rows)) % {"count": len(rows)}
        )
        self.lbl_identity.setText(
            ngettext(
                "%(count)d image has ground truth and error counts, but the folder does not record which box was paired with which, so its errors cannot be listed.",
                "%(count)d images have ground truth and error counts, but the folder does not record which box was paired with which, so their errors cannot be listed.",
                without_identity,
            )
            % {"count": without_identity}
            if without_identity
            else ""
        )
        self.table.setRowCount(len(rows))
        badge_colors = {"FP": T.WARN, "FN": T.ERR, "MISCLS": T.VIO}
        label_by_code = {"FP": LABEL_FP, "FN": LABEL_FN, "MISCLS": LABEL_MISCLS}
        from PySide6.QtGui import QBrush, QColor

        for i, (label, alias, p, annot_path, code, cgt, cpr, cf) in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(label))
            self.table.setItem(i, 1, QTableWidgetItem(p.name))
            it = QTableWidgetItem(str(label_by_code.get(code, code)))
            it.setTextAlignment(Qt.AlignCenter)
            it.setForeground(QBrush(QColor(badge_colors.get(code, T.INK))))
            self.table.setItem(i, 2, it)
            self.table.setItem(i, 3, QTableWidgetItem(cgt))
            self.table.setItem(i, 4, QTableWidgetItem(cpr))
            self.table.setItem(i, 5, QTableWidgetItem(cf))
            self.table.item(i, 0).setData(Qt.UserRole, alias)
            self.table.item(i, 1).setData(Qt.UserRole, str(p))
            self.table.item(i, 1).setData(Qt.UserRole + 1, str(annot_path) if annot_path else "")

    def _open_image(self, row: int, col: int):
        if row < 0 or self.state.run_dir is None:
            return
        alias = self.table.item(row, 0).data(Qt.UserRole)
        img = Path(self.table.item(row, 1).data(Qt.UserRole))
        annot_data = self.table.item(row, 1).data(Qt.UserRole + 1)
        annot = (
            Path(annot_data) if annot_data else self.state.run_dir / alias / f"{img.stem}_annot.png"
        )
        if annot.exists():
            open_in_system(str(annot))
