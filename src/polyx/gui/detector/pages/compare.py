"""Page 8 — Comparing models against each other (summary table + per-image)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
)

from polyx.core.detection_run import display_name
from polyx.core.detection_run.operating_point import Criterion, Score, criterion_label
from polyx.core.i18n import _, lazy
from polyx.core.quality.metrics import LABEL_FN, LABEL_FP, LABEL_TP

from ._base import DetectorPage

#: The summary table shows the run's own decision under one criterion, and its
#: F1 column says which: two different rules both labelled "F1" was the defect.
SCORE_CRITERION = Criterion.LOCALISATION


class ComparePage(DetectorPage):
    """Step 8 page: the models of a run side by side, as a summary and per image.

    The summary card gives one row per dense model index with its image and
    detection counts, the mean confidence and the TP/FP/FN triplet and F1 of the run's
    stored match under the localisation criterion, so the F1 column names the
    rule it applies instead of leaving two rules under one label. The second card is a matrix of image
    against model holding how many detections each model made on each image.
    Both tables are read-only and refresh on each of the signals that end a run.
    """

    STEP_N = 8
    STEP_TITLE = lazy("Compare")
    STEP_DESCRIPTION = lazy(
        "If you loaded more than one model, here is a summary table with every metric side by side and how many detections each one made per image."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)

        c1, l1 = self.card(_("Per-model summary"), "resultados")
        criterion = criterion_label(SCORE_CRITERION)
        self.tbl_summary = QTableWidget(0, 8)
        self.tbl_summary.setHorizontalHeaderLabels(
            [
                _("Model"),
                _("Images"),
                _("Detections"),
                _("Mean conf."),
                f"{LABEL_TP} ({criterion})",
                f"{LABEL_FP} ({criterion})",
                f"{LABEL_FN} ({criterion})",
                _("F1 (%(criterion)s)") % {"criterion": criterion},
            ]
        )
        self.tbl_summary.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl_summary.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_summary.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_summary.setAlternatingRowColors(True)
        self.tbl_summary.setMinimumHeight(180)
        l1.addWidget(self.tbl_summary)
        self.body.addWidget(c1)

        c2, l2 = self.card(_("Detections per image"), "imagenes")
        self.tbl_per_image = QTableWidget(0, 1)
        self.tbl_per_image.setMinimumHeight(280)
        self.tbl_per_image.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl_per_image.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_per_image.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_per_image.setAlternatingRowColors(True)
        l2.addWidget(self.tbl_per_image)
        self.body.addWidget(c2)

        self.state.run_finished.connect(self.refresh)
        self.state.run_aborted.connect(self.refresh)
        self.state.run_failed.connect(self.refresh)

    def refresh(self):
        """Reloads both tables from the results held in the state.

        Rows follow the dense model indices present in ``state.results``, and
        each model is labelled through ``state.model_at`` so a later Models-tab
        change cannot rename results already produced. The F1 cell shows a dash
        when none of that model's results carry ground truth, because a score
        without references would be a guess. An empty state leaves the summary
        without rows and the per-image table with its single image column.
        """
        state = self.state
        dense_indices = sorted(state.results)

        # Summary
        self.tbl_summary.setRowCount(len(dense_indices))
        for r, mi in enumerate(dense_indices):
            model = state.model_at(mi)
            rs = state.results.get(mi, [])
            n_img = len({x.image_path for x in rs})
            n_det = sum(len(x.predictions) for x in rs)
            confs = [p.conf for x in rs for p in x.predictions]
            measured = Score.from_decision(rs, SCORE_CRITERION, state.params.conf)
            cm = sum(confs) / len(confs) if confs else 0
            self.tbl_summary.setItem(
                r, 0, QTableWidgetItem(display_name(model.alias, model.alias_generated, mi))
            )
            for col, v in enumerate(
                [
                    n_img,
                    n_det,
                    f"{cm:.3f}",
                    measured.tp,
                    measured.fp,
                    measured.fn,
                    f"{measured.f1:.3f}" if any(x.has_gt for x in rs) else "—",
                ],
                start=1,
            ):
                it = QTableWidgetItem(str(v))
                it.setTextAlignment(Qt.AlignCenter)
                self.tbl_summary.setItem(r, col, it)

        # Per image: one column per dense model.
        if not dense_indices:
            self.tbl_per_image.setColumnCount(1)
            self.tbl_per_image.setRowCount(0)
            return
        image_set = sorted(
            {x.image_path for mi in dense_indices for x in state.results.get(mi, [])}
        )
        cols = [_("Image")]
        for mi in dense_indices:
            model = state.model_at(mi)
            cols.append(display_name(model.alias, model.alias_generated, mi))
        self.tbl_per_image.setColumnCount(len(cols))
        self.tbl_per_image.setHorizontalHeaderLabels(cols)
        self.tbl_per_image.setRowCount(len(image_set))

        # Index results by (model_idx, image_path) -> number of predictions
        idx_map = {}
        for mi in dense_indices:
            for r in state.results.get(mi, []):
                idx_map[(mi, r.image_path)] = len(r.predictions)
        for r, p in enumerate(image_set):
            self.tbl_per_image.setItem(r, 0, QTableWidgetItem(p.name))
            for c, mi in enumerate(dense_indices, start=1):
                it = QTableWidgetItem(str(idx_map.get((mi, p), 0)))
                it.setTextAlignment(Qt.AlignCenter)
                self.tbl_per_image.setItem(r, c, it)
