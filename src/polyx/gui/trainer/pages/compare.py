"""Page 7 — `Comparar`. Table of all the previous runs with their metrics."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
)

from polyx.core.i18n import _, lazy
from polyx.core.paths import RUNS_TRAIN_DIR
from polyx.core.platform import open_in_system
from polyx.gui import iconos
from polyx.gui import theme as T

from ._base import TrainerPage


def _read_results_csv(run_dir: Path) -> dict | None:
    csv = run_dir / "results.csv"
    if not csv.exists():
        return None
    try:
        lines = csv.read_text(encoding="utf-8").splitlines()
        if len(lines) < 2:
            return None
        header = [c.strip() for c in lines[0].split(",")]
        last = [c.strip() for c in lines[-1].split(",")]
        d = dict(zip(header, last))  # noqa: B905

        # extract the ones we care about (tolerate v8/v11 names)
        def pick(*keys):
            for k in keys:
                if k in d:
                    try:
                        return float(d[k])
                    except ValueError:
                        pass
            return None

        return {
            "epochs": pick("epoch") or 0,
            "mAP50": pick("metrics/mAP50(B)", "metrics/mAP_0.5"),
            "mAP50-95": pick("metrics/mAP50-95(B)", "metrics/mAP_0.5:0.95"),
            "precision": pick("metrics/precision(B)", "metrics/precision"),
            "recall": pick("metrics/recall(B)", "metrics/recall"),
            "box_loss": pick("train/box_loss"),
        }
    except Exception:  # noqa: BLE001
        return None


class ComparePage(TrainerPage):
    """Lists every previous training run with the metrics of its last epoch.

    The table reads `results.csv` inside each folder of `runs_train/`, newest
    first, and tolerates both the v8 and the v11 column names. A run without a
    readable CSV still gets a row, with dashes instead of numbers, so a folder
    that failed early stays visible. Double-clicking a row opens that run's
    folder in the system file manager.
    """

    PAGE_ICON = "resultados"
    PAGE_TITLE = lazy("Compare runs")
    PAGE_DESCRIPTION = lazy(
        "A table of every previous training run in runs_train/. Useful for comparing configurations and picking the best model."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)

        c1, l1 = self.card(_("Available runs"), "dataset")
        row = QHBoxLayout()
        btn = QPushButton(_("Refresh list"))
        btn.setIcon(iconos.icon("recargar", 15, T.INK2))
        btn.clicked.connect(self.refresh)
        row.addWidget(btn)
        btn2 = QPushButton(_("Open the runs_train/ folder"))
        btn2.setIcon(iconos.icon("dataset", 15, T.INK2))
        btn2.clicked.connect(self._open_root)
        row.addWidget(btn2)
        row.addStretch(1)
        l1.addLayout(row)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            [
                _("Run"),
                _("Epochs"),
                "mAP@50",
                "mAP@50-95",
                _("Precision"),
                _("Recall"),
                _("Box loss"),
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(360)
        self.table.cellDoubleClicked.connect(self._open_run)
        l1.addWidget(self.table)
        self.body.addWidget(c1)

        self.refresh()

    def refresh(self):
        """Rebuilds the table from the run folders currently on disk.

        Folders are ordered by modification time, newest first, so the run that
        just finished appears at the top without any stored index. Metrics are
        read again on every call: a run still in progress shows the numbers of
        its last completed epoch.
        """
        root = RUNS_TRAIN_DIR
        if not root.exists():
            self.table.setRowCount(0)
            return
        runs = sorted(
            [d for d in root.iterdir() if d.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True
        )
        self.table.setRowCount(len(runs))
        for r, d in enumerate(runs):
            self.table.setItem(r, 0, QTableWidgetItem(d.name))
            metrics = _read_results_csv(d)
            if metrics:
                self.table.setItem(r, 1, QTableWidgetItem(f"{int(metrics.get('epochs') or 0)}"))
                for col, k in enumerate(
                    ["mAP50", "mAP50-95", "precision", "recall", "box_loss"], start=2
                ):
                    v = metrics.get(k)
                    self.table.setItem(
                        r, col, QTableWidgetItem(f"{v:.3f}" if v is not None else "—")
                    )
            else:
                for col in range(1, 7):
                    self.table.setItem(r, col, QTableWidgetItem("—"))
            self.table.item(r, 0).setData(Qt.UserRole, str(d))

    def _open_run(self, row: int, col: int):
        path = self.table.item(row, 0).data(Qt.UserRole)
        if path and Path(path).exists():
            open_in_system(path)

    def _open_root(self):
        root = RUNS_TRAIN_DIR
        root.mkdir(parents=True, exist_ok=True)
        open_in_system(str(root))
