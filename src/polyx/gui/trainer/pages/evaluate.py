"""Validation of a .pt model over a YOLO dataset."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
)

from polyx.core.evaluation import _metrics_from_results
from polyx.core.i18n import _, lazy
from polyx.gui import iconos
from polyx.gui import theme as T
from polyx.gui.widgets import KPICard

from ._base import TrainerPage, keep_thread_alive


class _EvalWorker(QThread):
    log_line = Signal(str)
    metrics_ready = Signal(dict)
    failed = Signal(str)

    def __init__(self, weights: str, data_yaml: str, imgsz: int, device: str, parent=None):
        super().__init__(parent)
        self.weights = weights
        self.data_yaml = data_yaml
        self.imgsz = imgsz
        self.device = device

    def run(self):
        try:
            from ultralytics import YOLO

            self.log_line.emit(_("Loading %(weights)s") % {"weights": self.weights})
            m = YOLO(self.weights)
            self.log_line.emit(
                _("Validating %(dataset)s (imgsz=%(size)s)")
                % {"dataset": self.data_yaml, "size": self.imgsz}
            )
            res = m.val(data=self.data_yaml, imgsz=self.imgsz, device=self.device, verbose=True)
            names = getattr(res, "names", {}) or getattr(m, "names", {}) or {}
            self.metrics_ready.emit(_metrics_from_results(res, names))
        except Exception as e:  # noqa: BLE001
            import traceback

            self.failed.emit(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


class EvaluatePage(TrainerPage):
    """Shows the validation page: Ultralytics `val` on any `.pt` and a `data.yaml`.

    The dataset field starts with the YAML already loaded in the Trainer, so
    the common case is picking the weights and starting. The run happens in a
    worker thread; its log lines fill the log and the metrics it returns fill
    the KPI cards, with the mask cards staying empty when the validator reports
    no mask metrics. An unparseable imgsz field falls back to 640.
    """

    PAGE_ICON = "evaluar"
    PAGE_TITLE = lazy("Evaluate")
    PAGE_DESCRIPTION = lazy(
        "Validates any .pt model against a YOLO dataset (data.yaml). Useful for checking the quality of a best.pt on a test set other than the training one."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        self.worker: _EvalWorker | None = None

        c1, l1 = self.card(_("Configuration"), "ajustes")
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(QLabel(_("Model .pt:")))
        self.ed_w = QLineEdit()
        row1.addWidget(self.ed_w, 1)
        b1 = QPushButton("…")
        b1.setFixedWidth(36)
        b1.clicked.connect(self._browse_w)
        row1.addWidget(b1)
        l1.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(QLabel(_("data.yaml:")))
        self.ed_y = QLineEdit()
        if state.dataset.yaml_path:
            self.ed_y.setText(str(state.dataset.yaml_path))
        row2.addWidget(self.ed_y, 1)
        b2 = QPushButton("…")
        b2.setFixedWidth(36)
        b2.clicked.connect(self._browse_y)
        row2.addWidget(b2)
        l1.addLayout(row2)

        row3 = QHBoxLayout()
        row3.setSpacing(20)
        row3.addWidget(QLabel(_("imgsz:")))
        self.ed_imgsz = QLineEdit(str(state.params.imgsz))
        self.ed_imgsz.setMaximumWidth(80)
        row3.addWidget(self.ed_imgsz)
        row3.addWidget(QLabel(_("device:")))
        self.ed_dev = QLineEdit(state.params.device)
        self.ed_dev.setMaximumWidth(80)
        row3.addWidget(self.ed_dev)
        row3.addStretch(1)
        l1.addLayout(row3)

        btn = QPushButton(_("Start validation"))
        btn.setIcon(iconos.icon("ejecutar", 15, T.ON_ACCENT))
        btn.setStyleSheet(
            f"background: {T.ACCENT}; color: white; border: none; "
            f"border-radius: 6px; padding: 8px 16px; font-weight: 600;"
        )
        btn.setCursor(Qt.PointingHandCursor)
        btn.clicked.connect(self._run)
        l1.addWidget(btn, 0, Qt.AlignLeft)
        self.body.addWidget(c1)

        # Results
        c2, l2 = self.card(_("Ultralytics validation"), "resultados")
        g = QGridLayout()
        g.setSpacing(12)
        self.kpi_map50 = KPICard(_("Box mAP50"), T.ACCENT)
        self.kpi_map95 = KPICard(_("Box mAP50–95"), T.VIO)
        self.kpi_prec = KPICard(_("Box precision"), T.OK)
        self.kpi_rec = KPICard(_("Box recall"), T.WARN)
        self.kpi_mask_map50 = KPICard(_("Mask mAP50"), T.ACCENT)
        self.kpi_mask_map95 = KPICard(_("Mask mAP50–95"), T.VIO)
        g.addWidget(self.kpi_mask_map50, 1, 0)
        g.addWidget(self.kpi_mask_map95, 1, 1)
        g.addWidget(self.kpi_map50, 0, 0)
        g.addWidget(self.kpi_map95, 0, 1)
        g.addWidget(self.kpi_prec, 0, 2)
        g.addWidget(self.kpi_rec, 0, 3)
        l2.addLayout(g)
        self.body.addWidget(c2)

        c3, l3 = self.card(_("Log"), "registro")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet(
            f"background: #0d1117; color: #c9d1d9; font-family: Consolas, monospace; "
            f"font-size: 9.5pt; border: 1px solid {T.RULE}; border-radius: 6px;"
        )
        self.log.setMinimumHeight(220)
        l3.addWidget(self.log)
        self.body.addWidget(c3)

    def _browse_w(self):
        f, _unused = QFileDialog.getOpenFileName(self, _("Select .pt"), "", _("Weights (*.pt)"))
        if f:
            self.ed_w.setText(f)

    def _browse_y(self):
        f, _unused = QFileDialog.getOpenFileName(
            self, _("Select data.yaml"), "", _("YAML (*.yaml *.yml)")
        )
        if f:
            self.ed_y.setText(f)

    def _run(self):
        w = self.ed_w.text().strip()
        y = self.ed_y.text().strip()
        if not w or not Path(w).exists():
            QMessageBox.warning(self, _("Model missing"), _("Select a valid .pt file."))
            return
        if not y or not Path(y).exists():
            QMessageBox.warning(self, _("Dataset missing"), _("Select a valid data.yaml."))
            return
        try:
            imgsz = int(self.ed_imgsz.text())
        except ValueError:
            imgsz = 640
        self.log.clear()
        self.worker = _EvalWorker(w, y, imgsz, self.ed_dev.text().strip() or "0")
        self.worker.log_line.connect(self.log.appendPlainText)
        self.worker.metrics_ready.connect(self._on_metrics)
        self.worker.failed.connect(self._on_worker_failed)
        keep_thread_alive(self.worker)

    def _on_worker_failed(self, message: str):
        QMessageBox.critical(self, _("Failed"), message)

    def _on_metrics(self, d: dict):
        for card, key in (
            (self.kpi_map50, "box_mAP50"),
            (self.kpi_map95, "box_mAP50-95"),
            (self.kpi_mask_map50, "mask_mAP50"),
            (self.kpi_mask_map95, "mask_mAP50-95"),
            (self.kpi_prec, "precision"),
            (self.kpi_rec, "recall"),
        ):
            value = d[key]
            card.set_value(f"{value:.3f}" if value is not None else None)
        self.log.appendPlainText(_("[OK] Validation completed."))
