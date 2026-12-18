"""Page 8 — `Exportar`. Converts the model to ONNX, TensorRT, TFLite, CoreML."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
)

from polyx.core.i18n import N_, _, lazy
from polyx.gui import iconos
from polyx.gui import theme as T

from ._base import TrainerPage, keep_thread_alive

FORMATS = [
    ("ONNX", "onnx", N_("Most portable. For CPU or GPU via onnxruntime.")),
    ("TorchScript", "torchscript", N_("Native PyTorch model.")),
    ("TensorRT", "engine", N_("NVIDIA only. Fastest inference in production.")),
    ("OpenVINO", "openvino", N_("Intel CPU/iGPU.")),
    ("TFLite", "tflite", N_("Mobile/edge devices.")),
    ("CoreML", "coreml", N_("Apple Silicon (M1/M2/M3) and iOS.")),
]


class _ExportWorker(QThread):
    log_line = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, weights: str, fmt: str, imgsz: int, half: bool, parent=None):
        super().__init__(parent)
        self.weights = weights
        self.fmt = fmt
        self.imgsz = imgsz
        self.half = half

    def run(self):
        try:
            from ultralytics import YOLO

            self.log_line.emit(f"[INFO] Cargando {self.weights}")
            m = YOLO(self.weights)
            self.log_line.emit(
                f"[INFO] Exportando a {self.fmt} (imgsz={self.imgsz}, half={self.half})"
            )
            out = m.export(format=self.fmt, imgsz=self.imgsz, half=self.half)
            self.finished_ok.emit(str(out))
        except Exception as e:  # noqa: BLE001
            import traceback

            self.failed.emit(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


class ExportPage(TrainerPage):
    """Shows the export page: converts a trained `.pt` into another deployment format.

    The weights field is prefilled with `best.pt` from the last run when that
    file exists. The chosen format is handed to Ultralytics as its short code,
    and the description under the combo is translated at display time because
    the format table also fixes the code, which is never translated. An
    unparseable imgsz field falls back to 640 instead of refusing the export.
    """

    PAGE_ICON = "exportar"
    PAGE_TITLE = lazy("Export model")
    PAGE_DESCRIPTION = lazy(
        "Converts the trained model to other production formats: ONNX (portable), TensorRT (fast on NVIDIA), TFLite (mobile), CoreML (Apple), and so on."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        self.worker: _ExportWorker | None = None

        c1, l1 = self.card(_("Model to export"), "paquete")
        row = QHBoxLayout()
        row.addWidget(QLabel(_("Weights .pt:")))
        self.ed_w = QLineEdit()
        # autofill with best.pt from the last run
        if state.run_dir:
            best = Path(state.run_dir) / "weights" / "best.pt"
            if best.exists():
                self.ed_w.setText(str(best))
        row.addWidget(self.ed_w, 1)
        b = QPushButton("…")
        b.setFixedWidth(36)
        b.clicked.connect(self._browse)
        row.addWidget(b)
        l1.addLayout(row)
        self.body.addWidget(c1)

        c2, l2 = self.card(_("Format and options"), "ajustes")
        g = QGridLayout()
        g.setHorizontalSpacing(20)
        g.setVerticalSpacing(10)
        g.addWidget(QLabel(_("Format:")), 0, 0)
        self.combo = QComboBox()
        for name, code, desc in FORMATS:  # noqa: B007
            self.combo.addItem(f"{name}  ({code})", code)
        self.combo.currentIndexChanged.connect(self._update_desc)
        g.addWidget(self.combo, 0, 1)

        g.addWidget(QLabel(_("imgsz:")), 1, 0)
        self.ed_imgsz = QLineEdit(str(state.params.imgsz))
        self.ed_imgsz.setMaximumWidth(100)
        g.addWidget(self.ed_imgsz, 1, 1)
        self.cb_half = QCheckBox(_("FP16 (half precision)"))
        self.cb_half.setChecked(True)
        g.addWidget(self.cb_half, 2, 1)
        l2.addLayout(g)

        self.lbl_desc = QLabel("")
        self.lbl_desc.setStyleSheet(f"color: {T.INK3}; font-size: 10pt; border: none;")
        self.lbl_desc.setWordWrap(True)
        l2.addWidget(self.lbl_desc)

        btn = QPushButton(_("Export"))
        btn.setIcon(iconos.icon("exportar", 15, T.ON_ACCENT))
        btn.setStyleSheet(
            f"background: {T.ACCENT}; color: white; border: none; "
            f"border-radius: 6px; padding: 8px 16px; font-weight: 600;"
        )
        btn.setCursor(Qt.PointingHandCursor)
        btn.clicked.connect(self._run)
        l2.addWidget(btn, 0, Qt.AlignLeft)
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

        self._update_desc()

    def _browse(self):
        f, _unused = QFileDialog.getOpenFileName(self, _("Select .pt"), "", _("Weights (*.pt)"))
        if f:
            self.ed_w.setText(f)

    def _update_desc(self):
        idx = self.combo.currentIndex()
        # The description is translated here and not in FORMATS because that list also fixes
        # the internal code of the format, which is never translated.
        description = FORMATS[idx][2]
        self.lbl_desc.setText(_(description))

    def _run(self):
        w = self.ed_w.text().strip()
        if not w or not Path(w).exists():
            QMessageBox.warning(self, _("Model missing"), _("Select a valid .pt file."))
            return
        try:
            imgsz = int(self.ed_imgsz.text())
        except ValueError:
            imgsz = 640
        fmt = self.combo.currentData()
        self.log.clear()
        self.worker = _ExportWorker(w, fmt, imgsz, self.cb_half.isChecked())
        self.worker.log_line.connect(self.log.appendPlainText)
        self.worker.finished_ok.connect(self._on_export_finished)
        self.worker.failed.connect(self._on_worker_failed)
        keep_thread_alive(self.worker)

    def _on_export_finished(self, path: str):
        self.log.appendPlainText(_("[OK] Exported: %(path)s") % {"path": path})
        QMessageBox.information(
            self,
            _("Export finished"),
            _("File generated:\n%(path)s") % {"path": path},
        )

    def _on_worker_failed(self, message: str):
        QMessageBox.critical(self, _("Failed"), message)
