"""Page 9 — `Informe`: HTML report of the training.

Generates a self-contained .html with the final metrics, the figures
Ultralytics produced (results.png, confusion_matrix, PR_curve, F1_curve,
etc.) and the references. It embeds no parameters table and no curves of its
own: those live in the run folder the page reads.
"""

from __future__ import annotations

import base64
import html
import webbrowser
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
)

from polyx.core.i18n import _, language, lazy
from polyx.core.paths import RUNS_TRAIN_DIR
from polyx.gui import iconos
from polyx.gui import theme as T

from ._base import TrainerPage, keep_thread_alive


def _b64_image(path: Path) -> str:
    try:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    except Exception:  # noqa: BLE001
        return ""


def _read_results_csv_full(run_dir: Path) -> tuple[list[str], list[list[float]]]:
    csv = run_dir / "results.csv"
    if not csv.exists():
        return [], []
    lines = csv.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        return [], []
    header = [c.strip() for c in lines[0].split(",")]
    rows = []
    for line in lines[1:]:
        try:
            rows.append([float(c.strip()) for c in line.split(",")])
        except Exception:  # noqa: BLE001, S112
            continue
    return header, rows


CSS = f"""
*{{box-sizing:border-box;}}
body{{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:{T.DOC.INK};
background:{T.DOC.BG};margin:0;padding:0;line-height:1.55;}}
.container{{max-width:1100px;margin:0 auto;padding:36px 44px 80px;}}
header.cover{{border-bottom:2px solid {T.DOC.INK};padding-bottom:22px;margin-bottom:28px;}}
.kicker{{font-size:10pt;letter-spacing:.14em;text-transform:uppercase;
color:{T.DOC.ACCENT_D};font-weight:600;margin-bottom:8px;}}
h1{{font-size:26pt;margin:4px 0 8px;}}
h2{{font-size:18pt;margin-top:34px;padding-bottom:6px;border-bottom:1px solid {T.DOC.RULE};}}
h3{{font-size:13pt;margin-top:20px;color:{T.DOC.INK2};}}
.meta{{font-size:10pt;color:{T.DOC.INK3};}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:14px 0;}}
.kpi{{background:{T.DOC.BG};border:1px solid {T.DOC.RULE};border-radius:8px;padding:14px 16px;}}
.kpi .l{{font-size:9pt;color:{T.DOC.INK3};font-weight:600;letter-spacing:1.4px;text-transform:uppercase;}}
.kpi .v{{font-size:22pt;font-weight:700;color:{T.DOC.INK};}}
.kpi .b{{height:3px;border-radius:2px;margin-top:8px;background:{T.DOC.ACCENT};}}
table.data{{width:100%;border-collapse:collapse;font-size:10pt;margin:12px 0;}}
table.data th{{background:{T.DOC.BG_SOFT};text-align:left;padding:7px 9px;border-bottom:1px solid {T.DOC.RULE};}}
table.data td{{padding:6px 9px;border-bottom:1px solid {T.DOC.RULE_SOFT};}}
.fig{{margin:18px 0;text-align:center;}}
.fig img{{max-width:100%;border:1px solid {T.DOC.RULE};border-radius:6px;}}
.caption{{font-size:9pt;color:{T.DOC.INK3};margin-top:6px;}}
"""


def build_training_report(run_dir: Path, out_path: Path, include_refs: bool = True) -> Path:
    """Builds the training HTML report from the run folder."""
    if not run_dir.exists():
        raise RuntimeError(_("No such run folder: %(path)s") % {"path": run_dir})
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header, rows = _read_results_csv_full(run_dir)
    metrics_html = ""
    if header and rows:
        # Look for the key columns in the last row
        def col(*names):
            for n in names:
                if n in header:
                    idx = header.index(n)
                    # A truncated last row (run cut short midway) has
                    # fewer cells than the header: without this guard the
                    # index goes out of range and the report crashes.
                    if idx < len(rows[-1]):
                        return rows[-1][idx]
                    return None
            return None

        last_epoch = int(col("epoch") or len(rows))
        map50 = col("metrics/mAP50(B)", "metrics/mAP_0.5")
        map95 = col("metrics/mAP50-95(B)", "metrics/mAP_0.5:0.95")
        prec = col("metrics/precision(B)", "metrics/precision")
        rec = col("metrics/recall(B)", "metrics/recall")
        kpi_html = f"""
        <div class='kpis'>
          <div class='kpi'><div class='l'>{_("Epochs")}</div><div class='v'>{last_epoch}</div><div class='b'></div></div>
          <div class='kpi'><div class='l'>mAP@50</div><div class='v'>{f"{map50:.3f}" if map50 is not None else "—"}</div><div class='b' style='background:{T.DOC.OK}'></div></div>
          <div class='kpi'><div class='l'>mAP@50-95</div><div class='v'>{f"{map95:.3f}" if map95 is not None else "—"}</div><div class='b' style='background:{T.DOC.VIO}'></div></div>
          <div class='kpi'><div class='l'>P / R</div><div class='v'>{f"{prec:.2f}/{rec:.2f}" if prec is not None and rec is not None else "—"}</div><div class='b' style='background:{T.DOC.WARN}'></div></div>
        </div>
        """
        metrics_html = kpi_html

    # Figures produced by Ultralytics
    figs = []
    for name, label in [
        ("results.png", _("Training curves (loss + metrics)")),
        ("confusion_matrix.png", _("Confusion matrix")),
        ("PR_curve.png", _("Precision–Recall curve")),
        ("F1_curve.png", _("F1 vs confidence curve")),
        ("P_curve.png", _("Precision vs confidence curve")),
        ("R_curve.png", _("Recall vs confidence curve")),
        ("labels.jpg", _("Label distribution in train")),
        ("val_batch0_pred.jpg", _("Validation batch 0 predictions")),
    ]:
        p = run_dir / name
        if p.exists():
            b64 = _b64_image(p)
            if b64:
                figs.append((label, b64))

    figs_html = ""
    for label, b64 in figs:
        figs_html += (
            f"<div class='fig'><img src='data:image/png;base64,{b64}'/>"
            f"<div class='caption'>{html.escape(label)}</div></div>"
        )

    refs = ""
    if include_refs:
        refs = f"""
        <h2>{_("References")}</h2>
        <ol>
          <li>Pérez M, Parra S, Ferrada C, Bravo M, Pérez PA, Quiroz W (2024). Development of a new methodology for the determination of PET microplastics in sediment, based on microwave-assisted acid digestion. <em>PLoS ONE</em> 19(12): e0314520.</li>
          <li>Ferrada C, Pérez M, Parra S, Salas E, Sepúlveda F, Bravo MA, Quiroz W (2024). Evaluation of microwave-assisted acid/oxidant digestion method for the detection of polyethylene microplastics in <em>Merluccius gayi</em> fish by Nile Red fluorescent staining and image analysis. <em>J. Chil. Chem. Soc.</em> 69(1): 6082-6085.</li>
          <li>Jocher G, Chaurasia A, Qiu J (2023). Ultralytics YOLOv8/v11.</li>
        </ol>
        """

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = f"""<!doctype html>
<html lang='{language()}'><head><meta charset='utf-8'>
<title>{_("Training report")} · {html.escape(run_dir.name)}</title>
<style>{CSS}</style>
</head><body><div class='container'>
<header class='cover'>
  <div class='kicker'>MICRA · {_("Training report")}</div>
  <h1>{html.escape(run_dir.name)}</h1>
  <p class='meta'><strong>{_("Folder:")}</strong> {html.escape(str(run_dir))} &middot; <strong>{_("Generated:")}</strong> {now}</p>
</header>

<h2>{_("1. Final metrics")}</h2>
{metrics_html or f"<p>{_('No readable results.csv.')}</p>"}

<h2>{_("2. Curves and figures")}</h2>
{figs_html or f"<p>{_('No figures found in the run.')}</p>"}

{refs}

<p style='margin-top:60px;color:{T.DOC.INK3};font-size:9.5pt;border-top:1px solid {T.DOC.RULE};padding-top:14px;'>
{_("© Cristofher Ferrada · MICRA · Autogenerated report.")}</p>
</div></body></html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path


class _ReportWorker(QThread):
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, run_dir: Path, out_path: Path, include_refs: bool, parent=None):
        super().__init__(parent)
        self.run_dir = run_dir
        self.out_path = out_path
        self.include_refs = include_refs

    def run(self):
        try:
            p = build_training_report(self.run_dir, self.out_path, self.include_refs)
            self.finished_ok.emit(str(p))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class ReportPage(TrainerPage):
    """Shows the report page: builds a self-contained HTML report for one run.

    The run combo is refilled from `runs_train/` on every refresh and preselects
    the run the Trainer just finished. Generating runs in a worker thread and
    writes the HTML next to the run's own files unless another path is picked;
    the curves are inlined as base64 so the file survives being moved or mailed.
    """

    PAGE_ICON = "reporte"
    PAGE_TITLE = lazy("Training report")
    PAGE_DESCRIPTION = lazy(
        "Generates a self-contained HTML report with the curves and metrics of the chosen run. Ready to convert to PDF (Ctrl+P in the browser)."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        self.worker: _ReportWorker | None = None

        c1, l1 = self.card(_("Run selection"), "dataset")
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(QLabel(_("Run:")))
        self.combo = QComboBox()
        self.combo.setMinimumWidth(360)
        row.addWidget(self.combo, 1)
        btn = QPushButton("🔄")
        btn.setFixedWidth(36)
        btn.clicked.connect(self._refresh)
        row.addWidget(btn)
        l1.addLayout(row)
        self.chk_refs = QCheckBox(_("Include bibliographic references"))
        self.chk_refs.setChecked(True)
        l1.addWidget(self.chk_refs)
        self.body.addWidget(c1)

        c2, l2 = self.card(_("Generate"), "texto")
        rr = QHBoxLayout()
        rr.setSpacing(8)
        b1 = QPushButton(_("Generate HTML report"))
        b1.setIcon(iconos.icon("reporte", 15, T.ON_ACCENT))
        b1.setStyleSheet(
            f"background: {T.DOC.ACCENT}; color: white; border: none; "
            f"border-radius: 6px; padding: 8px 16px; font-weight: 600;"
        )
        b1.setCursor(Qt.PointingHandCursor)
        b1.clicked.connect(self._generate)
        rr.addWidget(b1)
        b2 = QPushButton(_("Save as…"))
        b2.setIcon(iconos.icon("guardar", 15, T.INK2))
        b2.clicked.connect(self._save_as)
        rr.addWidget(b2)
        rr.addStretch(1)
        l2.addLayout(rr)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet(f"color: {T.DOC.INK3}; font-size: 9.5pt; border: none;")
        l2.addWidget(self.lbl_status)
        self.body.addWidget(c2)

        self._refresh()

    def _refresh(self):
        self.combo.clear()
        root = RUNS_TRAIN_DIR
        if not root.exists():
            return
        runs = sorted(
            [d for d in root.iterdir() if d.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True
        )
        for d in runs:
            self.combo.addItem(d.name, str(d))
        # auto-select the last run from the state if it exists
        if self.state.run_dir:
            idx = self.combo.findData(str(self.state.run_dir))
            if idx >= 0:
                self.combo.setCurrentIndex(idx)

    def _current_run(self) -> Path | None:
        s = self.combo.currentData()
        return Path(s) if s else None

    def _generate(self):
        run = self._current_run()
        if not run:
            QMessageBox.warning(self, _("No run"), _("No runs available."))
            return
        out = run / "reporte_entrenamiento.html"
        self._run_worker(run, out)

    def _save_as(self):
        run = self._current_run()
        if not run:
            QMessageBox.warning(self, _("No run"), _("No runs available."))
            return
        f, _unused = QFileDialog.getSaveFileName(
            self,
            _("Save report"),
            str(run / "reporte_entrenamiento.html"),
            _("HTML (*.html)"),
        )
        if f:
            self._run_worker(run, Path(f))

    def _run_worker(self, run: Path, out: Path):
        self.lbl_status.setText(_("Generating report…"))
        self.worker = _ReportWorker(run, out, self.chk_refs.isChecked())
        self.worker.finished_ok.connect(self._on_ok)
        self.worker.failed.connect(self._on_fail)
        keep_thread_alive(self.worker)

    def _on_ok(self, p: str):
        self.lbl_status.setText(_("✓ Generated: %(path)s") % {"path": p})
        try:  # noqa: SIM105
            webbrowser.open(Path(p).as_uri())
        except Exception:  # noqa: BLE001, S110
            pass

    def _on_fail(self, msg: str):
        self.lbl_status.setText(_("✗ Error"))
        QMessageBox.critical(self, _("Failed"), msg)
