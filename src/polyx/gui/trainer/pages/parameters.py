"""Page 3 — `Parámetros`: training parameters.

Includes the key utility `Maximizar imgsz para mi GPU`, which detects the
available VRAM and proposes the highest imgsz that fits without OOM (the
user's goal: always train as large as possible).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from polyx.core.i18n import _, lazy
from polyx.gui import iconos
from polyx.gui import theme as T

from ..hw import detect_gpu, estimate_vram_gb, humanize_gb, recommend_batch, recommend_max_imgsz
from ._base import TrainerPage, keep_thread_alive


# GPU detection in the background so the GUI does not freeze at startup
# (torch.cuda.is_available() can take 10–30 s the first time).
class _GpuDetectWorker(QThread):
    detected = Signal(object)  # GPUInfo

    def run(self):
        info = detect_gpu()
        self.detected.emit(info)


IMGSZ_CHOICES = [320, 416, 512, 640, 800, 960, 1024, 1280, 1600, 1920, 2560, 3840]


def _hint(text: str) -> QLabel:
    l = QLabel(text)  # noqa: E741
    l.setStyleSheet(f"color: {T.INK3}; font-size: 9pt; border: none;")
    l.setWordWrap(True)
    return l


class ParametersPage(TrainerPage):
    """Shows the training parameters, with a hint beside every field.

    Each widget writes straight into `state.params` on change, and the first
    manual edit switches the preset to `Custom` and emits `model_changed`. The
    GPU panel is the only part that reads the hardware: it can set imgsz to the
    largest value the card fits, suggest a batch for the remaining VRAM, or
    apply the full order (imgsz, then batch, then AMP, workers and cache) in one
    click.
    """

    PAGE_ICON = "ajustes"
    PAGE_TITLE = lazy("Training parameters")
    PAGE_DESCRIPTION = lazy(
        "Every parameter has a hint explaining it. The defaults are sensible for microplastics. If you change anything, the preset switches to 'Custom'."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)

        # ── Basic configuration (includes Maximize imgsz) ──
        c1, l1 = self.card(_("Basic configuration"), "piezas")
        g = QGridLayout()
        g.setHorizontalSpacing(20)
        g.setVerticalSpacing(10)

        # Imgsz: combobox with high sizes as the main values
        g.addWidget(QLabel(_("Image size (imgsz):")), 0, 0)
        self.combo_imgsz = QComboBox()
        self.combo_imgsz.setEditable(True)
        for v in IMGSZ_CHOICES:
            self.combo_imgsz.addItem(str(v))
        self.combo_imgsz.setCurrentText(str(state.params.imgsz))
        self.combo_imgsz.currentTextChanged.connect(self._on_change)
        g.addWidget(self.combo_imgsz, 0, 1)
        g.addWidget(_hint(_("HIGHER = better for small particles. Recommended: 1280+.")), 0, 2)

        # Epochs
        g.addWidget(QLabel(_("Epochs:")), 1, 0)
        self.sb_epochs = QSpinBox()
        self.sb_epochs.setRange(1, 2000)
        self.sb_epochs.setValue(state.params.epochs)
        self.sb_epochs.valueChanged.connect(self._on_change)
        g.addWidget(self.sb_epochs, 1, 1)
        g.addWidget(
            _hint(
                _("150–300 is typical. Early stopping halts if it stops improving (see Patience).")
            ),
            1,
            2,
        )

        # Batch
        g.addWidget(QLabel(_("Batch size:")), 2, 0)
        self.sb_batch = QSpinBox()
        self.sb_batch.setRange(1, 256)
        self.sb_batch.setValue(state.params.batch)
        self.sb_batch.valueChanged.connect(self._on_change)
        g.addWidget(self.sb_batch, 2, 1)
        g.addWidget(_hint(_("Lower it on OOM. Raise it if the GPU has RAM to spare.")), 2, 2)

        # Cache
        g.addWidget(QLabel(_("Cache:")), 3, 0)
        self.combo_cache = QComboBox()
        self.combo_cache.addItems(["disk", "ram", "False"])
        self.combo_cache.setCurrentText(state.params.cache)
        self.combo_cache.currentTextChanged.connect(self._on_change)
        g.addWidget(self.combo_cache, 3, 1)
        g.addWidget(
            _hint(_("'ram' is fastest when it fits; 'disk' is safe; 'False' for huge datasets.")),
            3,
            2,
        )

        l1.addLayout(g)

        # ── Sub-panel: GPU detection + maximize imgsz ──
        gpu_frame = QFrame()
        gpu_frame.setStyleSheet(
            f"QFrame {{ background: {T.BG_SOFT}; border: 1px solid {T.RULE}; border-radius: 6px; }}"
        )
        gf = QVBoxLayout(gpu_frame)
        gf.setContentsMargins(14, 10, 14, 12)
        gf.setSpacing(8)

        title = QLabel(_("Maximize imgsz for my GPU"))
        title.setStyleSheet(f"color: {T.INK}; font-size: 11pt; font-weight: 600; border: none;")
        gf.addWidget(title)
        self.lbl_gpu = QLabel(_("Detecting GPU…"))
        self.lbl_gpu.setStyleSheet(f"color: {T.INK2}; font-size: 10pt; border: none;")
        gf.addWidget(self.lbl_gpu)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_detect = QPushButton(_("Detect GPU / VRAM"))
        self.btn_detect.setIcon(iconos.icon("recargar", 15, T.ON_ACCENT))
        self.btn_detect.clicked.connect(self._detect_gpu)
        btn_row.addWidget(self.btn_detect)

        self.btn_maximize = QPushButton(_("Suggest MAXIMUM imgsz"))
        self.btn_maximize.setIcon(iconos.icon("rayo", 15, T.ON_ACCENT))
        self.btn_maximize.setStyleSheet(
            f"background: {T.ACCENT}; color: white; border: none; "
            f"border-radius: 6px; padding: 7px 14px; font-weight: 600;"
        )
        self.btn_maximize.setCursor(Qt.PointingHandCursor)
        self.btn_maximize.clicked.connect(self._maximize_imgsz)
        btn_row.addWidget(self.btn_maximize)

        self.btn_suggest_batch = QPushButton(_("Suggest batch for my GPU"))
        self.btn_suggest_batch.clicked.connect(self._suggest_batch)
        btn_row.addWidget(self.btn_suggest_batch)
        btn_row.addStretch(1)
        gf.addLayout(btn_row)

        # A single button that applies the full priority order, instead of
        # letting the user guess whether to raise imgsz or batch first.
        self.btn_optimize = QPushButton(_("Optimize everything (imgsz → batch → speed)"))
        self.btn_optimize.setIcon(iconos.icon("diana", 15, T.ON_ACCENT))
        self.btn_optimize.setStyleSheet(
            f"background: {T.OK}; color: white; border: none; "
            f"border-radius: 6px; padding: 8px 14px; font-weight: 600;"
        )
        self.btn_optimize.setCursor(Qt.PointingHandCursor)
        self.btn_optimize.setToolTip(
            _(
                "Sets imgsz to the maximum the card can take (without exceeding the dataset's native resolution), then raises the batch with what is left, and finally tunes AMP, workers and cache. In that order."
            )
        )
        self.btn_optimize.clicked.connect(self._optimize_all)
        gf.addWidget(self.btn_optimize)

        self.lbl_est = QLabel(_("VRAM estimate: —"))
        self.lbl_est.setStyleSheet(f"color: {T.INK3}; font-size: 9.5pt; border: none;")
        gf.addWidget(self.lbl_est)

        l1.addWidget(gpu_frame)
        self.body.addWidget(c1)

        # ── Optimizer and LR ──
        c2, l2 = self.card(_("Optimizer and learning rate"), "curva")
        grid2 = QGridLayout()
        grid2.setHorizontalSpacing(20)
        grid2.setVerticalSpacing(10)
        grid2.addWidget(QLabel(_("Learning rate (lr0):")), 0, 0)
        self.sb_lr0 = QDoubleSpinBox()
        self.sb_lr0.setRange(0.0001, 0.1)
        self.sb_lr0.setDecimals(4)
        self.sb_lr0.setSingleStep(0.001)
        self.sb_lr0.setValue(state.params.lr0)
        self.sb_lr0.valueChanged.connect(self._on_change)
        grid2.addWidget(self.sb_lr0, 0, 1)
        grid2.addWidget(QLabel(_("Weight decay:")), 0, 2)
        self.sb_wd = QDoubleSpinBox()
        self.sb_wd.setRange(0.0, 0.01)
        self.sb_wd.setDecimals(5)
        self.sb_wd.setSingleStep(0.0001)
        self.sb_wd.setValue(state.params.weight_decay)
        self.sb_wd.valueChanged.connect(self._on_change)
        grid2.addWidget(self.sb_wd, 0, 3)

        grid2.addWidget(QLabel(_("Momentum:")), 1, 0)
        self.sb_mom = QDoubleSpinBox()
        self.sb_mom.setRange(0.5, 0.999)
        self.sb_mom.setDecimals(3)
        self.sb_mom.setSingleStep(0.01)
        self.sb_mom.setValue(state.params.momentum)
        self.sb_mom.valueChanged.connect(self._on_change)
        grid2.addWidget(self.sb_mom, 1, 1)
        grid2.addWidget(QLabel(_("Warmup epochs:")), 1, 2)
        self.sb_warm = QSpinBox()
        self.sb_warm.setRange(0, 50)
        self.sb_warm.setValue(state.params.warmup_epochs)
        self.sb_warm.valueChanged.connect(self._on_change)
        grid2.addWidget(self.sb_warm, 1, 3)

        grid2.addWidget(QLabel(_("Close mosaic:")), 2, 0)
        self.sb_close = QSpinBox()
        self.sb_close.setRange(0, 100)
        self.sb_close.setValue(state.params.close_mosaic)
        self.sb_close.valueChanged.connect(self._on_change)
        grid2.addWidget(self.sb_close, 2, 1)
        grid2.addWidget(QLabel(_("Label smoothing:")), 2, 2)
        self.sb_ls = QDoubleSpinBox()
        self.sb_ls.setRange(0.0, 0.3)
        self.sb_ls.setDecimals(2)
        self.sb_ls.setSingleStep(0.01)
        self.sb_ls.setValue(state.params.label_smoothing)
        self.sb_ls.valueChanged.connect(self._on_change)
        grid2.addWidget(self.sb_ls, 2, 3)

        self.cb_cos = QCheckBox(_("Cosine LR (cosine schedule)"))
        self.cb_cos.setChecked(state.params.cos_lr)
        self.cb_cos.stateChanged.connect(self._on_change)
        grid2.addWidget(self.cb_cos, 3, 0, 1, 2)
        self.cb_amp = QCheckBox(_("AMP (Mixed Precision FP16)"))
        self.cb_amp.setChecked(state.params.amp)
        self.cb_amp.stateChanged.connect(self._on_change)
        grid2.addWidget(self.cb_amp, 3, 2, 1, 2)
        l2.addLayout(grid2)
        self.body.addWidget(c2)

        # ── Early stopping ──
        c3, l3 = self.card(_("Early stopping and checkpoints"), "guardar")
        g3 = QGridLayout()
        g3.setHorizontalSpacing(20)
        g3.setVerticalSpacing(10)
        g3.addWidget(QLabel(_("Patience:")), 0, 0)
        self.sb_pat = QSpinBox()
        self.sb_pat.setRange(0, 500)
        self.sb_pat.setValue(state.params.patience)
        self.sb_pat.valueChanged.connect(self._on_change)
        g3.addWidget(self.sb_pat, 0, 1)
        g3.addWidget(_hint(_("Epochs without improvement before stopping. 50 is sensible.")), 0, 2)
        g3.addWidget(QLabel(_("Save period:")), 1, 0)
        self.sb_save = QSpinBox()
        self.sb_save.setRange(1, 100)
        self.sb_save.setValue(state.params.save_period)
        self.sb_save.valueChanged.connect(self._on_change)
        g3.addWidget(self.sb_save, 1, 1)
        g3.addWidget(_hint(_("Save a checkpoint every N epochs.")), 1, 2)
        l3.addLayout(g3)
        self.body.addWidget(c3)

        # ── Hardware / IO ──
        c4, l4 = self.card(_("Hardware and I/O"), "equipo")
        g4 = QGridLayout()
        g4.setHorizontalSpacing(20)
        g4.setVerticalSpacing(10)
        g4.addWidget(QLabel(_("Device:")), 0, 0)
        self.ed_device = QLineEdit(state.params.device)
        self.ed_device.editingFinished.connect(self._on_change)
        g4.addWidget(self.ed_device, 0, 1)
        g4.addWidget(_hint(_("'0' = first GPU. 'cpu' = CPU (very slow).")), 0, 2)
        g4.addWidget(QLabel(_("Workers:")), 1, 0)
        self.sb_workers = QSpinBox()
        self.sb_workers.setRange(0, 32)
        self.sb_workers.setValue(state.params.workers)
        self.sb_workers.valueChanged.connect(self._on_change)
        g4.addWidget(self.sb_workers, 1, 1)
        g4.addWidget(QLabel(_("Run name:")), 2, 0)
        self.ed_run = QLineEdit(state.params.run_name)
        self.ed_run.setPlaceholderText(_("empty = auto date"))
        self.ed_run.editingFinished.connect(self._on_change)
        g4.addWidget(self.ed_run, 2, 1, 1, 2)
        l4.addLayout(g4)
        self.body.addWidget(c4)

        # Subscribe to preset changes
        self.state.params_changed.connect(self._reload_from_state)
        self.state.model_changed.connect(self._update_estimate)

        # Deferred GPU detection (in the background) so startup is not blocked
        self._gpu_worker: _GpuDetectWorker | None = None
        self.lbl_gpu.setText(
            _("⌛  Detecting GPU in the background (may take 10–30 s the first time)…")
        )
        self.lbl_gpu.setStyleSheet(f"color: {T.INK3}; font-size: 10pt; border: none;")
        QTimer.singleShot(100, self._detect_gpu)
        self._update_estimate()

    # ──────────────────────────────────────────────────────────────
    def _reload_from_state(self):
        p = self.state.params
        self.combo_imgsz.setCurrentText(str(p.imgsz))
        self.sb_epochs.setValue(p.epochs)
        self.sb_batch.setValue(p.batch)
        self.combo_cache.setCurrentText(p.cache)
        self.sb_lr0.setValue(p.lr0)
        self.sb_wd.setValue(p.weight_decay)
        self.sb_mom.setValue(p.momentum)
        self.sb_warm.setValue(p.warmup_epochs)
        self.sb_close.setValue(p.close_mosaic)
        self.sb_ls.setValue(p.label_smoothing)
        self.cb_cos.setChecked(p.cos_lr)
        self.cb_amp.setChecked(p.amp)
        self.sb_pat.setValue(p.patience)
        self.sb_save.setValue(p.save_period)
        self.ed_device.setText(p.device)
        self.sb_workers.setValue(p.workers)
        self.ed_run.setText(p.run_name)
        self._update_estimate()

    def _on_change(self, *_unused):
        p = self.state.params
        try:  # noqa: SIM105
            p.imgsz = int(self.combo_imgsz.currentText())
        except ValueError:
            pass
        p.epochs = self.sb_epochs.value()
        p.batch = self.sb_batch.value()
        p.cache = self.combo_cache.currentText()
        p.lr0 = self.sb_lr0.value()
        p.weight_decay = self.sb_wd.value()
        p.momentum = self.sb_mom.value()
        p.warmup_epochs = self.sb_warm.value()
        p.close_mosaic = self.sb_close.value()
        p.label_smoothing = self.sb_ls.value()
        p.cos_lr = self.cb_cos.isChecked()
        p.amp = self.cb_amp.isChecked()
        p.patience = self.sb_pat.value()
        p.save_period = self.sb_save.value()
        p.device = self.ed_device.text().strip() or "0"
        p.workers = self.sb_workers.value()
        p.run_name = self.ed_run.text().strip()
        # Manual change → `Custom` preset
        if self.state.model.preset_name != "Custom":
            self.state.model.preset_name = "Custom"
            self.state.model_changed.emit()
        self._update_estimate()

    # ── GPU detection (in the background) ──────────────────────
    def _detect_gpu(self):
        # If a worker is already running, do not spawn another
        if self._gpu_worker is not None and self._gpu_worker.isRunning():
            return
        self.btn_detect.setEnabled(False)
        self.btn_maximize.setEnabled(False)
        self.btn_suggest_batch.setEnabled(False)
        self.btn_optimize.setEnabled(False)
        self._gpu_worker = _GpuDetectWorker()
        self._gpu_worker.detected.connect(self._on_gpu_detected)
        keep_thread_alive(self._gpu_worker)

    def _on_gpu_detected(self, info):
        self._last_gpu_info = info  # cache for the other buttons
        self.btn_detect.setEnabled(True)
        self.btn_maximize.setEnabled(True)
        self.btn_suggest_batch.setEnabled(True)
        self.btn_optimize.setEnabled(True)
        self.lbl_gpu.setTextFormat(Qt.RichText)
        if info.available:
            extra = []
            if info.n_gpus > 1:
                extra.append(
                    _("using GPU %(index)d of %(count)d (the one with most VRAM)")
                    % {"index": info.index, "count": info.n_gpus}
                )
            if info.capacity:
                extra.append(_("capacity %(value)s") % {"value": info.capacity})
            if info.driver:
                extra.append(f"driver {info.driver}")
            if info.is_rocm and (info.torch_hip or info.torch_rocm):
                extra.append(
                    f"torch {info.torch_version} / ROCm {info.torch_hip or info.torch_rocm}"
                )
            elif info.torch_cuda:
                extra.append(f"torch {info.torch_version} / CUDA {info.torch_cuda}")
            self.lbl_gpu.setText(
                _(
                    "<b>GPU detected:</b> %(name)s · VRAM total: <b>%(total)s</b> · "
                    "free: <b>%(free)s</b>"
                )
                % {
                    "name": info.name,
                    "total": humanize_gb(info.vram_total_gb),
                    "free": humanize_gb(info.vram_free_gb),
                }
                + (
                    _("<br><span style='font-size:9pt'>%(details)s</span>")
                    % {"details": " · ".join(extra)}
                    if extra
                    else ""
                )
            )
            self.lbl_gpu.setStyleSheet(f"color: {T.OK_TX}; font-size: 10pt; border: none;")
        elif info.gpu_sin_torch:
            # The distinction matters: the card works, what is wrong is the
            # installation. Saying `no GPU` here would send someone to buy hardware.
            self.lbl_gpu.setText(
                _(
                    "⚠ <b>%(name)s</b> is present (%(vram)s, driver %(driver)s) "
                    "<b>but PyTorch cannot use it.</b><br>"
                    "<span style='font-size:9pt'>%(detail)s Reinstall PyTorch with the "
                    "CUDA wheel (see README.md) — until then it trains on CPU.</span>"
                )
                % {
                    "name": info.name,
                    "vram": humanize_gb(info.vram_total_gb),
                    "driver": info.driver,
                    "detail": info.detail,
                }
            )
            self.lbl_gpu.setStyleSheet(f"color: {T.ERR_TX}; font-size: 10pt; border: none;")
        else:
            self.lbl_gpu.setText(
                _("✗ No NVIDIA GPU detected. You will train on CPU (it will be VERY slow).")
                + (
                    _("<br><span style='font-size:9pt'>%(detail)s</span>") % {"detail": info.detail}
                    if info.detail
                    else ""
                )
            )
            self.lbl_gpu.setStyleSheet(f"color: {T.WARN_TX}; font-size: 10pt; border: none;")
        self._update_estimate()

    def _maximize_imgsz(self):
        info = getattr(self, "_last_gpu_info", None) or detect_gpu()
        if not info.available:
            QMessageBox.information(
                self,
                _("No GPU"),
                _("No NVIDIA GPU available. On CPU we recommend imgsz ≤ 640."),
            )
            self.combo_imgsz.setCurrentText("640")
            return
        size = self.state.model.size
        batch = self.state.params.batch
        amp = self.state.params.amp
        sz = recommend_max_imgsz(size, batch, info.vram_free_gb, amp=amp)
        self.combo_imgsz.setCurrentText(str(sz))
        self.lbl_est.setText(
            _(
                "✓ Recommendation: imgsz = %(imgsz)d (model %(model)s, batch %(batch)d, "
                "free VRAM %(vram)s)"
            )
            % {
                "imgsz": sz,
                "model": size,
                "batch": batch,
                "vram": humanize_gb(info.vram_free_gb),
            }
        )

    def _suggest_batch(self):
        info = getattr(self, "_last_gpu_info", None) or detect_gpu()
        if not info.available:
            QMessageBox.information(
                self, _("No GPU"), _("This suggestion does not apply without a GPU.")
            )
            return
        try:
            imgsz = int(self.combo_imgsz.currentText())
        except ValueError:
            imgsz = 1280
        b = recommend_batch(
            self.state.model.size, imgsz, info.vram_free_gb, amp=self.cb_amp.isChecked()
        )
        self.sb_batch.setValue(b)
        self.lbl_est.setText(
            _("✓ Recommendation: batch = %(batch)d for imgsz %(imgsz)d (%(vram)s free)")
            % {"batch": b, "imgsz": imgsz, "vram": humanize_gb(info.vram_free_gb)}
        )

    def _measure_dataset(self) -> tuple[int, float]:
        """(larger native side, GB on disk) of the training dataset.

        The native side is the useful imgsz ceiling: training at 4096 over
        1630 px crops adds no signal, it only interpolates and takes the VRAM
        the batch needs. A few images are sampled instead of walking all of
        them, which with thousands of files would cost seconds every time.
        """
        from polyx.core.detect.yolo import size_image

        yaml_path = self.state.dataset.yaml_path
        if not yaml_path or not Path(yaml_path).exists():
            return 0, 0.0
        root = Path(yaml_path).parent
        imgs: list[Path] = []
        for pattern in ("**/images/**/*.jpg", "**/images/**/*.png", "**/*.jpg"):
            imgs = [p for p in root.glob(pattern) if p.is_file()]
            if imgs:
                break
        if not imgs:
            return 0, 0.0
        gb = sum(p.stat().st_size for p in imgs) / (1024**3)
        side = 0
        for p in imgs[:25]:
            wh = size_image(p)
            if wh:
                side = max(side, max(wh))  # noqa: PLW3301
        return side, gb

    def _optimize_all(self):
        """Applies the priority order: imgsz, then batch, then speed."""
        from ..hw import RecommendRequest, recommend_config

        info = getattr(self, "_last_gpu_info", None) or detect_gpu()
        if not info.available:
            msg = _(
                "No usable GPU, so there is nothing to optimise: on CPU the practical "
                "ceiling is imgsz 640."
            )
            if info.gpu_sin_torch:
                msg = _(
                    "The card is there (%(name)s, %(vram)s) but PyTorch cannot use it."
                    "\n\n%(detail)s\n\nPyTorch must be reinstalled with CUDA; until then "
                    "training runs on CPU."
                ) % {
                    "name": info.name,
                    "vram": humanize_gb(info.vram_total_gb),
                    "detail": info.detail,
                }
            QMessageBox.information(self, _("No usable GPU"), msg)
            return

        side_native, dataset_gb = self._measure_dataset()
        ram_gb = 0.0
        try:
            import psutil

            ram_gb = psutil.virtual_memory().available / (1024**3)
        except Exception:  # noqa: BLE001, S110
            pass

        r = recommend_config(
            RecommendRequest(
                size=self.state.model.size,
                vram_free_gb=info.vram_free_gb,
                imgsz_native=side_native,
                dataset_gb=dataset_gb,
                ram_free_gb=ram_gb,
            )
        )

        # 1. imgsz — the combo is editable, so any value is accepted
        self.combo_imgsz.setCurrentText(str(r.imgsz))
        # 2. batch
        self.sb_batch.setValue(r.batch)
        # 3. speed, without touching the previous steps
        self.cb_amp.setChecked(r.amp)
        self.sb_workers.setValue(r.workers)
        if r.cache:
            self.combo_cache.setCurrentText(r.cache)

        limit = {
            "vram": _("the VRAM (%(free)s free)") % {"free": humanize_gb(info.vram_free_gb)},
            "resolucion_nativa": _("the dataset's native resolution (%(side)d px)")
            % {"side": side_native},
            "tope_batch": _("the useful batch ceiling"),
        }.get(r.limited_by, r.limited_by)
        text_2 = _(
            "imgsz <b>%(imgsz)d</b> → batch <b>%(batch)d</b> → AMP on, %(workers)d "
            "workers, cache %(cache)s. ~%(estimate)s of %(cap)s usable. Limited by "
            "%(limit)s."
        ) % {
            "imgsz": r.imgsz,
            "batch": r.batch,
            "workers": r.workers,
            "cache": r.cache or _("no change"),
            "estimate": humanize_gb(r.vram_est_gb),
            "cap": humanize_gb(r.vram_cap_gb),
            "limit": limit,
        }
        if not side_native:
            text_2 += _(
                " <i>With no dataset loaded the native resolution could not be measured: "
                "load the dataset and optimise again.</i>"
            )
        self.lbl_est.setText(text_2)
        self.lbl_est.setTextFormat(Qt.RichText)
        if r.notes:
            QMessageBox.information(
                self, _("Optimized configuration"), "\n\n".join(f"• {n}" for n in r.notes)
            )

    def _update_estimate(self):
        try:
            imgsz = int(self.combo_imgsz.currentText())
        except ValueError:
            imgsz = 640
        try:
            est = estimate_vram_gb(
                self.state.model.size, imgsz, self.state.params.batch, amp=self.cb_amp.isChecked()
            )
            # The key that gets translated is the TEMPLATE, not the assembled text:
            # with the data inside it would change on every call and would never match
            # an entry in the dictionary.
            self.lbl_est.setText(
                _(
                    "VRAM estimate: ~%(gb)s (model %(size)s, imgsz %(imgsz)s, batch %(batch)s, AMP=%(amp)s)"
                )
                % {
                    "gb": humanize_gb(est),
                    "size": self.state.model.size,
                    "imgsz": imgsz,
                    "batch": self.state.params.batch,
                    "amp": "on" if self.cb_amp.isChecked() else "off",
                }
            )
        except Exception:  # noqa: BLE001
            self.lbl_est.setText(_("VRAM estimate: —"))
