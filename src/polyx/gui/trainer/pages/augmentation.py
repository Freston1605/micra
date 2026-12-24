"""Page 4 — `Augmentation`. Presets (`Light`/`Medium`/`Strong`) + manual sliders."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSlider,
)

from polyx.core.i18n import N_, _, lazy
from polyx.gui import theme as T

from ..state import AUG_LEVELS
from ._base import TrainerPage


def _slider_row(
    label: str, value: float, max_val: float, on_change
) -> tuple[QHBoxLayout, QSlider, QLabel]:
    h = QHBoxLayout()
    h.setSpacing(8)
    lbl = QLabel(label)
    lbl.setMinimumWidth(120)
    lbl.setStyleSheet(f"color: {T.INK2}; border: none;")
    h.addWidget(lbl)
    s = QSlider(Qt.Horizontal)
    s.setRange(0, 1000)
    s.setValue(int(value / max_val * 1000) if max_val else 0)
    h.addWidget(s, 1)
    val_lbl = QLabel(f"{value:.3f}")
    val_lbl.setMinimumWidth(60)
    val_lbl.setStyleSheet(f"color: {T.INK}; font-weight: 600; border: none;")
    h.addWidget(val_lbl)

    def _cb(v):
        real = v / 1000.0 * max_val
        val_lbl.setText(f"{real:.3f}")
        on_change(real)

    s.valueChanged.connect(_cb)
    return h, s, val_lbl


class AugmentationPage(TrainerPage):
    """Shows the augmentation page: a level preset plus the seven manual sliders.

    Choosing a level copies that level's strengths into `state.aug` and emits
    `aug_changed`. Moving a slider writes the touched attribute, marks the level
    as `Custom`, and emits `aug_changed` so dependent pages see the new value.
    The page redraws itself from the state when another page applies a preset.
    """

    PAGE_ICON = "augmentacion"
    PAGE_TITLE = lazy("Data augmentation")
    PAGE_DESCRIPTION = lazy(
        "Artificially increases the variety of the dataset. Useful for small datasets (< 500 images). Too much augmentation and the model will not converge; too little and it overfits."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)

        # ── Preset ──
        c1, l1 = self.card(_("Augmentation level"), "ajustes")
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(QLabel(_("Level:")))
        self.combo = QComboBox()
        for _name in AUG_LEVELS:
            self.combo.addItem(_(_name), _name)
        custom = N_("Custom")
        if self.combo.findData(custom) < 0:
            self.combo.addItem(_(custom), custom)
        index = self.combo.findData(state.aug.level)
        self.combo.setCurrentIndex(max(0, index))
        self.combo.currentIndexChanged.connect(self._apply_level)
        self.combo.setMinimumWidth(180)
        row.addWidget(self.combo)
        row.addStretch(1)
        l1.addLayout(row)

        legend = QLabel(
            _(
                "<b>None</b>: no transformations. &nbsp; <b>Light</b>: flips and HSV jitter only. &nbsp; <b>Medium</b> (recommended): + mosaic, light mixup. &nbsp; <b>Strong</b>: + aggressive copy-paste."
            )
        )
        legend.setStyleSheet(f"color: {T.INK3}; font-size: 10pt; border: none;")
        legend.setWordWrap(True)
        legend.setTextFormat(Qt.RichText)
        l1.addWidget(legend)
        self.body.addWidget(c1)

        # ── Manual sliders ──
        c2, l2 = self.card(_("Manual sliders (advanced)"), "ajustes")

        sets = [
            (_("HSV-H (hue):"), "hsv_h", 0.1),
            (_("HSV-S (saturation):"), "hsv_s", 1.0),
            (_("HSV-V (value):"), "hsv_v", 1.0),
            (_("Fliplr (horizontal):"), "fliplr", 1.0),
            (_("Mosaic:"), "mosaic", 1.0),
            (_("Mixup:"), "mixup", 1.0),
            (_("Copy-paste:"), "copy_paste", 1.0),
        ]
        self.sliders: dict[str, QSlider] = {}
        self.value_lbls: dict[str, QLabel] = {}
        for label, attr, mx in sets:
            row, s, vl = _slider_row(
                label, getattr(state.aug, attr), mx, lambda v, a=attr: self._on_slider(a, v)
            )
            l2.addLayout(row)
            self.sliders[attr] = s
            self.value_lbls[attr] = vl
        self.body.addWidget(c2)

        # Hints
        c3, l3 = self.card(_("Recommendations"), "idea")
        tips = QLabel(
            _(
                "• <b>Small dataset (&lt; 500 imgs)</b>: use Strong. More synthetic variety makes up for few examples.<br>• <b>PET/PP/LDPE microplastics</b>: do <b>NOT</b> use a high HSV-H: color is the main cue.<br>• <b>Copy-paste</b> works very well when the background is uniform (such as a filter).<br>• If the model does not converge (mAP does not rise), lower the level to Light or None."
            )
        )
        tips.setStyleSheet(f"color: {T.INK2}; font-size: 10pt; border: none; line-height: 1.6;")
        tips.setTextFormat(Qt.RichText)
        tips.setWordWrap(True)
        l3.addWidget(tips)
        self.body.addWidget(c3)

        # Subscribe to external changes (apply preset from `Modelo`)
        self.state.aug_changed.connect(self._reload_from_state)

    def _reload_from_state(self):
        a = self.state.aug
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(max(0, self.combo.findData(a.level)))
        self.combo.blockSignals(False)
        for attr, slider in self.sliders.items():
            mx = 0.1 if attr == "hsv_h" else 1.0
            val = getattr(a, attr)
            slider.blockSignals(True)
            slider.setValue(int(val / mx * 1000) if mx else 0)
            slider.blockSignals(False)
            self.value_lbls[attr].setText(f"{val:.3f}")

    def _apply_level(self, _index: int):
        name = self.combo.currentData()
        if name not in AUG_LEVELS:
            return
        d = AUG_LEVELS[name]
        a = self.state.aug
        a.level = name
        for k, v in d.items():
            setattr(a, k, v)
        self._reload_from_state()
        self.state.aug_changed.emit()

    def _on_slider(self, attr: str, value: float):
        setattr(self.state.aug, attr, value)
        # touching a slider manually switches to `Custom`
        custom = N_("Custom")
        if self.state.aug.level != custom:
            self.state.aug.level = custom
            self.combo.blockSignals(True)
            idx = self.combo.findData(custom)
            if idx < 0:
                self.combo.addItem(_(custom), custom)
                idx = self.combo.findData(custom)
            self.combo.setCurrentIndex(idx)
            self.combo.blockSignals(False)
        self.state.aug_changed.emit()
