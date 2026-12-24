from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from polyx.gui.trainer.pages.augmentation import AugmentationPage
from polyx.gui.trainer.state import TrainerState


def test_manual_slider_marks_custom_and_emits_aug_changed(qapp):
    state = TrainerState()
    page = AugmentationPage(state)
    seen: list[str] = []
    state.aug_changed.connect(lambda: seen.append(state.aug.level))

    page._on_slider("hsv_h", 0.02)

    assert state.aug.hsv_h == 0.02
    assert state.aug.level == "Custom"
    assert seen == ["Custom"]
    assert page.combo.currentData() == "Custom"
    page.deleteLater()
