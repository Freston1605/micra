"""Drop behavior for the Viewer: broken models must not be reported as loaded."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from polyx.gui.viewer.window import ViewerWindow  # noqa: E402


class _FakeMime:
    def __init__(self, paths: list[Path]):
        self._urls = [_FakeUrl(p) for p in paths]

    def hasUrls(self) -> bool:
        return True

    def urls(self):
        return self._urls


class _FakeUrl:
    def __init__(self, path: Path):
        self._path = str(path)

    def toLocalFile(self) -> str:
        return self._path


class _FakeDropEvent:
    def __init__(self, paths: list[Path]):
        self._mime = _FakeMime(paths)
        self.accepted = False

    def mimeData(self):
        return self._mime

    def acceptProposedAction(self):
        self.accepted = True


def test_broken_dropped_model_reports_error_and_keeps_previous_model(qapp, monkeypatch, tmp_path):
    """A .pt that fails to load must not replace the working model or claim success."""
    import polyx.core.detect.yolo as yolo

    class BrokenModel:
        def __init__(self, path, alias=""):
            self.weights_path = str(path)
            self.alias = alias

        def load(self):
            raise RuntimeError("corrupt weights")

    monkeypatch.setattr(yolo, "YoloModel", BrokenModel)

    window = ViewerWindow()
    previous = object()
    window.state.model = previous
    window.lbl_model.setText("good.pt")
    window._set_status("● Ready", "#000")

    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"not a model")

    ev = _FakeDropEvent([broken])
    window.dropEvent(ev)

    assert window.state.model is previous
    assert window.lbl_model.text() == "good.pt"
    assert "Error" in window.lbl_status.text() or "error" in window.lbl_status.text().lower()
    window.deleteLater()


def test_valid_dropped_model_loads_and_replaces_previous(qapp, monkeypatch, tmp_path):
    """A valid .pt loads before the UI reports success."""
    import polyx.core.detect.yolo as yolo

    loaded: list[str] = []

    class GoodModel:
        def __init__(self, path, alias=""):
            self.weights_path = str(path)
            self.alias = alias

        def load(self):
            loaded.append(self.weights_path)
            return self

    monkeypatch.setattr(yolo, "YoloModel", GoodModel)

    window = ViewerWindow()
    window.state.model = object()

    good = tmp_path / "good.pt"
    good.write_bytes(b"ok")

    ev = _FakeDropEvent([good])
    window.dropEvent(ev)

    assert loaded == [str(good)]
    assert window.state.model is not None
    assert window.state.model.weights_path == str(good)
    assert window.lbl_model.text() == "good.pt"
    assert window.lbl_status.text()  # status was updated
    assert "Error" not in window.lbl_status.text()
    window.deleteLater()
