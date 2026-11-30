"""Configuracion compartida de la suite.

El idioma del programa se resuelve una vez a partir del entorno (ver
``polyx.core.i18n``) y se cachea en el modulo, asi que varios tests que no
fuercen idioma propio --p. ej. ``test_assignment`` lee texto del informe--
acaban dependiendo del locale de la maquina donde corra pytest. Con un
locale en ingles el informe sale en ingles y la prueba falla; en CI el
locale suele estar vacio y pasa por casualidad.

The suite pins Spanish explicitly and reproducibly. Tests that exercise the
language itself -- ``test_bilingual_report``, the CLI output and the
widget-tree switch -- select a language through ``i18n.set_language`` (the
``selected_language`` fixture below) and restore it afterwards. The old
environment variable is gone: ``POLYX_LOCALE`` is the only override.

Aislamiento de observabilidad y logs (Decision D007):
Varios modulos de prueba (como ``test_assignment`` o ``test_bilingual_report``)
invocan el pipeline real de generacion de reportes (``report_html.generate_report``),
el cual instrumenta eventos a traves de ``logger_para("detector")``. Sin una variable
de entorno ``POLYX_LOG_DIR`` explicita, estos loggers escriben en el directorio
real del usuario (``~/.polyx/logs/``). Para garantizar que la ejecucion de la suite
de pruebas sea completamente hermetica y nunca contamine ``~/.polyx/logs/``,
definimos un fixture autouse que aisla ``POLYX_LOG_DIR`` en un directorio temporal
por test (``tmp_path / "_polyx_logs"``), limpia variables de entorno ambientales
(``POLYX_LOG``, ``POLYX_LOG_TOTAL_CAP_MB``) y cierra y reinicia los loggers y el
run_id en setup y teardown.
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

_RAIZ = Path(__file__).resolve().parents[1]
_SRC = _RAIZ / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

os.environ.setdefault("POLYX_LOCALE", "es")

#: The suite's standard box labels. The two areas are deliberately far apart
#: (0.01 vs 0.09) so a "clean" dataset does not trigger the size-similarity
#: warning; a YOLO-seg polygon is valid YOLO but not a detection box.
PET_BOX = "0 0.5 0.5 0.10 0.10"
PP_BOX = "1 0.5 0.5 0.30 0.30"
POLYGON = "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9"


def write_image(
    path: Path,
    width: int = 60,
    height: int = 40,
    *,
    value: int = 0,
    suffix: str | None = None,
) -> Path:
    """Write a real, decodable image through the project's cv2 idiom.

    The one image builder for the suite: ``cv2.imencode`` and ``write_bytes``
    are what the program itself uses (``imread``/``imwrite`` fail silently on
    accented Windows paths). ``value`` fills every channel, so a test that
    needs a uniform colour can name it; the default is black.
    """
    fmt = suffix if suffix is not None else (path.suffix or ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = np.full((height, width, 3), value, dtype=np.uint8)
    ok, buf = cv2.imencode(fmt, frame)
    assert ok, f"cv2 could not encode a {width}x{height} {fmt} image"
    path.write_bytes(buf.tobytes())
    return path


def write_yaml(path: Path, data: dict) -> Path:
    """Write one YAML document, creating the parent folder. Shared test builder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def touch_images(directory: Path, *names: str) -> None:
    """Create ``directory`` and one real image per name; membership is by suffix.

    Uses ``write_image``; call it ``touch``-free. Empty-file membership tests
    should not use this helper.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        write_image(directory / name)


def split_dataset(
    root: Path,
    splits: dict[str, dict[str, str | None]],
    *,
    names: tuple[str, ...] = ("PET", "PP"),
    suffix: str = ".png",
    classes: bool = False,
    data_yaml: bool = False,
    distinct_folds: bool = False,
) -> Path:
    """Build a conventional dataset (``images/<split>`` beside ``labels/<split>``).

    ``splits`` maps a split name to its images as ``{stem: label text}``; a
    ``None`` value writes the image without a label. The folders are created
    for every declared split even when it holds no image, so a test can add
    files later. ``classes`` writes the dataset-root ``classes.txt``;
    ``data_yaml`` writes a ``data.yaml`` declaring the splits and ``names``.
    Returns the dataset root.
    """
    root.mkdir(parents=True, exist_ok=True)
    for index, (split, images) in enumerate(splits.items()):
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for stem, label_text in images.items():
            write_image(
                images_dir / f"{stem}{suffix}", suffix=suffix, value=index if distinct_folds else 0
            )
            if label_text is not None:
                (labels_dir / f"{stem}.txt").write_text(label_text, encoding="utf-8")

    if classes:
        (root / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    if data_yaml:
        lines = [
            "path: .",
            # A declared domain lets benchmark campaigns prove the cohorts are
            # real-domain rather than guessing from a folder called 'val'.
            "domain: real",
            *(f"{split}: images/{split}" for split in splits),
            "names:",
        ]
        lines += [f"  {index}: {name}" for index, name in enumerate(names)]
        (root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def box_dataset(
    root: Path,
    *,
    train: dict[str, str | None] | None = None,
    val: dict[str, str | None] | None = None,
    test: dict[str, str | None] | None = None,
) -> Path:
    """A tiny conventional box dataset with reviewed train/val folds.

    The one builder for tests that need a resolvable ``data.yaml``: the
    train and val folds default to two boxed images, and a test fold is added
    only when the test needs one. Returns the YAML path.
    """
    splits = {
        "train": train if train is not None else {"train_boxed": f"{PET_BOX}\n"},
        "val": val if val is not None else {"val_boxed": f"{PET_BOX}\n"},
    }
    if test is not None:
        splits["test"] = test
    split_dataset(root, splits, data_yaml=True, distinct_folds=True)
    return root / "data.yaml"


def build_tiny_dataset(root: Path) -> Path:
    """Two train and two val images with box labels, plus a data.yaml.

    The one fixture builder for the headless pipeline suites. Image stems match
    the COCO mask fixture so a benchmark campaign can prove both sources
    describe the same real-domain cohort.
    """
    labels = {
        "plate_t1": "0 0.375 0.375 0.25 0.25\n1 0.75 0.375 0.25 0.25\n",
        "plate_t2": "2 0.375 0.75 0.25 0.25\n",
        "plate_v1": "0 0.375 0.375 0.25 0.25\n1 0.75 0.375 0.25 0.25\n",
        "plate_v2": "2 0.375 0.75 0.25 0.25\n",
    }
    root = split_dataset(
        root,
        {
            "train": {k: v for k, v in labels.items() if k.startswith("plate_t")},
            "val": {k: v for k, v in labels.items() if k.startswith("plate_v")},
        },
        names=("PET", "PP", "LDPE"),
        data_yaml=True,
    )
    for value, split in enumerate(("train", "val")):
        for image in (root / "images" / split).glob("*.png"):
            # Use the COCO mask fixture's 64x48 pixels byte-for-byte, so a
            # campaign can verify image content, not just names.
            write_image(image, width=64, height=48, value=value)
    return root / "data.yaml"


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    """The shared tiny YOLO dataset, rooted in one test's temporary directory."""
    return build_tiny_dataset(tmp_path / "dataset")


def destroy_windows(windows, qapp) -> None:
    """Delete each widget in ``windows`` and flush the deferred deletes.

    ``deleteLater`` only queues the destruction: until the event loop runs,
    the window is still a live top-level widget and a broadcast reaches it.
    Flushing at the case boundary is what stops one test's window from
    rebuilding inside the next one's wait.
    """
    import shiboken6
    from PySide6.QtCore import QEvent

    for window in windows:
        if shiboken6.isValid(window):
            window.deleteLater()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


@pytest.fixture(autouse=True)
def _aislar_logs_suite(tmp_path, monkeypatch):
    """Aisla POLYX_LOG_DIR a tmp_path / '_polyx_logs' para toda la suite.

    Evita que generate_report y modulos de prueba escriban en ~/.polyx/logs/.
    No crea el directorio con .mkdir() para no colisionar con tests que
    crean tmp_path / 'logs'. Cierra loggers y limpia run_id antes y despues
    de cada prueba.
    """
    monkeypatch.setenv("POLYX_LOG_DIR", str(tmp_path / "_polyx_logs"))
    monkeypatch.delenv("POLYX_LOG", raising=False)
    monkeypatch.delenv("POLYX_LOG_TOTAL_CAP_MB", raising=False)

    import polyx.core.observability as ob

    ob._close_loggers()
    ob.clear_run_id()
    yield
    ob._close_loggers()
    ob.clear_run_id()


@pytest.fixture(autouse=True)
def _isolate_theme_saves(tmp_path, monkeypatch):
    """Keep saved preferences out of the developer's home directory.

    ``theme.set_theme`` and ``i18n.set_language`` persist through
    ``polyx.core.preferences``. Point that file at the test's ``tmp_path``
    and restore the active palette afterwards, so the suite is hermetic. The
    theme part is lazy: a test module that never imported the theme does not
    acquire a PySide6 dependency, so a headless suite stays headless.
    """
    from polyx.core import preferences

    monkeypatch.setattr(preferences, "FILE", tmp_path / "polyx_preferences.json")

    theme = sys.modules.get("polyx.gui.theme")
    if theme is None:
        yield
        return

    original = theme.theme()
    yield
    theme._apply(original)


@pytest.fixture
def qapp():
    """Una sola QApplication por módulo: PySide6 no permite recrearla."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


_SESSION_EXIT_STATUS = 0


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """Keep pytest's exit status for the unconfigure-time exit."""
    global _SESSION_EXIT_STATUS  # noqa: PLW0603
    _SESSION_EXIT_STATUS = int(exitstatus)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    """Exit before CPython finalizes the Qt wrappers.

    PySide6 6.7 segfaults while ``QWidget`` wrappers are deallocated during
    interpreter shutdown (``QWidget::~QWidget`` -> shiboken ``dict_dealloc``).
    pytest has printed its summary by the time ``unconfigure`` runs, so flush
    and leave with the status recorded at session finish. A run that never
    imported Qt keeps the normal shutdown.
    """
    if "PySide6.QtWidgets" not in sys.modules:
        return
    if hasattr(config, "workerinput"):  # xdist worker: let it report normally
        return
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_SESSION_EXIT_STATUS)


@pytest.fixture
def selected_language():
    """Select the active language through the public API and restore it.

    The one seam every surface test uses: set the language, render the
    surface, assert what the user sees. Restoring keeps the suite in the
    language conftest pins, so a test never depends on which one ran before.
    """
    from polyx.core import i18n

    previous = i18n.language()

    def choose(tag: str) -> None:
        assert i18n.set_language(tag) is True

    yield choose
    i18n.set_language(previous)
