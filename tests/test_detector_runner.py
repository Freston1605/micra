"""Adapter tests for ``DetectorRunner.run``.

The runner is now a thin Qt adapter over the canonical core engine. These tests
pin the observable GUI contract -- signals, result bookkeeping, files on disk,
abort and failure behaviour -- against a fake model. The engine's own
semantics are covered by ``tests/test_detection_engine.py``; here the extra
cases are the GUI-only seams: dense result keys and review verdicts
stored in ``DetectorState``.

Nothing here touches ultralytics or the real ``runs/`` folder: the model is a
stub and the run folder is redirected to ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from polyx.core.detect.yolo import Detection  # noqa: E402
from polyx.core.detection_run import ImageResult, ModelInfo, RunResult  # noqa: E402
from polyx.core.measure.calibration import ORIGIN_MANUAL, Calibration  # noqa: E402
from polyx.gui.detector.runner import DetectorRunner  # noqa: E402
from polyx.gui.detector.state import DetectorState  # noqa: E402

# Two bright squares on a black plate: high contrast, so the Otsu/ring
# segmentation inside each box succeeds and the shape measurement runs.
_BOX_TOP = (20, 20, 60, 60)
_BOX_BOTTOM = (90, 90, 130, 130)


def _plate(path: Path) -> Path:
    """Write a 160x160 plate with the two white squares the boxes point at."""
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    for x1, y1, x2, y2 in (_BOX_TOP, _BOX_BOTTOM):
        image[y1 + 5 : y2 - 5, x1 + 5 : x2 - 5] = 255
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buffer))
    return path


class _FakeModel:
    """Stands in for ``YoloModel``: loads instantly, returns two boxes."""

    names = {0: "PET", 1: "PP"}

    def __init__(self):
        self.is_loaded = False

    def load(self):
        self.is_loaded = True
        return self

    def predict_auto(self, _path, **_kw) -> list[Detection]:
        return [
            Detection(
                class_id=0,
                class_name="PET",
                conf=0.9,
                x1=_BOX_TOP[0],
                y1=_BOX_TOP[1],
                x2=_BOX_TOP[2],
                y2=_BOX_TOP[3],
            ),
            Detection(
                class_id=1,
                class_name="PP",
                conf=0.4,
                x1=_BOX_BOTTOM[0],
                y1=_BOX_BOTTOM[1],
                x2=_BOX_BOTTOM[2],
                y2=_BOX_BOTTOM[3],
            ),
        ]


class _FailingModel(_FakeModel):
    """Fails on one named image, so the engine can leave a partial run."""

    def __init__(self, failing_name: str):
        super().__init__()
        self.failing_name = failing_name

    def predict_auto(self, path, **kw) -> list[Detection]:
        if Path(path).name == self.failing_name:
            raise RuntimeError("simulated failure")
        return super().predict_auto(path, **kw)


class _UnloadableModel(_FakeModel):
    """A model whose weights cannot be loaded, before any image is touched."""

    def load(self):
        raise RuntimeError("cannot load weights")


def _state(tmp_path: Path, images: list[Path]) -> DetectorState:
    state = DetectorState()
    slot = state.model_slots[0]
    slot.alias = "model_a"
    slot.path = tmp_path / "best.pt"
    slot.loaded = _FakeModel()
    state.images = images
    state.calibration.measure_plate = False
    state.calibration.um_per_px = 2.0  # manual scale, so the sizes come out in um
    state.params.tiling = "never"
    return state


def _runner_with_folder(state: DetectorState, tmp_path: Path) -> DetectorRunner:
    """Runner whose run folder lands in tmp_path instead of the user data dir."""
    return DetectorRunner(state, runs_root=tmp_path / "runs")


def _execute(runner: DetectorRunner) -> dict:
    """Call ``run()`` synchronously and record every signal it emits."""
    events: dict[str, list] = {"progress": [], "image": [], "ok": [], "failed": [], "aborted": []}
    runner.progress.connect(lambda d, t, n: events["progress"].append((d, t, n)))
    runner.image_done.connect(lambda i, r: events["image"].append((i, r)))
    runner.finished_ok.connect(lambda: events["ok"].append(True))
    runner.failed.connect(events["failed"].append)
    runner.aborted.connect(lambda: events["aborted"].append(True))
    runner.run()  # QThread.run() called directly: synchronous, no event loop
    return events


def test_run_one_image_produces_result_files_and_progress(qapp, tmp_path):
    path = _plate(tmp_path / "photos" / "plate1.png")
    state = _state(tmp_path, [path])
    runner = _runner_with_folder(state, tmp_path)

    events = _execute(runner)

    assert events["failed"] == [], "the run must not fail"
    assert events["ok"] == [True], "finished_ok must be emitted once"

    # One result for the one active model, under the engine's dense key 0.
    assert set(state.results) == {0}
    assert len(state.results[0]) == 1
    result = state.results[0][0]
    assert result.model_idx == 0
    assert [det.number for det in result.predictions] == [1, 2], "numbering runs top to bottom"
    assert result.tiling == "", "without tiling the descriptor stays empty"

    # Files: annotated PNGs plus the YOLO labels with the confidence column.
    assert result.annotated_path and result.annotated_path.exists()
    assert result.pred_path and result.pred_path.exists()
    assert result.gt_path is None, "there is no GT, so its PNG must not be drawn"
    labels = state.run_dir / "model_a" / "labels" / "0000_plate1.txt"
    lines = labels.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert all(len(line.split()) == 6 for line in lines)

    # Progress counts models, and the batch closes on the last one.
    assert events["progress"] == [(1, 1, "plate1.png")]
    assert events["image"][-1][0] == 0

    # The scale of the photo is registered for the report and read through the run.
    calibration = state.calibration_for(path)
    assert calibration is not None
    assert calibration.um_por_px == 2.0
    assert not hasattr(state, "calibrations"), "the name-keyed copy is gone"


def test_the_state_reads_scales_through_the_run_and_rejects_ambiguity(qapp, tmp_path):
    """Same basename in two folders: each path gets its own scale, a third blank."""
    first = tmp_path / "tramo_a" / "plate.png"
    second = tmp_path / "tramo_b" / "plate.png"
    state = DetectorState()
    state.run_result = RunResult(
        run_dir=tmp_path / "run",
        calibrations={
            first: Calibration(um_por_px=2.0, origin=ORIGIN_MANUAL),
            second: Calibration(um_por_px=3.0, origin=ORIGIN_MANUAL),
        },
    )

    assert state.calibration_for(first).um_por_px == 2.0
    assert state.calibration_for(second).um_por_px == 3.0
    assert state.calibration_for(tmp_path / "tramo_c" / "plate.png") is None


def test_the_detector_package_does_not_use_the_name_keyed_calibration_view():
    """A grep gate: the GUI asks the run, not a filename dictionary (#123)."""
    package = Path(__file__).resolve().parents[1] / "src" / "polyx" / "gui" / "detector"
    offenders = [
        str(path)
        for path in sorted(package.rglob("*.py"))
        if "calibrations_by_name" in path.read_text(encoding="utf-8")
        or "state.calibrations" in path.read_text(encoding="utf-8")
    ]

    assert offenders == []


def test_a_completed_run_lists_each_result_once(qapp, tmp_path):
    """The streamed append is the single write path for results.

    Every result is appended under its dense index as it arrives, and the final
    publish adopts that same list instead of rebuilding the mapping: the pages
    that read ``state.results`` mid-run read the same objects afterwards, and
    no result is written twice.
    """
    paths = [
        _plate(tmp_path / "photos" / "a.png"),
        _plate(tmp_path / "photos" / "b.png"),
    ]
    state = _state(tmp_path, paths)
    runner = _runner_with_folder(state, tmp_path)
    streamed: dict[int, list] = {}
    runner.image_done.connect(
        lambda index, _result: streamed.setdefault(index, state.results[index])
    )

    events = _execute(runner)

    assert events["failed"] == []
    published = state.results[0]
    assert [result.image_path.name for result in published] == ["a.png", "b.png"]
    assert len({id(result) for result in published}) == 2, "each ImageResult must be written once"
    assert published is streamed[0], "the published list is the one the results were streamed into"
    engine_rows = state.run_result.results[0]
    assert all(result is row for result, row in zip(published, engine_rows, strict=False))


def test_an_aborted_run_keeps_the_results_received_so_far_once_each(qapp, tmp_path):
    """An aborted run publishes exactly the results received before the abort."""
    paths = [
        _plate(tmp_path / "photos" / "a.png"),
        _plate(tmp_path / "photos" / "b.png"),
    ]
    state = _state(tmp_path, paths)
    runner = _runner_with_folder(state, tmp_path)
    streamed: dict[int, list] = {}
    received: list = []

    def _stop(index, result):
        streamed[index] = state.results[index]
        received.append(result)
        state.request_abort()

    runner.image_done.connect(_stop)
    events = _execute(runner)

    assert events["aborted"] == [True]
    published = state.results[0]
    assert [result.image_path.name for result in published] == ["a.png"]
    assert len({id(result) for result in published}) == 1, "each ImageResult must be written once"
    assert published is streamed[0], "the published list is the one the results were streamed into"
    assert published[0] is received[0]


def test_run_with_ground_truth_counts_tp_and_fp(qapp, tmp_path):
    path = _plate(tmp_path / "photos" / "plate2.png")
    # GT only for the upper box: the lower prediction must be a false positive.
    x1, y1, x2, y2 = _BOX_TOP
    cx, cy = (x1 + x2) / 2 / 160, (y1 + y2) / 2 / 160
    (path.parent / "plate2.txt").write_text(
        f"0 {cx:.6f} {cy:.6f} {(x2 - x1) / 160:.6f} {(y2 - y1) / 160:.6f}\n",
        encoding="utf-8",
    )
    state = _state(tmp_path, [path])
    runner = _runner_with_folder(state, tmp_path)

    events = _execute(runner)

    assert events["failed"] == []
    result = state.results[0][0]
    assert result.has_gt is True
    assert (result.tp, result.fp, result.fn, result.miscls) == (1, 1, 0, 0)
    assert result.gt_path and result.gt_path.exists(), "with GT its PNG must be saved"
    assert result.gt_path != result.pred_path


def test_run_aborts_at_image_boundary(qapp, tmp_path):
    paths = [
        _plate(tmp_path / "photos" / "a.png"),
        _plate(tmp_path / "photos" / "b.png"),
    ]
    state = _state(tmp_path, paths)
    runner = _runner_with_folder(state, tmp_path)

    # Ask to stop as soon as the first image is done: the abort is honoured at
    # the image boundary, never mid-image, so no half-written result remains.
    def _request_stop(_index, _result):
        state.request_abort()

    runner.image_done.connect(_request_stop)
    events = _execute(runner)

    assert events["aborted"] == [True], "aborted must be emitted"
    assert events["ok"] == [], "an aborted run cannot emit finished_ok"
    assert [result.image_path.name for result in state.results[0]] == ["a.png"]
    assert state.run_result is not None
    assert state.run_result.status == "aborted"
    assert state.run_dir == state.run_result.run_dir
    assert state.model_at(0).alias == "model_a"


def test_run_failed_emits_failed_and_keeps_partial_result(qapp, tmp_path):
    paths = [
        _plate(tmp_path / "photos" / "a.png"),
        _plate(tmp_path / "photos" / "b.png"),
    ]
    state = _state(tmp_path, paths)
    state.model_slots[0].loaded = _FailingModel("b.png")
    runner = _runner_with_folder(state, tmp_path)

    events = _execute(runner)

    assert events["failed"] == ["RuntimeError: simulated failure"]
    assert events["ok"] == []
    assert events["aborted"] == []
    assert state.run_result is not None
    assert state.run_result.status == "failed"
    assert "simulated failure" in (state.run_result.error or "")
    assert state.run_dir == state.run_result.run_dir
    assert [result.image_path.name for result in state.results[0]] == ["a.png"]
    assert state.model_at(0).alias == "model_a"
    assert (state.run_dir / "run.json").is_file()


def test_gapped_slots_follow_the_run_s_dense_model_order(qapp, tmp_path):
    """Models in slots 0 and 2 produce dense result keys 0 and 1."""
    path = _plate(tmp_path / "photos" / "plate.png")
    state = DetectorState()
    state.model_slots[0].alias = "model_a"
    state.model_slots[0].path = tmp_path / "a.pt"
    state.model_slots[0].loaded = _FakeModel()
    state.model_slots[2].alias = "model_c"
    state.model_slots[2].path = tmp_path / "c.pt"
    state.model_slots[2].loaded = _FakeModel()
    state.images = [path]
    state.calibration.measure_plate = False
    state.calibration.um_per_px = 2.0
    state.params.tiling = "never"
    runner = _runner_with_folder(state, tmp_path)

    events = _execute(runner)

    assert events["failed"] == []
    assert events["ok"] == [True]
    # The GUI keeps the run's dense model order: one key per model that ran,
    # with no empty slot in between and no real slot index in the key.
    assert set(state.results) == {0, 1}
    assert len(state.results[0]) == 1
    assert len(state.results[1]) == 1
    assert [index for index, _result in events["image"]] == [0, 1]
    assert [state.model_at(index).alias for index in sorted(state.results)] == [
        "model_a",
        "model_c",
    ]
    assert state.run_result is not None
    assert set(state.run_result.results) == {0, 1}
    assert [model.alias for model in state.run_result.models] == ["model_a", "model_c"]
    assert (state.run_dir / "model_a" / "labels" / "0000_plate.txt").is_file()
    assert (state.run_dir / "model_c" / "labels" / "0000_plate.txt").is_file()


def test_two_slots_with_the_same_alias_and_path_keep_separate_results(qapp, tmp_path):
    """Two identical-looking slots are two models that ran, not one model twice."""
    path = _plate(tmp_path / "photos" / "plate.png")
    state = DetectorState()
    for index in (0, 1):
        slot = state.model_slots[index]
        slot.alias = "same"
        slot.alias_generated = False
        slot.path = tmp_path / "same.pt"
        slot.loaded = _FakeModel()
    state.images = [path]
    state.calibration.measure_plate = False
    state.calibration.um_per_px = 2.0
    state.params.tiling = "never"
    runner = _runner_with_folder(state, tmp_path)

    events = _execute(runner)

    assert events["failed"] == []
    assert set(state.results) == {0, 1}
    assert [index for index, _result in events["image"]] == [0, 1]
    first, second = state.results[0][0], state.results[1][0]
    assert first is not second
    assert (first.model_idx, second.model_idx) == (0, 1)
    assert [len(result.predictions) for result in (first, second)] == [2, 2]
    # The run resolver keeps the two folder aliases unique; the labels follow
    # the run record rather than either slot.
    assert [state.model_at(index).alias for index in (0, 1)] == ["same", "same_2"]


def test_model_at_prefers_the_record_then_the_snapshot_then_the_slot(qapp, tmp_path):
    """Label resolution is run record -> run snapshot -> current slot."""
    state = DetectorState()
    state.model_slots[0].alias = "slot"
    state.model_snapshot = [ModelInfo(alias="snapshot")]
    state.run_result = RunResult(
        run_dir=tmp_path / "run",
        models=[ModelInfo(alias="record")],
    )

    assert state.model_at(0).alias == "record"

    state.run_result = None
    assert state.model_at(0).alias == "snapshot"

    state.model_snapshot = []
    assert state.model_at(0).alias == "slot"

    # A dense key with no slot still has a generated placeholder, so a partial
    # page that outruns the tab cannot crash.
    assert state.model_at(4).alias == "model_5"
    assert state.model_at(4).alias_generated is True


def test_model_at_reads_the_run_record_before_the_current_slot(qapp, tmp_path):
    """A post-run Models-tab change does not relabel the run's results."""
    path = _plate(tmp_path / "photos" / "plate.png")
    state = DetectorState()
    state.model_slots[0].alias = "model_a"
    state.model_slots[0].path = tmp_path / "a.pt"
    state.model_slots[0].loaded = _FakeModel()
    state.model_slots[2].alias = "model_c"
    state.model_slots[2].path = tmp_path / "c.pt"
    state.model_slots[2].loaded = _FakeModel()
    state.images = [path]
    state.calibration.measure_plate = False
    state.calibration.um_per_px = 2.0
    state.params.tiling = "never"
    _execute(_runner_with_folder(state, tmp_path))

    # What the Models tab shows later is not the run's model list.
    state.model_slots[0].alias = "renamed"
    state.model_slots[2].alias = "also_renamed"

    assert state.model_at(0).alias == "model_a"
    assert state.model_at(1).alias == "model_c"

    # A state built by hand (no run record and no snapshot) still has a label.
    state.run_result = None
    state.model_snapshot = []
    assert state.model_at(0).alias == "renamed"
    assert state.model_at(1).alias == "model_2"


def test_verdicts_are_keyed_by_dense_model_index(qapp, tmp_path):
    """Verdicts follow the same dense key as the results they describe."""
    path = _plate(tmp_path / "photos" / "plate.png")
    state = DetectorState()
    state.model_slots[0].alias = "model_a"
    state.model_slots[0].path = tmp_path / "a.pt"
    state.model_slots[0].loaded = _FakeModel()
    state.model_slots[2].alias = "model_c"
    state.model_slots[2].path = tmp_path / "c.pt"
    state.model_slots[2].loaded = _FakeModel()
    state.images = [path]
    state.calibration.measure_plate = False
    state.calibration.um_per_px = 2.0
    state.params.tiling = "never"
    _execute(_runner_with_folder(state, tmp_path))

    state.set_verdict(1, path, "buena")

    assert state.verdicts == {(1, path): "buena"}
    assert state.verdict_for(1, path) == "buena"
    assert state.verdict_for(0, path) is None


def test_a_run_snapshots_its_active_models_in_dense_order(qapp, tmp_path):
    """A run freezes its models as a copy, not as references to the slots."""
    path = _plate(tmp_path / "photos" / "plate.png")
    state = DetectorState()
    state.model_slots[0].alias = "model_a"
    state.model_slots[0].alias_generated = False
    state.model_slots[0].path = tmp_path / "a.pt"
    state.model_slots[0].names = {0: "PET"}
    state.model_slots[0].sha256 = "a" * 64
    state.model_slots[0].loaded = _FakeModel()
    state.model_slots[2].alias = "model_c"
    state.model_slots[2].alias_generated = False
    state.model_slots[2].path = tmp_path / "c.pt"
    state.model_slots[2].loaded = _FakeModel()
    state.images = [path]
    state.calibration.measure_plate = False
    state.calibration.um_per_px = 2.0
    state.params.tiling = "never"

    events = _execute(_runner_with_folder(state, tmp_path))

    assert events["failed"] == []
    snapshot = state.model_snapshot
    assert [model.alias for model in snapshot] == ["model_a", "model_c"]
    assert [model.path for model in snapshot] == [tmp_path / "a.pt", tmp_path / "c.pt"]
    assert [model.alias_generated for model in snapshot] == [False, False]
    assert [model.model_type for model in snapshot] == ["yolo", "yolo"]
    assert [model.sha256 for model in snapshot] == ["a" * 64, ""]
    assert snapshot[0].names == {0: "PET"}

    # A value copy: a later Models-tab edit cannot reach the snapshot.
    assert all(model is not slot for model in snapshot for slot in state.model_slots)
    state.model_slots[0].alias = "renamed"
    state.model_slots[0].names[0] = "PP"
    assert snapshot[0].alias == "model_a"
    assert snapshot[0].names == {0: "PET"}


def test_a_refused_attempt_keeps_the_previous_run(qapp, tmp_path):
    """A request that cannot start is not a run: the old batch stays intact."""
    path = _plate(tmp_path / "photos" / "plate.png")
    state = _state(tmp_path, [path])
    _execute(_runner_with_folder(state, tmp_path))
    state.set_verdict(0, path, "buena")
    previous_result = state.run_result
    previous_results = state.results
    previous_snapshot = state.model_snapshot
    previous_run_dir = state.run_dir
    assert previous_result is not None

    state.model_slots[0].path = None  # nothing active
    events = _execute(DetectorRunner(state, runs_root=tmp_path / "runs_second"))

    assert events["failed"] == ["No hay modelos cargados."]
    assert state.results == previous_results
    assert state.run_result is previous_result
    assert state.model_snapshot == previous_snapshot
    assert state.verdicts == {(0, path): "buena"}
    assert state.run_dir == previous_run_dir
    assert not (tmp_path / "runs_second").exists()


def test_an_attempt_with_no_images_keeps_the_previous_run(qapp, tmp_path):
    """The no-images refusal is decided before the attempt owns the pages."""
    path = _plate(tmp_path / "photos" / "plate.png")
    state = _state(tmp_path, [path])
    _execute(_runner_with_folder(state, tmp_path))
    state.set_verdict(0, path, "buena")
    previous_result = state.run_result
    previous_results = state.results
    previous_run_dir = state.run_dir

    state.images = []
    events = _execute(DetectorRunner(state, runs_root=tmp_path / "runs_second"))

    assert events["failed"] == ["No hay imágenes seleccionadas."]
    assert state.results == previous_results
    assert state.run_result is previous_result
    assert state.verdicts == {(0, path): "buena"}
    assert state.run_dir == previous_run_dir
    assert not (tmp_path / "runs_second").exists()


def test_a_model_load_failure_keeps_the_previous_run(qapp, tmp_path):
    path = _plate(tmp_path / "photos" / "plate.png")
    state = _state(tmp_path, [path])
    _execute(_runner_with_folder(state, tmp_path))
    state.set_verdict(0, path, "buena")
    previous_result = state.run_result
    previous_results = state.results
    previous_snapshot = state.model_snapshot
    previous_run_dir = state.run_dir
    assert previous_result is not None

    state.model_slots[0].alias = "replacement"
    state.model_slots[0].loaded = _UnloadableModel()
    runs_root = tmp_path / "runs_second"
    events = _execute(DetectorRunner(state, runs_root=runs_root))

    assert events["failed"] == ["RuntimeError: cannot load weights"]
    assert not runs_root.exists()
    assert state.results is previous_results
    assert state.run_result is previous_result
    assert state.model_snapshot is previous_snapshot
    assert state.model_at(0).alias == "model_a"
    assert state.verdicts == {(0, path): "buena"}
    assert state.run_dir == previous_run_dir


def test_a_run_directory_creation_failure_keeps_the_previous_run(qapp, tmp_path):
    path = _plate(tmp_path / "photos" / "plate.png")
    state = _state(tmp_path, [path])
    _execute(_runner_with_folder(state, tmp_path))
    state.set_verdict(0, path, "buena")
    previous_result = state.run_result
    previous_results = state.results
    previous_snapshot = state.model_snapshot
    previous_run_dir = state.run_dir
    assert previous_result is not None

    blocked_root = tmp_path / "blocked"
    blocked_root.touch()
    events = _execute(DetectorRunner(state, runs_root=blocked_root))

    assert len(events["failed"]) == 1
    assert str(blocked_root) in events["failed"][0]
    assert state.results is previous_results
    assert state.run_result is previous_result
    assert state.model_snapshot is previous_snapshot
    assert state.verdicts == {(0, path): "buena"}
    assert state.run_dir == previous_run_dir


def test_a_completed_run_labels_from_the_record_before_the_snapshot(qapp, tmp_path):
    """The published record resolves duplicate aliases; the snapshot keeps the raw ones."""
    path = _plate(tmp_path / "photos" / "plate.png")
    state = DetectorState()
    for index in (0, 1):
        slot = state.model_slots[index]
        slot.alias = "same"
        slot.alias_generated = False
        slot.path = tmp_path / "same.pt"
        slot.loaded = _FakeModel()
    state.images = [path]
    state.calibration.measure_plate = False
    state.calibration.um_per_px = 2.0
    state.params.tiling = "never"

    events = _execute(_runner_with_folder(state, tmp_path))

    assert events["failed"] == []
    assert [model.alias for model in state.model_snapshot] == ["same", "same"]
    assert [state.model_at(index).alias for index in (0, 1)] == ["same", "same_2"]


def test_an_aborted_partial_run_keeps_its_labels_after_the_models_tab_changes(qapp, tmp_path):
    """An aborted run publishes a record; the labels come from it, not the slots."""
    paths = [
        _plate(tmp_path / "photos" / "a.png"),
        _plate(tmp_path / "photos" / "b.png"),
    ]
    state = _state(tmp_path, [paths[1]])
    _execute(_runner_with_folder(state, tmp_path))
    state.set_verdict(0, paths[1], "buena")
    state.images = paths
    state.model_slots[0].alias = "second_model"
    runner = DetectorRunner(state, runs_root=tmp_path / "runs_second")
    runner.image_done.connect(lambda _index, _result: state.request_abort())

    events = _execute(runner)

    assert events["aborted"] == [True]
    assert [result.image_path.name for result in state.results[0]] == ["a.png"]
    assert state.verdicts == {}
    state.model_slots[0].alias = "renamed"
    assert state.model_at(0).alias == "second_model"


def test_a_failed_partial_run_keeps_its_labels_after_the_models_tab_changes(qapp, tmp_path):
    """A failed run that published a record labels its received results from it."""
    paths = [
        _plate(tmp_path / "photos" / "a.png"),
        _plate(tmp_path / "photos" / "b.png"),
    ]
    state = _state(tmp_path, [paths[1]])
    _execute(_runner_with_folder(state, tmp_path))
    state.set_verdict(0, paths[1], "buena")
    state.images = paths
    state.model_slots[0].alias = "second_model"
    state.model_slots[0].loaded = _FailingModel("b.png")

    events = _execute(DetectorRunner(state, runs_root=tmp_path / "runs_second"))

    assert events["failed"] == ["RuntimeError: simulated failure"]
    assert [result.image_path.name for result in state.results[0]] == ["a.png"]
    assert state.verdicts == {}
    state.model_slots[0].alias = "renamed"
    assert state.model_at(0).alias == "second_model"


def test_a_streamed_result_with_no_published_record_labels_from_the_snapshot(
    qapp, tmp_path, monkeypatch
):
    """A generic failure after streaming keeps the results and the run-start labels."""
    from polyx.gui.detector import runner as runner_module

    path = _plate(tmp_path / "photos" / "plate.png")
    state = _state(tmp_path, [path])
    streamed = ImageResult(image_path=path, model_idx=0)

    def _explode(config, on_progress=None, on_result=None, should_abort=None):
        on_result(streamed)
        raise RuntimeError("stream lost")

    monkeypatch.setattr(runner_module, "run_detection", _explode)
    events = _execute(_runner_with_folder(state, tmp_path))

    assert events["failed"] == ["RuntimeError: stream lost"]
    assert state.run_result is None, "the engine never published a record"
    assert state.results[0] == [streamed]
    assert [model.alias for model in state.model_snapshot] == ["model_a"]

    state.model_slots[0].alias = "renamed"
    assert state.model_at(0).alias == "model_a"


def test_generated_alias_names_the_folder_and_is_persisted(qapp, tmp_path):
    """#124: the GUI default is a stable alias, and run.json says it was generated."""
    import json

    path = _plate(tmp_path / "photos" / "plate.png")
    state = DetectorState()
    slot = state.model_slots[0]
    slot.path = tmp_path / "best.pt"
    slot.loaded = _FakeModel()
    state.images = [path]
    state.calibration.measure_plate = False
    state.calibration.um_per_px = 2.0
    state.params.tiling = "never"

    events = _execute(_runner_with_folder(state, tmp_path))

    assert events["failed"] == []
    model = state.run_result.models[0]
    assert (model.alias, model.alias_generated) == ("model_1", True)
    assert (state.run_dir / "model_1" / "labels" / "0000_plate.txt").is_file()
    payload = json.loads((state.run_dir / "run.json").read_text(encoding="utf-8"))
    assert payload["models"][0]["alias"] == "model_1"
    assert payload["models"][0]["alias_generated"] is True
    with (state.run_dir / "detections.csv").open(encoding="utf-8") as handle:
        assert "model_1" in handle.read()


def test_typed_alias_is_kept_verbatim_and_not_marked_generated(qapp, tmp_path):
    """A name the user typed is the folder key and the label, untranslated."""
    path = _plate(tmp_path / "photos" / "plate.png")
    state = _state(tmp_path, [path])
    state.model_slots[0].alias = "my-model"
    state.model_slots[0].alias_generated = False

    events = _execute(_runner_with_folder(state, tmp_path))

    assert events["failed"] == []
    model = state.run_result.models[0]
    assert (model.alias, model.alias_generated) == ("my-model", False)
    assert (state.run_dir / "my-model" / "labels" / "0000_plate.txt").is_file()


def test_verdicts_live_in_state_and_not_in_result(qapp, tmp_path):
    path = _plate(tmp_path / "photos" / "plate.png")
    state = _state(tmp_path, [path])

    events = _execute(_runner_with_folder(state, tmp_path))

    assert events["failed"] == []
    result = state.results[0][0]
    assert not hasattr(result, "verdict")
    state.set_verdict(0, path, "buena")
    assert state.verdicts[(0, path)] == "buena"
    assert state.verdict_for(0, path) == "buena"
    assert state.verdict_for(1, path) is None
    state.set_verdict(0, path, None)
    assert state.verdict_for(0, path) is None


def test_a_successful_second_run_replaces_previous_results_and_verdicts(qapp, tmp_path):
    path = _plate(tmp_path / "photos" / "plate.png")
    state = _state(tmp_path, [path])
    _execute(_runner_with_folder(state, tmp_path))
    state.set_verdict(0, path, "buena")
    previous_result = state.run_result
    assert previous_result is not None
    second_path = _plate(tmp_path / "photos" / "second.png")
    state.images = [second_path]
    state.model_slots[0].alias = "second_model"

    second = DetectorRunner(state, runs_root=tmp_path / "runs_second")
    events = _execute(second)

    assert events["failed"] == []
    assert state.run_result is not previous_result
    assert state.run_dir != previous_result.run_dir
    assert [result.image_path for result in state.results[0]] == [second_path]
    assert [model.alias for model in state.model_snapshot] == ["second_model"]
    assert state.verdicts == {}, "a new run starts unreviewed"


def test_review_dialog_reads_and_writes_state_verdicts(qapp, tmp_path):
    from polyx.gui.detector.review_dialog import ReviewDialog

    path = _plate(tmp_path / "photos" / "plate.png")
    state = _state(tmp_path, [path])
    _execute(_runner_with_folder(state, tmp_path))
    state.set_verdict(0, path, "buena")

    dialog = ReviewDialog(state)

    assert "✓" in dialog.list.item(0).text()
    dialog._set_verdict("mala")
    assert state.verdicts[(0, path)] == "mala"
    assert "✗" in dialog.list.item(0).text()
    dialog.close()


def test_review_dialog_lists_the_run_s_models_in_dense_order(qapp, tmp_path):
    """The selector offers the models that ran, named by the run record."""
    from polyx.gui.detector.review_dialog import ReviewDialog

    first = _plate(tmp_path / "photos" / "a.png")
    second = _plate(tmp_path / "photos" / "b.png")
    state = DetectorState()
    state.model_slots[0].alias = "slot_a"
    state.model_slots[1].alias = "slot_b"
    run = RunResult(
        run_dir=tmp_path / "run",
        models=[ModelInfo(alias="run_a"), ModelInfo(alias="run_c")],
        results={
            0: [ImageResult(image_path=first, model_idx=0)],
            1: [ImageResult(image_path=second, model_idx=1)],
        },
    )
    state.run_result = run
    state.results = run.results

    dialog = ReviewDialog(state)
    try:
        assert [
            dialog.combo_model.itemText(index) for index in range(dialog.combo_model.count())
        ] == ["run_a", "run_c"]
        dialog.combo_model.setCurrentIndex(1)
        assert [dialog.list.item(row).text() for row in range(dialog.list.count())] == ["b.png"]
        dialog._set_verdict("mala")
        assert state.verdicts[(1, second)] == "mala"
    finally:
        dialog.close()


def test_jsonl_events_use_english_data_keys(qapp, tmp_path):
    """Structured detector events carry English data keys and keep the envelope.

    The event names are already English ``verb.object``; this pins the payload
    keys so one ``jq`` filter works across modules (spec #182, cross-cutting
    logs). The envelope (ts/level/module/pid/thread/event/data) is unchanged.
    """
    import json

    path = _plate(tmp_path / "photos" / "plate.png")
    state = _state(tmp_path, [path])
    _execute(_runner_with_folder(state, tmp_path))

    log_file = tmp_path / "_polyx_logs" / "detector.jsonl"
    assert log_file.is_file()
    records = [
        json.loads(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_event = {record["event"]: record for record in records}

    config = by_event["run.config"]["data"]
    assert config["plates"] == 1
    assert config["models"] == ["model_a"]
    assert isinstance(config["measure_shape"], bool)
    assert config["um_per_px"] == 2.0
    # Keys that were already English stay untouched.
    assert {"conf", "iou", "imgsz", "device"} <= set(config)

    finish = by_event["run.finish"]["data"]
    assert finish["plates"] == 1
    assert "imgsz_used" in finish
    assert "shapeless" in finish

    # No legacy Spanish key survives in any payload, and the envelope is intact.
    legacy = {
        "placas",
        "modelos",
        "modelo",
        "medir_forma",
        "um_por_px",
        "imgsz_usados",
        "sin_forma",
    }
    for record in records:
        assert not (legacy & set(record.get("data", {})))
        assert {"ts", "level", "module", "pid", "thread", "event", "data"} <= set(record)
        assert record["module"].endswith("detector")


def test_run_without_models_fails_before_creating_folder(qapp, tmp_path):
    path = _plate(tmp_path / "photos" / "plate3.png")
    state = _state(tmp_path, [path])
    state.model_slots[0].path = None  # nothing active
    runner = _runner_with_folder(state, tmp_path)

    events = _execute(runner)

    assert events["failed"] == ["No hay modelos cargados."]
    assert events["ok"] == []
    assert not (tmp_path / "runs").exists(), "without models the run folder must not be created"


def test_characterization_detector_drawing_golden(qapp, tmp_path):
    """Characterization golden of the Detector runner's drawing path.

    Pins the three views (predictions, ground truth, combined) and the naming
    convention before the triptych migration (ticket #31). The engine writes
    them now; the composer must not move them.
    """
    plate_path = _plate(tmp_path / "photos" / "plate_gt.png")
    # GT only for the upper box (same as the other GT test).
    x1, y1, x2, y2 = _BOX_TOP
    cx, cy = (x1 + x2) / 2 / 160, (y1 + y2) / 2 / 160
    (plate_path.parent / "plate_gt.txt").write_text(
        f"0 {cx:.6f} {cy:.6f} {(x2 - x1) / 160:.6f} {(y2 - y1) / 160:.6f}\n",
        encoding="utf-8",
    )
    state = _state(tmp_path, [plate_path])
    runner = _runner_with_folder(state, tmp_path)
    events = _execute(runner)

    assert events["failed"] == []
    result = state.results[0][0]
    assert result.has_gt is True

    # Naming convention: {index:04d}_{stem}{suffix}.png
    assert result.pred_path is not None and result.pred_path.name == "0000_plate_gt_pred.png"
    assert result.gt_path is not None and result.gt_path.name == "0000_plate_gt_gt.png"
    assert (
        result.annotated_path is not None
        and result.annotated_path.name == "0000_plate_gt_annot.png"
    )
    assert result.pred_path.parent == result.gt_path.parent == result.annotated_path.parent

    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    # Golden pixel-hashes of the three views produced by the runner before the
    # triptych migration: the composer must not move them.
    assert (
        _sha(result.pred_path) == "cd2d41b0ada491fa3da76995c438cf615edf80d3222eb9036aa3c27c5d84cba9"
    )
    assert (
        _sha(result.gt_path) == "9260e807bdcf18b92057ace6a6ec8f79655fba31bf782e2cd3c2cf72fd48bcf8"
    )
    assert (
        _sha(result.annotated_path)
        == "3be19e6adb0800e204a3e5856569e60aa7124758c7a1117b82bc3372cd39e3f7"
    )
