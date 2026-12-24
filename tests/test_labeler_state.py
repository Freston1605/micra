"""The Labeller reads and writes through the YOLO-label codec.

Ticket #91: opening ``images/train`` must show the labels that already live
in ``labels/train``, write new ones there, and restore reviewed state from
both the conventional and the legacy same-directory locations. The particle
count in the list has to read the same file the codec found, and
``classes.txt`` goes once at the dataset root for a split layout while a
plain folder keeps per-folder classes. The census rule (a ``.txt`` exists
only for images that were reviewed or drawn on) does not change.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.conftest import split_dataset, write_image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from polyx.core.labels import BBox
from polyx.gui.labeler.state import LabelerState

BOX_LINE = "0 0.500000 0.500000 0.100000 0.100000\n"


def _boxes(lines: int) -> str:
    """Label text with ``lines`` identical boxes."""
    return BOX_LINE * lines


def _txt(path: Path, lines: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_boxes(lines), encoding="utf-8")
    return path


def test_opening_images_train_reads_labels_train_and_reviewed_state(tmp_path):
    root = split_dataset(tmp_path / "ds", {"train": {"a": _boxes(2), "b": None}})
    image_dir = root / "images" / "train"
    a, b = image_dir / "a.png", image_dir / "b.png"

    state = LabelerState()
    state.load_images(image_dir)

    assert state.images == [a, b]
    assert state.is_reviewed(a) is True
    assert state.is_reviewed(b) is False
    assert state.n_reviewed() == 1

    state.goto(0)
    assert len(state.current_boxes) == 2


def test_saving_writes_labels_train_and_never_next_to_the_image(tmp_path):
    root = split_dataset(tmp_path / "ds", {"train": {"a": None}})
    image_dir = root / "images" / "train"

    state = LabelerState()
    state.load_images(image_dir)
    state.set_current_boxes([BBox(class_id=1, cx=0.5, cy=0.5, w=0.2, h=0.2)])
    state.save_current()

    assert (root / "labels" / "train" / "a.txt").is_file()
    assert not (image_dir / "a.txt").exists()


def test_legacy_same_directory_label_is_read_and_counted_as_reviewed(tmp_path):
    root = split_dataset(tmp_path / "ds", {"train": {"c": None}})
    image_dir = root / "images" / "train"
    c = image_dir / "c.png"
    _txt(image_dir / "c.txt", lines=1)

    state = LabelerState()
    state.load_images(image_dir)

    assert state.is_reviewed(c) is True
    state.goto(0)
    assert len(state.current_boxes) == 1


@pytest.mark.parametrize("legacy", [False, True])
def test_unmark_reviewed_removes_the_label_file_that_was_found(tmp_path, legacy):
    root = split_dataset(tmp_path / "ds", {"train": {"a": None}})
    image_dir = root / "images" / "train"
    a = image_dir / "a.png"
    found = image_dir / "a.txt" if legacy else root / "labels" / "train" / "a.txt"
    _txt(found, lines=2)

    state = LabelerState()
    state.load_images(image_dir)
    state.goto(0)
    assert state.is_reviewed(a) is True

    state.mark_reviewed(False)

    assert state.is_reviewed(a) is False
    assert not found.exists()


def test_unmarking_removes_the_file_but_keeps_the_drawing_and_undo(tmp_path):
    """Unmarking withdraws the datum, not the operator's drawing.

    The file goes immediately. The drawing stays in memory, so ``Ctrl+Z``
    keeps working; and because a drawn-on image is data, moving on may save
    it again — that is the census rule, not a resurrection bug.
    """
    root = split_dataset(tmp_path / "ds", {"train": {"a": _boxes(2), "b": None}})
    image_dir = root / "images" / "train"
    label = root / "labels" / "train" / "a.txt"

    state = LabelerState()
    state.load_images(image_dir)
    state.goto(0)
    # An edit, so there is something to undo.
    state.set_current_boxes([BBox(class_id=1, cx=0.5, cy=0.5, w=0.2, h=0.2)])

    state.mark_reviewed(False)

    assert not label.exists()
    assert len(state.current_boxes) == 1  # the drawing stays in memory
    state.undo()
    assert len(state.current_boxes) == 2  # Ctrl+Z still works

    # A drawn-on image is data: navigating away re-saves it.
    state.next_image()
    assert label.exists()


def test_particle_count_reads_the_file_the_codec_found(tmp_path):
    root = split_dataset(tmp_path / "ds", {"train": {"a": _boxes(2), "c": None, "d": None}})
    image_dir = root / "images" / "train"
    a, c, d = image_dir / "a.png", image_dir / "c.png", image_dir / "d.png"
    _txt(image_dir / "c.txt", lines=1)

    state = LabelerState()
    state.load_images(image_dir)

    assert state.box_count_for(a) == 2  # conventional
    assert state.box_count_for(c) == 1  # legacy same-directory
    assert state.box_count_for(d) == 0  # no label at all


def test_box_count_prefers_the_in_memory_drawing(tmp_path):
    """A drawing not yet on disk is the count the list must show."""
    root = split_dataset(tmp_path / "ds", {"train": {"a": _boxes(2)}})
    state = LabelerState()
    state.load_images(root / "images" / "train")
    state.goto(0)

    state.set_current_boxes([BBox(class_id=1, cx=0.5, cy=0.5, w=0.2, h=0.2)])

    assert state.box_count_for(state.current_image) == 1  # cached, not the file's 2


def test_batch_pre_annotation_can_cache_a_drawing_for_any_image(tmp_path):
    """The window caches off-screen drawings through the state, not its dict."""
    root = split_dataset(tmp_path / "ds", {"train": {"a": None, "b": None}})
    state = LabelerState()
    state.load_images(root / "images" / "train")
    b = root / "images" / "train" / "b.png"

    assert state.has_boxes_for(b) is False
    state.set_boxes_for(b, [BBox(class_id=1, cx=0.5, cy=0.5, w=0.2, h=0.2)])
    assert state.has_boxes_for(b) is True
    assert state.box_count_for(b) == 1


def test_preannotation_fills_the_blanks_and_spares_the_drawings_on_disk(tmp_path):
    """The batch owns "only annotate the empty ones", file included.

    The last image has a ``.txt`` but no cached drawing — it was never
    visited in this session. Pre-annotation must still leave it alone: an
    existing label file is the operator's work, not a blank.
    """
    root = split_dataset(tmp_path / "ds", {"train": {"a_blank": None, "z_drawn": _boxes(2)}})
    image_dir = root / "images" / "train"
    blank, drawn = image_dir / "a_blank.png", image_dir / "z_drawn.png"

    state = LabelerState()
    state.load_images(image_dir)  # current image is a_blank; z_drawn stays uncached

    emitted = []
    state.annotations_changed.connect(lambda: emitted.append(1))
    model_box = BBox(class_id=1, cx=0.5, cy=0.5, w=0.2, h=0.2)
    made = state.preannotate({blank: [model_box], drawn: [model_box, model_box, model_box]})

    assert made == 1
    assert state.box_count_for(blank) == 1
    assert (root / "labels" / "train" / "a_blank.txt").is_file()
    assert state.box_count_for(drawn) == 2
    assert (root / "labels" / "train" / "z_drawn.txt").read_text(encoding="utf-8") == _boxes(2)
    assert emitted == [1]  # one redraw for the whole batch, not one per image


def test_preannotation_writes_through_the_census_rule(tmp_path):
    """An empty model result on an unreviewed image creates no ``.txt``.

    The batch writes through the same persistence policy as the editor: the
    empty-file census rule lives in the state, so a direct write here would
    falsify the census.
    """
    root = split_dataset(tmp_path / "ds", {"train": {"a": None}})
    image_dir = root / "images" / "train"
    a = image_dir / "a.png"

    state = LabelerState()
    state.load_images(image_dir)

    assert state.preannotate({a: []}) == 1
    assert not (root / "labels" / "train" / "a.txt").exists()


def test_list_display_uses_the_codec_lookup(tmp_path, qapp):
    from polyx.gui.labeler.window import LabelerWindow

    root = split_dataset(tmp_path / "ds", {"train": {"a": _boxes(2), "b": _boxes(1)}})
    image_dir = root / "images" / "train"
    b = image_dir / "b.png"

    window = LabelerWindow()
    try:
        window.state.load_images(image_dir)
        # The current image is already in memory; the count for any other row
        # has to come from the file the codec finds.
        assert "(1)" in window._text_item(b)
    finally:
        window.deleteLater()


def test_classes_txt_is_written_once_at_the_dataset_root(tmp_path):
    root = split_dataset(tmp_path / "ds", {"train": {"a": None, "b": None}})
    image_dir = root / "images" / "train"

    state = LabelerState()
    state.load_images(image_dir)
    state.set_class_names(["PET", "PP"])
    state.save_classes_txt()

    assert (root / "classes.txt").read_text(encoding="utf-8") == "PET\nPP\n"
    assert not (root / "labels" / "train" / "classes.txt").exists()
    assert not (image_dir / "classes.txt").exists()


def test_plain_folder_keeps_per_folder_classes(tmp_path):
    plain = tmp_path / "plain"
    write_image(plain / "a.png")
    write_image(plain / "sub" / "b.png")

    state = LabelerState()
    state.load_images(plain)
    state.set_class_names(["PET"])
    state.save_classes_txt()

    assert (plain / "classes.txt").is_file()
    assert (plain / "sub" / "classes.txt").is_file()


def test_census_rule_is_unchanged(tmp_path):
    root = split_dataset(tmp_path / "ds", {"train": {"a": None, "b": None}})
    image_dir = root / "images" / "train"
    b = image_dir / "b.png"

    state = LabelerState()
    state.load_images(image_dir)

    # Passing over an unreviewed, undrawn image writes nothing.
    state.goto(1)
    state.next_image()
    assert not (root / "labels" / "train" / "b.txt").exists()

    # Declaring it reviewed is a datum: an empty file is written.
    state.goto(1)
    state.mark_reviewed()
    assert b == state.current_image
    assert (root / "labels" / "train" / "b.txt").is_file()
    assert (root / "labels" / "train" / "b.txt").read_text(encoding="utf-8") == ""


def test_each_image_keeps_its_editor_so_history_survives_navigating(tmp_path):
    """Ticket #145: one editor per loaded image, kept across ``goto``.

    Undo history used to live in parallel per-image stacks on the state.
    Now the editor owns it, so returning to an image must hand back the
    same editor — and the same ``Ctrl+Z``.
    """
    root = split_dataset(tmp_path / "ds", {"train": {"a": None, "b": None}})
    state = LabelerState()
    state.load_images(root / "images" / "train")

    first = state.current_editor
    state.set_current_boxes([BBox(class_id=1, cx=0.5, cy=0.5, w=0.2, h=0.2)])
    assert first is not None

    state.next_image()
    other = state.current_editor
    assert other is not None and other is not first

    state.prev_image()
    assert state.current_editor is first

    state.undo()
    assert state.current_boxes == []


def test_an_image_whose_size_cannot_be_read_keeps_its_reviewed_txt(tmp_path):
    """An implicit save must not blank a reviewed GT it could not measure.

    A file with an image suffix that cannot be decoded still counts as
    reviewed (its ``.txt`` exists) but has no editor: the state cannot know
    its frame. Writing the empty drawing over the reviewed ``.txt`` would
    record "reviewed with zero particles" for an image nobody could see.
    """
    folder = tmp_path / "imgs"
    folder.mkdir(parents=True)
    (folder / "a.png").write_bytes(b"not an image")
    write_image(folder / "b.png")
    _txt(folder / "a.txt", 1)

    state = LabelerState()
    state.load_images(folder)
    assert state.current_image == folder / "a.png"
    assert state.current_editor is None

    state.next_image()  # navigating away is what saves the previous image

    assert state.current_image == folder / "b.png"
    assert (folder / "a.txt").read_text(encoding="utf-8") == BOX_LINE


def test_set_class_names_clamps_out_of_range_active_class(qapp):
    state = LabelerState()
    state.set_class_names(["PET", "PP", "LDPE"])
    state.set_active_class(2)

    seen: list[int] = []
    state.active_class_changed.connect(seen.append)

    state.set_class_names(["PET"])

    assert state.active_class == 0
    assert seen == [0]


def test_set_class_names_keeps_valid_active_class(qapp):
    state = LabelerState()
    state.set_class_names(["PET", "PP", "LDPE"])
    state.set_active_class(1)

    seen: list[int] = []
    state.active_class_changed.connect(seen.append)

    state.set_class_names(["PET", "PP", "LDPE", "PS"])

    assert state.active_class == 1
    assert seen == []
