"""Eligibility of a resolved box image: a label file must exist.

The ticket is about the difference between a reviewed negative and an image
nobody has reviewed. An explicit empty label file is the first: the image
stays in the evaluator's ground truth with zero annotations. A missing label
file anywhere the codec searches is the second: the audit refuses the dataset
and the evaluator must not silently number it as background.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from polyx.core.data import DatasetDeclaration, write_declaration
from polyx.pipeline.dataset import dataset_fingerprint, resolve_box_dataset
from polyx.pipeline.errors import PipelineError
from tests.conftest import PET_BOX, box_dataset, write_image


def test_ground_truth_contains_only_eligible_images(tmp_path: Path):
    """The evaluator's denominator is the images that have a label file."""
    dataset = resolve_box_dataset(
        box_dataset(
            tmp_path / "dataset",
            val={"val_boxed": f"{PET_BOX}\n", "val_unlabelled": None},
        ),
        "val",
    )

    ground_truth = dataset.ground_truth("val")

    assert [image["file_name"] for image in ground_truth["images"]] == ["val_boxed.png"]
    assert [image["id"] for image in ground_truth["images"]] == [0]
    assert [annotation["image_id"] for annotation in ground_truth["annotations"]] == [0]
    # The unlabelled image is still resolved and fingerprinted: the audit has
    # to see it and refuse the execution.
    assert [image.path.name for image in dataset.splits["val"]] == [
        "val_boxed.png",
        "val_unlabelled.png",
    ]


def test_an_explicitly_empty_label_stays_a_true_negative(tmp_path: Path):
    """A reviewed negative is an image with an empty label and no annotations."""
    dataset = resolve_box_dataset(
        box_dataset(
            tmp_path / "dataset",
            val={"val_boxed": f"{PET_BOX}\n", "val_cleared": ""},
        ),
        "val",
    )

    ground_truth = dataset.ground_truth("val")

    assert [image["file_name"] for image in ground_truth["images"]] == [
        "val_boxed.png",
        "val_cleared.png",
    ]
    cleared = next(
        image for image in ground_truth["images"] if image["file_name"] == "val_cleared.png"
    )
    assert cleared["id"] == 1
    assert not [
        annotation
        for annotation in ground_truth["annotations"]
        if annotation["image_id"] == cleared["id"]
    ]
    assert [image.path.name for image in dataset.eligible_images("val")] == [
        "val_boxed.png",
        "val_cleared.png",
    ]


def test_audit_refuses_an_image_without_a_label_file(tmp_path: Path):
    """The same dataset the evaluator filters is refused by the preflight audit."""
    dataset = resolve_box_dataset(
        box_dataset(
            tmp_path / "dataset",
            val={"val_boxed": f"{PET_BOX}\n", "val_unlabelled": None},
        ),
        "val",
    )

    audit = dataset.audit()

    assert not audit.ok
    findings = [finding for finding in audit.findings if finding.code == "images_without_labels"]
    assert [
        (finding.parameters["split"], finding.parameters["images"]) for finding in findings
    ] == [("val", ["val_unlabelled.png"])]


def test_a_fully_labelled_dataset_keeps_its_ground_truth(tmp_path: Path):
    """Filtering out absent labels must not change a dataset that has none."""
    dataset = resolve_box_dataset(
        box_dataset(
            tmp_path / "dataset",
            val={"val_boxed": f"{PET_BOX}\n", "val_cleared": ""},
        ),
        "val",
    )

    ground_truth = dataset.ground_truth("val")

    assert dataset.audit().ok
    assert [image["file_name"] for image in ground_truth["images"]] == [
        "val_boxed.png",
        "val_cleared.png",
    ]
    assert [annotation["image_id"] for annotation in ground_truth["annotations"]] == [0]


def test_a_plain_folder_keeps_a_same_directory_label_eligible(tmp_path: Path):
    """Without an ``images/`` ancestor, the codec reads the label beside the image.

    That plain-folder location is the one both the audit and the adapter's
    resolved boxes use, so the image is eligible.
    """
    root = tmp_path / "plain"
    for value, split in enumerate(("train", "val")):
        image = write_image(root / split / f"{split}_plate.png", value=value)
        (image.parent / f"{image.stem}.txt").write_text(f"{PET_BOX}\n", encoding="utf-8")
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        "path: .\ntrain: train\nval: val\nnames:\n  0: PET\n  1: PP\n",
        encoding="utf-8",
    )

    dataset = resolve_box_dataset(data_yaml, "val")

    assert len(dataset.splits["val"]) == 1
    assert all(image.is_eligible for image in dataset.splits["val"])
    assert dataset.audit().ok
    assert [image["file_name"] for image in dataset.ground_truth("val")["images"]] == [
        "val_plate.png"
    ]


def test_a_split_layout_same_directory_label_is_eligible(tmp_path: Path):
    """A warned legacy label beside a split image is annotated data, not background."""
    root = tmp_path / "dataset"
    for value, split in enumerate(("train", "val")):
        image = write_image(root / "images" / split / f"{split}_plate.png", value=value)
        (image.parent / f"{image.stem}.txt").write_text(f"{PET_BOX}\n", encoding="utf-8")
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: PET\n  1: PP\n",
        encoding="utf-8",
    )

    dataset = resolve_box_dataset(data_yaml, "val")

    assert len(dataset.splits["val"]) == 1
    assert all(image.is_eligible for image in dataset.splits["val"])
    assert dataset.audit().ok
    assert [image["file_name"] for image in dataset.ground_truth("val")["images"]] == [
        "val_plate.png"
    ]


def test_a_plain_folder_nested_label_is_eligible(tmp_path: Path):
    """The codec's warned nested legacy location is resolved, not treated as absent."""
    root = tmp_path / "plain"
    for value, split in enumerate(("train", "val")):
        image = write_image(root / split / f"{split}_plate.png", value=value)
        labels = image.parent / "labels"
        labels.mkdir()
        (labels / f"{image.stem}.txt").write_text(f"{PET_BOX}\n", encoding="utf-8")
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        "path: .\ntrain: train\nval: val\nnames:\n  0: PET\n  1: PP\n",
        encoding="utf-8",
    )

    dataset = resolve_box_dataset(data_yaml, "val")

    assert len(dataset.splits["val"]) == 1
    assert all(image.is_eligible for image in dataset.splits["val"])
    assert dataset.audit().ok
    assert [image["file_name"] for image in dataset.ground_truth("val")["images"]] == [
        "val_plate.png"
    ]


def test_an_unlabelled_image_sorting_first_does_not_shift_ground_truth_ids(tmp_path: Path):
    """The eligible image is renumbered from zero, not left at its sorted slot."""
    dataset = resolve_box_dataset(
        box_dataset(
            tmp_path / "dataset",
            val={"val_a_unlabelled": None, "val_b_boxed": f"{PET_BOX}\n"},
        ),
        "val",
    )

    audit = dataset.audit()
    assert not audit.ok
    findings = [finding for finding in audit.findings if finding.code == "images_without_labels"]
    assert [
        (finding.parameters["split"], finding.parameters["images"]) for finding in findings
    ] == [("val", ["val_a_unlabelled.png"])]

    ground_truth = dataset.ground_truth("val")
    assert [image["file_name"] for image in ground_truth["images"]] == ["val_b_boxed.png"]
    assert [image["id"] for image in ground_truth["images"]] == [0]
    assert [annotation["image_id"] for annotation in ground_truth["annotations"]] == [0]


def test_validation_paths_are_the_eligible_cohort(tmp_path: Path):
    """Prediction ids and ground truth share one eligible, renumbered cohort."""
    from polyx.pipeline.adapters import PreparedDataset, _YoloDataModule
    from polyx.pipeline.config import Protocol

    yaml_path = box_dataset(
        tmp_path / "dataset",
        val={"val_boxed": f"{PET_BOX}\n", "val_cleared": ""},
    )
    dataset = resolve_box_dataset(yaml_path, "val")
    prepared = PreparedDataset(
        data_yaml=yaml_path,
        ground_truth=dataset.ground_truth("val"),
        audit=dataset.audit(),
        hashes=dataset.hashes,
        class_names=dataset.class_names,
        source_kind="yolo_boxes",
        source_path=yaml_path,
        resolved_boxes=dataset,
    )
    loader = _YoloDataModule(dataset=prepared, cfg=None, protocol=Protocol()).val_dataloader()

    assert [Path(item["path"]) for item in loader.dataset] == [
        image.path for image in dataset.eligible_images("val")
    ]
    assert [item["image_id"] for item in loader.dataset] == [0, 1]


@pytest.mark.parametrize("first, second", [("train", "val"), ("val", "test")])
def test_same_bytes_in_different_folds_are_refused(tmp_path: Path, first: str, second: str):
    yaml_path = box_dataset(
        tmp_path,
        test={"test_boxed": f"{PET_BOX}\n"},
    )
    source = tmp_path / "images" / first / f"{first}_boxed.png"
    target = tmp_path / "images" / second / f"{second}_boxed.png"
    shutil.copyfile(source, target)

    with pytest.raises(PipelineError) as error:
        resolve_box_dataset(yaml_path, "val")

    assert error.value.code == "dataset.image_bytes_in_two_splits"
    assert (error.value.parameters["first"], error.value.parameters["second"]) == (first, second)


def test_same_bytes_within_a_fold_are_allowed(tmp_path: Path):
    yaml_path = box_dataset(tmp_path, train={"a": "", "b": ""})
    train = tmp_path / "images" / "train"
    shutil.copyfile(train / "a.png", train / "b.png")

    dataset = resolve_box_dataset(yaml_path, "val")

    assert len(dataset.splits["train"]) == 2
    assert dataset.splits["train"][0].sha256 == dataset.splits["train"][1].sha256
    assert dataset.splits["train"][0].sha256 != dataset.splits["val"][0].sha256


def _grouped_yaml(tmp_path: Path, csv_text: str) -> Path:
    yaml_path = box_dataset(tmp_path / "plates")
    declaration = yaml_path.read_text(encoding="utf-8")
    yaml_path.unlink()
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text(
        declaration.replace("path: .", "path: plates") + "plate_groups: groups.csv\n",
        encoding="utf-8",
    )
    (tmp_path / "plates" / "groups.csv").write_text(csv_text, encoding="utf-8")
    return yaml_path


_GROUPS = "image_path,plate_group\nimages/train/train_boxed.png,A\nimages/val/val_boxed.png,B\n"


def test_distinct_images_in_one_plate_cannot_cross_folds(tmp_path: Path):
    yaml_path = _grouped_yaml(tmp_path, _GROUPS.replace(".png,B", ".png,A"))

    with pytest.raises(PipelineError) as error:
        resolve_box_dataset(yaml_path, "val")

    assert error.value.code == "dataset.plate_group_in_two_splits"


@pytest.mark.parametrize(
    "csv_text",
    [
        _GROUPS.replace("plate_group", "group"),
        _GROUPS.split("images/val")[0],
        _GROUPS + "images/train/train_boxed.png,A\n",
        _GROUPS.replace("images/train", "../images/train"),
        _GROUPS.replace(".png,A", ".png,"),
        _GROUPS.replace("plate_group", "plate_group,split")
        .replace(".png,A", ".png,A,val")
        .replace(".png,B", ".png,B,val"),
        _GROUPS.replace("plate_group", "plate_group,group_source")
        .replace(".png,A", ".png,A,manifest")
        .replace(".png,B", ".png,B,filename"),
    ],
)
def test_invalid_or_unknown_group_membership_is_refused(tmp_path: Path, csv_text: str):
    yaml_path = _grouped_yaml(tmp_path, csv_text)

    with pytest.raises(PipelineError, match="plate_groups") as error:
        resolve_box_dataset(yaml_path, "val")

    assert error.value.code == "dataset.invalid_plate_groups"


def test_group_map_round_trips_and_its_bytes_bind_the_fingerprint(tmp_path: Path):
    yaml_path = _grouped_yaml(tmp_path, _GROUPS)
    written_yaml = tmp_path / "rewritten.yaml"
    write_declaration(DatasetDeclaration.load(yaml_path), written_yaml)
    assert DatasetDeclaration.load(written_yaml).plate_groups == tmp_path / "plates/groups.csv"
    first = resolve_box_dataset(written_yaml, "val")
    assert all(finding.code != "plate_disjointness_unknown" for finding in first.audit().findings)

    (tmp_path / "plates/groups.csv").write_text(
        _GROUPS.replace(".png,B", ".png,C"), encoding="utf-8"
    )
    second = resolve_box_dataset(written_yaml, "val")

    assert dataset_fingerprint(first.hashes) != dataset_fingerprint(second.hashes)
    assert set(first.hashes) == set(second.hashes)


def test_inventory_membership_can_name_multiple_images_from_one_plate_in_a_fold(tmp_path: Path):
    yaml_path = _grouped_yaml(
        tmp_path,
        "image_path,plate_group,group_source,split\n"
        "images/train/train_boxed.png,A,manifest,train\n"
        "images/train/another.png,A,manifest,train\n"
        "images/val/val_boxed.png,B,curated,val\n",
    )
    write_image(tmp_path / "plates/images/train/another.png", value=8)

    dataset = resolve_box_dataset(yaml_path, "val")

    assert len(dataset.splits["train"]) == 2
    assert dataset.plate_groups_checked


def test_a_symlink_image_alias_requires_its_own_membership(tmp_path: Path):
    yaml_path = _grouped_yaml(tmp_path, _GROUPS)
    alias = tmp_path / "plates/images/train/alias.png"
    alias.symlink_to("train_boxed.png")

    with pytest.raises(PipelineError) as error:
        resolve_box_dataset(yaml_path, "val")

    assert error.value.code == "dataset.invalid_plate_groups"


@pytest.mark.parametrize("value", ["null", "../groups.csv", "[]", "absent.csv"])
def test_an_invalid_declared_plate_csv_is_refused(tmp_path: Path, value: str):
    yaml_path = _grouped_yaml(tmp_path, _GROUPS)
    source = yaml_path.read_text(encoding="utf-8")
    yaml_path.write_text(source.replace("groups.csv", value), encoding="utf-8")

    with pytest.raises(PipelineError) as error:
        resolve_box_dataset(yaml_path, "val")

    assert error.value.code == "dataset.invalid_plate_groups"


@pytest.mark.parametrize("entry", ["prepare", "holdout", "campaign"])
def test_entry_points_refuse_a_plate_shared_with_test(tmp_path: Path, entry: str):
    from polyx.pipeline.adapters import YoloDetectionAdapter
    from polyx.pipeline.config import load_config
    from polyx.pipeline.dataset import validate_campaign_cohort
    from polyx.pipeline.heldout import _box_cohort

    yaml_path = box_dataset(tmp_path, test={"test_boxed": f"{PET_BOX}\n"})
    with yaml_path.open("a", encoding="utf-8") as stream:
        stream.write("plate_groups: groups.csv\n")
    (tmp_path / "groups.csv").write_text(
        _GROUPS + "images/test/test_boxed.png,B\n", encoding="utf-8"
    )

    with pytest.raises(PipelineError) as error:
        if entry == "prepare":
            config = load_config([f"data_yaml={yaml_path}", f"output_dir={tmp_path / 'execution'}"])
            YoloDetectionAdapter().prepare(config)
        elif entry == "holdout":
            _box_cohort(yaml_path)
        else:
            validate_campaign_cohort(yaml_path, tmp_path / "unused-coco", "val")

    assert error.value.code == "dataset.plate_group_in_two_splits"


def test_legacy_dataset_reports_unknown_plate_disjointness_without_new_hashes(tmp_path: Path):
    dataset = resolve_box_dataset(box_dataset(tmp_path), "val")

    assert dataset.audit().ok
    assert any(finding.code == "plate_disjointness_unknown" for finding in dataset.audit().findings)
    assert set(dataset.hashes) == {
        "data.yaml",
        "images/train/train_boxed.png",
        "images/val/val_boxed.png",
        "labels/train/train_boxed.txt",
        "labels/val/val_boxed.txt",
    }
