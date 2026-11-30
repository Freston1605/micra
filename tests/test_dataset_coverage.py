"""Exercise the coverage command with synthetic inventory artifacts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import split_dataset, write_image

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "data"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def inventory(tmp_path, request):
    positive = "0 0.5 0.5 0.2 0.2\n"
    root = split_dataset(
        tmp_path / "private-dataset",
        {
            "train": {
                "capture-a": positive,
                "capture-b": positive,
                "capture-c": positive * 4,
                "capture-d": positive,
                "capture-e": positive * 2,
                "capture-negative": "",
            },
            "val": {"capture-val": ""},
            "test": {"capture-test": "1 0.5 0.5 0.2 0.2\n"},
        },
        names=("PET", "PP", "LDPE"),
        data_yaml=True,
    )
    for index, image in enumerate(sorted((root / "images").glob("*/*.png"))):
        write_image(image, width=64, height=48, value=10 + index)
    if getattr(request, "param", None) == "duplicate":
        train = root / "images" / "train"
        (train / "capture-c.png").write_bytes((train / "capture-a.png").read_bytes())
    groups = tmp_path / "groups.csv"
    groups.write_text(
        "image_id,plate_group\n"
        "capture-a,pet_private-a\n"
        "capture-b,pet_private-a\n"
        "capture-c,pet_private-b\n"
        "capture-d,pet_private-c\n"
        "capture-negative,pet_private-negative\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, TOOLS / "inventory_dataset.py", "--root", root, "--groups", groups],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "IMAGES: 8" in result.stdout
    return root / "inventory"


def _coverage(inventory, *args, version_sha=None, fingerprint=None):
    version = inventory / "dataset-version.json"
    return subprocess.run(
        [
            sys.executable,
            TOOLS / "dataset_coverage.py",
            "--inventory-dir",
            inventory,
            "--fingerprint",
            fingerprint or json.loads(version.read_bytes())["fingerprint"],
            "--version-sha256",
            version_sha or _digest(version),
            *args,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_coverage_counts_support_and_preserves_reviewed_zero_counts(inventory, tmp_path):
    events = tmp_path / "events.csv"
    events.write_text(
        "plate_group,collection_event_id\n"
        "pet_private-a,private-event\n"
        "pet_private-b,private-event\n",
        encoding="utf-8",
    )
    args = ("--events", events, "--events-sha256", _digest(events))
    result = _coverage(inventory, *args)
    assert result.returncode == 0, result.stderr
    assert result.stdout == _coverage(inventory, *args).stdout
    assert all(secret not in result.stdout for secret in ("private", "capture-", str(tmp_path)))
    report = json.loads(result.stdout)
    assert report["version_sha256"] == _digest(inventory / "dataset-version.json")
    assert report["events_sha256"] == _digest(events)
    train = report["splits"]["train"]
    assert train["images"] == 6
    assert train["zero_box_images"] == 1
    assert train["identified_plates"] == 4
    assert train["images_without_identified_plate"] == 1
    assert train["images_without_collection_event"] == 3
    support = train["classes"]["PET"]
    assert support == {
        "positive_images": 5,
        "identified_plates": 3,
        "collection_events": 1,
        "images_without_identified_plate": 1,
        "images_without_collection_event": 2,
        "top_plate_positive_images": 2,
        "top_plate_share": 0.4,
        "total_boxes": 9,
        "top_plate_boxes": 4,
        "top_plate_box_share": 4 / 9,
    }
    pure = train["sample_types"]["laboratory_pure_plate"]
    assert pure["provenance_sources"] == {"filename": 4}
    assert pure["classes"]["PET"]["top_plate_share"] == 0.5
    assert pure["classes"]["PET"]["total_boxes"] == 7
    assert pure["classes"]["PET"]["top_plate_boxes"] == 4
    assert pure["classes"]["PET"]["top_plate_box_share"] == 4 / 7
    unknown = train["sample_types"]["unknown"]
    assert unknown["images"] == 1
    assert unknown["classes"]["PET"]["total_boxes"] == 2
    assert unknown["classes"]["PET"]["top_plate_boxes"] is None
    assert unknown["classes"]["PET"]["top_plate_box_share"] is None
    assert train["classes"]["LDPE"]["positive_images"] == 0
    assert train["classes"]["LDPE"]["top_plate_share"] is None
    assert train["classes"]["LDPE"]["total_boxes"] == 0
    assert train["classes"]["LDPE"]["top_plate_boxes"] is None
    assert train["classes"]["LDPE"]["top_plate_box_share"] is None
    assert report["splits"]["val"]["images"] == 1
    assert report["splits"]["val"]["classes"]["PET"]["identified_plates"] == 0
    assert report["splits"]["test"]["classes"]["PP"]["positive_images"] == 1
    assert report["minimum_sample_target"] == {"status": "insufficient_evidence", "value": None}

    without_events = _coverage(inventory)
    assert without_events.returncode == 0, without_events.stderr
    report_without_events = json.loads(without_events.stdout)
    assert report_without_events["events_sha256"] is None
    assert report_without_events["splits"]["train"]["classes"]["PET"]["collection_events"] == 0


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ("fingerprint", "fingerprint"),
        ("table", "table digest"),
        ("resealed", "version record digest"),
        ("group", "plate totals"),
        ("fallback_group", "invalid filename plate group"),
        ("problems", "inventory reported problems"),
        ("sample_id", "embedded sample IDs"),
    ],
)
def test_coverage_refuses_unverified_or_damaged_inventory(inventory, change, diagnostic):
    version_path = inventory / "dataset-version.json"
    original_digest = _digest(version_path)
    version = json.loads(version_path.read_bytes())
    plates = inventory / "plates.csv"
    if change in {"table", "resealed", "group", "sample_id"}:
        contents = plates.read_text(encoding="utf-8")
        if change == "group":
            contents = contents.replace(",train,2,2,0,0,", ",train,3,2,0,0,")
        elif change == "sample_id":
            contents = contents.replace(",manifest,,", ",manifest,private-event,", 1)
        else:
            contents += "\n"
        plates.write_text(contents, encoding="utf-8")
        if change != "table":
            version["files"]["plates.csv"] = _digest(plates)
    if change == "problems":
        version["problems"] = ["private problem details"]
    if change == "fallback_group":
        for name in ("images.csv", "plates.csv"):
            table = inventory / name
            contents = table.read_text(encoding="utf-8")
            table.write_text(
                contents.replace("capture-e,filename", "private-fallback,filename"),
                encoding="utf-8",
            )
            version["files"][name] = _digest(table)
    if change not in {"table", "fingerprint"}:
        version_path.write_text(json.dumps(version), encoding="utf-8")
    result = _coverage(
        inventory,
        version_sha=original_digest if change == "resealed" else None,
        fingerprint="0" * 64 if change == "fingerprint" else None,
    )
    assert result.returncode == 1
    assert not result.stdout
    assert diagnostic in result.stderr
    assert "private" not in result.stderr


@pytest.mark.parametrize("inventory", ["duplicate"], indirect=True)
def test_coverage_rejects_identical_images_assigned_to_distinct_plates(inventory):
    result = _coverage(inventory)
    assert result.returncode == 1
    assert not result.stdout
    assert "duplicate image has conflicting plate groups" in result.stderr


def test_coverage_verifies_external_event_mapping(inventory, tmp_path):
    events = tmp_path / "events.csv"
    events.write_text(
        "plate_group,collection_event_id\npet_private-a,private-event\n",
        encoding="utf-8",
    )
    digest = _digest(events)
    events.write_text(
        events.read_text(encoding="utf-8") + "capture-e,private-event\n", encoding="utf-8"
    )
    edited = _coverage(inventory, "--events", events, "--events-sha256", digest)
    assert edited.returncode == 1
    assert not edited.stdout
    assert "event mapping digest mismatch" in edited.stderr
    fallback = _coverage(inventory, "--events", events, "--events-sha256", _digest(events))
    assert fallback.returncode == 1
    assert not fallback.stdout
    assert "invalid event mapping row" in fallback.stderr
    assert "private" not in fallback.stderr
