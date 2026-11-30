"""Exercise the dataset transport commands against synthetic files."""

import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml
from tools.data import split_manifest
from tools.data.dataset_transport import _expected_folds

from tests.conftest import split_dataset


@pytest.fixture
def transport(tmp_path):
    root = split_dataset(
        tmp_path / "source",
        {"train": {"Plate (é)": ""}, "val": {"Plate 2": ""}},
        names=("PET",),
        data_yaml=True,
    )
    authority = tmp_path / "manifest.py"
    authority.write_text(
        'PLATE_GROUPS = {"a": ["Plate (é)"], "b": ["Plate 2"]}\n'
        'SPLIT_GROUPS = {"train": ["a"], "val": ["b"]}\n'
        'raise RuntimeError("manifest must be read as data")\n',
        encoding="utf-8",
    )

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "tools.data.dataset_transport", *map(str, args)],
            env={**os.environ, "POLYX_LOCALE": "en"},
            capture_output=True,
            text=True,
            check=False,
        )

    return root, authority, run


def test_archive_round_trip(transport, tmp_path):
    root, authority, run = transport
    (root / "images" / "train" / "discard.npy").write_bytes(b"unused")
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    archive = tmp_path / "dataset.zip"
    result = run("pack", "--root", root, "--manifest", authority, "--out", archive)
    assert result.returncode == 0, result.stderr

    extracted = tmp_path / "extracted"
    with ZipFile(archive) as payload:
        assert payload.namelist() == [
            "data/dataset.yaml",
            "data/images/train/Plate (é).png",
            "data/images/val/Plate 2.png",
            "data/labels/train/Plate (é).txt",
            "data/labels/val/Plate 2.txt",
        ]
        result = run("check-zip", archive)
        assert result.returncode == 0, result.stderr
        payload.extractall(extracted)
    data = extracted / "data"
    for relative, content in before.items():
        if relative.suffix in {".png", ".txt"}:
            assert (data / relative).read_bytes() == content
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    result = run("check", "--root", data, "--manifest", authority)
    assert result.returncode == 0, result.stderr


def test_archive_reports_raw_backslashes(transport, tmp_path):
    _, _, run = transport
    archive = tmp_path / "broken.zip"
    with ZipFile(archive, "w") as payload:
        for index in range(10):
            payload.writestr(f"data/images/train/plate{index}.png", b"x")
    archive.write_bytes(
        archive.read_bytes().replace(b"data/images/train/", b"data\\images\\train\\")
    )
    result = run("check-zip", archive)
    assert result.returncode == 1
    assert "literal backslash" in result.stderr
    assert "10" in result.stderr
    assert "plate9" not in result.stderr


@pytest.mark.skipif(os.name == "nt", reason="Windows reserves backslash as a path separator")
def test_extracted_tree_reports_literal_backslashes(transport):
    root, _, run = transport
    (root / "images\\train\\broken.png").write_bytes(b"x")
    result = run("check", "--root", root, "--legacy")
    assert result.returncode == 1
    assert "literal backslash" in result.stderr


def test_check_rejects_fold_conflict(transport):
    root, authority, run = transport
    declaration = root / "data.yaml"
    declaration.write_text(
        "path: .\ntrain: images/val\nval: images/train\nnames: [PET]\n", encoding="utf-8"
    )
    result = run("check", "--root", root, "--manifest", authority)
    assert result.returncode == 1
    assert "manifest fold conflict" in result.stderr


def test_check_rejects_missing_required_image(transport):
    root, authority, run = transport
    (root / "images" / "val" / "Plate 2.png").unlink()
    result = run("check", "--root", root, "--manifest", authority)
    assert result.returncode == 1
    assert "required image missing" in result.stderr


def test_check_requires_explicit_legacy_mode(transport):
    root, _, run = transport
    assert run("check", "--root", root).returncode == 2
    result = run("check", "--root", root, "--legacy")
    assert result.returncode == 0, result.stderr
    assert "study folds unverified" in result.stdout


def test_checked_in_manifest_matches_split_tool():
    assert _expected_folds(Path(split_manifest.__file__)) == {
        stem: split for split, stems in split_manifest.SPLIT_IMAGES.items() for stem in stems
    }


@pytest.mark.parametrize("as_file", [False, True])
def test_pack_preserves_declared_plate_groups(transport, tmp_path, as_file):
    root, authority, run = transport
    declaration = root / "data.yaml"
    payload = yaml.safe_load(declaration.read_text(encoding="utf-8"))
    group_data = {"Plate (é)": "a", "Plate 2": "b"}
    sidecar = root / "groups.yaml"
    if as_file:
        sidecar.write_text(yaml.safe_dump(group_data), encoding="utf-8")
    payload["plate_groups"] = str(sidecar) if as_file else group_data
    declaration.write_text(yaml.safe_dump(payload), encoding="utf-8")

    archive = tmp_path / "dataset.zip"
    result = run("pack", "--root", root, "--manifest", authority, "--out", archive)
    assert result.returncode == 0, result.stderr
    with ZipFile(archive) as packed:
        archived = yaml.safe_load(packed.read("data/dataset.yaml"))
        if as_file:
            assert archived["plate_groups"] == "groups.yaml"
            assert packed.read("data/groups.yaml") == sidecar.read_bytes()
        else:
            assert archived["plate_groups"] == group_data


def test_pack_refuses_missing_labels_without_creating_archive(transport, tmp_path):
    root, authority, run = transport
    (root / "labels" / "val" / "Plate 2.txt").unlink()
    archive = tmp_path / "dataset.zip"
    result = run("pack", "--root", root, "--manifest", authority, "--out", archive)
    assert result.returncode == 1
    assert "missing label for val/Plate 2.png" in result.stderr
    assert not archive.exists()
