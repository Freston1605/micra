"""Pack or preflight the directory-based YOLO dataset used for the study."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import yaml

from polyx.core.data.yolo import SPLIT_NAMES, DatasetDeclaration
from polyx.core.errors import CodedFailure
from polyx.core.i18n import _

from .export_renamed_dataset import (
    DatasetProblem,
    ExportError,
    PairingProblem,
    manifest_tables,
    paired_files,
)


def _check_backslashes(names: Iterable[str]) -> None:
    count = 0
    sample = []
    for name in names:
        if "\\" in name:
            count += 1
            if len(sample) < 5:
                sample.append(repr(name))
    if count:
        raise DatasetProblem(
            _("%(count)s paths contain a literal backslash. Sample: %(sample)s")
            % {"count": count, "sample": ", ".join(sample)}
        )


def _expected_folds(manifest: Path) -> dict[str, str]:
    tables = manifest_tables(manifest, "PLATE_GROUPS", "SPLIT_GROUPS")
    plates, folds = tables["PLATE_GROUPS"], tables["SPLIT_GROUPS"]
    expected: dict[str, str] = {}
    for split, groups in folds.items():
        if split not in SPLIT_NAMES or not groups or any(not plates.get(group) for group in groups):
            raise ExportError(_("Invalid fold in manifest: %(split)s") % {"split": split})
        for group in groups:
            for stem in plates[group]:
                if stem in expected:
                    raise ExportError(_("Repeated image in manifest: %(stem)s") % {"stem": stem})
                expected[stem] = split
    if not expected:
        raise ExportError(_("The manifest declares no images."))
    return expected


def _verify_folds(actual: dict[str, set[str]], manifest: Path) -> None:
    expected = _expected_folds(manifest)
    # Compare membership by fold, including when one stem appears in several folds.
    for stem, split in sorted(expected.items()):
        found = actual.get(stem)
        if found is not None and found != {split}:
            raise DatasetProblem(
                _(
                    "Study manifest fold conflict for %(stem)s: expected %(expected)s, found %(found)s"
                )
                % {"stem": stem, "expected": split, "found": ", ".join(sorted(found))}
            )
    missing = sorted(expected.keys() - actual.keys())
    if missing:
        stem = missing[0]
        raise DatasetProblem(
            _("Study manifest required image missing: %(split)s/%(stem)s (%(count)s missing)")
            % {"split": expected[stem], "stem": stem, "count": len(missing)}
        )
    extra = sorted(actual.keys() - expected.keys())
    if extra:
        raise DatasetProblem(
            _("Image absent from study manifest: %(stem)s (%(count)s unexpected)")
            % {"stem": extra[0], "count": len(extra)}
        )


def _plan(root: Path, manifest: Path | None) -> tuple[dict, dict[str, Path]]:
    if not root.is_dir():
        raise ExportError(_("Dataset folder missing: %(path)s") % {"path": root})
    # as_posix translates only real path separators. A backslash within a Linux
    # path component survives that conversion.
    _check_backslashes(path.relative_to(root).as_posix() for path in root.rglob("*"))
    path = next(
        (root / name for name in ("dataset.yaml", "data.yaml") if (root / name).is_file()),
        None,
    )
    if path is None or not path.resolve().is_relative_to(root):
        raise ExportError(_("No dataset.yaml or data.yaml inside %(path)s") % {"path": root})
    declaration = DatasetDeclaration.load(path)
    if not declaration.names:
        raise ExportError(_("The dataset declaration names no classes."))

    # Keep metadata and image names intact. Only paths have to be relocated.
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["path"] = "."
    members: dict[str, Path] = {}
    actual: dict[str, set[str]] = {}
    directories: dict[str, tuple[Path, tuple[Path, ...]]] = {}
    for split in SPLIT_NAMES:
        source = declaration.split(split)
        if source is None:
            continue
        directory = source.path.resolve()
        if not directory.is_dir() or directory.parent != root / "images":
            raise DatasetProblem(
                _("Split %(split)s must be an existing directory directly under %(path)s.")
                % {"split": split, "path": root / "images"}
            )
        payload[split] = directory.relative_to(root).as_posix()
        images = tuple(image for image in source.images() if image.is_file())
        if any(image.parent != directory for image in images):
            raise DatasetProblem(
                _("Nested image paths are unsupported in split %(split)s.") % {"split": split}
            )
        directories[split] = directory, images
        for image in images:
            actual.setdefault(image.stem, set()).add(split)

    if manifest is not None:
        _verify_folds(actual, manifest)
    if not directories or any(not images for _, images in directories.values()):
        raise DatasetProblem(_("Every declared split must contain images."))

    for split, (directory, images) in directories.items():
        labels = root / "labels" / directory.name
        for image, label in paired_files(iter(images), labels, split):
            for member in (image, label):
                if not member.resolve().is_relative_to(root):
                    raise DatasetProblem(
                        _("Dataset file points outside the source: %(path)s") % {"path": member}
                    )
                members[member.relative_to(root).as_posix()] = member
    plate_groups = payload.get("plate_groups")
    if isinstance(plate_groups, str):
        sidecar = (declaration.root / plate_groups).resolve()
        if not sidecar.is_relative_to(root) or not sidecar.is_file():
            raise DatasetProblem(
                _("The plate_groups file must exist inside the source dataset: %(path)s")
                % {"path": sidecar}
            )
        relative = sidecar.relative_to(root).as_posix()
        if relative in {"dataset.yaml", "data.yaml"}:
            raise DatasetProblem(_("The plate_groups file must be separate from the declaration."))
        payload["plate_groups"] = relative
        members[relative] = sidecar
    return payload, members


def _pack(out: Path, payload: dict, members: dict[str, Path]) -> None:
    # Exclusive creation preserves an existing archive. Remove our incomplete
    # file on failure, even when the ZIP fails while closing its directory.
    with out.open("xb") as stream:
        try:
            with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
                archive.writestr("data/dataset.yaml", yaml.safe_dump(payload, allow_unicode=True))
                for name, path in sorted(members.items()):
                    archive.write(path, f"data/{name}")
        except BaseException:
            stream.close()
            out.unlink()
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=_("Pack or check a YOLO dataset for transport."))
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("pack", "check"):
        action = commands.add_parser(command)
        action.add_argument("--root", type=Path, required=True)
        authority = action.add_mutually_exclusive_group(required=True)
        authority.add_argument(
            "--manifest", type=Path, help=_("Independently obtained study split manifest.")
        )
        authority.add_argument(
            "--legacy", action="store_true", help=_("Check the layout without study verification.")
        )
        if command == "pack":
            action.add_argument("--out", type=Path, required=True)
    commands.add_parser("check-zip").add_argument("archive", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "check-zip":
            with ZipFile(args.archive) as archive:
                # ZipInfo.filename can normalize separators on Windows.
                _check_backslashes(member.orig_filename for member in archive.infolist())
            print(_("ZIP member names contain no literal backslashes."))
            return 0
        root = args.root.resolve()
        if args.command == "pack" and args.out.resolve().is_relative_to(root):
            raise ExportError(_("The output ZIP must be outside the source dataset."))
        payload, members = _plan(root, args.manifest)
        if args.command == "pack":
            _pack(args.out, payload, members)
            print(_("Archive written: %(path)s") % {"path": args.out})
        if args.legacy:
            print(_("Dataset layout checked (study folds unverified)."))
        else:
            print(_("Dataset layout and study manifest folds verified."))
    except (DatasetProblem, BadZipFile) as exc:
        print(exc, file=sys.stderr)
        return 1
    except PairingProblem as exc:
        print(exc.display(), file=sys.stderr)
        return 1
    except CodedFailure as exc:
        print(exc.display(), file=sys.stderr)
        return 2
    except (OSError, ExportError, yaml.YAMLError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
