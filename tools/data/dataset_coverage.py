"""Summarize verified inventory artifacts without opening the dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

from inventory_dataset import (
    COLUMNS_IMAGES,
    COLUMNS_PLATES,
    SCHEMA_VERSION,
    SPLIT_KEYS,
    _derive_sample_type,
)

from polyx.core.i18n import _

CLASS_NAMES = ("PET", "PP", "LDPE")
BOX_COLUMNS = tuple(f"boxes_{name.lower()}" for name in CLASS_NAMES)
SAMPLE_TYPES = ("laboratory_mixture", "laboratory_pure_plate", "sediment", "unknown")


class CoverageError(ValueError):
    """The inputs cannot support a coverage report."""


def _require(condition, message):
    if not condition:
        raise CoverageError(message)


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _verified_bytes(path, expected, message):
    content = path.read_bytes()
    _require(_is_digest(expected) and hashlib.sha256(content).hexdigest() == expected, message)
    return content


def _csv_rows(content, columns):
    reader = csv.DictReader(io.StringIO(content.decode("utf-8"), newline=""), strict=True)
    header = reader.fieldnames or []
    _require(len(header) == len(columns) and set(header) == set(columns), "invalid CSV header")
    for row in reader:
        _require(None not in row and None not in row.values(), "invalid CSV row")
        yield row


def _unique_json_object(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate version record field")
    return result


def _verify_version(directory, fingerprint, version_sha):
    content = _verified_bytes(
        directory / "dataset-version.json", version_sha, "version record digest mismatch"
    )
    version = json.loads(content, object_pairs_hook=_unique_json_object)
    _require(
        isinstance(version, dict)
        and type(version.get("schema_version")) is int
        and version["schema_version"] == SCHEMA_VERSION,
        "unsupported inventory schema",
    )
    _require(
        _is_digest(fingerprint) and version.get("fingerprint") == fingerprint,
        "fingerprint mismatch",
    )
    _require(isinstance(version.get("problems"), list), "invalid inventory problems field")
    _require(not version["problems"], "inventory reported problems")
    _require(
        version.get("class_names") == {str(index): name for index, name in enumerate(CLASS_NAMES)},
        "unexpected class mapping",
    )
    return version


def _count(row, column):
    value = row[column]
    _require(re.fullmatch(r"0|[1-9][0-9]*", value) is not None, "invalid inventory count")
    return int(value)


def _identifier(value):
    return bool(value) and value == value.strip() and value.isprintable()


def _validate_rows(images, plates):
    members = defaultdict(list)
    paths = set()
    image_splits = {}
    identified_groups = {}
    digest_counts = Counter(image["image_sha256"] for image in images)
    for image in images:
        group = image["plate_group"]
        digest = image["image_sha256"]
        split = image["split"]
        path = image["image_path"]
        _require(
            split in SPLIT_KEYS
            and _identifier(group)
            and image["group_source"] in {"manifest", "filename"}
            and _identifier(path)
            and path not in paths
            and _identifier(image["label_path"])
            and _is_digest(digest)
            and image["image_id"] == digest[:16]
            and _is_digest(image["label_sha256"])
            and image["annotation_status"] == "paired",
            "invalid image identity, grouping or annotation status",
        )
        paths.add(path)
        expected_duplicate_group = digest[:12] if digest_counts[digest] > 1 else ""
        _require(image["duplicate_group"] == expected_duplicate_group, "invalid duplicate group")
        if image["group_source"] == "manifest":
            _require(
                identified_groups.setdefault(digest, group) == group,
                "duplicate image has conflicting plate groups",
            )
        else:
            _require(
                group in {Path(path).stem, PureWindowsPath(path).stem},
                "invalid filename plate group",
            )
        _require(image_splits.setdefault(digest, split) == split, "duplicate image across splits")
        _require(
            sum(_count(image, column) for column in BOX_COLUMNS) == _count(image, "boxes_total"),
            "inconsistent image totals",
        )
        members[group].append(image)
    _require(bool(images), "empty inventory")

    by_group = {}
    for plate in plates:
        group = plate["plate_group"]
        _require(group in members and group not in by_group, "missing or duplicate plate group")
        _require(not plate["sample_id"], "embedded sample IDs are unsupported")
        _require(
            (plate["sample_type"], plate["spike_status"], plate["provenance_source"])
            == _derive_sample_type(group),
            "invalid plate provenance",
        )
        captures = members[group]
        _require(
            all(
                image["split"] == plate["split"] and image["group_source"] == plate["group_source"]
                for image in captures
            ),
            "inconsistent plate grouping",
        )
        _require(
            _count(plate, "image_count") == len(captures)
            and all(
                _count(plate, column) == sum(_count(image, column) for image in captures)
                for column in BOX_COLUMNS
            ),
            "inconsistent plate totals",
        )
        by_group[group] = plate
    _require(by_group.keys() == members.keys(), "missing plate group")
    return by_group


def _split_summary(images, plates):
    summary = {}
    for split in SPLIT_KEYS:
        captures = [image for image in images if image["split"] == split]
        if not captures:
            continue
        groups = {image["plate_group"] for image in captures}
        summary[split] = {
            "images": len(captures),
            "plate_groups": len(groups),
            "sample_types": sorted({plates[group]["sample_type"] for group in groups}),
            "boxes": {
                name: sum(_count(image, column) for image in captures)
                for name, column in zip(CLASS_NAMES, BOX_COLUMNS, strict=True)
            },
        }
    return summary


def _verify_summary(version, images, plates):
    totals = version.get("totals")
    expected = {
        "images": len(images),
        "plate_groups": len(plates),
        "boxes": sum(_count(image, "boxes_total") for image in images),
        "images_without_label": 0,
        "images_with_gps_metadata": sum(image["has_gps_metadata"] == "true" for image in images),
        "duplicate_groups": len({image["duplicate_group"] for image in images} - {""}),
    }
    # JSON booleans and floating-point numbers must not stand in for counts.
    _require(
        isinstance(totals, dict)
        and all(
            type(totals.get(key)) is int and totals[key] == count for key, count in expected.items()
        )
        and json.dumps(version.get("splits"), sort_keys=True)
        == json.dumps(_split_summary(images, plates), sort_keys=True),
        "inconsistent version totals",
    )


def _load_events(path, digest, plates):
    if path is None:
        return {}
    data = _verified_bytes(path, digest, "event mapping digest mismatch")
    events = {}
    splits = {}
    for row in _csv_rows(data, ("plate_group", "collection_event_id")):
        group = row["plate_group"]
        event = row["collection_event_id"]
        _require(
            group in plates
            and plates[group]["group_source"] == "manifest"
            and group not in events
            and _identifier(event),
            "invalid event mapping row",
        )
        split = plates[group]["split"]
        _require(splits.setdefault(event, split) == split, "collection event crosses splits")
        events[group] = event
    return events


def _support(images, events):
    known_plates = Counter(
        image["plate_group"] for image in images if image["group_source"] == "manifest"
    )
    known_events = {events[group] for group in known_plates if group in events}
    return {
        "identified_plates": len(known_plates),
        "collection_events": len(known_events),
        "images_without_identified_plate": len(images) - sum(known_plates.values()),
        "images_without_collection_event": sum(
            image["plate_group"] not in events for image in images
        ),
    }, known_plates


def _aggregate(images, plates, events):
    support, _ = _support(images, events)
    groups = {image["plate_group"] for image in images}
    classes = {}
    for name, column in zip(CLASS_NAMES, BOX_COLUMNS, strict=True):
        positive = []
        total_boxes = 0
        plate_boxes = Counter()
        for image in images:
            boxes = _count(image, column)
            if boxes:
                positive.append(image)
                total_boxes += boxes
                if image["group_source"] == "manifest":
                    plate_boxes[image["plate_group"]] += boxes
        class_support, plate_counts = _support(positive, events)
        top = max(plate_counts.values(), default=0)
        top_plate_boxes = max(plate_boxes.values(), default=None)
        classes[name] = {
            "positive_images": len(positive),
            **class_support,
            "top_plate_positive_images": top,
            "top_plate_share": top / len(positive) if plate_counts else None,
            "total_boxes": total_boxes,
            "top_plate_boxes": top_plate_boxes,
            "top_plate_box_share": (
                top_plate_boxes / total_boxes if top_plate_boxes is not None else None
            ),
        }
    return {
        "images": len(images),
        "zero_box_images": sum(image["boxes_total"] == "0" for image in images),
        "inventory_plate_groups": len(groups),
        "groups_without_identified_plate": sum(
            plates[group]["group_source"] != "manifest" for group in groups
        ),
        "identified_plates_without_collection_event": sum(
            plates[group]["group_source"] == "manifest" and group not in events for group in groups
        ),
        "additional_byte_identical_images": len(images)
        - len({image["image_sha256"] for image in images}),
        "provenance_sources": dict(Counter(plates[group]["provenance_source"] for group in groups)),
        **support,
        "classes": classes,
    }


def _report(args):
    directory = args.inventory_dir
    version = _verify_version(directory, args.fingerprint, args.version_sha256)
    files = version.get("files")
    _require(isinstance(files, dict), "missing table digests")
    tables = []
    for name, columns in (("images.csv", COLUMNS_IMAGES), ("plates.csv", COLUMNS_PLATES)):
        content = _verified_bytes(directory / name, files.get(name), "table digest mismatch")
        tables.append(list(_csv_rows(content, columns)))
    images, plate_rows = tables
    plates = _validate_rows(images, plate_rows)
    _verify_summary(version, images, plates)
    events = _load_events(args.events, args.events_sha256, plates)

    splits = {}
    for split in SPLIT_KEYS:
        captures = [image for image in images if image["split"] == split]
        splits[split] = _aggregate(captures, plates, events)
        splits[split]["sample_types"] = {
            sample_type: _aggregate(
                [
                    image
                    for image in captures
                    if plates[image["plate_group"]]["sample_type"] == sample_type
                ],
                plates,
                events,
            )
            for sample_type in SAMPLE_TYPES
        }
    return {
        "schema_version": 1,
        "fingerprint": args.fingerprint,
        "version_sha256": args.version_sha256,
        "events_sha256": args.events_sha256,
        "top_plate_share_denominator": "all_class_positive_images_in_stratum",
        "top_plate_box_share_denominator": "all_class_boxes_in_stratum",
        "identified_plate_source": "explicit_inventory_group_assignment",
        "sample_type_provenance": {"filename": "inferred_from_name", "unknown": "unassigned"},
        "collection_event_source": "external_mapping" if args.events is not None else "unassigned",
        "minimum_sample_target": {"status": "insufficient_evidence", "value": None},
        "splits": splits,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=_("Summarize a verified dataset inventory as JSON.")
    )
    parser.add_argument("--inventory-dir", required=True, type=Path)
    parser.add_argument("--fingerprint", required=True)
    parser.add_argument("--version-sha256", required=True)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--events-sha256")
    args = parser.parse_args(argv)
    if (args.events is None) != (args.events_sha256 is None):
        parser.error(_("Supply the event mapping and its SHA-256 together."))
    try:
        report = _report(args)
    except CoverageError as exc:
        # Diagnostic codes are static English machine metadata.
        print(f"coverage_error: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, csv.Error):
        print(_("Could not read or parse the coverage inputs."), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
