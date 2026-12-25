"""Dataset resolution shared by the audit preflight, the evaluator and the adapters.

A headless box execution resolves its inputs once, here: the declared splits,
their images, the boxes each label file holds and one digest over exactly those
bytes. The audit, the evaluator's COCO ground truth, the native training loader
and the resume fingerprint then read that one file list instead of walking the
folder again. Segmentation datasets keep their own path: the canonical COCO
store and its job-time conversion.

The label codec stays the sole owner of YOLO label I/O; this module only turns
its boxes into the COCO instance view the shared evaluator consumes. Dataset
hashes are produced with the project's existing SHA-256 helper.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from polyx.core.data import (
    SPLIT_NAMES,
    DatasetDeclaration,
    SplitKind,
    declares_real_domain,
)
from polyx.core.i18n import N_, _
from polyx.core.labels import BBox, find_label_file, read_training_boxes
from polyx.core.paths import IMAGE_EXTS
from polyx.core.provenance import sha256_file
from polyx.core.quality.dataset_audit import (
    LEVEL_WARN,
    DatasetAudit,
    audit_resolved_boxes,
    coco_image_split,
)
from polyx.pipeline.errors import PipelineError


@dataclass(frozen=True)
class BoxImage:
    """One resolved image and the boxes read from its matching label file."""

    path: Path
    size: tuple[int, int]
    label: Path | None
    boxes: tuple[BBox, ...]
    sha256: str

    @property
    def is_eligible(self) -> bool:
        """Whether a label file exists, as resolved by the label codec.

        The audit gate refuses an ineligible image. The evaluator's ground
        truth and validation paths enumerate only eligible ones, and training
        is stopped through the audit before an epoch runs. An explicitly empty
        label file is a reviewed negative and is eligible; ``label is None``
        means no file was found anywhere.
        """
        return self.label is not None


@dataclass(frozen=True)
class ResolvedBoxDataset:
    """One file list for a headless box execution, in stable split order."""

    data_yaml: Path
    real_domain: bool
    class_names: dict[int, str]
    splits: dict[str, tuple[BoxImage, ...]]
    split_paths: dict[str, Path | None]
    hashes: dict[str, str]
    plate_groups_checked: bool = False

    def eligible_images(self, split: str) -> tuple[BoxImage, ...]:
        """The images with a label file that the evaluator's ground truth enumerates."""
        return tuple(image for image in self.splits[split] if image.is_eligible)

    def unlabelled_images(self, split: str) -> tuple[BoxImage, ...]:
        """The split's images with no label file anywhere the codec searches."""
        return tuple(image for image in self.splits[split] if not image.is_eligible)

    def audit(self) -> DatasetAudit:
        """Apply the shared audit to the resolved labels.

        An image with no label file is passed as absent so the audit reports
        ``images_without_labels`` and the execution refuses the dataset.
        """
        records = {
            split: tuple(
                (image.path, image.boxes if image.is_eligible else None) for image in images
            )
            for split, images in self.splits.items()
        }
        audit = audit_resolved_boxes(list(self.class_names.values()), self.split_paths, records)
        if not self.plate_groups_checked:
            audit.add(
                LEVEL_WARN,
                _("Plate disjointness is unknown because no plate_groups map was declared"),
                code="plate_disjointness_unknown",
            )
        return audit

    def ground_truth(self, split: str) -> dict[str, Any]:
        """The evaluator's COCO instance view over eligible images, numbered from zero.

        Only images with a label file enter the view. An explicitly empty label
        is a reviewed negative: it appears with no annotations, a true negative.
        """
        images = []
        annotations = []
        for image_id, image in enumerate(self.eligible_images(split)):
            width, height = image.size
            images.append(
                {"id": image_id, "file_name": image.path.name, "width": width, "height": height}
            )
            for box in image.boxes:
                box_width, box_height = box.w * width, box.h * height
                annotations.append(
                    {
                        "id": len(annotations),
                        "image_id": image_id,
                        "category_id": box.class_id,
                        "bbox": [
                            (box.cx - box.w / 2) * width,
                            (box.cy - box.h / 2) * height,
                            box_width,
                            box_height,
                        ],
                        "area": box_width * box_height,
                        "iscrowd": 0,
                    }
                )
        return {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": cid, "name": name} for cid, name in self.class_names.items()],
        }


def _image_members(files: tuple[Path, ...]) -> tuple[Path, ...]:
    """The image files of one directory walk, by the project's supported extensions."""
    return tuple(path for path in files if path.suffix.lower() in IMAGE_EXTS)


def _refuse_foreign_image_formats(files: tuple[Path, ...]) -> None:
    """Refuse a photo format Ultralytics reads but the headless loader does not.

    The declaration filters membership by the project's supported extensions, so
    a ``.heic`` would otherwise disappear silently. This keeps the loud refusal
    the directory walk performed before membership moved to the declaration.
    """
    from ultralytics.data.utils import IMG_FORMATS

    for path in files:
        suffix = path.suffix.lower()
        if suffix[1:] not in IMG_FORMATS or suffix in IMAGE_EXTS:
            continue
        raise PipelineError(
            "dataset.unsupported_box_image_format",
            N_("unsupported headless box image format: %(path)s"),
            path=str(path),
        )


def _resolve_box_image(image: Path, names: dict[int, str]) -> BoxImage:
    """Read one image and the boxes of its codec-resolved label file.

    The label codec is the location authority. The resolved boxes are what
    the Ultralytics adapter trains on — it overrides the framework's own
    label lookup — so a warned legacy same-directory or nested label is
    annotated data, never background.
    """
    import cv2
    import numpy as np
    from PIL import Image

    label = find_label_file(image)
    try:
        boxes = read_training_boxes(label, names) if label is not None else ()
    except (OSError, ValueError, OverflowError) as exc:
        raise PipelineError(
            "dataset.invalid_box_label",
            N_(
                "%(path)s must contain readable five-column boxes with a known class and normalized coordinates"
            ),
            path=str(label),
        ) from exc
    try:
        with Image.open(image) as source:
            source.verify()
            jpeg = source.format == "JPEG"
        contents = np.fromfile(image, dtype=np.uint8)
        # The native verifier would rewrite a JPEG without an end marker.
        if jpeg and contents[-2:].tobytes() != b"\xff\xd9":
            raise ValueError("incomplete JPEG")
        pixels = cv2.imdecode(contents, cv2.IMREAD_COLOR)
        if pixels is None or min(pixels.shape[:2]) < 10:
            raise ValueError("undecodable image or side smaller than 10 pixels")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, cv2.error) as exc:
        raise PipelineError(
            "dataset.unreadable_box_image",
            N_(
                "cannot use %(path)s as a training image: it must be readable and at least 10 pixels on each side"
            ),
            path=str(image),
        ) from exc
    height, width = pixels.shape[:2]
    return BoxImage(
        image, (width, height), label, boxes, hashlib.sha256(contents.tobytes()).hexdigest()
    )


def _validate_plate_groups(path: Path, root: Path, splits: dict[str, tuple[BoxImage, ...]]) -> str:
    """Validate explicit membership and hash the same CSV bytes we parse."""
    root = root.resolve()
    groups: dict[Path, str] = {}
    fold_by_group: dict[str, str] = {}
    images = {
        image.path.parent.resolve() / image.path.name: (split, image.sha256)
        for split, members in splits.items()
        for image in members
    }
    try:
        contents = path.read_bytes()
        rows = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""), strict=True)
        headers = rows.fieldnames or []
        if len(headers) != len(set(headers)) or not {"image_path", "plate_group"} <= set(headers):
            raise ValueError("missing or duplicate columns")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError("wrong number of columns")
            entry = row["image_path"]
            group = row["plate_group"].strip()
            relative = Path(entry)
            if (
                not entry.strip()
                or "\\" in entry
                or "\0" in entry
                or PureWindowsPath(entry).anchor
                or ".." in relative.parts
            ):
                raise ValueError("invalid relative image path")
            entry_path = root / relative
            image = entry_path.parent.resolve() / entry_path.name
            if not image.resolve().is_relative_to(root) or image not in images or image in groups:
                raise ValueError("escaping, unexpected or repeated image path")
            split, digest = images[image]
            if (
                not group
                or row.get("group_source", "").strip().casefold() == "filename"
                or row.get("split", "").strip() not in ("", split)
                or row.get("image_sha256", "").strip().lower() not in ("", digest)
            ):
                raise ValueError("unknown or inconsistent membership")
            groups[image] = group
        if groups.keys() != images.keys():
            raise ValueError("missing image membership")
    except (OSError, RuntimeError, ValueError, csv.Error) as exc:
        raise PipelineError(
            "dataset.invalid_plate_groups",
            N_(
                "%(path)s must be a valid plate_groups CSV with explicit membership for every fold image"
            ),
            path=str(path),
        ) from exc

    for image, group in groups.items():
        split, _digest = images[image]
        first = fold_by_group.setdefault(group, split)
        if first != split:
            raise PipelineError(
                "dataset.plate_group_in_two_splits",
                N_("plate group %(group)s is declared in both the %(first)s and %(second)s splits"),
                group=group,
                first=first,
                second=split,
            )
    return hashlib.sha256(contents).hexdigest()


def resolve_box_dataset(data_yaml: Path, split: str) -> ResolvedBoxDataset:
    """Resolve, validate and fingerprint the actual inputs of a headless box execution.

    The label codec decides where each image's label lives. The adapter trains
    on these resolved boxes and overrides the framework's own label lookup, so
    every location the codec accepts is eligible annotated data.
    """

    data_yaml = data_yaml.resolve()
    declaration = DatasetDeclaration.load(data_yaml)
    plate_groups = declaration.plate_groups
    names = declaration.names
    if not names or list(names) != list(range(len(names))):
        raise PipelineError(
            "dataset.invalid_box_classes",
            N_("%(path)s must declare consecutive box class IDs starting at zero"),
            path=str(data_yaml),
        )
    root = data_yaml.parent
    hashes = {"data.yaml": sha256_file(data_yaml)}
    split_paths: dict[str, Path | None] = {}
    splits: dict[str, tuple[BoxImage, ...]] = {}
    resolved: dict[Path, BoxImage] = {}
    #: The split that claims each image. A second claim is a fold leak, not a cache hit.
    owner: dict[Path, str] = {}
    byte_owner: dict[str, str] = {}

    def hash_key(path: Path, split: str, directory: Path | None) -> str:
        """A stable, machine-independent key: the dataset-relative path, or the split's own."""
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix()
        if directory is not None and path.is_relative_to(directory):
            return f"{split}/{path.relative_to(directory).as_posix()}"
        return f"{split}/{path.name}"

    for name in dict.fromkeys((*SPLIT_NAMES, split)):
        declared = declaration.split(name)
        directory = declared.path if declared is not None else None
        split_paths[name] = directory
        images = []
        if declared is not None:
            if declared.kind in (SplitKind.LIST, SplitKind.FILE):
                raise PipelineError(
                    "dataset.box_split_not_directory",
                    N_("box split %(split)s must name an image directory, not a file: %(path)s"),
                    split=name,
                    path=str(declared.path),
                )
            if declared.kind is SplitKind.DIRECTORY and declared.exists:
                files = declared.files()
                _refuse_foreign_image_formats(files)
                for path in _image_members(files):
                    if path not in resolved:
                        sample = _resolve_box_image(path, names)
                        first = byte_owner.setdefault(sample.sha256, name)
                        if first != name:
                            raise PipelineError(
                                "dataset.image_bytes_in_two_splits",
                                N_(
                                    "%(path)s in the %(second)s split has identical bytes "
                                    "to an image in the %(first)s split"
                                ),
                                path=str(path),
                                first=first,
                                second=name,
                            )
                        resolved[path] = sample
                        owner[path] = name
                        hashes[hash_key(path, name, directory)] = sample.sha256
                        if sample.label is not None:
                            key = hash_key(sample.label, name, directory)
                            hashes[key] = sha256_file(sample.label)
                    elif owner[path] != name:
                        # Training and scoring the same bytes leaks the validation
                        # ground truth into the fit; the folds must stay disjoint.
                        raise PipelineError(
                            "dataset.image_in_two_splits",
                            N_(
                                "%(path)s is declared in both the %(first)s and the "
                                "%(second)s splits; an image can belong to one fold only"
                            ),
                            path=str(path),
                            first=owner[path],
                            second=name,
                        )
                    images.append(resolved[path])
        if name == split and not images:
            raise PipelineError(
                "dataset.box_split_empty",
                N_("evaluation split %(split)s in %(path)s needs a directory with images"),
                split=name,
                path=str(data_yaml),
            )
        splits[name] = tuple(images)
    if plate_groups is not None:
        # A NUL cannot occur in a filesystem path, so this cannot shadow a file hash.
        hashes["\0plate_groups"] = _validate_plate_groups(plate_groups, declaration.root, splits)
    return ResolvedBoxDataset(
        data_yaml,
        declaration.is_real_domain,
        names,
        splits,
        split_paths,
        hashes,
        plate_groups_checked=plate_groups is not None,
    )


def validate_campaign_cohort(
    data_yaml: Path,
    coco_dataset: Path,
    split: str,
    *,
    resolved_boxes: ResolvedBoxDataset | None = None,
) -> dict[str, Any]:
    """Prove the two campaign sources describe the same real-domain cohort.

    A benchmark may carry a YOLO box dataset and a COCO mask dataset so the
    detection and segmentation families each consume the source they need.
    Sharing a protocol is not enough: if those two sources hold different
    images or different folds, the model is no longer the only variable. Both
    must declare real-domain imagery as well; a synthetic validation fold
    cannot support a paper-quality comparison.
    """
    box_dataset = (
        resolved_boxes if resolved_boxes is not None else resolve_box_dataset(data_yaml, split)
    )
    coco = read_coco_store(coco_dataset)
    if not box_dataset.real_domain:
        raise PipelineError(
            "campaign.domain_not_real",
            N_(
                "%(path)s must declare domain: real (or validation_domain: real) "
                "for a benchmark campaign"
            ),
            path=str(data_yaml),
        )
    if not declares_real_domain(coco):
        raise PipelineError(
            "campaign.domain_not_real",
            N_("%(path)s must declare info.domain: real for a benchmark campaign"),
            path=str(coco_dataset / "dataset.json"),
        )
    boxes: dict[str, tuple[str, str]] = {}
    masks: dict[str, tuple[str, str]] = {}
    for name in box_dataset.splits:
        for sample in box_dataset.splits[name]:
            path = sample.path
            if path.name in boxes:
                raise PipelineError(
                    "campaign.duplicate_box_image",
                    N_(
                        "the box dataset reuses the image name %(name)s across "
                        "folds; basenames must be unique for a cohort comparison"
                    ),
                    name=path.name,
                )
            boxes[path.name] = (name, sample.sha256)
        for image in split_coco_images(coco, name):
            path = coco_dataset / str(image["file_name"])
            if path.name in masks:
                raise PipelineError(
                    "campaign.duplicate_mask_image",
                    N_(
                        "the mask dataset reuses the image name %(name)s across "
                        "folds; basenames must be unique for a cohort comparison"
                    ),
                    name=path.name,
                )
            masks[path.name] = (name, sha256_file(path))
    if set(boxes) != set(masks):
        missing_boxes = sorted(set(masks) - set(boxes))
        missing_masks = sorted(set(boxes) - set(masks))
        raise PipelineError(
            "campaign.cohort_mismatch",
            N_(
                "the cohorts differ between %(boxes)s and %(masks)s: "
                "only-box=%(only_box)s only-mask=%(only_mask)s"
            ),
            boxes=str(data_yaml),
            masks=str(coco_dataset),
            only_box=missing_masks,
            only_mask=missing_boxes,
        )
    for name in boxes:
        box_fold, box_hash = boxes[name]
        mask_fold, mask_hash = masks[name]
        if box_fold != mask_fold:
            raise PipelineError(
                "campaign.fold_mismatch",
                N_(
                    "image %(name)s is in the %(box_fold)s fold of the box dataset "
                    "and the %(mask_fold)s fold of the mask dataset"
                ),
                name=name,
                box_fold=box_fold,
                mask_fold=mask_fold,
            )
        if box_hash != mask_hash:
            raise PipelineError(
                "campaign.content_mismatch",
                N_(
                    "image %(name)s has different content in the box and mask "
                    "datasets (%(box_hash)s != %(mask_hash)s)"
                ),
                name=name,
                box_hash=box_hash[:12],
                mask_hash=mask_hash[:12],
            )
    if not any(fold == split for fold, _hash in boxes.values()):
        raise PipelineError(
            "campaign.split_missing",
            N_("the benchmark split %(split)s has no images in either dataset"),
            split=split,
        )
    signature = {
        name: {"split": fold, "sha256": digest} for name, (fold, digest) in sorted(boxes.items())
    }
    return {"split": split, "images": signature, "domain": "real"}


def dataset_fingerprint(hashes: dict[str, str]) -> str:
    """One digest over every per-file hash, for resume identity.

    A resumed execution must be scoring the byte-identical dataset it was
    interrupted on: weights and the best epoch's figures belong to those files.
    The protocol comparison alone cannot see a relabelled image or an edited
    COCO export, so the training state carries this digest and resuming against
    a different one is refused. Paths are sorted, so two walks of the same tree
    always produce the same fingerprint.
    """
    digest = hashlib.sha256()
    for name in sorted(hashes):
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(hashes[name]).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


# ── The canonical COCO mask dataset (ADR-0009) ────────────────────────────


def read_coco_store(store: Path) -> dict[str, Any]:
    """Load the canonical ``dataset.json`` of one versioned mask tool output."""
    dataset_json = Path(store).expanduser() / "dataset.json"
    if not dataset_json.is_file():
        raise ValueError(f"not a COCO segmentation dataset: {dataset_json} is missing")
    try:
        coco = json.loads(dataset_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read the COCO segmentation dataset: {exc}") from exc
    if not isinstance(coco, dict) or any(
        not isinstance(coco.get(key), list) for key in ("images", "annotations", "categories")
    ):
        raise ValueError("the COCO segmentation dataset needs images, annotations and categories")
    return coco


def ordered_categories(coco: dict[str, Any]) -> list[tuple[int, str]]:
    """Canonical categories as ``(id, name)`` in the dense order families use.

    COCO category ids are arbitrary — CVAT starts at 1 — while every family
    expects the dense ``0..N-1`` class indices its label files hold. Sorting by
    canonical id is the one mapping used by the import audit, the job-time
    conversion and the evaluator's ground-truth view.
    """
    names = {int(item["id"]): str(item["name"]) for item in coco.get("categories", [])}
    return sorted(names.items())


def category_indices(coco: dict[str, Any]) -> dict[int, int]:
    """Canonical category id to the family's dense class index."""
    return {category_id: index for index, (category_id, _) in enumerate(ordered_categories(coco))}


def split_coco_images(coco: dict[str, Any], split: str) -> list[dict[str, Any]]:
    """Images of one split in canonical file order.

    The conversion writes the family's images in exactly this order and the
    evaluator numbers the ground truth from it, so a prediction's position in
    the family's result list is its COCO ``image_id`` in both places.
    """
    return [dict(image) for image in coco.get("images", []) if coco_image_split(image) == split]


def coco_store_ground_truth(coco: dict[str, Any], split: str) -> dict[str, Any]:
    """COCO instance view of one split of the canonical mask dataset.

    The view keeps the canonical polygons and remaps ids to the dense class
    indices the family reports, and to the zero-based image positions that
    order the split. Masks never leave COCO on disk; this is what the shared
    evaluator scores against.
    """
    images = split_coco_images(coco, split)
    positions = {int(image["id"]): index for index, image in enumerate(images)}
    indices = category_indices(coco)
    annotations: list[dict[str, Any]] = []
    for annotation in coco.get("annotations", []):
        position = positions.get(int(annotation["image_id"]))
        if position is None:
            continue
        category = indices.get(int(annotation["category_id"]))
        if category is None:
            continue
        item: dict[str, Any] = {
            "id": int(annotation["id"]),
            "image_id": position,
            "category_id": category,
            "bbox": list(annotation.get("bbox", [])),
            "area": float(annotation.get("area", 0.0)),
            "iscrowd": int(annotation.get("iscrowd", 0)),
        }
        if "segmentation" in annotation:
            item["segmentation"] = annotation["segmentation"]
        annotations.append(item)
    return {
        "images": [
            {
                "id": index,
                "file_name": str(image["file_name"]),
                "width": int(image["width"]),
                "height": int(image["height"]),
            }
            for index, image in enumerate(images)
        ],
        "annotations": annotations,
        "categories": [
            {"id": index, "name": name}
            for index, (_category_id, name) in enumerate(ordered_categories(coco))
        ],
    }


def coco_store_hashes(store: Path, coco: dict[str, Any] | None = None) -> dict[str, str]:
    """SHA-256 of the canonical dataset: the JSON and images as they are on disk.

    ``dataset.json`` is always measured from the file. The import manifest's
    recorded digests describe the bytes that were imported, so trusting them for
    the annotations would let an edited export — relabelled, added or removed
    instances — keep a fingerprint claiming nothing changed. The manifest is
    still the fallback for an entry whose file is no longer where it said.
    """
    store = Path(store)
    manifest_path = store / "manifest.json"
    recorded: dict[str, str] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        if isinstance(manifest, dict):
            hashes = manifest.get("dataset_hashes")
            if isinstance(hashes, dict):
                recorded = {str(key): str(value) for key, value in hashes.items()}
    dataset = read_coco_store(store) if coco is None else coco
    result = dict(recorded)
    dataset_json = store / "dataset.json"
    if dataset_json.is_file():
        result["dataset.json"] = sha256_file(dataset_json)
    for image in dataset.get("images", []):
        relative = str(image.get("file_name", ""))
        path = store / relative
        if relative and path.is_file():
            result[relative] = sha256_file(path)
    return result
