# Dataset split tool

The labelled YOLO dataset for this project is **not** versioned in this
repository. It lives under the gitignored `data/` directory and is shared
through the project owner’s storage (institutional/author download).

`make_splits.py` turns a local copy of the dataset into a deterministic
`train` / `val` / `test` split. It:

1. verifies every image has a corresponding label (and vice-versa),
   plus the exact `names:` mapping in `dataset.yaml`,
2. mechanically moves files instead of copying them,
3. drops the two byte-identical duplicates (`LDPE 10`, `LDPE 12`),
4. rewrites `data/dataset.yaml` with `test: images/test`,
5. refuses to do anything if anything is missing or unexpected —
   and if the apply itself fails midway, moves everything back.

## Usage

```bash
.venv/bin/python tools/data/make_splits.py --root data
.venv/bin/python tools/data/make_splits.py --root data --apply
```

Without `--apply` the command is a dry run and changes nothing.

## Split design

Splits are **group-stratified by plate**, not randomly shuffled by image.
Images that came from the same sampling event or re-export are always kept
together:

- the three captures of `04-05-23 Sedcalci (4)` / `(5)` / `(6)`;
- the paired captures of `30-03-23 sed marino (6)` and `(7)`;
- all other images listed in `split_manifest.py`.

This is required because the same physical plate appears as multiple images.
A random split would leak information between training and validation and
would inflate the reported metrics.

The assignment was also optimised so the three splits contain roughly
proportional numbers of particles of each class while preserving plate groups.
It contains all three acquisition domains (spiked sediment, mixtures and pure
plates) in both val and test, so the metrics reflect the full distribution
rather than a single acquisition type.

`LDPE 11` is deliberately **not** in any split: it is kept in
`data/pending/` until a human annotates it.

## After the split

- `data/images/train`, `data/images/val`, `data/images/test`
- `data/labels/train`, `data/labels/val`, `data/labels/test`
- `data/dataset.yaml` — unchanged class names, plus the `test` split

Run `python -m pytest -q` across the repository after re-applying the split.

## Inventory (read-only)

`inventory_dataset.py` records what a copy of the dataset actually contains, so
a training execution can be traced back to the files that produced it. It
writes three tables and never renames, moves or edits an image, a label or the
split:

```bash
.venv/bin/python tools/data/inventory_dataset.py --root data \
  --manifest tools/data/split_manifest.py --output-dir data/inventory
```

- `images.csv` — one row per image: a rename-proof `image_id` (the first 16 hex
  of its SHA-256), relative image and label paths, split, plate group, size,
  label hash, annotation status and boxes per class.
- `plates.csv` — one row per plate group: sample type, spike status and the
  **source** of that claim. A category read from a file name is marked
  `filename`; `sample_id` stays empty until a laboratory record fills it.
- `dataset-version.json` — schema version, class names, per-split totals, the
  problems found and a `fingerprint` computed exactly as
  `polyx.pipeline.dataset` computes it, so it can be compared with the digest a
  training execution records.

Only the presence of EXIF metadata is recorded: capture dates travel because
they group acquisition sessions, GPS coordinates never do.

Exit status is 1 when the inventory found problems: a missing label, a plate
group crossing splits, byte-identical images in two folds, a declared split
that is not a directory, or no images at all. The tables are still written, so
the problems can be read from them and a healthy split still describes what it
holds beside a broken one. Status 2 is reserved for a usage or precondition
failure — no dataset declaration, unreadable class names, an existing inventory
without `--force` — where no reliable table can be produced. `--force`
overwrites an earlier inventory.

## Aggregate coverage report

`dataset_coverage.py` reads the three inventory artifacts offline. It writes
deterministic JSON to standard output, with no row-level data or paths.

```bash
.venv/bin/python tools/data/dataset_coverage.py --inventory-dir data/inventory \
  --fingerprint "$EXPECTED_FINGERPRINT" --version-sha256 "$ORIGINAL_VERSION_SHA256" \
  > coverage.json
```

Supply the expected dataset fingerprint from a trusted record and the SHA-256
of the original `dataset-version.json` recorded when the inventory was
generated. Keep both values separately from the input bundle. The dataset
fingerprint identifies the dataset, while the version digest pins the record
that holds both CSV digests. A replacement version record with updated CSV
digests fails against the original pin. These checks establish consistency
with the independently recorded values. A digest supplied alongside an
edited record provides no evidence of its origin. The report checks
identities and reconciles the tables and version totals. Exit status 1
means validation failed, with a diagnostic on standard error and no JSON.
Exit status 2 means invalid CLI usage.

The report includes train, validation (`val`), and test, with class support
overall and within each sample type. Paired images with zero boxes contribute
to image and plate coverage. The inventory records the paired label and box
count without recording a review decision. A positive image has at least
one box for the class. `top_plate_share` divides the largest count of class-positive images
assigned to one identified plate by **all class-positive images** in the
split or split/sample-type stratum, including images whose plate is unknown.
The share is null when no identified plate has positive images.

For each class in the same slice, `total_boxes` counts all boxes and
`top_plate_boxes` counts the boxes on the identified plate with the most
boxes of that class. `top_plate_box_share` divides that count by
`total_boxes`, which includes boxes from images with unknown plates. The
top plate count and share are null when no identified plate has boxes of
that class. A slice with no boxes of that class has `total_boxes` of zero.

Same-fold byte-identical rows remain image rows and their excess count is reported.
Cross-fold duplicates and conflicting explicit plate assignments fail validation.

An identified plate comes from an explicit inventory grouping (`manifest`,
which also covers export mappings). Stem-based fallback groups contribute to
inventory group counts and unknown plate counts. A filename group must
match the recorded image path's stem. Sample type provenance
`filename` means inference from the group name and carries no laboratory
confirmation.

To count known collection events, add `--events PATH --events-sha256 SHA256`
using an independently curated UTF-8 CSV with exactly the columns
`plate_group,collection_event_id`. Pin its SHA-256 independently and record
the source with the mapping. Each explicit plate group can appear once.
Several plates can share an event ID within a split, and an event spanning
splits fails validation. Plates omitted from the mapping have unknown event
support. Without the mapping, all event support is unknown. The report
includes the verified `version_sha256` and `events_sha256` digests.
`events_sha256` is null when the mapping is omitted. Keep the original
inventory intact, including its empty `sample_id` column.

The report counts provided identities and does not establish the statistical
independence of collections or establish a minimum sample target. The target
is recorded as null with status `insufficient_evidence`.

## Portable export

`export_renamed_dataset.py` writes a **copy** whose images and labels are named
from the image's SHA-256, so a download, a ZIP or a second filesystem cannot
mangle a name into a different meaning. The source tree is never touched.

```bash
.venv/bin/python tools/data/export_renamed_dataset.py --root data \
  --out data_portable --manifest tools/data/split_manifest.py
```

The copy keeps the same split, class map and bytes, and adds `mapping.csv`:
`image_id`, original image and label names, the new paths, the plate group and
source, both hashes and the box count. The split and class counts are verified
after the copy, so an export that loses a label fails instead of shipping.

Two images that shorten to the same 16-hex name are never merged. Each cause is
reported separately: a prefix collision between different images (widen the
prefix), one image carrying two different annotation files, a byte-identical
image in two folds, or a duplicate inside one fold. Byte-identical pixels with
different labels are refused rather than resolved, because one of the two
annotations is wrong and the export cannot tell which.

Status is 1 when the dataset cannot be exported safely (a missing or unpaired
label, a split that is not a directory, a duplicate image) and 2 for a usage or
precondition failure such as a missing declaration or an occupied output
folder.

Because the fingerprint is taken over the paths, a rename changes it
(`bc71bab5…` for the study split, `5d3b2473…` for its portable copy) while the
bytes and the mapping stay identical. Inventory the copy with
`--groups <export>/mapping.csv` to keep the plate groups the names no longer
carry:

```bash
.venv/bin/python tools/data/inventory_dataset.py --root data_portable \
  --groups data_portable/mapping.csv --output-dir data_portable/inventory
```


