# Headless training pipeline (local backend)

The pipeline is a headless path parallel to the shipped GUI Trainer. It does
not change the Trainer or its native training wrapper. This page describes the
local backend and the per-family executions: YOLO detection and YOLO-seg in
both v8 and v11 variants, plus Mask R-CNN — all sharing one protocol, one
Lightning loop, one evaluator and one artifact layout. The five variants can
also run as one multirun campaign; the cluster procedure is in
[hpc.md](hpc.md).

## Running one execution

The command takes Hydra-style `key=value` overrides. `output_dir` and exactly
one dataset source are required: `data_yaml` (a YOLO box dataset),
`coco_dataset` (the imported COCO mask dataset) or `coco_import` (an import).
Every other value comes from the composed configuration.

```bash
polyx-pipeline \
  data_yaml=/path/to/dataset/data.yaml \
  output_dir=/path/to/executions/tracer \
  protocol.epochs=2 \
  protocol.early_stopping.patience=1
```

The command prints the output directory, the selected checkpoint, the
selection metric and the criterion it was computed under, then the
localisation figure and its criterion beside it. A non-zero exit status means
the execution failed; the printed error names the reason.

Those terminal lines are **machine tokens** (`OUTPUT:`, `CHECKPOINT:`,
`SELECTION:`, `CRITERION:`, `STUDY:`, `BEST_VALUE:` and the like), parsed by
job scripts and logs exactly as they are printed. They are deliberately not
wrapped in `_()`: they are not interface copy and a translated key could not be
consumed by a script. The artifact text (`report.md`, figure criteria, state
keys) is English by the project's source-language rule, and human-facing GUI
copy keeps going through the translation catalog.

## Running a campaign

A campaign is one Hydra multirun whose jobs are the model families. Each job
composes the same protocol and writes its own execution under
`<campaign_root>/<family.run_name>/` (the family name by default); the model is
the only variable. Both training source overrides are supplied because the
detection family consumes the YOLO box dataset and the segmentation families
consume the canonical COCO dataset:

```bash
python -m polyx.pipeline.campaign_app --multirun \
  campaign_root=/path/to/campaign \
  data_yaml=/path/to/dataset/data.yaml \
  coco_dataset=/path/to/segmentation_datasets/first_batch/v1 \
  family=yolo_detection,yolo_segmentation,mask_rcnn \
  protocol.epochs=150
```

The Hydra basic launcher runs the three jobs sequentially inside one process
and one allocation. Add `backend=slurm` on the cluster; the wrapper, queue
tiers and sync-back procedure are on [hpc.md](hpc.md). The local campaign is
proven by `tests/test_pipeline_campaign.py`.

## Configuration sections

- `protocol` — framework-neutral and consumed unchanged by every adapter.
  Defaults: 150 epochs, image size 1280, batch 8, SGD with learning rate 0.01,
  momentum 0.937 and weight decay 0.0005, cosine schedule, five warmup epochs,
  FP16 AMP enabled, and early stopping on `with_class_score` (mode `max`,
  patience 30, minimum delta 0.001, best weights restored).
- `backend` — where the execution runs. The local backend is one process with
  no scheduler and no cluster-specific values.
- `family` — which adapter executes the protocol. `yolo_detection` wraps the
  Ultralytics YOLO detection model in one Lightning module; `yolo_segmentation`
  wraps the segmentation model the same way; `mask_rcnn` is the sibling
  non-Ultralytics adapter built on torchvision. The `_v11` configs share the
  same adapters and differ only in staged weights and `run_name`. The task is a
  config value, never a code edit.
- `scratch_dir` — ephemeral cache root for per-family conversion. It defaults
  to `$POLYX_HPC_SCRATCH/polyx/pipeline`, or the system temporary directory
  when the cluster variable is absent. Nothing written there is an artifact.
- `weights_dir` / `weights_manifest` — the staged weights directory and its
  `sha256sum` manifest. Empty resolves to `POLYX_WEIGHTS_DIR` /
  `POLYX_WEIGHTS_MANIFEST`. When either is configured, `family.weights` is
  resolved to a local file, verified, and handed to the framework; an absent,
  unpinned or mismatching file stops the execution. `training_state.json`
  records the resolved path and `weights_verified`. With neither configured the
  framework's own default is used and reported unverified — local debugging
  only; cluster jobs always stage and pin.

A detection family consumes only `data_yaml`; a segmentation family consumes
only `coco_dataset`. A campaign job may declare both, so one multirun can serve
both kinds of family; a single execution still refuses a missing source, and a
segmenter can never train on boxes or a detector be scored against masks. The
mismatch would silently produce a meaningless benchmark, so it is refused
before any training starts.

`protocol.augmentation_subset` is the benchmark campaign's common subset, and
it is exactly the intersection the first-wave families can express identically:
`hsv` and `flip_lr`. Their magnitudes are protocol values (`hsv_h`, `hsv_s`,
`hsv_v`, `flip_lr_probability`) and both families apply them with the same
arithmetic, so the transform is not a second variable. A benchmark execution
refuses any transform outside that intersection, so `mosaic` cannot enter a
campaign by accident. Family-specific transforms belong to an exploratory run:
`protocol.benchmark=false` with `protocol.exploratory_augmentation=[mosaic]`.

Every adapter records in `training_state.json` what it applied and what it
skipped, the magnitudes, and `family_specific: false`: a transform a family
cannot express is reported as skipped, never replaced by a framework-specific
one. Mask R-CNN implements `hsv` and `flip_lr` and skips `mosaic`.

## Artifact layout

One output directory holds everything needed to review or reproduce the run,
for every family:

```
config.yaml            # fully resolved configuration
resolved_protocol.yaml # the protocol exactly as the adapter consumed it
execution_identity.json # family, weights identity, protocol, dataset fingerprint
provenance.json        # git commit, dataset hashes, audit, dataset source, conversion
training_state.json    # adapter state, AMP precision, early-stopping decisions
metrics.json           # named figures, per-class figures, selection criterion
progress.json          # atomic per-epoch heartbeat (never a resume authority)
report.md              # human-readable summary, criteria included
logs/training.log      # plain-text execution log
checkpoints/best.pt    # best live weights, selected by with-class F1
checkpoints/epoch_NNN.pt # live-weight export per epoch (no staged EMA)
checkpoints/lightning/checkpoint_NNN.ckpt # immutable per-epoch Lightning state
checkpoints/lightning/last.ckpt          # the resume point Lightning writes
completion.json        # written last, only after every required artifact exists
```

`completion.json` is the completion authority. A campaign verifies a family's
execution identity and dataset fingerprint before reusing a recorded completion
— a changed dataset or changed weights is refused rather than skipped — and
reports `SKIPPED` only after that check passes; a family with a Lightning
checkpoint but no completion resumes, and a final epoch already on disk is
published rather than retrained. The log line is written before completion, and
every JSON artifact is published atomically. A fresh execution refuses an
output directory that already holds an execution — pass `resume=true` to
continue it or choose a new directory — so a new run can never inherit a stale
completion marker.

`provenance.json` always names the dataset source (`yolo_boxes` or
`coco_instances`). A YOLO-seg execution also records its job-time conversion:
format, cache key, whether the cache was reused, and the scratch path that
holds the intermediate. Mask R-CNN reads the canonical JSON directly and
records no conversion. The intermediate is never an artifact; the canonical
dataset stays COCO.

## The box dataset is resolved once

A detection execution resolves its box dataset before the audit, so one file
list drives the audit, the evaluator's ground truth, the native loader and the
resume fingerprint. The resolution covers `train`, `val`, a declared `test`
fold and the split the protocol scores on, and it follows the declaration's
paths, so a dataset beside its `data.yaml` and one whose splits live elsewhere
behave the same. A file that belongs to no resolved split is not part of the
run and cannot change its fingerprint.

A split must name an image directory. A `.txt` image list is refused rather
than accepted by the audit and ignored by the loader. Poly-X's image formats
are matched case-insensitively; a split holding a format the headless path does
not support (`heic`, `dng`, `mpo`, `pfm`) is refused by name instead of
being dropped from the run. An image that cannot be read or is smaller than ten
pixels on a side is refused, and so is a label that is not five-column boxes
with a known class and normalised coordinates.

The headless YOLO resolver refuses an image path or image SHA-256 shared
across `train`, `val` or `test`, including renamed byte-identical copies.
Repeated bytes within one fold are allowed. Preparation, holdout and campaign
preflight apply these checks to the folds declared by the YAML they resolve.

To check that distinct crops of the same plate stay in one fold, add
`plate_groups: plates.csv` to `data.yaml`. The CSV path and its `image_path`
values are relative to the dataset root (the YAML's `path:` or its directory).
Use UTF-8 and forward slashes. For a dataset with one image per fold:

```csv
image_path,plate_group
images/train/plate-a-01.png,plate-a
images/val/plate-b-01.png,plate-b
images/test/plate-c-01.png,plate-c
```

Supply exactly one explicit group row per resolved image. Use the same group ID
for all images from the same plate. Inventory `images.csv` can be used directly
when it covers those images and has explicit membership throughout.
A `group_source` of `filename` is unknown membership. Nonempty inventory
`split` and `image_sha256` values must agree with the resolved image. A declared
map with incomplete, invalid or conflicting membership refuses execution.
The CSV bytes are included in the headless execution dataset fingerprint.
When copying a dataset, include the CSV at the same root-relative path. The
renamed dataset exporter refuses declarations with `plate_groups` because
renaming changes the image paths in the membership CSV.
Without a map, image checks still run, the execution fingerprint uses its
legacy inputs, and the dataset audit records `plate_disjointness_unknown`.

Plate disjointness depends on the accuracy of the supplied group assignments.
For an external holdout YAML, the checks cover the folds declared by that YAML.

The YOLO-label codec is the label-location authority for the resolved box
path: the resolved dataset hands the adapter each image's boxes, and the
adapter overrides the framework's own image and label lookup, so training
reads the codec's `BoxImage.boxes` instead of re-deriving a path. The
conventional `images/` ↔ `labels/` mirror, a plain same-directory label, and
the codec's two warned legacy locations — same-directory beside a split
image, or nested `labels/` in a plain folder — all resolve to an eligible
image on this path. The audit, ground truth and fingerprint read that same
resolved file.

The shipped GUI Trainer and `polyx-train` are a separate native path: they
hand the YAML to Ultralytics, whose loader resolves labels itself. Their audit
therefore refuses a codec-only legacy location with
`label_location_not_native`, so those paths fail closed instead of training
the image as background. Conventional and plain same-directory labels remain
accepted on both paths.

An image is eligible exactly when a label file exists. The audit gate refuses
an ineligible image, and scoring enumerates only eligible ones. An explicitly
empty label file is a reviewed negative: it resolves to zero boxes, stays in
the evaluator's ground truth as a true negative, and the audit accepts it. An
absent label file — absent from every location `find_label_file` searches,
legacy same-directory included — makes the audit fail with the stable code
`images_without_labels` in every resolved split, a declared `test` fold
included; the execution refuses a dataset whose audit is not ok. The
evaluator's image list is built from eligible images only, so a scored
denominator cannot contain an image nobody annotated, and held-out scoring
refuses an unlabelled test image with `heldout.unlabelled_test_image` rather
than dropping it or scoring it as background.

This eligibility rule is the YOLO box path only. The COCO mask path keeps its
current audit until the export carries a per-image review marker: today it
cannot tell an image with no annotations from one nobody reviewed, so an
absent mask annotation is not evidence that the plate was verified empty.

The native label cache and the per-image `.npy` sidecars beside the dataset are
neither read nor written: their cache key hashes paths and sizes rather than
contents, so a same-size label edit could otherwise train on stale labels while
the audit read the new text. Source files are never rewritten or moved.

## Scoring

The shared evaluator consumes COCO-format predictions and COCO ground truth.
Every figure names its criterion and overlap. The operating point uses:

- detection — box IoU on the YOLO label codec's ground truth;
- segmentation — mask IoU between rasterized COCO polygons.

The figures are the same shape for both families:

- `with_class_score` — class-aware operating-point F1 at the protocol's
  `confidence` (default 0.25) and 0.50 box/mask IoU. It reuses the project's
  `Criterion`/`Score` definition: a well-placed box of the wrong polymer is a
  false positive of the predicted class and a false negative of the true one.
  This is the selection metric, and the checkpoint with the best value is the
  one kept as `best.pt`. The threshold and IoU rule are recorded beside it.
- `localisation_score` — the same operating-point F1 with the class ignored,
  reported beside the selection score. A well-placed box of the wrong polymer
  is a true positive here and adds no false positive or false negative; the
  figure carries `revision: 2`, so an artifact without that marker predates
  #224 and its localisation score is not directly comparable. Matching is
  greedy and confidence-ordered: predictions are visited from highest to
  lowest confidence and each is paired, at most once, with the best unused
  ground truth above the IoU threshold before the class is checked.
- `box_mAP50` and `box_mAP50-95` — class-aware box AP for both tasks.
- `mask_mAP50` and `mask_mAP50-95` — class-aware mask AP for segmentation.
  `mask_iou` remains the mean best mask IoU per ground-truth instance.

Shared AP uses greedy confidence-ordered matching within each image and class
and COCO-style 101-point interpolation at IoU 0.50 and at the ten thresholds
from 0.50 to 0.95. Box and mask matching run independently on the same
eligible cohort, with the same top 100 predictions per image and category.
AP uses predictions collected at the adapter's low confidence floor. The
operating point separately uses `protocol.confidence`. Mask AP scores
original-resolution rasters where supplied and uses the COCO polygon rasterizer
for polygon inputs. A prediction missing a usable mask cannot match in mask AP.

The shared JSON marks `evaluator: micra_shared` and `ap_revision: 1`.
`figures` holds aggregate AP and `per_class` holds
`box_AP50`, `box_AP50-95`, `mask_AP50` and `mask_AP50-95` for classes
with ground truth. Each figure has `value` and `criterion`. AP is `null`
when unavailable, including mask AP for detection or segmentation with
incomplete ground-truth masks, and aggregate AP when no classes have ground
truth. Zero is a measured result, for example when no predictions match
annotated instances.

The older shared `mAP50`, `mAP50-95` and per-class `AP50` keys remain
aliases for the task's original geometry, box for detection and mask for
segmentation. Training and held-out Markdown reports show the explicit keys
once. For historical shared artifacts, the task or matching named mask figure
identifies legacy AP. Unresolved or conflicting values are labeled
`legacy/unknown`.

The pipeline publishes per-execution figures. A cross-family statistical
comparison would use shared `box_mAP50-95` on the same eligible cohort, with
the same shared evaluator revision, box IoU and cap. Native Ultralytics AP and
shared mask AP are separate quantities. `selection` continues to record
with-class F1, which drives checkpoint selection, early stopping and Optuna.
Held-out scoring continues to report that operating-point figure as primary.

### Selection split and held-out evaluation

Training, campaign ranking, study optimization and resume all select on the
`val` fold (`protocol.split` is fixed to `val`; other values are refused before
the first fit or trial). The held-out `test` fold is never read during
selection. It is scored only by an explicit headless action, after the
checkpoint and confidence threshold are frozen:

```bash
python -m polyx.pipeline.heldout --execution <finished execution> --output <result folder>
```

The command reuses the shared evaluator at the recorded protocol confidence
(it never tunes a threshold), writes a separate `heldout_test.json` /
`heldout_test.md` result that identifies the checkpoint digest, test cohort and
fixed scoring configuration, and leaves selection metrics and study objectives
unchanged. If no test split exists, it reports `not evaluated` and exits with
an error instead of substituting `val`. See [GLOSSARY.md](../../GLOSSARY.md)
for the selection-split / held-out-test-split / resume-checkpoint terms.

### Native validation

`polyx-eval` and Trainer → Evaluate use native Ultralytics validation. The CLI
JSON marks `evaluator: ultralytics_native` and `ap_revision: 1`. It provides
the same explicit AP key names as scalar values. The aggregate box and mask AP
come from `results.box` and `results.seg`. Per-class AP is aligned using
each result head's own class index. Unindexed partial class arrays are omitted
because their class identities are ambiguous. Precision and recall are box metrics.
Native `mAP50`, `mAP50-95` and per-class `AP50` remain box aliases,
including for segmentation. Older native JSON contained box AP only. Its
generic keys require known native provenance to identify their geometry.

Missing native fields or heads produce `null`. A zero supplied by Ultralytics
is preserved. The framework can return zero aggregate AP with no per-class
rows, so native JSON alone cannot distinguish every reason for that zero.
The CLI prints “Unavailable” for `null` and the Evaluate page displays an em dash.

## Importing the segmentation dataset

Masks are not produced inside Poly-X. An external CVAT COCO export is imported
through the same command with `coco_import` instead of `data_yaml`:

```bash
polyx-pipeline \
  coco_import=/path/to/cvat_export \
  dataset_name=first_batch \
  output_dir=/path/to/executions/import
```

The import validates the instance JSON and every referenced image, audits the
polygons with the existing dataset audit, and stores a versioned tool output in
`USER_DATA_DIR/segmentation_datasets/<name>/vN/`: `dataset.json` (canonical
COCO instances with paths resolved inside the version), the images, `audit.json`
and `manifest.json` with class distribution, hashes, ground-truth policy and the
first-batch target. The execution folder receives the resolved configuration,
the manifest, the audit and a `report.md`; it never receives masks. Re-importing
creates the next `vN` instead of overwriting an earlier dataset.

Each image may carry a `split` attribute (`train`, `val`, `test`); without one
it is imported as train and the audit warns that validation coverage cannot be
measured. A polygon needs at least three finite, in-bounds points and a non-zero
area, and RLE is refused because there is no RLE codec. Invalid or degenerate
polygons, unknown categories or annotations without an image reject the import.
So does any annotation or image whose provenance names a machine generator
(SAM2, Otsu, YOLO-seg): machine masks are diagnostics and proposal generators,
never ground truth.

The first batch target is roughly ten plates stratified across PET, PP and LDPE
and the imaging domains represented in the study, so every class appears in
both training and validation. The target is recorded in every import manifest
and report. Detection run folders are never touched: they stay box-only.

## Training a segmentation family

`yolo_segmentation` trains from the versioned COCO mask dataset. The COCO
polygons are converted to the family's folder contract (`images/<split>`,
`labels/<split>` with YOLO-seg polygon lines, `data.yaml`) at job time, and
cached under `scratch_dir/seg_datasets/<cache key>`. The key hashes the
canonical `dataset.json` and every image's actual bytes, so two stores with the
same JSON but different pixels cannot share a cache. Each COCO annotation must
have exactly one polygon ring: YOLO-seg would otherwise turn a multi-part
particle into several training instances while Mask R-CNN keeps it as one. Such
an export is refused before training, with an actionable error asking for one
annotation per part or a single exterior polygon. Two annotations collapse when
the pinned loader's own parsing gives them the same class and derived box:
`verify_image_label` reads each line, converts the normalized polygon with
`segments2boxes` and removes duplicate rows **after** that conversion, so a
triangle and a square with the same extrema are one target even though their
label lines differ. The converter builds its key from the line the shared label
codec is about to write and from that same box, and reports the image and
annotation ids. Label destinations come from the project's label codec, not
from a re-derived path.

The Mask R-CNN sibling walks the pinned loader's own path: the `ceil` resize of
the long side, the 1000-point segment resampling, the `LetterBox` pad, the
segment-derived boxes and `box_candidates`. Segmentation uses the loader's 0.01
area threshold and box-only detection uses 0.10. Boxes and segments are derived
from the serialized six-decimal polygon, which is what the loader reads back,
so a target that survives YOLO's rounding is kept and one that does not is
dropped.

```bash
polyx-pipeline \
  coco_dataset="$POLYX_HOME/segmentation_datasets/first_batch/v1" \
  family=yolo_segmentation \
  output_dir=/path/to/executions/seg-tracer \
  protocol.epochs=1
```

The command prints the checkpoint, the with-class selection score with its
criterion and the localisation figure next to it. The canonical dataset is
read-only here: the run folder holds no YOLO labels, no `data.yaml` and no
masks, and deleting the scratch cache costs only a rebuild. A one-epoch run on
the mask fixture is exercised end to end by
`tests/test_pipeline_yolo_seg.py::test_yolo_seg_trains_from_coco_masks_for_one_epoch`,
which imports the fixture through the command and then trains it; the test is
the reproducible demo until a real CVAT batch exists.

## Training Mask R-CNN from the same masks

`mask_rcnn` is the non-Ultralytics sibling: torchvision reads the canonical
`dataset.json` directly, so no framework-specific intermediate is written for
it. Polygons are rasterized into instance masks at load time, torchvision's
reserved background label 0 is added to the targets and removed from the
predictions, and the pretrained detection heads are rebuilt for the dataset's
class count. The same protocol, early stopping, shared evaluator and artifact
layout apply unchanged:

```bash
polyx-pipeline \
  coco_dataset="$POLYX_HOME/segmentation_datasets/first_batch/v1" \
  family=mask_rcnn \
  output_dir=/path/to/executions/mask-rcnn-tracer \
  protocol.epochs=1
```

`family.weights` names the torchvision detection factory
(`maskrcnn_resnet50_fpn_v2` by default). Setting it to `none` builds an
untrained model, which is useful for offline debugging when the pretrained
weights cannot be downloaded. The one-epoch demo is
`tests/test_pipeline_mask_rcnn.py::test_mask_rcnn_trains_from_coco_masks_for_one_epoch`,
and the real Lightning loop is exercised by
`test_one_epoch_completes_under_the_real_lightning_loop`.

The two segmentation families are proven interchangeable, and the model is the
only variable:

- `test_both_segmentation_families_resolve_the_same_protocol` asserts that
  `resolved_protocol.yaml` parses to the same mapping across a YOLO-seg run and
  a Mask R-CNN run over the same dataset (YAML equality, not byte equality);
- `test_the_shared_evaluator_scores_both_segmentation_families_identically`
  asserts the same figure names, criteria and operating-point scores from
  identical prediction geometry;
- `test_benchmark_augmentation_is_the_true_common_subset` asserts that both
  families declare and apply the same subset and the same HSV/flip magnitudes,
  and that `mosaic` is not part of the benchmark;
- `test_the_two_families_apply_the_same_effective_hsv_and_flip` compares the
  torchvision-side transform against Ultralytics' own `RandomHSV`/`RandomFlip`
  for the same seed, so parity is asserted on the pixels and boxes, not on the
  transform names.

## How one epoch is trained

`lightning_loop.py` owns the loop, the callbacks and the shared module
behaviour. An adapter supplies two objects and nothing else:

- a `LightningModule` with the model, `training_step`, `validation_step` and
  the family's native export;
- a `LightningDataModule` with the training and validation loaders.

The shared module provides the rest, so a family cannot change it:
`configure_optimizers` (the protocol's optimizer, weight decay, momentum,
warmup and cosine schedule), the validation prediction buffer, and the score
the callbacks act on.

- At `on_validation_start` the YOLO families export the epoch's native snapshot;
  `validation_step` then predicts from that file, in batches. Ultralytics'
  predictor fuses and freezes the network it is handed, so the live training
  network is never passed to it.
- `on_validation_epoch_end` scores the collected COCO predictions with the
  shared evaluator and logs `with_class_score`. That single value is what
  `EarlyStopping` and `ModelCheckpoint` read; Ultralytics' own validator never
  runs and no discarded figures are presented as a cross-check.
- `on_validation_end` (after both callbacks have run) writes the progress
  record and, for YOLO, has already written the epoch snapshot the validation
  used.

Mask R-CNN follows the same shape with torchvision's own pieces: a
`DataLoader` over the canonical COCO instances and their rasterized masks, the
detector's own loss dictionary summed into one Lightning loss, and the same
optimizer and schedule. Its per-epoch checkpoints hold the model state dict, and
validation carries the detector's own masks into the shared evaluator rather
than through polygons: torchvision's paste runs in bounded chunks
(`MASK_PASTE_CHUNK` masks at a time) because pasting every candidate at the
original resolution would ask for tens of gigabytes on a 4K plate, and each
chunk becomes a bit-packed mask so a whole split stays in memory. The paste is
still torchvision's own; the adapter replaces only the transform's `postprocess`
call, never the model. Validation runs one image per step for the same reason:
a batch of eight plates would multiply that peak by eight.

Checkpointing, selection and stopping are Lightning's own callbacks, configured
once in `build_trainer`:

- `ModelCheckpoint(monitor="with_class_score", mode="max", save_top_k=-1,
  save_last=True)` keeps every epoch and names the strictly best one. A gain
  of any size replaces the best; the delta plays no part here.
- `EarlyStopping(monitor="with_class_score", mode="max",
  patience=<protocol>, min_delta=<protocol>)` counts non-improving validation
  epochs against the delta and stops the loop. A gain smaller than the delta
  therefore still replaces `best.pt` while patience keeps expiring.
- An atomic `CheckpointIO` writes each checkpoint beside its destination and
  renames it into place, so `last.ckpt` is never a torn file when a time limit
  arrives mid-write.

The family-native export (`epoch_NNN.pt`, and `best.pt` restored from the kept
checkpoint) keeps its historical shape for compatibility. An Ultralytics `.pt`
is not a Lightning checkpoint and is never used for resume. Staged or imported
weights initialise a new run; they are an initialization, not a resume point.
If a resume request has no Lightning checkpoint, the execution refuses instead
of silently restarting the epoch loop.

A checkpoint is bound to one execution. `execution_identity.json` and the
checkpoint's own engine block carry the same record: the resolved family
(name, framework, task and weights declaration), the initialization-weight
identity, the protocol and the dataset fingerprint. A pinned weight is
identified by the SHA-256 digest verified against the manifest, so the record
survives a move to another node; an unpinned weight is identified by its
declared name. Resume compares every part and refuses a mismatch with an error
that names the field — a compatible tensor shape does not make another family,
variant, initialization or protocol the same execution. The progress heartbeat
is never consulted for identity, an epoch count, a winner or a stop.

The Lightning checkpoint also records its best file as an absolute path.
Moving the execution makes that prefix stale, so the reference is verified
before it is resolved by file name inside the execution's own
`checkpoints/lightning/` directory: the old prefix is accepted only when it is
that same position in another checkout and its directory no longer exists, and
a reference anywhere else is refused — even when a file of the same name
exists locally — rather than read from an external location. Every checkpoint
read the
pipeline owns — recovery metadata, epoch inspection, `Trainer.fit` resume and
the publication re-validation — uses restricted `weights_only=True` loading,
with no unrestricted fallback. A checkpoint that needs a wider unpickler, or
that carries no verifiable identity record, is a legacy checkpoint: it is
refused with an explanation and left untouched, because it cannot be proven to
belong to this execution.

Publication re-validates the kept checkpoint once and scores that run, rather
than carrying the last epoch's figures forward. `metrics.json` and `best.pt`
therefore always describe the same weights, including after a resume whose
remaining epochs never improved. The committed checkpoint also carries the
fit's own record — the precision Lightning actually ran, the device, the
verified weights and the augmentation — so a publication recovered after the
last epoch states the same facts instead of inventing them.

The snapshot also names the dataset it trained on, as one digest over every
image and label it resolved. A resume compares that digest against the dataset
the new invocation resolved and refuses a mismatch: relabelled images or an
edited COCO export are a different dataset, and the kept weights and best
figures belong to the bytes that produced them.

Both the native export and `best.pt` are written from the live Lightning
network, without the staged checkpoint's `ema` entry: Ultralytics prefers an
`ema` key over `model` when loading, so re-saving the staged file would validate
and keep weights that never trained in this run. Validation loads a fresh
inference wrapper from that live-weight snapshot. Ultralytics' predictor fuses
and freezes the network it is handed, so scoring with the live training module
would break the next backward pass; the two-epoch real-framework test guards
this. `tests/test_pipeline_best_selection.py` pins the two thresholds and the
fact that patience survives a preemption.

On a machine without a GPU, Lightning substitutes `bf16-mixed` for the requested
`16-mixed`. `training_state.json` records `amp_requested` (`16-mixed`) next to
`precision` (`bf16-mixed`) and derives `amp_active` from what actually ran, so a
CPU execution never claims FP16. FP16 itself remains a GPU acceptance check.

The wrapper is not merely import-compatible: `tests/test_pipeline_real_framework.py`
builds `YOLO("yolov8n.yaml")` offline, rebuilds its head for the fixture's three
classes and runs one real training epoch and prediction pass under real
Lightning.


## Sweeps

A hyperparameter search is a Hydra Optuna multirun, not a campaign. It runs
inside one allocation, one trial at a time, and reuses its SQLite study when the
same study name and storage are supplied:

```sh
python -m polyx.pipeline.sweep_app --multirun \
  output_dir="$POLYX_HPC_WORK/results/sweep-<timestamp>" \
  data_yaml="$POLYX_HOME/data/data.yaml" \
  hydra.sweeper.n_trials=20
python -m polyx.pipeline.sweep_best --output-dir "$POLYX_HPC_WORK/results/sweep-<timestamp>"
```

- `output_dir` is the sweep root; it is required and is not a trial directory.
- The study file derives from `hydra.sweeper.study_name`, so overriding only the
  name also moves the SQLite file; `sweep_best` resolves the same path. It is
  never on scratch, and a resumed multirun extends the same study.
- `PolyxOptunaSweeper` injects the actual study trial number into each job as
  `sweep_trial_id`; identity never comes from parameters or Hydra's resettable
  job index. Before asking for new trials it scans the persisted records and
  recovers every trial left `RUNNING` from its committed Lightning checkpoint: a
  trial that has one resumes from it and never retrains a committed epoch, a
  trial without one retries the same parameters in a clean directory, and one
  whose execution finished but never reached Optuna is told from its own
  published metrics. A recovered trial keeps its study number. The trial lease
  is taken before the directory is prepared, so a duplicate job stops at the
  lease instead of deleting the work of the process that owns the trial; two
  leases under `trials/.locks/` keep runners apart — a job holds
  `trial_NNN.lock` while it trains and a runner holds `trial_NNN.recovery.lock`
  while it relaunches one, so the recovery and the job it starts never block
  each other. The lease carries its owner's host and pid, so a lease whose local
  owner is gone is taken over at once; an owner that cannot be probed (another
  node) is taken over once it has shown no activity — no `progress.json` write
  — for `POLYX_LEASE_TTL` (an hour by default), so a killed job cannot block
  resumption. A directory belongs to a study only when its record names that
  study **and** that database; every trial publishes the same `record.json`
  through one writer, and a trial whose number Optuna never sampled has no
  parameters to retry and is left untouched.
- The resolved study name and storage are written once to
  `<output_dir>/sweep_config.yaml` and reused by `sweep_best`. The export
  resolves the winner strictly by `study.best_trial.number` and requires the
  winner's record (same trial and study), `completion.json`, readable
  `metrics.json` and `checkpoints/best.pt`; a partial directory is reported as
  missing instead of being exported.
- The search space lives in `hydra.sweeper.params` and may only touch protocol
  hyperparameters; split, seed, augmentation subset and the evaluator are fixed.
  The sampler is a TPE seeded from the protocol, direction `maximize` and no
  pruner: trials are separate processes, so Lightning early stopping stops each
  one.
- The objective is the shared evaluator's with-class score, the same number a
  single execution reports.
- `python -m polyx.pipeline.sweep_best` reads the plugin's
  `optimization_results.yaml` and the per-trial artifacts and writes
  `<output_dir>/sweep_best.json` with the winning parameters, value, criterion
  and trial directory.

`python -m polyx.pipeline.sweep_app --multirun` is the only sweep entry point,
locally and on the cluster; a sweep is submitted by a job script of your own that
runs exactly that command, since `cluster/` ships the smoke and campaign jobs
only. `sweep_space.py` refuses any declared name outside
`protocol.<searchable field>` and any direction other than `maximize`, so split,
seed, augmentation subset and the evaluator cannot enter the search space. The
plugin path is proven by `tests/test_pipeline_optuna_multirun.py`, including
study resume, the fixed-field guard and the best-artifact step.

## Decisions and vocabulary

See [ADR-0007](adr/0007-one-lightning-loop.md) for the single-loop decision,
[ADR-0009](adr/0009-coco-segmentation-dataset.md) for the COCO segmentation
dataset, [ADR-0010](adr/0010-optuna-objective.md) for the shared optimization
objective, and the [glossary](../GLOSSARY.md) for *run*, *protocol*, *campaign*,
*segmentation training dataset* and *COCO mask dataset*.
