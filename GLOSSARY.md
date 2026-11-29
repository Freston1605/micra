# Glossary

The project's domain language. Terms here are the ones code, docs and
conversation should use; when a term is missing or fuzzy, sharpen it here
first instead of letting a second meaning into the code.

## Run

One execution of a pipeline. The word is generic and is always qualified by
the pipeline that ran: **detection run** (the canonical engine over a set of
images), **training run** (one config-driven execution of the headless
pipeline), **evaluation run** or **validation run**. Some shipped identifiers
(`RunResult`, `run.json`, `load_run`) keep the unqualified name for historical
reasons; they are documented legacy, not a second meaning of the term. A
**training execution** is the concrete folder of artifacts one run produced.

## Protocol

The framework-neutral part of a training configuration: split, seed, epochs,
batch, image size, optimizer, learning rate, momentum, weight decay, schedule,
warmup, augmentation subset, AMP and early stopping. Every family adapter
consumes the resolved protocol unchanged, so the model is the only variable in
a benchmark. The resolved protocol is written verbatim into each training
execution's artifacts. _Avoid_: hyperparameters (too narrow — it also fixes
the split and the evaluator).

## Selection split

The dataset fold a training execution, a campaign job or a study trial reads
to decide what is kept: the checkpoint, the ranked family or the trial value.
It is always `val`, and it is fixed rather than configurable: a composed
protocol, a campaign job or a study override that names any other fold
(`train`, `test`, …) is refused before the first fit or trial, with an error
that names `val` and the reason. Selection must stay independent of the
report, so the fold that chooses is never the fold that is published as the
final result. The default is unchanged: a run that names no split selects on
`val`. Contrast **held-out test split**.

## Held-out test split

The `test` fold of a dataset: images reserved for the final, one-time
evaluation of the kept model. It is never read while training, validating,
selecting a checkpoint, ranking a campaign family or optimizing a study
trial, and it never contributes the selection score. Scoring it during
selection would quietly turn it into a second validation fold and make the
reported number optimistic. Held-out evaluation is a separate step from the
training pipeline, not part of it. The cohort scored there must declare the
execution's own classes, in the same order; a cohort that renames or reorders
them is refused, and the result records whether the cohort was the
execution's declared dataset or an external one, beside both fingerprints.

## Dataset fingerprint

The one digest over the exact files a headless execution trains and scores on:
the `data.yaml`, every resolved image of `train`, `val`, a declared `test`
fold and the protocol's evaluation split, and each of their label files, keyed
by its place in the dataset (relative to the declaration, or to its own split
when that split lives outside it). It records what the bytes are, not where
they sit, so relocating a dataset keeps the identity while a relabelled image
or a replaced photo changes it. A resume compares the digest and refuses a mismatch instead of
restoring weights that belong to other bytes. Only files in a resolved split
count: a neighbouring folder of plates is not part of the dataset.

## Execution identity

The one record that says which training execution a Lightning checkpoint
belongs to: the resolved family (name, framework, task and weights
declaration), the **initialization-weight identity**, the protocol and the
[dataset fingerprint](#dataset-fingerprint). It is written as
`execution_identity.json` in the execution directory and embedded in every
checkpoint the engine writes, so a resume compares the requested execution
against the state it would restore. The initialization-weight identity is the
verified SHA-256 digest when the run starts from pinned weights, and the
declared name otherwise. A mismatch is refused by field; a checkpoint with no
verifiable record is a legacy checkpoint and is not resumable.

## Resume checkpoint

The one Lightning checkpoint a resumed execution restores:
`checkpoints/lightning/last.ckpt`, or the newest per-epoch file when no `last`
exists. It is the authority for completed epochs, the kept checkpoint and its
score, and early-stopping state. Its engine block carries the
[execution identity](#execution-identity); the checkpoint is read only with
restricted (`weights_only=True`) deserialization. Lightning records the best
checkpoint as an absolute path, so the reference is verified before it is
resolved by file name inside the execution's own `checkpoints/lightning/`
directory: a moved execution keeps that same position in another checkout and
its old directory no longer exists, so it still resumes, while a path anywhere
else is refused even when a file of the same name exists locally. The progress
record is never a resume checkpoint, and staged or imported weights initialise
a new run rather than continuing one. _Avoid_: progress snapshot (it is a
heartbeat, not the resume authority), best.pt (the native export, not a
Lightning resume point).

## Campaign

One benchmark over several model families under the identical protocol: a single
Hydra **multirun** whose jobs are the families, launched inside one allocation,
with one training execution per family under a common campaign root. The model
family is the only variable; the protocol, datasets and evaluator are shared.
A campaign is not a **study**: hyperparameter search belongs to Optuna trials,
not to the campaign itself. The cluster campaign is one SLURM job that runs the
families sequentially, never an array of jobs. A resubmission with
`resume=true` verifies a finished family's **execution identity** and
[dataset fingerprint](#dataset-fingerprint) before reusing its published
metrics; only a family that still matches is skipped.

## Study

The persistent Optuna optimization problem: one named SQLite file on the work
filesystem, one direction (maximize the with-class score), one seeded sampler
and the declared protocol-only search space. A study outlives the job that
created it; a later run with the same name and storage resumes it instead of
starting a new one. The best trial of a study is saved with the experiment
artifacts.

## Trial

One suggested configuration inside a study, executed as one normal training
run. A trial changes only declared protocol hyperparameters; split, seed,
augmentation subset and evaluator stay fixed. Trials are independent processes,
so the study does not prune across them — Lightning's early stopping stops an
individual trial. A trial killed by a time limit keeps its study number and is
recovered from its committed Lightning checkpoint, exactly as a single
execution is: the checkpoint, not the progress record, says which epoch
continues and which score the study receives.

## Sweeper

The Hydra plugin (`hydra-optuna-sweeper`) that turns the declared search space
into trials, runs them one at a time and records the returned objective value
in the study. `python -m polyx.pipeline.sweep_app --multirun` is the only sweep
entry point; there is no second in-process loop, so a search cannot declare a
different objective or space from the one the plugin consumes.

## Objective

The single number a trial returns and Optuna optimizes. In this pipeline it is
always the shared evaluator's **with-class score** on the real-domain
validation split, never a family-specific metric, mAP-only figure or
localisation score. Localisation is reported beside it, not optimized instead
of it. Decided in ADR-0010.

## Segmentation training dataset

The canonical set of human-annotated masks used to train and benchmark the
segmentation families of the headless pipeline. It is produced outside Poly-X
(CVAT by default), imported through the same headless command, audited with the
existing dataset audit for class distribution and polygon validity, and stored
as a versioned tool output under the user data dir. It is not a detection run
artifact — those folders stay box-only under ADR-0002 — and it never contains
machine-generated masks. Decided in
[ADR-0009](docs/adr/0009-coco-segmentation-dataset.md).

## COCO mask dataset

A segmentation training dataset in COCO instance-JSON form: `images`,
`annotations` (each with a polygon `segmentation` and a `category_id`) and
`categories`. The canonical on-disk mask format of the pipeline: conversion to
a family's expected format happens at job time into scratch, never into a
second canonical format. A split is carried as an image-level `split`
attribute; polygons are required because the project has no RLE codec, so an
RLE-only export is rejected at import. _Avoid_: mask PNG (that would be a
derived raster, not the canonical dataset).

## The triptych

The three saved views of a detection run over one plate: the
**predictions** view (class + confidence labels), the **GT** view
(ground truth in the class colours) and the **combined** view
(predictions under a GT overlay in the GT colour with GT-prefixed
labels). One folder per model per run. Owned by the plate annotation
module; the boxes' thickness scales with the plate and an unknown class
gets one fallback colour everywhere.

## User data dir

The per-user writable home of everything Poly-X generates: the models
cache, detector runs, training runs and correction datasets
(`%LOCALAPPDATA%\polyx` on Windows, `~/Library/Application Support/polyx`
on macOS, `~/.local/share/polyx` elsewhere; `POLYX_HOME` overrides).
Avoid: the repo-root `runs/` folders — those are legacy locations of
older versions, not the location. Decided in ADR-0001.

## YOLO-label codec

The module (`polyx/core/labels.py`) that owns the YOLO `.txt` format and
its folder conventions for the whole program: parse, serialize, locate
(the `images/` ↔ `labels/` mapping, both directions), `classes.txt`, and
the EXIF-safe image size. One contract, one owner: it is the only import
path for label I/O, and no module — including `polyx.core.data` — carries
a second codec or re-exports these names from the package roots.

The conventional layout pairs a dataset root's `images/` with a sibling
`labels/`, mirroring the relative subpath (`images/train/a.jpg` ↔
`labels/train/a.txt`); no split name is hard-coded. Reads prefer the
conventional file and fall back to a legacy same-directory or nested
`labels/` file with a warning; writes go to the conventional location, or
next to the image in a plain folder. An explicit GT folder is a flat
override (flat read, then mirrored read, flat write). `classes.txt` lives
at the dataset root for a split layout and in the folder itself for a
plain one. `data.yaml` is not the codec's, and the codec never parses YAML.
Class-name precedence today is explicit `class_names` → `classes.txt` →
`STUDY_CLASSES`. The dataset declaration (`polyx.core.data.yolo`,
`DatasetDeclaration`) owns the YAML names and supplies `class_names`.
This fallback is a **dataset-label** convention, not a run reader:
pre-canonical run folders are not opened by it (see *Canonical run folder*
below).

## Dataset declaration

The resolved `data.yaml` of a YOLO box dataset: the dataset root (`path:` when
declared, otherwise the file's folder), the ordered class names, the declared
`nc` when present, and each split's location and membership. Owned by
`polyx/core/data/yolo.py`; the audit, the headless resolver, the held-out
cohort and the Trainer page read it instead of parsing the YAML themselves.
The canonical COCO mask dataset keeps its own reader and is not a second YAML
declaration. _Avoid_: dataset config, dataset file (they name the bytes, not
the resolved facts).

## Split declaration

One split of a dataset declaration: its **kind** (`directory`, a `.txt` list,
or a file that is neither), its resolved path, whether that path exists, and
whether it lives outside the dataset root. Its images are walked or read on
demand — a directory recursively, filtered by the supported image extensions
and sorted; a list in authored order. A split the declaration does not name is
absent, not empty; a declared path that does not exist is a folder with no
images. The headless box resolver refuses list and file splits by name; the
audit reads them and warns that they cannot be trained headlessly.
_Avoid_: split config, fold path.

## Detection run

One execution of the canonical engine (`polyx/core/detection_run`) over a set
of images and one or more loaded models. It decodes, calibrates, reads GT,
predicts, measures, matches, draws and persists; its output is a `RunResult`
and a canonical run folder. There is no second "headless" or "GUI" detection
engine: the GUI runs this one on a thread and the CLI runs it synchronously.

## RunResult

The Qt-free record of a detection run (`polyx/core/detection_run/result.py`):
`run_dir`, the selected images, the active models in dense engine order, the
`RunParams`, per-image calibrations, the per-model `ImageResult` lists,
aggregate metrics, status (`completed` / `aborted` / `failed`), error,
skipped images and timestamps. Reports, the CLI and `load_run` consume it;
the GUI adds signals and review verdicts on top but does not extend it.

## Dense model index

The engine's zero-based key for the models that actually ran (`0..N-1`), and
the same key used by `RunResult.results`, `DetectorState.results`, review
verdicts and the Run-page previews. The real `model_slots` index is a pre-run
loading detail and never appears in result keys. The run-start model snapshot
is a value copy of the active models in dense order taken at execution start,
after the runner prepares the models, configuration and folder. The previous
snapshot and review remain available if that preparation fails.
`DetectorState.model_at()` resolves a label from the published
`RunResult.models`, else that snapshot, else the current slot at the index.
_Avoid_: slot index as a result key

## Operating point

The confidence threshold a run is scored at, together with the criterion used
to count its errors. Two criteria are legitimate and disagree by construction:
**localisation** asks only whether the particle was found, while **with class**
also requires the polymer, so a well-placed box with the wrong class is a false
positive of the predicted class and a false negative of the true one. Every
figure names the criterion it uses. A *recommendation* sweeps the confidences
the run observed and returns the best one under a named criterion. The module
that owns both the arithmetic and the criteria is
`core/detection_run/operating_point.py`.
_Avoid_: F1 (unqualified), score

## Tiling mode and plan

The decision about splitting a large photo before inference. The **mode** is
`auto` (tile only above a threshold), `always` or `never`; these are the only
values accepted at any boundary — legacy Spanish spellings are no longer read.
The **plan** is the
geometry of one tiled photo — tile side, overlap, tile count and the photo's
longer side — recorded in `run.json` instead of prose, so a reader can phrase
it in their own language. A photo with no plan goes through in a single pass.
The decision, its geometry and its sentence belong to `core/detect/tiling.py`;
neither a page nor the engine formats the numbers again.
_Avoid_: mosaic (in code), `siempre`/`nunca` (legacy spellings, not values)

## Calibration refusal

How the Viewer answers a drawing that cannot support a µm/px — a zero-length
line, a non-positive real size, two coincident points or three collinear ones.
It is **refused by name**: a stable English token whose sentence is chosen
where it is shown. Nothing is applied — the µm/px in force stays — and the
drawing stays on screen, so the same points can be finished with another real
size. It is never a zero scale: zero is a scale, and every size computed with
it would silently come out zero.
_Avoid_: "calibration failed" (does not say what happened to the scale),
0 µm/px as a refusal

## Per-image calibration index

The canonical English CSV `calibration_index.csv`, with the headers
`image,um_per_px`, that supplies one µm/px scale per image basename. It is the
safe source for crops where the Petri dish is not visible: a single batch-wide
manual scale would mis-size photos shot at different distances. The file is
named explicitly, never searched for; a missing row is a warning
(`image_not_in_index`) and never a silent fallback. The legacy Spanish files
and headers are refused by name. Because the basename is the lookup key, an
index-calibrated batch must give every photo a unique basename: two images with
the same name in different folders are refused before inference rather than one
row silently scaling both.
_Avoid_: calibration index CSV (ambiguous: could mean a legacy file),
batch-wide fallback for crops

## Warning code

A stable English token recorded in an artifact when a measurement cannot be completed as requested. It names what happened; the sentence a person reads is chosen at display time, and numeric details travel as separate structured values.
_Avoid_: warning message, error text

## Model alias and display name

Two values for the same model. The **alias** is the stable, filesystem-safe
folder key inside a run (`model_1`, or the weights stem / a name somebody
typed); it is an artifact and is never translated. The **display name** is the
prose the interface and the report show: `_("Model %(n)s")` when the alias was
generated, and the alias verbatim when it was chosen. The `alias_generated`
flag on `ModelInfo`/`ModelSlot` says which, and
`core/detection_run/identity.py` owns the resolution.
_Avoid_: model name (ambiguous), translated alias

## Canonical run folder

The folder a detection run owns, written by the canonical engine:
`run.json` (schema version, status, params, models, calibrations, metrics and
image records) plus `detections.csv` (predictions only) and one folder per
model alias with the triptych PNGs, `labels/*.txt` and `classes.txt`. Read it
with `load_run`; do not add a second schema. Pre-canonical folders
(`summary.json` + `centroids.csv`, old GUI per-model labels and legacy
calibration index CSVs) are legacy inputs: new code does not read them, and the
CLI and Viewer report that an old run needs an older version of Poly-X. The
canonical per-image index is a distinct, English-only file; see
[Per-image calibration index](#per-image-calibration-index).

## Machine-readable artifact

A file whose content carries a token that a program reads or writes across a disk boundary. This is the unit the vocabulary spec covers: neither pixels nor translated prose are artifacts in this sense, and neither is state that never reaches a file. Every machine-readable artifact belongs to one of four classes.
_Avoid_: output, file, report (as umbrella terms)

## Canonical run artifact

A machine-readable artifact written by a detection run into the folder it owns: its manifest, prediction table, per-model labels and report identifiers.
_Avoid_: run output

## Cross-cutting log

A structured record of events written by several modules to one shared contract, not owned by a single detection run.
_Avoid_: debug log, console output

## Tool output

A machine-readable artifact written by a supporting tool — training, evaluation, export or preference storage — outside a detection run's folder.
_Avoid_: run artifact

## Legacy input

A machine-readable artifact from a pre-canonical format. New code neither reads nor writes it.
_Avoid_: legacy run (when the file, not the run, is meant)

## Report section

One numbered, self-contained part of the HTML report — summary, methods,
gallery, and so on — chosen before the report is rendered. A section has a
stable id that doubles as its HTML anchor, so a link into an archived report
keeps working; the id is a key, not a translated word. Its visible title is a
translated English message.
_Avoid_: tab, chapter, page

## Batch (report)

The set of detections a report describes, after any narrowing to a chosen
subset of images. Every total, figure and table in the document describes
this same set; the report never mixes one batch's numbers with another
batch's images.
_Avoid_: run (the run is the recorded execution, which may be wider),
selection

## Shape bodies (report)

The two section bodies the shape pass produces in one go: the particle-shape
section and its size-by-folder companion. They share the per-class size
grouping, so they are computed once and read from `ReportContext`.
_Avoid_: form results, shape tuple

## GT (ground truth)

The manual annotation of an image, stored as a YOLO `.txt`. An existing
`.txt` IS the GT even with zero boxes: a reviewed empty plate is data
(those particles the detector finds there are false positives), not an
absence of annotation. Predictions are never written next to the photo —
that would destroy the GT irrecoverably.

## Reviewed negative

An image a person marked reviewed with zero particles. Its YOLO `.txt`
exists and is empty: the file is the decision, it stays in the ground truth
as a true negative, and any detection there is a false positive. A missing
label file is not a reviewed negative — nobody has said the plate is empty —
and the dataset audit refuses it with `images_without_labels`. An image is
eligible when this file exists; the audit gate refuses ineligible images and
scoring enumerates only eligible ones. The codec's `find_label_file` is the
audit's authority on where it may live. A native Ultralytics trainer reads
only the conventional mirror or a plain same-directory file; the audit
refuses any other codec location (`label_location_not_native`) rather than
let that trainer read the image as background.

This is the YOLO box path's rule. The COCO mask path cannot apply it yet:
until the export carries a per-image review marker, an image with no
annotations cannot be told from one nobody reviewed. See *GT (ground truth)*
and `docs/hpc-training-pipeline.md`.

_Avoid_: empty image, background image (training's reserved background class
is a different idea). See *Census honesty*.

## Pre-annotation

A run's prediction labels (`.txt` with the confidence as a sixth column)
reopened in the Labeller as a starting point: counting 500 particles from
the model's boxes is another task than doing it from zero. The confidence
column is what keeps the record while the boxes are corrected.

## The study's classes

`["PET", "PP", "LDPE"]` — the fallback class list when no `classes.txt`
governs a label file. Defined once, in the codec. Not the same thing as
the per-class interface colours in `gui/theme.py`: those are domain data
that must not change with the theme; this is the class order.

## Census honesty

The Labeller's rule that a `.txt` is written only for images that were
marked reviewed or drawn on. "Reviewed, zero particles" is a datum; an
image barely glanced at must not be recorded as reviewed. The policy
lives in the GUI flows — the codec writes exactly what it is told.

## Editing core

The one Qt-free implementation of box editing (`polyx/core/editing.py`):
the box under edit in absolute image pixels, its normalized YOLO currency
through the label codec, and a per-image editor that owns the boxes, the
selection, the bounded undo history and every gesture — draw, move, resize
by handle, delete, clear, class assignment. Both annotation canvases are
thin Qt shells over it, so the 2 px census minimum, the handle geometry,
one undo entry per gesture and the active class are defined once and cannot
drift between pages. Hit-test distances arrive in image pixels: the shell
turns its roughly constant widget distance into that through the current
zoom, which is why the core never needs Qt.
_Avoid_: canvas logic, editor widget (the widget is the shell).

## Source language

English. It is the language every user-facing string is written in, and the
English sentence is the message id itself: there is no separate key. The
source language is also the fallback — a missing translation renders the
English msgid, which is correct text rather than an error. Owned by
`polyx.core.i18n`; decided in ADR-0003.

## Target locale

A language tag that has a catalog directory, such as `es`. The tag is the
directory name under `src/polyx/locales/`, so adding a locale is adding a
directory. A regional tag resolves through its language first (`es_AR` →
`es`) and then to English; it is not a separate catalog unless one exists.
Not to be confused with the source language: the source is always English,
the target locale is what the reader asked for.

## Catalog (catalogue)

The translation file for one target locale:
`src/polyx/locales/<tag>/LC_MESSAGES/messages.po`. The `.po` is the
translator handoff — plain data, openable by any CAT tool or text editor,
with the English msgid, the translated `msgstr` and the source locations.
`messages.pot` is the committed template every catalog is merged from; the
`.mo` next to each `.po` is the compiled build artifact the runtime reads,
never hand-edited and never committed. The catalog is the only home for
translated text; Python holds English only.

## Extraction

The step that walks the source tree for translation calls (`_`, `ngettext`,
`pgettext`, `npgettext`, `N_`, `lazy`) and writes the committed template
`src/polyx/locales/messages.pot`. Run it with
`python tools/i18n/cli.py extract` whenever a call is added, removed or
moved: editing source shifts line references, and the audit fails while the
template disagrees with the tree. Babel performs the walk; the project
extractor also sees calls inside f-strings.

## Pseudo-locale

A generated, development-only catalog (`qps_ploc`) whose translations are
bracketed and accented so every translated string is visibly mangled. It is
there to make an unextracted string obvious by eye — an English sentence on
screen is a string that bypassed the translation call — and to expose layout
truncation. Generated with `python tools/i18n/cli.py pseudo`, selected with
`POLYX_LOCALE=qps_ploc`, gitignored and excluded from the wheel. It is not a
shipped locale and not part of any gate.

## MICRA

The project's display name: *Microplastic Identification, Counting and
Recognition Application*. The distribution and the repository are `micra`.
`polyx` stays as the import package, the console-script prefix and the
`POLYX_*` environment prefix until the post-paper identifier rename, so a
`polyx` in code is a legacy identifier, not the product name. Decided in
[ADR-0011](docs/adr/0011-linux-first-distribution-scope.md).
_Avoid_: Poly-X (that is the upstream project), Micra (lowercase) for the
display name.

## Upstream project

`CrissFerrada/Poly-X-Microplastics`, where the code originated and whose author
keeps the name Poly-X. It is neither "the old version" nor "the unmaintained
one": this repository is a derivative, and the documentation makes no claim
about the upstream's status.
_Avoid_: original repo, parent (as a name for the project).

## Derived work

The whole of MICRA, as a modification of the upstream project under the same
MIT licence: the original copyright notice is preserved and one line is added
for the current maintainer. Credit is by role, not by ownership — the upstream
author wrote the original work, the maintainer continues it.

## Author

The person who created the original work: Cristofher Ferrada, recorded in
`LICENSE`, `[project].authors` and, once it exists, `CITATION.cff`. Not the same
as the maintainer, and not the same as the GitHub owner.
_Avoid_: owner, maintainer (for this role).

## Maintainer

The person who answers for the current codebase, receives security reports and
signs releases: Franco Ignacio Valdés Navarro, recorded in
`[project].maintainers` and `SECURITY.md`. The role moves with the work, not
with the repository's GitHub account.

## Pre-alpha

The project's status until the paper's artifact is archived: usable by the
maintainer and named collaborators, with no general-public support promise.
Every install instruction assumes a person who has been told how to run it.
Decided in [ADR-0011](docs/adr/0011-linux-first-distribution-scope.md).
_Avoid_: beta, release candidate, "ready" (none of them is true yet).

## Release

One immutable tagged artifact set: a tag on `main`, a GitHub release carrying
the tagged files and — once archived — a DOI. A branch is never a release, and a
release is never re-cut; a mistake is fixed by the next version. Publication is
an event inside a release, not a synonym for it. Decided in
[ADR-0011](docs/adr/0011-linux-first-distribution-scope.md).
_Avoid_: version (that is the number), deploy.

## Channel

How the software reaches a machine: a source checkout (`uv sync`), a container
image (Apptainer or OCI), or an index (PyPI). A project can have several, and
the README names the supported ones. Decided in
[ADR-0011](docs/adr/0011-linux-first-distribution-scope.md).
_Avoid_: distribution (it names all three at once, or the act of publishing).

## Publication

Uploading built artifacts to an index, today only PyPI. It is deferred until
the cluster smoke passes, and the first one is the pre-release `2.1.0a1`
rehearsal. Decided in
[ADR-0011](docs/adr/0011-linux-first-distribution-scope.md).
_Avoid_: release, upload (as a synonym for the whole release).

## Supported platform

An (operating system, Python version, surface) triple that CI exercises.
Support is a claim about testing, not about intent: Linux x86_64 is Tier 1,
Windows is best effort without CI, macOS is unsupported. Decided in
[ADR-0011](docs/adr/0011-linux-first-distribution-scope.md).
_Avoid_: "works on" (untested), a tier without its triple.

## Installer

The retired script that built a run environment from a source copy
(`install/bootstrap.py` and its wrappers). A lab machine is set up with `uv
sync`; a cluster runs the container image. `pip` and `uv` install packages, not
this project. Decided in
[ADR-0011](docs/adr/0011-linux-first-distribution-scope.md).
_Avoid_: setup, bootstrap (as the name of the current path).

## Retired: frozen application

The PyInstaller bundle (`tools/packaging/polyx.spec`). It was never signed,
notarised, built in CI or shipped, and the fix for its dead `assets/` path is
deletion rather than repair. Retired in
[ADR-0011](docs/adr/0011-linux-first-distribution-scope.md).

## Retired: `tr()`

The old translation function that looked up a Spanish sentence in
`polyx/core/translations_en.py` and returned English. It is no longer
current: the module is deleted, Spanish is no longer a key, and the name
collided with Qt's own `tr()`. Say `_()` (or `ngettext`/`pgettext`) from
`polyx.core.i18n`; an old document that still calls `tr()` the translation
layer is describing the scheme ADR-0003 replaced.

