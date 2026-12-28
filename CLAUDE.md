# MICRA — Microplastic Identification, Counting and Recognition Application

**Status:** pre-alpha (ADR-0011)
**Display name:** MICRA · **Distribution:** `micra` · **Repository:** `Freston1605/micra`
**Author (original work):** Cristofher Ferrada · PhD (c) in Chemistry · PUCV
**Maintainer:** Franco Ignacio Valdés Navarro · Laboratorio de Química Ambiental, PUCV
**Version:** 2.0.0
**GitHub:** https://github.com/Freston1605/micra

## Identity and scope

The project is **MICRA**; the distribution and the repository are `micra`. The
import package stays `polyx` and the `POLYX_*` environment variables and user
data directory keep their names until the post-paper identifier rename, so a
`polyx` in code is a legacy identifier, not the product name
([ADR-0011](docs/adr/0011-linux-first-distribution-scope.md),
[`GLOSSARY.md`](GLOSSARY.md)).

The supported platform is Linux x86_64 (Tier 1, exercised by CI); Windows is
documented as best effort and macOS is unsupported. The channels are a source
checkout (`uv sync --locked --extra gui`) and the Apptainer image; PyPI
publication is deferred until the cluster smoke passes.

**A new distribution channel — PyPI beyond the deferred pre-release rehearsal,
conda, Homebrew, a bundled installer or an auto-updater — requires a new ADR.**
See [`CODING_STANDARDS.md`](CODING_STANDARDS.md) for the checks every change
runs.

## 🎯 Purpose

Platform for **automated detection and classification** of microplastics (PET, PP, LDPE) by Nile Red fluorescence under UV light (254 nm) using YOLO v8/v11 models (deep learning).

It integrates the whole pipeline: **training → labelling → detection → paper-quality HTML report**.

### Publications

- **Pérez M, Parra S, Ferrada C, Bravo M, Pérez PA, Quiroz W (2024).** Development of a new methodology for the determination of PET microplastics in sediment, based on microwave-assisted acid digestion. PLoS ONE 19(12): e0314520. https://doi.org/10.1371/journal.pone.0314520
- **Ferrada C, Pérez M, Parra S, Salas E, Sepúlveda F, Bravo MA, Quiroz W (2024).** Evaluation of microwave-assisted acid/oxidant digestion method for the detection of polyethylene microplastics in Merluccius gayi fish by Nile Red fluorescent staining and image analysis. J. Chil. Chem. Soc. 69(1): 6082-6085. https://doi.org/10.4067/s0717-97072024000106082

---

## 📦 Structure

### The root and its contract

The repository has one supported surface and one frozen artifact:

- **Developer surface** (`src/`, `tests/`, `tools/`, `docs/`):
  `tools/audit` (report fixture capture), `tools/i18n` (the gettext
  extract/update/compile/audit/pseudo workflow), `tools/manual`
  (the manual chain), `tools/check.py` (the local gate: translation audit,
  suite, ruff and ty) and `tools/update_goldens.py` (characterization
  goldens). `tools/data` holds the dataset tooling: the plate split
  (`make_splits.py` + `split_manifest.py`), the read-only `inventory_dataset.py`,
  the aggregate `dataset_coverage.py` report from pinned inventory artifacts
  (including verified input digests, plate concentration by positive images
  and by boxes, and a check that fallback group names match image stems),
  the `export_renamed_dataset.py` portable export, and `dataset_transport.py`
  for ZIP packaging and read-only study preflight. The Windows batch file
  delegates to the same Python packager. See [dataset tools](tools/data/README.md).
- **Frozen user manual**: `docs/manual/` is versioned so a checkout opens it
  offline, but it predates the MICRA rewrite and still describes the retired
  installers. It is out of scope until after the paper and is not
  regenerated; the README is authoritative where the two disagree. The PDFs
  stay ignored (regenerable from `tools/manual`).
- **Local research work**: `manuscript-workspace/` is not versioned — it is
  a draft-testing workspace, material of the paper that the README keeps
  out of the repository on purpose.

```
src/                      # Source code (installable package)
└── polyx/                # The `polyx` package (importable)
    ├── __init__.py       # __version__ (single source, read by hatchling)
    ├── launcher.py       # Qt-free shim of the historic entry point
    ├── assets/           # Bundled resources (polyx.ico)
    ├── cli/              # Headless CLIs: train, eval, detect, report,
    │                     #   download-models
    ├── core/             # Engine, no Qt
    │   ├── paths.py      # Paths (ROOT, ASSETS_DIR, USER_DATA_DIR, ...)
    │   ├── platform.py   # OS differences
    │   ├── preferences.py  # One JSON file: theme, animations, locale
    │   ├── i18n.py       # gettext: _(), language(), set_language()
    │   ├── observability.py  # JSONL logs (logger_for, set_run_id)
    │   ├── yolo_wrap.py  # YOLO wrapper (Detection, YoloModel)
    │   ├── metrics.py    # TP/FP/FN, IoU, confusion matrix
    │   ├── assignment.py # Abstention: detecting ≠ identifying
    │   ├── labels.py     # YOLO-label codec: the only label I/O (.txt, classes.txt)
    │   ├── editing.py    # Box-editing core: absolute boxes, selection, handles, undo (no Qt)
    │   ├── annotate.py   # Plate annotation: palette, primitive, triptych, run-file naming
    │   ├── dataset_audit.py
    │   ├── detection_run/  # Canonical detection-run engine, folder and result
    │   ├── training.py       # Headless training engine
    │   ├── evaluation.py     # Headless evaluation engine
    │   ├── report_simple.py  # HTML report without Qt
    │   ├── detect/       # YOLO inference
    │   ├── measure/      # Segmentation and sizes over the mask
    │   ├── calibration/  # μm/pixel calibration
    │   ├── data/         # Dataset loading/validation (no label codec)
    │   ├── quality/      # Metrics, assignment, abstractness
    │   └── provenance/   # Run traceability
    ├── locales/          # gettext: messages.pot + <tag>/LC_MESSAGES/messages.po
    └── gui/              # Presentation: everything that touches Qt
        ├── __main__.py   # python -m polyx.gui
        ├── launcher.py   # Module 1: Main menu (hero + 4 cards)
        ├── theme.py      # Colour palette (Segoe UI, Nile Red RGB)
        ├── i18n_qt.py    # Qt catalogs + QEvent.LanguageChange broadcast
        ├── iconos.py     # Vector icons (QPainterPath)
        ├── marca.py      # Per-window identity (logo + name)
        ├── widgets.py    # LogoBadge, HLine, custom widgets
        ├── preferencias.py  # Preferences dialog (theme, motion, language)
        ├── pdf_export.py # HTML → PDF
        ├── report_html.py  # Compat shim re-exporting gui/report/
        ├── report/      # HTML report: render → sections → figures → batch/machine/markup/samples/particle/registry
        │                 # (+ exportables.py, a leaf: nothing in the package imports it except figures/render hooks)
        │   ├── __init__.py   # public surface: generate_report + section catalog
        │   ├── render.py     # generate_report: builds the document
        │   ├── sections.py   # the section builders + ShapeBodies (HTML blocks)
        │   ├── context.py    # ReportContext: the named inputs a builder receives
        │   ├── figures.py    # matplotlib figures (Agg)
        │   ├── batch.py      # BatchMetrics + LotForms precomputes (pure, Qt-free)
        │   ├── machine.py    # equipment table, verified training settings
        │   ├── markup.py     # HTML primitives, CSS, tables
        │   ├── samples.py    # sampling and ordering
        │   ├── particle.py   # particle card with mask overlay
        │   ├── registry.py   # section catalog, anchors, document shell
        │   └── exportables.py # article export: numbering, CSV/LaTeX/SVG/PDF/300 dpi, folder
        ├── qt.py         # PySide6 guard (extra [gui])
        ├── detector/     # Module 2: Batch analysis
        │   ├── window.py, state.py, runner.py
        │   └── pages/    # models, images, params, gt_manual,
        │                 # run, results, errors, compare, report
        ├── trainer/      # Module 3: YOLO training
        │   ├── window.py, state.py, runner.py, hw.py
        │   └── pages/    # model, dataset, params, augmentation,
        │                 # train, eval, compare, export, report
        ├── labeler/      # Module 4: Manual YOLO annotation
        └── viewer/       # Module 5: Inspection with μm/px calibration

tests/                    # Pytest (66 test modules + fixtures)
├── english_scan.py       # Spanish-remnant scanner (no LibCST)
├── test_*_english.py      # Language-convention gates
├── fixtures/             # Shared fixtures and report baselines
└── formas/               # Geometric test cases

tools/                    # Development tooling (not packaged)
├── audit/                # Report fixture capture
├── i18n/                 # gettext workflow: extract, update, compile, audit, pseudo
├── manual/               # Manual chain (capture, generate, text ES/EN)
└── data/                 # Dataset tooling: split, inventory, portable export

docs/                     # Documentation
├── manual/               # Compiled manual (versioned, offline)
├── assets/               # manual_screenshots/ (es, en, web, win)
├── architecture_review_segmentation.md  # architecture review (segmentation)
├── diagnostico_sigterm.md               # SIGTERM diagnostics + memory telemetry
└── recetas_jq.md                        # operator runbook: JSONL logs + jq recipes

legacy/                   # Previous versions (reference, not touched)

models/                   # YOLO .pt weights (dev; the user data dir holds the real ones)
runs/, runs_train/        # LEGACY (pre-ADR-0001): runs now live in the user data dir
data/                     # Labelled YOLO dataset (gitignored); split tools in tools/data/

.github/workflows/        # ci.yml (pipeline: gate, 3.12 suite, packaging,
                          # dependency review, workflow lint),
                          # pre-commit.yml (preview), publish.yml (v* tag →
                          # PyPI + GitHub release; ADR-0006)
.github/actionlint.yaml   # actionlint's one exception: publish.yml's `$/` call
                          # (temporary; cause and removal are in the file)
.github/dependabot.yml    # weekly action bumps; every `uses:` is SHA-pinned
```

> **The report package is internal.** `polyx.gui.report` exposes exactly
> `generate_report`, `SECTIONS`, `IDS_SECTIONS`, `PRESETS` and `anchor`
> (ADR-0005); the section builders, figures and precomputes are
> implementation. `polyx.gui.report_html` is a five-name compatibility shim
> over that surface, and it is what the GUI page, the CLI and the audit tool
> import. A new report section is one catalog entry in `registry.py` plus one
> builder `(ctx) -> str` in `sections.py`, named for what it renders. Section
> ids and preset keys are stable **English** machine tokens (`summary`,
> `methods`, …) and the id doubles as the HTML anchor; they are not
> user-facing strings (spec #182, ADR-0005 superseded).

The optional **Size by folder and by photo** section groups measured particles
by the full source folder path and uses unique labels built from trailing
folder names. It reports box plots, photograph and particle counts, medians
and interquartile ranges by folder, plus box plots by photo within folders
with multiple measured photographs. Folder and photo names appear as literal
text in the plots. The comparisons are descriptive because
the run does not record the independent sampling unit or repeat captures.

---

## 🔧 Technology

- Python 3.11 or 3.12 (pinned; `requires-python = ">=3.11"`)
- PySide6 6.7.2 (GUI, optional extra `[gui]`)
- Ultralytics 8.3.40 (YOLO v8/v11)
- OpenCV 4.10.0.84 (headless wheel)
- NumPy 1.26.4 (pinned `<2`: ultralytics 8.3.40 still uses `np.trapz`)
- Pillow 12.3.0
- Matplotlib 3.9.2
- PyYAML 6.0.2
- psutil 6.0.0
- PyTorch 2.13.0 / torchvision 0.28.0 — constrained, not declared: Ultralytics
  pulls them in. 2.13.0 is the security floor (ADR-0008) and the cluster image
  uses the `+cu126` builds.
- Hatchling (build backend), uv (lockfile + dev workflow)

The HPC wheelhouse builder checks resolved default and optional lock
dependencies before replacing the framework and its CUDA runtime. A retained
package that requires a removed runtime pin stops the build before any
wheelhouse writes. See [HPC environment](docs/hpc-environment.md#offline-wheelhouse).

- 8 GB RAM minimum
- Acceleration: picked automatically in `src/polyx/core/platform.py` → **CUDA** (NVIDIA) →
  **ROCm** (AMD) → **MPS** (integrated GPU of Apple Silicon Macs) → **CPU**

**Portability.** Everything that differs between operating systems is concentrated in
`src/polyx/core/platform.py`, not scattered across the code:

| Before (Windows only) | Now |
|---|---|
| `os.startfile` (11 sites) | `open_in_system()` → `startfile` / `open` / `xdg-open` |
| `device = "0"` (fixed CUDA) | `available_device()` |

> **`.gitattributes` is not cosmetic:** it forces LF on `*.sh`, so a shell
> script written on Windows does not reach Linux or the cluster with CRLF and
> fail with `/bin/bash^M: bad interpreter`, a symptom that looks nothing like
> its cause.

---

## 🎨 Themes and palette (src/polyx/gui/theme.py)

**Four themes**, selectable in *Preferences* (or via `POLYX_TEMA`):

| Theme | What it is for |
|---|---|
| `claro` | The default. Shown in the manual |
| `oscuro` | Working at night and next to UV photos |
| `azul` | Deep blue, a colder accent |
| `contraste` | AAA. For projector and tired-eye viewing |

Each theme is a dictionary of **tokens** in `PALETTES`. On module import the active
one is resolved and its values are published as module attributes, so the rest of
the program keeps writing `T.INK` without knowing the themes exist.

> **That is why `from polyx.gui.theme import INK` is forbidden.** That import keeps
> whatever colour was active at startup and never changes again. Import the module
> (`from polyx.gui import theme as T`) and read `T.INK` at the point of use.

### Tokens

```python
INK / INK2 / INK3 / MUTED   # text, from highest to lowest contrast
RULE / RULE_SOFT            # borders: visible and barely suggested
BG                          # elevated surface: cards, bars, fields
BG_SOFT                     # sunken background: the window canvas
ACCENT / ACCENT_D           # primary and its hover
ON_ACCENT                   # text ON TOP of the accent; not always white
OK / WARN / ERR / VIO       # state, as FILLED button background
OK_TX / WARN_TX / ...       # the same state, as TEXT on a card
FIELD_1 / FIELD_2 / RING    # microscope field in the launcher
TIP_BG / TIP_FG             # tooltip
```

**Why each state has two versions.** The tone that gives 5:1 with white text on top
is too dull to be read *as* text on a dark background. A single value cannot do both
jobs: choosing one left half the interface below 4.5:1. In the light themes both
coincide. All text/background pairs across the four themes pass **4.5:1**.

### What does NOT follow the theme

- **`CLASS_COLOR_HEX`** (PET/PP/LDPE) — these are domain data. If they changed with
  the theme, two screenshots of the same analysis would not be comparable.
  Qt paint sites obtain a class `QColor` through `T.class_qcolor(name)`, or by class
  id through `T.class_qcolor_at(names, id)`; an unknown class or an id outside the
  list gets `FALLBACK_COLOR_HEX` instead of raising. The Labeller and the Manual GT
  canvas share that path, so one class is the same colour in both.
- **`T.DOC`** — frozen palette (the light one) for the **HTML reports**. A report
  gets printed, attached and archived: if it came out dark because whoever generated
  it works at night, it would waste ink and two reports of the same analysis would
  not look alike. `polyx/gui/report/` and `trainer/pages/summary.py` use `T.DOC.*`.

### How a theme change is applied

| Where | When |
|---|---|
| Launcher | **Instantly** — it rebuilds itself (`_build_ui`) |
| Modules already open | They do not change: they are separate processes with the colour baked in |
| Modules opened afterwards | They already come up with the new theme |

Preferences are stored in one file, `~/.polyx_preferences.json` (theme,
animations and language), owned by `polyx.core.preferences`. Unlike the theme,
a language change also reaches modules that are already open: the shared file
is the cross-process channel. See "Languages and translation" below.

### Animation

`theme.animations()` governs the launcher's microscope panel. Turning it off is not
just aesthetic: continuous movement bothers people with vestibular sensitivity, and
on a machine without a GPU it saves 30 frames per second. With animations off the
panel draws a fixed frame; it does not disappear.

### Icons

`src/polyx/gui/iconos.py` draws **40 icons** with `QPainterPath` on a 24×24 grid, with
the stroke proportional to the requested size.

**Emoji are not used as icons.** An emoji is drawn by the system font: it changes
shape between Windows 10, 11 and macOS, arrives in fixed colour —so it cannot be
tinted with the theme accent— and mixes styles, some flat and some with gradients,
something that shows as soon as four of them sit together in a grid.

```python
from polyx.gui import iconos
lbl.setPixmap(iconos.pixmap("detector", 26, T.ACCENT))
btn.setIcon(iconos.icon("save", 15, T.INK2))
```

For a `checkable` button —the sidebar ones— there is
`switchable_icon(name, size, color_off, color_on)`: Qt stores a per-state map
inside the `QIcon` itself, so the active page's icon is tinted with the accent along
with its text, without listening to `toggled`.

Where they are used: Detector and Trainer sidebars
(`SIDEBAR_ITEMS`), page headers (`PAGE_ICON`), card
headers (second argument of `card()`) and the action buttons of the four modules.

> **Typographic marks that are part of a sentence are kept as text:** `✓ ✗ ⚠ → ←`.
> They are not icons, they are punctuation, and replacing them with pictograms
> inside a `QLabel` would force splitting the text into three widgets.

> **Be careful rewriting files with a script.** `Path.write_text()` translates
> `\n` to `\r\n` on Windows: over a file that already came with CRLF, a
> line-by-line sweep inserts a blank line for every line and doubles the file.
> You have to read and write with `newline=""`.

### Light theme values

```python
INK = "#1f2328"          # Main text
INK2 = "#424a53"         # Subtitles
INK3 = "#656d76"         # Muted
ACCENT = "#0969da"       # Primary buttons (blue)
OK = "#1f6b5e"           # Green (positive)
WARN = "#9a6700"         # Orange (warning)
ERR = "#cf222e"          # Red (error)
VIO = "#6639ba"          # Purple

# Colours used to draw each class's boxes on screen.
# NOTE: these are interface colours, they do NOT describe Nile Red's real emission.
# The palette lives in polyx/core/annotate.py (theme-independent domain data,
# next to the drawing that uses it) and the theme re-exports it.
# CLASS_COLOR_HEX = {
#     "PET": "#e3342f",    # drawn red
#     "PP": "#ff8c00",     # drawn orange
#     "LDPE": "#ffd700",   # drawn yellow
# }
```

**Font:** Segoe UI (Windows-native)

### Real fluorescence of each polymer

Do not confuse with the interface colours above. Measured over the interior of
the boxes of the training dataset (mean RGB, n=30 per class):

| Class | R | G | B | Appearance |
|---|---|---|---|---|
| PET | 116 | 58 | 65 | red–salmon |
| PP | 122 | **125** | 32 | **dull yellowish green** |
| LDPE | 181 | 162 | 57 | plain yellow, bright |

**PP and LDPE share hue and are separated by brightness** (R 122 versus 181), plus the
greenish tinge of PP. It is the dominant confusion when annotating and it explains why
per-class recall sinks there: PET 0.98 · PP 0.70 · LDPE 0.54.

The documentation used to say PP was "orange", which does not match the observed
emission. Corrected in August 2026 from the measurement and the author's
observation.

---

## 🌐 Languages and translation (src/polyx/core/i18n.py)

**English is the source language.** Every user-facing string is an English
sentence wrapped in a gettext call, and the English sentence is the message id
— there is no symbolic key. Spanish is the first translation, not the base
language. Decided in [ADR-0003](docs/adr/0003-english-source-language.md).

```python
from polyx.core.i18n import _, ngettext, pgettext, N_, lazy

button = QPushButton(_("Open folder…"))
label = ngettext("%(count)s image", "%(count)s images", count)
title = lazy("Detection report")   # module-level constant, resolved when shown
```

`N_()` marks a string for extraction without translating it now; `lazy()`
defers resolution for module-level constants that would otherwise freeze the
language at import.

### Where translations live

```text
src/polyx/locales/
  messages.pot                       # committed template
  es/LC_MESSAGES/messages.po         # Spanish, the translator handoff
```

The `.po` is plain data; the `.mo` next to it is compiled (gitignored) and is
what the runtime reads. The directory is the registration: a new language is a
new `<tag>/LC_MESSAGES/messages.po`, with no Python change.
`available_languages()` discovers them and Babel supplies each language's own
display name. The extract → translate → compile → test loop is in
[`CONTRIBUTING.md`](CONTRIBUTING.md); the vocabulary is in
[`GLOSSARY.md`](GLOSSARY.md).

### Resolution

`POLYX_LOCALE`, then the saved preference in `~/.polyx_preferences.json`
(owned by `polyx.core.preferences`), then the system locale, then English. A
regional tag falls back through its language (`es_AR` → `es`) and then to
English. A missing translation renders the English msgid. An explicitly chosen
language with no catalog is a logged error: at startup it falls back to English,
and `set_language` keeps the current language. A system locale with no catalog
falls back silently, because the user never asked for a language.

### Live switching

`polyx.gui.i18n_qt` owns Qt's own catalogs and the `LanguageChange` broadcast.
`i18n.set_language(tag)` swaps the active catalog and notifies the Qt bridge;
every top-level window owns a `retranslate()` that rebuilds its text. The
rebuild is queued through `i18n_qt.schedule_retranslate`, which checks the
window is still alive *before* resolving its `retranslate`: a window closed
between the event and the queued call is a no-op instead of a touch on a
destroyed C++ object. Each window keeps its own `retranslate`. The ones with a
view state to keep (the Labeller and the Viewer) express it through
`i18n_qt.rebuild_keeping_view`, which runs *capture → rebuild → restore* and
owns the liveness guard; the Detector and the Trainer keep their own because
their rebuild waits for a running worker, and the Launcher and the Preferences
dialog have nothing to restore. The modules are separate processes, so the
shared preferences file is also the cross-process channel: a
`QFileSystemWatcher` in every process applies a locale another process saved.

A rebuild destroys the page tree, so a worker a page started has to outlive it.
The Trainer's hardware probes, its report, export and evaluation jobs, and the
training runner are all started through
`trainer.pages._base.keep_thread_alive`, which keeps the `QThread` alive until
its thread finishes. Destroying a `QThread` object while its thread still runs
aborts the interpreter with `QThread: Destroyed while thread is still running`
and SIGABRT — a signature reproduced locally, not shown to be the exact event
that started this work.

A result the old page no longer listens to is dropped by Qt's own disconnection
rule, so the page and window callbacks are bound slots rather than lambdas:
destroying the receiver disconnects it. That matters most for the training
runner, which holds `TrainerState` and therefore keeps it alive after the window
closes; a lambda that captured that window would otherwise run against a
destroyed widget.

The Labeller binds its delayed status resets to the window as their Qt timer
context. A pending reset from a rejected box or an autosave is dropped when the
window is destroyed, rather than updating a deleted status label.

Three rules keep that channel from feeding itself:

- `i18n.set_language(tag, persist=False)` applies a value that came from
  another process, whose file already holds it. It does not write the file.
- `preferences.peek()` reads one value without migrating or writing the file.
  The watcher uses it, so its own read cannot become a write.
- Asking for the language that is already active is a successful no-op: no
  file write and no subscriber notification, so a watched value cannot start a
  change/write/change loop.

### What does not follow the language

Reports, CSV headers, `run.json` keys, run metadata, numbers and ISO dates are
a scientific and machine contract: they keep dot decimals, ISO dates and
English headers in every locale
([ADR-0004](docs/adr/0004-locale-invariant-artifacts.md)). Locale-aware
formatting is allowed only in interactive widgets. Log messages and event names
are also untranslated.

### Pseudo-locale

`python tools/i18n/cli.py pseudo` generates `qps_ploc`, a development-only
catalog whose translations are bracketed and accented. Select it with
`POLYX_LOCALE=qps_ploc` to see which strings were never extracted and where the
layout truncates. It is gitignored, excluded from the wheel, and it is not part
of the gate.

---

## 🚀 Installation and usage

The only supported setup is a source checkout with the locked environment
(ADR-0011): Linux x86_64 is Tier 1, Windows is best effort, macOS is
unsupported. A compute node runs the Apptainer image instead.

```bash
uv sync --locked --extra gui   # the sole setup step
uv run polyx-gui               # or: uv run polyx --help
```

Open the **Launcher** → pick a module. Nothing updates itself: a collaborator
re-runs `uv sync --locked` or pulls a new image digest.

---

## 📊 Main modules

### 🏠 Launcher (Module 1)
Main menu: four cards (Detector, Trainer, Labeller, Viewer), theme picker,
README opener, preferences.

---

### 🔬 Detector (Module 2)
**Purpose:** Batch analysis of images with a trained model.

**Typical flow:**
1. **Models** → Load up to 3 `.pt` models (compared in parallel)
2. **Images** → Pick a folder (recursive)
3. **Manual GT** (optional) → Annotate ground truth manually
4. **Parameters** → conf=0.25, IoU=0.45, um/px=2.5 (calibration)
5. **Run** → Batch inference with progress
6. **Results** → Table (class, conf, size)
7. **Errors** → Confusion matrix + FP/FN gallery
8. **Compare** → Compare runs (P/R/F1 curves)
9. **Report** → Self-contained HTML + browser

**Output** (in the per-user data dir — `%LOCALAPPDATA%\polyx`,
`~/Library/Application Support/polyx` or `~/.local/share/polyx`; `POLYX_HOME`
overrides; ADR-0001). The folder is the canonical run folder (ADR-0002):
- `<data dir>/runs/detect_YYYYMMDD_HHMMSS/run.json` — schema version, status,
  parameters, models, calibrations, aggregate metrics and per-image records
- `<data dir>/runs/detect_YYYYMMDD_HHMMSS/detections.csv` — one row per
  prediction: model, class, confidence, box, calibration and measured sizes
- `<data dir>/runs/detect_YYYYMMDD_HHMMSS/<alias>/` — the triptych PNGs
  (`_annot`, `_pred`, `_gt`), `labels/{index:04d}_{stem}.txt` and `classes.txt`
- `<data dir>/runs/detect_YYYYMMDD_HHMMSS/report.html` — Paper-quality report

New runs never write `summary.json`, `metrics.json` or the old `resumen.json`
export. The Viewer writes `viewer_summary.json` inside a
`viewer_<image>_<ts>/` folder; an export into a folder containing `run.json` is
refused so a canonical prediction table cannot be overwritten. Pre-canonical
folders (old GUI per-model labels, old headless `summary.json` +
`centroids.csv`, legacy calibration index CSVs) stay on disk untouched but are
not read: the CLI and the Viewer report that old runs need an older Poly-X
version. The canonical per-image calibration index (`calibration_index.csv`,
headers `image,um_per_px`) is a distinct English-only file. No file is migrated
or rewritten.

**Headless CLI.** `polyx-detect` runs the same engine synchronously:

```bash
polyx-detect --model best.pt --images ./photos --out ./run
polyx-detect --model det.pt --model seg.pt --model-type yolo --model-type yolo-seg \
    --images ./photos --out ./run --force
polyx-detect --model best.pt --images ./photos --out ./run \
    --calibrate auto --gt-folder ./labels
polyx-detect --model best.pt --images ./photos --out ./run \
    --calibrate index --calibration-index ./calibration_index.csv
```

- `--model` and `--model-type` repeat: aliases default to the weights stem,
  one type applies to every model, and no type means `yolo`.
- `--alias NAME` names the model's run subfolder and repeats once per model.
  Unlike the old pre-#124 alias, it is a stable folder key: it is never
  translated, and unsafe characters are replaced (`a/b` → `a_b`).
- `--out` is the exact run folder. A non-empty folder is refused unless
  `--force` is given.
- `--calibrate {auto,manual,index,none}` defaults to `auto`; `--um-per-px`
  alone implies `manual`, and `--calibration-index PATH` alone implies
  `index`. The index must be the canonical English `calibration_index.csv`
  with headers `image,um_per_px`; it is keyed by image basename and never
  searched for. Image basenames must be unique within an index-calibrated
  batch: two photos with the same name in different folders are refused before
  inference, because one row would otherwise apply to both. Legacy index files
  and Spanish headers are rejected with an error naming the canonical format.
- Detection flags: `--conf`, `--iou`, `--imgsz`, `--device`, `--gt-folder`,
  `--no-measure-shape`, `--tiling`, `--tiling-threshold-px`,
  `--tiling-tile`, `--tiling-overlap`, `--size-min-um`, `--size-max-um`,
  `--conf-assignment`.
- `--full-report` renders the paper-quality report from the engine's
  `RunResult`; without it the run gets the compact HTML report.

`polyx-report --run DIR [--output FILE] [--full-report]` regenerates a report.
Both modes require a canonical folder: a pre-canonical `summary.json` +
`centroids.csv` folder is refused with a pointer to an older Poly-X version,
and `--full-report` never falls back to the compact report on that error.
Without `--full-report` it writes the compact report from `run.json` and
`detections.csv`.

The full detection report's Methods section reads training settings only from
the headless execution's local `completion.json` beside `checkpoints/`. The
record must mark the execution complete and name the selected
`checkpoints/best.pt` at its current path. Its `checkpoint_sha256` must
match the file bytes and the detection run's recorded model digest when
present. Older records without a digest, malformed records, moved runs with
stale paths and models without matching metadata show “Training metadata
unavailable”.
The table reports configured settings and omits training validation metrics.
Report rendering reads checkpoint bytes only to hash them.

### 🎯 Trainer (Module 3)
**Purpose:** Train YOLO v8/v11 models from scratch or fine-tune.

**Flow:**
1. **Model** → YOLO v8/v11, size (nano, small, medium, large, xlarge)
2. **Dataset** → Dataset.yaml (train/val/test split)
3. **Parameters** → Epochs, batch, imgsz, optimizer (SGD, Adam)
4. **Augmentation** → Flip, rotation, mosaic, HSV, etc.
5. **Train** → Launch training + live loss curves
6. **Evaluate** → mAP, P, R, F1 per class (validation)
7. **Compare** → Compare multiple runs
8. **Export** → PT → ONNX/TensorRT/CoreML
9. **Report** → Training report

**Output** (in the user data dir's `runs_train/` — ADR-0001):
- `<run name>/weights/best.pt` — Best model
- `<run name>/results.csv` — Per-epoch metrics
- `<run name>/confusion_matrix.png` — Confusion matrix

### 🏷 Labeller (Module 4, working)
Manual YOLO annotation with optional automatic pre-labelling.

**Verified with 552 crops** (August 2026). Startup 0.25 s, interface
responds in 0.06 s.

**Progress tracking.** The list distinguishes three states, and it is recovered from
disk when the folder is opened, so the count can be spread over several sessions:

| Mark | Meaning |
|---|---|
| `✓ name (n)` | reviewed, with n particles |
| `· name (0)` | reviewed, no particles — **that is data** |
| `○ name` | not yet reviewed |

A `.txt` file is written **only** when the image is marked as reviewed or when a box
is drawn. Skimming past does not create a file: recording an image that was barely
glanced at as "reviewed with zero" would falsify the census.

**Split layout.** Opening `images/train` reads and writes `labels/train/` through
the YOLO-label codec (`polyx.core.labels`), never next to the photo. Legacy
same-directory labels are still read and counted as reviewed, unmarking removes
the file the codec found, and the `(n)` in the list counts the same file. For the
conventional layout `classes.txt` is written once at the dataset root; a plain
folder keeps one per folder that holds labels.

**Shortcuts:** `Space` marks reviewed and moves on · `Tab` jumps to the next
unreviewed · `F` reframes · `1-9` active class, and they reclassify the selected
box (one undo entry) · `←/→` navigate · `Del` deletes the
selected box · `Ctrl+Z/Y` undo/redo · drag to draw · drag a box to move it · drag a
handle to resize · wheel zoom · middle-button pan.

**Minimum box side: 2 px** (`polyx.core.editing.MIN_SIDE_PX`). The rule lives in the
shared editing core, so the Manual GT page's canvas rejects the same box with the
same message as the Labeller; it is not a per-canvas constant any more. It was 5 px
and it silently discarded legitimate marks: the study's smallest particles measure
~8 px per side. Now, if a box is rejected, the status bar says so.

**One annotation frame.** Both canvases decode through
`polyx.gui.image_pixmap.qpixmap_from_file`, and `size_image` measures the same
EXIF-applied frame. `QPixmap(path)` ignores the orientation tag while cv2
honours it, so painting through it put the pixels in one geometry and the
editor and the `.txt` in another, for photos tagged as rotated. Painting,
hit-testing, editor dimensions and the saved normalisation now share one frame
per canvas.

Zoom is kept between images (checkbox in the right panel), with size tolerance:
crops from a grid differ by 1 px due to rounding, and demanding exact equality
used to lose the zoom on every change.

### 📐 Viewer (Module 5, working)
Single-image inspection with μm/pixel calibration, detection and export.

**Interactive calibration.** Two modes: **line** (2 clicks + real length) and
**circle** (3 clicks over a circular edge + real diameter). The circle dialog
ships with 100000 μm as default, which is the study's Petri dish.

The geometry lives in `core/measure/calibration.py` (`line_calibration`,
`circle_calibration`, `circumscribed_circle`), not in the Viewer state: it is
plain arithmetic over coordinate tuples and is tested without Qt. The mode is
an English machine token (`line`, `circle`, `none`); the words the user reads
are chosen at the display site. A drawing that cannot support a scale —
coincident points, three collinear points, zero length, a non-positive real
size — is refused by name, leaves the previous µm/px in force, keeps the
drawing on screen and the dialog says why. The state keeps the clicked points
and the signals.

> It was unusable until August 2026: `QInputDialog.getDouble()` was called
> with `min=`/`max=`, which PySide6 does not accept as keywords, and it raised
> `AttributeError` when the points were completed. The maths was always right;
> the dialog blew up before reaching it. **The arguments must go
> positional:** `(parent, title, label, value, minValue, maxValue, decimals)`.

**Detection.** Configurable `imgsz` (320–8192, default 2080) and GPU when
available. The GPU checkbox means CPU when off and the best accelerator
`core/platform` resolves (CUDA/ROCm → MPS → CPU) when on; the Viewer does not
probe torch itself. It used to force `device="cpu"` and default `imgsz` 640: with
particles of ~12 px in 4096 px photos, at 640 they collapse to ~2 px and **nothing
is detected**. If the GPU runs out of memory, it explains how to lower `imgsz`
instead of showing the raw exception; when the model's own fallback ladder has
already retried at a smaller size, the status that stays on screen names the
`imgsz` that ran and the device, not the request.

**Load labels (.txt).** Shows the YOLO annotations that accompany the
image, with sizes already converted to μm. Useful for reviewing the manual count
over the full plate without going back to the Labeller.

**Load predictions from a run.** Reopens the chosen canonical run folder
through `load_run`; the Viewer matches the current photo by exact recorded
path, or by a unique basename when the photo moved, and shows the chosen
model's saved predictions. The model chooser uses `display_name`; run layout
and manifest rules stay in `core/detection_run`.

**Export** to `viewer_<image>_<ts>/`: `<image>_annotated.png`, `detections.csv`
(one row per particle: `diam_px` is the box's equal-area diameter — a box
descriptor; `diam_um`/`area_um2` are the measured values, with `size_source`
declaring `mask` or `box`) and `viewer_summary.json` (keys `image`,
`n_detections`, `by_class`, plus the already-English `timestamp` and
`um_per_px`). The headers and the `size_source` values are the canonical
English tokens of ADR-0004 (`VIEWER_COLUMNS`), not interface labels. The
labels on the canvas and in the PNG carry a **`≈`** when the µm size came
from the box fallback, so an approximate number is never shown as a
measured one.

> Image reading and writing with `cv2.imdecode`/`imencode` over
> `np.fromfile`, not `imread`/`imwrite`: on Windows these fail with paths that
> carry accents and return `None` without warning.

---

## 🧪 Headless training pipeline (src/polyx/pipeline/)

The pipeline is the headless sibling of the Trainer, not a replacement for it.
One command is the seam: `polyx-pipeline` (`src/polyx/pipeline/command.py`)
composes `conf/` with Hydra, validates it into `ExecutionConfig` and either runs
one execution or imports a COCO mask export. A search is the Hydra multirun
(`sweep_app.py`), never a flag on this command. The GUI Trainer and its native
training wrapper are untouched by this path.

- One PyTorch Lightning loop trains every family. `lightning_loop.py` builds
  the one `Trainer`, its callbacks and the shared module behaviour
  (`PolyxModule`): optimizer and schedule from the protocol, the with-class
  score logged as `with_class_score`, the progress heartbeat and the native
  export. The adapters (`adapters.py`) only build a `LightningModule` and a
  `LightningDataModule`: the Ultralytics ones reuse the YOLO neural module and
  dataloader; Mask R-CNN is the sibling torchvision adapter under the same
  contract.
- Selection and stopping are Lightning's own `ModelCheckpoint` and
  `EarlyStopping`, both monitoring the one logged score. That gives the two
  thresholds the benchmark needs without a second implementation: the kept
  checkpoint is any strictly better score, while patience counts epochs that
  fail to beat `min_delta`. `save_last=True` keeps `last.ckpt` and the
  per-epoch files stay immutable; an atomic `CheckpointIO` renames each one
  into place so a SLURM time limit cannot leave a torn resume point.
- The selection split is fixed to `val` (`config.validate_selection_split`).
  A single execution, a campaign job and a study trial all call the one guard
  before their first fit or trial, so `protocol.split` cannot be composed,
  overridden or searched to another fold. The error names `val` and says why:
  the held-out `test` cohort must never decide which checkpoint, family or
  trial is kept. A run that names no split still selects on `val`, and the
  study records that canonical value as its fixed split. Held-out evaluation
  is the separate `polyx.pipeline.heldout` step described below; it is never part of a
  fit or a search.
- `protocol` in `conf/protocol/default.yaml` is framework-neutral and consumed
  unchanged: split, seed, epochs, batch, image size, confidence, optimizer, LR,
  momentum, weight decay, schedule, warmup, the benchmark augmentation subset,
  AMP and early stopping.
- `evaluation.py` is the only scorer. It consumes COCO predictions, names the
  criterion on every figure and reuses the project's `Criterion`/`Score`:
  selection is with-class operating-point F1 at `protocol.confidence` and 0.50
  IoU; localisation is reported beside it. Predictions are collected at a low
  floor and both families may emit up to 1000 per image, far above the
  reference cap — applied per image **and category** — so a crowded polymer
  cannot hide another class's confident detections; only F1 applies the
  confidence threshold. Polygons use a port of pycocotools' boundary-crossing
  rasterizer, checked against pycocotools, so a hit COCO counts is not emptied
  by rounding; a framework that exposes an instance mask at the original
  resolution (Mask R-CNN) has it scored directly, while YOLO-seg's own boundary
  polygons are scored as polygons. Those raster masks travel bit-packed
  (`masks.py`, one bit per pixel) and stay packed between figures, so the split
  does not hold one boolean array per candidate: a 4K plate holds hundreds of
  them, and at a byte per pixel that is tens of gigabytes. Unpacking happens per
  comparison, which is CPU time spent instead of resident memory. Mask R-CNN also
  pastes its predicted masks in bounded chunks during validation, so the
  original-resolution tensors are never all live on the GPU at once. AP is a
  separate ranking figure and never selects a checkpoint or drives Optuna.
  `mask_iou` is class-aware.
- `execution.py` owns audit, provenance, publication and the artifact layout (`config.yaml`, `resolved_protocol.yaml`,
  `execution_identity.json`, `provenance.json`, `training_state.json`, `progress.json`, `metrics.json`,
  `report.md`, `logs/`, `checkpoints/`, `completion.json`). `best.pt` is the
  kept checkpoint. `execution_identity.json` is the one execution identity:
  the resolved family (name, framework, task and weights declaration), the
  initialization-weight identity (verified SHA-256 digest when pinned, else
  the declared name), the protocol and the dataset fingerprint. Every
  Lightning checkpoint embeds the same record, so a resume compares the
  requested execution against the checkpoint that would be restored and
  refuses any mismatch by field. Files a checkpoint references resolve inside
  that execution's own `checkpoints/lightning/` directory. Lightning stores an
  absolute `best_model_path`, so the checkpoint records the execution root it
  was written in and the winner is resolved from that recorded relative
  position: a moved execution keeps working, and a path from anywhere else is
  refused even when its directory names match or a file of the same name
  exists locally.
  Saved audit findings are stable codes plus parameters, never
  translated prose. `training_state.json` is published before the metrics it
  accompanies and `completion.json` atomically last, after the final log line.
  The completion record includes the final checkpoint's `checkpoint_sha256`
  for report provenance. A final epoch with missing artifacts is published
  rather than retrained, using the fit record the committed checkpoint carries.
  Before publishing, the kept checkpoint is validated once more, so
  `metrics.json` and `best.pt` always
  describe the same weights — including after a resume whose remaining epochs
  never improved. A fresh run aimed at an existing execution directory is
  refused: `resume=true` continues it, a new directory starts clean. `PipelineError` carries a stable code, invariant
  English template and parameters; the command logs those and translates only
  at display time.
- `resume.py` reads recovery from the Lightning checkpoint, not from the
  progress record. Lightning writes `checkpoints/lightning/checkpoint_NNN.ckpt`
  per completed epoch and `last.ckpt`; resuming hands the committed
  `last.ckpt` to `Trainer.fit`, which restores weights, optimizer, scheduler,
  epoch progress and both callbacks' state (patience and the kept best). That
  checkpoint is the one authority for completed epochs, the kept checkpoint and
  its score, and whether early stopping already fired. It also carries a
  `polyx_recovery` block with the execution identity above, the resolved fit
  (precision that ran, device, verified weights, augmentation), the exact
  callback state keys Lightning used and the execution root it was written in,
  so an execution whose progress record is missing or one epoch behind is still
  resumable. The block states its layout version: a checkpoint from a newer
  engine is refused, not read with rules it did not follow. Callback state is
  found by the recorded key, with explicit fallback spellings when an older
  checkpoint carries none; a missing or ambiguous state is refused. The
  early-stopping reason is normalised across the integer, boolean, enum-name
  and enum-value forms Lightning may serialise; an unrecognised or missing
  reason is refused instead of being read as stopped or running. A
  committed early stop is a finish condition: the resumed job publishes the
  winner without another fit. A committed state that names no winner, or names
  a file that is gone, fails by name instead of substituting another epoch.
  `progress.json` is only the heartbeat and provenance aid — the last epoch a
  process reported, which leases use to tell a live job from a dead one; its
  stale values never decide an epoch count, a winner, a stop or whether a
  checkpoint belongs to this execution. Its `best_epoch` is read from the
  `checkpoint_NNN.ckpt` file name, so a validation pass never deserialises the
  kept checkpoint; only a name that carries no epoch opens the file. A legacy checkpoint with no verifiable
  identity record is refused with an explanation and left untouched: it is not
  a resume point, even when the heartbeat still carries a protocol and
  fingerprint. Staged or imported weights initialise a new run and are never a
  resume point. Every checkpoint read the engine owns uses restricted
  (`weights_only=True`) deserialization, including the recovery metadata, the
  epoch inspection and Lightning's own `fit` and `validate`; there is no
  unrestricted fallback on the pipeline path.
- Both families validate inside Lightning's validation loop, in `validation_step`.
  YOLO exports the epoch's native snapshot at `on_validation_start` and scores a
  wrapper loaded from that file: Ultralytics fuses and freezes whatever network
  it predicts with, so the live module is never handed to the predictor. The
  export has no staged `ema` key, so the scored bytes are the trained weights;
  the two-epoch real-framework test guards this. The checkpoint and the
  published metrics are re-scored from the same file.
- A campaign first proves that its box and mask sources hold the same image
  names in the same folds with byte-identical content, and both declare
  real-domain imagery, so the model is the only variable. COCO masks with more
  than one polygon ring are refused at conversion rather than becoming several
  YOLO instances; two annotations are refused when the label line the shared
  codec serializes for them is identical, which is exactly what the pinned
  loader deduplicates on. The conversion cache key hashes every image's bytes,
  not only `dataset.json`, and its version covers the validation rules.
- COCO instance JSON is the canonical mask format (`coco.py`,
  `coco_import.py`, `seg_conversion.py`). Machine-generated masks are never
  ground truth; the benchmark reference is human COCO annotations only.
- `sweep_app.py` is the one Optuna sweep: the Hydra multirun whose jobs are the
  trials, and `sweep_best.py` writes `sweep_best.json` after it. There is no
  second driver: `polyx-pipeline` runs one execution or one import, and a
  search is always the multirun. The study is SQLite on the work filesystem,
  named from `hydra.sweeper.study_name`; its identity, the declared space and
  the fixed benchmark fields are persisted once in `sweep_config.yaml`.
  `sweep_space.py` owns the one allowlist both the config and the plugin check,
  so split, seed, augmentation subset and the evaluator cannot be swept, and
  the direction is always maximize. `PolyxOptunaSweeper` injects the actual
  trial id, and before asking for new trials it recovers every `RUNNING` trial
  under the same checkpoint authority as a single execution: a trial whose
  directory holds a committed Lightning checkpoint resumes from it and never
  retrains a committed epoch, one whose directory holds none retries its
  recorded parameters in a clean directory, and one whose execution finished
  but whose score never reached Optuna is told from its own published metrics.
  Two leases under `trials/.locks/` keep runners apart: `trial_NNN.lock` while
  a job trains it and `trial_NNN.recovery.lock` while a runner relaunches it.
  The training lease is taken before the trial directory is prepared, so a
  duplicate job stops at the lease instead of deleting the checkpoints and logs
  of the process that owns the trial. A lease whose owner is
  gone — a same-host liveness probe, or no `progress.json` activity for
  `POLYX_LEASE_TTL` when the owner is on another node — is taken over. Every
  trial writes `record.json` (`sweep_record.py`), and the reader compares the
  record's study **and database** before trusting an execution: `trial_007`
  from another sweep root is not this study's result. The export resolves the
  winner strictly by `study.best_trial.number` and requires its record,
  `completion.json`, readable metrics and `best.pt`; a partial directory is
  reported as missing.
- `weights.py` resolves `family.weights` to a staged file and verifies its
  SHA-256 against the manifest before a framework sees it; absent or unverified
  pins fail closed.
- `dataset.py` resolves a detection execution's box inputs once, before the
  audit: one file list for `train`, `val`, a declared `test` fold and the
  protocol's evaluation split, with the audit, the COCO ground truth, the native
  loader and the resume fingerprint all reading it. Splits must be image
  directories (a `.txt` list is refused), image formats are matched
  case-insensitively, an image resolved into two splits is refused as a fold
  leak, and an unreadable image or a label the five-column box reader cannot use
  fails before any epoch. On the resolved headless path the label codec is the
  location authority: the resolved dataset supplies the adapter's image list and
  `BoxImage.boxes`, and the adapter overrides the framework's own label lookup,
  so conventional labels, plain same-directory labels, and the codec's warned
  legacy same-directory (split layout) or nested (plain folder) labels are all
  eligible there. The shipped GUI Trainer and `polyx-train` do not go through
  that adapter: they hand the YAML to Ultralytics, whose loader resolves labels
  with its own `images/` → `labels/` rule. The YAML audit therefore refuses a
  label the loader cannot find (`label_location_not_native`), so a codec-only
  legacy location is a preflight error on those paths instead of training as
  background. Conventional and plain same-directory labels are read by both.
  The native label cache and `.npy` sidecars are neither read
  nor written, so a same-size label edit is always seen. The eligibility rule
  is `BoxImage.is_eligible`: an image has a label file. The audit gate refuses
  an ineligible image; the evaluator's ground truth and validation paths
  enumerate only eligible ones, and training is stopped through the audit. An
  explicitly empty label file is a reviewed negative (zero boxes, still in the
  ground truth); an absent label file in any location the codec searches is an
  audit error (`images_without_labels`) in every split the audit scans, `test`
  included. Unlabelled images stay in the resolved splits and the fingerprint
  so the audit sees them and the digest describes the bytes the execution
  would read, but only eligible images enter `ground_truth`, renumbered from
  zero. This rule is the YOLO box path only: the COCO mask path keeps its
  current audit until the export carries a per-image review marker, because
  today it cannot tell an image with no annotations from one nobody reviewed.
- `campaign_app.py` is the multi-family multirun; `family.run_name` names the
  per-execution directory, so two detection variants can share one root. With
  `resume=true` a job with a committed checkpoint resumes, one that never
  started runs normally, and one whose execution already finished is handed to
  the engine — the component that verifies the execution identity and the
  dataset fingerprint — before its published metrics are reused. Only a family
  that still matches is reported as skipped, so a campaign resubmitted against
  a changed dataset or changed family weights is refused instead of reprinting
  the old score.

### Evaluation AP

The shared evaluator reports box and mask AP independently in `figures` and
`per_class`, with evaluator identity and AP revision in JSON. For paired
cross-family comparisons, the common endpoint is shared box mAP50–95 on the
same eligible cohort and scoring definition. Checkpoint selection and Optuna
use the recorded with-class operating-point F1. The headless `polyx-eval`
command and Trainer Evaluate page report native Ultralytics results.
See [Scoring](docs/hpc-training-pipeline.md#scoring) for keys, compatibility
aliases and unavailable values.

### Held-out test evaluation (`polyx.pipeline.heldout`)

`python -m polyx.pipeline.heldout` is the separate step after selection closes:
it scores one finished execution's frozen `checkpoints/best.pt` on the `test`
fold through `SharedEvaluator`, at one confidence threshold. Predictions come
from the frozen native weights, never from a new Lightning run: each family
keeps its own inference path and they all hand COCO predictions to the one
evaluator, with the same prediction floor and per-category budget validation
uses.

```bash
python -m polyx.pipeline.heldout --execution runs_train/benchmark/yolo_detection \
    --output results/heldout/yolo_detection
python -m polyx.pipeline.heldout --execution runs_train/benchmark/yolo_segmentation \
    --output results/heldout/yolo_segmentation --confidence 0.25
python -m polyx.pipeline.heldout --execution runs_train/benchmark/mask_rcnn \
    --output results/heldout/mask_rcnn
```

- `--execution` and `--output` are required. `--dataset` names the test cohort
  (a YOLO `data.yaml` or a canonical COCO store) and defaults to the dataset
  declaration the execution recorded. The cohort is checked against that
  declaration before anything is scored: its class/category map must name the
  execution's own classes, in the same order, or the action refuses and names
  both maps — a cohort that renames or reorders the polymers would score one
  as another. The result records where the cohort came from (`declared` for
  the execution's own dataset, `external` for `--dataset`) together with both
  fingerprints: the execution's dataset and the fold actually read.
  `--confidence` defaults to
  `protocol.confidence` and is recorded as the one operating point; it is
  never tuned and no threshold is recommended. `--device` defaults to the
  execution's backend device, and `--force` replaces an earlier result in
  `--output`. Writing inside the execution directory is refused.
- The box cohort is built from eligible images: one label file per test image.
  A test image with no label file is refused with
  `heldout.unlabelled_test_image`, its count and a bounded sample before the
  cohort record or any prediction is built (resolution has already hashed the
  inputs) — it is neither dropped from the denominator nor scored as
  background. An explicitly empty label file is a reviewed negative and is
  scored as a true negative. `images`, `paths`, `hashes` and `ground_truth`
  therefore describe the same cohort.
- The families with an inference path are Ultralytics detection and
  segmentation (`YOLO.predict` plus the shared COCO converters) and torchvision
  Mask R-CNN. A Mask R-CNN export is marked with its format, layout version and
  class count, so the detector is loaded through an explicit branch: a native
  export has its heads resized from the recorded class count and then restores
  its own state dict, while a stock torchvision checkpoint is transferred into
  a stock model before the heads are replaced. The detector is still rebuilt
  from three facts the state dict does not carry — `family.weights`, the
  cohort's class count and `protocol.image_size`. An unmarked checkpoint whose
  head rows happen to equal `class_count + 1` is ambiguous and refused rather
  than guessed at. It predicts one image at a time, as validation does, and
  converts through the same helper. A framework outside that table is refused
  by name.
  An execution without a `completion.json` is refused, so only a frozen
  selected checkpoint is read. The recorded checkpoint path counts only inside
  the execution it came from: a copied tree still carries the original's
  absolute path, and the copy's own `checkpoints/best.pt` is the file scored
  rather than the original's bytes.
- The result is its own artifact: `heldout_test.json` plus `heldout_test.md`,
  naming the source execution, the family and framework, the checkpoint path
  and SHA-256, the selected epoch, the test-cohort hashes and fingerprint (the
  `test` fold's images, labels and declaration), its class map and source,
  the confidence threshold and
  its source, the class-aware operating-point F1 with localisation and COCO AP
  beside it, the overlap rule and the split scored. Both families write the
  same record: the framework is the only field that changes. The report's
  labels and the `NOT EVALUATED` line are gettext messages; the JSON keys and
  their machine tokens stay English (ADR-0004). The execution's
  `metrics.json`, `training_state.json`, `progress.json` and `completion.json`
  are never written; the execution tree is read-only for this action.
- A dataset that declares no `test` split is reported as `NOT EVALUATED` on
  stderr with exit status 2, in the active language. Validation is never
  substituted: scoring it here would quietly turn the held-out cohort into a
  second validation fold.

## 🖥 HPC glue (src/polyx/hpc/)

Small, cluster-facing helpers with no framework imports: `layout.py` resolves
work/scratch/user-data from `POLYX_HPC_*` (never committed paths),
`hashing.py` reads sha256sum manifests, `weights.py` fetches and verifies them,
`stage_weights.py` is the pre-job staging step, `environment.py` and
`check_env.py` prove the pinned V100 stack, and `sync_back.py` copies only the
agreed small artifacts back to the work filesystem; the destination component
is the campaign's immediate child directory name, so saved metadata cannot
escape the sync root. Container builds stamp the source commit into
`POLYX_SOURCE_SHA`/`SOURCE_SHA`, which provenance uses when there is no `.git`
in the image. The job scripts in
`cluster/` and the definitions in `container/` are documented in
`docs/hpc.md`, `docs/hpc-environment.md` and `docs/hpc-submission.md`; the
cluster smoke job and campaign remain pending until OCEANO access exists.

---

## 🔑 Key classes

### `Detection` (src/polyx/core/detect/yolo.py)
```python
@dataclass
class Detection:
    class_id: int           # 0=PET, 1=PP, 2=LDPE
    class_name: str         # "PET", "PP", "LDPE"
    conf: float             # 0-1, confidence
    x1, y1, x2, y2: float   # Bbox pixels (absolute)
    diam_um: Optional[float]  # Diameter of the equal-area circle, REAL
    area_um2: Optional[float] # Particle area, not the box
    size_source: Optional[str]  # "mask" (measured) | "box" (declared fallback); None = never sized
    largo_um: Optional[float] # Larger dimension, following the curve
    ancho_um: Optional[float]
    aspecto: Optional[float]    # real largo/ancho
    curvatura: Optional[float]  # 1.0 = straight; ≥1.15 = curved
    morfotipo: Optional[str]    # "fibre" | "fragment"
```

**The box does not describe the shape.** Measured over 7.129 annotated particles: the box
overestimates the area **1.87×**, and a fibre lying diagonally has a **square**
box — which is why it was reported as a fragment.

`src/polyx/core/measure/segmentation.py` (with `shape.py` and `drawing.py`) segments inside each box (Otsu on the highest-contrast
channel, the central connected component, clipped to the box) and measures over the
mask. The Viewer measurement view and the report's particle cards both get their
side-by-side crop and green mask contour from `measure.drawing.draw_mask_overlay`,
so `box_margin`, the crop origin and the contour stroke live in one place.
**The length comes from two standard measures and the larger one is reported:**

| Measure | What it is | Fails on |
|---|---|---|
| **Maximum Feret** | greatest distance between two boundary points | curved fibres (it gives the chord: −34.6 % on a 180° arc) |
| **Geodesic diameter** | longest path *inside* the particle | thick particles (it rounds the concavities) |

The geodesic is used only if the particle meets **two** conditions, and each one
comes from an observed failure:

| Condition | Constant | Why |
|---|---|---|
| **Slender**, `length/thickness ≥ 4` | `THINNESS_FOR_GEODESIC` | on a thick particle the path rounds the concavities: a real 44 px clump got 73 |
| **Non-convex**, `solidity < 0.90` | `SOLIDITY_CONVEX` | on a convex shape geodesic and Feret coincide by definition; a rotated bar measured 200 px at 0° and 45° but **208 at 15°, 30° and 60°** |

Against synthetic shapes of known size: **median error 0.6 %, worst case
4.7 %**. Pinned in `tests/test_morphology.py`.

**The equivalent rectangle `L = (P + √(P²−16A))/4` is NOT a size** and must not
be used as one. It depends on the perimeter, so a jagged edge inflates it
(+22.5 % on a straight line with saw teeth), and it is only defined if P² ≥ 16A
—a circle gives P² = 4πA and the discriminant comes out negative—. It is kept in
`largo_rect_eq` as a descriptor: compared with the other two it betrays irregular
edges.

> **August 2026 correction.** The material was reported to have "22 % of fibres
> and aspect up to 21.1". It was an artefact of using `rect_eq` as length. Measured
> with Feret/geodesic over 6.638 particles: **median aspect 1.58, maximum 8.7,
> and 1.1 % of fibres**. The material is mostly compact fragments.

Cost 5.9 ms per particle. Only cv2 and numpy: `scipy` is **not a declared
dependency** —it arrives as a transitive dependency of ultralytics— and
relying on it would break the install the day ultralytics stops shipping it.

### Tiling (src/polyx/core/detect/tiling.py)
One module owns the tiling decision and its sentence: `TilingMode`
(`auto`/`always`/`never`), `TilingPlan` (`tile`, `overlap`, `n_tiles`, `side`,
`threshold_px`), `decide_tiling()` and `describe_tiling()`.
`policy_tiling` stays as the geometry primitive and is re-exported from
`protocol.py` and `yolo.py` for old importers.

The mode is English at every boundary: `TilingMode.parse` accepts only
`auto`/`always`/`never` and rejects a saved `"siempre"`/`"nunca"` with an error
naming the canonical values; an empty value keeps `AUTO`.
`run.json` records the plan per image/model in
`tiling_plan`; the legacy `tiling` sentence stays so readers written before
#125 keep working. The engine and the Parameters/Execute previews render the
plan through `describe()`, which is translated at call time; no page formats
the tile count, the tile side or the overlap on its own.

### `YoloModel` (src/polyx/core/detect/yolo.py)
Lazy-loading wrapper for Ultralytics YOLO:
```python
model = YoloModel("bestdetectormedium.pt")
detections = model.predict("image.jpg", conf=0.25, device="0")
```

### `DetectorState` (src/polyx/gui/detector/state.py)
Global state of the Detector (Qt signals):
```python
state.model_slots: List[ModelSlot]      # Up to 3 models
state.images: List[Path]                # Images to analyse
state.params: RunParams                 # conf, IoU, imgsz, filters (core shape)
state.calibration: CalibrationPolicy    # per-photo scale policy (one owner)
state.run_result: RunResult | None      # Current canonical run record
state.model_snapshot: List[ModelInfo]   # Run-start copy of the active models
state.results: Dict[int, List[ImageResult]]  # Dense active-model index
state.verdicts: Dict[Tuple[int, Path], str]  # Review verdicts (GUI only)
```
The engine numbers active models densely (`0..N-1`) and the GUI keeps that same
key: `DetectorRunner` files each `ImageResult` under `result.model_idx` and
emits the dense index with `image_done`, which the Run page uses directly as its
preview index. Pages resolve a result's label through `DetectorState.model_at()`
(the published `RunResult.models`, else the run-start `model_snapshot`, else the
current slot at that index), so models in non-adjacent or duplicate-looking
slots stay distinct and a later Models-tab change does not relabel a finished
run. The snapshot is a value copy taken when the run starts, so a partial run
that streamed results and never published a record still labels them.

The runner keeps the current results, run record, model snapshot, folder and
review verdicts while it loads the next batch's models and prepares its
configuration and folder. A preflight failure leaves that review available.
At execution start, the runner adopts the new folder and model snapshot and
clears the previous results and verdicts. If execution fails or aborts, the
results already produced belong to the new run and keep its model labels.
The Errors page rebuilds its model choices on run completion, abort, failure
and Models-tab changes, selecting All each time.

### `ImageResult` (src/polyx/core/detection_run/result.py)
Result of one image, Qt-free. The GUI re-exports it unchanged. The review
verdict is not part of this shape: it lives in `DetectorState.verdicts`, keyed
by dense model index and image path.
```python
image_path: Path
predictions: List[Detection]
gt: List[Detection]             # Ground truth (if present)
tp, fp, fn, miscls: int         # serialised projection of `match`
match: Optional[MatchResult]    # the decision the run made; None = no GT
match_iou_thr: float            # rule behind it, recorded in run.json
match_use_mask_iou: bool        # True when mask IoU decided it
tiling_plan: Optional[TilingPlan]  # the tiling decision; None = single pass
tiling: str                     # legacy sentence kept for pre-#125 readers
annotated_png: Optional[bytes]  # Annotated PNG, read from disk on demand
```
`tp/fp/fn/miscls` stay so `run.json` and pre-`match` readers keep working, but
they are the projection of `match`: a reader that needs to know *which* box
was which reads `match` instead of matching again with a rule of its own
(box IoU on a mask-matched run shows errors the run never counted).

### `RunResult` (src/polyx/core/detection_run/result.py)
The Qt-free record of one run. `load_run` rebuilds it from a canonical folder;
pre-canonical folders are not read.
```python
run_dir: Path
images: List[Path]
models: List[ModelInfo]              # dense active-model order
params: RunParams
calibrations: Dict[Path, Calibration]
results: Dict[int, List[ImageResult]]
status: RunStatus                    # running | completed | aborted | failed
error: Optional[str]
skipped_images: List[Path]
started_at, finished_at: Optional[datetime]
execution: Dict[int, ModelExecution] # per-model images/detections/tiling/imgsz
metrics: Dict[int, Dict[str, int]]   # per-model tp/fp/fn/miscls/totals
match_use_mask_iou: bool             # property: any image matched by mask IoU
```

### `Score` and `Criterion` (src/polyx/core/detection_run/operating_point.py)
The one definition of precision, recall and F1, Qt-free. A run carries its own
match; readers sum its counters with `Score.from_decision(...)` instead of
matching again. `score(...)` is the hypothetical confidence sweep (it re-matches
with the rule each image recorded) and `recommend(...)` returns the best
observed threshold, carrying its criterion.
```python
criterion: Criterion     # localisation | with_class
threshold: float
tp, fp, fn, miscls: int  # the counters the criterion counts; see below
precision, recall, f1: float
```
`tp/fp/fn` are already folded by the criterion, so precision and recall are
reproducible from the fields. `miscls` is the reconciliation count: under
localisation it is a subset of `tp`; under with class it is already inside
`fp` and `fn` and is absent from `tp`. It is never added on top of the three
counters a second time.
`Criterion.LOCALISATION` asks only whether the particle was found: a
misclassified box is a true positive, so it adds no false positive and no
false negative. `Criterion.WITH_CLASS` also requires the polymer, so that box
is a false positive of the predicted class and a false negative of the true
one. The Results KPIs and its per-image table use the run's decision under
localisation; the confidence advice, the Compare table's F1 and the report's
second F1 column use with class. Every label in the interface names the
criterion it shows. The report's counter table shows the localisation
counters, and its note converts them to the with-class figure.

Matching is greedy and confidence-ordered: `match_image` visits predictions
from highest to lowest confidence, pairs each with the best unused ground
truth above the IoU threshold, and only then checks the class. A ground-truth
box is paired at most once. The shared evaluator applies COCO's cap of 100
predictions per image and class before scoring.

### `MatchResult` (src/polyx/core/quality/metrics.py)
Prediction vs GT matching (box or mask IoU at the run's `iou_tp`):
```python
tp: int          # True Positives (correct conf and class)
fp: int          # False Positives (no GT)
fn: int          # False Negatives (GT without prediction)
miscls: int      # Correctly located but wrong class
tp_pairs: List[Tuple[int, int]]  # (pred_idx, gt_idx) per true positive
fp_idx: List[int]                # indices into the predictions
fn_idx: List[int]                # indices into the ground truth
miscls_pairs: List[Tuple[int, int]]
```
`run.json` records the rule (`match_iou_thr`, `match_use_mask_iou`) next to the
four counters but not the pair lists: GT and predictions are already persisted,
so `load_run` rebuilds the identity with one `match_image` call — and only when
that call reproduces the stored counters. A mask-matched run reopened from disk
cannot recompute it (masks are not persisted), so its match carries the counts
and no indices rather than a second decision.

---

## 🔄 Data flow

### Detector
```
Images + loaded models + RunParams + CalibrationPolicy
    ↓
run_detection()  (core, Qt-free: decode, calibrate, GT, predict,
                  measure, match, draw, persist)
    ↓
RunResult  (dense active-model indices, partial on abort/failure)
    ├→ DetectorRunner: dense keys → Qt signals → pages
    ├→ generate_report(RunResult) (GUI report page and polyx-detect --full-report)
    ├→ polyx-report: load_run (canonical); pre-canonical folders are refused
    └→ <user data dir>/runs/detect_YYYYMMDD_HHMMSS/
         run.json · detections.csv · <alias>/PNGs + labels + classes.txt
```

Legacy inputs are never rewritten, but they are not read either: the Viewer
requires a canonical `run.json`, `load_legacy_run` is gone, and the compact
report reads only `run.json` + `detections.csv`. Old GUI folders, old headless
folders and legacy calibration index CSVs stay on disk and require an older
Poly-X version; the canonical per-image index is English-only and explicit.

### Trainer
```
Dataset (images/ + labels/ YOLO)
    ↓
YOLO(model_name).train(epochs=..., batch=...)
    ↓
Ultralytics training loop
    ↓
best.pt (best checkpoint)
    ↓
results.csv + curves
    ↓
<user data dir>/runs_train/<run name>/
```

### Labels, classes.txt and data.yaml

The headless YOLO benchmark resolver refuses image paths and SHA-256 digests
shared across declared folds. An optional dataset-root-relative `plate_groups`
CSV adds a check of explicit plate membership and contributes its bytes to the
execution fingerprint. Without it the audit records plate disjointness as
unknown. See the [CSV format and example](docs/hpc-training-pipeline.md#the-box-dataset-is-resolved-once).

`polyx.core.labels` is the only module that reads or writes a YOLO `.txt`
label file or its folder layout. Every consumer imports it directly — the
Viewer, the GT page, the Labeller, the headless engine, the dataset audit
and the Trainer page — and neither `polyx.core` nor `polyx.core.data`
re-exports label I/O of its own. `polyx.core.data` owns the YAML dataset
declaration (`polyx/core/data/yolo.py`) and holds no second codec.

- **`classes.txt`** is the codec's class-name fallback: one file at the
  dataset root for a conventional split layout, one per folder for a plain
  folder. `read_labels` resolves it from the label path, so a caller never
  passes the path itself.
- **`data.yaml`** is not the codec's, and the codec never parses YAML. The
  dataset declaration (`polyx.core.data.yolo`) owns it: it resolves the root,
  each split's location and membership, and the ordered class names, and
  passes the names to the codec as `class_names`. The codec's own precedence
  remains explicit `class_names` → `classes.txt` → `STUDY_CLASSES`; a caller
  that loaded a declaration supplies the first step.

---

## 📝 Conventions

The review checklist lives in [`CODING_STANDARDS.md`](CODING_STANDARDS.md).

- **English is the source language:** Comments, docstrings and identifiers in
  English. User-facing strings are written in English and wrapped in a gettext
  call from `polyx.core.i18n`; Spanish lives only in the catalogs under
  `src/polyx/locales/`.
- **Translation calls:** `_()`, `ngettext`, `pgettext`, `npgettext`; `N_()` or
  `lazy()` when the string is resolved later. Placeholders are named
  `%(name)s` — no f-strings or `{}` braces inside a translation call.
- **Machine contracts:** CSV headers, `run.json` keys, run metadata, numbers,
  ISO dates, log messages and event names do not follow the locale (ADR-0004).
- **Qt Signals:** `models_changed`, `run_started`, `run_finished`, etc.
- **Paths:** Always pathlib `Path`, never strings
- **Colors:** Use `T.ACCENT`, `T.OK`, etc., never hardcodes. As
  **text**, the `_TX` variant (`T.OK_TX`); as **background** of a filled
  button, the base one. In HTML reports, always `T.DOC.*`
- **Methods:** `_` private (widget, signal callback)

---

## 🔗 Key dependencies

- **Ultralytics YOLO** → Inference, training, export
- **OpenCV** → `cv2.rectangle()`, annotation, image reading
- **NumPy** → Bbox, IoU computations
- **Matplotlib** → Plots in reports (in Agg mode, non-interactive)
- **PySide6/Qt** → GUI (signals/slots, QObject)

---

## ⚙️ Common parameters

### Inference (`RunParams`, `DetectorState.params`)
```python
conf: float = 0.25          # Confidence threshold
iou_nms: float = 0.45       # IoU for NMS
iou_tp: float = 0.50        # IoU for error analysis
imgsz: int = 1280           # Network input size (320–8192; 1280 is the Fast profile)
device: str = auto          # CUDA, then MPS, then CPU; "0"/"cpu" override
size_min_um: float = 0.0    # Lower filter (0 = no filter)
size_max_um: float = 0.0    # Upper filter (0 = no filter)
conf_assignment: float = 0.0  # Minimum confidence to attribute a polymer (0 = off)
measure_shape: bool = True  # Mask-aware area/length/width instead of the box
tiling: TilingMode = TilingMode.AUTO  # "auto" | "always" | "never" (English)
tiling_threshold_px: int = 2000
tiling_tile: int = 0        # 0 = derive from min(threshold, imgsz)
tiling_overlap: float = 0.25
```

### Calibration (`CalibrationPolicy`, `DetectorState.calibration`)
Calibration is **not** an inference parameter: it has one owner, the run
policy. The effective per-photo scale lives in `RunResult.calibrations` and
`run.json.calibrations` / `calibration_summary`; `run.json.params` never
claims a scale.
```python
mode: str = "auto"              # "auto" | "manual" | "index" | "none"
um_per_px: float = 0.0          # manual fallback / manual-only value
index_path: Path | None = None  # explicit canonical English index file, index mode
measure_plate: bool = True      # auto only: measure the Petri dish per photo
diameter_plate_mm: float = 100.0
height_plate_mm: float = 0.0    # parallax correction, 0 = off
distance_camera_mm: float = 0.0
```

`index` mode reads `calibration_index.csv` once per run through
`core.measure.calibration.read_calibration_index` and looks up `image_path.name`.
A row found becomes `Calibration(origin=ORIGIN_INDEX)` for that photo alone;
an image absent from the index carries `IMAGE_NOT_IN_INDEX` and no scale, never
the batch-wide manual value. Before inference the engine also refuses a batch
where two images share a basename (`_reject_duplicate_image_names`): the
basename is the key, so one row must never silently scale two photos. The
reader refuses legacy filenames and Spanish headers by name, rejects duplicates
and non-positive or non-finite values, and never searches the filesystem or
rewrites the file it was given.

### Abstention: detecting ≠ identifying

`src/polyx/core/quality/assignment.py`. Below `conf_assignment` the particle **still
counts** as a detected particle, but it is reported as **"unassignable"** instead
of attributing a polymer to it. The report declares in Methods what percentage of
the batch went unassigned.

The reason is chemical, not engineering: Nile Red is **solvatochromic** and its
emission responds to the **polarity** of the environment, not to the polymer's
identity. PET —a polyester— separates cleanly (recall 0.98); PP and LDPE are the
two apolar polyolefins, they share hue and differ only in brightness, which
depends on exposure, focus and thickness. That is why their recall sinks to
0.70 and 0.54.

**It is not a model class, and it must not become one.** A trained `unknown`
class is defined by the doubt of whoever annotates and not by what is seen: the
same particle would end up LDPE one day and unknown the next, and that noise
would land exactly on the two already weakest classes.

**It does not use the margin between the two most probable classes either**, which
would be a better criterion: after NMS, YOLO returns a single confidence and a
single class per box, and the scores of the rest are lost there. Recovering them
requires intercepting the raw head tensor, fragile across ultralytics versions.

### Training
```python
epochs: int = 100
batch: int = 16             # Lower if OOM
imgsz: int = 640            # Lower if OOM
device: str = "0"
optimizer: str = "SGD"      # or "Adam"
lr0: float = 0.01
```

---

## 🐛 Troubleshooting

| Problem | Solution |
|---|---|
| "No module named tkinter" | Reinstall Python, tick tcl/tk |
| "CUDA not available" | Normal, CPU only works (slower) |
| Detector finds nothing | Lower conf to 0.10 in Parameters |
| OOM during training | Lower batch to 4-8, imgsz to 512-576 |
| Report does not open | Check docs/manual/Manual_PolyX.html manually |

---

## 📚 Automatically generated files

- **docs/manual/Manual_PolyX.html / Manual_PolyX.en.html** (+ their PDFs) —
  built from scratch by `tools/manual/generate_manual.py`: text, figures,
  index and stylesheet. Versioned: a fresh ZIP download opens it offline.
- **tools/manual/manual_text_es.py / manual_text_en.py** — the manual's
  text. Content only; the engine is in `tools/manual/generate_manual.py`.
- **docs/assets/manual_screenshots/** — screenshots the manual embeds, one
  folder per source: `es/` and `en/` (interface, one language each), plus
  `web/` and `win/`.

To regenerate (screenshots first, manual after):
```bash
.venv\Scripts\python.exe tools\manual\capture_manual.py --salida docs/assets/manual_screenshots/es
set POLYX_LOCALE=en && .venv\Scripts\python.exe tools\manual\capture_manual.py --salida docs/assets/manual_screenshots/en
.venv\Scripts\python.exe tools\manual\generate_manual.py --pdf
```

> The previous generator replaced figures *by position* inside an already written
> HTML. It was retired in September 2026 —it lives in the git history— because
> with the current manual it would misplace the images without warning.

---

## 🔮 Next improvements (under construction)

- ✅ Detector: Working, HTML report
- ✅ Trainer: Working, live curves
- ✅ Labeller: Working, verified with 552 crops (Aug 2026)
- ✅ Viewer: Working, calibration repaired and verified (Aug 2026)
- 📋 Dataset validation (duplicates, outliers)
- 🤖 Automatic parameter recommendations

---

## Agent skills

### Issue tracker

GitHub issues on `Freston1605/micra` — always pass `-R Freston1605/micra` to `gh` (bare `gh` resolves to upstream). See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels, identity-mapped. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context. See `docs/agents/domain.md`.

### Repository settings

The protections that are not YAML — release-tag ruleset, action-SHA pinning,
private vulnerability reporting, Dependabot alerts — and how to re-apply them.
See `docs/agents/repository-settings.md`.

---

## 📞 Contact

**Maintainer:** Franco Ignacio Valdés Navarro  
Laboratorio de Química Ambiental — Pontificia Universidad Católica de Valparaíso  
Security reports go through GitHub's private vulnerability reporting
([`SECURITY.md`](SECURITY.md)); there is no contact address.

**Repo:** https://github.com/Freston1605/micra
