# Contributing to MICRA

MICRA (*Microplastic Identification, Counting and Recognition Application*) is
the laboratory's continuation of Poly-X; the distribution is `micra` and the
repository is `Freston1605/micra`, while the import package stays `polyx` until
the post-paper rename.
See [ADR-0011](docs/adr/0011-linux-first-distribution-scope.md) and
[`GLOSSARY.md`](GLOSSARY.md).

## Scope and distribution channels

The supported platform is Linux x86_64, exercised by CI; Windows is best effort
and macOS is unsupported. **A new distribution channel — PyPI beyond the
deferred pre-release rehearsal, conda, Homebrew, a bundled installer or an
auto-updater — requires a new ADR.** Scope does not grow one channel at a time
by convenience: the decision and its retirements are recorded, so a later
contributor can see why the surface is what it is.

## What the CI does

Three words, used the same way everywhere:

- **preview** — the local hooks, run by `pre-commit.yml`. Fast, and not
  authoritative: it catches a format or convention mistake before the gate
  looks at it.
- **gate** — `quality` in `ci.yml`: translation audit, palette rule, the full
  suite, ruff and ty, run by `python tools/check.py`. The gate is the
  contract, and it is the only owner of those checks.
- **pipeline** — `ci.yml` as a whole: the gate, the 3.12 suite, the packaging
  job and the two read-only jobs beside the gate.

`publish.yml` runs the pipeline; it does not keep its own copy of the checks.

Two workflows run on **every PR** and on every push to `main`:

- **`pre-commit.yml`** — the preview: it runs the hooks in
  `.pre-commit-config.yaml` with `pre-commit run --all-files`, so a hook you
  never installed locally still fails the PR. It skips the gate-owned hooks
  `ruff-check`, `ruff-format`, `no-hardcoded-fallback` and `i18n-audit`
  (`SKIP`), because the gate owns them; running them here too would enforce
  the same checks twice (and the ruff hooks rewrite files in place, changing
  files instead of reporting them in CI). They stay in the configuration for
  local use.
- **`ci.yml`** — the pipeline, which is the gate plus the checks around it:
  1. Checks `uv.lock` is current before any dependency sync.
  2. Installs the Qt libraries needed without a display (`libegl1`, `libgl1`,
     `libxkbcommon0`, `libdbus-1-3`, `libfontconfig1`) and syncs the locked
     environment (`uv sync --locked --extra gui`) on Python 3.11.
  3. Runs the gate: `python tools/check.py` — translation audit, palette rule,
     the full suite (serial, `QT_QPA_PLATFORM=offscreen`), ruff and ty. Ruff
     included, at the version pinned in the development group, so a check
     added to `tools/check.py` cannot silently miss CI. ty blocks repo-wide on
     `src/polyx`. The suite also reads the console scripts from the installed
     distribution metadata, compares them with `[project.scripts]` and imports
     every target, so a broken entry point fails the pull request rather than a
     release.
  4. A separate `test` job runs the suite on Python 3.12.
  5. A `build` job depends on the gate only. It builds the wheel and sdist,
     runs `tools/check_wheel.py` against the wheel — the compiled Spanish
     catalog is inside and the pseudo-locale is not — and uploads the wheel as
     the run artifact. On a pull request it installs no Qt libraries and
     creates no virtual environment, so it starts beside the 3.12 suite
     instead of after it.

Everything that installs the built distribution runs when the event is **not a
pull request** — a `v*` tag, a push to `main`, or a manual run of
`publish.yml`: uv creates the
environment and installs the wheel with the `[gui]` extra, then every CLI
console script starts with `--help` and the GUI imports. One definition, in
`ci.yml`; ADR-0006 says why.

Two more `ci.yml` jobs run read-only beside the gate. Neither waits for another
job and nothing waits for them, so they add a line to the checks list but not a
second to the verdict:

- **`dependency-review`** — on pull requests only, diffs the resolved
  dependency set against the base branch and fails when the diff introduces a
  package with a known advisory (`fail-on-severity: low`). Keeping exact pins
  says nothing about whether those pins are vulnerable; this is the check that
  reads them. Python dependency graphs include `uv.lock`, so a lock bump is
  reviewed like any other dependency change. It posts nothing in the pull
  request: that would need `pull-requests: write`, and the job is read-only.
- **`workflow-lint`** — `actionlint` over `.github/workflows/*.yml`, which
  checks the `${{ }}` expressions and, because `shellcheck` sits on `PATH`,
  the shell inside every `run:` block; then `zizmor`, which audits the security
  posture (unpinned action refs, `${{ }}` interpolated into a script, excess
  permissions). Both run from pinned artifacts: actionlint's release tarball
  and shellcheck's, each verified against the published SHA-256, and zizmor
  through `uvx zizmor==<version>`. zizmor runs with no configuration file, so
  every finding at every severity fails the PR. actionlint has one exception,
  scoped to the `$/` gate call in `publish.yml`; `.github/actionlint.yaml` owns
  it — cause, scope and removal trigger.

The same two commands run locally, and they are the fast loop for a workflow
change:

```bash
actionlint .github/workflows/*.yml   # with shellcheck on PATH
uvx zizmor==1.32.0 .github/workflows/
```

`publish.yml` is separate and does not run per PR: it is wired to publish to
PyPI on `v*` tags via Trusted Publishing, but ADR-0011 defers publication until
the paper's artifact is archived, so the channel is prepared and rehearsed
rather than open; the ordered steps live in
[`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md). A tag run starts with
a job named `ci` that calls
`ci.yml` through `workflow_call` as `$/.github/workflows/ci.yml`, GitHub's
self-repository form, so the call resolves to this repository at the running
commit. That is the same pipeline every PR runs — which is why "gate" names the
local check runner and nothing else — so a tag on a red commit cannot reach
PyPI, where a version number is spent forever. The `build` job then rejects a
tag whose commit is not on `main`, checks that the tag names the version in the
built wheel, and `release` attaches the same files to a GitHub release.

So the split is: **a pull request proves the source** — the gate — **and the
packaging invariant the source tree cannot see** (the compiled catalog is in
the wheel, the pseudo-locale is not); **a tag proves the distribution**: the
wheel installs into a clean environment with uv, every CLI console script
starts, and the GUI imports. A manual run of `publish.yml` from the Actions UI
is a rehearsal: it runs the whole pipeline, including the installed-wheel
smoke, then builds the distributions and uploads nothing to PyPI. The ordered
steps that cannot be undone — the tag, the PyPI version, the weight digest, the
DOI — live in [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md).

Every `uses:` is pinned to a commit SHA with its release in a comment, and
`.github/dependabot.yml` opens one grouped PR a week for patch and minor action
bumps — each major gets its own PR, with its migration notes. A pinned action
that nobody updates is just an old action.

Before pushing, run the same checks locally:

```bash
uv run ruff check src/ tests/ tools/
uv run ruff format --check src/ tests/ tools/
uv run ty check src/polyx
```

After editing dependencies, run `uv lock` and commit the lock: CI runs
`uv lock --check`, and the suite asserts every declared package is present in
`uv.lock`. The uv version itself is pinned by `required-version` in
`pyproject.toml`, and the workflows install exactly that version, so bumping uv
means re-locking in the same commit. The pin must match the uv version
Dependabot bundles for security updates; see
`docs/agents/repository-settings.md`.

The whole gate — translation audit, suite, ruff and ty — in one command,
from any checkout or git worktree:

```bash
python tools/check.py                              # full suite, serial
python tools/check.py --static                     # review: audit, palette, ruff, ty
python tools/check.py tests/test_annotate.py -q    # one file, serial
python tools/check.py --parallel                   # full suite, one worker per core
python tools/check.py tests/test_annotate.py --parallel=4 -q
```

In a worktree, `tools/check.py` uses that worktree's `.venv` only when it can
import PySide6. A partial environment created by `uv run` without the GUI
extra is skipped in favour of the main checkout's interpreter, with a warning.
If you want the worktree to own its environment, run `uv sync --extra gui`
there first.

That indirection means the selected interpreter may be older than the branch's
pins. The gate warns — without failing — when `pyproject.toml` or `uv.lock`
changed after the selected environment was synced, naming
`uv sync --extra gui` as the remedy; `uv lock --check` only proves the two
dependency files agree with each other. The warning runs in both the full gate
and `--static`.

The stamp is the newest `.dist-info` mtime, not a content comparison, so a
fresh worktree that inherits the main checkout's `.venv` can warn even when
the dependency files are byte-identical: checking out or editing them moves
their mtime past the environment's. Treat the warning as a prompt to sync, not
as proof that the environment is wrong. The inherited-`.venv` worktree
scenario is verified by hand; the suite exercises the real probe against a
throwaway environment and pins the comparison arithmetic separately.

Tests run **serially by default**. CI always runs serially and remains the
reproducibility reference. `--parallel` (bare: `-n auto`) or `--parallel=N`
(`-n N`) is an explicit local convenience; the gate never enables it on its
own. A failure under `--parallel` must be re-run without the flag before it is
treated as real: xdist can surface ordering or shared-state problems that a
serial run does not. Every other argument (`tests/...`, `-k`, `-q`, …) is
forwarded to pytest untouched.

## Running the same tests locally

### Windows (the development machine)

```batch
.venv\Scripts\python.exe -m pytest -q
```

### macOS / Linux

```bash
python -m pytest -q          # inside the project .venv
```

- The suite pins the interface language with `POLYX_LOCALE=es`. If the report
  comes out in English and a test that reads report text fails, do not touch
  the test: it is pinned on purpose.
- No model, GPU or dataset is needed: the `.pt` weights and images are not part
  of the suite (they are in .gitignore).

## Debugging a red build

1. Open the failed PR on GitHub and look at the red workflow or job:
   - `pre-commit` → the hook name and its diff are in the log. Run
     `uv run pre-commit run --all-files` locally; `pre-commit clean` resets a
     stale hook environment.
   - `CI` → `quality` → read the failing step. `Lockfile is current` means the
     lock is stale: run `uv lock` and commit `uv.lock`. **Do not** relax a pin:
     `numpy>=2` breaks ultralytics 8.3.40 validation (they removed `np.trapz`),
     and bumping `PySide6` can change Qt dialog behaviour. `Run the gate` prints
     the command that failed; reproduce it with `python tools/check.py`. A ruff
     failure is that step too: run `uv run ruff check src/ tests/ tools/`
     and `uv run ruff format --check src/ tests/ tools/`, fix with
     `ruff check --fix` / `ruff format`, and leave unrelated files alone. The
     same gate step owns blocking `ty check src/polyx`; run it directly to
     reproduce a type failure.
   - `CI` → `test` → the failing test is printed with its assertion. The suite
     is deterministic: if it passes locally it should pass in CI; if it fails
     only in CI, check the language (`POLYX_LOCALE`) and the locale.
   - `CI` → `build` → the wheel build, the packaged-catalog check, or — on a
     tag, on a push to `main`, or on a manual publish run — the wheel install
     and console-script smoke.
     Reproduce the catalog check with `uv build -o dist` and
     `python tools/check_wheel.py dist/*.whl`; a missing `messages.mo` means
     the build hook did not run or Hatchling filtered the artifact.
   - `CI` → `workflow-lint` → the finding names the file, line and column.
     `expression` means a `${{ }}` that does not resolve (a missing `needs:`, a
     typo); `shellcheck` means the shell inside a `run:` block; a bare zizmor
     title (`template-injection`, `unpinned-uses`, `artipacked`) is the audit
     it came from. Reproduce with the two commands above, on the files you
     changed.
   - `CI` → `dependency-review` → the log lists the advisory, the package and
     the version that introduced it. Bump past the patched version if there is
     one; if the package cannot move, the honest fix is a documented exception
     in the workflow, not a weaker threshold.
2. Reproduce locally with the same command as the step (Linux above).
3. Push the fix to the same branch: the job re-runs on its own, and the new push
   cancels the previous run.

## Local pre-commit guardrails

The hooks in `.pre-commit-config.yaml` run locally and in the `pre-commit`
workflow, so a hook that fails on your machine fails the PR too. Gate-owned
hooks are skipped in `pre-commit.yml` because `ci.yml` runs them through
`tools/check.py` (single owner, no duplicate enforcement): `ruff-check`,
`ruff-format`, `no-hardcoded-fallback`, and `i18n-audit`. Locally the ruff
hooks auto-fix (`ruff check --fix`, `ruff format`); the others report.
`english-added-lines` stays pre-commit-owned (its staged-diff semantics do not
map cleanly to a full-tree gate run) and is the hook `pre-commit.yml` backstops
in CI.

Install them once in the dev environment, then run them manually at any time:

```bash
uv sync --extra gui
uv run pre-commit install
uv run pre-commit run --all-files
```

Never bypass hooks with `git commit --no-verify` or `-n`. CI re-runs the
checks, but the bypass is forbidden and local agent guardrails block it (see
[`docs/agents/guardrails.md`](docs/agents/guardrails.md)).

Local hooks enforce these conventions:

- `english-added-lines` — the lines a commit adds to `src/` and `tests/` carry
  no Spanish comments, docstrings or identifiers. On a whole-tree run, a
  `src/` file with no staged changes is scanned in full; `tests/` keeps the
  added-lines rule so grandfathered Spanish names still pass.
- `i18n-audit` — the committed `messages.pot` matches the source tree, every
  shipped catalog is fully translated with matching `%(name)s` placeholders,
  and no user-visible string bypasses the translation call.
- `no-hardcoded-fallback` — no literal fallback in a
  `CLASS_COLOR_HEX.get(...)` lookup; use `T.FALLBACK_COLOR_HEX`.

The same checks are listed in [`CODING_STANDARDS.md`](CODING_STANDARDS.md).
Check ownership and Layer 1 command guardrails are documented in
[`docs/agents/guardrails.md`](docs/agents/guardrails.md).

## Translating the interface

English is the source language: every user-facing string is an English
sentence wrapped in a gettext call, and the English sentence is the message id.
Spanish is a catalog, not code. The workflow is extract → translate → compile →
test, and every step has a command:

```bash
python tools/i18n/cli.py extract   # regenerate src/polyx/locales/messages.pot
python tools/i18n/cli.py update    # merge the template into every catalog
python tools/i18n/cli.py compile   # write the .mo files the runtime reads
python tools/i18n/cli.py audit     # the gate: fail on any drift
python tools/i18n/cli.py pseudo    # generate the development pseudo-locale
```

1. **Extract.** `extract` walks `src/polyx` for translation calls and rewrites
   the committed template `src/polyx/locales/messages.pot`. Run it after
   adding, removing or moving a wrapped string — and after any edit to a module
   that contains wrapped strings, including a pure code move or a formatter
   rewrite that changes no string. Every edit shifts the `#:` line references
   in the template and catalogs, so a template that was fine yesterday can be
   stale today. Run `extract` before `update`; if a formatter runs after the
   catalog sync, sync the catalogs again.
2. **Update.** `update` merges the template into every shipped catalog under
   `src/polyx/locales/<tag>/LC_MESSAGES/messages.po`. Existing translations are
   kept; new entries arrive empty or fuzzy.
3. **Translate.** Edit the `.po` directly. It is plain data any CAT tool or
   editor can open. Fill every `msgstr`; keep every `%(name)s` placeholder and
   use the catalog's plural forms. A translator does not need Python.
4. **Compile.** `compile` writes the `.mo` files the runtime reads. They are
   gitignored build artifacts: the wheel compiles them in a build hook. A
   development checkout also compiles a missing catalog on demand into a
   temporary cache, so a fresh clone is not silently English-only.
5. **Test.** `python tools/check.py` runs the translation audit, the suite,
   ruff and ty. The audit is also the `i18n-audit` pre-commit hook, so the
   same failure appears before the commit leaves your machine.

The template is committed on purpose: the audit compares it with a fresh walk
of the source and fails when they disagree, which is how a forgotten wrapper
is caught in the pull request that introduced it. Never edit the `.pot` by
hand — regenerate it with `extract`.

### Merging two branches that both touch the catalogs

Every branch regenerates `messages.pot` and the Spanish catalog, so a merge
between two of them conflicts on those files in text position. Two git merge
drivers replace that with a merge by message identity. Enable them once per
clone:

```bash
python tools/i18n/cli.py install-merge-driver
```

That writes four `merge.*` settings into this clone's local git config, which
`.gitattributes` binds to the two catalog paths, and installs a `post-merge`
hook. Both are local: a fresh clone has to run the command again, and running
it twice is harmless. An unrelated `post-merge` hook is left untouched with a
warning rather than overwritten.

During a merge, the translation catalog keeps an entry that only one side
added, and takes a translation when the other side left it empty. When both
sides translated the same message differently the driver exits 1 and leaves
the union in the file, so the difference is still yours to settle — it does not
pick a winner between two competing translations. The template is not merged
entry by entry: it is generated, so the merge keeps our side and the
`post-merge` hook rebuilds it with `extract` once the merged sources are in
place. That is why the hook exists — git runs a merge driver before the other
side's files are written, so regenerating there would describe a half-merged
tree.

To see which strings were never extracted, generate the pseudo-locale and run
the application with it:

```bash
python tools/i18n/cli.py pseudo
POLYX_LOCALE=qps_ploc python -m polyx.gui
```

Every translated string appears bracketed and accented; an English sentence on
screen is a string that bypassed the translation call. The pseudo-locale is
development-only: it is gitignored, excluded from the wheel, and it is not
part of any gate.

Adding a language is adding a directory: create
`src/polyx/locales/<tag>/LC_MESSAGES/messages.po` with an empty catalog, run
`update`, and translate it. No Python change and no entry in a language list:
the directory is the registration and Babel supplies the display name.

## Before opening a PR

- The full suite passes locally (`pytest -q`, zero failures), and
  `ruff check` / `ruff format --check` are clean (see above).
- The local hooks pass: `uv run pre-commit run --all-files` (or the commit
  hook ran on your last commit).
- The PR body follows `.github/PULL_REQUEST_TEMPLATE.md`; that file is the
  single owner of the required fields.
- Comments, docstrings and identifiers are in English. User-facing strings are
  written in English and wrapped in a gettext call; Spanish lives only in the
  catalogs under `src/polyx/locales/` (see `CODING_STANDARDS.md`, ADR-0003 and
  ADR-0004).
- The PR body names its originating spec on its own line: `Spec: #N` (or
  `Spec: none` when there is no spec). Review tooling resolves the spec
  source from that line before falling back to commit-message references.

---

## The 2 AM diagnostic (observability)

- Every module keeps a JSONL journal in `~/.polyx/logs/<module>.jsonl`
  (`POLYX_LOG_DIR` redirects it). Rotation: 5 MB × 3 copies.
- Read it with jq:
  ```bash
  jq -r '"\(.ts) \(.level) \(.event) \(.data)"' ~/.polyx/logs/detector.jsonl | tail -40
  ```
- Event names are English `verb.object` pairs (run.finish, imgsz.fallback,
  report.error, train.error, update.available). Failures go at level
  ERROR and carry the traceback in `exc`.
- More detail: `POLYX_LOG=debug python -m polyx.gui.detector`
- The signals that should raise an alarm: `imgsz.fallback` (the batch ran
  at less resolution than requested), `run.sin_forma_alta` (many particles
  left unmeasured), and any `*.error` event.
