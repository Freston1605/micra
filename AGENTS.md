# Poly-X — instructions for agents

**All project documentation is in [CLAUDE.md](CLAUDE.md).** Read it before
touching anything: architecture, modules, data flow, key classes,
palette, parameters, and the decisions already made and why.

Quick pointers (avoid re-reading the whole file):
- Coding conventions (English identifiers, pathlib, theme colours, …): `CLAUDE.md` § "Conventions" (~line 621).
- Palette / theme tokens and what does NOT follow the theme: `CLAUDE.md` § "Themes and palette" (~line 190).
- Issue tracker, PRs, triage labels: `docs/agents/issue-tracker.md`, `docs/agents/triage-labels.md`.
- Repository settings (rulesets, pinning, security switches): `docs/agents/repository-settings.md`.
- Agent guardrails (blocked commands, hook-bypass ban, check ownership): `docs/agents/guardrails.md`.
- Coding standards / contribution checks: `CODING_STANDARDS.md`, `CONTRIBUTING.md`.
- Architecture decisions: `docs/adr/`.

This file exists only because some tools look for `AGENTS.md` by
convention. **Do not duplicate content here.**

> Until September 2026 this file was a trimmed copy of CLAUDE.md, and
> it fell behind: it still said the Labeller and the Viewer were "under
> construction" —both shipped in August— and that PP fluoresces orange,
> when measurement showed it is yellowish-green. Keeping two copies of
> the same document is not free: one of them lies, and you cannot tell
> which.

## The minimum before writing code

The review checklist for these rules is
[`CODING_STANDARDS.md`](CODING_STANDARDS.md).

- **Code comments, docstrings and identifiers in English** — and so is every
  user-facing string: English is the source language, wrapped in a gettext
  call; Spanish lives only in `src/polyx/locales/`.
- **Paths always with `pathlib.Path`**, never bare strings.
- **Colors from `polyx/gui/theme.py`** (`T.ACCENT`, `T.OK`…), never by hand.
- **Nothing OS-specific outside `polyx/core/platform.py`.**
- Images with `cv2.imdecode`/`imencode` over `np.fromfile`, not `imread`/`imwrite`:
  on Windows those fail silently with accented paths.
- Dev env: **`uv sync --extra gui`** — the suite imports Qt; plain
  `uv sync` prunes PySide6 from the `.venv`.
- **Docs ship with the behaviour** — manual text and CLAUDE.md updates
  ride in the same PR as the change that makes them true; the worktree
  never carries uncommitted doc updates across builds.
- **Run the gate with `uv run --locked --extra gui python tools/check.py`**
  (or the project `.venv` interpreter; system `python` may lack PySide6) —
  translation audit, suite, ruff and the ty engine check, from any checkout
  or worktree. Wait until the **full suite passes with zero failures and
  zero skips** before calling anything done.
- **Never bypass local hooks** — do not use `git commit --no-verify` or
  `-n`; CI re-runs the checks, and the bypass is blocked by local guardrails
  (see `docs/agents/guardrails.md`).
- **Branch from `origin/main`**, never from a merged feature-branch tip:
  this repo squash-merges, so old tips are not ancestors and produce
  phantom PR conflicts.
