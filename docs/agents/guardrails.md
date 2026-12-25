# Agent guardrails

Deterministic guardrails for agent-driven development in this repository.
The policy is vendor-agnostic; harness wiring is a thin adapter over it.

## Layers

| Layer | Where | Bypassable? | Owner |
|---|---|---|---|
| Tool-call guard (local) | `opencode.jsonc` (OpenCode wiring) + this policy | Only by changing config | This document (policy) |
| Pre-commit hooks (local) | `.pre-commit-config.yaml` | Yes (`--no-verify`) — forbidden | Hook config |
| CI backstop | `.github/workflows/ci.yml`, `.github/workflows/pre-commit.yml` | No (required checks) | `tools/check.py` / workflows |
| Guidance | `AGENTS.md`, `CODING_STANDARDS.md`, `CONTRIBUTING.md` | Yes (advisory) | Docs |

## Blocked shell commands (Layer 1 policy)

Agents must not run these commands. The OpenCode wiring in `opencode.jsonc`
enforces them as hard `policies` denies (`tool.use`, non-overridable).

| Command / pattern | Why blocked |
|---|---|
| `git push *` | Pushing is a human-reviewed action; agents must not publish changes. |
| `git reset --hard *` | Discards work irreversibly. |
| `git clean -f*` | Deletes untracked files irreversibly. |
| `git branch -D *` | Force-deletes a branch. |
| `git checkout . *`, `git checkout -- . *` | Discards working-tree changes in bulk. |
| `git restore . *`, `git restore --staged . *`, `git restore --worktree . *` | Discards working-tree/index changes in bulk. |
| `git commit *--no-verify*`, `git commit -n *`, `git commit * -n *` | Bypasses local hooks; CI still catches it, but the bypass is forbidden. |
| `git merge *--no-verify*`, `git cherry-pick *--no-verify*`, `git revert *--no-verify*` | Same hook-bypass ban for history-writing commands. |

To add or remove a rule, update this document and the harness wiring together.

## Harness wiring (vendor-agnostic pattern)

The **policy** is the table above. **Wiring** is harness-specific and should be
thin:

- **OpenCode (committed):** `opencode.jsonc` at the repo root declares the
  same rules as V2 `policies` hard denies. See https://opencode.ai/docs/policies.
- **Other harnesses:** add an equivalent adapter (e.g. a PreToolUse hook that
  calls a portable policy script) that enforces the same command set. Do not
  add vendor-only policy logic; keep this document as the source of truth.

## Check ownership (no accidental duplication)

| Check | Owner | Runs locally | Runs in CI |
|---|---|---|---|
| `uv lock --check` | `tools/check.py` (gate) | `python tools/check.py` | `ci.yml` → `quality` (explicit step before sync; gate passes `--skip-lock-check`) |
| `check_i18n.py` | `tools/check.py` (gate) | gate + pre-commit hook | `ci.yml` → `quality` (gate) |
| `check_palette_fallbacks.py` | `tools/check.py` (gate) | gate + pre-commit hook | `ci.yml` → `quality` (gate) |
| `ruff check` / `ruff format --check` | `tools/check.py` (gate) | gate + pre-commit hook (autofix/format) | `ci.yml` → `quality` (gate) |
| `ty` (core/cli) | `tools/check.py` (gate) | gate | `ci.yml` → `quality` (gate) |
| `pytest` | `tools/check.py` (gate) | gate | `ci.yml` → `quality` (3.11) + `test` (3.12) |
| `english-added-lines` | pre-commit hook (`tools/check_english_ids.py`) | pre-commit | `pre-commit.yml` (backstop) |
| dependency review | `ci.yml` | — | PR only |
| workflow lint (actionlint/shellcheck/zizmor) | `ci.yml` | — | CI |

`pre-commit.yml` skips gate-owned hooks (`ruff-check`, `ruff-format`,
`no-hardcoded-fallback`, `i18n-audit`) to avoid duplicate enforcement; it
still runs `english-added-lines` as the CI backstop for that hook.

`uv lock --check` is the one case with an ordering constraint: CI must fail on
a stale lock before syncing, so `quality` runs it explicitly before `uv sync`
and tells the gate to skip the duplicate.
