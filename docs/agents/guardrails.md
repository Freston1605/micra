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

| Pattern (without `shell:` prefix) | Why blocked |
|---|---|
| `*git push *--force*`, `*git push -f*`, `*git push * -f*` | Force-pushes rewrite shared history. Ordinary topic-branch pushes are allowed so agents can open PRs; `main` is protected by the default-branch ruleset (`pull_request`, `non_fast_forward`, `deletion`), not by this deny. |
| `*git reset --hard*` | Discards work irreversibly. |
| `*git clean -f*`, `*git clean -df*`, `*git clean -d?f*`, `*git clean * -f*`, `*git clean *--force*` | Deletes untracked files irreversibly. |
| `*git branch -D*`, `*git stash drop*`, `*git stash clear*` | Force-deletes a branch or irreversibly drops stash entries. |
| `*git checkout -f*`, `*git checkout --force*`, `*git switch -f*`, `*git switch --discard-changes*`, `*git switch --force*` | Discards local changes irreversibly. |
| `*git checkout .`, `*git checkout . *`, `*git checkout -- .`, `*git checkout -- . *` | Discards working-tree changes in bulk. |
| `*git restore .`, `*git restore . *`, `*git restore --staged .`, `*git restore --staged . *`, `*git restore --worktree .`, `*git restore --worktree . *` | Discards working-tree/index changes in bulk. |
| `*git commit *--no-verify*`, `*git commit -n*`, `*git commit -?n*`, `*git commit * -n*`, `*git commit * -?n*` | Bypasses local hooks; CI still catches it, but the bypass is forbidden. |
| `*git merge *--no-verify*`, `*git cherry-pick *--no-verify*`, `*git revert *--no-verify*` | Same hook-bypass ban for history-writing commands. |

OpenCode resources are whole-value wildcard matches (`*`, `?`), so each
pattern leads with `*`: a guarded command is caught even inside a chained,
environment-prefixed or wrapped invocation. This is an accident guard, not a
sandbox: `git -C`, aliases, `bash -c` wrappers and a force refspec (`+branch`)
can still evade it. CI and the `main` ruleset remain the backstop.

To add or remove a rule, update this document and the harness wiring together;
`tests/test_guardrail_policy.py` checks that the table and `opencode.jsonc`
list the same patterns in the same order.

## Harness wiring (vendor-agnostic pattern)

The **policy** is the table above. **Wiring** is harness-specific and should be
thin:

- **OpenCode (committed):** `opencode.jsonc` at the repo root declares the
  same rules as V2 `policies` hard denies. See https://opencode.ai/docs/policies.
- **Other harnesses (when adopted):** add an equivalent adapter (for example a
  PreToolUse hook that calls a small portable policy checker) that enforces the
  same command set. No portable runner exists yet because OpenCode is the only
  harness in use. Do not add vendor-only policy logic; keep this document as
  the source of truth.

## Check ownership (no accidental duplication)

| Check | Owner | Runs locally | Runs in CI |
|---|---|---|---|
| `uv lock --check` | `tools/check.py` (gate) | `python tools/check.py` | `ci.yml` → `quality` (explicit step before sync; gate passes `--skip-lock-check`) |
| `check_i18n.py` | `tools/check.py` (gate) | gate + pre-commit hook | `ci.yml` → `quality` (gate) |
| `check_palette_fallbacks.py` | `tools/check.py` (gate) | gate + pre-commit hook | `ci.yml` → `quality` (gate) |
| `ruff check` / `ruff format --check` | `tools/check.py` (gate) | gate + pre-commit hook (autofix/format) | `ci.yml` → `quality` (gate) |
| `ty check src/polyx` | `tools/check.py` (gate) | gate | `ci.yml` → `quality` (gate) |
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
