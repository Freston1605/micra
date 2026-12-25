"""The guardrail policy table, OpenCode wiring and gate stay in agreement.

``docs/agents/guardrails.md`` is the vendor-agnostic policy; ``opencode.jsonc``
is the thin OpenCode adapter, and ``tools/check.py`` owns the gate commands the
ownership table lists. This is a file contract: it reads the files in the tree
and checks pattern behaviour without running a shell.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
POLICY_DOC = ROOT / "docs" / "agents" / "guardrails.md"
OPENCODE_CONFIG = ROOT / "opencode.jsonc"
GATE = ROOT / "tools" / "check.py"


def _strip_line_comments(text: str) -> str:
    """Drop ``//`` comments outside JSON strings from the JSONC config."""
    lines: list[str] = []
    for line in text.splitlines():
        in_string = False
        escaped = False
        cut = len(line)
        for index, char in enumerate(line):
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "/" and line[index + 1 : index + 2] == "/":
                cut = index
                break
        lines.append(line[:cut])
    return "\n".join(lines)


def _policies() -> list[dict[str, str]]:
    data = json.loads(_strip_line_comments(OPENCODE_CONFIG.read_text(encoding="utf-8")))
    policies: list[dict[str, str]] = data["policies"]
    return policies


def _documented_patterns() -> list[str]:
    text = POLICY_DOC.read_text(encoding="utf-8")
    section = text.split("## Blocked shell commands", 1)[1].split("\n## ", 1)[0]
    patterns: list[str] = []
    for line in section.splitlines():
        if not line.startswith("| `"):
            continue
        cell = line.split("|")[1]
        patterns.extend(re.findall(r"`([^`]+)`", cell))
    return patterns


def _matches(pattern: str, command: str) -> bool:
    """OpenCode whole-value wildcard matching: ``*`` zero+ chars, ``?`` one."""
    expression = "".join(
        ".*" if char == "*" else "." if char == "?" else re.escape(char) for char in pattern
    )
    return re.fullmatch(expression, command, flags=re.DOTALL) is not None


def _blocked(command: str) -> bool:
    return any(
        policy["action"] == "tool.use"
        and policy["effect"] == "deny"
        and policy["resource"].startswith("shell:")
        and _matches(policy["resource"].removeprefix("shell:"), command)
        for policy in _policies()
    )


def _gate_commands() -> list[list[str]]:
    spec = importlib.util.spec_from_file_location("polyx_check_gate", GATE)
    assert spec is not None and spec.loader is not None
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    commands: list[list[str]] = module._commands(
        Path(sys.executable), [], [], static=False, skip_lock_check=True
    )
    return commands


def test_policy_table_and_opencode_wiring_list_the_same_patterns():
    policies = _policies()
    assert policies
    for policy in policies:
        assert policy["action"] == "tool.use"
        assert policy["effect"] == "deny"
        assert policy["resource"].startswith("shell:")
    resources = [policy["resource"].removeprefix("shell:") for policy in policies]
    assert resources == _documented_patterns()


def test_normal_topic_branch_pushes_are_allowed():
    for command in (
        "git push",
        "git push origin feat/guardrails",
        "git push -u origin feature-foo",
        "cd /repo && git push origin fix/ty",
    ):
        assert not _blocked(command), command


def test_destructive_variants_and_chained_commands_are_blocked():
    for command in (
        "git push --force origin feat/x",
        "git push --force-with-lease origin feat/x",
        "git push -f origin feat/x",
        "git push origin feat/x -f",
        "cd /repo && git push -fu origin feat/x",
        "FOO=1 git reset --hard HEAD",
        "git reset --hard",
        "git clean -f",
        "git clean -fd",
        "git clean -df",
        "git clean -dxf",
        "git clean -d -f",
        "git clean -d --force",
        "git branch -D old-branch",
        "git stash drop",
        "git stash clear",
        "git checkout -f",
        "git checkout --force main",
        "git switch -f main",
        "git switch --discard-changes",
        "git switch --force main",
        "git checkout .",
        "cd /repo && git checkout .",
        "git checkout -- .",
        "git checkout -- . && make test",
        "git restore .",
        "git restore --staged .",
        "git restore --worktree .",
        "git commit --no-verify -m msg",
        "git commit -n -m msg",
        "git commit -anm msg",
        "git commit -m msg -n",
        "env X=1 git commit -m msg -an",
        "git merge --no-verify topic",
        "git cherry-pick --no-verify abc123",
        "git revert --no-verify abc123",
    ):
        assert _blocked(command), command


def test_safe_or_scoped_commands_are_not_blocked():
    for command in (
        "git status",
        "git commit -m fix",
        "git commit -am fix",
        "git clean -n",
        "git clean -d -n",
        "git checkout main",
        "git checkout -- src/file.py",
        "git restore src/file.py",
        "git restore --staged src/file.py",
        "git stash list",
        "git stash show",
    ):
        assert not _blocked(command), command


def test_check_ownership_table_matches_the_gate():
    text = POLICY_DOC.read_text(encoding="utf-8")
    assert "| `ty check src/polyx` |" in text
    commands = _gate_commands()
    tails = [command[1:] for command in commands]
    assert ["-m", "ty", "check", "src/polyx"] in tails
    assert ["-m", "ruff", "check", "src", "tests", "tools"] in tails
    assert ["-m", "ruff", "format", "--check", "src", "tests", "tools"] in tails
    assert ["-m", "pytest", "-q"] in tails
    assert any(command[-1].endswith("tools/check_i18n.py") for command in commands)
    assert any(command[-1].endswith("tools/check_palette_fallbacks.py") for command in commands)
