"""Run the project's local checks from any checkout or worktree.

The project ``.venv`` is installed editable against the main checkout, so
running pytest or ty from a git worktree would otherwise import the wrong
``src/``. This script locates that interpreter, points ``PYTHONPATH`` at the
worktree it is run from, and runs the same gate as CI: the translation audit,
the suite, ruff and the ty engine check.

A worktree's own ``.venv`` is used only when it can import pytest and PySide6.
A partial environment created by ``uv run`` without the GUI extra is skipped in
favour of the main checkout's interpreter, with a warning.

Usage:
    python tools/check.py [--static] [--skip-lock-check] [--parallel[=N]] [pytest args...]

``--static`` runs the translation audit, palette, ruff and ty without the
suite: the review-time gate.

``--skip-lock-check`` omits ``uv lock --check``. Use it only when an outer
workflow already checked the lock before syncing (CI does this to fail before
syncing a stale lock).

``--parallel`` is an explicit opt-in: it runs the tests under pytest-xdist
with ``-n auto``, or ``-n N`` when given as ``--parallel=N``. Omit it and the
suite runs serially, as CI does. Re-run a parallel failure serially before
treating it as real. Every other argument is forwarded to pytest untouched.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _main_worktree() -> Path | None:
    """The first worktree git lists, which is the main checkout."""
    git = shutil.which("git")
    if git is None:
        return None
    result = subprocess.run(
        [git, "-C", str(ROOT), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in result.stdout.splitlines():
        if line.startswith("worktree "):
            return Path(line.removeprefix("worktree "))
    return None


def _can_run_suite(python: Path) -> bool:
    """Whether this interpreter has the suite's runtime dependencies."""
    result = subprocess.run(
        [str(python), "-c", "import pytest, PySide6"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def _select_interpreter(
    candidates: list[Path], usable: Callable[[Path], bool]
) -> tuple[Path | None, list[Path]]:
    """The first usable interpreter, plus the existing ones that were skipped."""
    skipped: list[Path] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        if usable(candidate):
            return candidate, skipped
        skipped.append(candidate)
    return None, skipped


def _python() -> Path:
    """The project interpreter, or ``POLYX_PYTHON`` when injected."""
    override = os.environ.get("POLYX_PYTHON")
    if override:
        python = Path(override).expanduser()
        if not python.is_file() or not _can_run_suite(python):
            raise SystemExit(f"POLYX_PYTHON={python} cannot import pytest and PySide6.")
        return python

    candidates = [
        ROOT / ".venv" / "bin" / "python",
        ROOT / ".venv" / "Scripts" / "python.exe",
    ]
    main = _main_worktree()
    if main is not None and main != ROOT:
        candidates += [
            main / ".venv" / "bin" / "python",
            main / ".venv" / "Scripts" / "python.exe",
        ]

    chosen, skipped = _select_interpreter(candidates, _can_run_suite)
    for candidate in skipped:
        print(
            f"Ignoring {candidate}: cannot import pytest and PySide6. "
            "Run `uv sync --extra gui` in this checkout, or remove its .venv.",
            file=sys.stderr,
        )
    if chosen is not None:
        return chosen
    raise SystemExit(
        "No project interpreter with pytest and PySide6 found: create the dev "
        "env with `uv sync --extra gui`, or set POLYX_PYTHON."
    )


def _run(command: list[str], env: dict[str, str]) -> int:
    print("+ " + " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


#: Files whose edit means the selected environment no longer describes the
#: stack the tree develops against.
DEPENDENCY_FILES = ("pyproject.toml", "uv.lock")


def _environment(python: Path) -> tuple[Path, Path] | None:
    """The chosen interpreter's ``sys.prefix`` and ``site-packages``.

    The gate may have picked an interpreter from another checkout, so both
    paths are asked of that interpreter: ``sys.prefix`` names the environment
    the warning talks about, and ``purelib`` is where its ``.dist-info``
    directories live. Deriving either from the executable path would call a
    system interpreter's ``/usr`` a virtual environment.
    """
    probe = (
        "import json, sys, sysconfig; "
        "print(json.dumps({'prefix': sys.prefix, "
        "'purelib': sysconfig.get_paths()['purelib']}))"
    )
    result = subprocess.run([str(python), "-c", probe], capture_output=True, text=True, check=False)
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        data = json.loads(result.stdout.strip().splitlines()[0])
        prefix = Path(data["prefix"])
        site = Path(data["purelib"])
    except (KeyError, TypeError, ValueError):
        return None
    if not site.is_dir():
        return None
    return prefix, site


def _environment_stamp(site: Path) -> float | None:
    """When the environment last changed, if it left a trace.

    Installing, upgrading or removing a distribution rewrites its ``.dist-info``
    directory and adds an entry to ``site-packages``, so the newest of those
    timestamps is the environment's. Reading filesystem metadata only: this is
    a warning about drift, never a reason to fail.
    """
    stamps = [entry.stat().st_mtime for entry in site.glob("*.dist-info")]
    if not stamps:
        return None
    return max([site.stat().st_mtime, *stamps])


def _dependency_drift(root: Path, python: Path) -> str | None:
    """A warning naming the remediation when the environment predates the pins.

    ``uv lock --check`` proves the lockfile agrees with ``pyproject.toml``; it
    cannot see whether the selected interpreter was synced after either file
    changed, which is how a branch that moves a dependency passes the gate
    against the environment it was about to invalidate.
    """
    environment = _environment(python)
    if environment is None:
        return None
    prefix, site = environment
    stamp = _environment_stamp(site)
    if stamp is None:
        return None
    newer = [
        name
        for name in DEPENDENCY_FILES
        if (root / name).is_file() and (root / name).stat().st_mtime > stamp
    ]
    if not newer:
        return None
    files = " and ".join(newer)
    return (
        f"{files} changed after {prefix} was synced, so the gate may be "
        "checking a stack those files no longer describe. "
        "Run `uv sync --extra gui` to refresh it."
    )


def _split_parallel(argv: list[str]) -> tuple[list[str], list[str]]:
    """Separate the opt-in ``--parallel`` flag from the args pytest receives."""
    forwarded: list[str] = []
    worker_args: list[str] = []
    for argument in argv:
        if argument == "--parallel":
            worker_args = ["-n", "auto"]
        elif argument.startswith("--parallel="):
            worker_args = ["-n", argument.partition("=")[2] or "auto"]
        else:
            forwarded.append(argument)
    return forwarded, worker_args


def _commands(
    python: Path,
    xdist_args: list[str],
    pytest_args: list[str],
    *,
    static: bool = False,
    skip_lock_check: bool = False,
) -> list[list[str]]:
    """The gate's commands, in the order they should fail.

    ``static`` skips the suite: the audit, palette, ruff and ty are the
    checks a review needs, without the multi-minute pytest run.
    ``skip_lock_check`` omits ``uv lock --check`` when an outer workflow
    already checked the lock before syncing.
    """
    commands = [
        # Fast and deterministic: a stale catalog fails before the suite runs.
        [str(python), str(ROOT / "tools" / "check_i18n.py")],
        [str(python), str(ROOT / "tools" / "check_palette_fallbacks.py")],
    ]
    if not static:
        commands.append([str(python), "-m", "pytest", "-q", *xdist_args, *pytest_args])
    commands.extend(
        [
            [str(python), "-m", "ruff", "check", "src", "tests", "tools"],
            [str(python), "-m", "ruff", "format", "--check", "src", "tests", "tools"],
            [str(python), "-m", "ty", "check", "src/polyx/core", "src/polyx/cli"],
        ]
    )
    uv = shutil.which("uv")
    if uv is not None and not skip_lock_check:
        # The interpreter may come from another checkout, so the gate cannot
        # see a dependency edit; checking the lock at least proves it is not
        # stale. CI runs the same check before syncing.
        commands.insert(0, [uv, "lock", "--check"])
    return commands


def main(argv: list[str]) -> int:
    static = "--static" in argv
    if static:
        argv = [argument for argument in argv if argument != "--static"]
    skip_lock_check = "--skip-lock-check" in argv
    if skip_lock_check:
        argv = [argument for argument in argv if argument != "--skip-lock-check"]
    pytest_args, xdist_args = _split_parallel(argv)
    if static and (pytest_args or xdist_args):
        print("--static runs the non-pytest checks; drop the pytest arguments.", file=sys.stderr)
        return 2
    python = _python()
    drift = _dependency_drift(ROOT, python)
    if drift is not None:
        # A warning on purpose: the developer decides, the gate keeps going.
        print(drift, file=sys.stderr)
    env = os.environ.copy()
    source = str(ROOT / "src")
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = source + (os.pathsep + inherited if inherited else "")
    # The suite opens no windows; PySide6 only asks for a platform.
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["VIRTUAL_ENV"] = str(python.parent.parent)

    commands = _commands(
        python, xdist_args, pytest_args, static=static, skip_lock_check=skip_lock_check
    )
    if not skip_lock_check and not any(Path(command[0]).name == "uv" for command in commands):
        print(
            "uv not found: skipping the lockfile check; CI still runs `uv lock --check`.",
            file=sys.stderr,
        )
    for command in commands:
        code = _run(command, env)
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
