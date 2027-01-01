"""Runnable pre-flight check for the patched training stack.

Usage::

    python -m polyx.hpc.check_env           # V100 CUDA smoke check
    python -m polyx.hpc.check_env --stack   # portable installed-stack check

Both modes print the installed versions of MICRA, Pillow, torch and
torchvision plus the usable backend, and fail below the security-patched
floors. The default mode also requires CUDA, the V100 architecture and a real
FP16 autocast pass; with no GPU it reports CUDA as unavailable and the AMP
pass as not run, never a cached or synthetic pass. Run that mode on the GPU
node as the first smoke job (ticket #231 verifies it on OCEANO).
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any

from polyx.hpc.environment import EnvironmentReport, probe


def report_environment(report: EnvironmentReport) -> None:
    """Print one line per observation, then the result."""
    for line in report.lines():
        print(line)


def main(
    argv: list[str] | None = None,
    torch_module: Any | None = None,
    versions: Mapping[str, str | None] | None = None,
) -> int:
    """Entry point; ``torch_module`` and ``versions`` are offline test seams."""
    args = list(argv or [])
    require_cuda = True
    if args == ["--stack"]:
        require_cuda = False
    elif args:
        # No other options are needed; fail loudly on a typo rather than
        # silently ignoring an argument someone meant to pass.
        print(f"unknown argument: {args[0]}", file=sys.stderr)
        return 2
    report = probe(torch_module, require_cuda=require_cuda, versions=versions)
    report_environment(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
