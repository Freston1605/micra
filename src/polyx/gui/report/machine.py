"""Machine provenance for the report: equipment table and checkpoint training info.

The hardware reader keeps its heavy imports (``psutil``, ``torch``) lazy
inside the body: the import-laziness gate
(``tests/test_report_deferred_imports.py``) requires that importing the
report package does not pay for them.

The section builders read ``_team`` and ``_training_of`` through this module
at call time, which is what lets the byte-identity fixtures pin the live
equipment table to canonical rows
(``tools/audit/capture_report_fixtures.py`` patches exactly that attribute).
"""

from __future__ import annotations

import json
import platform
import re
from pathlib import Path
from typing import Never

from polyx.core.i18n import _
from polyx.core.provenance import sha256_file


def _team() -> list[tuple]:
    """Machine components, so the report can state where it was run."""

    rows_2 = [
        (_("Operating system"), f"{platform.system()} {platform.release()}"),
        (_("Processor"), platform.processor() or "—"),
    ]
    try:
        import psutil

        rows_2.append((_("RAM"), f"{psutil.virtual_memory().total / 1024**3:.1f} GB"))
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            rows_2 += [
                ("GPU", props.name),
                ("VRAM", f"{props.total_memory / 1024**3:.1f} GB"),
                (_("Compute capability"), f"{props.major}.{props.minor}"),
                (
                    "PyTorch",
                    f"{torch.__version__} ({'ROCm' if getattr(torch.version, 'hip', None) else 'CUDA'} {getattr(torch.version, 'hip', None) or getattr(torch.version, 'cuda', None)})",
                ),
            ]
        else:
            rows_2 += [("GPU", _("not available")), ("PyTorch", torch.__version__)]
    except Exception:  # noqa: BLE001, S110
        pass
    return rows_2


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key in completion record")
        result[key] = value
    return result


def _reject_constant(token: str) -> Never:
    raise ValueError(f"Invalid JSON constant: {token}")


def _training_of(weight: Path, recorded_sha256: str) -> dict[str, str | int] | None:
    """Read training settings from the completion record for these exact bytes."""
    try:
        weight = weight.resolve(strict=True)
        if weight.name != "best.pt" or weight.parent.name != "checkpoints" or not weight.is_file():
            return None
        completion = weight.parent.parent / "completion.json"
        if completion.is_symlink() or not completion.is_file():
            return None
        record = json.loads(
            completion.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, ValueError, RuntimeError):
        return None

    if not isinstance(record, dict) or record.get("status") != "completed":
        return None
    checkpoint = record.get("checkpoint")
    digest = record.get("checkpoint_sha256")
    family = record.get("family")
    protocol = record.get("protocol")
    if (
        not isinstance(checkpoint, str)
        or Path(checkpoint) != weight
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or (recorded_sha256 and digest != recorded_sha256)
        or not isinstance(family, dict)
        or not isinstance(protocol, dict)
    ):
        return None

    name = family.get("name")
    optimizer = protocol.get("optimizer")
    image_size = protocol.get("image_size")
    batch = protocol.get("batch")
    epochs = protocol.get("epochs")
    if (
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(optimizer, str)
        or not optimizer.strip()
        or any(type(value) is not int or value <= 0 for value in (image_size, batch, epochs))
    ):
        return None
    try:
        name.encode("utf-8")
        optimizer.encode("utf-8")
    except UnicodeEncodeError:
        return None
    if sha256_file(weight) != digest:
        return None
    return {
        "family": name,
        "image_size": image_size,
        "batch": batch,
        "epochs": epochs,
        "optimizer": optimizer,
    }
