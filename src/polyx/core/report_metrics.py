"""Report-specific metric helpers (moved out of the GUI)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from polyx.core.i18n import _
from polyx.core.quality.assignment import NO_ASSIGNABLE, class_id_reported

_ORDER_CLASSES = ["PET", "PP", "LDPE"]

#: A label keeps at most this many trailing folder components. Beyond it the
#: tail stops being an identity, so the duplicate suffix decides.
_FOLDER_LABEL_PARTS = 3


def _count_per_class(detections) -> Counter:
    """Particles by reported polymer.

    Uses the *reported* class, not plain ``class_name``: under active
    abstention, a particle whose confidence does not support the polymer
    counts under `«no asignable»`. It is still a detected particle — just no
    polymer is attributed to it.
    """
    c: Counter[str] = Counter()
    for d in detections:
        c[class_id_reported(d)] += 1
    return c


def _classes_views(results_planes) -> list[str]:
    """Classes present in the batch, in presentation order.

    Taken from the detections **and** from the Ground Truth: a polymer the
    model never detects would still be a table row, with a zero, which is
    exactly the figure worth looking at.
    """
    views = {class_id_reported(d) for r in results_planes for d in list(r.predictions) + list(r.gt)}
    order = [c for c in _ORDER_CLASSES if c in views]
    rest = sorted(views - set(order) - {NO_ASSIGNABLE})
    return order + rest + ([NO_ASSIGNABLE] if NO_ASSIGNABLE in views else [])


def _folder_name_chain(folder: Path) -> list[str]:
    """Directory names from the anchor down, without the anchor itself.

    Walking ``parent`` until it stops changing never collects ``/``, a drive
    letter or a UNC share: it collects only names a reader can see, so a label
    built from the chain cannot become an accidental absolute path.
    """
    names: list[str] = []
    current = Path(folder)
    while True:
        parent = current.parent
        if parent == current:
            break
        names.append(current.name)
        current = parent
    names.reverse()
    return names


def _folder_labels(paths) -> dict[Path, str]:
    """Unambiguous display label per folder, keyed by its full path.

    The folder itself is the identity, never its trailing name: two folders
    called ``site`` under different parents are different groups. A label
    grows from the trailing component only while it collides, and stops at
    ``_FOLDER_LABEL_PARTS`` so a deep and otherwise identical tail stays
    readable. Every label carries a leading ``…/`` because any path is a
    suffix of something; the anchor is never part of the chain, so a label
    never reads as an absolute machine path.

    Folders that still collide at the cap keep the short tail and receive a
    deterministic `` (2)``, `` (3)`` suffix in sorted full-path order. A final
    pass resolves a suffixed label that matches another folder's base label,
    so one report never shows the same label twice.
    """
    folders = sorted({Path(path) for path in paths}, key=str)
    chains = {folder: _folder_name_chain(folder) for folder in folders}

    labels: dict[Path, str] = {}
    for folder in folders:
        chain = chains[folder]
        if not chain:
            labels[folder] = _("(current folder)")
            continue
        limit = min(len(chain), _FOLDER_LABEL_PARTS)
        depth = 1
        while depth < limit:
            candidate = "/".join(chain[-depth:])
            repeats = sum(1 for other in folders if "/".join(chains[other][-depth:]) == candidate)
            if repeats == 1:
                break
            depth += 1
        labels[folder] = "…/" + "/".join(chain[-depth:])

    repeated: dict[str, list[Path]] = {}
    for folder in folders:
        repeated.setdefault(labels[folder], []).append(folder)
    for label, members in repeated.items():
        for index, folder in enumerate(members[1:], start=2):
            labels[folder] = f"{label} ({index})"

    # A suffixed label can itself match another folder's base label (for
    # instance ``site`` and a sibling literally called ``site (2)``). Walk the
    # folders in sorted order and keep appending the next free suffix until
    # every chosen label is unused; the result is deterministic and no pair of
    # folders can reach the boxplot dictionaries under the same key.
    used: set[str] = set()
    for folder in folders:
        label = labels[folder]
        if label not in used:
            used.add(label)
            continue
        index = 2
        while f"{label} ({index})" in used:
            index += 1
        labels[folder] = f"{label} ({index})"
        used.add(labels[folder])
    return labels
