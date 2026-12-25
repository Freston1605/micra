"""Page 2 — Dataset. Loads data.yaml, validates the structure, preview, auto-split."""

from __future__ import annotations

import random
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
)

from polyx.core.data import DatasetDeclaration, SplitDeclaration, write_declaration
from polyx.core.errors import CodedFailure
from polyx.core.i18n import _, lazy, ngettext
from polyx.core.labels import find_label_file, read_boxes
from polyx.core.paths import IMAGE_EXTS
from polyx.core.quality.dataset_audit import (
    LEVEL_ERROR,
    LEVEL_OK,
    LEVEL_WARN,
    audit_dataset,
)
from polyx.gui import iconos
from polyx.gui import theme as T

from ..state import validate_training_config
from ._base import TrainerPage


def _images_or_empty(declared: SplitDeclaration | None) -> list[Path]:
    """The split's images, or none when it is absent or its list is unreadable."""
    if declared is None:
        return []
    try:
        return list(declared.images())
    except CodedFailure:
        return []


def _split_count(declaration: DatasetDeclaration, name: str) -> int:
    """How many images a declared split holds; an unreadable list previews as 0."""
    return len(_images_or_empty(declaration.split(name)))


class _PreviewTile(QLabel):
    def __init__(self):
        super().__init__()
        self.setFixedSize(220, 150)
        self.setStyleSheet(
            f"background: {T.BG_SOFT}; border: 1px solid {T.RULE}; border-radius: 6px;"
        )
        self.setAlignment(Qt.AlignCenter)
        self.setText(_("(empty)"))


class DatasetPage(TrainerPage):
    """Shows the dataset page: data.yaml loading, split counts, previews and auto-split.

    Loading a YAML writes its path, split counts and class names into
    `state.dataset` and emits `dataset_changed`, which starts the deep audit.
    The validation card keeps one line per check, and the page revalidates the
    cheap parameter row whenever the model, the parameters or the augmentation
    change, so a broken configuration shows up without rescanning the disk on
    every keystroke. Auto-split writes new image lists and a new data.yaml; it
    never moves the source images.
    """

    PAGE_ICON = "dataset"
    PAGE_TITLE = lazy("Dataset")
    PAGE_DESCRIPTION = lazy(
        "Load your data.yaml. We validate the structure, count images and show a preview with boxes. If your dataset is not divided, use Auto-split."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)

        # ── Source ──
        c1, l1 = self.card(_("data.yaml"), "reporte")
        row = QHBoxLayout()
        row.setSpacing(8)
        self.ed_yaml = QLineEdit()
        self.ed_yaml.setPlaceholderText(_("Path to data.yaml…"))
        self.ed_yaml.editingFinished.connect(self._reload_yaml)
        row.addWidget(self.ed_yaml, 1)
        btn = QPushButton("…")
        btn.setFixedWidth(36)
        btn.clicked.connect(self._browse)
        row.addWidget(btn)
        l1.addLayout(row)

        self.lbl_yaml_status = QLabel(_("No data.yaml loaded."))
        self.lbl_yaml_status.setStyleSheet(f"color: {T.INK3}; font-size: 10pt; border: none;")
        l1.addWidget(self.lbl_yaml_status)
        self.body.addWidget(c1)

        # ── Counts ──
        c2, l2 = self.card(_("Counts per split"), "resultados")
        grid = QGridLayout()
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(8)
        self.lbl_train = QLabel(_("Train: —"))
        grid.addWidget(self.lbl_train, 0, 0)
        self.lbl_val = QLabel(_("Val: —"))
        grid.addWidget(self.lbl_val, 0, 1)
        self.lbl_test = QLabel(_("Test: —"))
        grid.addWidget(self.lbl_test, 0, 2)
        self.lbl_classes = QLabel(_("Classes: —"))
        grid.addWidget(self.lbl_classes, 1, 0, 1, 3)
        for w in (self.lbl_train, self.lbl_val, self.lbl_test, self.lbl_classes):
            w.setStyleSheet(f"color: {T.INK2}; font-size: 11pt; border: none;")
        l2.addLayout(grid)
        self.body.addWidget(c2)

        # ── Preview ──
        c3, l3 = self.card(_("Preview (6 random images with boxes)"), "ver")
        prev_grid = QGridLayout()
        prev_grid.setSpacing(10)
        self.tiles: list[_PreviewTile] = []
        for i in range(6):
            t = _PreviewTile()
            self.tiles.append(t)
            prev_grid.addWidget(t, i // 3, i % 3)
        l3.addLayout(prev_grid)
        btn_refresh = QPushButton(_("6 more"))
        btn_refresh.setIcon(iconos.icon("recargar", 15, T.INK2))
        btn_refresh.clicked.connect(self._refresh_preview)
        l3.addWidget(btn_refresh, 0, Qt.AlignLeft)
        self.body.addWidget(c3)

        # ── Auto-split ──
        c4, l4 = self.card(_("Auto-split (if your dataset is not divided)"), "piezas")
        info = QLabel(
            _(
                "Takes a folder with images/ and labels/ and generates train/val/test automatically with a new data.yaml. It does not move files: it uses .txt lists."
            )
        )
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {T.INK3}; font-size: 10pt; border: none;")
        l4.addWidget(info)

        srow = QHBoxLayout()
        srow.setSpacing(8)
        self.ed_split_src = QLineEdit()
        self.ed_split_src.setPlaceholderText(_("Root folder containing images/ and labels/…"))
        srow.addWidget(self.ed_split_src, 1)
        bbtn = QPushButton("…")
        bbtn.setFixedWidth(36)
        bbtn.clicked.connect(self._browse_split_src)
        srow.addWidget(bbtn)
        l4.addLayout(srow)

        prow = QHBoxLayout()
        prow.setSpacing(12)
        prow.addWidget(QLabel(_("Train %:")))
        self.sb_train = QSpinBox()
        self.sb_train.setRange(50, 95)
        self.sb_train.setValue(80)
        prow.addWidget(self.sb_train)
        prow.addWidget(QLabel(_("Val %:")))
        self.sb_val = QSpinBox()
        self.sb_val.setRange(5, 30)
        self.sb_val.setValue(15)
        prow.addWidget(self.sb_val)
        prow.addWidget(QLabel(_("Test %:")))
        self.sb_test = QSpinBox()
        self.sb_test.setRange(0, 25)
        self.sb_test.setValue(5)
        prow.addWidget(self.sb_test)
        prow.addStretch(1)
        btn_split = QPushButton(_("Auto-split + generate data.yaml"))
        btn_split.setIcon(iconos.icon("piezas", 15, T.ON_ACCENT))
        btn_split.setStyleSheet(
            f"background: {T.ACCENT}; color: white; border: none; "
            f"border-radius: 6px; padding: 8px 16px; font-weight: 600;"
        )
        btn_split.setCursor(Qt.PointingHandCursor)
        btn_split.clicked.connect(self._auto_split)
        prow.addWidget(btn_split)
        l4.addLayout(prow)
        self.body.addWidget(c4)

        # ── Dataset validation ──
        c5, l5 = self.card(_("Dataset validation"), "buscar")
        info_val = QLabel(
            _(
                "Checks that the dataset is sound before training. It runs automatically when data.yaml is loaded."
            )
        )
        info_val.setWordWrap(True)
        info_val.setStyleSheet(f"color: {T.INK3}; font-size: 10pt; border: none;")
        l5.addWidget(info_val)

        # Validation labels
        self._val_checks: list[tuple[QLabel, QLabel]] = []
        val_checks_names = [
            _("data.yaml loaded and valid"),
            _("Train split with images"),
            _("Val split with images"),
            _("Labels found (≥ 80 %)"),
            _("Classes defined in YAML"),
            _("Valid training parameters"),
        ]
        val_grid = QGridLayout()
        val_grid.setSpacing(6)
        for i, name in enumerate(val_checks_names):
            icon = QLabel("○")
            icon.setFixedWidth(20)
            icon.setStyleSheet(f"color: {T.INK3}; font-size: 11pt; border: none;")
            lbl = QLabel(name)
            lbl.setStyleSheet(f"color: {T.INK3}; font-size: 10pt; border: none;")
            val_grid.addWidget(icon, i, 0)
            val_grid.addWidget(lbl, i, 1)
            self._val_checks.append((icon, lbl))
        l5.addLayout(val_grid)

        btn_val = QPushButton(_("Validate now"))
        btn_val.setIcon(iconos.icon("buscar", 15, T.INK2))
        btn_val.clicked.connect(self._validate_dataset)
        l5.addWidget(btn_val, 0, Qt.AlignLeft)

        # Deep analysis panel (class distribution, etc.)
        self.lbl_audit_title = QLabel(_("In-depth analysis"))
        self.lbl_audit_title.setStyleSheet(
            f"color: {T.INK2}; font-weight: 600; font-size: 10.5pt; border: none; margin-top: 8px;"
        )
        l5.addWidget(self.lbl_audit_title)
        self.lbl_dist = QLabel("")
        self.lbl_dist.setWordWrap(True)
        self.lbl_dist.setStyleSheet(f"color: {T.INK2}; font-size: 10pt; border: none;")
        l5.addWidget(self.lbl_dist)
        self.audit_list = QListWidget()
        self.audit_list.setMinimumHeight(150)
        self.audit_list.setStyleSheet(
            f"QListWidget {{ border: 1px solid {T.RULE}; border-radius: 6px; "
            f"background: {T.BG_SOFT}; }}"
        )
        self.audit_list.setWordWrap(True)
        l5.addWidget(self.audit_list)
        self.body.addWidget(c5)

        # ── Reactivity (M003/T03) ────────────────────────────────
        # Parameter, model or augmentation changes revalidate the
        # configuration row on the fly (cheap mode: it does not touch the disk). A
        # dataset change (new data.yaml) triggers the full audit.
        self.state.params_changed.connect(self._on_config_changed)
        self.state.aug_changed.connect(self._on_config_changed)
        self.state.model_changed.connect(self._on_config_changed)
        self.state.dataset_changed.connect(self._on_dataset_changed)

    # ──────────────────────────────────────────
    def refresh(self) -> None:
        """Re-read the loaded dataset after a language change rebuilds the page."""
        yaml_path = self.state.dataset.yaml_path
        if yaml_path is not None:
            self.ed_yaml.setText(str(yaml_path))
            self._reload_yaml()

    def _browse(self):
        f, _unused = QFileDialog.getOpenFileName(
            self, _("Select data.yaml"), "", _("YAML (*.yaml *.yml)")
        )
        if f:
            self.ed_yaml.setText(f)
            self._reload_yaml()

    def _browse_split_src(self):
        d = QFileDialog.getExistingDirectory(self, _("Root folder with images/ and labels/"))
        if d:
            self.ed_split_src.setText(d)

    def _reload_yaml(self):
        t = self.ed_yaml.text().strip()
        if not t:
            return
        p = Path(t)
        if not p.exists():
            self.lbl_yaml_status.setText(_("✗ File not found."))
            self.lbl_yaml_status.setStyleSheet(f"color: {T.ERR_TX}; font-size: 10pt; border: none;")
            return
        try:
            declaration = DatasetDeclaration.load(p)
        except CodedFailure as exc:
            self.lbl_yaml_status.setText(
                _("✗ Error parsing YAML: %(error)s") % {"error": exc.display()}
            )
            self.lbl_yaml_status.setStyleSheet(f"color: {T.ERR_TX}; font-size: 10pt; border: none;")
            return

        n_train = _split_count(declaration, "train")
        n_val = _split_count(declaration, "val")
        n_test = _split_count(declaration, "test")
        names = declaration.class_names()

        self.state.dataset.yaml_path = p
        self.state.dataset.train_count = n_train
        self.state.dataset.val_count = n_val
        self.state.dataset.test_count = n_test
        self.state.dataset.class_names = names
        self.state.dataset_changed.emit()

        self.lbl_yaml_status.setText(f"✓ {p}")
        self.lbl_yaml_status.setStyleSheet(f"color: {T.OK_TX}; font-size: 10pt; border: none;")
        self.lbl_train.setText(_("Train: %(count)d") % {"count": n_train})
        self.lbl_val.setText(_("Val: %(count)d") % {"count": n_val})
        self.lbl_test.setText(_("Test: %(count)d") % {"count": n_test})
        self.lbl_classes.setText(
            _("Classes (%(count)d): %(names)s")
            % {
                "count": len(self.state.dataset.class_names),
                "names": ", ".join(self.state.dataset.class_names[:20]),
            }
        )
        self._refresh_preview()

    def _refresh_preview(self):
        yaml_path = self.state.dataset.yaml_path
        if not yaml_path:
            return
        try:
            declaration = DatasetDeclaration.load(yaml_path)
        except CodedFailure:
            return
        declared = declaration.split("train")
        if declared is None or not declared.exists:
            # Show a message in the tiles
            for tile in self.tiles:
                tile.setPixmap(QPixmap())
                tile.setText(_("(the train folder\nwas not found)"))
            return
        imgs = _images_or_empty(declared)[:200]
        if not imgs:
            for tile in self.tiles:
                tile.setPixmap(QPixmap())
                tile.setText(_("(no images\nin train)"))
            return

        random.shuffle(imgs)
        sample = imgs[:6]
        for tile, img_path in zip(self.tiles, sample):  # noqa: B905
            self._draw_preview(tile, img_path)
        for tile in self.tiles[len(sample) :]:
            tile.setPixmap(QPixmap())
            tile.setText(_("(empty)"))

    def _draw_preview(self, tile: _PreviewTile, img_path: Path):
        pm = QPixmap(str(img_path))
        if pm.isNull():
            tile.setText("✗")
            return
        # The codec owns the images/ -> labels/ mapping and the box dialect.
        boxes = []
        label_path = find_label_file(img_path)
        if label_path is not None:
            boxes, _malformed = read_boxes(label_path)
        # draw
        img = pm.toImage()
        painter = QPainter(img)
        painter.setRenderHint(QPainter.Antialiasing)
        names = self.state.dataset.class_names
        for box in boxes:
            name = names[box.class_id] if box.class_id < len(names) else str(box.class_id)
            color = T.class_qcolor(name)
            painter.setPen(QPen(color, max(2, img.width() // 300)))
            x = (box.cx - box.w / 2) * img.width()
            y = (box.cy - box.h / 2) * img.height()
            painter.drawRect(int(x), int(y), int(box.w * img.width()), int(box.h * img.height()))
        painter.end()
        scaled = QPixmap.fromImage(img).scaled(
            tile.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        tile.setPixmap(scaled)

    # ── Validation ────────────────────────────────────────────
    def _set_check(self, idx: int, ok: bool | None, msg: str = ""):
        icon_lbl, text_lbl = self._val_checks[idx]
        if ok is True:
            icon_lbl.setText("✓")
            icon_lbl.setStyleSheet(f"color: {T.OK_TX}; font-size: 11pt; border: none;")
            text_lbl.setStyleSheet(f"color: {T.OK_TX}; font-size: 10pt; border: none;")
        elif ok is False:
            icon_lbl.setText("✗")
            icon_lbl.setStyleSheet(f"color: {T.ERR_TX}; font-size: 11pt; border: none;")
            text_lbl.setStyleSheet(f"color: {T.ERR_TX}; font-size: 10pt; border: none;")
        else:
            icon_lbl.setText("○")
            icon_lbl.setStyleSheet(f"color: {T.INK3}; font-size: 11pt; border: none;")
            text_lbl.setStyleSheet(f"color: {T.INK3}; font-size: 10pt; border: none;")
        if msg:
            text_lbl.setToolTip(msg)

    def _validate_dataset(self):
        """Validates the dataset and updates the validation indicators."""
        # Reset
        for i in range(len(self._val_checks)):
            self._set_check(i, None)

        yaml_path = self.state.dataset.yaml_path
        if not yaml_path or not yaml_path.exists():
            self._set_check(0, False, _("No data.yaml loaded."))
            self._validate_config_fast()
            return
        try:
            declaration = DatasetDeclaration.load(yaml_path)
        except CodedFailure as exc:
            self._set_check(0, False, exc.display())
            self._validate_config_fast()
            return
        self._set_check(0, True)

        n_train = self.state.dataset.train_count
        n_val = self.state.dataset.val_count
        self._set_check(
            1,
            n_train > 0,
            ngettext("%(count)s image in train.", "%(count)s images in train.", n_train)
            % {"count": n_train}
            if n_train
            else _("No images in train."),
        )
        self._set_check(
            2,
            n_val > 0,
            ngettext("%(count)s image in val.", "%(count)s images in val.", n_val)
            % {"count": n_val}
            if n_val
            else _("No images in val."),
        )

        # Check labels for the first 50 train images
        declared = declaration.split("train")
        if declared is not None and declared.exists:
            imgs = _images_or_empty(declared)[:50]
            if imgs:
                with_label = sum(1 for img in imgs if find_label_file(img))
                pct = with_label / len(imgs) * 100
                ok_labels = pct >= 80
                self._set_check(
                    3,
                    ok_labels,
                    _("%(pct).0f %% of images have a label (%(with_label)s/%(reviewed)s reviewed).")
                    % {"pct": pct, "with_label": with_label, "reviewed": len(imgs)},
                )
            else:
                self._set_check(3, None, _("No images were found to review."))
        else:
            self._set_check(3, None, _("Could not access the train split."))

        names = declaration.class_names()
        has_names = bool(names)
        self._set_check(
            4,
            has_names,
            _("Classes: %(names)s") % {"names": ", ".join(str(n) for n in names[:10])}
            if has_names
            else _("The YAML has no 'names' key."),
        )

        # Deep analysis (class distribution, per-class validation, etc.)
        self._run_deep_audit(yaml_path)
        self._validate_config_fast()

    # ── Reactive validation ─────────────────────────────────────
    def _on_config_changed(self):
        """Cheap re-validation when parameters, model or augmentation change.

        Runs on the UI thread but is O(1): it does not touch the disk. The
        full dataset audit runs in ``_on_dataset_changed``.
        """
        self._validate_config_fast()

    def _on_dataset_changed(self):
        """Full re-validation when the dataset changes (new data.yaml)."""
        self._validate_dataset()

    def _validate_config_fast(self):
        """Row 6: model and parameters within range, without auditing the disk."""
        ok, msgs = validate_training_config(self.state, con_dataset=False)
        if ok:
            self._set_check(5, True, _("Model, hyperparameters and augmentation within range."))
        else:
            self._set_check(5, False, "\n".join(msgs))

    def _run_deep_audit(self, yaml_path):
        """Runs the deep audit and dumps the findings into the panel."""
        self.audit_list.clear()
        try:
            audit = audit_dataset(yaml_path)
        except Exception as e:  # noqa: BLE001
            self.lbl_dist.setText("")
            it = QListWidgetItem(_("Could not analyse: %(error)s") % {"error": e})
            it.setForeground(QColor(T.ERR))
            self.audit_list.addItem(it)
            return

        # Compact per-class distribution table (train vs val)
        tr = audit.per_class.get("train", {})
        vl = audit.per_class.get("val", {})
        if audit.class_names:
            parts_2 = []
            for c in audit.class_names:
                t = tr.get(c, 0)
                v = vl.get(c, 0)
                marker = _("  ⚠️ no val") if (t > 0 and v == 0) else ""
                parts_2.append(f"<b>{c}</b>: train {t} / val {v}{marker}")
            self.lbl_dist.setText(
                _("Distribution per class &nbsp; — &nbsp; ") + " &nbsp;•&nbsp; ".join(parts_2)
            )
        else:
            self.lbl_dist.setText("")

        colors = {LEVEL_ERROR: T.ERR, LEVEL_WARN: T.WARN, LEVEL_OK: T.OK}
        icons = {LEVEL_ERROR: "✗", LEVEL_WARN: "⚠", LEVEL_OK: "✓"}
        for f in audit.findings:
            txt = f"{icons.get(f.level, '•')}  {f.title}"
            if f.detail:
                txt += f"\n     {f.detail}"
            it = QListWidgetItem(txt)
            it.setForeground(QColor(colors.get(f.level, T.INK2)))
            self.audit_list.addItem(it)

    # ── Auto-split ────────────────────────────────────────────
    def _auto_split(self):
        src = self.ed_split_src.text().strip()
        if not src:
            QMessageBox.warning(self, _("Auto-split"), _("Select the root folder first."))
            return
        root = Path(src)
        imgs_dir = root / "images"
        if not imgs_dir.exists():
            QMessageBox.warning(
                self,
                _("Auto-split"),
                _("Does not exist: %(path)s. You need images/ and labels/ inside the folder.")
                % {"path": imgs_dir},
            )
            return
        # collect images
        all_imgs: list[Path] = []
        for ext in IMAGE_EXTS:
            all_imgs.extend(imgs_dir.rglob(f"*{ext}"))
        if not all_imgs:
            QMessageBox.warning(self, _("Auto-split"), _("No images were found in images/."))
            return

        tp, vp, sp = self.sb_train.value(), self.sb_val.value(), self.sb_test.value()
        if tp + vp + sp > 100:
            QMessageBox.warning(
                self, _("Auto-split"), _("The percentages add up to more than 100.")
            )
            return

        random.seed(42)
        random.shuffle(all_imgs)
        N = len(all_imgs)
        n_tr = int(N * tp / 100)
        n_vl = int(N * vp / 100)
        train_list = all_imgs[:n_tr]
        val_list = all_imgs[n_tr : n_tr + n_vl]
        test_list = all_imgs[n_tr + n_vl :] if sp > 0 else []

        # Save lists
        for fname, lst in [
            ("train.txt", train_list),
            ("val.txt", val_list),
            ("test.txt", test_list),
        ]:
            if not lst:
                continue
            (root / fname).write_text(
                "\n".join(str(p.relative_to(root)) for p in lst), encoding="utf-8"
            )

        # Read classes.txt if it exists
        cls_path = root / "classes.txt"
        names: list[str] = []
        if cls_path.exists():
            names = [
                line.strip()
                for line in cls_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        yaml_out = root / "data.yaml"
        splits = {"train": root / "train.txt", "val": root / "val.txt"}
        if test_list:
            splits["test"] = root / "test.txt"
        write_declaration(
            DatasetDeclaration.create(yaml_out, root=root, names=names, splits=splits)
        )
        QMessageBox.information(
            self,
            _("Auto-split"),
            _("Ready:\n• Train: %(train)d\n• Val: %(val)d\n• Test: %(test)d\n\nGenerated: %(path)s")
            % {
                "train": len(train_list),
                "val": len(val_list),
                "test": len(test_list),
                "path": yaml_out,
            },
        )
        self.ed_yaml.setText(str(yaml_out))
        self._reload_yaml()
