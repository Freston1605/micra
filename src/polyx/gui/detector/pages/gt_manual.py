"""Page 3 — `GT manual`.

Full bounding-box annotator with:
- Zoom with the mouse wheel
- Pan with the middle button or Space+drag
- Draw boxes with left-click+drag
- Select by clicking on a box
- Move the selected box (drag)
- Resize with handles on the corners/sides
- Delete with `Supr` / `Del`
- Shortcuts 1..9 to change the active class (also on the selected box)
- Undo / Redo (Ctrl+Z, Ctrl+Y)
- Navigation with left/right arrows (auto-saves)
- Exports YOLO .txt + classes.txt
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QKeySequence,
    QPainter,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QComboBox,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from polyx.core.detect.protocol import size_image
from polyx.core.detect.yolo import Detection
from polyx.core.editing import (
    HANDLE_TOLERANCE_PX,
    BoxEditor,
    EditBox,
    EditMode,
    Handle,
    RejectionReason,
    rejection_message,
)
from polyx.core.i18n import _, lazy, ngettext
from polyx.core.labels import (
    STUDY_CLASSES,
    bbox_from,
    class_name_for,
    classes_dir_for,
    find_label_file,
    label_dir_for,
    label_path_for,
    read_classes,
    read_label_file,
    write_classes,
    write_lines,
)
from polyx.gui import iconos
from polyx.gui import theme as T
from polyx.gui.editing_qt import cursor_for_handle
from polyx.gui.image_pixmap import qpixmap_from_file

from ._base import DetectorPage

HANDLE_SIZE = 8  # px on screen


# ────────────────────────────────────────────────────────────────────
class AnnotCanvas(QGraphicsView):
    """Advanced canvas: zoom, pan, draw/move/resize boxes.

    A thin shell around the shared editing core: it translates events,
    paints, keeps zoom/pan and its signals. The boxes, selection, resize
    handles and the undo/redo history live in
    :class:`polyx.core.editing.BoxEditor`, so the Manual GT page and the
    Labeller cannot drift apart again.
    """

    boxes_changed = Signal()
    selection_changed = Signal(int)  # idx or -1
    status_changed = Signal(str)

    def __init__(self):
        super().__init__()
        self.scene_ = QGraphicsScene(self)
        self.setScene(self.scene_)
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setStyleSheet(f"QGraphicsView {{ border: 1px solid {T.RULE}; background: #1a1d22; }}")
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._pixmap_item = None
        self._image_path: Path | None = None
        self._editor: BoxEditor | None = None
        # The class new boxes get while no image is loaded. Once an image is
        # loaded the editor owns the active class: one owner, not a shadow
        # copy that could drift.
        self._class_before_load = 0
        self.class_names: list[str] = list(STUDY_CLASSES)

        # Interaction state the core does not own: panning and the space key.
        self._space_pressed = False
        self._panning = False
        self._last_pan_pos: QPointF | None = None

    # ── Public API ───────────────────────────────────────────────
    @property
    def editor(self) -> BoxEditor | None:
        """The shared editing core of the loaded image, or ``None``."""
        return self._editor

    @property
    def boxes(self) -> list[EditBox]:
        """The current boxes in image pixels (a copy; edit through the canvas)."""
        return list(self._editor.boxes) if self._editor is not None else []

    @property
    def selection(self) -> int:
        """Index of the selected box, or ``-1``."""
        return self._editor.selection if self._editor is not None else -1

    @property
    def active_class(self) -> int:
        """The class new boxes get; the editor owns it once an image is loaded."""
        if self._editor is not None:
            return self._editor.active_class
        return self._class_before_load

    def set_class_names(self, names: list[str]):
        """Adopts a dataset's class names and keeps the active class valid.

        The list is copied, so a later change to the caller's list does not
        reach the canvas. When the active class falls outside the new list it
        drops to 0, on the editor as well as on the pre-load fallback, because
        that id is what a saved line carries. The scene is repainted so the
        labels change with the names.
        """
        self.class_names = list(names)
        if not 0 <= self.active_class < len(self.class_names):
            self._class_before_load = 0
            if self._editor is not None:
                self._editor.set_active_class(0)
        self._refresh()

    def set_active_class(self, idx: int):
        """Makes ``idx`` the class of new boxes, ignoring an out-of-range index.

        Before an image is loaded the choice is only kept for the editor that
        the load will build. With an image loaded the editor is asked for the
        change, and a selected box is assigned that class as an undoable step.
        """
        if not 0 <= idx < len(self.class_names):
            return
        if self._editor is None:
            self._class_before_load = idx
            return
        self._editor.set_active_class(idx)
        # if a box is selected, change its class (the core records the undo)
        if self._editor.assign_class(idx):
            self._refresh()
            self.boxes_changed.emit()

    def load_image(self, path: Path, existing: list[Detection]):
        """Shows ``path`` and opens an editor over the ``existing`` boxes.

        The current class choice is carried into the new editor. An image that
        cannot be decoded clears the scene, drops the editor and says so on
        ``status_changed``, so no gesture can then be applied to a stale frame.
        A decoded image becomes the scene rect, the view is fitted to it, and
        every detection is drawn as an editable box.
        """
        self._image_path = path
        # The class choice survives the load; it is the one the next editor gets.
        self._class_before_load = self.active_class
        pm = qpixmap_from_file(path)
        if pm.isNull():
            self.scene_.clear()
            self._pixmap_item = None
            self._editor = None
            self.status_changed.emit(_("Could not open the image."))
            return
        self.scene_.clear()
        self._pixmap_item = self.scene_.addPixmap(pm)
        self.setSceneRect(QRectF(0, 0, pm.width(), pm.height()))
        self._editor = BoxEditor(
            pm.width(),
            pm.height(),
            [EditBox.from_detection(d) for d in existing],
            active_class=self.active_class,
        )
        # Initial fit
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        self._refresh()
        self.boxes_changed.emit()

    def detections(self) -> list[Detection]:
        """Returns the boxes as detections, labelled with this canvas's class names.

        The class table handed to the conversion is built from ``class_names``
        by index, so a box whose id has no name keeps the codec's own fallback
        instead of borrowing a neighbour's label. Without an editor there is
        nothing to convert and the list is empty.
        """
        if self._editor is None:
            return []
        return self._editor.detections(dict(enumerate(self.class_names)))

    def clear_boxes(self):
        """Removes every box of the loaded image as one undoable step.

        Nothing is emitted when there is no editor or the editor had nothing to
        clear, so the page's box counter is not refreshed for a no-op.
        """
        if self._editor is None or not self._editor.clear():
            return
        self._refresh()
        self.boxes_changed.emit()

    def delete_selected(self):
        """Deletes the selected box and reports that nothing is selected now.

        The editor records the deletion for undo. ``selection_changed`` fires
        with ``-1`` after the repaint, so the page drops the handles and the
        selection it was showing for the box that no longer exists.
        """
        if self._editor is None or not self._editor.delete_selected():
            return
        self._refresh()
        self.boxes_changed.emit()
        self.selection_changed.emit(-1)

    def undo(self):
        """Steps the editing history back one entry and repaints the boxes.

        The history lives in the editor, so an image without an editor, or one
        already at the start of its history, leaves the canvas untouched and
        emits nothing.
        """
        if self._editor is None or not self._editor.undo():
            return
        self._refresh()
        self.boxes_changed.emit()

    def redo(self):
        """Reapplies the next entry of the editing history and repaints.

        Like :meth:`undo`, it emits nothing when there is no editor or nothing
        left to redo, so the page never sees a change that did not happen.
        """
        if self._editor is None or not self._editor.redo():
            return
        self._refresh()
        self.boxes_changed.emit()

    def zoom_fit(self):
        """Scales the view so the whole image fits, keeping its aspect ratio.

        Nothing happens while no image is loaded, since the scene then holds no
        pixmap to fit.
        """
        if self._pixmap_item is not None:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def zoom_100(self):
        """Returns the view to one image pixel per screen pixel."""
        self.resetTransform()

    # ── internal helpers ───────────────────────────────────────────
    def _handle_tolerance(self) -> float:
        """The handle hit target, as a distance in image pixels."""
        return HANDLE_TOLERANCE_PX / max(self.transform().m11(), 0.0001)

    def _refresh(self):
        """Redraws all the boxes + handles + labels (without touching the image)."""
        # Remove all items except the pixmap
        for it in list(self.scene_.items()):
            if it is self._pixmap_item:
                continue
            self.scene_.removeItem(it)
        if self._editor is None:
            return

        selected = self._editor.selection
        names = dict(enumerate(self.class_names))
        for i, b in enumerate(self._editor.boxes):
            color = T.class_qcolor_at(self.class_names, b.class_id)
            sel = i == selected
            pen = QPen(color, 3 if sel else 2)
            if sel:
                pen.setStyle(Qt.SolidLine)
            rect = QGraphicsRectItem(QRectF(b.x1, b.y1, b.width, b.height))
            rect.setPen(pen)
            fill = QColor(color)
            fill.setAlpha(45 if sel else 0)
            rect.setBrush(QBrush(fill))
            self.scene_.addItem(rect)

            # Label: the codec's one class-name lookup.
            name = class_name_for(b.class_id, names)
            label_bg = QGraphicsRectItem(QRectF(b.x1, b.y1 - 18, len(name) * 9 + 12, 18))
            label_bg.setPen(QPen(color, 1))
            label_bg.setBrush(QBrush(color))
            self.scene_.addItem(label_bg)
            txt = QGraphicsSimpleTextItem(name)
            txt.setBrush(QBrush(QColor(T.ON_ACCENT)))
            f = QFont(T.APP_FONT_FAMILY, 9, QFont.Bold)
            txt.setFont(f)
            txt.setPos(b.x1 + 4, b.y1 - 17)
            self.scene_.addItem(txt)

            if sel:
                # 8-point handles, positioned by the core; the painted side
                # stays the shell's HANDLE_SIZE, the grab distance is the
                # core's HANDLE_TOLERANCE_PX.
                hs = HANDLE_SIZE / max(self.transform().m11(), 0.0001)
                for hx, hy in self._editor.handle_points(b):
                    h = QGraphicsRectItem(QRectF(hx - hs / 2, hy - hs / 2, hs, hs))
                    h.setPen(QPen(QColor(T.ON_ACCENT), 1.2))
                    h.setBrush(QBrush(color))
                    h.setZValue(10)
                    self.scene_.addItem(h)

    def _set_cursor_for_handle(self, handle: Handle):
        self.setCursor(cursor_for_handle(handle))

    def _report_rejection(self, side_px: float):
        """Announce a refused gesture, unless it was an accidental click."""
        message = rejection_message(side_px)
        if message is not None:
            self.status_changed.emit(message)

    # ── events ────────────────────────────────────────────────────
    def wheelEvent(self, ev):
        """Zooms in or out one fixed step around the cursor.

        The transformation anchor is under the mouse, so the image point the
        user is pointing at stays where it is. The zoom stops at 0.05× and 40×
        so the pixmap is never drawn at a useless scale, and the wheel is
        ignored while no image is loaded.
        """
        if self._pixmap_item is None:
            return
        delta = ev.angleDelta().y()
        factor = 1.20 if delta > 0 else 1 / 1.20
        # bounds
        cur = self.transform().m11()
        if (factor > 1 and cur < 40) or (factor < 1 and cur > 0.05):
            self.scale(factor, factor)
            self._refresh()

    def keyPressEvent(self, ev):
        """Handles the annotation keys the page advertises.

        Space arms the pan gesture and swaps the cursor, Delete and Backspace
        delete the selection, Escape clears it, ``1`` to ``9`` pick the active
        class, the platform undo and redo sequences reach the history, and
        ``F`` fits the image. Any other key goes to the base class, which keeps
        focus traversal and the page's own shortcuts working.
        """
        k = ev.key()
        if k == Qt.Key_Space:
            self._space_pressed = True
            self.setCursor(Qt.OpenHandCursor)
        elif k in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete_selected()
        elif k == Qt.Key_Escape:
            if self._editor is not None:
                self._editor.select(-1)
            self._refresh()
            self.selection_changed.emit(-1)
        elif Qt.Key_1 <= k <= Qt.Key_9:
            idx = k - Qt.Key_1
            self.set_active_class(idx)
        elif ev.matches(QKeySequence.Undo):
            self.undo()
        elif ev.matches(QKeySequence.Redo):
            self.redo()
        elif k == Qt.Key_F:
            self.zoom_fit()
        else:
            super().keyPressEvent(ev)
            return
        ev.accept()

    def keyReleaseEvent(self, ev):
        """Leaves pan mode when Space is released.

        The cursor returns to the drawing cross, so the next press draws a box
        instead of starting a pan.
        """
        if ev.key() == Qt.Key_Space:
            self._space_pressed = False
            self.setCursor(Qt.CrossCursor)
        super().keyReleaseEvent(ev)

    def mousePressEvent(self, ev):
        """Starts whichever gesture the press implies: pan, resize, move or draw.

        The middle button, or the left button while Space is held, pans. A left
        press over a handle of the selected box starts a resize and takes that
        handle's cursor; over a box it starts a move and selects it. Anywhere
        else it clears the selection and starts a draw, so the empty press does
        not leave the previous box highlighted while a new one is being
        dragged. A right press assigns the active class to the box under the
        cursor and selects it.
        """
        if self._editor is None:
            super().mousePressEvent(ev)
            return
        scene_pos = self.mapToScene(ev.position().toPoint())

        # Pan: middle wheel or space+left
        if ev.button() == Qt.MiddleButton or (self._space_pressed and ev.button() == Qt.LeftButton):
            self._panning = True
            self._last_pan_pos = ev.position()
            self.setCursor(Qt.ClosedHandCursor)
            ev.accept()
            return

        if ev.button() == Qt.LeftButton:
            # Am I over a handle of the selected box?
            handle = self._editor.handle_at(scene_pos.x(), scene_pos.y(), self._handle_tolerance())
            if handle is not Handle.NONE and self._editor.begin_resize(
                handle, scene_pos.x(), scene_pos.y()
            ):
                self._set_cursor_for_handle(handle)
                ev.accept()
                return

            # Am I over a box?
            if self._editor.begin_move(scene_pos.x(), scene_pos.y()):
                self.setCursor(Qt.ClosedHandCursor)
                self._refresh()
                self.selection_changed.emit(self._editor.selection)
                ev.accept()
                return

            # Otherwise, draw a new one. The empty press clears the selection,
            # as the Labeller does and as this canvas did before the shared
            # core: the zero-size draw that starts here is refused, and the
            # refusal must not bring the old selection back with it.
            self._editor.select(-1)
            self._editor.begin_draw(scene_pos.x(), scene_pos.y())
            self._refresh()
            ev.accept()
            return

        if ev.button() == Qt.RightButton:
            # assign the active class to the box under the cursor
            index = self._editor.box_at(scene_pos.x(), scene_pos.y())
            if index >= 0:
                changed = self._editor.assign_class(self.active_class, index)
                self._editor.select(index)
                self._refresh()
                if changed:
                    self.boxes_changed.emit()
                self.selection_changed.emit(index)
            ev.accept()
            return

        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        """Continues the gesture in progress, or updates the cursor for the hover.

        Panning moves the scroll bars by the pointer delta. A draw updates the
        provisional box and reports its size on ``status_changed``; a move or a
        resize pushes the new geometry into the editor. With no button pressed
        the cursor announces what a click would do: a resize cursor over a
        handle, the open hand over a box or while Space is held, the cross
        otherwise.
        """
        if self._editor is None:
            super().mouseMoveEvent(ev)
            return
        scene_pos = self.mapToScene(ev.position().toPoint())

        if self._panning and self._last_pan_pos is not None:
            delta = ev.position() - self._last_pan_pos
            self._last_pan_pos = ev.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(delta.y()))
            ev.accept()
            return

        mode = self._editor.mode
        if mode is EditMode.DRAW:
            self._editor.update_draw(scene_pos.x(), scene_pos.y())
            self._refresh()
            box = self._editor.selected_box
            if box is not None:
                self.status_changed.emit(
                    _("Drawing: %(width).0f×%(height).0f px")
                    % {"width": abs(box.width), "height": abs(box.height)}
                )
            ev.accept()
            return

        if mode is EditMode.MOVE:
            self._editor.update_move(scene_pos.x(), scene_pos.y())
            self._refresh()
            ev.accept()
            return

        if mode is EditMode.RESIZE:
            self._editor.update_resize(scene_pos.x(), scene_pos.y())
            self._refresh()
            ev.accept()
            return

        # No button: update the cursor according to hover
        handle = self._editor.handle_at(scene_pos.x(), scene_pos.y(), self._handle_tolerance())
        if handle is not Handle.NONE:
            self._set_cursor_for_handle(handle)
            ev.accept()
            return
        # Hover over a box: hand cursor
        if self._editor.box_at(scene_pos.x(), scene_pos.y()) >= 0 or self._space_pressed:
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.CrossCursor)

        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        """Closes the gesture and keeps only what the editor accepted.

        A draw the editor refuses as too small is explained through
        ``_report_rejection``, which stays silent when the press was merely a
        click. A finished draw announces the new selection; a move or a resize
        only repaints. The pan state and the cursor are reset either way, so a
        released gesture never leaves the canvas in pan mode.
        """
        if self._editor is not None:
            mode = self._editor.mode
            result = None
            if mode is EditMode.DRAW:
                result = self._editor.finish_draw()
            elif mode is EditMode.MOVE:
                result = self._editor.finish_move()
            elif mode is EditMode.RESIZE:
                result = self._editor.finish_resize()
            if result is not None:
                self._refresh()
                self.boxes_changed.emit()
                if mode is EditMode.DRAW:
                    self.selection_changed.emit(self._editor.selection)
                if result.reason is RejectionReason.TOO_SMALL:
                    self._report_rejection(result.side_px)

        self._panning = False
        self._last_pan_pos = None
        self.setCursor(Qt.CrossCursor)
        super().mouseReleaseEvent(ev)


# ────────────────────────────────────────────────────────────────────
class GTManualPage(DetectorPage):
    """Step 3 page: draws the ground truth boxes of one image at a time.

    The image list marks the images that already have a label file, and picking
    another image autosaves the boxes drawn on the one being left — an image
    with no boxes is skipped rather than written empty. Class names come from
    the dataset's own ``classes.txt``, or the study classes when it is absent,
    so a second dataset never inherits the first one's labels. Saving writes YOLO ``.txt`` lines and creates
    ``classes.txt`` only when it is absent, because overwriting it would
    relabel a dataset that annotates other classes. The image being annotated
    is kept in the state, so a language change can rebuild the page on it.
    """

    STEP_N = 3
    STEP_TITLE = lazy("Manual GT")
    STEP_DESCRIPTION = lazy(
        "Full Ground Truth annotator. Left click to draw, click a box to select it, drag the handles to resize, Space or middle button to pan, wheel to zoom. Keys 1..9: active class · Del: delete · Ctrl+Z/Y: undo/redo · ←/→: previous/next image (autosaves)."
    )

    def __init__(self, state, parent=None):
        super().__init__(state, parent)

        # ── Main card ──
        c1, l1 = self.card(_("Annotation"), "editar")

        # Top bar: name + active class + zoom
        top = QHBoxLayout()
        top.setSpacing(8)
        self.lbl_image_name = QLabel(_("(no image selected)"))
        self.lbl_image_name.setStyleSheet(
            f"color: {T.INK2}; font-weight: 600; font-size: 11pt; border: none;"
        )
        top.addWidget(self.lbl_image_name, 1)

        top.addWidget(QLabel(_("Class:")))
        self.combo_class = QComboBox()
        self.combo_class.addItems(STUDY_CLASSES)
        self.combo_class.currentIndexChanged.connect(self._on_class_combo)
        self.combo_class.setMinimumWidth(120)
        top.addWidget(self.combo_class)

        btn_fit = QPushButton(_("Fit (F)"))
        btn_fit.clicked.connect(lambda: self.canvas.zoom_fit())  # noqa: PLW0108
        top.addWidget(btn_fit)
        btn_100 = QPushButton("100 %")
        btn_100.clicked.connect(lambda: self.canvas.zoom_100())  # noqa: PLW0108
        top.addWidget(btn_100)
        l1.addLayout(top)

        # Body: image list + canvas
        body = QHBoxLayout()
        body.setSpacing(12)

        # Image list (compact)
        left_col = QVBoxLayout()
        left_col.setSpacing(6)
        lbl_files = QLabel(_("Images"))
        lbl_files.setStyleSheet(f"color: {T.INK2}; font-weight: 600; border: none;")
        left_col.addWidget(lbl_files)
        self.list = QListWidget()
        self.list.setMinimumWidth(260)
        self.list.setMaximumWidth(320)
        self.list.itemSelectionChanged.connect(self._on_list_change)
        left_col.addWidget(self.list, 1)
        body.addLayout(left_col)

        # Canvas
        right_col = QVBoxLayout()
        right_col.setSpacing(6)
        self.canvas = AnnotCanvas()
        self.canvas.set_class_names(STUDY_CLASSES)
        self.canvas.setMinimumSize(QSize(560, 420))
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_col.addWidget(self.canvas, 1)

        # Canvas mini-status
        self.lbl_canvas_status = QLabel(_("Ready. Click and drag to draw."))
        self.lbl_canvas_status.setStyleSheet(f"color: {T.INK3}; font-size: 9.5pt; border: none;")
        right_col.addWidget(self.lbl_canvas_status)

        body.addLayout(right_col, 1)
        l1.addLayout(body)

        # Bottom button row
        btns = QHBoxLayout()
        btns.setSpacing(8)
        b_save = QPushButton(_("Save ground truth (.txt YOLO)"))
        b_save.setIcon(iconos.icon("guardar", 15, T.ON_ACCENT))
        b_save.setStyleSheet(
            f"background: {T.ACCENT}; color: {T.ON_ACCENT}; border: none; "
            f"border-radius: 6px; padding: 8px 16px; font-weight: 600;"
        )
        b_save.setCursor(Qt.PointingHandCursor)
        b_save.clicked.connect(self._save_current)
        btns.addWidget(b_save)

        b_prev = QPushButton(_("←  Previous"))
        b_prev.clicked.connect(self._go_prev)
        btns.addWidget(b_prev)
        b_next = QPushButton(_("Next  →"))
        b_next.clicked.connect(self._go_next)
        btns.addWidget(b_next)

        b_undo = QPushButton(_("Undo"))
        b_undo.setIcon(iconos.icon("deshacer", 15, T.INK2))
        b_undo.clicked.connect(lambda: self.canvas.undo())  # noqa: PLW0108
        btns.addWidget(b_undo)
        b_redo = QPushButton(_("Redo"))
        b_redo.setIcon(iconos.icon("rehacer", 15, T.INK2))
        b_redo.clicked.connect(lambda: self.canvas.redo())  # noqa: PLW0108
        btns.addWidget(b_redo)

        b_del = QPushButton(_("Delete selection"))
        b_del.setIcon(iconos.icon("papelera", 15, T.INK2))
        b_del.clicked.connect(lambda: self.canvas.delete_selected())  # noqa: PLW0108
        btns.addWidget(b_del)
        b_clear = QPushButton(_("Clear all"))
        b_clear.clicked.connect(self._clear_with_confirm)
        btns.addWidget(b_clear)
        btns.addStretch(1)

        self.lbl_count = QLabel(_("0 boxes"))
        self.lbl_count.setStyleSheet(f"color: {T.INK3}; border: none;")
        btns.addWidget(self.lbl_count)
        l1.addLayout(btns)

        self.body.addWidget(c1)

        # Global keyboard shortcuts for arrow navigation
        prev_shortcut = QShortcut(QKeySequence(Qt.Key_Left), self)
        prev_shortcut.activated.connect(self._go_prev)
        next_shortcut = QShortcut(QKeySequence(Qt.Key_Right), self)
        next_shortcut.activated.connect(self._go_next)

        # Subscriptions
        self.state.images_changed.connect(self._refresh_list)
        self.canvas.boxes_changed.connect(self._on_boxes_changed)
        self.canvas.status_changed.connect(self.lbl_canvas_status.setText)
        self._refresh_list()

    # ── Image list ──────────────────────────────────────────
    def _refresh_list(self):
        # Preserve the selection if it exists. The language change rebuilds
        # this page, so the image the user was annotating lives in the state.
        wanted = self.state.gt_image
        prev = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        for p in self.state.images:
            it = QListWidgetItem(p.name)
            it.setData(Qt.UserRole, str(p))
            gt = find_label_file(p, self.state.gt_folder)
            if gt:
                it.setForeground(QColor(T.OK))
                it.setText(f"✓ {p.name}")
            self.list.addItem(it)
        self.list.blockSignals(False)
        if wanted is not None:
            for row in range(self.list.count()):
                if Path(self.list.item(row).data(Qt.UserRole)) == wanted:
                    prev = row
                    break
        if 0 <= prev < self.list.count():
            self.list.setCurrentRow(prev)
        elif self.list.count() > 0:
            self.list.setCurrentRow(0)

    def _go_prev(self):
        if self.list.count() == 0:
            return
        r = max(0, self.list.currentRow() - 1)
        self.list.setCurrentRow(r)
        self.canvas.setFocus()

    def _go_next(self):
        if self.list.count() == 0:
            return
        r = min(self.list.count() - 1, self.list.currentRow() + 1)
        self.list.setCurrentRow(r)
        self.canvas.setFocus()

    def _on_class_combo(self, idx: int):
        self.canvas.set_active_class(idx)
        self.canvas.setFocus()

    def _on_list_change(self):
        # Auto-save the previous image if it has boxes
        # (we do it before loading the new one)
        if hasattr(self, "_current_path") and self._current_path is not None:
            self._auto_save(self._current_path, silent=True)

        it = self.list.currentItem()
        if not it:
            return
        path = Path(it.data(Qt.UserRole))
        self._current_path = path
        self.state.gt_image = path
        self.lbl_image_name.setText(path.name)
        existing: list[Detection] = []
        gt_txt = find_label_file(path, self.state.gt_folder)
        # Where a save would go: that folder's classes.txt governs a fresh
        # dataset, so opening it after another never inherits its names.
        names = read_classes(classes_dir_for(label_dir_for(path, self.state.gt_folder)))
        if gt_txt:
            # The dataset root owns the class names: a split layout keeps one
            # classes.txt next to images/ and labels/, so every split agrees.
            names = read_classes(classes_dir_for(gt_txt.parent))
            # Same dimensions the detector uses: header-only and EXIF-aware,
            # so the frame matches the one the boxes were annotated on.
            wh = size_image(path)
            if wh:
                existing, _malformed = read_label_file(
                    gt_txt,
                    wh[0],
                    wh[1],
                    dict(enumerate(names)),
                )
        self._set_class_names(names)
        self.canvas.load_image(path, existing)
        self._on_boxes_changed()
        self.canvas.setFocus()

    def _set_class_names(self, names: list[str]) -> None:
        """Keep the canvas and the class picker on the dataset's class names."""
        if not names:
            return
        combo_names = [self.combo_class.itemText(i) for i in range(self.combo_class.count())]
        if self.canvas.class_names == names and combo_names == names:
            return
        self.canvas.set_class_names(names)
        self.combo_class.blockSignals(True)
        self.combo_class.clear()
        self.combo_class.addItems(names)
        self.combo_class.setCurrentIndex(self.canvas.active_class)
        self.combo_class.blockSignals(False)

    def _on_boxes_changed(self):
        n = len(self.canvas.boxes)
        self.lbl_count.setText(ngettext("%(count)d box", "%(count)d boxes", n) % {"count": n})

    def _clear_with_confirm(self):
        if not self.canvas.boxes:
            return
        count = len(self.canvas.boxes)
        message = ngettext(
            "Delete the %(count)d box on this image?",
            "Delete the %(count)d boxes on this image?",
            count,
        ) % {"count": count}
        message += "\n" + _("(You can undo with Ctrl+Z)")
        r = QMessageBox.question(
            self,
            _("Clear all"),
            message,
            QMessageBox.Yes | QMessageBox.No,
        )
        if r == QMessageBox.Yes:
            self.canvas.clear_boxes()

    # ── Saving ────────────────────────────────────────────────
    def _save_to_txt(self, img_path: Path, dets: list[Detection]):
        wh = size_image(img_path)
        if not wh or wh[0] <= 0 or wh[1] <= 0:
            raise ValueError(_("Could not read the size of %(name)s") % {"name": img_path.name})
        W, H = wh
        out_path = write_lines(
            label_path_for(img_path, self.state.gt_folder),
            [bbox_from(d, W, H) for d in dets],
        )

        # classes.txt next to the labels — but only when there is none yet:
        # overwriting would corrupt a dataset that annotates other classes.
        # ``classes_dir_for`` puts it once at the dataset root for a split
        # layout, so labels/train and labels/val share one list.
        cls_dir = classes_dir_for(out_path.parent)
        if not (cls_dir / "classes.txt").exists():
            write_classes(cls_dir, self.canvas.class_names)
        return out_path

    def _auto_save(self, path: Path, silent: bool = False):
        dets = self.canvas.detections()
        if not dets:
            return
        try:
            self._save_to_txt(path, dets)
            if not silent:
                self.lbl_canvas_status.setText(_("Autosaved."))
        except Exception as e:  # noqa: BLE001
            if not silent:
                QMessageBox.warning(self, _("Error while saving"), str(e))

    def _save_current(self):
        it = self.list.currentItem()
        if not it:
            QMessageBox.information(self, _("Manual GT"), _("Select an image first."))
            return
        path = Path(it.data(Qt.UserRole))
        dets = self.canvas.detections()
        if not dets:
            # Saving zero boxes is a datum, not an error. It used to be rejected and the
            # previous .txt survived intact: deleting all the misplaced boxes
            # from a plate had no effect, and the report kept showing
            # the old annotation as if nothing had happened. Also, the detector only counts the
            # false positives of an empty plate if its .txt exists.
            r = QMessageBox.question(
                self,
                _("Manual GT"),
                _(
                    "No boxes have been drawn. Save this image as reviewed with zero particles? Any previous annotation will be overwritten."
                ),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if r != QMessageBox.Yes:
                return
        out_path = self._save_to_txt(path, dets)
        # The report does not re-read the .txt files: it uses the GT loaded during the run.
        # Without this warning, relabeling and regenerating the report seems to do nothing.
        warning_2 = ""
        if any(self.state.results.values()):
            warning_2 = _(
                "   ⚠ Run the detection again: the report uses the ground truth read during the last run."
            )
        self.lbl_canvas_status.setText(
            _("✓ Saved to: %(path)s%(warning)s") % {"path": out_path, "warning": warning_2}
        )
        self._refresh_list()
