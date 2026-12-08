"""Clip list panel: import buttons, drag-reorderable clip rows, and drop targets."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QPainter,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.models.clip_item import ClipItem
from app.ui import styles

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".mov", ".webm", ".avi"})
THUMB_SIZE = QSize(76, 43)
_ID_ROLE = Qt.ItemDataRole.UserRole + 1
_FILE_FILTER = "Video clips (*.mp4 *.mkv *.mov *.webm *.avi);;All files (*)"


def is_supported_media(path: Path | str) -> bool:
    """Return True if the path has a supported video extension (case-insensitive)."""
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def scan_media_paths(paths: Iterable[Path | str]) -> list[Path]:
    """Expand files/folders into a deduplicated list of supported video files.

    Folders are scanned recursively (sorted for deterministic order); files with
    unsupported extensions are ignored. Input order is preserved otherwise.
    """
    result: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            result.append(p)

    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            try:
                children = sorted(
                    (c for c in p.rglob("*") if c.is_file()),
                    key=lambda c: str(c).lower(),
                )
            except OSError:
                continue
            for child in children:
                if is_supported_media(child):
                    _add(child)
        elif p.is_file() and is_supported_media(p):
            _add(p)
    return result


def format_mmss(seconds: float) -> str:
    """Format seconds as mm:ss (minutes may exceed 59)."""
    total = max(0, int(round(float(seconds or 0.0))))
    return f"{total // 60:02d}:{total % 60:02d}"


def clip_trim_duration(clip: ClipItem) -> float:
    """Return the trimmed duration, or the full duration when no trim is set."""
    if clip.trim_end > clip.trim_start:
        return clip.trim_end - clip.trim_start
    return clip.duration


def clip_top_score(clip: ClipItem) -> float | None:
    """Return the active score or maximum candidate score, or None if unavailable."""
    if getattr(clip, "active_score", None) is not None:
        return float(clip.active_score)
    if not clip.candidates:
        return None
    return max(c.score for c in clip.candidates)


_PLACEHOLDER: QPixmap | None = None


def _placeholder_pixmap() -> QPixmap:
    global _PLACEHOLDER
    if _PLACEHOLDER is None:
        pm = QPixmap(THUMB_SIZE)
        pm.fill(QColor(styles.BORDER))
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(styles.MUTED))
        font = QFont("Segoe UI", 16)
        painter.setFont(font)
        painter.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, "\u25B6")
        painter.end()
        _PLACEHOLDER = pm
    return _PLACEHOLDER


def _load_thumbnail(path: Path | None) -> QPixmap:
    if path is not None and Path(path).is_file():
        pm = QPixmap(str(path))
        if not pm.isNull():
            return pm.scaled(
                THUMB_SIZE,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            ).copy(0, 0, THUMB_SIZE.width(), THUMB_SIZE.height())
    return _placeholder_pixmap()


class ClipRowWidget(QWidget):
    """Visual row for one clip: thumbnail, name, durations, status, score, reason, keep."""

    keep_toggled = Signal(str, bool)

    def __init__(
        self,
        clip: ClipItem,
        parent: QWidget | None = None,
        *,
        multi_segment: bool = False,
    ) -> None:
        super().__init__(parent)
        self.clip_id = clip.id
        self._raw_reason = ""
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("background: transparent;")

        self.thumb_label = QLabel()
        self.thumb_label.setFixedSize(THUMB_SIZE)
        self.thumb_label.setScaledContents(True)

        self.segment_label = QLabel()
        self.segment_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.segment_label.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.segment_label.setVisible(False)

        self.name_label = QLabel()
        self.name_label.setStyleSheet(f"color: {styles.TEXT}; font-weight: 600;")
        self.name_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.name_label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.duration_label = QLabel()
        self.duration_label.setStyleSheet(f"color: {styles.MUTED}; font-size: 8.5pt;")

        self.status_label = QLabel()
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.score_label = QLabel()
        self.score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.reason_label = QLabel()
        self.reason_label.setStyleSheet(f"color: {styles.MUTED}; font-size: 8pt;")
        self.reason_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.reason_label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.reason_label.setVisible(False)

        self.keep_checkbox = QCheckBox("")
        self.keep_checkbox.setToolTip("Keep in montage")
        self.keep_checkbox.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.keep_checkbox.toggled.connect(self._on_keep_toggled)

        name_row = QHBoxLayout()
        name_row.setContentsMargins(0, 0, 0, 0)
        name_row.setSpacing(4)
        name_row.addWidget(self.segment_label)
        name_row.addWidget(self.name_label, 1)

        badges_row = QHBoxLayout()
        badges_row.setContentsMargins(0, 0, 0, 0)
        badges_row.setSpacing(4)
        badges_row.addWidget(self.status_label)
        badges_row.addWidget(self.score_label)
        badges_row.addStretch(1)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)
        text_col.addLayout(name_row)
        text_col.addWidget(self.duration_label)
        text_col.addLayout(badges_row)
        text_col.addWidget(self.reason_label)

        self.content = QWidget()
        self.content.setStyleSheet("background: transparent;")
        self.content.setMinimumWidth(0)
        content_layout = QHBoxLayout(self.content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(6)
        content_layout.addWidget(self.thumb_label)
        content_layout.addLayout(text_col, 1)

        self._opacity = QGraphicsOpacityEffect(self.content)
        self._opacity.setOpacity(1.0)
        self.content.setGraphicsEffect(self._opacity)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 6, 4)
        layout.setSpacing(4)
        layout.addWidget(self.content, 1)
        layout.addWidget(self.keep_checkbox)

        self._thumb_path: Path | None = object()  # type: ignore[assignment]
        self.update_clip(clip, multi_segment=multi_segment)

    def update_clip(self, clip: ClipItem, *, multi_segment: bool = False) -> None:
        """Refresh all visible fields from the given clip."""
        self.clip_id = clip.id
        if clip.thumbnail_path != self._thumb_path:
            self._thumb_path = clip.thumbnail_path
            self.thumb_label.setPixmap(_load_thumbnail(clip.thumbnail_path))

        seg_idx = int(getattr(clip, "segment_index", 1) or 1)
        if seg_idx > 1 or multi_segment:
            self.segment_label.setText(f"#{seg_idx}")
            self.segment_label.setStyleSheet(
                f"color: {styles.BG}; background-color: {styles.ACCENT_2};"
                " border-radius: 5px; padding: 0px 4px; font-size: 7.5pt; font-weight: 700;"
            )
            self.segment_label.setVisible(True)
        else:
            self.segment_label.setText("")
            self.segment_label.setVisible(False)

        self.name_label.setText(clip.filename)
        self.name_label.setToolTip(str(clip.file_path))
        self.duration_label.setText(
            f"{format_mmss(clip_trim_duration(clip))} / {format_mmss(clip.duration)}"
        )

        status = (clip.status or "pending").lower()
        color = styles.STATUS_COLORS.get(status, styles.MUTED)
        self.status_label.setText(status)
        self.status_label.setStyleSheet(
            f"color: {color}; border: 1px solid {color}; border-radius: 7px;"
            " padding: 0px 5px; font-size: 8pt;"
        )
        self.status_label.setToolTip(clip.error_message or "")

        score = clip_top_score(clip)
        if score is None:
            self.score_label.setText("")
            self.score_label.setVisible(False)
        else:
            self.score_label.setText(f"\u2605 {score:.1f}/10")
            self.score_label.setStyleSheet(
                f"color: {styles.BG}; background-color: {styles.SPIKE};"
                " border-radius: 7px; padding: 0px 5px; font-size: 8pt; font-weight: 600;"
            )
            self.score_label.setVisible(True)

        reason = (getattr(clip, "active_reason", "") or "").strip()
        auto_skipped = bool(getattr(clip, "auto_skipped", False))
        if not reason and auto_skipped and not clip.keep:
            reason = "Skipped (low score)"
        self._raw_reason = reason
        if reason:
            reason_color = styles.DANGER if (auto_skipped and not clip.keep) else styles.MUTED
            self.reason_label.setStyleSheet(f"color: {reason_color}; font-size: 8pt;")
            self.reason_label.setToolTip(reason)
            self.reason_label.setVisible(True)
            self._apply_elided_reason()
        else:
            self.reason_label.setText("")
            self.reason_label.setToolTip("")
            self.reason_label.setVisible(False)

        if self.keep_checkbox.isChecked() != bool(clip.keep):
            self.keep_checkbox.blockSignals(True)
            self.keep_checkbox.setChecked(bool(clip.keep))
            self.keep_checkbox.blockSignals(False)
        self._apply_dim(bool(clip.keep))

    def _apply_elided_reason(self) -> None:
        if not self._raw_reason:
            return
        avail = self.reason_label.width()
        if avail <= 20:
            avail = max(120, self.width() - THUMB_SIZE.width() - 48) if self.width() > 0 else 170
        fm = QFontMetrics(self.reason_label.font())
        self.reason_label.setText(
            fm.elidedText(self._raw_reason, Qt.TextElideMode.ElideRight, avail)
        )

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_elided_reason()

    def is_dimmed(self) -> bool:
        return self._opacity.opacity() < 1.0

    def _apply_dim(self, keep: bool) -> None:
        self._opacity.setOpacity(1.0 if keep else 0.4)

    def _on_keep_toggled(self, checked: bool) -> None:
        self._apply_dim(checked)
        self.keep_toggled.emit(self.clip_id, checked)


class _ClipListView(QListWidget):
    """QListWidget with internal drag reorder plus external file/folder drops."""

    external_files_dropped = Signal(list)
    internal_drop_finished = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setUniformItemSizes(False)
        self.setSpacing(1)

    @staticmethod
    def _is_external(event: QDropEvent | QDragEnterEvent | QDragMoveEvent, view: QWidget) -> bool:
        return event.source() is not view and event.mimeData().hasUrls()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if self._is_external(event, self):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:  # noqa: N802
        if self._is_external(event, self):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        if self._is_external(event, self):
            local = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
            files = scan_media_paths(local)
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            if files:
                self.external_files_dropped.emit(files)
            return
        super().dropEvent(event)
        self.internal_drop_finished.emit()


class ClipListWidget(QWidget):
    """Left-hand panel listing imported clips in montage order."""

    files_dropped = Signal(list)  # list[Path]
    current_clip_changed = Signal(str)  # clip id, "" when none
    keep_toggled = Signal(str, bool)
    order_changed = Signal(list)  # list[str] clip ids

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._clips: dict[str, ClipItem] = {}
        self._last_order: list[str] = []
        self._updating = False
        self._last_dir: str = ""

        self.import_files_button = QPushButton("Import Clips")
        self.import_files_button.setObjectName("primary")
        self.import_files_button.setToolTip("Add video clips (.mp4 .mkv .mov .webm .avi)")
        self.import_folder_button = QPushButton("Import Folder")
        self.import_folder_button.setToolTip("Add all supported clips from a folder (recursive)")
        self.count_label = QLabel()
        self.count_label.setProperty("muted", True)
        self.count_label.setStyleSheet(f"color: {styles.MUTED};")

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.import_files_button)
        header.addWidget(self.import_folder_button)
        header.addStretch(1)
        header.addWidget(self.count_label)

        self.list_widget = _ClipListView(self)
        self.list_widget.setToolTip("Drag to reorder \u2022 drop video files or folders here")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(header)
        layout.addWidget(self.list_widget, 1)

        self.import_files_button.clicked.connect(self._on_import_files)
        self.import_folder_button.clicked.connect(self._on_import_folder)
        self.list_widget.external_files_dropped.connect(self.files_dropped)
        self.list_widget.currentItemChanged.connect(self._on_current_item_changed)
        self.list_widget.internal_drop_finished.connect(self._schedule_sync_order)
        self.list_widget.model().rowsMoved.connect(self._schedule_sync_order)

        self._update_count()

    # ------------------------------------------------------------------ public API
    def set_clips(self, clips: list[ClipItem]) -> None:
        """Replace all rows with the given clips, preserving selection if possible."""
        previous = self.current_clip_id()
        self._updating = True
        try:
            self.list_widget.clear()
            self._clips = {clip.id: clip for clip in clips}
            multi_groups = self._multi_segment_groups()
            for clip in clips:
                item = QListWidgetItem()
                item.setData(_ID_ROLE, clip.id)
                item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsDragEnabled
                )
                self.list_widget.addItem(item)
                self._install_row_widget(
                    item,
                    clip,
                    multi_segment=bool(clip.source_group_id and clip.source_group_id in multi_groups),
                )
            self._last_order = self.ordered_clip_ids()
        finally:
            self._updating = False
        self._update_count()

        if previous and previous in self._clips:
            self.select_clip(previous)
        else:
            if self.list_widget.count() > 0:
                self.list_widget.setCurrentRow(0)
            else:
                self.current_clip_changed.emit("")

    def update_clip(self, clip: ClipItem) -> None:
        """Refresh a single row by ``clip.id``; ignored if the clip is not listed."""
        item = self._item_for_id(clip.id)
        if item is None:
            return
        self._clips[clip.id] = clip
        multi_groups = self._multi_segment_groups()
        is_multi = bool(clip.source_group_id and clip.source_group_id in multi_groups)
        row = self.list_widget.itemWidget(item)
        if isinstance(row, ClipRowWidget):
            row.update_clip(clip, multi_segment=is_multi)
            item.setSizeHint(QSize(0, row.sizeHint().height()))
        else:
            self._install_row_widget(item, clip, multi_segment=is_multi)
        self._update_count()

    def current_clip_id(self) -> str | None:
        item = self.list_widget.currentItem()
        if item is None:
            return None
        value = item.data(_ID_ROLE)
        return str(value) if value else None

    def select_clip(self, clip_id: str) -> None:
        item = self._item_for_id(clip_id)
        if item is not None:
            self.list_widget.setCurrentItem(item)
            self.list_widget.scrollToItem(item)

    def select_next(self) -> None:
        count = self.list_widget.count()
        if count == 0:
            return
        row = self.list_widget.currentRow()
        self.list_widget.setCurrentRow(0 if row < 0 else min(row + 1, count - 1))

    def select_previous(self) -> None:
        count = self.list_widget.count()
        if count == 0:
            return
        row = self.list_widget.currentRow()
        self.list_widget.setCurrentRow(0 if row < 0 else max(row - 1, 0))

    def ordered_clip_ids(self) -> list[str]:
        ids: list[str] = []
        for i in range(self.list_widget.count()):
            value = self.list_widget.item(i).data(_ID_ROLE)
            if value:
                ids.append(str(value))
        return ids

    def row_widget(self, clip_id: str) -> ClipRowWidget | None:
        """Return the row widget for a clip id (useful for tests/integration)."""
        item = self._item_for_id(clip_id)
        if item is None:
            return None
        widget = self.list_widget.itemWidget(item)
        return widget if isinstance(widget, ClipRowWidget) else None

    # ------------------------------------------------------------------ internals
    def _multi_segment_groups(self) -> set[str]:
        counts = Counter(
            c.source_group_id for c in self._clips.values() if getattr(c, "source_group_id", "")
        )
        return {gid for gid, count in counts.items() if count > 1}

    def _install_row_widget(
        self,
        item: QListWidgetItem,
        clip: ClipItem,
        *,
        multi_segment: bool = False,
    ) -> None:
        row = ClipRowWidget(clip, multi_segment=multi_segment)
        row.keep_toggled.connect(self.keep_toggled)
        item.setSizeHint(QSize(0, row.sizeHint().height()))
        self.list_widget.setItemWidget(item, row)

    def _item_for_id(self, clip_id: str) -> QListWidgetItem | None:
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.data(_ID_ROLE) == clip_id:
                return item
        return None

    def _update_count(self) -> None:
        total = len(self._clips)
        kept = sum(1 for c in self._clips.values() if c.keep)
        if total == 0:
            self.count_label.setText("No clips")
        elif kept == total:
            self.count_label.setText(f"{total} clip{'s' if total != 1 else ''}")
        else:
            self.count_label.setText(f"{kept}/{total} kept")

    def _on_current_item_changed(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if self._updating:
            return
        value = current.data(_ID_ROLE) if current is not None else None
        self.current_clip_changed.emit(str(value) if value else "")

    def _schedule_sync_order(self, *_args: object) -> None:
        QTimer.singleShot(0, self._sync_order)

    def _sync_order(self) -> None:
        if self._updating:
            return
        # Item widgets can be lost when Qt re-creates items during a move; restore them.
        multi_groups = self._multi_segment_groups()
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if self.list_widget.itemWidget(item) is None:
                clip = self._clips.get(str(item.data(_ID_ROLE)))
                if clip is not None:
                    self._install_row_widget(
                        item,
                        clip,
                        multi_segment=bool(
                            clip.source_group_id and clip.source_group_id in multi_groups
                        ),
                    )
        order = self.ordered_clip_ids()
        if order != self._last_order:
            self._last_order = order
            self.order_changed.emit(list(order))

    def _on_import_files(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, "Import Clips", self._last_dir, _FILE_FILTER)
        if not names:
            return
        self._last_dir = str(Path(names[0]).parent)
        files = scan_media_paths(Path(n) for n in names)
        if files:
            self.files_dropped.emit(files)

    def _on_import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Import Folder", self._last_dir)
        if not folder:
            return
        self._last_dir = folder
        files = scan_media_paths([Path(folder)])
        if files:
            self.files_dropped.emit(files)


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "is_supported_media",
    "scan_media_paths",
    "format_mmss",
    "clip_trim_duration",
    "clip_top_score",
    "ClipRowWidget",
    "ClipListWidget",
]
