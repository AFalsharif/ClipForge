"""ClipForge main window: wiring of clip list, player, waveform, transcript, export."""

from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

import app.config as app_config
from app.config import AppSettings
from app.media.exporter import ExportConfig
from app.ml.vlm_engine import VlmEngine
from app.ml.whisper_engine import WhisperEngine
from app.models.clip_item import ClipItem
from app.ui.clip_list import ClipListWidget
from app.ui.export_panel import ExportPanel
from app.ui.transcript_panel import TranscriptPanel
from app.ui.video_player import VideoPlayer
from app.ui.waveform_widget import WaveformWidget
from app.ui.workers import AnalysisWorker, ExportWorker, ImportWorker

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v", ".ts", ".wmv")
_MIN_TRIM_SEC = 0.1


def _fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(seconds, 60.0)
    return f"{int(m):02d}:{s:05.2f}"


def default_output_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path.home() / "Videos" / f"ClipForge_montage_{stamp}.mp4"


class _EncoderProbe(QObject):
    """Signal carrier for the encoder-detection daemon thread (lives on UI thread)."""

    detected = Signal(list, str)


def _detect_encoders_blocking() -> tuple[list[str], str]:
    encoders: list[str]
    try:
        from app.media.ffmpeg_utils import detect_available_encoders

        encoders = detect_available_encoders()
    except Exception:
        encoders = ["libx264"]
    gpu = "CPU"
    try:
        app_config.register_cuda_dll_paths()
        import ctranslate2

        if int(ctranslate2.get_cuda_device_count()) > 0:
            gpu = "CUDA GPU"
    except Exception:
        pass
    return encoders, gpu


class MainWindow(QMainWindow):
    """Top-level ClipForge window."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        detect_encoders: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ClipForge")
        self.resize(1500, 900)

        if settings is None:
            try:
                settings = AppSettings.load()
            except Exception:
                settings = AppSettings()
        self.settings: AppSettings = settings
        self.whisper_engine = WhisperEngine()  # single shared instance, lazily loads models
        self.vlm_engine = VlmEngine()

        self._clips: dict[str, ClipItem] = {}
        self._current_id: str | None = None
        self._playhead: float = 0.0
        self._loop_enabled: bool = True
        self._available_encoders: list[str] = []
        self._gpu_info: str = "detecting…"

        self._import_thread: QThread | None = None
        self._import_worker: ImportWorker | None = None
        self._analysis_thread: QThread | None = None
        self._analysis_worker: AnalysisWorker | None = None
        self._export_thread: QThread | None = None
        self._export_worker: ExportWorker | None = None
        self._pending_imports: list[Path] = []
        self._import_errors: list[str] = []

        self._build_actions()
        self._build_ui()
        self._build_shortcuts()
        self._connect_signals()

        self.export_panel.load_from_settings(self.settings)
        self.transcript_panel.set_keywords(
            self.settings.custom_arabic_keywords, self.settings.custom_english_keywords
        )
        self._refresh_summary()
        self._update_trim_info()
        self._update_actions()

        self._encoder_probe = _EncoderProbe(self)
        self._encoder_probe.detected.connect(self._on_encoders_detected)
        self._update_status_info()
        if detect_encoders:
            threading.Thread(
                target=self._encoder_thread_main, name="clipforge-encoders", daemon=True
            ).start()
        else:
            self._gpu_info = "not probed"
            self._update_status_info()
        self.statusBar().showMessage("Import clips to get started (Ctrl+O or drag & drop).", 8000)

    # ================================================================ build
    def _build_actions(self) -> None:
        self.act_import = QAction("Import", self)
        self.act_import.setShortcut(QKeySequence.StandardKey.Open)
        self.act_import.setToolTip("Import video clips (Ctrl+O)")
        self.act_analyze = QAction("Analyze All", self)
        self.act_analyze.setToolTip("Detect highlight moments in all clips")
        self.act_cancel_analysis = QAction("Cancel Analysis", self)
        self.act_settings = QAction("Settings", self)
        self.act_export = QAction("Export", self)
        self.act_export.setShortcut(QKeySequence("Ctrl+E"))

        toolbar = QToolBar("Main", self)
        toolbar.setObjectName("mainToolbar")
        toolbar.setMovable(False)
        for act in (
            self.act_import,
            self.act_analyze,
            self.act_cancel_analysis,
            self.act_settings,
            self.act_export,
        ):
            toolbar.addAction(act)

        toolbar.addSeparator()
        mode_label = QLabel(" Mode: ")
        mode_label.setObjectName("mutedLabel")
        toolbar.addWidget(mode_label)
        self.montage_mode_combo = QComboBox(self)
        self.montage_mode_combo.setToolTip("Highlight scoring mode")
        for value, label in (
            ("balanced", "Balanced"),
            ("funny_voice", "Funny Voice"),
            ("gameplay_skill", "Pure Gameplay Skill"),
        ):
            self.montage_mode_combo.addItem(label, value)
        self._sync_montage_mode_combo()
        toolbar.addWidget(self.montage_mode_combo)

        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        self.toolbar = toolbar

    def _build_ui(self) -> None:
        self.clip_list = ClipListWidget()
        self.player = VideoPlayer()
        self.waveform = WaveformWidget()
        self.transcript_panel = TranscriptPanel()
        self.export_panel = ExportPanel()

        # ---- center: player + waveform + trim info
        center = QWidget()
        c_layout = QVBoxLayout(center)
        c_layout.setContentsMargins(4, 4, 4, 4)
        c_layout.setSpacing(6)
        c_layout.addWidget(self.player, 1)
        c_layout.addWidget(self.waveform)

        trim_row = QHBoxLayout()
        self.in_label = QLabel()
        self.out_label = QLabel()
        self.length_label = QLabel()
        self.playhead_label = QLabel()
        for lbl in (self.in_label, self.out_label, self.length_label, self.playhead_label):
            lbl.setObjectName("trimLabel")
            trim_row.addWidget(lbl)
        trim_row.addStretch(1)
        self.loop_button = QPushButton("Loop (L)")
        self.loop_button.setCheckable(True)
        self.loop_button.setChecked(self._loop_enabled)
        self.keep_button = QPushButton("Keep (K)")
        self.keep_button.setObjectName("keepButton")
        self.skip_button = QPushButton("Skip (S)")
        self.skip_button.setObjectName("skipButton")
        self.add_segment_button = QPushButton("+ Add Segment")
        self.add_segment_button.setToolTip(
            "Duplicate active clip as a new custom-trimmed segment (Ctrl+D)"
        )
        for b in (self.loop_button, self.keep_button, self.skip_button, self.add_segment_button):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            trim_row.addWidget(b)
        c_layout.addLayout(trim_row)

        hint = QLabel(
            "Space play/pause · I/O set In/Out · K keep · S skip · Ctrl+D add segment · ↑/↓ prev/next · L loop"
        )
        hint.setObjectName("mutedLabel")
        hint.setProperty("muted", True)
        c_layout.addWidget(hint)

        # ---- right: transcript above export
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.transcript_panel)
        right.addWidget(self.export_panel)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 2)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.clip_list)
        splitter.addWidget(center)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        splitter.setStretchFactor(2, 3)
        splitter.setSizes([320, 780, 400])
        self.splitter = splitter
        self.setCentralWidget(splitter)

        self.status_info_label = QLabel()
        self.status_info_label.setObjectName("mutedLabel")
        self.status_info_label.setProperty("muted", True)
        self.statusBar().addPermanentWidget(self.status_info_label)

    def _build_shortcuts(self) -> None:
        self.shortcuts: dict[str, QShortcut] = {}
        mapping = {
            "Space": self.toggle_play,
            "I": self.set_in_at_playhead,
            "O": self.set_out_at_playhead,
            "K": self.keep_current,
            "S": self.skip_current,
            "Up": self.select_previous_clip,
            "Down": self.select_next_clip,
            "L": self.toggle_loop,
            "Ctrl+D": self.add_segment_for_current,
        }
        for key, slot in mapping.items():
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)
            self.shortcuts[key] = sc

    def _connect_signals(self) -> None:
        self.act_import.triggered.connect(self.prompt_import)
        self.act_analyze.triggered.connect(self.analyze_all)
        self.act_cancel_analysis.triggered.connect(self.cancel_analysis)
        self.act_settings.triggered.connect(self.open_settings)
        self.act_export.triggered.connect(self.prompt_export)

        self.clip_list.files_dropped.connect(self.import_paths)
        self.clip_list.current_clip_changed.connect(self._on_current_clip_changed)
        self.clip_list.keep_toggled.connect(self._on_keep_toggled)
        self.clip_list.order_changed.connect(self._on_order_changed)

        self.waveform.trim_changed.connect(self._on_waveform_trim_changed)
        self.waveform.seek_requested.connect(self.seek)
        self.waveform.candidate_clicked.connect(self.apply_candidate)

        self.player.position_changed.connect(self._on_player_position)
        self.player.playing_changed.connect(self._on_playing_changed)
        self.player.error_occurred.connect(self._on_player_error)

        self.transcript_panel.seek_requested.connect(self.seek)
        self.transcript_panel.candidate_selected.connect(self.apply_candidate)

        self.export_panel.export_requested.connect(self.prompt_export)
        self.export_panel.cancel_requested.connect(self.cancel_export)

        self.loop_button.toggled.connect(self._on_loop_button_toggled)
        self.keep_button.clicked.connect(self.keep_current)
        self.skip_button.clicked.connect(self.skip_current)
        self.add_segment_button.clicked.connect(self.add_segment_for_current)
        self.montage_mode_combo.currentIndexChanged.connect(self._on_montage_mode_changed)

    # ============================================================ clip data
    def clips(self) -> list[ClipItem]:
        """Clips in current list order."""
        order = [cid for cid in self.clip_list.ordered_clip_ids() if cid in self._clips]
        rest = [cid for cid in self._clips if cid not in order]
        return [self._clips[cid] for cid in order + rest]

    def clip_by_id(self, clip_id: str) -> ClipItem | None:
        return self._clips.get(clip_id)

    def current_clip(self) -> ClipItem | None:
        if self._current_id is None:
            return None
        return self._clips.get(self._current_id)

    def add_clips(self, clips: Iterable[ClipItem]) -> None:
        """Add (or replace) clips and refresh the list, preserving order + selection."""
        new = list(clips)
        if not new:
            return
        order = [cid for cid in self.clip_list.ordered_clip_ids() if cid in self._clips]
        order += [cid for cid in self._clips if cid not in order]
        for clip in new:
            if clip.id not in self._clips:
                order.append(clip.id)
            self._clips[clip.id] = clip
        self._clips = {cid: self._clips[cid] for cid in order}
        selected = self._current_id
        self.clip_list.set_clips([self._clips[cid] for cid in order])
        if selected and selected in self._clips:
            self.clip_list.select_clip(selected)
        elif self.clip_list.current_clip_id() is None and order:
            self.clip_list.select_clip(order[0])
        # Some list implementations do not emit on programmatic selection.
        cur = self.clip_list.current_clip_id()
        if cur and cur != self._current_id:
            self._on_current_clip_changed(cur)
        self._refresh_summary()
        self._update_actions()

    def _known_paths(self) -> set[str]:
        keys: set[str] = set()
        for clip in self._clips.values():
            try:
                keys.add(os.path.normcase(str(clip.file_path.resolve())))
            except OSError:
                keys.add(os.path.normcase(str(clip.file_path)))
        return keys

    # ============================================================== import
    @Slot()
    def prompt_import(self) -> None:
        exts = " ".join(f"*{e}" for e in VIDEO_EXTENSIONS)
        start_dir = str(Path.home() / "Videos")
        files, _ = QFileDialog.getOpenFileNames(
            self, "Import clips", start_dir, f"Video files ({exts});;All files (*.*)"
        )
        if files:
            self.import_paths([Path(f) for f in files])

    @Slot(list)
    def import_paths(self, paths: Sequence[Path | str]) -> None:
        known = self._known_paths()
        fresh: list[Path] = []
        for p in paths:
            path = Path(p)
            if path.is_dir():
                candidates = sorted(
                    c for c in path.iterdir() if c.suffix.lower() in VIDEO_EXTENSIONS
                )
            else:
                candidates = [path]
            for c in candidates:
                try:
                    key = os.path.normcase(str(c.resolve()))
                except OSError:
                    key = os.path.normcase(str(c))
                if key in known or not c.is_file():
                    continue
                known.add(key)
                fresh.append(c)
        if not fresh:
            self.statusBar().showMessage("No new clips to import.", 4000)
            return
        if self._import_thread is not None:
            self._pending_imports.extend(fresh)
            return
        self._start_import(fresh)

    def _start_import(self, paths: list[Path]) -> None:
        self._import_errors = []
        worker = ImportWorker(paths)
        thread = QThread(self)
        thread.setObjectName("clipforge-import")
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.clip_ready.connect(self._on_import_clip_ready)
        worker.failed.connect(self._on_import_failed)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._on_import_thread_finished)
        self._import_worker = worker
        self._import_thread = thread
        self.statusBar().showMessage(f"Importing {len(paths)} clip(s)…")
        self._update_actions()
        thread.start()

    @Slot(object)
    def _on_import_clip_ready(self, clip: ClipItem) -> None:
        self.add_clips([clip])
        self.statusBar().showMessage(f"Imported {clip.filename}", 3000)

    @Slot(str, str)
    def _on_import_failed(self, path: str, err: str) -> None:
        self._import_errors.append(f"{Path(path).name}: {err}")
        self.statusBar().showMessage(f"Failed to import {Path(path).name}: {err}", 8000)

    @Slot()
    def _on_import_thread_finished(self) -> None:
        if self._import_worker is not None:
            self._import_worker.deleteLater()
        if self._import_thread is not None:
            self._import_thread.deleteLater()
        self._import_worker = None
        self._import_thread = None
        if self._import_errors:
            self.statusBar().showMessage(
                f"{len(self._import_errors)} clip(s) failed to import: "
                + "; ".join(self._import_errors[:3]),
                10000,
            )
        else:
            self.statusBar().showMessage(f"{len(self._clips)} clip(s) loaded.", 4000)
        if self._pending_imports:
            pending, self._pending_imports = self._pending_imports, []
            self._start_import(pending)
        self._update_actions()

    # ============================================================ analysis
    def is_analyzing(self) -> bool:
        return self._analysis_thread is not None

    def is_exporting(self) -> bool:
        return self._export_thread is not None

    @Slot()
    def analyze_all(self) -> None:
        if self.is_analyzing() or self.is_exporting():
            return
        clips = self.clips()
        if not clips:
            self.statusBar().showMessage("Import clips first.", 4000)
            return
        worker = AnalysisWorker(
            clips,
            self.settings,
            self.whisper_engine,
            vlm_engine=self.vlm_engine,
        )
        thread = QThread(self)
        thread.setObjectName("clipforge-analysis")
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.clip_started.connect(self._on_analysis_clip_started)
        worker.clip_segments_ready.connect(self._on_analysis_clip_segments_ready)
        worker.clip_failed.connect(self._on_analysis_clip_failed)
        worker.progress.connect(self._on_analysis_progress)
        worker.notice.connect(self._on_analysis_notice)
        worker.status.connect(self._on_analysis_status)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._on_analysis_thread_finished)
        self._analysis_worker = worker
        self._analysis_thread = thread
        self._update_actions()
        self.statusBar().showMessage(f"Analyzing {len(clips)} clip(s)…")
        thread.start()

    @Slot()
    def cancel_analysis(self) -> None:
        if self._analysis_worker is not None:
            self._analysis_worker.cancel()
            self.statusBar().showMessage("Cancelling analysis after the current clip…")

    @Slot(str)
    def _on_analysis_clip_started(self, clip_id: str) -> None:
        clip = self._clips.get(clip_id)
        if clip is None:
            return
        clip.status = "analyzing"
        clip.error_message = None
        self.clip_list.update_clip(clip)
        if clip_id == self._current_id:
            self.transcript_panel.set_clip(clip)

    @Slot(object)
    def _on_analysis_clip_done(self, result: ClipItem) -> None:
        clip = self._clips.get(result.id)
        if clip is None:
            return
        self._merge_analysis(clip, result)
        self.clip_list.update_clip(clip)
        if clip.id == self._current_id:
            self._load_clip_into_views(clip, reload_media=False)
        self._refresh_summary()

    @Slot(str, list)
    def _on_analysis_clip_segments_ready(
        self, original_clip_id: str, segments: list[ClipItem]
    ) -> None:
        if original_clip_id not in self._clips:
            return
        order = [cid for cid in self.clip_list.ordered_clip_ids() if cid in self._clips]
        order += [cid for cid in self._clips if cid not in order]
        idx = order.index(original_clip_id)

        was_selected = self._current_id == original_clip_id
        self._clips.pop(original_clip_id, None)
        new_ids: list[str] = []
        for seg in segments:
            self._clips[seg.id] = seg
            new_ids.append(seg.id)
        new_order = order[:idx] + new_ids + order[idx + 1 :]
        self._clips = {cid: self._clips[cid] for cid in new_order if cid in self._clips}

        self.clip_list.set_clips([self._clips[cid] for cid in self._clips])
        if was_selected:
            if new_ids:
                self._current_id = new_ids[0]
                self.clip_list.select_clip(new_ids[0])
                self._load_clip_into_views(self._clips[new_ids[0]], reload_media=False)
            elif self._clips:
                fallback_id = next(iter(self._clips))
                self._current_id = fallback_id
                self.clip_list.select_clip(fallback_id)
                self._load_clip_into_views(self._clips[fallback_id], reload_media=True)
            else:
                self._on_current_clip_changed("")
        elif self._current_id and self._current_id in self._clips:
            self.clip_list.select_clip(self._current_id)

        self._refresh_summary()
        self._update_actions()

    @Slot(str, str)
    def _on_analysis_clip_failed(self, clip_id: str, err: str) -> None:
        clip = self._clips.get(clip_id)
        if clip is None:
            return
        clip.status = "error"
        clip.error_message = err
        self.clip_list.update_clip(clip)
        if clip_id == self._current_id:
            self.transcript_panel.set_clip(clip)
        self.statusBar().showMessage(f"Analysis failed for {clip.filename}: {err}", 8000)

    @Slot(int, int)
    def _on_analysis_progress(self, done: int, total: int) -> None:
        self.statusBar().showMessage(f"Analyzing… {done}/{total} clips done")

    @Slot(str)
    def _on_analysis_notice(self, message: str) -> None:
        self.statusBar().showMessage(message, 15000)
        self.transcript_panel.placeholder.setToolTip(message)

    @Slot(str)
    def _on_analysis_status(self, message: str) -> None:
        self.statusBar().showMessage(message)

    @Slot()
    def _on_analysis_thread_finished(self) -> None:
        cancelled = bool(self._analysis_worker and self._analysis_worker.is_cancelled())
        if self._analysis_worker is not None:
            self._analysis_worker.deleteLater()
        if self._analysis_thread is not None:
            self._analysis_thread.deleteLater()
        self._analysis_worker = None
        self._analysis_thread = None
        # Clips left marked as analyzing (cancelled) go back to pending.
        for clip in self._clips.values():
            if clip.status == "analyzing":
                clip.status = "pending"
                self.clip_list.update_clip(clip)
        self.statusBar().showMessage(
            "Analysis cancelled." if cancelled else "Analysis complete.", 6000
        )
        self._update_actions()

    @staticmethod
    def _merge_analysis(clip: ClipItem, result: ClipItem) -> None:
        """Copy analysis outputs onto the UI-owned clip (keep flag stays user-owned)."""
        clip.duration = result.duration or clip.duration
        if result.audio_streams:
            clip.audio_streams = result.audio_streams
        clip.waveform = list(result.waveform)
        clip.spike_times = list(result.spike_times)
        clip.transcript = list(result.transcript)
        clip.candidates = list(result.candidates)
        clip.visual_events = list(result.visual_events)
        clip.trim_start = result.trim_start
        clip.trim_end = result.trim_end
        clip.status = result.status
        clip.error_message = result.error_message
        clip.source_group_id = result.source_group_id
        clip.segment_index = result.segment_index
        clip.active_score = result.active_score
        clip.active_reason = result.active_reason
        clip.auto_skipped = result.auto_skipped
        if result.thumbnail_path is not None:
            clip.thumbnail_path = result.thumbnail_path

    # ============================================================ selection
    @Slot(str)
    def _on_current_clip_changed(self, clip_id: str) -> None:
        clip = self._clips.get(clip_id) if clip_id else None
        self._current_id = clip.id if clip else None
        if clip is None:
            self.player.stop()
            self.waveform.clear()
            self.transcript_panel.set_clip(None)
            self._update_trim_info()
            return
        self._load_clip_into_views(clip, reload_media=True)

    def _load_clip_into_views(self, clip: ClipItem, reload_media: bool) -> None:
        if reload_media:
            self.player.load(str(clip.file_path))
        self.waveform.set_clip_data(
            clip.duration,
            clip.waveform,
            clip.spike_times,
            clip.candidates,
            clip.visual_events,
        )
        start, end = self._clip_trim(clip)
        self.waveform.set_trim(start, end)
        self.player.set_loop_range(start, end)
        self.player.set_loop_enabled(self._loop_enabled)
        self.transcript_panel.set_clip(clip)
        if reload_media:
            self.seek(start)
        self._update_trim_info()

    @staticmethod
    def _clip_trim(clip: ClipItem) -> tuple[float, float]:
        end = clip.trim_end if clip.trim_end > 0 else clip.duration
        return float(clip.trim_start), float(end)

    def select_clip(self, clip_id: str) -> None:
        self.clip_list.select_clip(clip_id)
        if self.clip_list.current_clip_id() == clip_id and self._current_id != clip_id:
            self._on_current_clip_changed(clip_id)

    @Slot()
    def select_next_clip(self) -> None:
        self.clip_list.select_next()
        self._sync_selection_from_list()

    @Slot()
    def select_previous_clip(self) -> None:
        self.clip_list.select_previous()
        self._sync_selection_from_list()

    def _sync_selection_from_list(self) -> None:
        cur = self.clip_list.current_clip_id()
        if cur and cur != self._current_id:
            self._on_current_clip_changed(cur)

    # ================================================================ trim
    def set_trim(self, start: float, end: float) -> bool:
        """Set the current clip's trim (clamped), syncing waveform, player and list."""
        clip = self.current_clip()
        if clip is None:
            return False
        ok = self._apply_trim(clip, start, end)
        if ok:
            self.waveform.set_trim(clip.trim_start, clip.trim_end)
        return ok

    def _apply_trim(self, clip: ClipItem, start: float, end: float) -> bool:
        duration = clip.duration if clip.duration > 0 else max(start, end)
        start = max(0.0, min(float(start), duration))
        end = max(0.0, min(float(end), duration))
        if end - start < _MIN_TRIM_SEC:
            return False
        clip.trim_start = round(start, 3)
        clip.trim_end = round(end, 3)
        if clip.id == self._current_id:
            self.player.set_loop_range(clip.trim_start, clip.trim_end)
            self._update_trim_info()
        self.clip_list.update_clip(clip)
        self._refresh_summary()
        return True

    @Slot(float, float)
    def _on_waveform_trim_changed(self, start: float, end: float) -> None:
        clip = self.current_clip()
        if clip is None:
            return
        self._apply_trim(clip, start, end)

    @Slot()
    def set_in_at_playhead(self) -> None:
        clip = self.current_clip()
        if clip is None:
            return
        _, end = self._clip_trim(clip)
        pos = self._playhead
        if pos >= end - _MIN_TRIM_SEC:
            end = clip.duration  # moving In past Out: extend Out to the end
        if not self.set_trim(pos, end):
            self.statusBar().showMessage("In point must be before Out point.", 3000)

    @Slot()
    def set_out_at_playhead(self) -> None:
        clip = self.current_clip()
        if clip is None:
            return
        start, _ = self._clip_trim(clip)
        pos = self._playhead
        if pos <= start + _MIN_TRIM_SEC:
            start = 0.0
        if not self.set_trim(start, pos):
            self.statusBar().showMessage("Out point must be after In point.", 3000)

    @Slot(int)
    def apply_candidate(self, index: int) -> None:
        clip = self.current_clip()
        if clip is None or not (0 <= index < len(clip.candidates)):
            return
        cand = clip.candidates[index]
        if self.set_trim(cand.start, cand.end):
            self.seek(cand.start)

    # ================================================================ keep
    def _set_keep(self, keep: bool) -> None:
        clip = self.current_clip()
        if clip is None:
            return
        clip.keep = keep
        self.clip_list.update_clip(clip)
        self._refresh_summary()
        self._update_trim_info()

    @Slot()
    def keep_current(self) -> None:
        self._set_keep(True)

    @Slot()
    def skip_current(self) -> None:
        self._set_keep(False)

    @Slot()
    def add_segment_for_current(self) -> ClipItem | None:
        """Duplicate the active clip right after itself for an extra custom-trimmed segment."""
        clip = self.current_clip()
        if clip is None:
            return None

        group_id = clip.source_group_id or clip.id
        if not clip.source_group_id:
            clip.source_group_id = group_id

        next_index = (
            max(
                (
                    int(c.segment_index)
                    for c in self._clips.values()
                    if (c.source_group_id or c.id) == group_id
                ),
                default=int(clip.segment_index or 1),
            )
            + 1
        )
        new_clip = ClipItem(
            id=uuid.uuid4().hex,
            file_path=clip.file_path,
            filename=clip.filename,
            duration=clip.duration,
            width=clip.width,
            height=clip.height,
            fps=clip.fps,
            audio_streams=list(clip.audio_streams),
            selected_audio_track=clip.selected_audio_track,
            thumbnail_path=clip.thumbnail_path,
            waveform=list(clip.waveform),
            spike_times=list(clip.spike_times),
            transcript=list(clip.transcript),
            candidates=list(clip.candidates),
            trim_start=clip.trim_start,
            trim_end=clip.trim_end,
            keep=True,
            status=clip.status,
            error_message=clip.error_message,
            source_group_id=group_id,
            segment_index=next_index,
            visual_events=list(clip.visual_events),
            active_score=clip.active_score,
            active_reason=clip.active_reason or "Custom segment",
            auto_skipped=False,
        )

        order = [cid for cid in self.clip_list.ordered_clip_ids() if cid in self._clips]
        order += [cid for cid in self._clips if cid not in order]
        idx = order.index(clip.id)
        new_order = order[: idx + 1] + [new_clip.id] + order[idx + 1 :]
        self._clips[new_clip.id] = new_clip
        self._clips = {cid: self._clips[cid] for cid in new_order}

        self._current_id = new_clip.id
        self.clip_list.set_clips([self._clips[cid] for cid in new_order])
        self.clip_list.select_clip(new_clip.id)
        self._load_clip_into_views(new_clip, reload_media=False)
        self._refresh_summary()
        self._update_actions()
        self.statusBar().showMessage(
            f"Added segment #{next_index} for {clip.filename}.", 4000
        )
        return new_clip

    @Slot(str, bool)
    def _on_keep_toggled(self, clip_id: str, keep: bool) -> None:
        clip = self._clips.get(clip_id)
        if clip is None:
            return
        clip.keep = bool(keep)
        self._refresh_summary()
        if clip_id == self._current_id:
            self._update_trim_info()

    @Slot(list)
    def _on_order_changed(self, ids: list) -> None:
        ordered = [cid for cid in ids if cid in self._clips]
        ordered += [cid for cid in self._clips if cid not in ordered]
        self._clips = {cid: self._clips[cid] for cid in ordered}
        self._refresh_summary()

    # ============================================================ playback
    @Slot()
    def toggle_play(self) -> None:
        if self.current_clip() is not None:
            self.player.toggle_play()

    @Slot(float)
    def seek(self, sec: float) -> None:
        self._playhead = max(0.0, float(sec))
        self.player.seek(self._playhead)
        self.waveform.set_playhead(self._playhead)
        self._update_playhead_label()

    def playhead(self) -> float:
        return self._playhead

    @Slot(float)
    def _on_player_position(self, sec: float) -> None:
        self._playhead = float(sec)
        self.waveform.set_playhead(self._playhead)
        self._update_playhead_label()

    @Slot(bool)
    def _on_playing_changed(self, playing: bool) -> None:
        pass

    @Slot(str)
    def _on_player_error(self, message: str) -> None:
        self.statusBar().showMessage(f"Playback: {message}", 8000)

    @Slot()
    def toggle_loop(self) -> None:
        self.loop_button.setChecked(not self.loop_button.isChecked())

    @Slot(bool)
    def _on_loop_button_toggled(self, checked: bool) -> None:
        self._loop_enabled = bool(checked)
        self.player.set_loop_enabled(self._loop_enabled)
        self.statusBar().showMessage(
            "Loop trimmed range: on" if checked else "Loop trimmed range: off", 2000
        )

    def loop_enabled(self) -> bool:
        return self._loop_enabled

    # ============================================================== export
    def export_clips(self) -> list[ClipItem]:
        return [c for c in self.clips() if c.keep]

    @Slot()
    def prompt_export(self) -> None:
        if self.is_exporting() or self.is_analyzing():
            return
        if not self.export_clips():
            QMessageBox.warning(self, "ClipForge", "No kept clips to export.")
            return
        default = default_output_path()
        default.parent.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save montage", str(default), "MP4 video (*.mp4)"
        )
        if not path:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"
        self.start_export(Path(path))

    def start_export(self, output_path: Path | str, config: ExportConfig | None = None) -> bool:
        if self.is_exporting() or self.is_analyzing():
            return False
        clips = self.export_clips()
        if not clips:
            return False
        self.export_panel.apply_to_settings(self.settings)
        self._save_settings_quietly()
        cfg = config if config is not None else self.export_panel.export_config()
        worker = ExportWorker(clips, Path(output_path), cfg)
        thread = QThread(self)
        thread.setObjectName("clipforge-export")
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_export_progress)
        worker.done.connect(self._on_export_done)
        worker.failed.connect(self._on_export_failed)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._on_export_thread_finished)
        self._export_worker = worker
        self._export_thread = thread
        self.export_panel.set_busy(True)
        self.export_panel.set_progress(0.0, "Preparing export…")
        self._update_actions()
        thread.start()
        return True

    @Slot()
    def cancel_export(self) -> None:
        if self._export_worker is not None:
            self._export_worker.cancel()
            self.export_panel.set_progress(0.0, "Cancelling…")

    @Slot(float, str)
    def _on_export_progress(self, fraction: float, message: str) -> None:
        self.export_panel.set_progress(fraction, message)

    @Slot(str)
    def _on_export_done(self, path: str) -> None:
        self.export_panel.set_progress(1.0, "Export complete")
        self.export_panel.set_last_output(path)
        self.statusBar().showMessage(f"Montage saved to {path}", 10000)

    @Slot(str)
    def _on_export_failed(self, err: str) -> None:
        self.export_panel.set_progress(0.0, err if len(err) < 300 else err[:300] + "…")
        self.statusBar().showMessage(f"Export failed: {err[:200]}", 10000)

    @Slot()
    def _on_export_thread_finished(self) -> None:
        if self._export_worker is not None:
            self._export_worker.deleteLater()
        if self._export_thread is not None:
            self._export_thread.deleteLater()
        self._export_worker = None
        self._export_thread = None
        self.export_panel.set_busy(False)
        self._update_actions()

    # ============================================================ settings
    @Slot()
    def open_settings(self) -> None:
        if self.is_analyzing() or self.is_exporting():
            return
        from app.ui.settings_dialog import SettingsDialog

        self.export_panel.apply_to_settings(self.settings)
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            self.apply_settings(dlg.get_settings())

    def apply_settings(self, settings: AppSettings, save: bool = True) -> None:
        self.settings = settings
        if save:
            self._save_settings_quietly()
        self._sync_montage_mode_combo()
        self.export_panel.load_from_settings(settings)
        self.transcript_panel.set_keywords(
            settings.custom_arabic_keywords, settings.custom_english_keywords
        )
        self.statusBar().showMessage("Settings saved.", 3000)

    def _sync_montage_mode_combo(self) -> None:
        mode = (getattr(self.settings, "montage_mode", "balanced") or "balanced").strip().lower()
        idx = self.montage_mode_combo.findData(mode)
        if idx < 0:
            idx = 0
        self.montage_mode_combo.blockSignals(True)
        self.montage_mode_combo.setCurrentIndex(idx)
        self.montage_mode_combo.blockSignals(False)

    @Slot(int)
    def _on_montage_mode_changed(self, _index: int) -> None:
        mode = str(self.montage_mode_combo.currentData() or "balanced")
        if mode != self.settings.montage_mode:
            self.settings.montage_mode = mode
            self._save_settings_quietly()
            self.statusBar().showMessage(
                f"Montage mode: {self.montage_mode_combo.currentText()}", 3000
            )

    def _save_settings_quietly(self) -> None:
        try:
            self.settings.save(app_config.SETTINGS_FILE)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not save settings: {exc}", 6000)

    # ============================================================== status
    def _encoder_thread_main(self) -> None:
        encoders, gpu = _detect_encoders_blocking()
        try:
            self._encoder_probe.detected.emit(encoders, gpu)
        except RuntimeError:
            pass  # window already destroyed

    @Slot(list, str)
    def _on_encoders_detected(self, encoders: list, gpu: str) -> None:
        self._available_encoders = list(encoders)
        self._gpu_info = gpu
        self.export_panel.set_available_encoders(self._available_encoders)
        self._update_status_info()

    def _update_status_info(self) -> None:
        if self._available_encoders:
            hw = [e for e in self._available_encoders if e != "libx264"]
            enc = ", ".join(hw) if hw else "libx264 (CPU)"
        else:
            enc = "detecting…"
        self.status_info_label.setText(f"Whisper: {self._gpu_info}  ·  Encoders: {enc}")

    def _refresh_summary(self) -> None:
        kept = self.export_clips()
        total = 0.0
        for clip in kept:
            s, e = self._clip_trim(clip)
            total += max(0.0, e - s)
        self.export_panel.set_summary(len(kept), total)
        if self.is_exporting():
            self.export_panel.set_busy(True)

    def _update_trim_info(self) -> None:
        clip = self.current_clip()
        if clip is None:
            self.in_label.setText("In: --:--")
            self.out_label.setText("Out: --:--")
            self.length_label.setText("Length: --")
            self.keep_button.setEnabled(False)
            self.skip_button.setEnabled(False)
            self.add_segment_button.setEnabled(False)
        else:
            s, e = self._clip_trim(clip)
            self.in_label.setText(f"In: {_fmt_time(s)}")
            self.out_label.setText(f"Out: {_fmt_time(e)}")
            self.length_label.setText(
                f"Length: {max(0.0, e - s):.2f}s  {'✔ Kept' if clip.keep else '✖ Skipped'}"
            )
            self.keep_button.setEnabled(True)
            self.skip_button.setEnabled(True)
            self.add_segment_button.setEnabled(True)
        self._update_playhead_label()

    def _update_playhead_label(self) -> None:
        self.playhead_label.setText(f"▶ {_fmt_time(self._playhead)}")

    def _update_actions(self) -> None:
        importing = self._import_thread is not None
        analyzing = self.is_analyzing()
        exporting = self.is_exporting()
        has_clips = bool(self._clips)
        self.act_import.setEnabled(not exporting)
        self.act_analyze.setEnabled(has_clips and not analyzing and not exporting and not importing)
        self.act_cancel_analysis.setEnabled(analyzing)
        self.act_settings.setEnabled(not analyzing and not exporting)
        self.montage_mode_combo.setEnabled(not analyzing and not exporting)
        self.act_export.setEnabled(has_clips and not analyzing and not exporting)
        self.export_panel.export_button.setEnabled(has_clips and not analyzing and not exporting)

    # =============================================================== close
    def shutdown_workers(self, timeout_ms: int = 15000) -> None:
        for worker in (self._import_worker, self._analysis_worker, self._export_worker):
            if worker is not None:
                worker.cancel()
        for thread in (self._import_thread, self._analysis_thread, self._export_thread):
            if thread is not None:
                thread.quit()
                thread.wait(timeout_ms)
        for engine in (self.whisper_engine, self.vlm_engine):
            if engine is not None and hasattr(engine, "unload"):
                try:
                    engine.unload()
                except Exception:
                    pass

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self.is_exporting():
            answer = QMessageBox.question(
                self,
                "ClipForge",
                "An export is still running. Cancel it and quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        try:
            self.export_panel.apply_to_settings(self.settings)
            self._save_settings_quietly()
        except Exception:
            pass
        try:
            self.player.stop()
        except Exception:
            pass
        self.shutdown_workers()
        super().closeEvent(event)


__all__ = ["MainWindow", "default_output_path"]
