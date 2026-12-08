"""Settings dialog for ClipForge: Whisper models, highlight detection, and export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.config import (
    DEFAULT_ARABIC_KEYWORDS,
    DEFAULT_ENGLISH_KEYWORDS,
    MODELS_DIR,
    AppSettings,
)
from app.ml.vlm_engine import (
    VISION_MODEL_REGISTRY,
    download_vision_model,
    is_vision_model_downloaded,
)
from app.ml.whisper_engine import (
    MODEL_REGISTRY,
    download_model,
    is_model_downloaded,
    resolve_device_and_compute_type,
)
from app.ui import styles

# Keep references to in-flight download threads and workers so closing the dialog
# mid-download never destroys a running QThread or its worker.
_ACTIVE_DOWNLOADS: dict[QThread, QObject] = {}


def _release_active_download(thread: QThread) -> None:
    _ACTIVE_DOWNLOADS.pop(thread, None)


_MODEL_LABELS: dict[str, str] = {
    "small": "Small (Fast \u2014 ~500 MB)",
    "large-v3-turbo": "Large-v3 Turbo \u2014 Best Arabic \u2014 ~1.5 GB (Recommended)",
}

_VISION_MODEL_OPTIONS: list[tuple[str, str]] = [
    ("qwen2.5-vl-3b", "Qwen2.5-VL-3B \u2014 Fast, ~2.2 GB, 6GB+ VRAM"),
    ("qwen2.5-vl-7b", "Qwen2.5-VL-7B \u2014 Max Visual Accuracy, ~5.2 GB, 12GB+ VRAM"),
    ("none", "Off \u2014 Fast HUD/OCR + Audio Only"),
]

_MONTAGE_MODE_OPTIONS: list[tuple[str, str]] = [
    ("balanced", "Balanced (Plays + Funny Reactions)"),
    ("funny_voice", "Funny Voice / Squad Moments"),
    ("gameplay_skill", "Pure Gameplay Skill"),
]

_DEVICE_OPTIONS: list[tuple[str, str]] = [
    ("auto", "Auto (GPU if available)"),
    ("cuda", "CUDA (NVIDIA GPU)"),
    ("cpu", "CPU"),
]

_LANGUAGE_OPTIONS: list[tuple[str, str]] = [
    ("auto", "Arabic + English"),
    ("ar", "Arabic"),
    ("en", "English"),
]

_AUDIO_TRACK_OPTIONS: list[tuple[int | None, str]] = [
    (None, "Auto / Mix"),
    (0, "Track 1"),
    (1, "Track 2"),
    (2, "Track 3"),
    (3, "Track 4"),
]

_RESOLUTION_OPTIONS: list[tuple[str, str]] = [
    ("1920x1080", "1920x1080"),
    ("1280x720", "1280x720"),
    ("2560x1440", "2560x1440"),
]

_FPS_OPTIONS: list[tuple[int, str]] = [
    (30, "30 fps"),
    (60, "60 fps"),
]

_TRANSITION_OPTIONS: list[tuple[str, str]] = [
    ("hard_cut", "Hard Cut"),
    ("crossfade", "Crossfade"),
    ("fade_black", "Fade to Black"),
]

_ENCODER_OPTIONS: list[tuple[str, str]] = [
    ("auto", "Auto"),
    ("h264_nvenc", "h264_nvenc (NVIDIA)"),
    ("h264_amf", "h264_amf (AMD)"),
    ("h264_qsv", "h264_qsv (Intel)"),
    ("libx264", "libx264 (CPU)"),
]


class _ModelDownloadWorker(QObject):
    """Background worker that downloads a Whisper or Vision AI model into the portable folder."""

    progress = Signal(float, str)
    succeeded = Signal(str, str)  # model_key, target_dir
    failed = Signal(str, str)  # model_key, error_message
    finished = Signal()

    def __init__(self, model_key: str, models_dir: Path, *, is_vision: bool = False) -> None:
        super().__init__()
        self._model_key = model_key
        self._models_dir = models_dir
        self._is_vision = is_vision

    def run(self) -> None:
        try:
            fn = download_vision_model if self._is_vision else download_model
            target = fn(
                self._model_key,
                models_dir=self._models_dir,
                progress_callback=lambda frac, msg: self.progress.emit(float(frac), str(msg)),
            )
            self.succeeded.emit(self._model_key, str(target))
        except Exception as exc:
            self.failed.emit(self._model_key, str(exc))
        finally:
            self.finished.emit()


def _select_combo_data(combo: QComboBox, value: Any, fallback_label: str | None = None) -> None:
    for i in range(combo.count()):
        if combo.itemData(i) == value:
            combo.setCurrentIndex(i)
            return
    if fallback_label is not None:
        combo.addItem(fallback_label, value)
        combo.setCurrentIndex(combo.count() - 1)


def _parse_keywords(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


class SettingsDialog(QDialog):
    """Modal settings dialog with Model, Detection, and Export tabs."""

    def __init__(
        self,
        settings: AppSettings,
        parent: QWidget | None = None,
        models_dir: Path | str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ClipForge Settings")
        self.resize(600, 660)

        self._initial_settings = settings
        self._models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
        self._download_thread: QThread | None = None
        self._download_worker: _ModelDownloadWorker | None = None
        self._vision_download_thread: QThread | None = None
        self._vision_download_worker: _ModelDownloadWorker | None = None
        self._closed = False

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_model_tab(), "Model")
        self.tabs.addTab(self._build_detection_tab(), "Detection")
        self.tabs.addTab(self._build_export_tab(), "Export")

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = self.button_box.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setObjectName("primary")
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.button_box)

        self._load_from_settings(settings)

    # ------------------------------------------------------------------ tab builders
    def _build_model_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        model_group = QGroupBox("Whisper Transcription Model")
        model_layout = QVBoxLayout(model_group)
        model_layout.setSpacing(8)

        self.model_button_group = QButtonGroup(self)
        self.model_radios: dict[str, QRadioButton] = {}
        self.model_status_labels: dict[str, QLabel] = {}

        for key in MODEL_REGISTRY:
            row = QHBoxLayout()
            label_text = _MODEL_LABELS.get(key, MODEL_REGISTRY[key].display_name)
            radio = QRadioButton(label_text)
            radio.setProperty("model_key", key)
            self.model_button_group.addButton(radio)
            self.model_radios[key] = radio

            status_label = QLabel()
            status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.model_status_labels[key] = status_label

            row.addWidget(radio, 1)
            row.addWidget(status_label)
            model_layout.addLayout(row)

        download_row = QHBoxLayout()
        self.download_button = QPushButton("Download Selected Model")
        self.download_button.clicked.connect(self._on_download_clicked)
        self.download_progress = QProgressBar()
        self.download_progress.setRange(0, 100)
        self.download_progress.setValue(0)
        self.download_progress.setVisible(False)
        download_row.addWidget(self.download_button)
        download_row.addWidget(self.download_progress, 1)
        model_layout.addLayout(download_row)

        self.download_status_label = QLabel("")
        self.download_status_label.setWordWrap(True)
        self.download_status_label.setStyleSheet(f"color: {styles.MUTED};")
        model_layout.addWidget(self.download_status_label)

        vision_group = QGroupBox("Vision AI Model (Qwen2.5-VL)")
        vision_layout = QVBoxLayout(vision_group)
        vision_layout.setSpacing(8)

        self.vision_button_group = QButtonGroup(self)
        self.vision_radios: dict[str, QRadioButton] = {}
        self.vision_status_labels: dict[str, QLabel] = {}

        for key, label_text in _VISION_MODEL_OPTIONS:
            row = QHBoxLayout()
            radio = QRadioButton(label_text)
            radio.setProperty("vision_model_key", key)
            radio.toggled.connect(self._update_vision_download_button)
            self.vision_button_group.addButton(radio)
            self.vision_radios[key] = radio

            status_label = QLabel()
            status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.vision_status_labels[key] = status_label

            row.addWidget(radio, 1)
            row.addWidget(status_label)
            vision_layout.addLayout(row)

        vision_download_row = QHBoxLayout()
        self.vision_download_button = QPushButton("Download Vision Model")
        self.vision_download_button.clicked.connect(self._on_vision_download_clicked)
        self.vision_download_progress = QProgressBar()
        self.vision_download_progress.setRange(0, 100)
        self.vision_download_progress.setValue(0)
        self.vision_download_progress.setVisible(False)
        vision_download_row.addWidget(self.vision_download_button)
        vision_download_row.addWidget(self.vision_download_progress, 1)
        vision_layout.addLayout(vision_download_row)

        self.vision_download_status_label = QLabel("")
        self.vision_download_status_label.setWordWrap(True)
        self.vision_download_status_label.setStyleSheet(f"color: {styles.MUTED};")
        vision_layout.addWidget(self.vision_download_status_label)

        device_group = QGroupBox("Compute Device")
        device_form = QFormLayout(device_group)
        self.device_combo = QComboBox()
        for value, label in _DEVICE_OPTIONS:
            self.device_combo.addItem(label, value)
        self.device_combo.currentIndexChanged.connect(self._update_resolved_device_label)

        self.resolved_device_label = QLabel("")
        self.resolved_device_label.setStyleSheet(f"color: {styles.ACCENT_2};")
        device_form.addRow("Preferred device:", self.device_combo)
        device_form.addRow("Resolved device:", self.resolved_device_label)

        layout.addWidget(model_group)
        layout.addWidget(vision_group)
        layout.addWidget(device_group)
        layout.addStretch(1)
        return tab

    def _build_detection_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        top_form = QFormLayout()
        self.montage_mode_combo = QComboBox()
        for value, label in _MONTAGE_MODE_OPTIONS:
            self.montage_mode_combo.addItem(label, value)

        self.min_highlight_score_spin = QDoubleSpinBox()
        self.min_highlight_score_spin.setRange(0.0, 10.0)
        self.min_highlight_score_spin.setSingleStep(0.5)
        self.min_highlight_score_spin.setDecimals(1)
        self.min_highlight_score_spin.setSuffix(" / 10")

        self.language_combo = QComboBox()
        for value, label in _LANGUAGE_OPTIONS:
            self.language_combo.addItem(label, value)

        self.audio_track_combo = QComboBox()
        for value, label in _AUDIO_TRACK_OPTIONS:
            self.audio_track_combo.addItem(label, value)

        top_form.addRow("Montage mode:", self.montage_mode_combo)
        top_form.addRow("Min highlight score:", self.min_highlight_score_spin)
        top_form.addRow("Language mode:", self.language_combo)
        top_form.addRow("Audio track:", self.audio_track_combo)
        layout.addLayout(top_form)

        flags_row = QHBoxLayout()
        self.auto_skip_check = QCheckBox("Auto-skip weak/boring clips")
        self.multi_split_check = QCheckBox("Auto-split multiple highlights per video")
        flags_row.addWidget(self.auto_skip_check)
        flags_row.addWidget(self.multi_split_check)
        flags_row.addStretch(1)
        layout.addLayout(flags_row)

        timing_group = QGroupBox("Highlight Window Timing")
        timing_row = QHBoxLayout(timing_group)

        left_form = QFormLayout()
        self.lead_in_spin = QDoubleSpinBox()
        self.lead_in_spin.setRange(0.0, 30.0)
        self.lead_in_spin.setSingleStep(0.5)
        self.lead_in_spin.setDecimals(2)
        self.lead_in_spin.setSuffix(" s")

        self.tail_spin = QDoubleSpinBox()
        self.tail_spin.setRange(0.0, 30.0)
        self.tail_spin.setSingleStep(0.5)
        self.tail_spin.setDecimals(2)
        self.tail_spin.setSuffix(" s")

        left_form.addRow("Lead-in:", self.lead_in_spin)
        left_form.addRow("Tail:", self.tail_spin)

        right_form = QFormLayout()
        self.min_clip_spin = QDoubleSpinBox()
        self.min_clip_spin.setRange(0.5, 60.0)
        self.min_clip_spin.setSingleStep(0.5)
        self.min_clip_spin.setDecimals(2)
        self.min_clip_spin.setSuffix(" s")

        self.max_clip_spin = QDoubleSpinBox()
        self.max_clip_spin.setRange(1.0, 120.0)
        self.max_clip_spin.setSingleStep(1.0)
        self.max_clip_spin.setDecimals(2)
        self.max_clip_spin.setSuffix(" s")

        right_form.addRow("Min clip:", self.min_clip_spin)
        right_form.addRow("Max clip:", self.max_clip_spin)

        timing_row.addLayout(left_form, 1)
        timing_row.addLayout(right_form, 1)
        layout.addWidget(timing_group)

        kw_row = QHBoxLayout()
        kw_row.setSpacing(10)

        ar_box = QGroupBox("Arabic Keywords (one per line)")
        ar_layout = QVBoxLayout(ar_box)
        self.arabic_keywords_edit = QPlainTextEdit()
        self.arabic_keywords_edit.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.reset_arabic_button = QPushButton("Reset to defaults")
        self.reset_arabic_button.clicked.connect(self._reset_arabic_keywords)
        ar_layout.addWidget(self.arabic_keywords_edit, 1)
        ar_layout.addWidget(self.reset_arabic_button)

        en_box = QGroupBox("English Keywords (one per line)")
        en_layout = QVBoxLayout(en_box)
        self.english_keywords_edit = QPlainTextEdit()
        self.reset_english_button = QPushButton("Reset to defaults")
        self.reset_english_button.clicked.connect(self._reset_english_keywords)
        en_layout.addWidget(self.english_keywords_edit, 1)
        en_layout.addWidget(self.reset_english_button)

        kw_row.addWidget(ar_box, 1)
        kw_row.addWidget(en_box, 1)
        layout.addLayout(kw_row, 1)
        return tab

    def _build_export_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(8)

        self.resolution_combo = QComboBox()
        for value, label in _RESOLUTION_OPTIONS:
            self.resolution_combo.addItem(label, value)

        self.fps_combo = QComboBox()
        for value, label in _FPS_OPTIONS:
            self.fps_combo.addItem(label, value)

        self.transition_combo = QComboBox()
        for value, label in _TRANSITION_OPTIONS:
            self.transition_combo.addItem(label, value)
        self.transition_combo.currentIndexChanged.connect(self._on_transition_changed)

        self.transition_sec_spin = QDoubleSpinBox()
        self.transition_sec_spin.setRange(0.2, 1.0)
        self.transition_sec_spin.setSingleStep(0.05)
        self.transition_sec_spin.setDecimals(2)
        self.transition_sec_spin.setSuffix(" s")

        self.volume_leveling_check = QCheckBox("Enable volume leveling (loudnorm)")

        self.encoder_combo = QComboBox()
        for value, label in _ENCODER_OPTIONS:
            self.encoder_combo.addItem(label, value)

        form.addRow("Resolution:", self.resolution_combo)
        form.addRow("Frame rate:", self.fps_combo)
        form.addRow("Transition:", self.transition_combo)
        form.addRow("Transition duration:", self.transition_sec_spin)
        form.addRow("Audio:", self.volume_leveling_check)
        form.addRow("Video encoder:", self.encoder_combo)

        layout.addLayout(form)
        layout.addStretch(1)
        return tab

    # ------------------------------------------------------------------ state sync
    def _load_from_settings(self, s: AppSettings) -> None:
        radio = self.model_radios.get(s.whisper_model) or self.model_radios.get("large-v3-turbo")
        if radio is not None:
            radio.setChecked(True)
        v_radio = self.vision_radios.get(s.vision_model) or self.vision_radios.get("qwen2.5-vl-3b")
        if v_radio is not None:
            v_radio.setChecked(True)
        self.refresh_model_status()
        self._update_vision_download_button()

        _select_combo_data(self.device_combo, s.compute_device)
        self._update_resolved_device_label()

        _select_combo_data(self.montage_mode_combo, s.montage_mode)
        self.min_highlight_score_spin.setValue(float(s.min_highlight_score))
        self.auto_skip_check.setChecked(bool(s.auto_skip_weak_clips))
        self.multi_split_check.setChecked(bool(s.multi_highlight_split))

        _select_combo_data(self.language_combo, s.language_mode)
        _select_combo_data(self.audio_track_combo, s.audio_track_index)
        self.lead_in_spin.setValue(float(s.lead_in_sec))
        self.tail_spin.setValue(float(s.tail_sec))
        self.min_clip_spin.setValue(float(s.min_clip_sec))
        self.max_clip_spin.setValue(float(s.max_clip_sec))
        self.arabic_keywords_edit.setPlainText("\n".join(s.custom_arabic_keywords))
        self.english_keywords_edit.setPlainText("\n".join(s.custom_english_keywords))

        res = f"{int(s.target_width)}x{int(s.target_height)}"
        _select_combo_data(self.resolution_combo, res, res)
        _select_combo_data(self.fps_combo, int(s.target_fps), f"{int(s.target_fps)} fps")
        _select_combo_data(self.transition_combo, s.transition)
        self.transition_sec_spin.setValue(float(s.transition_sec))
        self._on_transition_changed()
        self.volume_leveling_check.setChecked(bool(s.volume_leveling))
        _select_combo_data(self.encoder_combo, s.encoder, s.encoder)

    def selected_model_key(self) -> str:
        for key, radio in self.model_radios.items():
            if radio.isChecked():
                return key
        return "large-v3-turbo"

    def selected_vision_model_key(self) -> str:
        for key, radio in self.vision_radios.items():
            if radio.isChecked():
                return key
        return "qwen2.5-vl-3b"

    def refresh_model_status(self) -> None:
        """Re-check local disk for installed Whisper and Vision models and update status labels."""
        for key, label in self.model_status_labels.items():
            if is_model_downloaded(key, models_dir=self._models_dir):
                label.setText("Installed")
                label.setStyleSheet(f"color: {styles.SUCCESS}; font-weight: 600;")
            else:
                label.setText("Not downloaded")
                label.setStyleSheet(f"color: {styles.MUTED};")

        for key, label in self.vision_status_labels.items():
            if key == "none" or key not in VISION_MODEL_REGISTRY:
                label.setText("No download")
                label.setStyleSheet(f"color: {styles.MUTED};")
            elif is_vision_model_downloaded(key, models_dir=self._models_dir):
                label.setText("Installed")
                label.setStyleSheet(f"color: {styles.SUCCESS}; font-weight: 600;")
            else:
                label.setText("Not downloaded")
                label.setStyleSheet(f"color: {styles.MUTED};")

    def get_settings(self) -> AppSettings:
        """Return a new AppSettings copy reflecting the current dialog controls."""
        res_data = str(self.resolution_combo.currentData() or "1920x1080")
        width_str, height_str = res_data.split("x", 1)
        width, height = int(width_str), int(height_str)
        return AppSettings(
            whisper_model=self.selected_model_key(),
            vision_model=self.selected_vision_model_key(),
            montage_mode=str(self.montage_mode_combo.currentData() or "balanced"),
            min_highlight_score=round(float(self.min_highlight_score_spin.value()), 2),
            auto_skip_weak_clips=bool(self.auto_skip_check.isChecked()),
            multi_highlight_split=bool(self.multi_split_check.isChecked()),
            language_mode=str(self.language_combo.currentData()),
            compute_device=str(self.device_combo.currentData()),
            audio_track_index=self.audio_track_combo.currentData(),
            lead_in_sec=round(float(self.lead_in_spin.value()), 2),
            tail_sec=round(float(self.tail_spin.value()), 2),
            min_clip_sec=round(float(self.min_clip_spin.value()), 2),
            max_clip_sec=round(float(self.max_clip_spin.value()), 2),
            custom_arabic_keywords=_parse_keywords(self.arabic_keywords_edit.toPlainText()),
            custom_english_keywords=_parse_keywords(self.english_keywords_edit.toPlainText()),
            target_width=int(width),
            target_height=int(height),
            target_fps=int(self.fps_combo.currentData()),
            transition=str(self.transition_combo.currentData()),
            transition_sec=round(float(self.transition_sec_spin.value()), 2),
            volume_leveling=bool(self.volume_leveling_check.isChecked()),
            encoder=str(self.encoder_combo.currentData()),
        )

    # ------------------------------------------------------------------ slots
    def _update_resolved_device_label(self) -> None:
        preferred = str(self.device_combo.currentData() or "auto")
        try:
            device, compute_type = resolve_device_and_compute_type(preferred)
            self.resolved_device_label.setText(f"{device.upper()} ({compute_type})")
        except Exception as exc:
            self.resolved_device_label.setText(f"Unavailable ({exc})")

    def _on_transition_changed(self) -> None:
        is_hard = self.transition_combo.currentData() == "hard_cut"
        self.transition_sec_spin.setEnabled(not is_hard)

    def _reset_arabic_keywords(self) -> None:
        self.arabic_keywords_edit.setPlainText("\n".join(DEFAULT_ARABIC_KEYWORDS))

    def _reset_english_keywords(self) -> None:
        self.english_keywords_edit.setPlainText("\n".join(DEFAULT_ENGLISH_KEYWORDS))

    def _on_download_clicked(self) -> None:
        if self._download_thread is not None and self._download_thread.isRunning():
            return
        model_key = self.selected_model_key()
        self.download_button.setEnabled(False)
        self.download_progress.setVisible(True)
        self.download_progress.setValue(0)
        self.download_status_label.setText(f"Starting download for {model_key}...")
        self.download_status_label.setStyleSheet(f"color: {styles.ACCENT_2};")

        thread = QThread()
        worker = _ModelDownloadWorker(model_key, self._models_dir)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.progress.connect(self._on_download_progress)
        worker.succeeded.connect(self._on_download_succeeded)
        worker.failed.connect(self._on_download_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda t=thread: _release_active_download(t))
        thread.finished.connect(self._on_download_thread_finished)
        thread.finished.connect(thread.deleteLater)

        self._download_thread = thread
        self._download_worker = worker
        _ACTIVE_DOWNLOADS[thread] = worker
        thread.start()

    def _on_download_progress(self, fraction: float, message: str) -> None:
        if self._closed:
            return
        pct = max(0, min(100, int(round(fraction * 100))))
        self.download_progress.setValue(pct)
        self.download_status_label.setText(message)

    def _on_download_succeeded(self, model_key: str, _target: str) -> None:
        if self._closed:
            return
        self.download_progress.setValue(100)
        self.download_button.setEnabled(True)
        self.download_status_label.setText(f"Downloaded '{model_key}' successfully.")
        self.download_status_label.setStyleSheet(f"color: {styles.SUCCESS};")
        self.refresh_model_status()

    def _on_download_failed(self, model_key: str, error: str) -> None:
        if self._closed:
            return
        self.download_button.setEnabled(True)
        self.download_status_label.setText(f"Download failed for '{model_key}': {error}")
        self.download_status_label.setStyleSheet(f"color: {styles.DANGER};")

    def _on_download_thread_finished(self) -> None:
        if not self._closed:
            self._download_thread = None
            self._download_worker = None

    def _update_vision_download_button(self) -> None:
        running = (
            self._vision_download_thread is not None
            and self._vision_download_thread.isRunning()
        )
        key = self.selected_vision_model_key()
        self.vision_download_button.setEnabled(not running and key != "none")

    def _on_vision_download_clicked(self) -> None:
        if (
            self._vision_download_thread is not None
            and self._vision_download_thread.isRunning()
        ):
            return
        model_key = self.selected_vision_model_key()
        if model_key == "none":
            return
        self.vision_download_button.setEnabled(False)
        self.vision_download_progress.setVisible(True)
        self.vision_download_progress.setValue(0)
        self.vision_download_status_label.setText(f"Starting download for {model_key}...")
        self.vision_download_status_label.setStyleSheet(f"color: {styles.ACCENT_2};")

        thread = QThread()
        worker = _ModelDownloadWorker(model_key, self._models_dir, is_vision=True)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.progress.connect(self._on_vision_download_progress)
        worker.succeeded.connect(self._on_vision_download_succeeded)
        worker.failed.connect(self._on_vision_download_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda t=thread: _release_active_download(t))
        thread.finished.connect(self._on_vision_download_thread_finished)
        thread.finished.connect(thread.deleteLater)

        self._vision_download_thread = thread
        self._vision_download_worker = worker
        _ACTIVE_DOWNLOADS[thread] = worker
        thread.start()

    def _on_vision_download_progress(self, fraction: float, message: str) -> None:
        if self._closed:
            return
        pct = max(0, min(100, int(round(fraction * 100))))
        self.vision_download_progress.setValue(pct)
        self.vision_download_status_label.setText(message)

    def _on_vision_download_succeeded(self, model_key: str, _target: str) -> None:
        if self._closed:
            return
        self.vision_download_progress.setValue(100)
        self.vision_download_status_label.setText(f"Downloaded '{model_key}' successfully.")
        self.vision_download_status_label.setStyleSheet(f"color: {styles.SUCCESS};")
        self.refresh_model_status()
        self._update_vision_download_button()

    def _on_vision_download_failed(self, model_key: str, error: str) -> None:
        if self._closed:
            return
        self.vision_download_status_label.setText(f"Download failed for '{model_key}': {error}")
        self.vision_download_status_label.setStyleSheet(f"color: {styles.DANGER};")
        self._update_vision_download_button()

    def _on_vision_download_thread_finished(self) -> None:
        if not self._closed:
            self._vision_download_thread = None
            self._vision_download_worker = None
            self._update_vision_download_button()

    def _detach_download_signals(self) -> None:
        self._closed = True
        for worker, slots in (
            (
                self._download_worker,
                (
                    self._on_download_progress,
                    self._on_download_succeeded,
                    self._on_download_failed,
                ),
            ),
            (
                self._vision_download_worker,
                (
                    self._on_vision_download_progress,
                    self._on_vision_download_succeeded,
                    self._on_vision_download_failed,
                ),
            ),
        ):
            if worker is not None:
                for sig, slot in zip(
                    (worker.progress, worker.succeeded, worker.failed), slots
                ):
                    try:
                        sig.disconnect(slot)
                    except (RuntimeError, TypeError):
                        pass
        for thread, slot in (
            (self._download_thread, self._on_download_thread_finished),
            (self._vision_download_thread, self._on_vision_download_thread_finished),
        ):
            if thread is not None:
                try:
                    thread.finished.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self._download_thread = None
        self._download_worker = None
        self._vision_download_thread = None
        self._vision_download_worker = None

    def done(self, result: int) -> None:  # noqa: D102
        self._detach_download_signals()
        super().done(result)


__all__ = ["SettingsDialog"]
