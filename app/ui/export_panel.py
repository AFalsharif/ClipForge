"""Export settings + progress panel."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.config import AppSettings
from app.media.exporter import ExportConfig

RESOLUTIONS: list[tuple[str, int, int]] = [
    ("1080p (1920×1080)", 1920, 1080),
    ("720p (1280×720)", 1280, 720),
    ("1440p (2560×1440)", 2560, 1440),
    ("4K (3840×2160)", 3840, 2160),
    ("Vertical 1080×1920", 1080, 1920),
]
FPS_OPTIONS: list[int] = [30, 60, 120]
TRANSITIONS: list[tuple[str, str]] = [
    ("Crossfade", "crossfade"),
    ("Fade through black", "fade_black"),
    ("Hard cut", "hard_cut"),
]
ENCODERS: list[tuple[str, str]] = [
    ("Auto (best available)", "auto"),
    ("NVIDIA NVENC", "h264_nvenc"),
    ("AMD AMF", "h264_amf"),
    ("Intel Quick Sync", "h264_qsv"),
    ("CPU (libx264)", "libx264"),
]


def _format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(seconds, 60.0)
    return f"{int(m)}:{s:04.1f}"


class ExportPanel(QWidget):
    """Controls mirroring AppSettings export fields, plus export progress."""

    export_requested = Signal()
    cancel_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_output: Path | None = None
        self._busy = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        title = QLabel("Export")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self.resolution_combo = QComboBox()
        for label, w, h in RESOLUTIONS:
            self.resolution_combo.addItem(label, (w, h))
        form.addRow("Resolution", self.resolution_combo)

        self.fps_combo = QComboBox()
        for fps in FPS_OPTIONS:
            self.fps_combo.addItem(f"{fps} fps", fps)
        form.addRow("Frame rate", self.fps_combo)

        self.transition_combo = QComboBox()
        for label, key in TRANSITIONS:
            self.transition_combo.addItem(label, key)
        form.addRow("Transition", self.transition_combo)

        self.transition_spin = QDoubleSpinBox()
        self.transition_spin.setRange(0.0, 2.0)
        self.transition_spin.setSingleStep(0.05)
        self.transition_spin.setDecimals(2)
        self.transition_spin.setSuffix(" s")
        form.addRow("Transition length", self.transition_spin)

        self.volume_check = QCheckBox("Level volume (loudnorm)")
        form.addRow("", self.volume_check)

        self.encoder_combo = QComboBox()
        for label, key in ENCODERS:
            self.encoder_combo.addItem(label, key)
        form.addRow("Encoder", self.encoder_combo)

        layout.addLayout(form)

        self.summary_label = QLabel()
        self.summary_label.setObjectName("summaryLabel")
        layout.addWidget(self.summary_label)

        self.export_button = QPushButton("Export Montage")
        self.export_button.setObjectName("primaryButton")
        self.export_button.setProperty("primary", True)
        self.export_button.setMinimumHeight(44)
        self.export_button.clicked.connect(self.export_requested.emit)
        layout.addWidget(self.export_button)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("")
        self.status_label.setObjectName("mutedLabel")
        self.status_label.setProperty("muted", True)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        row = QHBoxLayout()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("dangerButton")
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        row.addWidget(self.cancel_button)
        self.open_folder_button = QPushButton("Open Output Folder")
        self.open_folder_button.clicked.connect(self.open_output_folder)
        row.addWidget(self.open_folder_button)
        layout.addLayout(row)
        layout.addStretch(1)

        self.transition_combo.currentIndexChanged.connect(self._sync_transition_enabled)
        self.load_from_settings(AppSettings())
        self.set_summary(0, 0.0)
        self.set_busy(False)
        self.open_folder_button.setEnabled(False)

    # ------------------------------------------------------------ settings
    @staticmethod
    def _select_data(combo: QComboBox, value) -> bool:
        for i in range(combo.count()):
            if combo.itemData(i) == value:
                combo.setCurrentIndex(i)
                return True
        return False

    def load_from_settings(self, s: AppSettings) -> None:
        res = (int(s.target_width), int(s.target_height))
        if not self._select_data(self.resolution_combo, res):
            self.resolution_combo.addItem(f"Custom ({res[0]}×{res[1]})", res)
            self.resolution_combo.setCurrentIndex(self.resolution_combo.count() - 1)
        fps = int(s.target_fps)
        if not self._select_data(self.fps_combo, fps):
            self.fps_combo.addItem(f"{fps} fps", fps)
            self.fps_combo.setCurrentIndex(self.fps_combo.count() - 1)
        if not self._select_data(self.transition_combo, s.transition):
            self._select_data(self.transition_combo, "crossfade")
        self.transition_spin.setValue(float(s.transition_sec))
        self.volume_check.setChecked(bool(s.volume_leveling))
        if not self._select_data(self.encoder_combo, s.encoder):
            self._select_data(self.encoder_combo, "auto")
        self._sync_transition_enabled()

    def apply_to_settings(self, s: AppSettings) -> AppSettings:
        w, h = self.resolution_combo.currentData()
        s.target_width = int(w)
        s.target_height = int(h)
        s.target_fps = int(self.fps_combo.currentData())
        s.transition = str(self.transition_combo.currentData())
        s.transition_sec = float(self.transition_spin.value())
        s.volume_leveling = bool(self.volume_check.isChecked())
        s.encoder = str(self.encoder_combo.currentData())
        return s

    def export_config(self) -> ExportConfig:
        w, h = self.resolution_combo.currentData()
        return ExportConfig(
            width=int(w),
            height=int(h),
            fps=int(self.fps_combo.currentData()),
            transition=str(self.transition_combo.currentData()),
            transition_sec=float(self.transition_spin.value()),
            volume_leveling=bool(self.volume_check.isChecked()),
            encoder=str(self.encoder_combo.currentData()),
        )

    def set_available_encoders(self, encoders: list[str]) -> None:
        """Mark undetected hardware encoders as unavailable in the combo."""
        available = set(encoders) | {"auto", "libx264"}
        for i in range(self.encoder_combo.count()):
            key = self.encoder_combo.itemData(i)
            label = next((lbl for lbl, k in ENCODERS if k == key), str(key))
            if key not in available:
                self.encoder_combo.setItemText(i, f"{label} (not detected)")
            else:
                self.encoder_combo.setItemText(i, label)

    # ------------------------------------------------------------- status
    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self.export_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        for w in (
            self.resolution_combo,
            self.fps_combo,
            self.transition_combo,
            self.volume_check,
            self.encoder_combo,
        ):
            w.setEnabled(not busy)
        self.transition_spin.setEnabled(not busy and self._transition_uses_duration())
        if busy:
            self.progress_bar.setValue(0)

    def is_busy(self) -> bool:
        return self._busy

    def set_progress(self, fraction: float, message: str = "") -> None:
        frac = max(0.0, min(1.0, float(fraction)))
        self.progress_bar.setValue(int(round(frac * 1000)))
        self.status_label.setText(message)

    def set_summary(self, count: int, seconds: float) -> None:
        noun = "clip" if count == 1 else "clips"
        self.summary_label.setText(
            f"{count} kept {noun} · total {_format_duration(seconds)}"
        )
        if not self._busy:
            self.export_button.setEnabled(True)

    def set_last_output(self, path: str | Path | None) -> None:
        self._last_output = Path(path) if path else None
        self.open_folder_button.setEnabled(self._last_output is not None)
        if self._last_output is not None:
            self.status_label.setText(f"Saved: {self._last_output}")

    def last_output(self) -> Path | None:
        return self._last_output

    def open_output_folder(self) -> None:
        if self._last_output is None:
            return
        folder = self._last_output.parent
        if folder.is_dir() and hasattr(os, "startfile"):
            os.startfile(str(folder))  # type: ignore[attr-defined]

    # ----------------------------------------------------------- internals
    def _transition_uses_duration(self) -> bool:
        return self.transition_combo.currentData() != "hard_cut"

    def _sync_transition_enabled(self) -> None:
        self.transition_spin.setEnabled(not self._busy and self._transition_uses_duration())


__all__ = ["ExportPanel"]
