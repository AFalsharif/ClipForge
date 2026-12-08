"""Video preview widget wrapping QMediaPlayer with compact transport controls."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
    os.environ.setdefault("QT_MEDIA_BACKEND", "windows")

try:  # multimedia may be unavailable on some systems; degrade gracefully
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
    from PySide6.QtMultimediaWidgets import QVideoWidget

    _HAS_MULTIMEDIA = True
except Exception:  # pragma: no cover - environment dependent
    QAudioOutput = QMediaPlayer = QVideoWidget = None  # type: ignore[assignment,misc]
    _HAS_MULTIMEDIA = False


def _fmt(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 60:02d}:{sec % 60:02d}"


class VideoPlayer(QWidget):
    """Video player with play/pause, jump-to-highlight, loop and volume controls."""

    position_changed = Signal(float)
    duration_changed = Signal(float)
    playing_changed = Signal(bool)
    error_occurred = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._duration = 0.0
        self._position = 0.0
        self._loop_start: float | None = None
        self._loop_end: float | None = None
        self._loop_enabled = False
        self._playing = False
        self._source: Path | None = None

        self._player = None
        self._audio = None
        if _HAS_MULTIMEDIA:
            try:
                self._player = QMediaPlayer(self)
                self._audio = QAudioOutput(self)
                self._player.setAudioOutput(self._audio)
                self.video_widget: QWidget = QVideoWidget(self)
                self._player.setVideoOutput(self.video_widget)
            except Exception:  # pragma: no cover
                self._player = None
                self.video_widget = QWidget(self)
        else:  # pragma: no cover
            self.video_widget = QWidget(self)
        self.video_widget.setMinimumSize(320, 180)
        self.video_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.video_widget.setStyleSheet("background-color: black;")

        # controls
        self.play_button = QPushButton("Play", self)
        self.play_button.clicked.connect(self.toggle_play)
        self.jump_button = QPushButton("Jump to highlight", self)
        self.jump_button.clicked.connect(self.jump_to_highlight)
        self.jump_button.setEnabled(False)
        self.loop_button = QPushButton("Loop highlight", self)
        self.loop_button.setCheckable(True)
        self.loop_button.toggled.connect(self._on_loop_toggled)
        self.time_label = QLabel("00:00 / 00:00", self)
        self.time_label.setMinimumWidth(90)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(80)
        self.volume_slider.setMaximumWidth(110)
        self.volume_slider.valueChanged.connect(self._on_volume)
        self._on_volume(80)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.play_button)
        row.addWidget(self.jump_button)
        row.addWidget(self.loop_button)
        row.addStretch(1)
        row.addWidget(self.time_label)
        row.addWidget(QLabel("Vol", self))
        row.addWidget(self.volume_slider)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.video_widget, 1)
        lay.addLayout(row)

        if self._player is not None:
            self._player.positionChanged.connect(self._on_position)
            self._player.durationChanged.connect(self._on_duration)
            self._player.playbackStateChanged.connect(self._on_state)
            self._player.errorOccurred.connect(self._on_error)

    # ------------------------------------------------------------------ API
    def load(self, path: str | Path) -> None:
        self.stop()
        self._duration = 0.0
        self._position = 0.0
        self._update_label()
        try:
            p = Path(path)
        except TypeError:
            self.error_occurred.emit(f"Invalid path: {path!r}")
            return
        if not p.is_file():
            self._source = None
            if self._player is not None:
                self._player.setSource(QUrl())
            self.error_occurred.emit(f"File not found: {p}")
            return
        if self._player is None:
            self.error_occurred.emit("Multimedia backend unavailable")
            return
        self._source = p
        try:
            self._player.setSource(QUrl.fromLocalFile(str(p.resolve())))
        except Exception as exc:  # pragma: no cover
            self.error_occurred.emit(f"Failed to load media: {exc}")

    def source(self) -> Path | None:
        return self._source

    def play(self) -> None:
        if self._player is None or self._source is None:
            return
        try:
            self._player.play()
        except Exception as exc:  # pragma: no cover
            self.error_occurred.emit(str(exc))

    def pause(self) -> None:
        if self._player is not None:
            self._player.pause()

    def toggle_play(self) -> None:
        if self.is_playing():
            self.pause()
        else:
            self.play()

    def stop(self) -> None:
        if self._player is not None:
            self._player.stop()

    def clear(self) -> None:
        self.stop()
        self._source = None
        self._duration = 0.0
        self._position = 0.0
        if self._player is not None:
            self._player.setSource(QUrl())
        self._update_label()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self.clear()
        super().closeEvent(event)

    def seek(self, sec: float) -> None:
        sec = max(0.0, float(sec))
        if self._duration > 0:
            sec = min(sec, self._duration)
        self._position = sec
        if self._player is not None:
            self._player.setPosition(int(round(sec * 1000)))
        self._update_label()

    def position_sec(self) -> float:
        if self._player is not None:
            return self._player.position() / 1000.0
        return self._position

    def duration_sec(self) -> float:
        return self._duration

    def set_loop_range(self, start: float | None, end: float | None) -> None:
        if start is None or end is None or end <= start:
            self._loop_start = self._loop_end = None
        else:
            self._loop_start, self._loop_end = float(start), float(end)
        self.jump_button.setEnabled(self._loop_start is not None)

    def loop_range(self) -> tuple[float | None, float | None]:
        return (self._loop_start, self._loop_end)

    def set_loop_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self._loop_enabled = enabled
        if self.loop_button.isChecked() != enabled:
            self.loop_button.blockSignals(True)
            self.loop_button.setChecked(enabled)
            self.loop_button.blockSignals(False)

    def is_loop_enabled(self) -> bool:
        return self._loop_enabled

    def is_playing(self) -> bool:
        return self._playing

    def jump_to_highlight(self) -> None:
        if self._loop_start is None:
            return
        self.seek(self._loop_start)
        self.play()

    # -------------------------------------------------------------- private
    def _on_loop_toggled(self, checked: bool) -> None:
        self._loop_enabled = bool(checked)

    def _on_volume(self, value: int) -> None:
        if self._audio is not None:
            self._audio.setVolume(max(0, min(100, value)) / 100.0)

    def _on_position(self, ms: int) -> None:
        self._position = ms / 1000.0
        if (
            self._loop_enabled
            and self._loop_start is not None
            and self._loop_end is not None
            and self._position >= self._loop_end
        ):
            self.seek(self._loop_start)
            self.position_changed.emit(self._loop_start)
            return
        self._update_label()
        self.position_changed.emit(self._position)

    def _on_duration(self, ms: int) -> None:
        self._duration = max(0.0, ms / 1000.0)
        self._update_label()
        self.duration_changed.emit(self._duration)

    def _on_state(self, state) -> None:  # noqa: ANN001
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play_button.setText("Pause" if playing else "Play")
        if playing != self._playing:
            self._playing = playing
            self.playing_changed.emit(playing)

    def _on_error(self, error, error_string: str = "") -> None:  # noqa: ANN001
        if self._player is not None and error == QMediaPlayer.Error.NoError:
            return
        self.error_occurred.emit(error_string or f"Media error: {error}")

    def _update_label(self) -> None:
        self.time_label.setText(f"{_fmt(self._position)} / {_fmt(self._duration)}")


__all__ = ["VideoPlayer"]
