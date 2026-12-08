"""Typed data models for clips, audio tracks, transcripts, and highlight candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AudioStreamInfo:
    """Metadata for a single audio stream inside a media container."""

    index: int
    audio_index: int
    codec_name: str = ""
    channels: int = 0
    sample_rate: int = 0
    language: str | None = None
    title: str | None = None
    bitrate: int | None = None


@dataclass
class TranscriptSegment:
    """A timestamped speech segment transcribed from a clip's audio track."""

    start: float
    end: float
    text: str
    language: str | None = None
    confidence: float | None = None


@dataclass
class VisualEvent:
    """A timestamped visual, OCR, or VLM event detected inside a clip."""

    time: float
    kind: str
    score: float
    label: str = ""


@dataclass
class HighlightCandidate:
    """A candidate highlight window discovered via audio/speech scoring."""

    start: float
    end: float
    score: float
    peak_time: float | None = None
    reasons: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)
    category: str = "highlight"
    summary: str = ""
    vlm_verified: bool = False


@dataclass
class ClipItem:
    """Represents an imported gameplay clip and its analysis/trim state."""

    id: str
    file_path: Path
    filename: str = ""
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    audio_streams: list[AudioStreamInfo] = field(default_factory=list)
    selected_audio_track: int | None = None
    thumbnail_path: Path | None = None
    waveform: list[float] = field(default_factory=list)
    spike_times: list[float] = field(default_factory=list)
    transcript: list[TranscriptSegment] = field(default_factory=list)
    candidates: list[HighlightCandidate] = field(default_factory=list)
    trim_start: float = 0.0
    trim_end: float = 0.0
    keep: bool = True
    status: str = "pending"
    error_message: str | None = None
    source_group_id: str = ""
    segment_index: int = 1
    visual_events: list[VisualEvent] = field(default_factory=list)
    active_score: float | None = None
    active_reason: str = ""
    auto_skipped: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.file_path, Path):
            self.file_path = Path(self.file_path)
        if not self.filename:
            self.filename = self.file_path.name
        if self.thumbnail_path is not None and not isinstance(self.thumbnail_path, Path):
            self.thumbnail_path = Path(self.thumbnail_path)


__all__ = [
    "AudioStreamInfo",
    "TranscriptSegment",
    "VisualEvent",
    "HighlightCandidate",
    "ClipItem",
]
