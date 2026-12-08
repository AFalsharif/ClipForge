"""Mono 16kHz WAV extraction via bundled FFmpeg and waveform envelope computation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

from app.media.ffmpeg_utils import get_ffmpeg_path, probe_clip


def _subprocess_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kwargs


def extract_mono_wav(
    file_path: str | Path,
    out_wav: str | Path,
    audio_track: int | None = None,
    sample_rate: int = 16000,
) -> Path | None:
    """Extract a single audio track from a media clip to mono 16-bit PCM WAV.

    Probes audio streams first using bundled ffprobe. If the clip contains no
    audio streams, returns ``None`` cleanly without creating ``out_wav``.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    src = Path(file_path)
    meta = probe_clip(src)
    audio_streams = meta.get("audio_streams") or []
    if not audio_streams:
        return None

    requested_track = 0 if audio_track is None else int(audio_track)
    track_index = max(0, min(requested_track, len(audio_streams) - 1))

    dst = Path(out_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_path()

    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-map",
        f"0:a:{track_index}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, check=False, **_subprocess_kwargs())
    if proc.returncode != 0 or not dst.is_file():
        stderr_text = (proc.stderr or "").strip()
        raise RuntimeError(
            f"Failed to extract audio from '{src}' (track {track_index}, exit {proc.returncode}): {stderr_text}"
        )

    return dst


def compute_waveform(wav_path: str | Path, num_bins: int = 400) -> list[float]:
    """Compute a normalized [0.0 .. 1.0] peak amplitude waveform envelope from a WAV file."""
    if num_bins <= 0:
        return []

    target = Path(wav_path)
    if not target.is_file():
        raise FileNotFoundError(f"WAV file not found: '{target}'")

    _sample_rate, data = wavfile.read(str(target))
    if data.size == 0:
        return [0.0] * num_bins

    # Convert to float64 before abs() to avoid int16 overflow on -32768.
    samples = np.abs(data.astype(np.float64, copy=False))
    if samples.ndim > 1:
        samples = samples.max(axis=1)

    if samples.size == 0:
        return [0.0] * num_bins

    overall_peak = float(samples.max())
    if overall_peak <= 0.0 or not np.isfinite(overall_peak):
        return [0.0] * num_bins

    if samples.size >= num_bins:
        edges = np.linspace(0, samples.size, num_bins + 1, dtype=np.int64)
        peaks = np.maximum.reduceat(samples, edges[:-1])
    else:
        indices = np.linspace(0, samples.size - 1, num_bins).astype(np.int64)
        peaks = samples[indices]

    normalized = np.clip(peaks / overall_peak, 0.0, 1.0)
    return [float(val) for val in normalized]


__all__ = [
    "extract_mono_wav",
    "compute_waveform",
]
