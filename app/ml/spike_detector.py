"""Audio energy spike detection using sliding-window RMS and robust MAD baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# Minimum absolute RMS amplitude to count as a meaningful burst (~ -36 dBFS).
_MIN_SPIKE_RMS: float = 0.015
# Minimum robust standard deviation floor to prevent divide-by-zero or tiny-ripple false triggers.
_MIN_STD_FLOOR: float = 0.01
# Relative floor (5% of median RMS) so steady loud constant tones produce zero false spikes.
_RELATIVE_STD_FLOOR: float = 0.05


@dataclass
class AudioSpike:
    """A detected audio loudness spike in a clip."""

    time: float
    score: float
    rms: float
    z_score: float


def _load_mono_float(wav_path: Path) -> tuple[int, np.ndarray]:
    """Read a WAV file and convert it to a 1D float64 array normalized to [-1.0, 1.0]."""
    sample_rate, data = wavfile.read(str(wav_path))
    if sample_rate <= 0 or data.size == 0:
        return int(sample_rate), np.empty(0, dtype=np.float64)

    if data.dtype == np.int16:
        samples = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        samples = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        samples = (data.astype(np.float64) - 128.0) / 128.0
    else:
        samples = data.astype(np.float64)

    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)

    return int(sample_rate), samples


def detect_audio_spikes(
    wav_path: str | Path,
    window_sec: float = 0.25,
    hop_sec: float = 0.10,
    min_z_score: float = 2.0,
    merge_distance_sec: float = 2.0,
    top_k: int = 10,
) -> list[AudioSpike]:
    """Detect loudness spikes in a PCM WAV file using sliding-window RMS and median/MAD.

    Returns up to ``top_k`` merged spikes sorted by ``score`` descending.
    """
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"WAV file not found: '{path}'")

    if top_k <= 0 or window_sec <= 0.0 or hop_sec <= 0.0:
        return []

    sample_rate, samples = _load_mono_float(path)
    if sample_rate <= 0 or samples.size == 0:
        return []

    win_samples = max(1, int(round(window_sec * sample_rate)))
    hop_samples = max(1, int(round(hop_sec * sample_rate)))

    if samples.size < win_samples:
        return []

    # Fast O(N) sliding-window RMS via cumulative sum of squared samples
    sq = samples * samples
    cumsum = np.empty(sq.size + 1, dtype=np.float64)
    cumsum[0] = 0.0
    np.cumsum(sq, out=cumsum[1:])

    starts = np.arange(0, samples.size - win_samples + 1, hop_samples)
    if starts.size == 0:
        return []

    mean_sq = np.maximum(0.0, (cumsum[starts + win_samples] - cumsum[starts]) / win_samples)
    rms_values = np.sqrt(mean_sq)

    # Silence guard
    if float(np.max(rms_values)) < _MIN_SPIKE_RMS:
        return []

    median_rms = float(np.median(rms_values))
    mad = float(np.median(np.abs(rms_values - median_rms)))
    robust_std = max(
        1.4826 * mad,
        _MIN_STD_FLOOR,
        _RELATIVE_STD_FLOOR * median_rms,
    )

    z_scores = (rms_values - median_rms) / robust_std
    times = (starts + (win_samples * 0.5)) / float(sample_rate)

    candidate_mask = (z_scores >= min_z_score) & (rms_values >= _MIN_SPIKE_RMS)
    candidate_indices = np.flatnonzero(candidate_mask)
    if candidate_indices.size == 0:
        return []

    candidates: list[AudioSpike] = []
    for idx in candidate_indices:
        rms_val = float(rms_values[idx])
        z_val = float(z_scores[idx])
        score_val = z_val * (1.0 + rms_val)
        candidates.append(
            AudioSpike(
                time=round(float(times[idx]), 3),
                score=round(score_val, 4),
                rms=round(rms_val, 6),
                z_score=round(z_val, 4),
            )
        )

    # Non-maximum suppression: merge spikes within merge_distance_sec, keeping highest score
    candidates.sort(key=lambda s: (-s.score, -s.rms, s.time))
    merged: list[AudioSpike] = []
    for spike in candidates:
        if all(abs(spike.time - kept.time) >= merge_distance_sec for kept in merged):
            merged.append(spike)
            if len(merged) >= top_k:
                break

    return merged


__all__ = ["AudioSpike", "detect_audio_spikes"]
