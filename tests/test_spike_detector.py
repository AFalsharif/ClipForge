"""Unit tests for audio spike detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from app.ml.spike_detector import AudioSpike, detect_audio_spikes


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    wavfile.write(str(path), sample_rate, pcm)
    return path


def test_detect_audio_spikes_finds_burst_at_12s(tmp_path: Path) -> None:
    sr = 16000
    duration = 20.0
    t = np.arange(int(sr * duration), dtype=np.float64) / sr

    # Quiet ambient baseline + sharp loud burst centered at t=12.0s (11.75s .. 12.25s)
    signal = 0.02 * np.sin(2.0 * np.pi * 220.0 * t)
    burst_mask = (t >= 11.75) & (t <= 12.25)
    signal[burst_mask] += 0.65 * np.sin(2.0 * np.pi * 880.0 * t[burst_mask])

    wav_path = _write_pcm16_wav(tmp_path / "burst_12s.wav", signal, sr)
    spikes = detect_audio_spikes(wav_path)

    assert len(spikes) >= 1
    top = spikes[0]
    assert isinstance(top, AudioSpike)
    assert abs(top.time - 12.0) <= 0.35
    assert top.z_score >= 2.0
    assert top.score > 0.0
    assert top.rms > 0.2


def test_detect_audio_spikes_merges_nearby_and_sorts_by_score(tmp_path: Path) -> None:
    sr = 16000
    duration = 25.0
    t = np.arange(int(sr * duration), dtype=np.float64) / sr

    signal = 0.015 * np.sin(2.0 * np.pi * 200.0 * t)
    # Moderate burst at t=5.0s
    m1 = (t >= 4.8) & (t <= 5.2)
    signal[m1] += 0.30 * np.sin(2.0 * np.pi * 600.0 * t[m1])
    # Double burst near t=15.0s & 15.8s (within 2.0s merge window -> should merge into 1)
    m2a = (t >= 14.8) & (t <= 15.2)
    m2b = (t >= 15.6) & (t <= 16.0)
    signal[m2a] += 0.80 * np.sin(2.0 * np.pi * 900.0 * t[m2a])
    signal[m2b] += 0.55 * np.sin(2.0 * np.pi * 900.0 * t[m2b])

    wav_path = _write_pcm16_wav(tmp_path / "multi_burst.wav", signal, sr)
    spikes = detect_audio_spikes(wav_path, merge_distance_sec=2.0)

    assert len(spikes) == 2
    # Highest burst (15.0s) ranked first
    assert abs(spikes[0].time - 15.0) <= 0.35
    assert abs(spikes[1].time - 5.0) <= 0.35
    assert spikes[0].score > spikes[1].score


def test_detect_audio_spikes_steady_loud_tone_has_zero_false_spikes(
    tmp_path: Path,
) -> None:
    sr = 16000
    duration = 10.0
    t = np.arange(int(sr * duration), dtype=np.float64) / sr

    # Test both exact-period (440 Hz) and non-integer-period (443 Hz) constant loud tones
    for freq in (440.0, 443.0):
        signal = 0.6 * np.sin(2.0 * np.pi * freq * t)
        wav_path = _write_pcm16_wav(tmp_path / f"steady_{int(freq)}.wav", signal, sr)
        spikes = detect_audio_spikes(wav_path)
        assert spikes == [], f"Expected zero false spikes for steady {freq}Hz tone"


def test_detect_audio_spikes_silent_wav_returns_empty(tmp_path: Path) -> None:
    sr = 16000
    signal = np.zeros(sr * 5, dtype=np.float64)
    wav_path = _write_pcm16_wav(tmp_path / "silent.wav", signal, sr)
    assert detect_audio_spikes(wav_path) == []


def test_detect_audio_spikes_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        detect_audio_spikes(tmp_path / "does_not_exist.wav")
