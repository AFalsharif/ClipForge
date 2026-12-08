"""Unit tests for v2 highlight scoring, dynamic windowing, VLM refinement, and segment splitting."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from app.config import AppSettings
from app.ml.highlight_finder import (
    analyze_clip,
    analyze_clip_segments,
    find_highlights,
)
from app.ml.spike_detector import AudioSpike
from app.models.clip_item import (
    AudioStreamInfo,
    ClipItem,
    HighlightCandidate,
    TranscriptSegment,
    VisualEvent,
)


def test_find_highlights_ranks_spike_plus_keyword_above_speech_only() -> None:
    settings = AppSettings()
    spikes = [AudioSpike(time=20.0, score=6.5, rms=0.45, z_score=4.5)]
    transcript = [
        TranscriptSegment(start=5.0, end=7.0, text="just walking around the map", language="en"),
        TranscriptSegment(start=19.5, end=21.0, text="واللههههه كفووو clip that", language="ar"),
    ]

    candidates = find_highlights(
        duration=35.0,
        spikes=spikes,
        transcript=transcript,
        settings=settings,
        max_candidates=3,
    )

    assert len(candidates) >= 2
    top = candidates[0]
    second = candidates[1]
    assert 0.0 <= top.score <= 10.0
    assert 0.0 <= second.score <= 10.0
    assert top.peak_time is not None
    assert abs(top.peak_time - 20.0) <= 1.0
    assert top.score > second.score
    assert top.score >= settings.min_highlight_score
    assert second.score < settings.min_highlight_score
    assert "كفو" in top.matched_keywords
    assert "clip that" in top.matched_keywords
    assert any("Audio spike" in r for r in top.reasons)


def test_find_highlights_clamps_lead_in_and_tail_at_boundaries() -> None:
    settings = AppSettings(
        lead_in_sec=4.0,
        tail_sec=2.5,
        min_clip_sec=4.0,
        max_clip_sec=10.0,
    )

    # Peak near start (t=1.0s): start clamps to 0.0, window expands to satisfy min_clip_sec=4.0
    start_cands = find_highlights(
        duration=30.0,
        spikes=[AudioSpike(time=1.0, score=7.0, rms=0.5, z_score=5.0)],
        transcript=[],
        settings=settings,
        max_candidates=1,
    )
    assert len(start_cands) == 1
    assert start_cands[0].start == 0.0
    assert start_cands[0].end >= 4.0
    assert start_cands[0].end <= 10.0

    # Peak near end (t=29.0s): end clamps to duration=30.0
    end_cands = find_highlights(
        duration=30.0,
        spikes=[AudioSpike(time=29.0, score=7.0, rms=0.5, z_score=5.0)],
        transcript=[],
        settings=settings,
        max_candidates=1,
    )
    assert len(end_cands) == 1
    assert end_cands[0].end == 30.0
    assert end_cands[0].start >= 0.0
    assert (end_cands[0].end - end_cands[0].start) >= 4.0

    # Short clip shorter than min_clip_sec clamps cleanly to [0, duration]
    short_cands = find_highlights(
        duration=2.5,
        spikes=[AudioSpike(time=1.2, score=6.0, rms=0.4, z_score=4.0)],
        transcript=[],
        settings=settings,
        max_candidates=1,
    )
    assert short_cands[0].start == 0.0
    assert short_cands[0].end == 2.5


def test_find_highlights_multi_candidate_separation() -> None:
    settings = AppSettings(lead_in_sec=4.0, tail_sec=2.5, min_clip_sec=4.0, max_clip_sec=15.0)
    spikes = [
        AudioSpike(time=10.0, score=5.0, rms=0.35, z_score=3.5),
        AudioSpike(time=10.5, score=4.8, rms=0.33, z_score=3.3),  # close sub-peak
        AudioSpike(time=28.0, score=8.0, rms=0.60, z_score=5.5),
        AudioSpike(time=48.0, score=6.5, rms=0.48, z_score=4.5),
    ]

    candidates = find_highlights(
        duration=200.0,  # >150s so recency prior stays flat 1.0
        spikes=spikes,
        transcript=[],
        settings=settings,
        max_candidates=3,
    )

    assert len(candidates) == 3
    # Ordered by score descending: 28s > 48s > 10s
    peaks = [c.peak_time for c in candidates]
    assert peaks[0] is not None and abs(peaks[0] - 28.0) <= 1.0
    assert peaks[1] is not None and abs(peaks[1] - 48.0) <= 1.0
    assert peaks[2] is not None and abs(peaks[2] - 10.0) <= 1.0
    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            assert abs(peaks[i] - peaks[j]) >= 4.0


def test_find_highlights_stronger_high_z_spike_outranks_earlier_weaker_spike() -> None:
    settings = AppSettings(lead_in_sec=4.0, tail_sec=2.5, min_clip_sec=4.0, max_clip_sec=15.0)
    spikes = [
        AudioSpike(time=41.0, score=10.4, rms=0.65, z_score=10.4),
        AudioSpike(time=51.0, score=13.0, rms=0.82, z_score=13.0),
    ]
    transcript = [
        TranscriptSegment(start=40.5, end=42.0, text="ordinary callout", language="en"),
        TranscriptSegment(start=50.5, end=52.0, text="another callout", language="en"),
    ]

    candidates = find_highlights(
        duration=60.0,
        spikes=spikes,
        transcript=transcript,
        settings=settings,
        max_candidates=3,
    )

    assert len(candidates) == 2
    assert candidates[0].peak_time is not None
    assert candidates[1].peak_time is not None
    assert abs(candidates[0].peak_time - 51.0) <= 0.5
    assert abs(candidates[1].peak_time - 41.0) <= 0.5
    assert candidates[0].score > candidates[1].score


def test_find_highlights_silent_mic_visual_hud_banner_wins() -> None:
    settings = AppSettings()
    visual_events = [
        VisualEvent(time=5.0, kind="static_menu", score=-2.0, label="Static menu / idle"),
        VisualEvent(time=7.0, kind="static_menu", score=-2.0, label="Static menu / idle"),
        VisualEvent(time=42.0, kind="hud_banner", score=6.5, label="SCORED!"),
    ]

    candidates = find_highlights(
        duration=60.0,
        spikes=[],
        transcript=[],
        settings=settings,
        visual_events=visual_events,
        max_candidates=2,
    )

    assert len(candidates) == 1
    top = candidates[0]
    assert top.peak_time is not None
    assert abs(top.peak_time - 42.0) <= 1.0
    assert top.score >= settings.min_highlight_score
    assert top.score <= 10.0
    assert top.category == "gameplay"
    assert any("SCORED!" in r for r in top.reasons)


def test_find_highlights_static_menu_penalty_suppresses_lobby_chatter() -> None:
    settings = AppSettings()
    visual_events = [
        VisualEvent(time=10.0, kind="static_menu", score=-2.0, label="Static menu / idle"),
        VisualEvent(time=12.0, kind="static_menu", score=-2.0, label="Static menu / idle"),
        VisualEvent(time=40.0, kind="hud_banner", score=5.5, label="EPIC SAVE"),
    ]
    spikes = [AudioSpike(time=11.0, score=7.0, rms=0.5, z_score=5.0)]
    transcript = [
        TranscriptSegment(start=10.5, end=12.0, text="كفو والله", language="ar"),
    ]

    candidates = find_highlights(
        duration=200.0,
        spikes=spikes,
        transcript=transcript,
        settings=settings,
        visual_events=visual_events,
        max_candidates=2,
    )

    assert len(candidates) == 2
    assert candidates[0].peak_time is not None
    assert abs(candidates[0].peak_time - 40.0) <= 1.0
    assert candidates[0].score > candidates[1].score
    assert candidates[1].score < settings.min_highlight_score


def test_find_highlights_montage_modes() -> None:
    # Moment 1 (t=15s): Funny voice / squad laughter (audio + Arabic/English laughter, no visual)
    # Moment 2 (t=45s): Silent gameplay skill (big HUD ACE banner, no mic audio)
    # Moment 3 (t=75s): Combined play + voice (HUD SCORED + spike + keyword)
    spikes = [
        AudioSpike(time=15.0, score=7.0, rms=0.5, z_score=5.0),
        AudioSpike(time=76.0, score=6.5, rms=0.48, z_score=4.5),
    ]
    transcript = [
        TranscriptSegment(start=14.5, end=16.5, text="ههههههه مت ضحك يا عيال", language="ar"),
        TranscriptSegment(start=75.5, end=77.5, text="والله كفووو clip that", language="ar"),
    ]
    visual_events = [
        VisualEvent(time=45.0, kind="hud_banner", score=6.5, label="ACE"),
        VisualEvent(time=75.0, kind="hud_banner", score=6.0, label="SCORED!"),
    ]

    # 1. funny_voice: Moment 1 (voice/laughter) beats Moment 2 (silent visual HUD)
    cands_funny = find_highlights(
        duration=240.0,
        spikes=[spikes[0]],
        transcript=[transcript[0]],
        visual_events=[visual_events[0]],
        settings=AppSettings(montage_mode="funny_voice"),
        max_candidates=2,
    )
    assert len(cands_funny) == 2
    assert cands_funny[0].peak_time is not None and abs(cands_funny[0].peak_time - 15.0) <= 1.0
    assert cands_funny[0].score > cands_funny[1].score

    # 2. gameplay_skill: Moment 2 (visual HUD) beats Moment 1 (voice chatter)
    cands_skill = find_highlights(
        duration=240.0,
        spikes=[spikes[0]],
        transcript=[transcript[0]],
        visual_events=[visual_events[0]],
        settings=AppSettings(montage_mode="gameplay_skill"),
        max_candidates=2,
    )
    assert len(cands_skill) == 2
    assert cands_skill[0].peak_time is not None and abs(cands_skill[0].peak_time - 45.0) <= 1.0
    assert cands_skill[0].score > cands_skill[1].score

    # 3. balanced: Combined play+voice (t=75s) outranks both voice-only (t=15s) and visual-only (t=45s)
    cands_bal = find_highlights(
        duration=240.0,
        spikes=spikes,
        transcript=transcript,
        visual_events=visual_events,
        settings=AppSettings(montage_mode="balanced"),
        max_candidates=3,
    )
    assert len(cands_bal) == 3
    assert cands_bal[0].peak_time is not None and abs(cands_bal[0].peak_time - 75.0) <= 2.5
    assert cands_bal[0].score > cands_bal[1].score
    assert cands_bal[0].category == "play_and_voice"


def test_find_highlights_dvr_recency_prior_short_vs_long() -> None:
    settings = AppSettings(lead_in_sec=4.0, tail_sec=2.5, min_clip_sec=4.0, max_clip_sec=15.0)

    # Short DVR (duration=60s <= 150s): identical late spike beats identical early spike
    short_spikes = [
        AudioSpike(time=12.0, score=6.5, rms=0.45, z_score=4.5),
        AudioSpike(time=52.0, score=6.5, rms=0.45, z_score=4.5),
    ]
    short_cands = find_highlights(
        duration=60.0,
        spikes=short_spikes,
        transcript=[],
        settings=settings,
        max_candidates=2,
    )
    assert len(short_cands) == 2
    assert short_cands[0].peak_time is not None and abs(short_cands[0].peak_time - 52.0) <= 0.5
    assert short_cands[0].score > short_cands[1].score

    # Long full-match (duration=240s > 150s): identical late spike does NOT outscore identical early spike
    long_spikes = [
        AudioSpike(time=20.0, score=6.5, rms=0.45, z_score=4.5),
        AudioSpike(time=230.0, score=6.5, rms=0.45, z_score=4.5),
    ]
    long_cands = find_highlights(
        duration=240.0,
        spikes=long_spikes,
        transcript=[],
        settings=settings,
        max_candidates=2,
    )
    assert len(long_cands) == 2
    assert long_cands[0].score == long_cands[1].score
    assert long_cands[0].peak_time is not None and abs(long_cands[0].peak_time - 20.0) <= 0.5


def test_find_highlights_dynamic_event_anchored_windowing() -> None:
    # Goal at t=48s, player reacts 4s later at t=52..55s -> [40.0, 56.0]
    settings = AppSettings(
        lead_in_sec=8.0,
        tail_sec=3.5,
        min_clip_sec=6.0,
        max_clip_sec=18.0,
    )
    visual_events = [
        VisualEvent(time=48.0, kind="hud_banner", score=6.5, label="SCORED!"),
    ]
    spikes = [
        AudioSpike(time=52.5, score=7.5, rms=0.55, z_score=5.5),
    ]
    transcript = [
        TranscriptSegment(start=52.0, end=55.0, text="أصور لك اللقطة!", language="ar"),
    ]

    cands = find_highlights(
        duration=60.0,
        spikes=spikes,
        transcript=transcript,
        settings=settings,
        visual_events=visual_events,
        max_candidates=1,
    )

    assert len(cands) == 1
    assert cands[0].start == 40.0
    assert cands[0].end == 56.0
    assert "أصور" in cands[0].matched_keywords


def test_find_highlights_fallback_window_when_empty() -> None:
    settings = AppSettings(max_clip_sec=18.0)

    # Short DVR (60s <= 150s): lands near tail [46.0, 59.0], NOT [0, 20]
    cands_dvr = find_highlights(duration=60.0, spikes=[], transcript=[], settings=settings)
    assert len(cands_dvr) == 1
    assert cands_dvr[0].start == 46.0
    assert cands_dvr[0].end == 59.0
    assert cands_dvr[0].score == 0.0
    assert cands_dvr[0].category == "fallback"
    assert cands_dvr[0].reasons == ["No clear highlight (DVR tail fallback)"]

    # Very short clip (<= 15s) keeps full [0, duration]
    cands_short = find_highlights(duration=8.5, spikes=[], transcript=[], settings=settings)
    assert len(cands_short) == 1
    assert cands_short[0].start == 0.0
    assert cands_short[0].end == 8.5
    assert cands_short[0].category == "fallback"

    # Long recording (> 150s) falls back to [0.0, max_clip_sec]
    cands_long = find_highlights(duration=300.0, spikes=[], transcript=[], settings=settings)
    assert len(cands_long) == 1
    assert cands_long[0].start == 0.0
    assert cands_long[0].end == 18.0
    assert cands_long[0].category == "fallback"
    assert cands_long[0].reasons == ["No clear highlight"]

    # Zero duration returns empty
    assert find_highlights(duration=0.0, spikes=[], transcript=[], settings=settings) == []


def test_analyze_clip_orchestrates_with_mocked_audio_and_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_file = tmp_path / "match_clip.mp4"
    clip_file.write_bytes(b"fake-mp4")

    import app.media.ffmpeg_utils as ffmpeg_utils

    def fake_probe_clip(path: str | Path) -> dict:
        return {
            "duration": 25.0,
            "width": 1920,
            "height": 1080,
            "fps": 60.0,
            "audio_streams": [
                AudioStreamInfo(index=1, audio_index=0, codec_name="aac", channels=2, sample_rate=48000)
            ],
        }

    monkeypatch.setattr(ffmpeg_utils, "probe_clip", fake_probe_clip)

    extracted_paths: list[Path] = []

    def fake_extract_mono_wav(
        file_path: str | Path,
        out_wav: str | Path,
        audio_track: int | None = None,
        sample_rate: int = 16000,
    ) -> Path:
        out_path = Path(out_wav)
        t = np.arange(int(sample_rate * 25.0), dtype=np.float64) / sample_rate
        sig = 0.015 * np.sin(2.0 * np.pi * 220.0 * t)
        burst = (t >= 11.75) & (t <= 12.25)
        sig[burst] += 0.70 * np.sin(2.0 * np.pi * 880.0 * t[burst])
        pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
        wavfile.write(str(out_path), sample_rate, pcm)
        extracted_paths.append(out_path)
        return out_path

    def fake_compute_waveform(wav_path: str | Path, num_bins: int = 400) -> list[float]:
        return [0.1] * num_bins

    fake_audio_extract = types.ModuleType("app.media.audio_extract")
    fake_audio_extract.extract_mono_wav = fake_extract_mono_wav  # type: ignore[attr-defined]
    fake_audio_extract.compute_waveform = fake_compute_waveform  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "app.media.audio_extract", fake_audio_extract)

    class FakeWhisperEngine:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def transcribe(
            self,
            wav_path: str | Path,
            language_mode: str = "auto",
            model_key: str = "small",
            device: str = "auto",
        ) -> list[TranscriptSegment]:
            self.calls.append(
                {
                    "wav_path": Path(wav_path),
                    "language_mode": language_mode,
                    "model_key": model_key,
                    "device": device,
                }
            )
            return [
                TranscriptSegment(
                    start=11.5,
                    end=13.0,
                    text="يا ساتر كفووو headshot",
                    language="ar",
                    confidence=0.92,
                )
            ]

    whisper = FakeWhisperEngine()
    settings = AppSettings(lead_in_sec=4.0, tail_sec=2.5)
    clip = ClipItem(id="clip01", file_path=clip_file)
    progress_msgs: list[str] = []

    result = analyze_clip(
        clip=clip,
        settings=settings,
        whisper_engine=whisper,
        cache_dir=tmp_path / "cache",
        progress_callback=progress_msgs.append,
        scan_visual=False,
    )

    assert result is clip
    assert clip.status == "ready"
    assert clip.error_message is None
    assert clip.duration == 25.0
    assert clip.width == 1920
    assert len(clip.waveform) == 400
    assert len(clip.spike_times) >= 1
    assert any(abs(st - 12.0) <= 0.35 for st in clip.spike_times)
    assert len(whisper.calls) == 1
    assert len(clip.transcript) == 1
    assert len(clip.candidates) >= 1
    assert clip.trim_start == clip.candidates[0].start
    assert clip.trim_end == clip.candidates[0].end
    assert 7.0 <= clip.trim_start <= 9.0
    assert 13.5 <= clip.trim_end <= 15.5
    assert clip.keep is True
    assert clip.auto_skipped is False
    assert clip.active_score == clip.candidates[0].score
    assert len(progress_msgs) >= 3

    # Temp WAV must be cleaned up after analysis
    assert len(extracted_paths) == 1
    assert not extracted_paths[0].exists()


def test_analyze_clip_handles_video_without_audio_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_file = tmp_path / "silent_video.mp4"
    clip_file.write_bytes(b"fake-mp4")

    fake_audio_extract = types.ModuleType("app.media.audio_extract")
    fake_audio_extract.extract_mono_wav = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_audio_extract.compute_waveform = lambda *a, **kw: []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "app.media.audio_extract", fake_audio_extract)

    clip = ClipItem(id="clip02", file_path=clip_file, duration=12.0, width=1280, height=720, fps=30.0)
    settings = AppSettings(max_clip_sec=20.0, auto_skip_weak_clips=True)

    analyze_clip(
        clip=clip,
        settings=settings,
        whisper_engine=None,
        cache_dir=tmp_path / "cache",
        scan_visual=False,
    )

    assert clip.status == "ready"
    assert clip.waveform == []
    assert clip.spike_times == []
    assert clip.transcript == []
    assert len(clip.candidates) == 1
    assert clip.candidates[0].reasons == ["No clear highlight (DVR tail fallback)"]
    assert clip.trim_start == 0.0
    assert clip.trim_end == 12.0
    assert clip.keep is False
    assert clip.auto_skipped is True
    assert clip.active_reason == "Low highlight score (auto-skipped)"


def test_analyze_clip_segments_splits_multiple_plays_with_vlm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_file = tmp_path / "double_play.mp4"
    clip_file.write_bytes(b"fake-mp4")

    # Mock WAV extraction with two spikes at t=20s and t=65s in a 90s clip
    def fake_extract_mono_wav(
        file_path: str | Path,
        out_wav: str | Path,
        audio_track: int | None = None,
        sample_rate: int = 16000,
    ) -> Path:
        out_path = Path(out_wav)
        t = np.arange(int(sample_rate * 90.0), dtype=np.float64) / sample_rate
        sig = 0.01 * np.sin(2.0 * np.pi * 200.0 * t)
        for center in (20.0, 65.0):
            burst = (t >= center - 0.25) & (t <= center + 0.25)
            sig[burst] += 0.75 * np.sin(2.0 * np.pi * 880.0 * t[burst])
        pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
        wavfile.write(str(out_path), sample_rate, pcm)
        return out_path

    fake_audio_extract = types.ModuleType("app.media.audio_extract")
    fake_audio_extract.extract_mono_wav = fake_extract_mono_wav  # type: ignore[attr-defined]
    fake_audio_extract.compute_waveform = lambda *a, **kw: [0.2] * 400  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "app.media.audio_extract", fake_audio_extract)

    fake_visual_scanner = types.ModuleType("app.ml.visual_scanner")
    fake_visual_scanner.scan_visual_events = lambda *a, **kw: [  # type: ignore[attr-defined]
        VisualEvent(time=19.5, kind="hud_banner", score=6.0, label="EPIC SAVE"),
        VisualEvent(time=64.5, kind="hud_banner", score=7.0, label="SCORED!"),
    ]
    monkeypatch.setitem(sys.modules, "app.ml.visual_scanner", fake_visual_scanner)

    class FakeWhisper:
        def transcribe(self, wav_path, **kwargs):
            return [
                TranscriptSegment(start=20.0, end=22.0, text="يا ساتر انقاذ", language="ar"),
                TranscriptSegment(start=66.0, end=68.5, text="والله كفووو", language="ar"),
            ]

    class FakeVlm:
        def __init__(self) -> None:
            self.calls: list[float] = []

        def judge_candidate(
            self,
            file_path,
            duration,
            candidate: HighlightCandidate,
            transcript,
            visual_events,
            montage_mode="balanced",
            model_key="qwen2.5-vl-3b",
            cache_dir=None,
        ) -> dict:
            self.calls.append(candidate.start)
            if candidate.peak_time is not None and candidate.peak_time > 50.0:
                return {
                    "is_highlight": True,
                    "score": 9.2,
                    "category": "aerial_goal",
                    "trim_start": 56.5,
                    "trim_end": 70.0,
                    "summary": "Aerial goal + excited reaction",
                }
            return {
                "is_highlight": True,
                "score": 7.8,
                "category": "epic_save",
                "trim_start": 12.0,
                "trim_end": 24.0,
                "summary": "Goal-line epic save",
            }

    vlm = FakeVlm()
    settings = AppSettings(multi_highlight_split=True, min_highlight_score=4.5)
    clip = ClipItem(id="orig_id", file_path=clip_file, duration=90.0, width=1920, height=1080, fps=60.0)

    segments = analyze_clip_segments(
        clip=clip,
        settings=settings,
        whisper_engine=FakeWhisper(),
        vlm_engine=vlm,
        cache_dir=tmp_path / "cache",
        scan_visual=True,
    )

    assert len(vlm.calls) == 2
    assert len(segments) == 2
    seg1, seg2 = segments
    assert seg1 is clip
    assert seg1.id == "orig_id"
    assert seg2.id != "orig_id"
    assert seg1.source_group_id == "orig_id"
    assert seg2.source_group_id == "orig_id"
    assert seg1.segment_index == 1
    assert seg2.segment_index == 2
    assert seg1.keep is True and seg1.auto_skipped is False
    assert seg2.keep is True and seg2.auto_skipped is False
    assert seg1.active_score is not None and seg2.active_score is not None
    assert seg1.active_score > seg2.active_score
    assert seg1.active_reason == "Aerial goal + excited reaction"
    assert seg1.trim_start == 56.5 and seg1.trim_end == 70.0
    assert seg2.active_reason == "Goal-line epic save"
    assert seg2.trim_start == 12.0 and seg2.trim_end == 24.0
    assert seg1.candidates[0].vlm_verified is True

    # Verify multi_highlight_split=False emits only 1 ClipItem
    clip_single = ClipItem(id="single_id", file_path=clip_file, duration=90.0, width=1920, height=1080, fps=60.0)
    single_segs = analyze_clip_segments(
        clip=clip_single,
        settings=AppSettings(multi_highlight_split=False, min_highlight_score=4.5),
        whisper_engine=FakeWhisper(),
        vlm_engine=vlm,
        cache_dir=tmp_path / "cache",
        scan_visual=True,
    )
    assert len(single_segs) == 1
    assert single_segs[0].id == "single_id"


def test_analyze_clip_segments_auto_skips_when_vlm_rejects_or_low_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_file = tmp_path / "boring_clip.mp4"
    clip_file.write_bytes(b"fake-mp4")

    fake_audio_extract = types.ModuleType("app.media.audio_extract")
    fake_audio_extract.extract_mono_wav = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_audio_extract.compute_waveform = lambda *a, **kw: []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "app.media.audio_extract", fake_audio_extract)

    fake_visual_scanner = types.ModuleType("app.ml.visual_scanner")
    fake_visual_scanner.scan_visual_events = lambda *a, **kw: [  # type: ignore[attr-defined]
        VisualEvent(time=25.0, kind="flash_action", score=5.0, label="Menu transition"),
    ]
    monkeypatch.setitem(sys.modules, "app.ml.visual_scanner", fake_visual_scanner)

    class RejectingVlm:
        def judge_candidate(self, **kwargs) -> dict:
            return {
                "is_highlight": False,
                "score": 1.5,
                "category": "menu_idle",
                "trim_start": 17.0,
                "trim_end": 28.0,
                "summary": "Just loading screen",
            }

    clip = ClipItem(id="weak01", file_path=clip_file, duration=60.0, width=1920, height=1080, fps=60.0)
    segments = analyze_clip_segments(
        clip=clip,
        settings=AppSettings(min_highlight_score=4.5, auto_skip_weak_clips=True),
        vlm_engine=RejectingVlm(),
        cache_dir=tmp_path / "cache",
        scan_visual=True,
    )

    assert len(segments) == 1
    out = segments[0]
    assert out is clip
    assert out.keep is False
    assert out.auto_skipped is True
    assert out.active_reason == "Low highlight score (auto-skipped)"
    assert out.active_score is not None and out.active_score < 4.5
