"""Unit and real FFmpeg integration tests for audio extraction and montage export."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

import app.media.exporter as exporter_mod
from app.media.audio_extract import compute_waveform, extract_mono_wav
from app.media.exporter import (
    ExportConfig,
    build_filtergraph,
    export_montage,
    resolve_encoder,
)
from app.media.ffmpeg_utils import get_ffmpeg_path, get_ffprobe_path, probe_clip
from app.models.clip_item import AudioStreamInfo, ClipItem


def _probe_video_pix_fmt(path: Path) -> str:
    ffprobe = get_ffprobe_path()
    proc = subprocess.run(
        [
            str(ffprobe),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=pix_fmt",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ffprobe failed: {proc.stderr}"
    return proc.stdout.strip()


def _run_ffmpeg(args: list[str]) -> None:
    ffmpeg = get_ffmpeg_path()
    proc = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"FFmpeg command failed: {proc.stderr}"


def _make_dummy_clip(
    clip_id: str,
    duration: float,
    *,
    trim_start: float = 0.0,
    trim_end: float = 0.0,
    keep: bool = True,
    has_audio: bool = True,
    selected_audio_track: int | None = None,
    num_audio_tracks: int = 1,
) -> ClipItem:
    audio_streams = (
        [
            AudioStreamInfo(index=i + 1, audio_index=i, codec_name="aac", channels=2, sample_rate=48000)
            for i in range(num_audio_tracks)
        ]
        if has_audio
        else []
    )
    return ClipItem(
        id=clip_id,
        file_path=Path(f"{clip_id}.mp4"),
        duration=duration,
        width=1920,
        height=1080,
        fps=60.0,
        audio_streams=audio_streams,
        selected_audio_track=selected_audio_track,
        trim_start=trim_start,
        trim_end=trim_end,
        keep=keep,
    )


# ---------------------------------------------------------------------------
# Unit tests: audio_extract
# ---------------------------------------------------------------------------


def test_extract_mono_wav_with_audio_and_silent_clip(tmp_path: Path) -> None:
    audio_clip = tmp_path / "with_audio.mp4"
    silent_clip = tmp_path / "video_only.mp4"

    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x240:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5:sample_rate=48000",
            "-f", "lavfi", "-i", "sine=frequency=880:duration=1.5:sample_rate=48000",
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(audio_clip),
        ]
    )
    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc=duration=1.0:size=320x240:rate=30",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(silent_clip),
        ]
    )

    out_wav = tmp_path / "extracted" / "track0.wav"
    result = extract_mono_wav(audio_clip, out_wav, audio_track=None, sample_rate=16000)
    assert result == out_wav
    assert out_wav.is_file()

    sr, samples = wavfile.read(str(out_wav))
    assert sr == 16000
    assert samples.ndim == 1
    assert samples.dtype == np.int16
    assert len(samples) >= 16000  # ~1.5s

    # Track index out of bounds clamps cleanly to last available audio track
    out_wav_clamped = tmp_path / "extracted" / "track_clamped.wav"
    result_clamped = extract_mono_wav(audio_clip, out_wav_clamped, audio_track=99, sample_rate=16000)
    assert result_clamped == out_wav_clamped
    assert out_wav_clamped.is_file()

    # Video-only clip returns None without creating a WAV file
    no_audio_wav = tmp_path / "extracted" / "should_not_exist.wav"
    assert extract_mono_wav(silent_clip, no_audio_wav) is None
    assert not no_audio_wav.exists()


def test_compute_waveform_envelope_and_silence(tmp_path: Path) -> None:
    sr = 16000
    # Ramp from quiet to loud so bins increase monotonically
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    envelope = np.linspace(0.1, 1.0, t.size)
    signal = (np.sin(2 * np.pi * 440.0 * t) * envelope * 20000.0).astype(np.int16)

    tone_wav = tmp_path / "ramp.wav"
    wavfile.write(str(tone_wav), sr, signal)

    bins = compute_waveform(tone_wav, num_bins=200)
    assert len(bins) == 200
    assert all(0.0 <= v <= 1.0 for v in bins)
    assert max(bins) == pytest.approx(1.0, abs=1e-6)
    assert bins[0] < bins[-1]

    # Silent WAV returns all zeros
    silent_wav = tmp_path / "silent.wav"
    wavfile.write(str(silent_wav), sr, np.zeros(sr, dtype=np.int16))
    silent_bins = compute_waveform(silent_wav, num_bins=120)
    assert silent_bins == [0.0] * 120

    # Empty WAV returns all zeros
    empty_wav = tmp_path / "empty.wav"
    wavfile.write(str(empty_wav), sr, np.zeros(0, dtype=np.int16))
    empty_bins = compute_waveform(empty_wav, num_bins=64)
    assert empty_bins == [0.0] * 64

    # Very short WAV (< num_bins samples) still produces num_bins normalized values
    short_wav = tmp_path / "short.wav"
    wavfile.write(str(short_wav), sr, np.array([0, 10000, -32768, 16384], dtype=np.int16))
    short_bins = compute_waveform(short_wav, num_bins=32)
    assert len(short_bins) == 32
    assert max(short_bins) == pytest.approx(1.0, abs=1e-6)
    assert all(0.0 <= v <= 1.0 for v in short_bins)


# ---------------------------------------------------------------------------
# Unit tests: resolve_encoder & build_filtergraph
# ---------------------------------------------------------------------------


def test_resolve_encoder_auto_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(exporter_mod, "detect_available_encoders", lambda: ["h264_nvenc", "libx264"])
    assert resolve_encoder("auto") == "h264_nvenc"
    assert resolve_encoder("libx264") == "libx264"
    assert resolve_encoder("h264_amf") == "libx264"

    monkeypatch.setattr(exporter_mod, "detect_available_encoders", lambda: ["libx264"])
    assert resolve_encoder("auto") == "libx264"


def test_build_filtergraph_single_clip() -> None:
    clip = _make_dummy_clip("c1", duration=10.0, trim_start=2.0, trim_end=6.5, selected_audio_track=1, num_audio_tracks=2)
    cfg = ExportConfig(width=1920, height=1080, fps=60, transition="crossfade", volume_leveling=True)

    script, total_dur = build_filtergraph([clip], cfg)
    assert total_dur == pytest.approx(4.5, abs=1e-6)
    assert "[0:v:0]trim=start=2:end=6.5,setpts=PTS-STARTPTS" in script
    assert "scale=1920:1080:force_original_aspect_ratio=decrease" in script
    assert "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps=60,format=yuv420p[vout]" in script
    assert "[0:a:1]atrim=start=2:end=6.5,asetpts=PTS-STARTPTS" in script
    assert "loudnorm=I=-14:TP=-1.5:LRA=11" in script
    assert "[aout]" in script
    assert "concat=" not in script
    assert "xfade=" not in script
    assert "acrossfade=" not in script


def test_build_filtergraph_hard_cut_and_dropped_clips() -> None:
    clips = [
        _make_dummy_clip("c1", duration=5.0, trim_start=0.5, trim_end=3.5, keep=True),
        _make_dummy_clip("dropped", duration=4.0, keep=False),
        _make_dummy_clip("c2", duration=4.0, trim_start=0.0, trim_end=2.0, keep=True),
    ]
    cfg = ExportConfig(transition="hard_cut", volume_leveling=False)

    script, total_dur = build_filtergraph(clips, cfg)
    assert total_dur == pytest.approx(5.0, abs=1e-6)
    assert "[v0][a0][v1][a1]concat=n=2:v=1:a=1[vout][aout]" in script
    assert "loudnorm" not in script
    assert "xfade=" not in script


def test_build_filtergraph_crossfade_and_fade_black() -> None:
    clips = [
        _make_dummy_clip("c1", duration=3.0),
        _make_dummy_clip("c2", duration=4.0),
        _make_dummy_clip("c3", duration=2.0),
    ]

    cf_script, cf_dur = build_filtergraph(clips, ExportConfig(transition="crossfade", transition_sec=0.35))
    assert cf_dur == pytest.approx(3.0 + 4.0 + 2.0 - 0.35 - 0.35, abs=1e-6)
    assert "xfade=transition=fade:duration=0.35:offset=2.65[vx1]" in cf_script
    assert "xfade=transition=fade:duration=0.35:offset=6.3[vout]" in cf_script
    assert "[a0][a1]acrossfade=d=0.35" in cf_script
    assert "[ax1][a2]acrossfade=d=0.35" in cf_script

    fb_script, fb_dur = build_filtergraph(clips, ExportConfig(transition="fade_black", transition_sec=0.5))
    assert fb_dur == pytest.approx(3.0 + 4.0 + 2.0 - 0.5 - 0.5, abs=1e-6)
    assert "xfade=transition=fadeblack:duration=0.5:offset=2.5[vx1]" in fb_script
    assert "xfade=transition=fadeblack:duration=0.5:offset=6[vout]" in fb_script


def test_build_filtergraph_clamps_transition_for_short_clips() -> None:
    clips = [
        _make_dummy_clip("long1", duration=5.0),
        _make_dummy_clip("tiny", duration=0.5),
        _make_dummy_clip("long2", duration=5.0),
    ]
    # Requested transition 1.0s must clamp to 0.4 * min(5.0, 0.5) = 0.2s on both joins
    script, total_dur = build_filtergraph(clips, ExportConfig(transition="crossfade", transition_sec=1.0))
    assert total_dur == pytest.approx(5.0 + 0.5 + 5.0 - 0.2 - 0.2, abs=1e-6)
    assert "xfade=transition=fade:duration=0.2:offset=4.8[vx1]" in script
    assert "xfade=transition=fade:duration=0.2:offset=5.1[vout]" in script
    assert "acrossfade=d=0.2" in script


def test_build_filtergraph_silent_clip_uses_anullsrc() -> None:
    clips = [
        _make_dummy_clip("voiced", duration=2.5, has_audio=True),
        _make_dummy_clip("silent", duration=1.5, has_audio=False),
    ]
    script, total_dur = build_filtergraph(clips, ExportConfig(transition="hard_cut"))
    assert total_dur == pytest.approx(4.0, abs=1e-6)
    assert "anullsrc=channel_layout=stereo:sample_rate=48000,atrim=duration=1.5,asetpts=PTS-STARTPTS" in script
    assert "[a1]" in script


def test_build_filtergraph_validation_errors() -> None:
    with pytest.raises(ValueError):
        build_filtergraph([], ExportConfig())

    with pytest.raises(ValueError):
        build_filtergraph([_make_dummy_clip("dropped", duration=3.0, keep=False)], ExportConfig())

    with pytest.raises(ValueError):
        build_filtergraph([_make_dummy_clip("bad_trim", duration=5.0, trim_start=3.0, trim_end=2.0)], ExportConfig())

    with pytest.raises(ValueError):
        build_filtergraph([_make_dummy_clip("zero_dur", duration=0.0)], ExportConfig())

    with pytest.raises(ValueError):
        build_filtergraph([_make_dummy_clip("ok", duration=2.0)], ExportConfig(transition="wipe"))


# ---------------------------------------------------------------------------
# Integration tests: real FFmpeg export_montage across mixed clips
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_montage_clips(tmp_path_factory: pytest.TempPathFactory) -> list[ClipItem]:
    """Generate 3 heterogeneous synthetic clips:
    1) 1280x720@30fps quiet 440Hz tone (2.0s)
    2) 1920x1080@60fps loud 880Hz tone (2.0s)
    3) 1280x720@30fps video-only with NO audio stream (2.0s)
    """
    clip_dir = tmp_path_factory.mktemp("synthetic_clips")
    clip1_path = clip_dir / "clip1_720p30_quiet440.mp4"
    clip2_path = clip_dir / "clip2_1080p60_loud880.mp4"
    clip3_path = clip_dir / "clip3_720p30_noaudio.mp4"

    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc=duration=2.0:size=1280x720:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2.0:sample_rate=44100",
            "-af", "volume=-24dB",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(clip1_path),
        ]
    )
    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc2=duration=2.0:size=1920x1080:rate=60",
            "-f", "lavfi", "-i", "sine=frequency=880:duration=2.0:sample_rate=48000",
            "-af", "volume=-3dB",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(clip2_path),
        ]
    )
    _run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=blue:duration=2.0:size=1280x720:rate=30",
            "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(clip3_path),
        ]
    )

    items: list[ClipItem] = []
    for idx, path in enumerate((clip1_path, clip2_path, clip3_path), start=1):
        meta = probe_clip(path)
        items.append(
            ClipItem(
                id=f"clip_{idx}",
                file_path=path,
                duration=meta["duration"],
                width=meta["width"],
                height=meta["height"],
                fps=meta["fps"],
                audio_streams=meta["audio_streams"],
                trim_start=0.0,
                trim_end=2.0,
                keep=True,
            )
        )

    assert len(items[0].audio_streams) == 1
    assert len(items[1].audio_streams) == 1
    assert len(items[2].audio_streams) == 0
    return items


@pytest.mark.parametrize(
    ("transition", "expected_duration"),
    [
        ("hard_cut", 6.0),
        ("crossfade", 5.3),
        ("fade_black", 5.3),
    ],
)
def test_export_montage_integration_all_transitions(
    synthetic_montage_clips: list[ClipItem],
    tmp_path: Path,
    transition: str,
    expected_duration: float,
) -> None:
    out_file = tmp_path / f"montage_{transition}.mp4"
    progress_events: list[tuple[float, str]] = []

    config = ExportConfig(
        width=1920,
        height=1080,
        fps=60,
        transition=transition,
        transition_sec=0.35,
        volume_leveling=True,
        encoder="auto",
        quality=22,
    )

    result = export_montage(
        synthetic_montage_clips,
        out_file,
        config,
        progress_callback=lambda frac, msg: progress_events.append((frac, msg)),
    )

    assert result == out_file
    assert out_file.is_file()
    assert out_file.stat().st_size > 0

    meta = probe_clip(out_file)
    assert meta["width"] == 1920
    assert meta["height"] == 1080
    assert abs(meta["fps"] - 60.0) < 0.5
    assert len(meta["audio_streams"]) == 1
    assert meta["duration"] == pytest.approx(expected_duration, abs=0.35)
    assert _probe_video_pix_fmt(out_file) == "yuv420p"

    assert progress_events
    assert progress_events[0][0] == 0.0
    assert progress_events[-1][0] == 1.0


def test_export_montage_probes_unprobed_clips_and_respects_cancel(
    synthetic_montage_clips: list[ClipItem],
    tmp_path: Path,
) -> None:
    # Clips with missing duration/audio_streams should be probed automatically
    unprobed = [
        ClipItem(id="raw1", file_path=synthetic_montage_clips[0].file_path, keep=True),
        ClipItem(id="raw3", file_path=synthetic_montage_clips[2].file_path, keep=True),
    ]
    out_file = tmp_path / "unprobed_export.mp4"
    result = export_montage(
        unprobed,
        out_file,
        ExportConfig(width=1280, height=720, fps=30, transition="hard_cut", encoder="auto"),
    )
    assert result == out_file
    meta = probe_clip(out_file)
    assert meta["width"] == 1280
    assert meta["height"] == 720
    assert len(meta["audio_streams"]) == 1
    assert meta["duration"] == pytest.approx(4.0, abs=0.35)

    # Immediate cancellation raises RuntimeError("Export cancelled")
    cancelled_out = tmp_path / "cancelled.mp4"
    with pytest.raises(RuntimeError, match="Export cancelled"):
        export_montage(
            synthetic_montage_clips,
            cancelled_out,
            ExportConfig(transition="hard_cut", encoder="auto"),
            cancel_check=lambda: True,
        )
    assert not cancelled_out.exists()

    # Mid-flight cancellation terminates live FFmpeg cleanly
    calls = {"n": 0}

    def cancel_after_start() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    mid_cancel_out = tmp_path / "mid_cancelled.mp4"
    with pytest.raises(RuntimeError, match="Export cancelled"):
        export_montage(
            synthetic_montage_clips,
            mid_cancel_out,
            ExportConfig(transition="crossfade", encoder="libx264"),
            cancel_check=cancel_after_start,
        )
    assert not mid_cancel_out.exists()


def test_export_montage_single_clip_voiced_and_silent(
    synthetic_montage_clips: list[ClipItem],
    tmp_path: Path,
) -> None:
    voiced_out = tmp_path / "single_voiced.mp4"
    export_montage(
        [synthetic_montage_clips[0]],
        voiced_out,
        ExportConfig(width=1280, height=720, fps=30, transition="crossfade", encoder="auto"),
    )
    meta_v = probe_clip(voiced_out)
    assert meta_v["width"] == 1280
    assert meta_v["height"] == 720
    assert len(meta_v["audio_streams"]) == 1
    assert meta_v["duration"] == pytest.approx(2.0, abs=0.35)

    silent_out = tmp_path / "single_silent.mp4"
    export_montage(
        [synthetic_montage_clips[2]],
        silent_out,
        ExportConfig(width=1280, height=720, fps=30, transition="crossfade", encoder="auto"),
    )
    meta_s = probe_clip(silent_out)
    assert meta_s["width"] == 1280
    assert meta_s["height"] == 720
    assert len(meta_s["audio_streams"]) == 1
    assert meta_s["duration"] == pytest.approx(2.0, abs=0.35)
