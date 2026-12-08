"""Phase 1 environment, configuration, CUDA, and bundled FFmpeg verification tests."""

from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path

import pytest

import app.config as app_config
from app.config import AppSettings, BIN_DIR, LLAMA_DIR, register_cuda_dll_paths
from app.media.ffmpeg_utils import (
    detect_available_encoders,
    generate_thumbnail,
    get_ffmpeg_path,
    get_ffprobe_path,
    probe_clip,
)
from app.models.clip_item import (
    AudioStreamInfo,
    ClipItem,
    HighlightCandidate,
    VisualEvent,
)


def test_llama_dir_config_and_export() -> None:
    assert LLAMA_DIR == BIN_DIR / "llama"
    assert "LLAMA_DIR" in app_config.__all__


def test_app_settings_json_round_trip(tmp_path: Path) -> None:
    settings_path = tmp_path / "nested" / "settings.json"

    # Missing file falls back cleanly to defaults
    default_loaded = AppSettings.load(settings_path)
    assert default_loaded.whisper_model == "large-v3-turbo"
    assert default_loaded.vision_model == "qwen2.5-vl-3b"
    assert default_loaded.montage_mode == "balanced"
    assert default_loaded.min_highlight_score == 4.5
    assert default_loaded.auto_skip_weak_clips is True
    assert default_loaded.multi_highlight_split is True
    assert default_loaded.language_mode == "auto"
    assert default_loaded.compute_device == "auto"
    assert default_loaded.audio_track_index is None
    assert default_loaded.lead_in_sec == 8.0
    assert default_loaded.tail_sec == 3.5
    assert default_loaded.min_clip_sec == 6.0
    assert default_loaded.max_clip_sec == 18.0
    assert len(default_loaded.custom_arabic_keywords) > 0
    assert len(default_loaded.custom_english_keywords) > 0
    assert default_loaded.target_width == 1920
    assert default_loaded.target_height == 1080
    assert default_loaded.target_fps == 60
    assert default_loaded.transition == "crossfade"
    assert default_loaded.transition_sec == 0.35
    assert default_loaded.volume_leveling is True
    assert default_loaded.encoder == "auto"

    custom = AppSettings(
        whisper_model="medium",
        vision_model="qwen2.5-vl-7b",
        montage_mode="funny_voice",
        min_highlight_score=6.0,
        auto_skip_weak_clips=False,
        multi_highlight_split=False,
        language_mode="ar",
        compute_device="cuda",
        audio_track_index=1,
        lead_in_sec=3.5,
        tail_sec=2.0,
        min_clip_sec=5.0,
        max_clip_sec=18.0,
        custom_arabic_keywords=["كفو", "يا ساتر", "ابلع"],
        custom_english_keywords=["clip that", "insane"],
        target_width=2560,
        target_height=1440,
        target_fps=60,
        transition="cut",
        transition_sec=0.0,
        volume_leveling=False,
        encoder="h264_nvenc",
    )
    saved_path = custom.save(settings_path)
    assert saved_path == settings_path
    assert settings_path.is_file()

    # Ensure UTF-8 readable Arabic text was written
    raw_text = settings_path.read_text(encoding="utf-8")
    assert "كفو" in raw_text

    reloaded = AppSettings.load(settings_path)
    assert reloaded == custom


def test_app_settings_legacy_partial_json_backward_compatible(tmp_path: Path) -> None:
    legacy_path = tmp_path / "legacy_settings.json"
    legacy_payload = {
        "whisper_model": "small",
        "lead_in_sec": 4.0,
        "tail_sec": 2.5,
        "min_clip_sec": 4.0,
        "max_clip_sec": 20.0,
        "encoder": "libx264",
        "obsolete_v1_flag": True,
    }
    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    loaded = AppSettings.load(legacy_path)
    assert loaded.whisper_model == "small"
    assert loaded.lead_in_sec == 4.0
    assert loaded.tail_sec == 2.5
    assert loaded.min_clip_sec == 4.0
    assert loaded.max_clip_sec == 20.0
    assert loaded.encoder == "libx264"
    # New v2 fields populate cleanly with defaults
    assert loaded.vision_model == "qwen2.5-vl-3b"
    assert loaded.montage_mode == "balanced"
    assert loaded.min_highlight_score == 4.5
    assert loaded.auto_skip_weak_clips is True
    assert loaded.multi_highlight_split is True


def test_v2_clip_models_defaults_and_fields(tmp_path: Path) -> None:
    ev = VisualEvent(time=12.5, kind="killfeed", score=8.2, label="Double Kill")
    assert ev.time == 12.5
    assert ev.kind == "killfeed"
    assert ev.score == 8.2
    assert ev.label == "Double Kill"

    cand = HighlightCandidate(start=10.0, end=22.0, score=7.5)
    assert cand.category == "highlight"
    assert cand.summary == ""
    assert cand.vlm_verified is False

    clip = ClipItem(id="clip-1", file_path=tmp_path / "demo.mp4", visual_events=[ev])
    assert clip.source_group_id == ""
    assert clip.segment_index == 1
    assert clip.visual_events == [ev]
    assert clip.active_score is None
    assert clip.active_reason == ""
    assert clip.auto_skipped is False


def test_register_cuda_dll_paths_and_ctranslate2_gpu() -> None:
    dll_dirs = register_cuda_dll_paths()
    assert len(dll_dirs) >= 2, (
        f"Expected bundled nvidia cublas/cudnn bin dirs, found: {dll_dirs}"
    )
    for d in dll_dirs:
        assert d.is_dir()

    import ctranslate2

    cuda_count = ctranslate2.get_cuda_device_count()
    assert cuda_count >= 1, f"Expected >=1 CUDA device, got {cuda_count}"


def test_core_imports() -> None:
    register_cuda_dll_paths()
    for module_name in (
        "PySide6",
        "faster_whisper",
        "onnxruntime",
        "numpy",
        "scipy",
    ):
        mod = importlib.import_module(module_name)
        assert mod is not None


def test_bundled_ffmpeg_and_ffprobe_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ffmpeg = get_ffmpeg_path()
    ffprobe = get_ffprobe_path()

    assert ffmpeg.is_file()
    assert ffprobe.is_file()
    assert ffmpeg.parent.resolve() == BIN_DIR.resolve()
    assert ffprobe.parent.resolve() == BIN_DIR.resolve()

    # Must strictly fail when BIN_DIR lacks binaries (no system PATH fallback)
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setattr(app_config, "BIN_DIR", empty_bin)

    with pytest.raises(FileNotFoundError):
        get_ffmpeg_path()
    with pytest.raises(FileNotFoundError):
        get_ffprobe_path()


def test_detect_available_encoders_includes_nvenc_and_libx264() -> None:
    encoders = detect_available_encoders()
    assert encoders[-1] == "libx264"
    assert "h264_nvenc" in encoders


def test_probe_clip_and_generate_thumbnail_on_synthetic_clip(tmp_path: Path) -> None:
    ffmpeg = get_ffmpeg_path()
    clip_path = tmp_path / "synthetic_1s.mp4"

    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=1.0:size=640x360:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1.0:sample_rate=48000",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(clip_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Synthetic clip generation failed: {proc.stderr}"
    assert clip_path.is_file()

    meta = probe_clip(clip_path)
    assert 0.8 <= meta["duration"] <= 1.3
    assert meta["width"] == 640
    assert meta["height"] == 360
    assert abs(meta["fps"] - 30.0) < 0.5
    assert isinstance(meta["audio_streams"], list)
    assert len(meta["audio_streams"]) == 1
    audio0 = meta["audio_streams"][0]
    assert isinstance(audio0, AudioStreamInfo)
    assert audio0.audio_index == 0
    assert audio0.codec_name == "aac"
    assert audio0.sample_rate == 48000

    thumb_mid = generate_thumbnail(clip_path, tmp_path / "thumb_mid.jpg", timestamp=0.5)
    assert thumb_mid.is_file()
    assert thumb_mid.stat().st_size > 0

    # Default timestamp=1.0 on a 1.0s clip should also succeed via graceful fallback
    thumb_default = generate_thumbnail(clip_path, tmp_path / "thumb_default.jpg")
    assert thumb_default.is_file()
    assert thumb_default.stat().st_size > 0
