"""Unit and integration tests for visual motion, flash, static-menu, and RapidOCR scanning."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.media.ffmpeg_utils import get_ffmpeg_path
from app.ml.visual_scanner import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    _choose_sample_fps,
    _emit_deduped_ocr_event,
    _match_roi_event,
    scan_visual_events,
)
from app.models.clip_item import VisualEvent


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "arialbd.ttf",
        "arial.ttf",
        "DejaVuSans-Bold.ttf",
        "segoeui.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _encode_frames_to_mp4(
    out_path: Path,
    frame_rgb_iter: list[tuple[np.ndarray, int]],
    fps: int = 30,
) -> Path:
    """Pipe (frame_rgb, repeat_count) pairs into bundled ffmpeg to write a deterministic MP4."""
    ffmpeg = get_ffmpeg_path()
    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{FRAME_WIDTH}x{FRAME_HEIGHT}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
        str(out_path),
    ]
    kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
    }
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    proc = subprocess.Popen(cmd, **kwargs)
    assert proc.stdin is not None
    try:
        for frame_rgb, count in frame_rgb_iter:
            raw = np.ascontiguousarray(frame_rgb, dtype=np.uint8).tobytes()
            for _ in range(count):
                proc.stdin.write(raw)
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait(timeout=30)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}): {stderr}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return out_path


def _make_static_menu_frame() -> np.ndarray:
    img = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), (18, 22, 32))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 440, 260, 500), fill=(32, 38, 52), outline=(70, 80, 105), width=2)
    return np.array(img, dtype=np.uint8)


def _make_flash_frame() -> np.ndarray:
    return np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 245, dtype=np.uint8)


def _make_scored_banner_frame() -> np.ndarray:
    img = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), (22, 34, 48))
    draw = ImageDraw.Draw(img)
    # Dark high-contrast banner card inside center_popup (x: 173..787, y: 54..313)
    draw.rounded_rectangle(
        (210, 75, 750, 285),
        radius=18,
        fill=(12, 18, 30),
        outline=(255, 195, 40),
        width=4,
    )
    title_font = _load_bold_font(64)
    sub_font = _load_bold_font(46)
    draw.text((315, 105), "SCORED!", fill=(255, 255, 255), font=title_font)
    draw.text((415, 195), "+100", fill=(255, 220, 70), font=sub_font)
    return np.array(img, dtype=np.uint8)


def test_scan_visual_events_detects_static_flash_and_hud_banner(tmp_path: Path) -> None:
    fps = 30
    static_frame = _make_static_menu_frame()
    flash_frame = _make_flash_frame()
    scored_frame = _make_scored_banner_frame()

    # 0.0..5.2s static menu (156 frames)
    # 5.2..6.0s dim action frame (24 frames)
    # 6.0..6.7s bright white flash (21 frames)
    # 6.7..7.0s dark pre-banner frame (9 frames)
    # 7.0..9.2s SCORED! +100 banner (66 frames)
    # 9.2..10.0s post-banner dark frame (24 frames)
    dim_frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 30, dtype=np.uint8)
    video_path = _encode_frames_to_mp4(
        tmp_path / "synthetic_goal.mp4",
        [
            (static_frame, int(5.2 * fps)),
            (dim_frame, int(0.8 * fps)),
            (flash_frame, int(0.7 * fps)),
            (dim_frame, int(0.3 * fps)),
            (scored_frame, int(2.2 * fps)),
            (dim_frame, int(0.8 * fps)),
        ],
        fps=fps,
    )

    progress_msgs: list[str] = []
    events = scan_visual_events(video_path, progress_callback=progress_msgs.append)

    assert len(progress_msgs) >= 2
    assert events == sorted(events, key=lambda ev: ev.time)

    static_events = [ev for ev in events if ev.kind == "static_menu"]
    assert len(static_events) >= 2
    assert all(ev.score == -2.0 for ev in static_events)
    assert all(0.0 <= ev.time <= 5.5 for ev in static_events)

    flash_events = [ev for ev in events if ev.kind == "flash_action"]
    assert len(flash_events) >= 1
    assert any(5.4 <= ev.time <= 7.0 and 2.0 <= ev.score <= 4.0 for ev in flash_events)

    banner_events = [ev for ev in events if ev.kind == "hud_banner"]
    assert len(banner_events) == 1
    banner = banner_events[0]
    assert 6.6 <= banner.time <= 7.6
    assert 5.0 <= banner.score <= 7.5
    assert "SCORED" in banner.label.upper()


def test_scan_visual_events_detects_killfeed_and_left_chat(tmp_path: Path) -> None:
    fps = 30
    blank = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 18, dtype=np.uint8)

    hud_img = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), (20, 26, 38))
    draw = ImageDraw.Draw(hud_img)
    font = _load_bold_font(28)
    # top_right_killfeed ROI: x=595..960, y=0..173
    draw.rectangle((610, 18, 945, 110), fill=(10, 14, 22))
    draw.text((625, 28), "PlayerA ELIMINATED", fill=(255, 255, 255), font=font)
    draw.text((625, 68), "HEADSHOT +100", fill=(255, 210, 80), font=font)
    # left_chat ROI: x=0..365, y=0..227
    draw.rectangle((14, 20, 345, 115), fill=(10, 14, 22))
    draw.text((24, 30), "WHAT A SAVE!", fill=(120, 230, 255), font=font)
    draw.text((24, 70), "NICE SHOT!", fill=(255, 255, 255), font=font)
    hud_frame = np.array(hud_img, dtype=np.uint8)

    video_path = _encode_frames_to_mp4(
        tmp_path / "killfeed_chat.mp4",
        [(blank, int(1.0 * fps)), (hud_frame, int(2.0 * fps)), (blank, int(1.0 * fps))],
        fps=fps,
    )

    events = scan_visual_events(video_path)
    killfeeds = [ev for ev in events if ev.kind == "killfeed"]
    chats = [ev for ev in events if ev.kind == "chat_burst"]

    assert len(killfeeds) == 1
    assert 3.5 <= killfeeds[0].score <= 5.5
    assert len(chats) == 1
    assert 2.5 <= chats[0].score <= 3.5
    assert "WHAT A SAVE" in chats[0].label or "NICE SHOT" in chats[0].label


def test_scan_visual_events_roi_gating_skips_unchanged_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fps = 30
    static_frame = _make_static_menu_frame()
    video_path = _encode_frames_to_mp4(
        tmp_path / "static_only.mp4",
        [(static_frame, int(5.0 * fps))],
        fps=fps,
    )

    calls: list[tuple[int, int]] = []

    class _FakeOcr:
        def __call__(self, roi: np.ndarray) -> Any:
            calls.append(roi.shape[:2])
            return type("Out", (), {"txts": (), "scores": ()})()

    monkeypatch.setattr("app.ml.visual_scanner._get_ocr_engine", lambda: _FakeOcr())
    events = scan_visual_events(video_path)

    # 3 ROIs on frame 0 only; subsequent unchanged frames skip OCR completely.
    assert len(calls) == 3
    assert all(ev.kind == "static_menu" for ev in events)
    assert len(events) >= 2


def test_scan_visual_events_handles_missing_and_corrupt_gracefully(tmp_path: Path) -> None:
    assert scan_visual_events(tmp_path / "does_not_exist.mp4") == []

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a valid video file at all")
    assert scan_visual_events(corrupt) == []

    # Explicit zero/negative duration on a missing/empty file returns [] cleanly
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    assert scan_visual_events(empty, duration=0.0) == []


def test_adaptive_fps_thresholds() -> None:
    assert _choose_sample_fps(30.0) == 1.5
    assert _choose_sample_fps(180.0) == 1.5
    assert _choose_sample_fps(181.0) == 1.0
    assert _choose_sample_fps(900.0) == 1.0
    assert _choose_sample_fps(901.0) == 0.5
    assert _choose_sample_fps(3600.0) == 0.5


def test_pattern_matching_and_onset_deduplication() -> None:
    # SHOT ON GOAL must not false-trigger high-impact GOAL
    shot = _match_roi_event("center_popup", ["SHOT ON GOAL"])
    assert shot is not None
    assert shot[0] == "hud_banner"
    assert shot[2] <= 4.5
    assert "GOAL" not in shot[1]

    # SQUAD WIPE must not double-trigger QUAD
    wipe = _match_roi_event("center_popup", ["SQUAD WIPE"])
    assert wipe is not None
    assert "SQUAD WIPE" in wipe[1]
    assert "QUAD" not in wipe[1]

    # Arabic normalized banners
    ar_save = _match_roi_event("center_popup", ["إنقاذ رائع"])
    assert ar_save is not None
    assert ar_save[0] == "hud_banner"
    assert ar_save[2] >= 5.0

    # WHAT A SAVE in left_chat maps to chat_burst, not hud_banner
    chat = _match_roi_event("left_chat", ["What a save!"])
    assert chat is not None
    assert chat[0] == "chat_burst"

    # Onset dedup keeps earliest timestamp within 2.5s and upgrades score/label if enriched
    events: list[VisualEvent] = []
    recent: list[dict[str, Any]] = []
    d1 = _match_roi_event("center_popup", ["SCORED"])
    d2 = _match_roi_event("center_popup", ["SCORED!", "+100"])
    assert d1 is not None and d2 is not None
    _emit_deduped_ocr_event(7.0, d1, events, recent)
    _emit_deduped_ocr_event(7.667, d2, events, recent)
    assert len(events) == 1
    assert events[0].time == 7.0
    assert events[0].score >= d1[2]

    # Re-appearance >2.5s after last seen creates a new event
    _emit_deduped_ocr_event(11.0, d1, events, recent)
    assert len(events) == 2
    assert events[1].time == 11.0
