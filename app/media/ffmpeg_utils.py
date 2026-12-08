"""Bundled FFmpeg/FFprobe discovery, media probing, thumbnails, and encoder detection."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import app.config as app_config
from app.models.clip_item import AudioStreamInfo

_HW_ENCODERS: tuple[str, ...] = ("h264_nvenc", "h264_amf", "h264_qsv")


def _binary_name(stem: str) -> str:
    return f"{stem}.exe" if sys.platform == "win32" else stem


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


def get_ffmpeg_path() -> Path:
    """Resolve bundled ffmpeg strictly from BIN_DIR (never falls back to system PATH)."""
    bin_dir = app_config.BIN_DIR
    candidate = bin_dir / _binary_name("ffmpeg")
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Bundled ffmpeg binary not found at '{candidate}'. "
            f"Place {_binary_name('ffmpeg')} in '{bin_dir}' (e.g., run build/fetch_ffmpeg.ps1)."
        )
    return candidate


def get_ffprobe_path() -> Path:
    """Resolve bundled ffprobe strictly from BIN_DIR (never falls back to system PATH)."""
    bin_dir = app_config.BIN_DIR
    candidate = bin_dir / _binary_name("ffprobe")
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Bundled ffprobe binary not found at '{candidate}'. "
            f"Place {_binary_name('ffprobe')} in '{bin_dir}' (e.g., run build/fetch_ffmpeg.ps1)."
        )
    return candidate


def _parse_frame_rate(rate_value: Any) -> float:
    """Parse an ffprobe rational frame-rate string such as '60/1' or '30000/1001'."""
    if not rate_value:
        return 0.0
    text = str(rate_value).strip()
    if not text:
        return 0.0
    if "/" in text:
        num_str, den_str = text.split("/", 1)
        try:
            num = float(num_str)
            den = float(den_str)
        except ValueError:
            return 0.0
        if den == 0.0:
            return 0.0
        return num / den
    try:
        return float(text)
    except ValueError:
        return 0.0


def _parse_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def probe_clip(file_path: str | Path) -> dict[str, Any]:
    """Probe a media file with bundled ffprobe and return parsed video/audio metadata."""
    target = Path(file_path)
    if not target.is_file():
        raise FileNotFoundError(f"Media file not found: '{target}'")

    ffprobe = get_ffprobe_path()
    cmd = [
        str(ffprobe),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(target),
    ]
    proc = subprocess.run(cmd, check=False, **_subprocess_kwargs())
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for '{target}' (exit {proc.returncode}): {proc.stderr.strip()}"
        )

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    video_stream: dict[str, Any] | None = None
    for stream in streams:
        if stream.get("codec_type") != "video":
            continue
        disposition = stream.get("disposition") or {}
        if disposition.get("attached_pic") == 1 and video_stream is not None:
            continue
        video_stream = stream
        if disposition.get("attached_pic") != 1:
            break

    duration = _parse_float(fmt.get("duration"), 0.0)
    if duration <= 0.0 and video_stream is not None:
        duration = _parse_float(video_stream.get("duration"), 0.0)

    width = int(video_stream.get("width") or 0) if video_stream else 0
    height = int(video_stream.get("height") or 0) if video_stream else 0
    fps = 0.0
    if video_stream:
        fps = _parse_frame_rate(video_stream.get("avg_frame_rate"))
        if fps <= 0.0:
            fps = _parse_frame_rate(video_stream.get("r_frame_rate"))

    audio_streams: list[AudioStreamInfo] = []
    audio_idx = 0
    for stream in streams:
        if stream.get("codec_type") != "audio":
            continue
        tags = stream.get("tags") or {}
        audio_streams.append(
            AudioStreamInfo(
                index=int(stream.get("index", audio_idx)),
                audio_index=audio_idx,
                codec_name=str(stream.get("codec_name") or ""),
                channels=int(stream.get("channels") or 0),
                sample_rate=int(stream.get("sample_rate") or 0),
                language=tags.get("language"),
                title=tags.get("title"),
                bitrate=_parse_optional_int(stream.get("bit_rate")),
            )
        )
        audio_idx += 1

    return {
        "duration": duration,
        "width": width,
        "height": height,
        "fps": fps,
        "audio_streams": audio_streams,
    }


def generate_thumbnail(
    file_path: str | Path,
    out_path: str | Path,
    timestamp: float = 1.0,
) -> Path:
    """Extract a single thumbnail frame from a video clip using bundled ffmpeg."""
    src = Path(file_path)
    if not src.is_file():
        raise FileNotFoundError(f"Media file not found: '{src}'")

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_path()

    seek_sec = max(0.0, float(timestamp))
    attempts = [seek_sec] if seek_sec == 0.0 else [seek_sec, 0.0]
    last_stderr = ""

    for ts in attempts:
        cmd = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(src),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(dst),
        ]
        proc = subprocess.run(cmd, check=False, **_subprocess_kwargs())
        last_stderr = (proc.stderr or "").strip()
        if proc.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
            return dst

    raise RuntimeError(
        f"Failed to generate thumbnail for '{src}' at '{dst}': {last_stderr}"
    )


def detect_available_encoders() -> list[str]:
    """Probe hardware H.264 encoders via a 1-frame lavfi null encode, ending with libx264."""
    ffmpeg = get_ffmpeg_path()
    available: list[str] = []

    for encoder in _HW_ENCODERS:
        cmd = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.1",
            "-frames:v",
            "1",
            "-c:v",
            encoder,
            "-f",
            "null",
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                check=False,
                timeout=15,
                **_subprocess_kwargs(),
            )
            if proc.returncode == 0:
                available.append(encoder)
        except (subprocess.TimeoutExpired, OSError):
            continue

    available.append("libx264")
    return available


__all__ = [
    "get_ffmpeg_path",
    "get_ffprobe_path",
    "probe_clip",
    "generate_thumbnail",
    "detect_available_encoders",
]
