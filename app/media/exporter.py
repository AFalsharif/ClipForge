"""FFmpeg filtergraph builder and montage exporter with HW encoder auto-detection."""

from __future__ import annotations

import dataclasses
import queue
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from app.media.ffmpeg_utils import (
    detect_available_encoders,
    get_ffmpeg_path,
    probe_clip,
)
from app.models.clip_item import ClipItem

VALID_TRANSITIONS: frozenset[str] = frozenset({"hard_cut", "crossfade", "fade_black"})


@dataclass
class ExportConfig:
    """Configuration for montage video/audio rendering."""

    width: int = 1920
    height: int = 1080
    fps: int = 60
    transition: str = "crossfade"
    transition_sec: float = 0.35
    volume_leveling: bool = True
    encoder: str = "auto"
    quality: int = 20


def _subprocess_creationflags() -> int:
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return int(subprocess.CREATE_NO_WINDOW)
    return 0


def _fmt_num(value: float) -> str:
    """Format a float cleanly for FFmpeg filter expressions without scientific notation."""
    clean = 0.0 if abs(value) < 1e-9 else float(value)
    text = f"{clean:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def resolve_encoder(requested: str = "auto") -> str:
    """Resolve the active H.264 encoder using ``detect_available_encoders()``.

    When ``requested`` is ``"auto"``, picks the first detected hardware encoder
    or falls back to ``"libx264"``. Explicit encoder names are validated against
    detected encoders, falling back to ``"libx264"`` if unavailable.
    """
    available = detect_available_encoders()
    req = (requested or "auto").strip().lower()

    if req == "auto":
        for enc in available:
            if enc != "libx264":
                return enc
        return "libx264"

    if req in available:
        return req
    return "libx264"


def _encoder_flags(encoder: str, quality: int) -> list[str]:
    q = str(int(quality))
    if encoder == "h264_nvenc":
        return ["-preset", "p4", "-rc", "vbr", "-cq", q, "-b:v", "0", "-profile:v", "high"]
    if encoder == "h264_amf":
        return ["-quality", "balanced"]
    if encoder == "h264_qsv":
        return ["-global_quality", q]
    return ["-preset", "fast", "-crf", q]


def _resolve_clip_trim(clip: ClipItem) -> tuple[float, float, float]:
    """Return validated ``(trim_start, trim_end, duration)`` for a clip."""
    start = float(clip.trim_start)
    end = float(clip.trim_end) if clip.trim_end > 0.0 else float(clip.duration)
    if clip.duration > 0.0 and end > clip.duration:
        end = float(clip.duration)

    if start < 0.0 or end <= start:
        raise ValueError(
            f"Invalid trim range for clip '{clip.id}' ({clip.filename}): "
            f"start={start}, end={end}, duration={clip.duration}"
        )
    return start, end, end - start


def _select_audio_track(clip: ClipItem) -> int:
    stream_count = len(clip.audio_streams)
    if stream_count <= 0:
        return 0
    requested = 0 if clip.selected_audio_track is None else int(clip.selected_audio_track)
    return max(0, min(requested, stream_count - 1))


def build_filtergraph(
    clips: Sequence[ClipItem],
    config: ExportConfig,
) -> tuple[str, float]:
    """Build a pure FFmpeg ``filter_complex`` script and expected total duration.

    Only clips with ``clip.keep == True`` are included. Raises ``ValueError`` if
    no kept clips remain, if any clip has a non-positive trim duration, or if
    ``config`` contains invalid parameters.
    """
    if config.width <= 0 or config.height <= 0:
        raise ValueError(f"Invalid output dimensions: {config.width}x{config.height}")
    if config.fps <= 0:
        raise ValueError(f"Invalid output fps: {config.fps}")
    if config.transition not in VALID_TRANSITIONS:
        raise ValueError(
            f"Unsupported transition '{config.transition}'. "
            f"Expected one of: {sorted(VALID_TRANSITIONS)}"
        )

    kept_clips = [clip for clip in clips if clip.keep]
    if not kept_clips:
        raise ValueError("No kept clips available to build montage filtergraph")

    w = int(config.width)
    h = int(config.height)
    fps = int(config.fps)
    single_clip = len(kept_clips) == 1

    lines: list[str] = []
    durations: list[float] = []

    for idx, clip in enumerate(kept_clips):
        start, end, dur = _resolve_clip_trim(clip)
        durations.append(dur)

        v_label = "vout" if single_clip else f"v{idx}"
        a_label = "aout" if single_clip else f"a{idx}"

        v_chain = (
            f"[{idx}:v:0]"
            f"trim=start={_fmt_num(start)}:end={_fmt_num(end)},"
            f"setpts=PTS-STARTPTS,"
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,"
            f"setsar=1,"
            f"fps={fps},"
            f"format=yuv420p"
            f"[{v_label}]"
        )
        lines.append(v_chain)

        if clip.audio_streams:
            track_idx = _select_audio_track(clip)
            a_filters = [
                f"atrim=start={_fmt_num(start)}:end={_fmt_num(end)}",
                "asetpts=PTS-STARTPTS",
                "aresample=48000",
                "aformat=sample_fmts=fltp:channel_layouts=stereo",
            ]
            if config.volume_leveling:
                a_filters.extend(
                    [
                        "loudnorm=I=-14:TP=-1.5:LRA=11",
                        "aresample=48000",
                        "aformat=sample_fmts=fltp:channel_layouts=stereo",
                    ]
                )
            a_chain = f"[{idx}:a:{track_idx}]{','.join(a_filters)}[{a_label}]"
        else:
            a_chain = (
                f"anullsrc=channel_layout=stereo:sample_rate=48000,"
                f"atrim=duration={_fmt_num(dur)},"
                f"asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo"
                f"[{a_label}]"
            )
        lines.append(a_chain)

    if single_clip:
        return ";\n".join(lines), durations[0]

    use_hard_cut = config.transition == "hard_cut" or config.transition_sec <= 0.0
    if use_hard_cut:
        concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(len(kept_clips)))
        lines.append(f"{concat_inputs}concat=n={len(kept_clips)}:v=1:a=1[vout][aout]")
        return ";\n".join(lines), float(sum(durations))

    xfade_mode = "fade" if config.transition == "crossfade" else "fadeblack"
    v_prev = "v0"
    a_prev = "a0"
    acc_duration = durations[0]

    for idx in range(1, len(kept_clips)):
        max_join_trans = 0.4 * min(durations[idx - 1], durations[idx])
        join_trans = min(float(config.transition_sec), max_join_trans)
        offset = acc_duration - join_trans
        acc_duration = acc_duration + durations[idx] - join_trans

        is_last = idx == len(kept_clips) - 1
        v_next = "vout" if is_last else f"vx{idx}"
        a_next = "aout" if is_last else f"ax{idx}"

        lines.append(
            f"[{v_prev}][v{idx}]xfade=transition={xfade_mode}:"
            f"duration={_fmt_num(join_trans)}:offset={_fmt_num(offset)}[{v_next}]"
        )
        lines.append(
            f"[{a_prev}][a{idx}]acrossfade=d={_fmt_num(join_trans)}:c1=tri:c2=tri[{a_next}]"
        )
        v_prev = v_next
        a_prev = a_next

    return ";\n".join(lines), float(acc_duration)


def _prepare_clip_for_export(clip: ClipItem) -> ClipItem:
    """Ensure clip exists on disk and has probed duration/audio metadata."""
    if not clip.file_path.is_file():
        raise FileNotFoundError(f"Clip media file not found: '{clip.file_path}'")

    if clip.duration > 0.0 and clip.audio_streams:
        return clip

    meta = probe_clip(clip.file_path)
    duration = clip.duration if clip.duration > 0.0 else float(meta.get("duration") or 0.0)
    width = clip.width if clip.width > 0 else int(meta.get("width") or 0)
    height = clip.height if clip.height > 0 else int(meta.get("height") or 0)
    fps = clip.fps if clip.fps > 0.0 else float(meta.get("fps") or 0.0)
    audio_streams = clip.audio_streams or list(meta.get("audio_streams") or [])

    return dataclasses.replace(
        clip,
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        audio_streams=audio_streams,
    )


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)
    except OSError:
        pass


def export_montage(
    clips: Sequence[ClipItem],
    output_path: str | Path,
    config: ExportConfig,
    progress_callback: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Render kept clips into a single montage MP4 using bundled FFmpeg."""
    if cancel_check is not None and cancel_check():
        raise RuntimeError("Export cancelled")

    kept = [clip for clip in clips if clip.keep]
    if not kept:
        raise ValueError("No kept clips available to export")

    prepared_clips = [_prepare_clip_for_export(clip) for clip in kept]
    filter_script, expected_duration = build_filtergraph(prepared_clips, config)
    encoder = resolve_encoder(config.encoder)
    ffmpeg = get_ffmpeg_path()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if progress_callback is not None:
        progress_callback(0.0, f"Starting export ({encoder})...")

    script_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".ffscript.txt",
            encoding="utf-8",
            newline="\n",
            delete=False,
        ) as tmp_file:
            tmp_file.write(filter_script)
            script_path = Path(tmp_file.name)

        cmd: list[str] = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostats",
            "-y",
        ]
        for clip in prepared_clips:
            cmd.extend(["-i", str(clip.file_path)])

        cmd.extend(
            [
                "-/filter_complex",
                str(script_path),
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                encoder,
                "-pix_fmt",
                "yuv420p",
                *_encoder_flags(encoder, config.quality),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-progress",
                "pipe:1",
                str(out),
            ]
        )

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        creationflags = _subprocess_creationflags()
        if creationflags:
            popen_kwargs["creationflags"] = creationflags

        proc = subprocess.Popen(cmd, **popen_kwargs)

        stderr_lines: list[str] = []
        stdout_queue: queue.Queue[str | None] = queue.Queue()

        def _drain_stderr() -> None:
            assert proc.stderr is not None
            try:
                for line in proc.stderr:
                    stderr_lines.append(line)
            finally:
                proc.stderr.close()

        def _drain_stdout() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    stdout_queue.put(line)
            finally:
                proc.stdout.close()
                stdout_queue.put(None)

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stdout_thread = threading.Thread(target=_drain_stdout, daemon=True)
        stderr_thread.start()
        stdout_thread.start()

        pending_time_us: int | None = None
        last_reported_fraction = 0.0
        stdout_eof = False

        while not stdout_eof:
            if cancel_check is not None and cancel_check():
                _terminate_process(proc)
                if out.is_file():
                    try:
                        out.unlink()
                    except OSError:
                        pass
                raise RuntimeError("Export cancelled")

            try:
                line = stdout_queue.get(timeout=0.1)
            except queue.Empty:
                if proc.poll() is not None and stdout_queue.empty():
                    break
                continue

            if line is None:
                stdout_eof = True
                break

            stripped = line.strip()
            if "=" not in stripped:
                continue

            key, value = stripped.split("=", 1)
            if key in ("out_time_us", "out_time_ms"):
                try:
                    parsed_us = int(value)
                except ValueError:
                    continue
                if parsed_us >= 0:
                    pending_time_us = parsed_us
            elif key == "progress":
                if value == "continue" and pending_time_us is not None:
                    if expected_duration > 0.0:
                        current_sec = pending_time_us / 1_000_000.0
                        fraction = min(0.99, max(last_reported_fraction, current_sec / expected_duration))
                        last_reported_fraction = fraction
                        if progress_callback is not None:
                            progress_callback(
                                fraction,
                                f"Encoding {current_sec:.1f}s / {expected_duration:.1f}s...",
                            )
                    pending_time_us = None
                elif value == "end":
                    pending_time_us = None

        return_code = proc.wait()
        stderr_thread.join(timeout=2.0)
        stdout_thread.join(timeout=2.0)

        if cancel_check is not None and cancel_check():
            if out.is_file():
                try:
                    out.unlink()
                except OSError:
                    pass
            raise RuntimeError("Export cancelled")

        if return_code != 0:
            stderr_text = "".join(stderr_lines).strip()
            raise RuntimeError(
                f"FFmpeg montage export failed (exit {return_code}, encoder={encoder}): {stderr_text}"
            )

        if not out.is_file() or out.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg finished without creating a valid output file at '{out}'")

        if progress_callback is not None:
            progress_callback(1.0, "Export complete")

        return out
    finally:
        if script_path is not None and script_path.exists():
            try:
                script_path.unlink()
            except OSError:
                pass


__all__ = [
    "VALID_TRANSITIONS",
    "ExportConfig",
    "resolve_encoder",
    "build_filtergraph",
    "export_montage",
]
