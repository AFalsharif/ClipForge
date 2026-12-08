"""Visual motion, flash, static-menu, and ROI-gated RapidOCR HUD scanner."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import IO, Any, Callable

import numpy as np

from app.media.ffmpeg_utils import get_ffmpeg_path, probe_clip
from app.ml.arabic_text import normalize_arabic
from app.models.clip_item import VisualEvent

logger = logging.getLogger(__name__)

FRAME_WIDTH: int = 960
FRAME_HEIGHT: int = 540
FRAME_CHANNELS: int = 3
FRAME_BYTES: int = FRAME_WIDTH * FRAME_HEIGHT * FRAME_CHANNELS

_STATIC_MOTION_THRESHOLD: float = 1.8
_STATIC_MIN_DURATION_SEC: float = 4.0
_STATIC_EMIT_INTERVAL_SEC: float = 2.0

_ROI_CHANGE_THRESHOLD: float = 4.0
_EVENT_DEDUP_WINDOW_SEC: float = 2.5
_MIN_OCR_CONFIDENCE: float = 0.45

# Normalized HUD regions mapped to pixel bounds (y0, y1, x0, x1) on a 960x540 frame.
_HUD_ROIS: dict[str, tuple[int, int, int, int]] = {
    "center_popup": (
        int(round(0.10 * FRAME_HEIGHT)),
        int(round(0.58 * FRAME_HEIGHT)),
        int(round(0.18 * FRAME_WIDTH)),
        int(round(0.82 * FRAME_WIDTH)),
    ),
    "top_right_killfeed": (
        0,
        int(round(0.32 * FRAME_HEIGHT)),
        int(round(0.62 * FRAME_WIDTH)),
        FRAME_WIDTH,
    ),
    "left_chat": (
        0,
        int(round(0.42 * FRAME_HEIGHT)),
        0,
        int(round(0.38 * FRAME_WIDTH)),
    ),
}

# Longer/specific phrases must precede shorter sub-phrases (e.g. SHOT ON GOAL before GOAL).
_HIGH_IMPACT_PATTERNS: tuple[tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"\bEPIC\s+SAVE\b", re.IGNORECASE), "EPIC SAVE", 6.8),
    (re.compile(r"\bHAT\s+TRICK\b", re.IGNORECASE), "HAT TRICK", 6.8),
    (re.compile(r"\bDOUBLE\s+KILL\b", re.IGNORECASE), "DOUBLE KILL", 6.0),
    (re.compile(r"\bTRIPLE\s+KILL\b", re.IGNORECASE), "TRIPLE KILL", 6.6),
    (re.compile(r"\bMEGA\s+KILL\b", re.IGNORECASE), "MEGA KILL", 7.2),
    (re.compile(r"\bTEAM\s+WIPE\b", re.IGNORECASE), "TEAM WIPE", 7.2),
    (re.compile(r"\bSQUAD\s+WIPE\b", re.IGNORECASE), "SQUAD WIPE", 7.2),
    (re.compile(r"\bQUAD(?:\s+KILL)?\b", re.IGNORECASE), "QUAD", 7.0),
    (re.compile(r"\bSCORED\b", re.IGNORECASE), "SCORED", 6.8),
    (re.compile(r"\bGOAL\b", re.IGNORECASE), "GOAL", 6.8),
    (re.compile(r"\bSAVIOR\b", re.IGNORECASE), "SAVIOR", 5.8),
    (re.compile(r"\bPLAYMAKER\b", re.IGNORECASE), "PLAYMAKER", 5.8),
    (re.compile(r"\bACE\b", re.IGNORECASE), "ACE", 7.2),
    (re.compile(r"\bCLUTCH\b", re.IGNORECASE), "CLUTCH", 7.0),
    (re.compile(r"\bHEADSHOT\b", re.IGNORECASE), "HEADSHOT", 5.8),
    (re.compile(r"\bVICTORY\b", re.IGNORECASE), "VICTORY", 7.0),
    (re.compile(r"\bWINNER\b", re.IGNORECASE), "WINNER", 6.8),
    (re.compile(r"(?<!\w)هدف(?!\w)"), "هدف", 6.8),
    (re.compile(r"(?<!\w)فوز(?!\w)"), "فوز", 6.8),
    (re.compile(r"(?<!\w)انقاذ(?!\w)"), "انقاذ", 6.0),
)

_MEDIUM_IMPACT_PATTERNS: tuple[tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"\bSHOT\s+ON\s+GOAL\b", re.IGNORECASE), "SHOT ON GOAL", 4.2),
    (re.compile(r"\bCENTER\s+BALL\b", re.IGNORECASE), "CENTER BALL", 3.8),
    (re.compile(r"\bCLEAR\s+BALL\b", re.IGNORECASE), "CLEAR BALL", 3.8),
    (re.compile(r"\bFIRST\s+TOUCH\b", re.IGNORECASE), "FIRST TOUCH", 3.6),
    (re.compile(r"\bELIMINATED\b", re.IGNORECASE), "ELIMINATED", 4.3),
    (re.compile(r"\bKNOCKED\b", re.IGNORECASE), "KNOCKED", 4.2),
    (re.compile(r"\bASSIST\b", re.IGNORECASE), "ASSIST", 3.8),
    (re.compile(r"\bSAVE\b", re.IGNORECASE), "SAVE", 4.2),
)

_SCORE_POPUP_RE = re.compile(r"(?<!\d)\+(\d{2,3})(?!\d)")

_KILLFEED_KEYWORD_RE = re.compile(
    r"\b(?:KILL|HEADSHOT|ELIMINATED|KNOCKED|WIPE|ACE|ASSIST|SAVED|SCORED|DOWNED)\b"
    r"|(?<!\w)(?:قتل|هيدشوت|انقاذ)(?!\w)",
    re.IGNORECASE,
)
_NOISE_LINE_RE = re.compile(r"^[\d\s:./%+-]+$")
_WORD_CHARS_RE = re.compile(r"[A-Za-z\u0600-\u06FF]{2,}")

_CHAT_PHRASE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bWHAT\s+A\s+SAVE\b", re.IGNORECASE), "WHAT A SAVE"),
    (re.compile(r"\bNICE\s+SHOT\b", re.IGNORECASE), "NICE SHOT"),
    (re.compile(r"\bGREAT\s+PASS\b", re.IGNORECASE), "GREAT PASS"),
    (re.compile(r"\bCLOSE\s+ONE\b", re.IGNORECASE), "CLOSE ONE"),
    (re.compile(r"\bNO\s+WAY\b", re.IGNORECASE), "NO WAY"),
    (re.compile(r"\bOMG\b", re.IGNORECASE), "OMG"),
    (re.compile(r"\bWOW\b", re.IGNORECASE), "WOW"),
    (re.compile(r"\bCALCULATED\b", re.IGNORECASE), "CALCULATED"),
    (re.compile(r"\bGG\b", re.IGNORECASE), "GG"),
    (re.compile(r"\bLOL\b", re.IGNORECASE), "LOL"),
    (re.compile(r"\bLMAO\b", re.IGNORECASE), "LMAO"),
    (re.compile(r"(?<!\w)(?:كفو|والله|يا ساتر|ابلع|عاش)(?!\w)"), "ARABIC CHAT"),
)

_OCR_INIT_LOCK = threading.Lock()
_OCR_CALL_LOCK = threading.Lock()
_OCR_INSTANCE: Any = None
_OCR_INIT_FAILED: bool = False


def _get_ocr_engine() -> Any | None:
    """Lazily initialize and return the thread-safe RapidOCR singleton."""
    global _OCR_INSTANCE, _OCR_INIT_FAILED
    if _OCR_INSTANCE is not None:
        return _OCR_INSTANCE
    if _OCR_INIT_FAILED:
        return None
    with _OCR_INIT_LOCK:
        if _OCR_INSTANCE is not None:
            return _OCR_INSTANCE
        if _OCR_INIT_FAILED:
            return None
        try:
            from rapidocr import RapidOCR

            _OCR_INSTANCE = RapidOCR()
        except Exception as exc:
            logger.warning("RapidOCR initialization failed; HUD OCR disabled: %s", exc)
            _OCR_INIT_FAILED = True
            return None
        return _OCR_INSTANCE


def _choose_sample_fps(duration: float) -> float:
    """Select adaptive sampling FPS from clip duration."""
    if duration <= 180.0:
        return 1.5
    if duration <= 900.0:
        return 1.0
    return 0.5


def _ffmpeg_popen_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kwargs


def _read_exact(stream: IO[bytes], size: int) -> bytes:
    """Read exactly ``size`` bytes from a binary stream, returning b'' at EOF."""
    chunk = stream.read(size)
    if not chunk:
        return b""
    if len(chunk) == size:
        return chunk
    parts = [chunk]
    remaining = size - len(chunk)
    while remaining > 0:
        more = stream.read(remaining)
        if not more:
            return b""
        parts.append(more)
        remaining -= len(more)
    return b"".join(parts)


def _compute_luminance(frame_rgb: np.ndarray) -> np.ndarray:
    """Compute float32 Rec.601 luminance Y for a (H, W, 3) uint8 RGB frame."""
    y = frame_rgb[:, :, 0].astype(np.float32)
    y *= np.float32(0.299)
    y += frame_rgb[:, :, 1] * np.float32(0.587)
    y += frame_rgb[:, :, 2] * np.float32(0.114)
    return y


def _flush_static_span(samples: list[float], events: list[VisualEvent]) -> None:
    """Emit static_menu events spaced ~2s apart when idle duration >= 4.0s."""
    if len(samples) < 2:
        return
    if (samples[-1] - samples[0]) < _STATIC_MIN_DURATION_SEC:
        return

    last_emitted: float | None = None
    for ts in samples:
        if last_emitted is None or (ts - last_emitted) >= (_STATIC_EMIT_INTERVAL_SEC - 0.05):
            events.append(
                VisualEvent(
                    time=round(ts, 3),
                    kind="static_menu",
                    score=-2.0,
                    label="Static menu / idle",
                )
            )
            last_emitted = ts


def _extract_ocr_lines(ocr_engine: Any, roi_rgb: np.ndarray) -> list[str]:
    """Run RapidOCR on an RGB ROI crop and return confidence-filtered text lines."""
    if roi_rgb.size == 0 or int(np.ptp(roi_rgb)) < 12:
        return []
    try:
        with _OCR_CALL_LOCK:
            result = ocr_engine(roi_rgb)
    except Exception as exc:
        logger.debug("RapidOCR call failed on ROI: %s", exc)
        return []

    if result is None:
        return []
    txts = getattr(result, "txts", None) or ()
    scores = getattr(result, "scores", None)
    lines: list[str] = []
    for idx, raw_txt in enumerate(txts):
        text = str(raw_txt or "").strip()
        if not text:
            continue
        if scores is not None and idx < len(scores):
            try:
                if float(scores[idx]) < _MIN_OCR_CONFIDENCE:
                    continue
            except (TypeError, ValueError):
                pass
        lines.append(text)
    return lines


def _normalize_ocr_text(lines: list[str]) -> str:
    joined = " ".join(lines)
    norm_ar = normalize_arabic(joined)
    return re.sub(r"\s+", " ", norm_ar).strip()


def _match_center_popup(
    lines: list[str],
) -> tuple[str, frozenset[str], float, str] | None:
    """Match center popup text against high- and medium-impact HUD banner patterns."""
    combined = _normalize_ocr_text(lines)
    if not combined:
        return None

    # Mask compound medium/high phrases so e.g. "SHOT ON GOAL" doesn't also match "GOAL".
    scan_text = combined
    matched_tags: list[str] = []
    best_score = 0.0

    # Check SHOT ON GOAL before GOAL
    shot_on_goal_re, shot_label, shot_score = _MEDIUM_IMPACT_PATTERNS[0]
    if shot_on_goal_re.search(scan_text):
        matched_tags.append(shot_label)
        best_score = max(best_score, shot_score)
        scan_text = shot_on_goal_re.sub(" ", scan_text)

    has_high = False
    for pattern, label, score in _HIGH_IMPACT_PATTERNS:
        if pattern.search(scan_text):
            matched_tags.append(label)
            best_score = max(best_score, score)
            scan_text = pattern.sub(" ", scan_text)
            has_high = True

    for pattern, label, score in _MEDIUM_IMPACT_PATTERNS[1:]:
        if pattern.search(scan_text):
            matched_tags.append(label)
            best_score = max(best_score, score)
            scan_text = pattern.sub(" ", scan_text)

    score_match = _SCORE_POPUP_RE.search(combined)
    if score_match:
        pts_str = f"+{score_match.group(1)}"
        matched_tags.append(pts_str)
        pts_val = int(score_match.group(1))
        pts_score = 4.1 if pts_val >= 100 else 3.8
        best_score = max(best_score, pts_score)

    if not matched_tags:
        return None

    if has_high:
        # Small boost when multiple banner cues (e.g. SCORED +100) appear together.
        final_score = min(7.5, max(5.0, best_score + 0.3 * max(0, len(matched_tags) - 1)))
    else:
        final_score = min(4.5, max(3.5, best_score + 0.2 * max(0, len(matched_tags) - 1)))

    label_text = " ".join(matched_tags[:3])
    return ("hud_banner", frozenset(matched_tags), round(final_score, 2), label_text)


def _match_killfeed(
    lines: list[str],
) -> tuple[str, frozenset[str], float, str] | None:
    """Detect killfeed updates in top_right_killfeed."""
    valid_lines: list[str] = []
    has_keyword = False
    for line in lines:
        norm = _normalize_ocr_text([line])
        if not norm or _NOISE_LINE_RE.match(norm):
            continue
        words = _WORD_CHARS_RE.findall(norm)
        kw_hit = bool(_KILLFEED_KEYWORD_RE.search(norm) or _SCORE_POPUP_RE.search(norm))
        if kw_hit:
            has_keyword = True
            valid_lines.append(norm)
        elif len(words) >= 2:
            valid_lines.append(norm)

    if not valid_lines:
        return None

    score = 3.6 + 0.55 * min(2, len(valid_lines) - 1) + (0.8 if has_keyword else 0.0)
    score = round(min(5.5, max(3.5, score)), 2)

    tokens = frozenset(
        tok.upper()
        for ln in valid_lines[:2]
        for tok in _WORD_CHARS_RE.findall(ln)[:4]
    )
    if not tokens:
        tokens = frozenset({"KILLFEED"})

    preview = " | ".join(valid_lines[:2])[:64]
    return ("killfeed", tokens, score, f"Killfeed: {preview}")


def _match_left_chat(
    lines: list[str],
) -> tuple[str, frozenset[str], float, str] | None:
    """Detect quick-chat phrases or multi-line chat bursts in left_chat."""
    combined = _normalize_ocr_text(lines)
    if not combined:
        return None

    matched_phrases: list[str] = []
    for pattern, label in _CHAT_PHRASE_PATTERNS:
        if pattern.search(combined):
            matched_phrases.append(label)

    meaningful_lines = [
        _normalize_ocr_text([ln])
        for ln in lines
        if len(_WORD_CHARS_RE.findall(_normalize_ocr_text([ln]))) >= 1
        and not _NOISE_LINE_RE.match(ln.strip())
    ]

    if matched_phrases:
        score = min(3.5, 2.9 + 0.3 * max(0, len(matched_phrases) - 1))
        tags = frozenset(matched_phrases)
        return ("chat_burst", tags, round(score, 2), f"Chat: {', '.join(matched_phrases[:2])}")

    if len(meaningful_lines) >= 2:
        score = min(3.4, 2.5 + 0.3 * min(3, len(meaningful_lines) - 2))
        tokens = frozenset(
            tok.upper()
            for ln in meaningful_lines[:2]
            for tok in _WORD_CHARS_RE.findall(ln)[:3]
        )
        preview = " | ".join(meaningful_lines[:2])[:56]
        return ("chat_burst", tokens or frozenset({"CHAT"}), round(score, 2), f"Chat burst: {preview}")

    return None


def _match_roi_event(
    roi_name: str,
    lines: list[str],
) -> tuple[str, frozenset[str], float, str] | None:
    if not lines:
        return None
    if roi_name == "center_popup":
        return _match_center_popup(lines)
    if roi_name == "top_right_killfeed":
        return _match_killfeed(lines)
    if roi_name == "left_chat":
        return _match_left_chat(lines)
    return None


def _emit_deduped_ocr_event(
    t: float,
    detection: tuple[str, frozenset[str], float, str],
    events: list[VisualEvent],
    recent_entries: list[dict[str, Any]],
) -> None:
    """Deduplicate consecutive identical/overlapping OCR labels within 2.5s, keeping onset."""
    kind, tags, score, label = detection
    for entry in reversed(recent_entries):
        if entry["kind"] != kind:
            continue
        if (t - entry["last_seen"]) > _EVENT_DEDUP_WINDOW_SEC:
            continue
        overlap = entry["tags"] & tags
        same_label = entry["label"].lower() == label.lower()
        if overlap or same_label:
            entry["last_seen"] = t
            idx = entry["event_idx"]
            if score > events[idx].score:
                events[idx].score = score
            if len(tags) > len(entry["tags"]):
                entry["tags"] = tags
                events[idx].label = label
            return

    events.append(VisualEvent(time=t, kind=kind, score=score, label=label))
    recent_entries.append(
        {
            "kind": kind,
            "tags": tags,
            "label": label,
            "last_seen": t,
            "event_idx": len(events) - 1,
        }
    )


def _emit_progress(
    callback: Callable[[str], None] | None,
    message: str,
) -> None:
    if callback is None:
        return
    try:
        callback(message)
    except Exception:
        pass


def scan_visual_events(
    file_path: str | Path,
    duration: float = 0.0,
    progress_callback: Callable[[str], None] | None = None,
) -> list[VisualEvent]:
    """Stream video frames via bundled FFmpeg and detect motion, flash, menu, and HUD OCR events."""
    target = Path(file_path)
    if not target.is_file():
        return []

    clip_duration = float(duration or 0.0)
    if clip_duration <= 0.0:
        try:
            meta = probe_clip(target)
            clip_duration = float(meta.get("duration") or 0.0)
        except Exception as exc:
            logger.warning("Failed to probe '%s' for visual scan: %s", target, exc)
            return []

    if clip_duration <= 0.0:
        return []

    try:
        ffmpeg = get_ffmpeg_path()
    except FileNotFoundError as exc:
        logger.warning("Bundled ffmpeg unavailable for visual scan: %s", exc)
        return []

    sample_fps = _choose_sample_fps(clip_duration)
    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(target),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"scale={FRAME_WIDTH}:{FRAME_HEIGHT}:flags=bilinear,fps={sample_fps}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]

    _emit_progress(progress_callback, "Scanning visual motion & HUD...")

    try:
        proc = subprocess.Popen(cmd, **_ffmpeg_popen_kwargs())
    except OSError as exc:
        logger.warning("Failed to start ffmpeg visual scan for '%s': %s", target, exc)
        return []

    ocr_engine = _get_ocr_engine()
    events: list[VisualEvent] = []
    recent_ocr_entries: list[dict[str, Any]] = []
    last_ocr_rois: dict[str, np.ndarray | None] = {name: None for name in _HUD_ROIS}

    prev_y: np.ndarray | None = None
    prev_mean_y: float = 0.0
    prev_t: float = 0.0
    baseline_motion: float = 0.0
    last_flash_t: float | None = None
    static_samples: list[float] = []

    expected_frames = max(1, int(round(clip_duration * sample_fps)))
    report_step = max(10, expected_frames // 5)
    frame_idx = 0

    try:
        stdout = proc.stdout
        if stdout is None:
            return []

        while True:
            raw = _read_exact(stdout, FRAME_BYTES)
            if not raw:
                break

            frame_rgb = np.frombuffer(raw, dtype=np.uint8).reshape(
                (FRAME_HEIGHT, FRAME_WIDTH, FRAME_CHANNELS)
            )
            t = round(frame_idx / sample_fps, 3)

            y = _compute_luminance(frame_rgb)
            mean_y = float(np.mean(y))

            if prev_y is not None:
                motion = float(np.mean(np.abs(y - prev_y)))
                luma_jump = mean_y - prev_mean_y
                abs_luma_jump = abs(luma_jump)

                is_bright_flash = luma_jump >= 24.0 or abs_luma_jump >= 35.0
                is_motion_burst = (
                    motion >= 28.0
                    and motion >= (baseline_motion * 2.2 + 12.0)
                )
                if is_bright_flash or is_motion_burst:
                    strength = max(
                        luma_jump / 40.0,
                        abs_luma_jump / 55.0,
                        (motion - baseline_motion) / 45.0,
                    )
                    score = round(min(4.0, max(2.0, 2.0 + strength * 1.4)), 2)
                    label = "Bright flash" if luma_jump >= 24.0 else "Sudden action burst"
                    if last_flash_t is None or (t - last_flash_t) >= _EVENT_DEDUP_WINDOW_SEC:
                        events.append(
                            VisualEvent(
                                time=t,
                                kind="flash_action",
                                score=score,
                                label=label,
                            )
                        )
                        last_flash_t = t
                else:
                    if frame_idx == 1:
                        baseline_motion = motion
                    else:
                        baseline_motion = 0.85 * baseline_motion + 0.15 * motion

                if motion < _STATIC_MOTION_THRESHOLD:
                    if not static_samples:
                        static_samples.append(prev_t)
                    static_samples.append(t)
                elif static_samples:
                    _flush_static_span(static_samples, events)
                    static_samples.clear()

            if ocr_engine is not None:
                for roi_name, (y0, y1, x0, x1) in _HUD_ROIS.items():
                    roi_rgb = frame_rgb[y0:y1, x0:x1]
                    prev_roi = last_ocr_rois[roi_name]
                    if prev_roi is not None:
                        roi_mad = float(
                            np.mean(
                                np.abs(
                                    roi_rgb.astype(np.int16) - prev_roi.astype(np.int16)
                                )
                            )
                        )
                        if roi_mad < _ROI_CHANGE_THRESHOLD:
                            continue

                    last_ocr_rois[roi_name] = roi_rgb.copy()
                    ocr_lines = _extract_ocr_lines(ocr_engine, roi_rgb)
                    detection = _match_roi_event(roi_name, ocr_lines)
                    if detection is not None:
                        _emit_deduped_ocr_event(t, detection, events, recent_ocr_entries)

            prev_y = y
            prev_mean_y = mean_y
            prev_t = t
            frame_idx += 1

            if frame_idx % report_step == 0:
                pct = min(99, int(round((frame_idx / expected_frames) * 100)))
                _emit_progress(progress_callback, f"Scanning visual HUD ({pct}%)...")

        if static_samples:
            _flush_static_span(static_samples, events)
            static_samples.clear()

    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    events.sort(key=lambda ev: (ev.time, -ev.score))
    _emit_progress(progress_callback, f"Visual scan complete ({len(events)} events)")
    return events


__all__ = ["scan_visual_events"]
