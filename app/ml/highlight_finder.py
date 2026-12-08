"""Deterministic v2 highlight scoring, dynamic windowing, and multi-segment clip analysis."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

import app.config as app_config
from app.config import AppSettings
from app.ml.arabic_text import match_keywords
from app.ml.spike_detector import AudioSpike, detect_audio_spikes
from app.models.clip_item import (
    ClipItem,
    HighlightCandidate,
    TranscriptSegment,
    VisualEvent,
)

_GRID_STEP_SEC: float = 0.5
_SPIKE_KERNEL_SIGMA_SEC: float = 1.5
_SPIKE_KERNEL_CUTOFF_SEC: float = 4.5
_VISUAL_KERNEL_SIGMA_SEC: float = 2.0
_VISUAL_KERNEL_CUTOFF_SEC: float = 5.0
_POSITIVE_VISUAL_KINDS: frozenset[str] = frozenset(
    {"hud_banner", "killfeed", "chat_burst", "flash_action"}
)
_PLAY_ANCHOR_KINDS: frozenset[str] = frozenset(
    {"hud_banner", "killfeed", "flash_action"}
)
_SHORT_DVR_MAX_DURATION_SEC: float = 150.0


def _auto_max_candidates(duration: float, settings: AppSettings) -> int:
    """Choose the default Stage 1 candidate budget from clip duration and settings."""
    if not getattr(settings, "multi_highlight_split", True):
        return 1
    if duration <= 90.0:
        return 2
    if duration <= 180.0:
        return 3
    return min(20, max(4, int(duration // 90)))


def _recency_multiplier(t: float, duration: float) -> float:
    """Apply a smooth 1.0->1.30 tail ramp over the last 30s for short DVR clips only."""
    if duration <= 0.0 or duration > _SHORT_DVR_MAX_DURATION_SEC:
        return 1.0
    tail_window = min(30.0, duration)
    ramp_start = duration - tail_window
    if t <= ramp_start or tail_window <= 0.0:
        return 1.0
    progress = min(1.0, max(0.0, (t - ramp_start) / tail_window))
    return 1.0 + 0.30 * progress


def _normalize_score(raw_score: float) -> float:
    """Normalize raw timeline score cleanly into [0.0, 10.0] while preserving top-end order."""
    if raw_score <= 0.0:
        return 0.0
    if raw_score <= 9.0:
        return round(raw_score, 2)
    compressed = 9.0 + math.tanh((raw_score - 9.0) / 3.0)
    return round(min(10.0, compressed), 2)


def _select_play_anchor(
    peak_t: float,
    visual_events: Sequence[VisualEvent],
) -> float:
    """Find the primary visual play onset near ``peak_t`` in [peak_t - 7.0, peak_t + 2.0]."""
    in_range = [
        ev
        for ev in visual_events
        if ev.kind in _PLAY_ANCHOR_KINDS
        and ev.score > 0.0
        and (peak_t - 7.0) <= ev.time <= (peak_t + 2.0)
    ]
    if not in_range:
        return peak_t

    best = max(
        in_range,
        key=lambda ev: (
            1 if ev.kind in ("hud_banner", "killfeed") else 0,
            float(ev.score),
            -float(ev.time),
        ),
    )
    return float(best.time)


def _build_dynamic_window(
    peak_t: float,
    duration: float,
    settings: AppSettings,
    visual_events: Sequence[VisualEvent],
    transcript: Sequence[TranscriptSegment],
) -> tuple[float, float, float]:
    """Build an event-anchored [start, end] window extending through post-play reactions."""
    lead_in = max(0.0, float(settings.lead_in_sec))
    tail = max(0.0, float(settings.tail_sec))
    min_clip = max(0.0, float(settings.min_clip_sec))
    max_clip = (
        max(min_clip, float(settings.max_clip_sec))
        if settings.max_clip_sec > 0
        else duration
    )

    play_anchor = _select_play_anchor(peak_t, visual_events)
    start = max(0.0, play_anchor - lead_in)
    anchor_tail_ref = max(peak_t, play_anchor)
    end = min(duration, anchor_tail_ref + tail)

    # Extend end if active speech/laughter continues within +7.0s of peak_t / anchor
    reaction_horizon = anchor_tail_ref + 7.0
    reaction_floor = min(peak_t, play_anchor) - 1.0
    reaction_ends = [
        min(float(seg.end), anchor_tail_ref + 8.0)
        for seg in transcript
        if (seg.text or "").strip()
        and float(seg.start) <= reaction_horizon
        and float(seg.end) >= reaction_floor
    ]
    if reaction_ends:
        last_reaction_end = max(reaction_ends)
        end = max(end, min(duration, last_reaction_end + 1.0))

    # Clamp to max_clip_sec while preserving play buildup and reaction where possible
    if max_clip > 0.0 and (end - start) > max_clip:
        min_buildup = min(lead_in, max_clip * 0.45)
        max_trim_from_start = max(0.0, (play_anchor - start) - min_buildup)
        excess = (end - start) - max_clip
        trim_start_amt = min(excess, max_trim_from_start)
        start += trim_start_amt
        remaining_excess = (end - start) - max_clip
        if remaining_excess > 0.0:
            end = max(start, end - remaining_excess)

    # Enforce min_clip_sec (capped at clip duration)
    target_min = min(min_clip, duration)
    if (end - start) < target_min:
        deficit = target_min - (end - start)
        if start <= 0.0:
            end = min(duration, end + deficit)
        elif end >= duration:
            start = max(0.0, start - deficit)
        else:
            half = deficit * 0.5
            start = max(0.0, start - half)
            end = min(duration, end + half)
            remaining = target_min - (end - start)
            if remaining > 1e-6:
                if start <= 0.0:
                    end = min(duration, end + remaining)
                else:
                    start = max(0.0, start - remaining)

    start = max(0.0, min(start, duration))
    end = max(start, min(end, duration))
    return round(start, 3), round(end, 3), round(play_anchor, 3)


def _window_overlap_ratio(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter <= 0.0:
        return 0.0
    min_len = min(a[1] - a[0], b[1] - b[0])
    if min_len <= 0.0:
        return 0.0
    return inter / min_len


def _fallback_candidate(duration: float, settings: AppSettings) -> list[HighlightCandidate]:
    """Return smart fallback window when no audio, speech, or visual signals exist."""
    if duration <= _SHORT_DVR_MAX_DURATION_SEC:
        if duration <= 15.0:
            fb_start = 0.0
            fb_end = round(duration, 3)
        else:
            fb_start = round(max(0.0, duration - 14.0), 3)
            fb_end = round(max(fb_start, duration - 1.0), 3)
        return [
            HighlightCandidate(
                start=fb_start,
                end=fb_end,
                score=0.0,
                peak_time=round((fb_start + fb_end) * 0.5, 3),
                reasons=["No clear highlight (DVR tail fallback)"],
                matched_keywords=[],
                category="fallback",
            )
        ]

    fb_end = round(
        min(duration, settings.max_clip_sec if settings.max_clip_sec > 0 else duration),
        3,
    )
    return [
        HighlightCandidate(
            start=0.0,
            end=fb_end,
            score=0.0,
            peak_time=round(fb_end * 0.5, 3),
            reasons=["No clear highlight"],
            matched_keywords=[],
            category="fallback",
        )
    ]


def find_highlights(
    duration: float,
    spikes: Sequence[AudioSpike],
    transcript: Sequence[TranscriptSegment],
    settings: AppSettings,
    visual_events: Sequence[VisualEvent] = (),
    max_candidates: int | None = None,
) -> list[HighlightCandidate]:
    """Score a 0.5s timeline grid across audio, speech, and visual cues on a 0-10 scale."""
    resolved_max = (
        _auto_max_candidates(duration, settings)
        if max_candidates is None
        else int(max_candidates)
    )
    if duration <= 0.0 or resolved_max <= 0:
        return []

    num_steps = max(1, int(math.floor(duration / _GRID_STEP_SEC)) + 1)
    grid_times = [min(duration, i * _GRID_STEP_SEC) for i in range(num_steps)]
    if len(grid_times) == 1 and duration < _GRID_STEP_SEC:
        grid_times = [round(duration * 0.5, 3)]

    n = len(grid_times)
    spike_grid = [0.0] * n
    keyword_grid = [0.0] * n
    speech_grid = [0.0] * n
    visual_grid = [0.0] * n
    menu_penalty_grid = [1.0] * n
    total_grid = [0.0] * n

    # 1. Audio spike kernel contributions (soft-compressed z-score -> ~4.5-5.5 raw at z>=10)
    for spike in spikes:
        s_val = float(spike.z_score) if spike.z_score > 0.0 else float(spike.score)
        if s_val <= 0.0:
            continue
        compressed = min(s_val, 10.0) + math.log1p(max(0.0, s_val - 10.0))
        strength = compressed * 0.48
        for i, t in enumerate(grid_times):
            dist = abs(t - spike.time)
            if dist <= _SPIKE_KERNEL_CUTOFF_SEC:
                weight = math.exp(-0.5 * (dist / _SPIKE_KERNEL_SIGMA_SEC) ** 2)
                spike_grid[i] = max(spike_grid[i], strength * weight)

    # 2. Transcript speech presence & Arabic/English keyword scores
    segment_matches: list[tuple[TranscriptSegment, list[str], float]] = []
    for seg in transcript:
        text = (seg.text or "").strip()
        if not text:
            continue
        kws, kw_score = match_keywords(
            text,
            arabic_keywords=settings.custom_arabic_keywords,
            english_keywords=settings.custom_english_keywords,
        )
        segment_matches.append((seg, kws, kw_score))

        seg_start = max(0.0, float(seg.start))
        seg_end = max(seg_start, float(seg.end))
        for i, t in enumerate(grid_times):
            if seg_start - 0.25 <= t <= seg_end + 0.25:
                speech_grid[i] = max(speech_grid[i], 0.5)
                if kw_score > 0.0:
                    keyword_grid[i] += kw_score * 1.4
            elif kw_score > 0.0:
                dist = min(abs(t - seg_start), abs(t - seg_end))
                if dist <= 1.5:
                    decay = math.exp(-0.5 * (dist / 0.75) ** 2)
                    keyword_grid[i] += kw_score * 0.9 * decay

    for i in range(n):
        if keyword_grid[i] > 2.5:
            keyword_grid[i] = 2.5 + 0.9 * math.log1p(keyword_grid[i] - 2.5)

    # 3. Visual events (Gaussian kernels sigma=2.0s, cutoff=5.0s) & static_menu suppression
    visual_kind_grids: dict[str, list[float]] = {
        kind: [0.0] * n for kind in _POSITIVE_VISUAL_KINDS
    }
    significant_visual_events: list[VisualEvent] = []
    for ev in visual_events:
        if ev.kind == "static_menu":
            for i, t in enumerate(grid_times):
                if abs(t - ev.time) <= 2.25:
                    menu_penalty_grid[i] = min(menu_penalty_grid[i], 0.25)
            continue

        if ev.kind in _POSITIVE_VISUAL_KINDS and ev.score > 0.0:
            strength = float(ev.score) * 0.95
            kind_grid = visual_kind_grids[ev.kind]
            for i, t in enumerate(grid_times):
                dist = abs(t - ev.time)
                if dist <= _VISUAL_KERNEL_CUTOFF_SEC:
                    weight = math.exp(-0.5 * (dist / _VISUAL_KERNEL_SIGMA_SEC) ** 2)
                    kind_grid[i] = max(kind_grid[i], strength * weight)
            if ev.kind in _PLAY_ANCHOR_KINDS and ev.score >= 2.5:
                significant_visual_events.append(ev)

    for i in range(n):
        kind_vals = sorted(
            (visual_kind_grids[k][i] for k in _POSITIVE_VISUAL_KINDS if visual_kind_grids[k][i] > 0.0),
            reverse=True,
        )
        if kind_vals:
            visual_grid[i] = kind_vals[0] + 0.25 * sum(kind_vals[1:])

    # Precompute voice excitation mask for play+voice post-celebration synergy
    voice_excitation = [
        (spike_grid[i] >= 0.45 or keyword_grid[i] > 0.0) for i in range(n)
    ]

    # 4. Montage mode weighting + Play/Voice synergy + menu suppression + DVR recency prior
    mode = str(getattr(settings, "montage_mode", "balanced") or "balanced").strip().lower()
    if mode not in ("balanced", "funny_voice", "gameplay_skill"):
        mode = "balanced"

    play_voice_synergy_flags = [False] * n
    voice_synergy_flags = [False] * n

    for i, t in enumerate(grid_times):
        audio_kw = spike_grid[i] + keyword_grid[i] + speech_grid[i]
        vis = visual_grid[i]

        has_local_voice = voice_excitation[i] and speech_grid[i] > 0.0
        has_play_voice_window = False

        for ev in significant_visual_events:
            if (ev.time - 2.0) <= t <= (ev.time + 7.0):
                # True if voice excitation happened either at t or anywhere in [ev.time-2, ev.time+7]
                if voice_excitation[i] or any(
                    voice_excitation[j]
                    and (ev.time - 2.0) <= grid_times[j] <= (ev.time + 7.0)
                    for j in range(n)
                ):
                    has_play_voice_window = True
                    break

        if mode == "funny_voice":
            synergy = 0.0
            if has_local_voice:
                synergy = 2.0 + (0.5 if keyword_grid[i] > 0.0 and spike_grid[i] >= 0.45 else 0.0)
                voice_synergy_flags[i] = True
            elif has_play_voice_window and voice_excitation[i]:
                synergy = 1.5
                play_voice_synergy_flags[i] = True
            raw = 0.6 * vis + 1.45 * audio_kw + synergy
        elif mode == "gameplay_skill":
            synergy = 0.0
            if vis >= 2.0 and has_play_voice_window:
                synergy = 2.0 + (0.5 if keyword_grid[i] > 0.0 else 0.0)
                play_voice_synergy_flags[i] = True
            elif vis >= 2.0 and sum(1 for k in _POSITIVE_VISUAL_KINDS if visual_kind_grids[k][i] >= 1.5) >= 2:
                synergy = 1.5
            elif has_local_voice:
                synergy = 0.75
                voice_synergy_flags[i] = True
            raw = 1.45 * vis + 0.55 * audio_kw + synergy
        else:
            # balanced
            synergy = 0.0
            if has_play_voice_window and (vis >= 1.0 or voice_excitation[i]):
                synergy = 2.0 + (0.5 if (has_local_voice and vis >= 1.0) or (keyword_grid[i] > 0.0 and spike_grid[i] >= 0.45) else 0.0)
                play_voice_synergy_flags[i] = True
            elif has_local_voice:
                synergy = 1.5 + (0.75 if keyword_grid[i] > 0.0 else 0.0)
                voice_synergy_flags[i] = True
            raw = 1.0 * vis + 1.0 * audio_kw + synergy

        raw *= menu_penalty_grid[i]
        raw *= _recency_multiplier(t, duration)
        total_grid[i] = raw

    ranked_indices = [i for i in range(n) if total_grid[i] > 0.0]
    if not ranked_indices:
        return _fallback_candidate(duration, settings)

    # Deterministic descending score sort (tie-break by earlier timestamp)
    ranked_indices.sort(key=lambda idx: (-round(total_grid[idx], 6), grid_times[idx]))

    min_peak_sep = max(
        float(settings.min_clip_sec),
        (float(settings.lead_in_sec) + float(settings.tail_sec)) * 0.75,
        3.0,
    )

    selected_candidates: list[HighlightCandidate] = []
    selected_peaks: list[float] = []
    selected_windows: list[tuple[float, float]] = []

    for idx in ranked_indices:
        peak_t = grid_times[idx]
        if any(abs(peak_t - p) < min_peak_sep for p in selected_peaks):
            continue

        win_start, win_end, play_anchor = _build_dynamic_window(
            peak_t=peak_t,
            duration=duration,
            settings=settings,
            visual_events=visual_events,
            transcript=transcript,
        )
        if any(_window_overlap_ratio((win_start, win_end), w) >= 0.65 for w in selected_windows):
            continue

        # Collect matched keywords within this highlight window (closest to peak first)
        window_segments = [
            (abs(((seg.start + seg.end) * 0.5) - peak_t), kws)
            for seg, kws, _ in segment_matches
            if kws and seg.end >= win_start and seg.start <= win_end
        ]
        window_segments.sort(key=lambda item: item[0])

        matched_kws: list[str] = []
        seen_kws: set[str] = set()
        for _, kws in window_segments:
            for kw in kws:
                if kw not in seen_kws:
                    seen_kws.add(kw)
                    matched_kws.append(kw)

        # Collect nearby visual events for reasons/category
        nearby_visuals = [
            ev
            for ev in visual_events
            if ev.kind in _POSITIVE_VISUAL_KINDS
            and ev.score > 0.0
            and (win_start <= ev.time <= win_end or abs(ev.time - play_anchor) <= _VISUAL_KERNEL_CUTOFF_SEC)
        ]

        nearby_spikes = [
            s
            for s in spikes
            if abs(s.time - peak_t) <= _SPIKE_KERNEL_CUTOFF_SEC
            or (win_start <= s.time <= win_end)
        ]

        reasons: list[str] = []
        if nearby_visuals:
            top_vis = max(
                nearby_visuals,
                key=lambda ev: (
                    1 if ev.kind in ("hud_banner", "killfeed") else 0,
                    float(ev.score),
                ),
            )
            if top_vis.label:
                reasons.append(f"Visual: {top_vis.label}")
            else:
                reasons.append(f"Visual: {top_vis.kind}")
        if nearby_spikes:
            strongest = max(nearby_spikes, key=lambda s: (s.z_score, s.score))
            reasons.append(f"Audio spike (z={strongest.z_score:.1f})")
        if matched_kws:
            reasons.append(f"Keywords: {', '.join(matched_kws[:4])}")
        if play_voice_synergy_flags[idx] and nearby_visuals and (nearby_spikes or matched_kws):
            reasons.append("Play + voice synergy")
        elif voice_synergy_flags[idx]:
            reasons.append("Speech + spike synergy")
        elif speech_grid[idx] > 0.0 and not matched_kws and not nearby_spikes and not nearby_visuals:
            reasons.append("Active speech")

        if nearby_visuals and (nearby_spikes or matched_kws):
            category = "play_and_voice"
        elif any(ev.kind in ("hud_banner", "killfeed") for ev in nearby_visuals):
            category = "gameplay"
        elif "laughter" in seen_kws or mode == "funny_voice":
            category = "funny_voice"
        else:
            category = "highlight"

        norm_score = _normalize_score(float(total_grid[idx]))
        selected_candidates.append(
            HighlightCandidate(
                start=win_start,
                end=win_end,
                score=norm_score,
                peak_time=round(float(peak_t), 3),
                reasons=reasons,
                matched_keywords=matched_kws,
                category=category,
            )
        )
        selected_peaks.append(peak_t)
        selected_windows.append((win_start, win_end))

        if len(selected_candidates) >= resolved_max:
            break

    selected_candidates.sort(key=lambda c: (-c.score, c.start))
    return selected_candidates


def _apply_vlm_refinement(
    clip: ClipItem,
    candidates: list[HighlightCandidate],
    settings: AppSettings,
    vlm_engine: Any,
    work_cache: Path,
    progress_callback: Callable[[str], None] | None,
) -> list[HighlightCandidate]:
    """Run Stage 2 VLM verification/refinement on top Stage 1 candidates."""
    if vlm_engine is None or not candidates:
        return candidates

    max_vlm = 3 if clip.duration <= 180.0 else 12
    positive = [c for c in candidates if c.score > 0.0]
    to_judge = positive[:max_vlm] if positive else candidates[:1]

    min_len = min(max(1.0, float(settings.min_clip_sec)), clip.duration)
    max_len = float(settings.max_clip_sec) if settings.max_clip_sec > 0 else clip.duration

    for idx, cand in enumerate(to_judge, start=1):
        if progress_callback is not None:
            progress_callback(f"VLM judging candidate {idx}/{len(to_judge)}...")
        try:
            verdict = vlm_engine.judge_candidate(
                file_path=clip.file_path,
                duration=clip.duration,
                candidate=cand,
                transcript=clip.transcript,
                visual_events=clip.visual_events,
                montage_mode=settings.montage_mode,
                model_key=settings.vision_model,
                cache_dir=work_cache,
            )
        except Exception:
            continue

        if not isinstance(verdict, dict):
            continue

        is_highlight = bool(verdict.get("is_highlight", True))
        try:
            vlm_score = float(verdict.get("score", cand.score))
        except (TypeError, ValueError):
            vlm_score = float(cand.score)
        vlm_score = max(0.0, min(10.0, vlm_score))
        stage1_score = float(cand.score)

        if is_highlight:
            blended = 0.65 * vlm_score + 0.35 * stage1_score
        else:
            blended = min(vlm_score, max(0.0, float(settings.min_highlight_score) - 0.5))

        cand.score = round(max(0.0, min(10.0, blended)), 2)

        category = str(verdict.get("category") or "").strip()
        if category:
            cand.category = category
        summary = str(verdict.get("summary") or "").strip()
        if summary:
            cand.summary = summary
        cand.vlm_verified = True

        raw_start = verdict.get("trim_start")
        raw_end = verdict.get("trim_end")
        if raw_start is not None and raw_end is not None:
            try:
                t_start = max(0.0, min(float(raw_start), clip.duration))
                t_end = max(0.0, min(float(raw_end), clip.duration))
            except (TypeError, ValueError):
                t_start, t_end = cand.start, cand.end
            if t_end > t_start and (t_end - t_start) >= min_len:
                if max_len > 0.0 and (t_end - t_start) > max_len:
                    mid = 0.5 * (t_start + t_end)
                    t_start = max(0.0, mid - 0.5 * max_len)
                    t_end = min(clip.duration, t_start + max_len)
                    t_start = max(0.0, t_end - max_len)
                cand.start = round(t_start, 3)
                cand.end = round(t_end, 3)

    candidates.sort(key=lambda c: (-c.score, c.start))
    return candidates


def analyze_clip_segments(
    clip: ClipItem,
    settings: AppSettings,
    whisper_engine: Any = None,
    vlm_engine: Any = None,
    cache_dir: Path | None = None,
    progress_callback: Callable[[str], None] | None = None,
    scan_visual: bool = True,
) -> list[ClipItem]:
    """Run full audio/visual/Whisper/VLM analysis and split qualifying highlights."""
    from app.media.audio_extract import compute_waveform, extract_mono_wav
    from app.media.ffmpeg_utils import probe_clip

    def _report(msg: str) -> None:
        if progress_callback is not None:
            progress_callback(msg)

    clip.status = "analyzing"
    clip.error_message = None

    work_cache = Path(cache_dir) if cache_dir is not None else app_config.CACHE_DIR
    work_cache.mkdir(parents=True, exist_ok=True)
    temp_wav = work_cache / f"clipforge_{clip.id}_{uuid4().hex[:8]}_16k.wav"
    extracted_wav: Path | None = None

    try:
        if clip.duration <= 0.0:
            _report("Probing media metadata...")
            meta = probe_clip(clip.file_path)
            clip.duration = float(meta["duration"])
            clip.width = int(meta["width"])
            clip.height = int(meta["height"])
            clip.fps = float(meta["fps"])
            clip.audio_streams = list(meta["audio_streams"])

        audio_track = (
            clip.selected_audio_track
            if clip.selected_audio_track is not None
            else settings.audio_track_index
        )

        _report("Extracting mono 16kHz audio...")
        extracted_wav = extract_mono_wav(
            clip.file_path,
            temp_wav,
            audio_track=audio_track,
            sample_rate=16000,
        )

        spikes: list[AudioSpike] = []
        if extracted_wav is not None and Path(extracted_wav).is_file():
            _report("Computing waveform and audio spikes...")
            clip.waveform = compute_waveform(extracted_wav)
            spikes = detect_audio_spikes(extracted_wav)
            clip.spike_times = [s.time for s in spikes]

            if whisper_engine is not None:
                _report("Transcribing speech...")
                clip.transcript = list(
                    whisper_engine.transcribe(
                        extracted_wav,
                        language_mode=settings.language_mode,
                        model_key=settings.whisper_model,
                        device=settings.compute_device,
                    )
                )
        else:
            clip.waveform = []
            clip.spike_times = []
            clip.transcript = []

        if scan_visual:
            _report("Scanning video frames for HUD & action events...")
            try:
                from app.ml.visual_scanner import scan_visual_events

                clip.visual_events = list(
                    scan_visual_events(
                        clip.file_path,
                        duration=clip.duration,
                        progress_callback=progress_callback,
                    )
                )
            except Exception:
                clip.visual_events = list(clip.visual_events)

        _report("Scoring highlight candidates...")
        max_candidates = _auto_max_candidates(clip.duration, settings)
        candidates = find_highlights(
            duration=clip.duration,
            spikes=spikes,
            transcript=clip.transcript,
            settings=settings,
            visual_events=clip.visual_events,
            max_candidates=max_candidates,
        )

        if vlm_engine is not None and candidates:
            candidates = _apply_vlm_refinement(
                clip=clip,
                candidates=candidates,
                settings=settings,
                vlm_engine=vlm_engine,
                work_cache=work_cache,
                progress_callback=progress_callback,
            )

        clip.candidates = candidates

        group_id = clip.source_group_id or clip.id
        min_score = float(getattr(settings, "min_highlight_score", 4.5))
        qualifying = [c for c in candidates if c.score >= min_score]
        if not getattr(settings, "multi_highlight_split", True):
            qualifying = qualifying[:1]

        if qualifying:
            emitted: list[ClipItem] = []
            for seg_idx, cand in enumerate(qualifying, start=1):
                reason = cand.summary or ", ".join(cand.reasons[:2])
                if seg_idx == 1:
                    clip.source_group_id = group_id
                    clip.segment_index = 1
                    clip.keep = True
                    clip.auto_skipped = False
                    clip.active_score = cand.score
                    clip.active_reason = reason
                    clip.trim_start = cand.start
                    clip.trim_end = cand.end
                    clip.status = "ready"
                    emitted.append(clip)
                else:
                    seg_clip = ClipItem(
                        id=f"{clip.id}_seg{seg_idx}_{uuid4().hex[:6]}",
                        file_path=clip.file_path,
                        filename=clip.filename,
                        duration=clip.duration,
                        width=clip.width,
                        height=clip.height,
                        fps=clip.fps,
                        audio_streams=list(clip.audio_streams),
                        selected_audio_track=clip.selected_audio_track,
                        thumbnail_path=clip.thumbnail_path,
                        waveform=list(clip.waveform),
                        spike_times=list(clip.spike_times),
                        transcript=list(clip.transcript),
                        candidates=list(candidates),
                        trim_start=cand.start,
                        trim_end=cand.end,
                        keep=True,
                        status="ready",
                        error_message=None,
                        source_group_id=group_id,
                        segment_index=seg_idx,
                        visual_events=list(clip.visual_events),
                        active_score=cand.score,
                        active_reason=reason,
                        auto_skipped=False,
                    )
                    emitted.append(seg_clip)

            _report("Analysis complete.")
            return emitted

        # Zero qualifying candidates: keep single clip (auto-skipped if configured)
        best = candidates[0] if candidates else None
        clip.source_group_id = group_id
        clip.segment_index = 1
        if best is not None:
            clip.trim_start = best.start
            clip.trim_end = best.end
            clip.active_score = best.score
            base_reason = best.summary or ", ".join(best.reasons[:2])
        else:
            clip.trim_start = 0.0
            clip.trim_end = max(0.0, clip.duration)
            clip.active_score = 0.0
            base_reason = "No clear highlight"

        if getattr(settings, "auto_skip_weak_clips", True):
            clip.keep = False
            clip.auto_skipped = True
            clip.active_reason = "Low highlight score (auto-skipped)"
        else:
            clip.keep = True
            clip.auto_skipped = False
            clip.active_reason = base_reason

        clip.status = "ready"
        _report("Analysis complete.")
        return [clip]

    except Exception as exc:
        clip.status = "error"
        clip.error_message = str(exc)
        raise

    finally:
        for wav_candidate in {temp_wav, extracted_wav}:
            if wav_candidate is None:
                continue
            try:
                p = Path(wav_candidate)
                if p.is_file():
                    p.unlink()
            except OSError:
                pass


def analyze_clip(
    clip: ClipItem,
    settings: AppSettings,
    whisper_engine: Any = None,
    cache_dir: Path | None = None,
    progress_callback: Callable[[str], None] | None = None,
    vlm_engine: Any = None,
    scan_visual: bool = True,
) -> ClipItem:
    """Backward-compatible wrapper delegating to ``analyze_clip_segments``."""
    segments = analyze_clip_segments(
        clip=clip,
        settings=settings,
        whisper_engine=whisper_engine,
        vlm_engine=vlm_engine,
        cache_dir=cache_dir,
        progress_callback=progress_callback,
        scan_visual=scan_visual,
    )
    return segments[0] if segments else clip


__all__ = ["find_highlights", "analyze_clip_segments", "analyze_clip"]
