"""Background QObject workers (moved to QThreads) for import, analysis, export, encoders.

None of these workers touch widgets; they communicate only through Qt signals,
which are delivered to the UI thread via queued connections.
"""

from __future__ import annotations

import copy
import traceback
import uuid
from pathlib import Path
from typing import Any, Sequence

from PySide6.QtCore import QObject, Signal, Slot

import app.config as app_config
from app.config import AppSettings
from app.models.clip_item import ClipItem, HighlightCandidate


class ImportWorker(QObject):
    """Probe new media files and generate thumbnails, emitting ready ClipItems."""

    clip_ready = Signal(object)  # ClipItem
    failed = Signal(str, str)  # path, error
    finished = Signal()

    def __init__(self, paths: Sequence[Path | str], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._paths = [Path(p) for p in paths]
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @Slot()
    def run(self) -> None:
        from app.media.ffmpeg_utils import generate_thumbnail, probe_clip

        try:
            thumbs_dir = app_config.CACHE_DIR / "thumbs"
            for path in self._paths:
                if self._cancelled:
                    break
                try:
                    meta = probe_clip(path)
                    duration = float(meta.get("duration") or 0.0)
                    clip_id = uuid.uuid4().hex
                    clip = ClipItem(
                        id=clip_id,
                        file_path=path,
                        duration=duration,
                        width=int(meta.get("width") or 0),
                        height=int(meta.get("height") or 0),
                        fps=float(meta.get("fps") or 0.0),
                        audio_streams=list(meta.get("audio_streams") or []),
                        trim_start=0.0,
                        trim_end=duration,
                    )
                    try:
                        ts = min(1.0, duration * 0.25) if duration > 0 else 0.0
                        clip.thumbnail_path = generate_thumbnail(
                            path, thumbs_dir / f"{clip_id}.jpg", timestamp=ts
                        )
                    except Exception:  # thumbnail is optional
                        clip.thumbnail_path = None
                    self.clip_ready.emit(clip)
                except Exception as exc:
                    self.failed.emit(str(path), str(exc))
        finally:
            self.finished.emit()


def _norm_path_key(path: Path) -> str:
    try:
        return str(path.resolve()).lower()
    except OSError:
        return str(path).lower()


def _build_segments_from_candidates(
    base_clip: ClipItem,
    candidates: list[HighlightCandidate],
    settings: AppSettings,
) -> list[ClipItem]:
    """Split a clip into 1..N segment ClipItems matching highlight_finder rules."""
    base_clip.candidates = list(candidates)
    group_id = base_clip.source_group_id or base_clip.id
    min_score = float(getattr(settings, "min_highlight_score", 4.5))
    qualifying = [c for c in candidates if c.score >= min_score]
    if not getattr(settings, "multi_highlight_split", True):
        qualifying = qualifying[:1]

    if qualifying:
        emitted: list[ClipItem] = []
        for seg_idx, cand in enumerate(qualifying, start=1):
            reason = (getattr(cand, "summary", "") or "").strip() or ", ".join(
                cand.reasons[:2]
            )
            if seg_idx == 1:
                base_clip.source_group_id = group_id
                base_clip.segment_index = 1
                base_clip.keep = True
                base_clip.auto_skipped = False
                base_clip.active_score = cand.score
                base_clip.active_reason = reason
                base_clip.trim_start = cand.start
                base_clip.trim_end = cand.end
                base_clip.status = "ready"
                emitted.append(base_clip)
            else:
                emitted.append(
                    ClipItem(
                        id=f"{base_clip.id}_seg{seg_idx}_{uuid.uuid4().hex[:6]}",
                        file_path=base_clip.file_path,
                        filename=base_clip.filename,
                        duration=base_clip.duration,
                        width=base_clip.width,
                        height=base_clip.height,
                        fps=base_clip.fps,
                        audio_streams=list(base_clip.audio_streams),
                        selected_audio_track=base_clip.selected_audio_track,
                        thumbnail_path=base_clip.thumbnail_path,
                        waveform=list(base_clip.waveform),
                        spike_times=list(base_clip.spike_times),
                        transcript=list(base_clip.transcript),
                        candidates=list(candidates),
                        trim_start=cand.start,
                        trim_end=cand.end,
                        keep=True,
                        status="ready",
                        error_message=None,
                        source_group_id=group_id,
                        segment_index=seg_idx,
                        visual_events=list(base_clip.visual_events),
                        active_score=cand.score,
                        active_reason=reason,
                        auto_skipped=False,
                    )
                )
        return emitted

    best = candidates[0] if candidates else None
    base_clip.source_group_id = group_id
    base_clip.segment_index = 1
    if best is not None:
        base_clip.trim_start = best.start
        base_clip.trim_end = best.end
        base_clip.active_score = best.score
        base_reason = (getattr(best, "summary", "") or "").strip() or ", ".join(
            best.reasons[:2]
        )
    else:
        base_clip.trim_start = 0.0
        base_clip.trim_end = max(0.0, base_clip.duration)
        base_clip.active_score = 0.0
        base_reason = "No clear highlight"

    if getattr(settings, "auto_skip_weak_clips", True):
        base_clip.keep = False
        base_clip.auto_skipped = True
        base_clip.active_reason = "Low highlight score (auto-skipped)"
    else:
        base_clip.keep = True
        base_clip.auto_skipped = False
        base_clip.active_reason = base_reason

    base_clip.status = "ready"
    return [base_clip]


class AnalysisWorker(QObject):
    """2-stage sequential VRAM batch analysis (Stage 1: audio/Whisper/OCR, Stage 2: VLM)."""

    clip_started = Signal(str)
    clip_done = Signal(object)  # ClipItem (primary analyzed copy)
    clip_segments_ready = Signal(str, list)  # original_clip_id, list[ClipItem]
    clip_failed = Signal(str, str)
    progress = Signal(int, int)
    notice = Signal(str)
    status = Signal(str)
    finished = Signal()

    def __init__(
        self,
        clips: Sequence[ClipItem],
        settings: AppSettings,
        whisper_engine: Any = None,
        vlm_engine: Any = None,
        cache_dir: Path | str | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        # Work on deep copies so the UI thread's ClipItems are never mutated off-thread.
        self._clips = [copy.deepcopy(c) for c in clips]
        self._settings = copy.deepcopy(settings)
        self._engine = whisper_engine
        self._vlm_engine = vlm_engine
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    def _resolve_engine(self) -> Any:
        if self._engine is None:
            return None
        try:
            from app.ml.whisper_engine import is_model_downloaded

            downloaded = is_model_downloaded(self._settings.whisper_model)
        except Exception:
            downloaded = False
        if not downloaded:
            self.notice.emit(
                f"Whisper model '{self._settings.whisper_model}' is not downloaded \u2014 "
                "running audio-spike + HUD/OCR detection without speech transcription. "
                "Download a Whisper model in Settings to enable speech/keyword detection."
            )
            return None
        return self._engine

    def _resolve_vlm_engine(self) -> Any:
        vision_key = (getattr(self._settings, "vision_model", "none") or "none").strip().lower()
        if self._vlm_engine is None or vision_key == "none":
            return None
        try:
            from app.ml.vlm_engine import get_llama_server_path, is_vision_model_downloaded

            downloaded = is_vision_model_downloaded(vision_key)
        except Exception:
            downloaded = False
        if not downloaded:
            self.notice.emit(
                f"Vision model '{vision_key}' is not downloaded \u2014 "
                "running Stage 1 HUD/OCR + audio analysis only. "
                "Download a Vision AI model in Settings to enable Qwen2.5-VL judging."
            )
            return None
        try:
            get_llama_server_path()
        except Exception:
            self.notice.emit(
                "Bundled llama-server.exe was not found in bin/llama/ \u2014 "
                "running Stage 1 HUD/OCR + audio analysis only."
            )
            return None
        return self._vlm_engine

    def _generate_segment_thumbnails(self, segments: list[ClipItem], work_cache: Path) -> None:
        if not segments:
            return
        try:
            from app.media.ffmpeg_utils import generate_thumbnail
        except Exception:
            return
        thumbs_dir = work_cache / "thumbs"
        for seg in segments:
            if not seg.file_path.is_file():
                continue
            mid = max(0.0, (float(seg.trim_start) + float(seg.trim_end)) * 0.5)
            out_path = thumbs_dir / f"{seg.id}.jpg"
            try:
                seg.thumbnail_path = generate_thumbnail(seg.file_path, out_path, timestamp=mid)
            except Exception:
                pass

    @Slot()
    def run(self) -> None:
        from app.ml.highlight_finder import _apply_vlm_refinement, analyze_clip_segments

        work_cache = self._cache_dir if self._cache_dir is not None else app_config.CACHE_DIR

        # Deduplicate queued rows sharing the same source video file while preserving order.
        grouped: list[list[ClipItem]] = []
        group_index: dict[str, int] = {}
        for clip in self._clips:
            key = _norm_path_key(clip.file_path)
            if key in group_index:
                grouped[group_index[key]].append(clip)
            else:
                group_index[key] = len(grouped)
                grouped.append([clip])

        total = len(grouped)
        done = 0
        try:
            whisper = self._resolve_engine()
            vlm = self._resolve_vlm_engine()
            self.progress.emit(0, total)

            stage1_entries: list[tuple[list[ClipItem], list[ClipItem]]] = []

            # Stage 1: Audio extraction, spikes, Whisper transcription, Visual HUD/OCR
            for group_clips in grouped:
                if self._cancelled:
                    break
                primary = group_clips[0]
                self.clip_started.emit(primary.id)
                try:
                    segments = analyze_clip_segments(
                        primary,
                        self._settings,
                        whisper_engine=whisper,
                        vlm_engine=None,
                        cache_dir=work_cache,
                        progress_callback=lambda msg, n=primary.filename: self.status.emit(
                            f"{n}: {msg}"
                        ),
                        scan_visual=True,
                    )
                    if not segments:
                        segments = [primary]
                    if vlm is None:
                        self._generate_segment_thumbnails(segments, work_cache)
                        self.clip_segments_ready.emit(primary.id, segments)
                        self.clip_done.emit(segments[0])
                        for sec in group_clips[1:]:
                            self.clip_segments_ready.emit(sec.id, [])
                        done += 1
                        self.progress.emit(done, total)
                    else:
                        stage1_entries.append((group_clips, segments))
                except Exception as exc:
                    primary.status = "error"
                    primary.error_message = str(exc) or traceback.format_exc(limit=1)
                    self.clip_failed.emit(primary.id, primary.error_message)
                    done += 1
                    self.progress.emit(done, total)

            # Free Whisper VRAM before loading Stage 2 Vision AI model.
            if whisper is not None and hasattr(whisper, "unload"):
                try:
                    whisper.unload()
                except Exception:
                    pass

            # Stage 2: VLM visual judging sequentially after Whisper is unloaded.
            if vlm is not None and not self._cancelled:
                for group_clips, segments in stage1_entries:
                    if self._cancelled:
                        break
                    primary = group_clips[0]
                    base_seg = segments[0]
                    try:
                        if base_seg.candidates and not any(
                            getattr(c, "vlm_verified", False) for c in base_seg.candidates
                        ):
                            refined = _apply_vlm_refinement(
                                clip=base_seg,
                                candidates=list(base_seg.candidates),
                                settings=self._settings,
                                vlm_engine=vlm,
                                work_cache=work_cache,
                                progress_callback=lambda msg, n=primary.filename: self.status.emit(
                                    f"{n}: {msg}"
                                ),
                            )
                            segments = _build_segments_from_candidates(
                                base_seg, refined, self._settings
                            )
                        self._generate_segment_thumbnails(segments, work_cache)
                        self.clip_segments_ready.emit(primary.id, segments)
                        self.clip_done.emit(segments[0])
                        for sec in group_clips[1:]:
                            self.clip_segments_ready.emit(sec.id, [])
                    except Exception as exc:
                        primary.status = "error"
                        primary.error_message = str(exc) or traceback.format_exc(limit=1)
                        self.clip_failed.emit(primary.id, primary.error_message)
                    done += 1
                    self.progress.emit(done, total)
        finally:
            if self._engine is not None and hasattr(self._engine, "unload"):
                try:
                    self._engine.unload()
                except Exception:
                    pass
            if self._vlm_engine is not None and hasattr(self._vlm_engine, "unload"):
                try:
                    self._vlm_engine.unload()
                except Exception:
                    pass
            self.finished.emit()


class ExportWorker(QObject):
    """Render the montage via export_montage on a background thread."""

    progress = Signal(float, str)
    done = Signal(str)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        clips: Sequence[ClipItem],
        output_path: Path | str,
        config: Any,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._clips = [copy.deepcopy(c) for c in clips]
        self._output = Path(output_path)
        self._config = copy.deepcopy(config)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    @Slot()
    def run(self) -> None:
        from app.media.exporter import export_montage

        try:
            out = export_montage(
                self._clips,
                self._output,
                self._config,
                progress_callback=lambda f, m: self.progress.emit(float(f), str(m)),
                cancel_check=self.is_cancelled,
            )
            self.done.emit(str(out))
        except Exception as exc:
            self.failed.emit("Export cancelled" if self._cancelled else str(exc))
        finally:
            self.finished.emit()


class EncoderDetectWorker(QObject):
    """Detect available H.264 encoders (and CUDA availability) once."""

    detected = Signal(list, str)  # encoders, gpu description
    finished = Signal()

    @Slot()
    def run(self) -> None:
        encoders: list[str] = []
        gpu = "CPU"
        try:
            from app.media.ffmpeg_utils import detect_available_encoders

            encoders = detect_available_encoders()
        except Exception:
            encoders = ["libx264"]
        try:
            import ctranslate2  # noqa: PLC0415  (DLL paths registered in main)

            if int(ctranslate2.get_cuda_device_count()) > 0:
                gpu = "CUDA GPU"
        except Exception:
            pass
        self.detected.emit(encoders, gpu)
        self.finished.emit()


__all__ = ["ImportWorker", "AnalysisWorker", "ExportWorker", "EncoderDetectWorker"]
