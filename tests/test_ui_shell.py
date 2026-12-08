"""Headless tests for the ClipForge UI shell (MainWindow, panels, workers, entry point)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import app.config as app_config
from app.config import AppSettings
from app.media.ffmpeg_utils import get_ffmpeg_path
from app.models.clip_item import ClipItem, HighlightCandidate, TranscriptSegment, VisualEvent
from app.ui.export_panel import ExportPanel
from app.ui.main_window import MainWindow
from app.ui.transcript_panel import TranscriptPanel, contains_arabic
from app.ui.workers import AnalysisWorker, ImportWorker


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([sys.argv[0]])
    return app


def _make_synthetic_clip(out_path: Path, duration: float = 3.0) -> Path:
    """Create a small synthetic MP4 with video + a loud audio spike using bundled ffmpeg."""
    ffmpeg = get_ffmpeg_path()
    # Quiet sine followed by a brief loud burst around t=1.5s
    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration}:size=320x180:rate=30",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration}:sample_rate=48000",
        "-af",
        "volume='if(between(t,1.2,1.8),0.9,0.05)':eval=frame",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr}"
    assert out_path.is_file() and out_path.stat().st_size > 0
    return out_path


def _sample_clip(clip_id: str, name: str, duration: float = 20.0) -> ClipItem:
    return ClipItem(
        id=clip_id,
        file_path=Path(f"C:/fake/{name}.mp4"),
        filename=f"{name}.mp4",
        duration=duration,
        waveform=[0.1, 0.2, 0.9, 0.4, 0.2],
        spike_times=[8.0, 14.0],
        transcript=[
            TranscriptSegment(start=2.0, end=4.0, text="Let's go insane headshot!", language="en"),
            TranscriptSegment(start=7.5, end=9.5, text="كفو والله اسطوري", language="ar"),
        ],
        candidates=[
            HighlightCandidate(
                start=4.0,
                end=11.0,
                score=8.2,
                peak_time=8.0,
                reasons=["Audio spike", "Keywords: كفو, والله"],
                matched_keywords=["كفو", "والله"],
                category="play_and_voice",
                summary="Clutch kill with squad hype",
            ),
            HighlightCandidate(
                start=12.0,
                end=18.0,
                score=5.5,
                peak_time=14.0,
                reasons=["Audio spike"],
            ),
        ],
        trim_start=4.0,
        trim_end=11.0,
        keep=True,
        status="ready",
    )


def test_mainwindow_constructs_and_populates(qapp: QApplication) -> None:
    win = MainWindow(settings=AppSettings(), detect_encoders=False)
    try:
        assert win.windowTitle() == "ClipForge"
        c1 = _sample_clip("c1", "clip_one", duration=20.0)
        c2 = _sample_clip("c2", "clip_two", duration=15.0)
        win.add_clips([c1, c2])

        assert win.clip_list.ordered_clip_ids() == ["c1", "c2"]
        assert win.current_clip() is not None
        assert win.current_clip().id == "c1"
        assert win.waveform.duration() == pytest.approx(20.0)
        assert win.waveform.trim() == pytest.approx((4.0, 11.0))
        assert win.transcript_panel.segment_count() == 2
        assert win.transcript_panel.candidate_count() == 2
        cand_text = win.transcript_panel.candidate_list.item(0).text()
        assert "play_and_voice" in cand_text
        assert "Clutch kill with squad hype" in cand_text

        # Check Arabic RTL vs English LTR item layout direction in transcript
        item_en = win.transcript_panel.segment_list.item(0)
        item_ar = win.transcript_panel.segment_list.item(1)
        assert item_en.data(Qt.ItemDataRole.UserRole + 1) == "ltr"
        assert item_ar.data(Qt.ItemDataRole.UserRole + 1) == "rtl"
        assert win.transcript_panel.segment_list.itemWidget(item_ar).layoutDirection() == Qt.LayoutDirection.RightToLeft
        assert "كفو" in item_ar.data(Qt.ItemDataRole.UserRole + 2)
        assert "headshot" in [k.lower() for k in item_en.data(Qt.ItemDataRole.UserRole + 2)]

        # Selecting second clip updates waveform and current clip
        win.select_clip("c2")
        assert win.current_clip().id == "c2"
        assert win.waveform.duration() == pytest.approx(15.0)
    finally:
        win.close()


def test_trim_change_and_shortcuts(qapp: QApplication) -> None:
    win = MainWindow(settings=AppSettings(), detect_encoders=False)
    try:
        c1 = _sample_clip("c1", "alpha", duration=20.0)
        c2 = _sample_clip("c2", "beta", duration=20.0)
        win.add_clips([c1, c2])
        win.select_clip("c1")

        # Simulated trim change from WaveformWidget signal updates ClipItem
        win.waveform.trim_changed.emit(2.5, 12.5)
        assert c1.trim_start == pytest.approx(2.5)
        assert c1.trim_end == pytest.approx(12.5)

        # I sets In at playhead
        win.seek(5.0)
        win.shortcuts["I"].activated.emit()
        assert c1.trim_start == pytest.approx(5.0)
        assert c1.trim_end == pytest.approx(12.5)

        # O sets Out at playhead
        win.seek(10.0)
        win.shortcuts["O"].activated.emit()
        assert c1.trim_start == pytest.approx(5.0)
        assert c1.trim_end == pytest.approx(10.0)

        # S skips, K keeps
        win.shortcuts["S"].activated.emit()
        assert c1.keep is False
        win.shortcuts["K"].activated.emit()
        assert c1.keep is True

        # L toggles loop
        was_loop = win.loop_enabled()
        win.shortcuts["L"].activated.emit()
        assert win.loop_enabled() is (not was_loop)

        # Down / Up navigate clips
        win.shortcuts["Down"].activated.emit()
        assert win.current_clip().id == "c2"
        win.shortcuts["Up"].activated.emit()
        assert win.current_clip().id == "c1"

        # Candidate click applies candidate trim and seeks
        win.waveform.candidate_clicked.emit(1)
        assert c1.trim_start == pytest.approx(12.0)
        assert c1.trim_end == pytest.approx(18.0)
        assert win.playhead() == pytest.approx(12.0)
    finally:
        win.close()


def test_montage_mode_toolbar_and_add_segment_shortcut(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_config, "SETTINGS_FILE", settings_file)

    win = MainWindow(settings=AppSettings(), detect_encoders=False)
    try:
        idx = win.montage_mode_combo.findData("gameplay_skill")
        assert idx >= 0
        win.montage_mode_combo.setCurrentIndex(idx)
        assert win.settings.montage_mode == "gameplay_skill"
        assert settings_file.is_file()
        assert AppSettings.load(settings_file).montage_mode == "gameplay_skill"

        c1 = _sample_clip("c1", "alpha", duration=20.0)
        c1.visual_events = [VisualEvent(time=8.0, kind="killfeed", score=8.0, label="Kill")]
        c2 = _sample_clip("c2", "beta", duration=20.0)
        win.add_clips([c1, c2])
        win.select_clip("c1")

        win.shortcuts["Ctrl+D"].activated.emit()
        ordered = win.clip_list.ordered_clip_ids()
        assert len(ordered) == 3
        assert ordered[0] == "c1"
        assert ordered[2] == "c2"

        new_seg = win.current_clip()
        assert new_seg is not None
        assert new_seg.id == ordered[1]
        assert new_seg.id != "c1"
        assert new_seg.segment_index == 2
        assert new_seg.source_group_id == "c1"
        assert new_seg.waveform == c1.waveform
        assert len(new_seg.visual_events) == 1
        assert win.clip_list.row_widget("c1").segment_label.text() == "#1"
        assert win.clip_list.row_widget(new_seg.id).segment_label.text() == "#2"
    finally:
        win.close()


def test_analysis_worker_multi_segment_replacement_and_vlm_unload(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.ml.highlight_finder as hf

    monkeypatch.setattr(app_config, "CACHE_DIR", tmp_path / "cache")
    video_path = _make_synthetic_clip(tmp_path / "multi_seg.mp4", duration=3.0)
    c1 = ClipItem(id="orig_1", file_path=video_path, duration=3.0, trim_end=3.0)

    win = MainWindow(settings=AppSettings(vision_model="none"), detect_encoders=False)
    try:
        win.add_clips([c1])
        win.select_clip("orig_1")

        seg1 = ClipItem(
            id="orig_1",
            file_path=video_path,
            duration=3.0,
            trim_start=0.2,
            trim_end=1.2,
            status="ready",
            source_group_id="orig_1",
            segment_index=1,
            active_score=8.5,
            active_reason="First play",
            keep=True,
        )
        seg2 = ClipItem(
            id="orig_1_seg2_abc",
            file_path=video_path,
            duration=3.0,
            trim_start=1.8,
            trim_end=2.8,
            status="ready",
            source_group_id="orig_1",
            segment_index=2,
            active_score=7.4,
            active_reason="Second play",
            keep=True,
        )

        monkeypatch.setattr(hf, "analyze_clip_segments", lambda *args, **kwargs: [seg1, seg2])

        class _DummyWhisper:
            def __init__(self) -> None:
                self.unloaded = 0

            def unload(self) -> None:
                self.unloaded += 1

        class _DummyVlm:
            def __init__(self) -> None:
                self.unloaded = 0

            def unload(self) -> None:
                self.unloaded += 1

        whisper = _DummyWhisper()
        vlm = _DummyVlm()
        worker = AnalysisWorker(
            [c1],
            AppSettings(vision_model="none"),
            whisper_engine=whisper,
            vlm_engine=vlm,
            cache_dir=tmp_path / "cache",
        )
        emitted_groups: list[tuple[str, list[ClipItem]]] = []
        worker.clip_segments_ready.connect(
            lambda orig_id, segs: emitted_groups.append((orig_id, segs))
        )
        worker.clip_segments_ready.connect(win._on_analysis_clip_segments_ready)
        worker.run()

        assert whisper.unloaded >= 1
        assert vlm.unloaded >= 1
        assert len(emitted_groups) == 1
        assert len(emitted_groups[0][1]) == 2
        assert win.clip_list.ordered_clip_ids() == ["orig_1", "orig_1_seg2_abc"]
        assert seg1.thumbnail_path is not None and seg1.thumbnail_path.is_file()
        assert seg2.thumbnail_path is not None and seg2.thumbnail_path.is_file()
    finally:
        win.close()


def test_analysis_worker_two_stage_vram_order_and_missing_vision_notice(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.ml.vlm_engine as vlm_mod
    import app.ml.whisper_engine as whisper_mod

    monkeypatch.setattr(app_config, "CACHE_DIR", tmp_path / "cache")
    video_path = _make_synthetic_clip(tmp_path / "stage2.mp4", duration=3.0)
    c1 = ClipItem(id="c_vlm", file_path=video_path, duration=3.0, trim_end=3.0)

    # 1. Missing vision model -> non-blocking notice, still succeeds Stage 1
    notices: list[str] = []
    done_clips: list[ClipItem] = []
    monkeypatch.setattr(whisper_mod, "is_model_downloaded", lambda *a, **k: False)
    monkeypatch.setattr(vlm_mod, "is_vision_model_downloaded", lambda *a, **k: False)
    w_missing = AnalysisWorker(
        [c1],
        AppSettings(vision_model="qwen2.5-vl-3b", min_clip_sec=1.0, max_clip_sec=3.0),
        whisper_engine=object(),
        vlm_engine=object(),
        cache_dir=tmp_path / "cache",
    )
    w_missing.notice.connect(notices.append)
    w_missing.clip_done.connect(done_clips.append)
    w_missing.run()
    assert any("Whisper model" in n for n in notices)
    assert any("Vision model" in n for n in notices)
    assert len(done_clips) == 1 and done_clips[0].status == "ready"

    # 2. Downloaded vision model -> whisper.unload() precedes vlm.judge_candidate(), then vlm.unload()
    events: list[str] = []

    class _OrderedWhisper:
        def transcribe(self, *args, **kwargs):
            events.append("whisper_transcribe")
            return []

        def unload(self) -> None:
            events.append("whisper_unload")

    class _OrderedVlm:
        def judge_candidate(self, *args, **kwargs):
            events.append("vlm_judge")
            return {
                "is_highlight": True,
                "score": 8.8,
                "category": "clutch",
                "trim_start": 0.4,
                "trim_end": 2.4,
                "summary": "Verified play",
            }

        def unload(self) -> None:
            events.append("vlm_unload")

    monkeypatch.setattr(whisper_mod, "is_model_downloaded", lambda *a, **k: True)
    monkeypatch.setattr(vlm_mod, "is_vision_model_downloaded", lambda *a, **k: True)
    monkeypatch.setattr(vlm_mod, "get_llama_server_path", lambda: tmp_path / "llama-server.exe")

    segs_out: list[ClipItem] = []
    w_ordered = AnalysisWorker(
        [c1],
        AppSettings(vision_model="qwen2.5-vl-3b", min_clip_sec=1.0, max_clip_sec=3.0),
        whisper_engine=_OrderedWhisper(),
        vlm_engine=_OrderedVlm(),
        cache_dir=tmp_path / "cache",
    )
    w_ordered.clip_segments_ready.connect(lambda _orig, segs: segs_out.extend(segs))
    w_ordered.run()

    assert "whisper_transcribe" in events
    assert "whisper_unload" in events
    assert "vlm_judge" in events
    assert "vlm_unload" in events
    assert events.index("whisper_unload") < events.index("vlm_judge")
    assert events.index("vlm_judge") < events.index("vlm_unload")
    assert len(segs_out) >= 1
    assert segs_out[0].active_reason == "Verified play"


def test_app_main_self_test_includes_rapidocr_and_llama(tmp_path: Path) -> None:
    import json

    report = tmp_path / "self_test.json"
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [sys.executable, "-m", "app.main", "--self-test", str(report)],
        cwd=str(app_config.APP_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["rapidocr_ok"] is True
    assert "llama_server_path" in payload


def test_export_panel_config_settings_roundtrip(qapp: QApplication) -> None:
    panel = ExportPanel()
    assert panel.export_button.property("primary") is True
    settings = AppSettings(
        target_width=1280,
        target_height=720,
        target_fps=30,
        transition="fade_black",
        transition_sec=0.5,
        volume_leveling=False,
        encoder="libx264",
    )
    panel.load_from_settings(settings)

    cfg = panel.export_config()
    assert cfg.width == 1280
    assert cfg.height == 720
    assert cfg.fps == 30
    assert cfg.transition == "fade_black"
    assert cfg.transition_sec == pytest.approx(0.5)
    assert cfg.volume_leveling is False
    assert cfg.encoder == "libx264"

    out_settings = AppSettings()
    panel.apply_to_settings(out_settings)
    assert out_settings.target_width == 1280
    assert out_settings.target_height == 720
    assert out_settings.target_fps == 30
    assert out_settings.transition == "fade_black"
    assert out_settings.transition_sec == pytest.approx(0.5)
    assert out_settings.volume_leveling is False
    assert out_settings.encoder == "libx264"


def test_import_and_analysis_workers_sync(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_config, "CACHE_DIR", tmp_path / "cache")
    video_path = _make_synthetic_clip(tmp_path / "sample_spike.mp4", duration=3.0)

    # 1. ImportWorker synchronous run
    imported: list[ClipItem] = []
    import_errors: list[tuple[str, str]] = []
    import_finished: list[bool] = []
    imp = ImportWorker([video_path])
    imp.clip_ready.connect(imported.append)
    imp.failed.connect(lambda p, e: import_errors.append((p, e)))
    imp.finished.connect(lambda: import_finished.append(True))
    imp.run()

    assert not import_errors
    assert import_finished == [True]
    assert len(imported) == 1
    clip = imported[0]
    assert clip.duration == pytest.approx(3.0, abs=0.3)
    assert clip.trim_end == pytest.approx(clip.duration)
    assert clip.thumbnail_path is not None and clip.thumbnail_path.is_file()

    # 2. AnalysisWorker synchronous run (whisper_engine=None -> audio-spike-only)
    done_clips: list[ClipItem] = []
    failed_clips: list[tuple[str, str]] = []
    progress_events: list[tuple[int, int]] = []
    ana_finished: list[bool] = []

    settings = AppSettings(min_clip_sec=1.0, max_clip_sec=3.0)
    ana = AnalysisWorker([clip], settings, whisper_engine=None)
    ana.clip_done.connect(done_clips.append)
    ana.clip_failed.connect(lambda cid, err: failed_clips.append((cid, err)))
    ana.progress.connect(lambda d, t: progress_events.append((d, t)))
    ana.finished.connect(lambda: ana_finished.append(True))
    ana.run()

    assert not failed_clips
    assert ana_finished == [True]
    assert progress_events[-1] == (1, 1)
    assert len(done_clips) == 1
    analyzed = done_clips[0]
    assert analyzed.status == "ready"
    assert len(analyzed.waveform) > 0
    assert len(analyzed.candidates) >= 1
    assert analyzed.trim_end > analyzed.trim_start


def test_transcript_contains_arabic_helper() -> None:
    assert contains_arabic("والله لقطة اسطورية") is True
    assert contains_arabic("What a clutch shot!") is False
    assert contains_arabic("") is False


def test_app_main_smoke_test_subprocess() -> None:
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [sys.executable, "-m", "app.main", "--smoke-test"],
        cwd=str(app_config.APP_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "SMOKE OK" in proc.stdout
