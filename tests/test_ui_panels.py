"""Offscreen unit tests for ClipForge UI theme, clip list panel, and settings dialog."""

from __future__ import annotations

import os
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.config import DEFAULT_ARABIC_KEYWORDS, DEFAULT_ENGLISH_KEYWORDS, AppSettings
from app.models.clip_item import ClipItem, HighlightCandidate
from app.ui import settings_dialog as settings_dialog_mod
from app.ui import styles
from app.ui.clip_list import ClipListWidget, scan_media_paths
from app.ui.settings_dialog import SettingsDialog

_APP = QApplication.instance() or QApplication([])


def _make_clips() -> list[ClipItem]:
    return [
        ClipItem(
            id="c1",
            file_path=Path("clips/alpha.mp4"),
            duration=65.0,
            trim_start=10.0,
            trim_end=22.0,
            status="ready",
            candidates=[HighlightCandidate(start=10.0, end=22.0, score=7.4)],
            keep=True,
        ),
        ClipItem(
            id="c2",
            file_path=Path("clips/beta.mkv"),
            duration=40.0,
            trim_start=0.0,
            trim_end=0.0,
            status="pending",
            keep=True,
        ),
        ClipItem(
            id="c3",
            file_path=Path("clips/gamma.mov"),
            duration=90.0,
            trim_start=30.0,
            trim_end=45.0,
            status="analyzing",
            keep=False,
        ),
    ]


def test_apply_theme_sets_stylesheet_and_font() -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    styles.apply_theme(app)
    assert styles.BG in app.styleSheet()
    assert styles.ACCENT in app.styleSheet()
    assert app.font().family() == "Segoe UI"
    assert app.font().pointSize() == 10


def test_clip_list_selection_keep_and_update() -> None:
    widget = ClipListWidget()
    changed_events: list[str] = []
    keep_events: list[tuple[str, bool]] = []
    widget.current_clip_changed.connect(changed_events.append)
    widget.keep_toggled.connect(lambda cid, kept: keep_events.append((cid, kept)))

    clips = _make_clips()
    widget.set_clips(clips)

    assert widget.ordered_clip_ids() == ["c1", "c2", "c3"]
    assert widget.current_clip_id() == "c1"
    assert changed_events[-1] == "c1"

    row3 = widget.row_widget("c3")
    assert row3 is not None
    assert row3.is_dimmed()

    widget.select_next()
    assert widget.current_clip_id() == "c2"
    widget.select_next()
    assert widget.current_clip_id() == "c3"
    widget.select_next()  # clamped at end
    assert widget.current_clip_id() == "c3"
    widget.select_previous()
    assert widget.current_clip_id() == "c2"
    widget.select_clip("c1")
    assert widget.current_clip_id() == "c1"
    assert changed_events == ["c1", "c2", "c3", "c2", "c1"]

    row1 = widget.row_widget("c1")
    assert row1 is not None
    assert "00:12 / 01:05" in row1.duration_label.text()
    assert "7.4" in row1.score_label.text()
    assert row1.status_label.text() == "ready"
    assert widget.list_widget.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff

    widget.resize(320, 480)
    widget.show()
    _APP.processEvents()
    assert row1.sizeHint().width() <= 300
    assert row1.keep_checkbox.geometry().right() <= row1.rect().right()
    assert row1.duration_label.geometry().bottom() < row1.status_label.geometry().top()
    assert row1.status_label.geometry().right() < row1.score_label.geometry().left()
    widget.hide()

    row1.keep_checkbox.setChecked(False)
    assert keep_events == [("c1", False)]
    assert row1.is_dimmed()

    updated = ClipItem(
        id="c2",
        file_path=Path("clips/beta_renamed.mkv"),
        duration=40.0,
        trim_start=5.0,
        trim_end=15.0,
        status="ready",
        candidates=[HighlightCandidate(start=5.0, end=15.0, score=9.2)],
        keep=True,
    )
    widget.update_clip(updated)
    row2 = widget.row_widget("c2")
    assert row2 is not None
    assert row2.name_label.text() == "beta_renamed.mkv"
    assert row2.duration_label.text() == "00:10 / 00:40"
    assert row2.status_label.text() == "ready"
    assert "9.2" in row2.score_label.text()

    widget.set_clips([])
    assert widget.current_clip_id() is None
    assert changed_events[-1] == ""


def test_clip_list_segments_and_reason_elision_within_320px() -> None:
    widget = ClipListWidget()
    seg1 = ClipItem(
        id="s1",
        file_path=Path("clips/match_highlights.mp4"),
        duration=120.0,
        trim_start=10.0,
        trim_end=22.0,
        status="ready",
        source_group_id="grp1",
        segment_index=1,
        active_score=8.4,
        active_reason="Triple headshot clutch in final zone with very loud squad celebration that should elide cleanly",
        keep=True,
    )
    seg2 = ClipItem(
        id="s2",
        file_path=Path("clips/match_highlights.mp4"),
        duration=120.0,
        trim_start=70.0,
        trim_end=82.0,
        status="ready",
        source_group_id="grp1",
        segment_index=2,
        active_score=6.8,
        active_reason="Funny fail reaction",
        keep=True,
    )
    weak = ClipItem(
        id="w1",
        file_path=Path("clips/lobby_idle.mp4"),
        duration=45.0,
        trim_start=0.0,
        trim_end=15.0,
        status="ready",
        active_score=1.2,
        active_reason="",
        auto_skipped=True,
        keep=False,
    )

    widget.set_clips([seg1, seg2, weak])
    widget.resize(320, 480)
    widget.show()
    _APP.processEvents()

    row1 = widget.row_widget("s1")
    row2 = widget.row_widget("s2")
    row_weak = widget.row_widget("w1")
    assert row1 is not None and row2 is not None and row_weak is not None

    assert row1.segment_label.isVisible() and row1.segment_label.text() == "#1"
    assert row2.segment_label.isVisible() and row2.segment_label.text() == "#2"
    assert "8.4/10" in row1.score_label.text()
    assert row1.reason_label.isVisible()
    assert row1.sizeHint().width() <= 300
    assert row1.keep_checkbox.geometry().right() <= row1.rect().right()
    assert row_weak.reason_label.isVisible()
    assert "Skipped (low score)" in row_weak.reason_label.text()
    assert row_weak.is_dimmed()
    widget.hide()


def test_scan_media_paths_filters_supported_extensions(tmp_path: Path) -> None:
    nested = tmp_path / "sub" / "deep"
    nested.mkdir(parents=True)

    valid_files = [
        tmp_path / "a.mp4",
        tmp_path / "b.MKV",
        tmp_path / "sub" / "c.mov",
        nested / "d.webm",
        nested / "e.avi",
    ]
    ignored_files = [
        tmp_path / "notes.txt",
        tmp_path / "thumb.png",
        tmp_path / "sub" / "audio.wav",
        nested / "archive.zip",
    ]
    for path in valid_files + ignored_files:
        path.write_bytes(b"x")

    found = scan_media_paths([tmp_path, tmp_path / "a.mp4"])
    found_names = {p.name for p in found}
    assert found_names == {"a.mp4", "b.MKV", "c.mov", "d.webm", "e.avi"}
    assert len(found) == 5  # deduplicated


def test_settings_dialog_round_trip_without_mutating_original(tmp_path: Path) -> None:
    original = AppSettings()
    assert original.whisper_model == "large-v3-turbo"
    assert original.vision_model == "qwen2.5-vl-3b"
    assert original.montage_mode == "balanced"
    assert original.min_highlight_score == 4.5
    assert original.auto_skip_weak_clips is True
    assert original.multi_highlight_split is True
    original_arabic = list(original.custom_arabic_keywords)
    original_english = list(original.custom_english_keywords)

    dialog = SettingsDialog(original, models_dir=tmp_path)
    assert dialog.arabic_keywords_edit.layoutDirection() == Qt.LayoutDirection.RightToLeft
    assert "Best Arabic" in dialog.model_radios["large-v3-turbo"].text()
    assert "Recommended" in dialog.model_radios["large-v3-turbo"].text()

    # Mutate controls programmatically
    dialog.model_radios["small"].setChecked(True)
    dialog.vision_radios["qwen2.5-vl-7b"].setChecked(True)
    dialog.device_combo.setCurrentIndex(dialog.device_combo.findData("cpu"))
    assert "CPU" in dialog.resolved_device_label.text()

    dialog.montage_mode_combo.setCurrentIndex(dialog.montage_mode_combo.findData("funny_voice"))
    dialog.min_highlight_score_spin.setValue(6.5)
    dialog.auto_skip_check.setChecked(False)
    dialog.multi_split_check.setChecked(False)

    dialog.language_combo.setCurrentIndex(dialog.language_combo.findData("ar"))
    dialog.audio_track_combo.setCurrentIndex(dialog.audio_track_combo.findData(2))
    dialog.lead_in_spin.setValue(6.5)
    dialog.tail_spin.setValue(3.25)
    dialog.min_clip_spin.setValue(5.0)
    dialog.max_clip_spin.setValue(25.0)
    dialog.arabic_keywords_edit.setPlainText("كفو\n\n  يا ساتر \nوحش")
    dialog.english_keywords_edit.setPlainText("clutch\n  ace  \n")

    dialog.resolution_combo.setCurrentIndex(dialog.resolution_combo.findData("2560x1440"))
    dialog.fps_combo.setCurrentIndex(dialog.fps_combo.findData(30))
    dialog.transition_combo.setCurrentIndex(dialog.transition_combo.findData("fade_black"))
    dialog.transition_sec_spin.setValue(0.6)
    dialog.volume_leveling_check.setChecked(False)
    dialog.encoder_combo.setCurrentIndex(dialog.encoder_combo.findData("libx264"))

    edited = dialog.get_settings()
    assert edited is not original
    assert edited.whisper_model == "small"
    assert edited.vision_model == "qwen2.5-vl-7b"
    assert edited.montage_mode == "funny_voice"
    assert edited.min_highlight_score == 6.5
    assert edited.auto_skip_weak_clips is False
    assert edited.multi_highlight_split is False
    assert edited.compute_device == "cpu"
    assert edited.language_mode == "ar"
    assert edited.audio_track_index == 2
    assert edited.lead_in_sec == 6.5
    assert edited.tail_sec == 3.25
    assert edited.min_clip_sec == 5.0
    assert edited.max_clip_sec == 25.0
    assert edited.custom_arabic_keywords == ["كفو", "يا ساتر", "وحش"]
    assert edited.custom_english_keywords == ["clutch", "ace"]
    assert edited.target_width == 2560
    assert edited.target_height == 1440
    assert edited.target_fps == 30
    assert edited.transition == "fade_black"
    assert edited.transition_sec == 0.6
    assert edited.volume_leveling is False
    assert edited.encoder == "libx264"

    # Original settings must remain untouched
    assert original.whisper_model == "large-v3-turbo"
    assert original.vision_model == "qwen2.5-vl-3b"
    assert original.montage_mode == "balanced"
    assert original.min_highlight_score == 4.5
    assert original.auto_skip_weak_clips is True
    assert original.multi_highlight_split is True
    assert original.compute_device == "auto"
    assert original.language_mode == "auto"
    assert original.audio_track_index is None
    assert original.target_width == 1920
    assert original.target_fps == 60
    assert original.volume_leveling is True
    assert original.custom_arabic_keywords == original_arabic
    assert original.custom_english_keywords == original_english

    # Reset buttons restore defaults
    dialog.reset_arabic_button.click()
    dialog.reset_english_button.click()
    reset_settings = dialog.get_settings()
    assert reset_settings.custom_arabic_keywords == list(DEFAULT_ARABIC_KEYWORDS)
    assert reset_settings.custom_english_keywords == list(DEFAULT_ENGLISH_KEYWORDS)


def test_settings_dialog_vision_download_and_status(tmp_path: Path, monkeypatch) -> None:
    v3_dir = tmp_path / "qwen2.5-vl-3b"
    v3_dir.mkdir(parents=True)
    (v3_dir / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf").write_bytes(b"gguf")
    (v3_dir / "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf").write_bytes(b"mmproj")

    dialog = SettingsDialog(AppSettings(), models_dir=tmp_path)
    assert dialog.vision_status_labels["qwen2.5-vl-3b"].text() == "Installed"
    assert dialog.vision_status_labels["qwen2.5-vl-7b"].text() == "Not downloaded"

    dialog.vision_radios["none"].setChecked(True)
    assert not dialog.vision_download_button.isEnabled()

    started = threading.Event()
    release = threading.Event()

    def fake_vision_download(model_key: str, models_dir=None, progress_callback=None):
        started.set()
        if progress_callback:
            progress_callback(0.5, f"Mock downloading {model_key}")
        release.wait(timeout=2.0)
        target = Path(models_dir) / model_key
        target.mkdir(parents=True, exist_ok=True)
        (target / "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf").write_bytes(b"gguf")
        (target / "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf").write_bytes(b"mmproj")
        if progress_callback:
            progress_callback(1.0, "Done")
        return target

    monkeypatch.setattr(settings_dialog_mod, "download_vision_model", fake_vision_download)
    dialog.vision_radios["qwen2.5-vl-7b"].setChecked(True)
    assert dialog.vision_download_button.isEnabled()
    dialog.vision_download_button.click()
    assert started.wait(timeout=2.0)

    dialog.reject()
    release.set()

    for _ in range(50):
        _APP.processEvents()
        if not settings_dialog_mod._ACTIVE_DOWNLOADS:
            break
        threading.Event().wait(0.02)

    assert not settings_dialog_mod._ACTIVE_DOWNLOADS
    assert (tmp_path / "qwen2.5-vl-7b" / "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf").is_file()


def test_settings_dialog_model_download_status_and_close_safety(
    tmp_path: Path, monkeypatch
) -> None:
    small_dir = tmp_path / "small"
    small_dir.mkdir(parents=True)
    (small_dir / "model.bin").write_bytes(b"stub")
    (small_dir / "config.json").write_text("{}", encoding="utf-8")

    dialog = SettingsDialog(AppSettings(), models_dir=tmp_path)
    assert dialog.model_status_labels["small"].text() == "Installed"
    assert dialog.model_status_labels["large-v3-turbo"].text() == "Not downloaded"

    # Simulate a slow mocked download and close the dialog mid-download.
    started = threading.Event()
    release = threading.Event()

    def fake_download(model_key: str, models_dir=None, progress_callback=None):
        started.set()
        if progress_callback:
            progress_callback(0.5, f"Mock downloading {model_key}")
        release.wait(timeout=2.0)
        target = Path(models_dir) / model_key
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.bin").write_bytes(b"stub")
        (target / "config.json").write_text("{}", encoding="utf-8")
        if progress_callback:
            progress_callback(1.0, "Done")
        return target

    monkeypatch.setattr(settings_dialog_mod, "download_model", fake_download)
    dialog.model_radios["large-v3-turbo"].setChecked(True)
    dialog.download_button.click()
    assert started.wait(timeout=2.0)

    # Close dialog while worker thread is still running
    dialog.reject()
    release.set()

    # Drain Qt events until the background thread finishes cleanly
    for _ in range(50):
        _APP.processEvents()
        if not settings_dialog_mod._ACTIVE_DOWNLOADS:
            break
        threading.Event().wait(0.02)

    assert not settings_dialog_mod._ACTIVE_DOWNLOADS
    assert (tmp_path / "large-v3-turbo" / "model.bin").is_file()
