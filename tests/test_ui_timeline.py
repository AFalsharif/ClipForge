"""Tests for the timeline waveform widget and video player (offscreen Qt)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QSignalSpy, QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app.models.clip_item import HighlightCandidate, VisualEvent  # noqa: E402
from app.ui.video_player import VideoPlayer  # noqa: E402
from app.ui.waveform_widget import WaveformWidget  # noqa: E402

app = QApplication.instance() or QApplication([])


def _process(ms: int = 50) -> None:
    QTest.qWait(ms)


@pytest.fixture
def wave():
    w = WaveformWidget()
    w.resize(520, 120)
    w.show()
    _process()
    yield w
    w.close()
    w.deleteLater()


def _populate(w: WaveformWidget, duration: float = 20.0) -> list[HighlightCandidate]:
    cands = [
        HighlightCandidate(start=2.0, end=6.0, score=0.9, peak_time=4.0),
        HighlightCandidate(start=12.0, end=16.0, score=0.5, peak_time=None),
    ]
    visuals = [
        VisualEvent(time=3.5, kind="killfeed", score=8.0, label="Eliminated"),
        VisualEvent(time=10.0, kind="static_menu", score=0.0, label="Menu"),
        VisualEvent(time=14.0, kind="hud_flash", score=6.5, label="Flash"),
    ]
    waveform = [abs(((i * 37) % 100) / 100.0) for i in range(200)]
    w.set_clip_data(duration, waveform, [3.0, 9.5, 15.0], cands, visual_events=visuals)
    return cands


# ---------------------------------------------------------------- waveform
def test_trim_round_trip_and_clamping(wave):
    _populate(wave)
    assert wave.trim() == (0.0, 20.0)
    wave.set_trim(3.0, 8.0)
    assert wave.trim() == pytest.approx((3.0, 8.0))
    wave.set_trim(-5.0, 100.0)
    assert wave.trim() == pytest.approx((0.0, 20.0))
    wave.set_trim(5.0, 5.1)  # below min gap
    s, e = wave.trim()
    assert e - s == pytest.approx(0.5)
    wave.set_trim(19.9, 25.0)  # gap at end of clip
    s, e = wave.trim()
    assert e == pytest.approx(20.0) and e - s == pytest.approx(0.5)
    wave.set_trim(10.0, 4.0)  # reversed
    s, e = wave.trim()
    assert s < e


def test_zero_duration_graceful(wave):
    wave.set_clip_data(0.0, [], [], [])
    assert wave.trim() == (0.0, 0.0)
    wave.set_trim(1.0, 5.0)
    assert wave.trim() == (0.0, 0.0)
    spy = QSignalSpy(wave.seek_requested)
    QTest.mouseClick(wave, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(100, 60))
    assert spy.count() == 0
    assert not wave.grab().isNull()


def test_trim_changed_on_drag_not_programmatic(wave):
    _populate(wave)
    spy = QSignalSpy(wave.trim_changed)
    wave.set_trim(4.0, 12.0)
    assert spy.count() == 0

    y = 60
    x0 = int(round(wave.time_to_x(4.0)))
    x1 = int(round(wave.time_to_x(8.0)))
    QTest.mousePress(wave, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x0, y))
    QTest.mouseMove(wave, QPoint((x0 + x1) // 2, y))
    QTest.mouseMove(wave, QPoint(x1, y))
    QTest.mouseRelease(wave, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x1, y))
    assert spy.count() >= 1
    s, e = wave.trim()
    assert s == pytest.approx(8.0, abs=0.2)
    assert e == pytest.approx(12.0)
    last = spy.at(spy.count() - 1)
    assert last[0] == pytest.approx(s) and last[1] == pytest.approx(e)

    # dragging start past end respects min gap
    xs = int(round(wave.time_to_x(s)))
    xe = int(round(wave.time_to_x(19.0)))
    QTest.mousePress(wave, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(xs, y))
    QTest.mouseMove(wave, QPoint(xe, y))
    QTest.mouseRelease(wave, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(xe, y))
    s, e = wave.trim()
    assert e - s == pytest.approx(0.5)


def test_end_handle_drag(wave):
    _populate(wave)
    wave.set_trim(4.0, 12.0)
    spy = QSignalSpy(wave.trim_changed)
    y = 60
    x0 = int(round(wave.time_to_x(12.0)))
    x1 = int(round(wave.time_to_x(16.0)))
    QTest.mousePress(wave, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x0, y))
    QTest.mouseMove(wave, QPoint(x1, y))
    QTest.mouseRelease(wave, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x1, y))
    assert spy.count() >= 1
    assert wave.trim()[0] == pytest.approx(4.0)
    assert wave.trim()[1] == pytest.approx(16.0, abs=0.2)


def test_seek_requested_on_click(wave):
    _populate(wave)
    wave.set_trim(2.0, 6.0)
    seek = QSignalSpy(wave.seek_requested)
    trim = QSignalSpy(wave.trim_changed)
    x = int(round(wave.time_to_x(10.0)))
    QTest.mouseClick(wave, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x, 50))
    assert seek.count() == 1
    assert seek.at(0)[0] == pytest.approx(10.0, abs=0.2)
    assert trim.count() == 0


def test_candidate_clicked(wave):
    _populate(wave)
    wave.set_trim(0.0, 20.0)
    spy = QSignalSpy(wave.candidate_clicked)
    y = int(wave.height() - 6)
    QTest.mouseClick(
        wave, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        QPoint(int(round(wave.time_to_x(4.0))), y),
    )
    QTest.mouseClick(
        wave, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        QPoint(int(round(wave.time_to_x(14.0))), y),
    )
    assert spy.count() == 2
    assert spy.at(0)[0] == 0 and spy.at(1)[0] == 1


def test_render_empty_and_populated(wave):
    assert not wave.grab().isNull()
    _populate(wave)
    wave.set_trim(3.0, 9.0)
    wave.set_playhead(5.0)
    img = wave.grab()
    assert not img.isNull() and img.width() > 0
    # Verify cyan visual markers are painted onto the widget image
    qimg = img.toImage()
    cyan_pixels = 0
    x_vis = int(round(wave.time_to_x(3.5)))
    for dx in range(-2, 3):
        for y in range(16, 45):
            c = qimg.pixelColor(max(0, min(qimg.width() - 1, x_vis + dx)), y)
            if c.green() > 170 and c.blue() > 170 and c.red() < 60:
                cyan_pixels += 1
    assert cyan_pixels > 0
    wave.clear()
    assert wave.trim() == (0.0, 0.0)
    assert not wave.grab().isNull()
    assert wave.minimumHeight() >= 110


# ------------------------------------------------------------------ player
def test_video_player_construct_and_loop():
    p = VideoPlayer()
    p.resize(640, 400)
    assert not p.is_playing()
    p.set_loop_range(2.0, 5.0)
    assert p.loop_range() == (2.0, 5.0)
    assert p.jump_button.isEnabled()
    p.set_loop_enabled(True)
    assert p.is_loop_enabled() and p.loop_button.isChecked()
    p.set_loop_enabled(False)
    assert not p.is_loop_enabled() and not p.loop_button.isChecked()
    p.set_loop_range(None, None)
    assert p.loop_range() == (None, None)
    assert not p.jump_button.isEnabled()
    p.play()  # no source: must not raise
    p.toggle_play()
    p.seek(1.0)
    assert p.position_sec() >= 0.0
    p.clear()
    p.close()
    p.deleteLater()
    QApplication.processEvents()


def test_video_player_missing_file(tmp_path):
    p = VideoPlayer()
    errors: list[str] = []
    p.error_occurred.connect(errors.append)
    p.load(tmp_path / "does_not_exist.mp4")
    _process()
    assert errors
    p.play()
    assert not p.is_playing()
    p.clear()
    p.close()
    p.deleteLater()
    QApplication.processEvents()


@pytest.fixture(scope="module")
def tiny_clip(tmp_path_factory) -> Path:
    from app.media.ffmpeg_utils import get_ffmpeg_path

    out = tmp_path_factory.mktemp("clip") / "tiny.mp4"
    cmd = [
        str(get_ffmpeg_path()), "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=size=160x90:rate=15:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out),
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(cmd, check=True, capture_output=True, creationflags=flags, timeout=60)
    assert out.is_file()
    return out


def test_video_player_load_real_clip(tiny_clip):
    p = VideoPlayer()
    durations: list[float] = []
    p.duration_changed.connect(durations.append)
    p.load(tiny_clip)
    QTest.qWait(1000)
    p.set_loop_range(0.5, 1.5)
    p.set_loop_enabled(True)
    p.jump_to_highlight()
    QTest.qWait(300)
    p.pause()
    p.stop()
    assert p.source() == tiny_clip
    p.clear()
    assert p.source() is None
    p.close()
    p.deleteLater()
    QApplication.processEvents()
