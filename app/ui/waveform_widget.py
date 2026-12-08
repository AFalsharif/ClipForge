"""Custom QPainter waveform/timeline widget with trim handles, spikes and candidates."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from app.models.clip_item import HighlightCandidate, VisualEvent
from app.ui import styles

MIN_TRIM_GAP = 0.5
HANDLE_HIT_PX = 8
RULER_HEIGHT = 16
CANDIDATE_ROW = 12
PAD_X = 8

_BG = QColor(18, 20, 26)
_WAVE = QColor(90, 160, 220)
_SPIKE = QColor(styles.SPIKE)
_VISUAL = QColor(styles.ACCENT_2)
_VISUAL_STATIC = QColor(138, 147, 166, 75)
_ACCENT = QColor(80, 200, 140)
_CANDIDATE = QColor(230, 90, 200)
_RULER_TEXT = QColor(160, 165, 175)


def _fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 60:02d}:{sec % 60:02d}"


class WaveformWidget(QWidget):
    """Timeline widget showing waveform, spikes, candidates, trim window and playhead."""

    trim_changed = Signal(float, float)
    seek_requested = Signal(float)
    candidate_clicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._duration = 0.0
        self._waveform: list[float] = []
        self._spikes: list[float] = []
        self._candidates: list[HighlightCandidate] = []
        self._visual_events: list[VisualEvent] = []
        self._trim_start = 0.0
        self._trim_end = 0.0
        self._playhead = 0.0
        self._drag: str | None = None  # "start" | "end" | "seek" | None
        self.setMinimumHeight(110)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    # ------------------------------------------------------------------ API
    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(600, 120)

    def set_clip_data(
        self,
        duration: float,
        waveform: list[float],
        spike_times: list[float],
        candidates: list[HighlightCandidate],
        visual_events: list[VisualEvent] | None = None,
    ) -> None:
        self._duration = max(0.0, float(duration or 0.0))
        self._waveform = [max(0.0, min(1.0, float(v))) for v in (waveform or [])]
        self._spikes = [float(t) for t in (spike_times or [])]
        self._candidates = list(candidates or [])
        self._visual_events = list(visual_events or [])
        self._playhead = 0.0
        self._drag = None
        self._trim_start, self._trim_end = self._clamp_trim(0.0, self._duration)
        self.update()

    def set_trim(self, start: float, end: float) -> None:
        self._trim_start, self._trim_end = self._clamp_trim(float(start), float(end))
        self.update()

    def trim(self) -> tuple[float, float]:
        return (self._trim_start, self._trim_end)

    def set_playhead(self, sec: float) -> None:
        self._playhead = max(0.0, min(float(sec), self._duration))
        self.update()

    def playhead(self) -> float:
        return self._playhead

    def duration(self) -> float:
        return self._duration

    def clear(self) -> None:
        self._duration = 0.0
        self._waveform = []
        self._spikes = []
        self._candidates = []
        self._visual_events = []
        self._trim_start = self._trim_end = 0.0
        self._playhead = 0.0
        self._drag = None
        self.unsetCursor()
        self.update()

    # -------------------------------------------------------------- helpers
    def _clamp_trim(self, start: float, end: float) -> tuple[float, float]:
        d = self._duration
        if d <= 0:
            return (0.0, 0.0)
        if end < start:
            start, end = end, start
        start = max(0.0, min(start, d))
        end = max(0.0, min(end, d))
        gap = min(MIN_TRIM_GAP, d)
        if end - start < gap:
            end = start + gap
            if end > d:
                end = d
                start = max(0.0, d - gap)
        return (start, end)

    def _content_width(self) -> float:
        return max(1.0, self.width() - 2 * PAD_X)

    def time_to_x(self, sec: float) -> float:
        if self._duration <= 0:
            return float(PAD_X)
        return PAD_X + (sec / self._duration) * self._content_width()

    def x_to_time(self, x: float) -> float:
        if self._duration <= 0:
            return 0.0
        t = (x - PAD_X) / self._content_width() * self._duration
        return max(0.0, min(t, self._duration))

    def _wave_rect(self) -> QRectF:
        top = RULER_HEIGHT
        bottom = self.height() - CANDIDATE_ROW
        return QRectF(PAD_X, top, self._content_width(), max(1.0, bottom - top))

    def _candidate_y(self) -> float:
        return self.height() - CANDIDATE_ROW / 2

    def _hit_handle(self, x: float) -> str | None:
        if self._duration <= 0:
            return None
        ds = abs(x - self.time_to_x(self._trim_start))
        de = abs(x - self.time_to_x(self._trim_end))
        if min(ds, de) > HANDLE_HIT_PX:
            return None
        return "start" if ds <= de else "end"

    def _hit_candidate(self, pos: QPointF) -> int | None:
        if self._duration <= 0:
            return None
        if abs(pos.y() - self._candidate_y()) > CANDIDATE_ROW:
            return None
        best, best_d = None, 7.0
        for i, c in enumerate(self._candidates):
            t = c.peak_time if c.peak_time is not None else (c.start + c.end) / 2
            d = abs(pos.x() - self.time_to_x(t))
            if d <= best_d:
                best, best_d = i, d
        return best

    # ---------------------------------------------------------------- mouse
    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._duration <= 0:
            super().mousePressEvent(event)
            return
        pos = event.position()
        cand = self._hit_candidate(pos)
        if cand is not None:
            self.candidate_clicked.emit(cand)
            event.accept()
            return
        handle = self._hit_handle(pos.x())
        if handle is not None:
            self._drag = handle
        else:
            self._drag = "seek"
            t = self.x_to_time(pos.x())
            self._playhead = t
            self.seek_requested.emit(t)
            self.update()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        x = event.position().x()
        if self._drag in ("start", "end"):
            t = self.x_to_time(x)
            s, e = self._trim_start, self._trim_end
            gap = min(MIN_TRIM_GAP, self._duration)
            if self._drag == "start":
                s = max(0.0, min(t, e - gap))
            else:
                e = min(self._duration, max(t, s + gap))
            if (s, e) != (self._trim_start, self._trim_end):
                self._trim_start, self._trim_end = s, e
                self.trim_changed.emit(s, e)
                self.update()
        elif self._drag == "seek":
            t = self.x_to_time(x)
            self._playhead = t
            self.seek_requested.emit(t)
            self.update()
        else:
            if self._hit_handle(x) is not None:
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            elif self._hit_candidate(event.position()) is not None:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                self.unsetCursor()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drag = None
        event.accept()

    # ---------------------------------------------------------------- paint
    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.fillRect(self.rect(), _BG)
            wr = self._wave_rect()
            if self._duration <= 0:
                p.setPen(_RULER_TEXT)
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No clip selected")
                return
            self._paint_ruler(p)
            self._paint_waveform(p, wr)
            self._paint_trim(p, wr)
            self._paint_spikes(p, wr)
            self._paint_visual_events(p, wr)
            self._paint_candidates(p)
            # playhead
            x = self.time_to_x(self._playhead)
            p.setPen(QPen(QColor(255, 255, 255), 1.5))
            p.drawLine(QPointF(x, wr.top() - 2), QPointF(x, wr.bottom()))
        finally:
            p.end()

    def _paint_ruler(self, p: QPainter) -> None:
        font = QFont(self.font())
        font.setPointSizeF(7.5)
        p.setFont(font)
        width = self._content_width()
        n_ticks = max(2, min(10, int(width // 70)))
        p.setPen(_RULER_TEXT)
        for i in range(n_ticks + 1):
            t = self._duration * i / n_ticks
            x = self.time_to_x(t)
            p.drawLine(QPointF(x, RULER_HEIGHT - 4), QPointF(x, RULER_HEIGHT))
            label = _fmt_time(t)
            fm_w = p.fontMetrics().horizontalAdvance(label)
            tx = min(max(x - fm_w / 2, 0.0), self.width() - fm_w)
            p.drawText(QPointF(tx, RULER_HEIGHT - 5), label)

    def _paint_waveform(self, p: QPainter, wr: QRectF) -> None:
        n = len(self._waveform)
        mid = wr.center().y()
        p.setPen(QPen(QColor(60, 66, 80), 1))
        p.drawLine(QPointF(wr.left(), mid), QPointF(wr.right(), mid))
        if n == 0:
            return
        half = wr.height() / 2 - 2
        bar_w = wr.width() / n
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_WAVE)
        for i, v in enumerate(self._waveform):
            h = max(1.0, v * half)
            x = wr.left() + i * bar_w
            p.drawRect(QRectF(x, mid - h, max(1.0, bar_w - (1 if bar_w > 3 else 0)), 2 * h))

    def _paint_trim(self, p: QPainter, wr: QRectF) -> None:
        xs = self.time_to_x(self._trim_start)
        xe = self.time_to_x(self._trim_end)
        band = QColor(_ACCENT)
        band.setAlpha(55)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(band)
        p.drawRect(QRectF(xs, wr.top(), xe - xs, wr.height()))
        p.setBrush(_ACCENT)
        for x in (xs, xe):
            p.drawRect(QRectF(x - 2, wr.top(), 4, wr.height()))
            p.drawRoundedRect(QRectF(x - 4, wr.center().y() - 10, 8, 20), 2, 2)

    def _paint_spikes(self, p: QPainter, wr: QRectF) -> None:
        p.setPen(QPen(_SPIKE, 1.5))
        for t in self._spikes:
            if 0 <= t <= self._duration:
                x = self.time_to_x(t)
                p.drawLine(QPointF(x, wr.top()), QPointF(x, wr.top() + 8))
                p.drawLine(QPointF(x, wr.bottom() - 8), QPointF(x, wr.bottom()))

    def _paint_visual_events(self, p: QPainter, wr: QRectF) -> None:
        if not self._visual_events or self._duration <= 0:
            return
        mid_y = wr.center().y()
        for ev in self._visual_events:
            t = float(getattr(ev, "time", 0.0))
            if not (0.0 <= t <= self._duration):
                continue
            x = self.time_to_x(t)
            kind = (getattr(ev, "kind", "") or "").lower()
            if kind == "static_menu":
                p.setPen(QPen(_VISUAL_STATIC, 1.0))
                p.drawLine(QPointF(x, wr.top() + 1), QPointF(x, wr.top() + 5))
                continue
            p.setPen(QPen(_VISUAL, 1.75))
            p.drawLine(QPointF(x, wr.top() + 10), QPointF(x, min(mid_y - 2, wr.top() + 22)))
            p.setBrush(_VISUAL)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(x, wr.top() + 10), 2.2, 2.2)

    def _paint_candidates(self, p: QPainter) -> None:
        y = self._candidate_y()
        p.setPen(QPen(QColor(255, 255, 255, 160), 1))
        p.setBrush(_CANDIDATE)
        for c in self._candidates:
            t = c.peak_time if c.peak_time is not None else (c.start + c.end) / 2
            x = self.time_to_x(max(0.0, min(t, self._duration)))
            r = 4.5
            p.drawPolygon(
                QPolygonF(
                    [QPointF(x, y - r), QPointF(x + r, y), QPointF(x, y + r), QPointF(x - r, y)]
                )
            )


__all__ = ["WaveformWidget"]
