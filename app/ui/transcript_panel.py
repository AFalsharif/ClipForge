"""Transcript + highlight-candidate panel with Arabic RTL / English LTR rendering."""

from __future__ import annotations

import html
import re
from typing import Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.ml.arabic_text import match_keywords
from app.models.clip_item import ClipItem

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")

_HIGHLIGHT_COLOR = "#FFB020"


def contains_arabic(text: str) -> bool:
    """Return True when the text is predominantly Arabic script."""
    if not text:
        return False
    ar = len(_ARABIC_CHAR_RE.findall(text))
    if ar == 0:
        return False
    latin = len(_LATIN_CHAR_RE.findall(text))
    return ar >= latin


def format_mmss(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


def highlight_html(text: str, keywords: Sequence[str]) -> str:
    """Escape text and wrap literal (case-insensitive) keyword occurrences in bold color."""
    escaped = html.escape(text)
    terms = sorted({k for k in keywords if k and k != "laughter"}, key=len, reverse=True)
    if not terms:
        return escaped
    pattern = re.compile("|".join(re.escape(html.escape(t)) for t in terms), re.IGNORECASE)
    return pattern.sub(
        lambda m: f'<b><span style="color:{_HIGHLIGHT_COLOR}">{m.group(0)}</span></b>',
        escaped,
    )


class TranscriptPanel(QWidget):
    """Shows timestamped transcript segments and ranked highlight candidates."""

    seek_requested = Signal(float)
    candidate_selected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._clip: ClipItem | None = None
        self._ar_keywords: list[str] | None = None
        self._en_keywords: list[str] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        cand_title = QLabel("Highlight candidates")
        cand_title.setObjectName("sectionTitle")
        layout.addWidget(cand_title)

        self.candidate_list = QListWidget()
        self.candidate_list.setObjectName("candidateList")
        self.candidate_list.setMaximumHeight(120)
        self.candidate_list.itemClicked.connect(self._on_candidate_clicked)
        layout.addWidget(self.candidate_list)

        tr_title = QLabel("Transcript")
        tr_title.setObjectName("sectionTitle")
        layout.addWidget(tr_title)

        self.segment_list = QListWidget()
        self.segment_list.setObjectName("transcriptList")
        self.segment_list.setWordWrap(True)
        self.segment_list.itemClicked.connect(self._on_segment_clicked)
        layout.addWidget(self.segment_list, 1)

        self.placeholder = QLabel("Select a clip to see its transcript.")
        self.placeholder.setObjectName("mutedLabel")
        self.placeholder.setProperty("muted", True)
        self.placeholder.setWordWrap(True)
        layout.addWidget(self.placeholder)

    # ------------------------------------------------------------------ API
    def set_keywords(self, arabic: Sequence[str] | None, english: Sequence[str] | None) -> None:
        self._ar_keywords = list(arabic) if arabic is not None else None
        self._en_keywords = list(english) if english is not None else None
        self._rebuild()

    def set_clip(self, clip: ClipItem | None) -> None:
        self._clip = clip
        self._rebuild()

    def clip(self) -> ClipItem | None:
        return self._clip

    def segment_count(self) -> int:
        return self.segment_list.count()

    def candidate_count(self) -> int:
        return self.candidate_list.count()

    # ------------------------------------------------------------- internals
    def _rebuild(self) -> None:
        self.segment_list.clear()
        self.candidate_list.clear()
        clip = self._clip
        if clip is None:
            self.placeholder.setText("Select a clip to see its transcript.")
            self.placeholder.setVisible(True)
            return

        for idx, cand in enumerate(clip.candidates):
            reasons = ", ".join(cand.reasons) if cand.reasons else "—"
            cat = (getattr(cand, "category", "") or "").strip()
            cat_part = f"[{cat}]  " if cat else ""
            summary = (getattr(cand, "summary", "") or "").strip()
            summary_part = f" — {summary}" if summary else ""
            text = (
                f"#{idx + 1}  {format_mmss(cand.start)}–{format_mmss(cand.end)}  "
                f"score {cand.score:.2f}  {cat_part}·  {reasons}{summary_part}"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            item.setToolTip(text)
            self.candidate_list.addItem(item)

        for seg in clip.transcript:
            text = (seg.text or "").strip()
            kws, _score = match_keywords(text, self._ar_keywords, self._en_keywords)
            rtl = contains_arabic(text)
            stamp = f"[{format_mmss(seg.start)}]"
            body = highlight_html(text, kws)
            badge = ""
            if kws:
                badge = (
                    f' <span style="color:{_HIGHLIGHT_COLOR}">★ '
                    f"{html.escape(', '.join(kws))}</span>"
                )
            label = QLabel()
            label.setTextFormat(Qt.TextFormat.RichText)
            label.setWordWrap(True)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            if rtl:
                label.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
                label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                label.setText(f'<div dir="rtl">{body}{badge} <span dir="ltr">{stamp}</span></div>')
            else:
                label.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
                label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                label.setText(f'<div dir="ltr">{stamp} {body}{badge}</div>')
            label.setContentsMargins(6, 3, 6, 3)

            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, float(seg.start))
            item.setData(Qt.ItemDataRole.UserRole + 1, "rtl" if rtl else "ltr")
            item.setData(Qt.ItemDataRole.UserRole + 2, list(kws))
            item.setToolTip(f"{stamp} {text}")
            width = max(200, self.segment_list.viewport().width() - 12)
            label.setFixedWidth(width)
            label.adjustSize()
            item.setSizeHint(QSize(width, max(26, label.sizeHint().height() + 4)))
            label.setMinimumWidth(0)
            label.setMaximumWidth(16777215)
            self.segment_list.addItem(item)
            self.segment_list.setItemWidget(item, label)

        if clip.transcript:
            self.placeholder.setVisible(False)
        else:
            if clip.status == "ready":
                msg = "No speech transcript (audio-spike analysis only or no speech found)."
            elif clip.status == "analyzing":
                msg = "Analyzing…"
            elif clip.status == "error":
                msg = f"Analysis failed: {clip.error_message or 'unknown error'}"
            else:
                msg = "Not analyzed yet — run Analyze All."
            self.placeholder.setText(msg)
            self.placeholder.setVisible(True)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        width = max(200, self.segment_list.viewport().width() - 12)
        for i in range(self.segment_list.count()):
            item = self.segment_list.item(i)
            label = self.segment_list.itemWidget(item)
            if label is None:
                continue
            h = label.heightForWidth(width) if label.hasHeightForWidth() else label.sizeHint().height()
            item.setSizeHint(QSize(width, max(26, h + 4)))

    def _on_segment_clicked(self, item: QListWidgetItem) -> None:
        start = item.data(Qt.ItemDataRole.UserRole)
        if start is not None:
            self.seek_requested.emit(float(start))

    def _on_candidate_clicked(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is not None:
            self.candidate_selected.emit(int(idx))


__all__ = ["TranscriptPanel", "contains_arabic", "format_mmss", "highlight_html"]
