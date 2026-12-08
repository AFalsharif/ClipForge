"""Arabic & English gaming reaction normalization and keyword matching."""

from __future__ import annotations

import re
from typing import Sequence

from app.config import DEFAULT_ARABIC_KEYWORDS, DEFAULT_ENGLISH_KEYWORDS

# Arabic diacritics / tashkeel (\u064B-\u065F), superscript alef (\u0670),
# Quranic annotation marks (\u06D6-\u06ED), and tatweel/kashida (\u0640).
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0640\u064B-\u065F\u0670\u06D6-\u06ED]")
_ALEF_VARIANTS_RE = re.compile(r"[أإآٱ]")
_WHITESPACE_RE = re.compile(r"\s+")
_ELONGATION_RE = re.compile(r"(.)\1+")
_NON_WORD_CLEAN_RE = re.compile(r"[^\w\s']", re.UNICODE)

# Laughter detectors (evaluated BEFORE elongation collapse so 'ههههه' isn't collapsed to 'ه')
_ARABIC_LAUGHTER_RE = re.compile(
    r"(?<!\w)(?:ه{3,}|(?:ها){2,}ه?)(?!\w)",
    re.UNICODE,
)
_ENGLISH_LAUGHTER_RE = re.compile(
    r"(?<!\w)(?:(?:ha){2,}h?a*|(?:he){2,}h?e*|lmao+|lmfao+|rofl+)(?!\w)",
    re.IGNORECASE,
)


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text by stripping tashkeel/tatweel and unifying letter forms.

    - Strips diacritics (`\\u064B-\\u065F`, `\\u0670`, `\\u06D6-\\u06ED`) and tatweel (`\\u0640`).
    - Unifies `أ`/`إ`/`آ`/`ٱ` -> `ا`, `ة` -> `ه`, `ى` -> `ي`.
    - Normalizes whitespace.
    """
    if not text:
        return ""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text)
    cleaned = _ALEF_VARIANTS_RE.sub("ا", cleaned)
    cleaned = cleaned.replace("ة", "ه").replace("ى", "ي")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def collapse_elongation(text: str) -> str:
    """Collapse runs of consecutive duplicate characters (e.g. 'واللههههه' -> 'واله')."""
    if not text:
        return ""
    return _ELONGATION_RE.sub(r"\1", text)


def _clean_for_matching(text: str) -> str:
    """Replace punctuation with spaces while preserving word characters and apostrophes."""
    cleaned = _NON_WORD_CLEAN_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _keyword_weight(keyword: str) -> float:
    """Assign slightly higher score to multi-word reaction phrases."""
    return 1.5 if len(keyword.split()) >= 2 else 1.0


def _build_arabic_pattern(kw_norm: str) -> str:
    """Build a boundary-safe regex allowing Arabic elongation and 'و'/'ال' prefixes."""
    parts: list[str] = []
    i = 0
    n = len(kw_norm)
    while i < n:
        ch = kw_norm[i]
        if ch.isspace():
            while i < n and kw_norm[i].isspace():
                i += 1
            parts.append(r"\s+")
            continue
        j = i + 1
        while j < n and kw_norm[j] == ch:
            j += 1
        run_len = j - i
        escaped = re.escape(ch)
        parts.append(f"{escaped}+" if run_len == 1 else f"{escaped}{{{run_len},}}")
        i = j

    body = "".join(parts)
    conj_prefix = "" if kw_norm.startswith("و") else "(?:و)?"
    art_prefix = "" if kw_norm.startswith("ال") else "(?:ال+)?"
    return rf"(?<!\w){conj_prefix}{art_prefix}{body}(?!\w)"


def match_keywords(
    text: str,
    arabic_keywords: Sequence[str] | None = None,
    english_keywords: Sequence[str] | None = None,
) -> tuple[list[str], float]:
    """Match Arabic/English gaming reaction keywords and laughter in text.

    Returns:
        A tuple ``(matched_keywords_deduped, total_keyword_score)``.
    """
    if not text or not text.strip():
        return [], 0.0

    ar_list = (
        DEFAULT_ARABIC_KEYWORDS if arabic_keywords is None else arabic_keywords
    )
    en_list = (
        DEFAULT_ENGLISH_KEYWORDS if english_keywords is None else english_keywords
    )

    normalized = normalize_arabic(text)
    cleaned = _clean_for_matching(normalized)
    collapsed = collapse_elongation(cleaned)

    cleaned_lower = cleaned.lower()
    cleaned_no_apos = cleaned_lower.replace("'", "")
    collapsed_lower = collapsed.lower()
    collapsed_no_apos = collapsed_lower.replace("'", "")

    matched: list[str] = []
    seen: set[str] = set()
    total_score = 0.0

    # 1. Arabic keywords (normalized with elongation-tolerant & prefix-aware matching)
    for raw_kw in ar_list:
        kw_stripped = raw_kw.strip()
        if not kw_stripped:
            continue
        kw_key = f"ar:{kw_stripped}"
        if kw_key in seen:
            continue

        kw_norm = _clean_for_matching(normalize_arabic(kw_stripped))
        if not kw_norm:
            continue

        pattern = _build_arabic_pattern(kw_norm)
        if re.search(pattern, cleaned, flags=re.UNICODE):
            seen.add(kw_key)
            matched.append(kw_stripped)
            total_score += _keyword_weight(kw_stripped)

    # 2. English keywords (case-insensitive word boundaries + safe stretched-word matching)
    for raw_kw in en_list:
        kw_stripped = raw_kw.strip()
        if not kw_stripped:
            continue
        kw_lower = kw_stripped.lower()
        kw_key = f"en:{kw_lower}"
        if kw_key in seen:
            continue

        kw_clean = _clean_for_matching(kw_lower)
        if not kw_clean:
            continue
        kw_no_apos = kw_clean.replace("'", "")

        hit = False
        # Exact word-boundary match (with or without apostrophe, e.g. "let's go" / "lets go")
        if re.search(rf"(?<!\w){re.escape(kw_clean)}(?!\w)", cleaned_lower):
            hit = True
        elif kw_no_apos != kw_clean and re.search(
            rf"(?<!\w){re.escape(kw_no_apos)}(?!\w)", cleaned_no_apos
        ):
            hit = True
        else:
            # Handle stretched reactions (e.g. "noooo wayyy", "cluuutch", "gggg")
            kw_collapsed = collapse_elongation(kw_no_apos)
            if len(kw_collapsed) >= 3:
                if re.search(
                    rf"(?<!\w){re.escape(kw_collapsed)}(?!\w)", collapsed_no_apos
                ):
                    hit = True
            elif len(kw_clean) >= 2 and len(set(kw_clean)) == 1:
                # Repeated-letter short tokens like "gg" -> match "gg", "ggg", etc.
                ch = re.escape(kw_clean[0])
                if re.search(rf"(?<!\w){ch}{{{len(kw_clean)},}}(?!\w)", cleaned_lower):
                    hit = True

        if hit:
            seen.add(kw_key)
            matched.append(kw_stripped)
            total_score += _keyword_weight(kw_stripped)

    # 3. Arabic & English laughter detection (on pre-collapse normalized text)
    if _ARABIC_LAUGHTER_RE.search(cleaned) or _ENGLISH_LAUGHTER_RE.search(cleaned_lower):
        if "laughter" not in seen:
            seen.add("laughter")
            matched.append("laughter")
            total_score += 1.0

    return matched, round(total_score, 4)


__all__ = [
    "normalize_arabic",
    "collapse_elongation",
    "match_keywords",
]
