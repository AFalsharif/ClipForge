"""Unit tests for Arabic/English normalization, elongation collapse, and keyword matching."""

from __future__ import annotations

from app.ml.arabic_text import collapse_elongation, match_keywords, normalize_arabic


def test_normalize_arabic_strips_diacritics_tatweel_and_unifies_letters() -> None:
    raw = "  أَبلَعْ  إِنْ  آهٍ  ٱللّٰهُ  لَقْطَةٌ  عَلَى  كـفـو  "
    norm = normalize_arabic(raw)
    assert norm == "ابلع ان اه الله لقطه علي كفو"

    # Quranic annotation range (\u06D6-\u06ED) is also stripped
    assert normalize_arabic("كفو\u06D6\u06ED") == "كفو"
    assert normalize_arabic("") == ""


def test_collapse_elongation_handles_stretched_arabic_and_english() -> None:
    assert collapse_elongation("واللههههه") == "واله"
    assert collapse_elongation("والله") == "واله"
    assert collapse_elongation("كفووو") == "كفو"
    assert collapse_elongation("لااااا") == "لا"
    assert collapse_elongation("مستحييييل") == "مستحيل"
    assert collapse_elongation("noooo wayyy") == "no way"
    assert collapse_elongation("") == ""


def test_match_keywords_stretched_arabic_reactions() -> None:
    text = "واللههههه كفوووو مستحييييل يا ساتر!!"
    matched, score = match_keywords(text)
    assert "والله" in matched
    assert "كفو" in matched
    assert "مستحيل" in matched
    assert "يا ساتر" in matched
    assert score >= 4.5


def test_match_keywords_arabic_variants_and_diacritics() -> None:
    text = "أَبْلَعْ لَقْطَةٌ حُلْوَةٌ أُسْطُورِي الهيدشوت"
    matched, score = match_keywords(text)
    assert "ابلع" in matched
    assert "لقطة" in matched
    assert "حلوة" in matched
    assert "اسطوري" in matched
    assert "هيدشوت" in matched
    assert score >= 5.0


def test_match_keywords_laughter_arabic_and_english() -> None:
    for sample in (
        "ههههه متت",
        "ههههههههه",
        "هاهاها",
        "haha what was that",
        "hahaha no way",
        "LMAO",
        "lmfaooo",
    ):
        matched, score = match_keywords(sample, arabic_keywords=[], english_keywords=[])
        assert "laughter" in matched, f"Expected laughter match for: {sample!r}"
        assert score > 0.0

    # Single or double 'ه' should NOT trigger laughter
    matched_no, score_no = match_keywords(
        "هه", arabic_keywords=[], english_keywords=[]
    )
    assert matched_no == []
    assert score_no == 0.0


def test_match_keywords_mixed_arabic_english_code_switching() -> None:
    text = "والله كفووو bro clip that insane clutch ههههه"
    matched, score = match_keywords(text)
    assert "والله" in matched
    assert "كفو" in matched
    assert "clip that" in matched
    assert "insane" in matched
    assert "clutch" in matched
    assert "laughter" in matched
    # Deduplicated
    assert len(matched) == len(set(matched))
    assert score >= 6.0


def test_match_keywords_custom_squad_keywords_and_word_boundaries() -> None:
    custom_ar = ["ابو فهد", "دبل كيل"]
    custom_en = ["diffed", "gg"]

    matched, score = match_keywords(
        "أبو فهد جاب دبل كيل diffed them gggg",
        arabic_keywords=custom_ar,
        english_keywords=custom_en,
    )
    assert matched == ["ابو فهد", "دبل كيل", "diffed", "gg"]
    assert score == 5.0

    # Word boundary safety: "big" must not match "gg", "replace" must not match "ace"
    no_hit, zero_score = match_keywords(
        "big replace cleaner",
        arabic_keywords=[],
        english_keywords=["gg", "ace", "clean"],
    )
    assert no_hit == []
    assert zero_score == 0.0


def test_match_keywords_conversational_gulf_saudi_phrases_and_elongations() -> None:
    matched_clip, score_clip = match_keywords("أبي أصور لك اللقطة")
    assert "أصور" in matched_clip
    assert "اللقطة" in matched_clip
    assert "لقطة" in matched_clip
    assert score_clip >= 3.0

    matched_embarrass, _ = match_keywords("يا واد أحرجتني")
    assert "أحرجتني" in matched_embarrass

    matched_crazy, score_crazy = match_keywords("وش سويت يا مجنون")
    assert "وش سويت" in matched_crazy
    assert "يا مجنون" in matched_crazy
    assert score_crazy >= 3.0

    matched_laugh, score_laugh = match_keywords("مت ضحك")
    assert "مت ضحك" in matched_laugh
    assert score_laugh >= 1.5

    # Elongations & conjunction prefixes
    matched_elong, _ = match_keywords("وأحرجتنييي يا عيااال فطسسست")
    assert "أحرجتني" in matched_elong
    assert "يا عيال" in matched_elong
    assert "فطست" in matched_elong

    # Remaining newly added conversational clip-intent & reaction phrases
    matched_more, _ = match_keywords(
        "سجل صور اللقطة ايش سويت شوف شوف يمه يا رب لا مستحيل والله حرام"
    )
    for phrase in (
        "سجل",
        "صور اللقطة",
        "ايش سويت",
        "شوف شوف",
        "يمه",
        "يا رب",
        "لا مستحيل",
        "والله حرام",
    ):
        assert phrase in matched_more, f"Expected {phrase!r} in {matched_more!r}"

    # Gemination safety: 'القطة' (the cat) must NOT match 'اللقطة' or 'لقطة'
    no_cat, cat_score = match_keywords(
        "شوف القطة", arabic_keywords=["لقطة", "اللقطة"], english_keywords=[]
    )
    assert no_cat == []
    assert cat_score == 0.0
