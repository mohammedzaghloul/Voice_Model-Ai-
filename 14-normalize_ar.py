# -*- coding: utf-8 -*-
"""
طبقة تطبيع النص قبل التوليد في TinyVoca (EgySpeak).
Text normalization layer for TinyVoca (EgySpeak) before synthesis.

ليه الملف ده موجود / why this file exists:
    الموديل بياخد فونيمات من espeak-ng (فرع arz). بعض الكلمات قاموس الفرع
    بيطلّع فيها حركة غلط، فتتقال غلط. التصليح هنا على مستوى النص (تشكيل الكلمة)
    لأن ده أرخص وأضمن من إعادة بناء قاموس espeak، وبيكفي إنه يتطبق قبل التوليد.

    The arz espeak dictionary gives some words the wrong short vowel, so the
    model says them wrong. Fixing at text level (adding the diacritic) is
    cheaper and safer than rebuilding the espeak dictionary, and it ships with
    the model as plain Python.

الاستخدام / usage:
    from normalize_ar import normalize, split_for_tts

    normalize("المبلغ اللي في الدرج 2000 جنيه")
    -> "المبلغ اللي في الدُرج 2000 جنيه"

    split_for_tts("المبلغ اللي في الدرج 2000 جنيه")
    -> [("المبلغ اللي في الدُرج", 65), ("2000 جنيه", 0)]

    بعد كده: كل جزء يتولّد لوحده، ويتلزقوا بفاصل صامت بالمللي ثانية اللي في آخر كل جزء.
    Generate each segment separately, then join with the gap in ms after each segment.

قاعدة الإضافة / how to add a rule:
    ضيف سطر في LEXICON_STEMS: جذر الكلمة (من غير "ال") -> الصيغة المشكّلة.
    Add one line to LEXICON_STEMS: stem (without "ال") -> diacritised stem.
    وبعدها شغّل: python3 test_normalize.py
"""

import re

# ---------------------------------------------------------------------------
# 1) قاموس التصليح / repair lexicon
#    المفتاح: جذر الكلمة من غير "ال"   القيمة: نفس الجذر بالتشكيل الصح
#    key: stem without the article   value: same stem with the correct vowel
# ---------------------------------------------------------------------------
LEXICON_STEMS = {
    # الدرج: القاموس بيقول دَرَج، والصح في المصري دُرج. محمد اختار النسخة دي (14 ديسمبر).
    "درج": "دُرج",
    # الجرد: القاموس بيقول ɡarid، والصح ɡard (جرد المخزن). نفس مشكلة الدرج.
    "جرد": "جَرد",
}

# السوابق اللي مسموح تيجي قبل "ال" أو قبل الجذر مباشرة.
# prefixes allowed before "ال" (or glued to it as "لل").
_PREFIX_OK = {
    "", "و", "ف", "ب", "ل", "ك",
    "وال", "فال", "بال", "كال", "ولل", "فال", "بال", "لل",
}

_DIACRITICS = "\u064B-\u0652\u0670\u0640"  # تشكيل + تطويل
_DIAC_RE = re.compile("[" + _DIACRITICS + "]")
_ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
_EASTERN = "۰۱۲۳۴۵۶۷۸۹"

# وحدات القياس اللي لازم تفضل في نفس الجملة مع الرقم
# unit words that must stay in the same utterance as the number
UNIT_WORDS = {
    "جنيه", "جنية", "جنيهًا", "جنيها", "قرش", "دولار", "يورو", "ريال",
    "ألف", "الف", "مليون", "كرتونة", "علبة", "قطعة", "شيك", "كيس", "شوال",
}

GAP_MS_AFTER_TEXT = 65      # فاصل قبل الرقم / gap before the number
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def strip_diacritics(text):
    return _DIAC_RE.sub("", text)


def to_latin_digits(text):
    """الأرقام دايمًا لاتيني / digits are always Latin."""
    table = {ord(a): str(i) for i, a in enumerate(_ARABIC_INDIC)}
    table.update({ord(a): str(i) for i, a in enumerate(_EASTERN)})
    return text.translate(table)


def fix_token(token):
    """تصلّح كلمة واحدة لو جذرها في القاموس / repair a single token."""
    core = strip_diacritics(token)
    for stem, fixed in LEXICON_STEMS.items():
        target = "ال" + stem
        # "للدرج" = ل + الدرج مدغمة
        if core == "لل" + stem:
            return "لل" + fixed
        if core == target or core.endswith(target):
            head = core[: -len(target)]
            if head in _PREFIX_OK:
                return head + "ال" + fixed
    return token


def normalize(text):
    """تطبيع كامل قبل التوليد / full normalization before synthesis."""
    text = to_latin_digits(text)
    text = text.replace("\u0640", "")          # شيل التطويل
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(fix_token(tok) for tok in text.split(" "))


def split_for_tts(text):
    """
    تقسيم الجملة لقطع للتوليد + اللزق.
    Split a sentence into segments to synthesise and splice.

    القاعدة اللي اتأكدت بالتجربة: الرقم لازم يتولد في جملة واحدة مع الوحدة بتاعته،
    والكلام اللي قبله يتولد لوحده، وبينهم صمت قصير. من غير كده الموديل بيقص الرقم.
    Verified rule: a number must be synthesised in one utterance together with its
    unit word; the text before it is a separate utterance with a short silence
    between. Otherwise the model truncates the number.

    ترجع list of (segment, gap_ms_after).
    """
    text = normalize(text)
    m = NUMBER_RE.search(text)
    if not m:
        return [(text, 0)]

    before = text[: m.start()].strip()
    after = text[m.end():].strip()

    # الرقم + الوحدة اللي بعده (كلمة واحدة بس)
    unit = ""
    if after:
        first = after.split(" ", 1)[0]
        if strip_diacritics(first) in UNIT_WORDS:
            unit = first
            after = after[len(first):].strip()

    number_seg = (m.group(0) + " " + unit).strip()

    segs = []
    if before:
        segs.append((before, GAP_MS_AFTER_TEXT))
    segs.append((number_seg, GAP_MS_AFTER_TEXT if after else 0))
    if after:
        segs.append((after, 0))
    return segs


if __name__ == "__main__":
    for s in [
        "المبلغ اللي في الدرج 2000 جنيه",
        "افتح الدرج وهات منه ١٤٥٠ جنيه للفاتورة",
        "الجرد الشهري لسه في الدرج",
        "الدرجة الحرارة ٣٠",
    ]:
        print(s, "->", normalize(s))
        print("   ", split_for_tts(s))
