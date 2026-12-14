# -*- coding: utf-8 -*-
"""
اختبار طبقة التطبيع: بيتأكد إن النص بيتغير وإن الفونيمات اللي بتوصل للموديل بتتغير فعلًا.
Self-test for normalize_ar: text changes AND the phonemes reaching the model change.

شغّله كده / run:
    cd /downloads/egyspeak_pipeline && python3 test_normalize.py

محتاج مجلد الموديل في /tmp/tv (كود tiny_voca + espeak arz build في /tmp/espeakbuild/build-lin).
"""

import os
import sys

sys.path.insert(0, "/tmp/tv/code")
os.environ.setdefault("ARZ_ESPEAK_ROOT", "/tmp/espeakbuild/build-lin")

from tiny_voca.text import phonemize  # noqa: E402

from normalize_ar import normalize, split_for_tts  # noqa: E402


def ph(text):
    return "".join(phonemize(text).symbols).replace("<bos>", "").replace("<eos>", "")


CASES = [
    # (وصف, مدخل, متوقع بعد التطبيع, جزء لازم يظهر في الفونيمات)
    ("الدرج في جملة", "المبلغ اللي في الدرج 2000 جنيه",
     "المبلغ اللي في الدُرج 2000 جنيه", "ddurɡ"),
    ("الدرج بسابقة", "هات الفلوس بالدرج", "هات الفلوس بالدُرج", "biddurɡ"),
    ("الدرج بـ لل", "افتح للدرج", "افتح للدُرج", "liddurɡ"),
    ("الجرد", "الجرد الشهري بكرة", "الجَرد الشهري بكرة", "ʔilɡard"),
    ("الدرجة تفضل زي ما هي", "درجة الحرارة 30", "درجة الحرارة 30", "daraɡit"),
    ("درج من غير ال صح أصلًا", "حطها في درج", "حطها في درج", "durɡ"),
    ("أرقام عربية تتحول لاتيني", "المبلغ ٢٠٠٠ جنيه", "المبلغ 2000 جنيه", None),
]

SPLIT_CASES = [
    ("المبلغ اللي في الدرج 2000 جنيه",
     [("المبلغ اللي في الدُرج", 65), ("2000 جنيه", 0)]),
    ("خد من الدرج 12000 جنيه وروح البنك",
     [("خد من الدُرج", 65), ("12000 جنيه", 65), ("وروح البنك", 0)]),
    ("الجرد الشهري بكرة",
     [("الجَرد الشهري بكرة", 0)]),
]


def main():
    fails = 0
    for name, src, want, want_ph in CASES:
        got = normalize(src)
        ok = got == want
        line = f"[{'OK ' if ok else 'FAIL'}] {name}: {src!r} -> {got!r}"
        if not ok:
            line += f"  (متوقع {want!r})"
            fails += 1
        if want_ph is not None:
            p = ph(got)
            ok2 = want_ph in p
            line += f"\n        فونيمات: {p}  {'✓' if ok2 else '✗ مش لاقي ' + want_ph}"
            if not ok2:
                fails += 1
        print(line)

    for src, want in SPLIT_CASES:
        got = split_for_tts(src)
        ok = got == want
        print(f"[{'OK ' if ok else 'FAIL'}] تقسيم: {src!r} -> {got}")
        if not ok:
            print(f"        متوقع: {want}")
            fails += 1

    # الدرج و الدُرج لازم يدّوا فونيمات مختلفة، وإلا الطبقة مالهاش لازمة
    a, b = ph("الدرج"), ph("الدُرج")
    ok = a != b
    print(f"[{'OK ' if ok else 'FAIL'}] الفرق قبل/بعد: {a}  ≠  {b}")
    if not ok:
        fails += 1

    print()
    print("كله تمام" if fails == 0 else f"{fails} اختبار فشل")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
