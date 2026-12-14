# EgySpeak — صوت كاشير مصري (TinyVoca)

شغل الصوت لمشروع Ghazal POS: موديل تحويل نص لكلام بالعامية المصرية، مع طبقة تطبيع نصوص،
وسكربتات توليد وتدريب وتقييم.

## إيه اللي في الريبو

| الملف | بيعمل إيه |
|---|---|
| `normalize_ar.py` | طبقة تطبيع النص قبل التوليد: بصلّح الكلمات اللي القاموس بينطقها غلط، وبتقسّم الجملة عند الأرقام |
| `NORMALIZATION_RULES.md` | قواعد النطق المكتشفة، بدليلها (فونيمات قبل/بعد)، وإيه اللي مش بيتصلح من النص |
| `test_normalize.py` | اختبار الطبقة: 12 حالة بتتأكد إن الفونيمات نفسها بتتغير مش النص بس |
| `generate_sample.py` | توليد عيّنة صوت من نص، مع سلسلة تحسين الصوت |
| `ft_run.py` | سكربت التدريب (فاين-تيون) اللي بيشتغل على Colab GPU |
| `eval_checkpoint.py` | تقييم أي checkpoint: تفريغ صوتي (WER) + تشابه الصوت مع الأصل |

## الموديل

- الموديل الأساسي: [`oddadmix/tiny-voca-neural-egyptian-code-switching`](https://huggingface.co/oddadmix/tiny-voca-neural-egyptian-code-switching) — رخصة Apache-2.0.
- معماريته من [tiny-voca](https://github.com/n4ze3m/tiny-voca) لـMuhammed Nazeem (Apache-2.0).
- الفرونت-إند بيعتمد على فرع espeak-ng للعربية المصرية (arz) — رخصة GPL-3.
- الصوتين: `arzcs_male` و`arzcs_female`. مفيش pitch shift في أي مرحلة (قرار المشروع).

## التشغيل السريع

```bash
export ARZ_ESPEAK_ROOT=/path/to/espeak-build     # لازم يكون فيه src/espeak-ng و espeak-ng-data
export TINYVOCA_CODE=/path/to/model/code
export TINYVOCA_CKPT=/path/to/tiny-voca-neural-egyptian-code-switching.pt

python3 generate_sample.py --text "المبلغ اللي في الدرج 2000 جنيه" --out sample.mp3
```

أي شغل جديد لازم يعدي على `normalize()` من `normalize_ar.py` قبل التوليد، وإلا الكلمات
المصلّحة هترجع تنطق غلط.

## قواعد مهمة

- الأرقام تتكتب **لاتيني** دايمًا.
- الرقم يتولّد في جملة واحدة مع وحدته (`2000 جنيه`)، والكلام اللي قبله قطعة لوحده، وبينهم صمت 65 مللي.
- ممنوع أي pitch shift أو تعديل طبقة.
- مفيش موسيقى مصنّعة في أي مخرج.

## الداتا والرخص

| المصدر | الرخصة | الاستخدام |
|---|---|---|
| `mahir2111/EGYSpeak` (داتانا المصرية، 22.7 جيجا) | CC BY 4.0 | مسموح تجاريًا مع ذكر المصدر |
| Mozilla Common Voice (عربي) | CC0 | مسموح |
| `ehabnegm/100-hour-Egyptian-dataset-single-speaker` | CC BY-NC 4.0 | **ممنوع تجاريًا** |
| Arabic Speech Corpus (Halabi) | استخدام تجاري باتفاق مع المالك | **ممنوع من غير اتفاق** |
| صوت يوتيوب | مش مرخّص للتدريب | **ممنوع** |
| Qwen3-TTS (توليد داتا التدريب) | Apache-2.0 | مسموح |

## الترخيص

ترخيص الكود في الريبو ده **لسه محتاج قرار** — مفيش LICENSE لحد الآن. أي استخدام لازم
يراعي رخص المكوّنات الخارجية المذكورة فوق.

## ممنوع يترفع هنا

- ملفات صوت (wav/mp3) — تتحط في درايف أو Hugging Face وتتحط لينكها.
- أي checkpoint أو أوزان موديل (`.pt`, `.onnx`, `.safetensors`).
- أي توكن أو مفتاح أو كلمة سر. أي توكن بيتقرأ من الخزنة وقت التشغيل بس.

## سير العمل

كل تعديل بيتعمل على فرع وPR، مش دفع مباشر على `main`.
