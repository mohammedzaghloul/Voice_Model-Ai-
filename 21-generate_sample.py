# -*- coding: utf-8 -*-
"""
توليد عيّنة صوت بالكاشير من موديل TinyVoca المصري.
Generate a cashier voice sample from the Egyptian TinyVoca model.

بياخد نص، بيطبّق قواعد التطبيع (normalize_ar)، بيقسّم الجملة عند الأرقام،
بيولّد كل قطعة، بيلزقهم بصمت قصير، وبعدين بيحسّن الصوت ويطلع mp3.

    python3 generate_sample.py --text "المبلغ اللي في الدرج 2000 جنيه" --out sample.mp3

المتطلبات / requirements:
    - الموديل: oddadmix/tiny-voca-neural-egyptian-code-switching (Apache-2.0)
    - كود الموديل + بناء espeak-ng من فرع arz (GPL-3)
    - ffmpeg في الـPATH
    - ARZ_ESPEAK_ROOT يشاور على مجلد بناء espeak
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.environ.get('TINYVOCA_CODE', '/content/tv/code'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import soundfile as sf

from normalize_ar import split_for_tts

SR = 24000

# سلسلة تحسين الصوت: بتشيل البحة والوطوطة اللي في مخرج الموديل الخام.
# -27 LUFS و81% من الطاقة تحت 300Hz قبلها، -16 LUFS وبعدها 2.4% في 1-3kHz.
AUDIO_CHAIN = (
    'highpass=f=75,'
    'equalizer=f=1200:width_type=h:width=800:g=4,'
    'equalizer=f=2500:width_type=h:width=1200:g=5,'
    'equalizer=f=4000:width_type=h:width=1500:g=3,'
    'loudnorm=I=-16:TP=-1.5:LRA=11,'
    'alimiter=limit=0.95:level=false'
)


def load_model(checkpoint):
    import tiny_voca_neural as tvn
    return tvn.load(checkpoint)


def synthesize(model, text, voice='arzcs_male', speed=1.0):
    """نص -> waveform، مع تقسيم الأرقام ولزق القطع بصمت 65 مللي."""
    from tiny_voca.infer import speak_text
    parts = []
    for segment, gap_ms in split_for_tts(text):
        w = np.asarray(speak_text(model, segment, voice, speed=speed)[0].float().numpy(),
                       dtype='float32').squeeze()
        parts.append(w)
        if gap_ms:
            parts.append(np.zeros(int(SR * gap_ms / 1000), dtype='float32'))
    return np.concatenate(parts)


def postprocess(wave, out_path):
    """تحسين الصوت + تحويل لـmp3."""
    if not shutil.which('ffmpeg'):
        sf.write(out_path.replace('.mp3', '.wav'), wave, SR, subtype='PCM_16')
        print('ffmpeg مش موجود، اتحفظ wav بدل mp3')
        return
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, 'raw.wav')
        sf.write(raw, wave, SR, subtype='PCM_16')
        subprocess.run(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', raw,
                        '-af', AUDIO_CHAIN, '-c:a', 'libmp3lame', '-b:a', '96k',
                        '-ar', str(SR), '-ac', '1', out_path], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--text', required=True)
    ap.add_argument('--out', default='sample.mp3')
    ap.add_argument('--voice', default='arzcs_male', choices=['arzcs_male', 'arzcs_female'])
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--checkpoint', default=os.environ.get(
        'TINYVOCA_CKPT', '/content/tv/tiny-voca-neural-egyptian-code-switching.pt'))
    a = ap.parse_args()

    model = load_model(a.checkpoint)
    wave = synthesize(model, a.text, a.voice, a.speed)
    postprocess(wave, a.out)
    print('%.2f ثانية -> %s' % (len(wave) / SR, a.out))


if __name__ == '__main__':
    main()
