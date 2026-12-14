#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EgySpeak — رن الفاين-تيون على TinyVoca (Colab GPU).
EgySpeak TinyVoca fine-tune driver (Colab GPU).

Stages (run in order, each one is resumable):
    setup     ينزّل الموديل + كود التدريب + الألاينر ويركّب الباكدج
    gen       يولّد داتا التدريب بصوت Qwen3-TTS مستنسخ من صوت الموديل
    manifest  يبني jsonl للتدريب/التحقق
    prepare   features (mel/f0/energy)
    annotate  فونيمات + مدد (CTC alignment)
    train     الفاين-تيون نفسه
    save      ينسخ نتيجة الرن على درايف
    all       كل ما فوق بالترتيب

ملاحظة: الفونيمات بتيجي من كاش محسوب على الجهاز المحلي (نفس الفرونت-إند)،
فمفيش حاجة لبناء espeak هنا.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path('/content/egyspeak')
TV = Path('/content/tv')
PKG = Path('/content/pkg')
REPO = Path('/content/tvrepo')
DRIVE = Path(os.environ.get('FT_DRIVE', '/content/drive/MyDrive/egyspeak-ft'))

RUN = 'ft1'


def log(*a):
    print('[%s]' % time.strftime('%H:%M:%S'), *a, flush=True)


def sh(cmd, env=None, check=True):
    log('+', cmd)
    e = dict(os.environ)
    e.update(env or {})
    r = subprocess.run(cmd, shell=True, env=e)
    if check and r.returncode:
        raise SystemExit('command failed (%d): %s' % (r.returncode, cmd))
    return r.returncode


def pkg_env():
    return {'PYTHONPATH': str(PKG)}


# --------------------------------------------------------------- phoneme cache lookup
class Ph:
    __slots__ = ('symbols', 'ids', 'stress', 'unknown')

    def __init__(self, d):
        self.symbols = tuple(d['symbols'])
        self.ids = tuple(d['ids'])
        self.stress = tuple(d['stress'])
        self.unknown = tuple(d['unknown'])

    def __len__(self):
        return len(self.ids)

    def __iter__(self):
        return iter(self.ids)

    def __getitem__(self, i):
        return self.ids[i]


_DIACRITICS = set('\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0640')


def _norm_key(t):
    t = t.replace('\u0640', '')
    t = ''.join(c for c in t if c not in _DIACRITICS)
    return ' '.join(t.split())


def cached_phonemizer(cache, strict=False):
    """نفس كاش الفونيمات، بس بتسامح في علامات آخر الجملة والمسافات والتشكيل."""
    idx = {}
    for k, v in cache.items():
        idx.setdefault(_norm_key(k), v)

    def phonemize_cached(text, *a, **kw):
        for k in (text, text.strip()):
            if k in cache:
                return Ph(cache[k])
        stripped = text.strip().rstrip('.!?\u060c,;:')
        for k in (stripped, stripped.strip()):
            if k in cache:
                return Ph(cache[k])
        d = idx.get(_norm_key(stripped))
        if d is not None:
            log('cache fallback:', repr(text), '->', repr(stripped))
            return Ph(d)
        log('PHONEME CACHE MISS:', repr(text))
        if strict:
            raise SystemExit('text missing from phoneme cache: %r' % text)
        return None

    return phonemize_cached


# --------------------------------------------------------------------------- setup
def setup():
    WORK.mkdir(parents=True, exist_ok=True)
    log('GPU:')
    sh('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader', check=False)
    # qwen-tts بيثبّت transformers==4.57.3، فبيتسطب الأول عشان مفيش تعارض بعد كده
    sh('pip -q install -U qwen-tts soundfile librosa pyarrow huggingface_hub')

    from huggingface_hub import snapshot_download
    if not (TV / 'tiny-voca-neural-egyptian-code-switching.pt').exists():
        snapshot_download('oddadmix/tiny-voca-neural-egyptian-code-switching', local_dir=str(TV))
    if not (REPO / 'src' / 'tiny_voca' / 'train.py').exists():
        sh('rm -rf %s && git clone --depth 1 https://github.com/n4ze3m/tiny-voca %s' % (REPO, REPO))
    if not (PKG / 'tiny_voca' / 'train.py').exists():
        PKG.mkdir(parents=True, exist_ok=True)
        shutil.copytree(TV / 'code', PKG, dirs_exist_ok=True)
        for f in ('prepare', 'annotate', 'train', 'data', 'losses', 'align', 'journal', 'refine', 'evaluate', 'inspect'):
            shutil.copy(REPO / 'src' / 'tiny_voca' / (f + '.py'), PKG / 'tiny_voca' / (f + '.py'))
    (PKG / 'cfg_eg.json').write_text(json.dumps({'speakers': ['arzcs_male', 'arzcs_female'], 'voicing_gate': True}))
    log('downloading aligner')
    snapshot_download('facebook/wav2vec2-lv-60-espeak-cv-ft',
                      allow_patterns=['*.json', '*.bin', '*.safetensors', '*.txt'])
    sh('python -c "import tiny_voca.train, tiny_voca.annotate; print(\'pkg ok\')"', env=pkg_env())
    # داتا الصوت الجاهزة من الدريڤ
    if (DRIVE / 'anchor_wavs.tar.gz').exists() and not (WORK / 'wavs' / 'a000.wav').exists():
        sh('mkdir -p %s && tar xzf %s -C %s' % (WORK, DRIVE / 'anchor_wavs.tar.gz', WORK))
    for name in ('sentences.json', 'phoneme_cache.json'):
        if (DRIVE / name).exists():
            shutil.copy(DRIVE / name, WORK / name)
    log('setup done')


# --------------------------------------------------------------------------- gen
def gen(limit=0):
    import numpy as np
    import soundfile as sf
    import torch

    data = json.loads((WORK / 'sentences.json').read_text())
    if limit:
        data['target'] = data['target'][:limit]
    wavs = WORK / 'wavs'
    wavs.mkdir(parents=True, exist_ok=True)

    from qwen_tts import Qwen3TTSModel
    log('loading Qwen3-TTS Base')
    model = Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-Base',
                                          device_map='cuda:0', dtype=torch.float16,
                                          attn_implementation='sdpa')
    ref_audio = str(TV / 'samples' / 'arzcs_male_1.wav')
    lines = [l.strip() for l in (TV / 'samples' / 'texts.txt').read_text(encoding='utf-8').splitlines() if l.strip()]
    ref_text = lines[0]
    log('reference:', ref_text)
    prompt = model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text, x_vector_only_mode=False)

    ok = fail = 0
    report = []
    for i, text in enumerate(data['target']):
        out = wavs / ('b%03d.wav' % i)
        if out.exists():
            ok += 1
            continue
        t0 = time.time()
        try:
            try:
                wavs_out, sr = model.generate_voice_clone(text=[text], voice_clone_prompt=prompt)
            except TypeError:
                wavs_out, sr = model.generate_voice_clone(text=[text], language=['Auto'], voice_clone_prompt=prompt)
            w = np.asarray(wavs_out[0], dtype='float32').squeeze()
            if sr != 24000:
                import librosa
                w = librosa.resample(w, orig_sr=sr, target_sr=24000)
                sr = 24000
            sf.write(out, w, 24000, subtype='PCM_16')
            ok += 1
            report.append({'i': i, 'text': text, 'dur': round(len(w) / 24000, 2), 'sec': round(time.time() - t0, 1)})
            if i % 10 == 0:
                log('gen %d/%d  %.2fs audio  %.1fs' % (i, len(data['target']), len(w) / 24000, time.time() - t0))
        except Exception as e:  # noqa: BLE001
            fail += 1
            log('FAIL', i, text, type(e).__name__, str(e)[:200])
    (WORK / 'gen_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1))
    log('generated', ok, 'failed', fail)
    if fail > len(data['target']) // 4:
        raise SystemExit('too many generation failures')



def gen_anchor():
    """يولّد جمل التثبيت (الـ169) بالموديل الأصلي نفسه، بفونيمات محسوبة مسبقًا على جهاز البناء."""
    import numpy as np
    import soundfile as sf
    sys.path.insert(0, str(PKG))
    import tiny_voca.text as T
    import tiny_voca.infer as I
    import tiny_voca_neural as tvn

    cache = json.loads((WORK / 'phoneme_cache.json').read_text())
    phonemize_cached = cached_phonemizer(cache, strict=False)

    T.phonemize = phonemize_cached
    I.phonemize = phonemize_cached

    data = json.loads((WORK / 'sentences.json').read_text())
    wavs = WORK / 'wavs'
    wavs.mkdir(parents=True, exist_ok=True)
    model = tvn.load(str(TV / 'tiny-voca-neural-egyptian-code-switching.pt'))
    made = failed = 0
    for i, text in enumerate(data['anchor']):
        out = wavs / ('a%03d.wav' % i)
        if out.exists():
            continue
        if phonemize_cached(text) is None:
            failed += 1
            continue
        try:
            w = np.asarray(I.speak_text(model, text, 'arzcs_male', speed=1.0)[0].float().numpy(),
                           dtype='float32').squeeze()
            sf.write(out, w, 24000, subtype='PCM_16')
            made += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            log('FAIL', i, text, type(e).__name__, str(e)[:160])
        if made and made % 25 == 0:
            log('anchor %d made' % made)
    log('anchor clips made:', made, 'failed:', failed)


# --------------------------------------------------------------------------- manifest
def manifest():
    data = json.loads((WORK / 'sentences.json').read_text())
    wavs = WORK / 'wavs'
    rows = []
    for i, text in enumerate(data['anchor']):
        p = wavs / ('a%03d.wav' % i)
        if p.exists():
            rows.append({'id': 'a%03d' % i, 'text': text, 'voice_id': 'arzcs_male', 'audio': str(p), 'origin': 'tinyvoca-replay'})
    for i, text in enumerate(data['target']):
        p = wavs / ('b%03d.wav' % i)
        if p.exists():
            rows.append({'id': 'b%03d' % i, 'text': text, 'voice_id': 'arzcs_male', 'audio': str(p), 'origin': 'qwen3tts-clone'})
    if not rows:
        raise SystemExit('no audio; run gen first')
    n_valid = max(6, len(rows) // 9)
    valid_all, train = rows[-n_valid:], rows[:-n_valid]
    test, valid = valid_all[-2:], valid_all[:-2]
    for split, part in (('train', train), ('validation', valid), ('test', test)):
        with (WORK / (split + '.jsonl')).open('w', encoding='utf-8') as f:
            for r in part:
                f.write(json.dumps({**r, 'split': split}, ensure_ascii=False) + '\n')
    log('rows: train %d validation %d (anchor %d target %d)' % (
        len(train), len(valid), sum(r['id'][0] == 'a' for r in rows), sum(r['id'][0] == 'b' for r in rows)))


# --------------------------------------------------------------------------- prepare
def prepare():
    for split in ('train', 'validation', 'test'):
        if (WORK / 'features' / (split + '.jsonl')).exists():
            log('features exist, skip', split)
            continue
        sh('python -m tiny_voca.prepare --inputs %s --split %s --output %s --config %s' % (
            WORK / (split + '.jsonl'), split, WORK / 'features', PKG / 'cfg_eg.json'), env=pkg_env())


# --------------------------------------------------------------------------- annotate
def annotate():
    sys.path.insert(0, str(PKG))
    import tiny_voca.text as T
    import tiny_voca.annotate as A

    cache = json.loads((WORK / 'phoneme_cache.json').read_text())
    phonemize_cached = cached_phonemizer(cache, strict=True)

    T.phonemize = phonemize_cached
    A.phonemize = phonemize_cached
    A.frontend_runtime = lambda: {'runtime': 'phoneme-cache-local', 'note': 'espeak fork run on the build machine'}
    sys.argv = ['annotate',
                '--features', str(WORK / 'features'),
                '--output', str(WORK / 'annotations'),
                '--dataset-revision', 'egyspeak-ft-1',
                '--config', str(PKG / 'cfg_eg.json'),
                '--device', 'cuda',
                '--splits', 'train', 'validation', 'test',
                '--resume']
    A.main()


# --------------------------------------------------------------------------- train
def make_init():
    """يحوّل تشيك-بوينت الاستنتاج لجلسة تدريب (system) للفاين-تيون."""
    import torch
    src = TV / 'tiny-voca-neural-egyptian-code-switching.pt'
    d = torch.load(src, map_location='cpu', weights_only=False)
    system = {'model.' + k: v for k, v in d['model'].items()}
    init = {'format_version': 4, 'config': d['config'], 'step': 0, 'system': system,
            'recipe': {'gan_start': 10 ** 9}, 'datasets': {},
            'frontend': d.get('frontend', {}), 'annotation': d.get('annotation', '')}
    out = WORK / 'init.pt'
    torch.save(init, out)
    log('init checkpoint:', out, len(system), 'tensors')
    return out


def train(steps, lr, gan_start):
    init = make_init()
    out = WORK / 'runs' / RUN
    if out.exists() and any(out.iterdir()):
        shutil.rmtree(out)
    sh('python -m tiny_voca.train --train %s --validation %s --output %s --config %s --device cuda '
       '--init-from %s --new-data --steps %d --learning-rate %g --gan-start %d --warmup 100 '
       '--batch-frames 6000 --max-batch 16 --validation-size 16 --save-every 200 --log-every 20 '
       '--max-seconds 6000' % (
           WORK / 'annotations' / 'train.jsonl', WORK / 'annotations' / 'validation.jsonl',
           out, PKG / 'cfg_eg.json', init, steps, lr, gan_start), env=pkg_env())


# --------------------------------------------------------------------------- save
def save():
    dst = DRIVE / 'runs' / RUN
    dst.mkdir(parents=True, exist_ok=True)
    out = WORK / 'runs' / RUN
    for p in sorted(out.glob('*')):
        if p.is_file():
            shutil.copy(p, dst / p.name)
    for name in ('gen_report.json', 'recipe.json'):
        p = out / name
        if p.exists():
            shutil.copy(p, dst / name)
    shutil.copy(WORK / 'gen_report.json', dst / 'gen_report.json') if (WORK / 'gen_report.json').exists() else None
    log('saved to', dst)
    for p in sorted(dst.glob('*')):
        log('  ', p.name, p.stat().st_size)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['setup', 'gen', 'gen_anchor', 'manifest', 'prepare', 'annotate', 'train', 'save', 'all'])
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--gan-start', type=int, default=10 ** 6)
    ap.add_argument('--gen-limit', type=int, default=0, help='smoke: fewer sentences')
    a = ap.parse_args()
    stages = ['setup', 'gen', 'gen_anchor', 'manifest', 'prepare', 'annotate', 'train', 'save'] if a.stage == 'all' else [a.stage]
    for s in stages:
        log('=== STAGE', s)
        if s == 'train':
            train(a.steps, a.lr, a.gan_start)
        elif s == 'gen':
            gen(a.gen_limit)
        else:
            globals()[s]()
        log('=== STAGE', s, 'done')
