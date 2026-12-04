"""Automatic two-alternative judge (Qwen3-VL-8B-Instruct) mirroring the 2AFC user study, on every real test case.
Each method is shown as the study's grid (rows: the three photos; columns: input, u = .25, .5, .75), two grids per query
(Image 1 / Image 2), with the same two questions as the human study:
  Q1 synchronization: in which image do the three photos change together?
  Q2 natural intermediate states: in which image do the intermediate columns look like the object really part-way through
     the described process?
Each pair is asked in both orders; p(ours) is the next-token probability of the image index of ours among {'1', '2'},
averaged over the two orders (removes position bias). Reported per comparison and question: mean p(ours) and the win rate
(p > .5) with 95% bootstrap intervals over cases.
Comparisons: coverage (aged, moss; 29 test groups) ours vs composite of our / Edicho's endpoint through our maps, KK,
FlowSlider, Edicho + crossfade; multi-stage (burn, frost; 10 groups) ours vs composite, crossfade, KK, FlowSlider.
Usage: vlm_judge.py --out paper/results40/vlm_judge.json [--limit N]"""
import argparse, json, sys, random
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'report/user_study'))
from build_2afc import SRC, CELL                                     # the study's sources and layout

X = Path(os.environ.get("STATESLIDER_BASELINE_RUNS", "runs"))
SRC = dict(SRC, edwipeproc=lambda g, e: (X / 'test_edwipe_proc' / g / e, 'edwipeproc'),
           xfms=lambda g, e: (ROOT / 'runs/real_ms_eval' / g / e, 'xf'),
           kkms=lambda g, e: (X / 'test_ms_ext' / g / e, 'kk'), fslms=lambda g, e: (X / 'test_ms_ext' / g / e, 'fsl'))
MODEL = os.environ.get('STATESLIDER_VLM_MODEL', 'Qwen/Qwen3-VL-8B-Instruct')
LAYOUT = ('Image 1 and Image 2 each show one photo-editing method applied to three photos of the same object (one photo per '
          'row) for the instruction "{instr}". In each image the leftmost column is the input photo and the next three columns '
          'show the edit at increasing slider values: a quarter, half and three quarters of the way to the finished edit. ')
Q = {'sync': 'Question: in which image do the three photos change together, with the same parts of the object at the same '
             'stage of the edit at every slider value? Answer with only the number 1 or 2.',
     'natural': 'Question: in which image do the three intermediate columns show more natural intermediate states of the '
                'described process, as the object would really look part-way through it? Answer with only the number 1 or 2.'}
PLAN = [('cov', ('aged', 'moss'), 'v6cib', ('wipev6', 'edwipeproc', 'kk', 'fsl', 'edxf')),
        ('ms', ('burn', 'frost'), 'v6ms', ('mscompv6', 'xfms', 'kkms', 'fslms'))]


def grid(m, g, e):
    d, pre = SRC[m](g, e)
    S = Image.new('RGB', (4 * CELL + 3 * 4, 3 * CELL + 2 * 4), (255, 255, 255))
    for k in range(3):
        cols = [ROOT / 'data/bench' / g / f'v{k}.png'] + [d / f'{pre}_v{k}_u{u}.png' for u in (1, 2, 3)]
        for c, f in enumerate(cols):
            S.paste(Image.open(f).convert('RGB').resize((CELL, CELL), Image.LANCZOS), (c * (CELL + 4), k * (CELL + 4)))
    return S


def have(m, g, e):
    d, pre = SRC[m](g, e)
    return all((d / f'{pre}_v{k}_u{u}.png').exists() for k in range(3) for u in (1, 2, 3))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--cpu', action='store_true', help='smoke test without a GPU')
    a = ap.parse_args()
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float32 if a.cpu else torch.bfloat16,
                                                            device_map='cpu' if a.cpu else 'cuda').eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    ids = [proc.tokenizer.convert_tokens_to_ids(t) for t in ('1', '2')]
    meta = {m['id']: m for m in json.load(open(ROOT / 'data/bench/meta.json')) if m['split'] == 'test'}
    msmeta = {m['id']: m for m in json.load(open(ROOT / 'data/bench_ms/meta.json'))}

    def ask(im1, im2, text):
        msgs = [{'role': 'user', 'content': [{'type': 'text', 'text': 'Image 1:'}, {'type': 'image', 'image': im1},
                                             {'type': 'text', 'text': 'Image 2:'}, {'type': 'image', 'image': im2},
                                             {'type': 'text', 'text': text}]}]
        x = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(model.device)
        with torch.no_grad():
            lg = model(**x).logits[0, -1].float()
        return float(torch.softmax(lg[ids], 0)[0])                                   # p('1')

    rows = []; n = 0
    for fam, edits, ours, bases in PLAN:
        for e in edits:
            groups = sorted(msmeta if fam == 'ms' else meta)
            for g in groups:
                instr = (msmeta[g] if fam == 'ms' else meta[g])['edits'][e]
                if not have(ours, g, e): continue
                go = grid(ours, g, e)
                for b in bases:
                    if not have(b, g, e): continue
                    gb = grid(b, g, e); r = dict(family=fam, edit=e, group=g, base=b)
                    for qn, qt in Q.items():
                        t = LAYOUT.format(instr=instr) + qt
                        p_first = ask(go, gb, t); p_second = 1 - ask(gb, go, t)               # p(ours) in both orders
                        r[qn] = (p_first + p_second) / 2; r[qn + '_orders'] = [p_first, p_second]
                    rows.append(r); n += 1
                    if n % 20 == 0:
                        print(n, fam, e, g, b, {q: round(r[q], 2) for q in Q}, flush=True); json.dump(rows, open(a.out, 'w'))
                    if a.limit and n >= a.limit: break
                if a.limit and n >= a.limit: break
            if a.limit and n >= a.limit: break
    summ = {}
    rng = np.random.default_rng(0)
    for fam, _, _, bases in PLAN:
        for b in bases:
            rr = [r for r in rows if r['family'] == fam and r['base'] == b]
            if not rr: continue
            summ[f'{fam}:{b}'] = {}
            for q in Q:
                v = np.array([r[q] for r in rr]); w = (v > .5).astype(float)
                bs = [w[rng.integers(0, len(w), len(w))].mean() for _ in range(2000)]
                summ[f'{fam}:{b}'][q] = dict(n=len(v), p_ours=round(float(v.mean()), 3), win=round(float(w.mean()), 3),
                                             win_ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)])
            print(f'{fam}:{b}', summ[f'{fam}:{b}'], flush=True)
    json.dump(dict(summary=summ, rows=rows), open(a.out, 'w'), indent=1)
    print('VLM_JUDGE_DONE', len(rows), flush=True)


if __name__ == '__main__':
    main()
