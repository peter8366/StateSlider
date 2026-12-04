"""Shared helpers for the external group-editing baselines (Edicho, Match-and-Fuse, GroupEditing).

Only the full-edit endpoint is produced.  Layout written per case (group g, edit e, method M):
    <out>/<g>/<e>/M_v{i}_u4.png   i = 0,1,2   (512x512 RGB, the method's edit)
    <out>/<g>/<e>/M_v{i}_u0.png   copy of the source view (bench v{i}.png, 512x512 RGB)
    <out>/<g>/<e>/done_M.json     {seconds, settings, ...}  -- written LAST; its presence = case complete
    <out>/<g>/<e>/_aux_M/         method-specific extras (secondary anchors, padded frame, captions, ...)
Caches shared across cases live in <out>/_cache_M/.

This module must stay importable WITHOUT torch so --dry-run works in any python.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'data/bench'
DEFAULT_OUT = 'runs/ext_group'
EDITS = ('aged', 'gold', 'blue', 'moss')
# Target descriptions used elsewhere in the project (run_external.DESC / evaluate.TARGET).
DESC = {'aged': 'a photo of an old, heavily worn and weathered {o}',
        'gold': 'a photo of a {o} made of polished gold',
        'blue': 'a photo of a bright blue {o}',
        'moss': 'a photo of a {o} covered with green moss',
        'burn': 'a photo of a burnt and charred {o}', 'frost': 'a photo of a {o} covered with frost',
        'patina': 'a photo of a {o} covered with green copper patina',
        'peel': 'a photo of a {o} with cracked, peeling paint', 'wet': 'a photo of a soaking wet {o}',
        'stone': 'a photo of a {o} turned to stone'}   # held-out families (11-10)
FORBIDDEN_GPUS = {}


def target_desc(edit, noun):
    return DESC[edit].format(o=noun).replace('a object', 'an object')       # GroupSlide-3D uses the noun 'object'


def target_noun_phrase(edit, noun):
    """'a photo of a bright blue mug' -> 'bright blue mug' (article-free noun phrase)."""
    s = target_desc(edit, noun)
    s = s[len('a photo of '):] if s.startswith('a photo of ') else s
    for art in ('an ', 'a '):
        if s.startswith(art):
            return s[len(art):]
    return s


def base_parser(method, desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument('--out', default=DEFAULT_OUT, help=f'output root (relative paths resolve under {ROOT})')
    p.add_argument('--bench', default=str(BENCH), help='benchmark root with meta.json and <group>/v{i}.png, m{i}.png '
                   '(data/bench real photos; data/gso_bench, data/gso_bench_ms GroupSlide-3D; data/bench_ms real burn / frost)')
    p.add_argument('--split', default='dev')
    p.add_argument('--groups', default=None, help='comma-separated group ids (default: all in split)')
    p.add_argument('--edits', default=','.join(EDITS))
    p.add_argument('--limit', type=int, default=None, help='process at most N pending cases (smoke test)')
    p.add_argument('--skip-missing-edits', action='store_true', help='skip groups without a requested edit (combined roots)')
    p.add_argument('--dry-run', action='store_true', help='CPU only: resolve cases/paths/prompts/weights, no CUDA')
    p.add_argument('--method-name', default=method, help='file prefix used in the output layout')
    return p


def out_root(args):
    o = Path(args.out)
    return o if o.is_absolute() else ROOT / o


def load_cases(args):
    bench = Path(args.bench) if Path(args.bench).is_absolute() else ROOT / args.bench
    meta = json.loads((bench / 'meta.json').read_text())
    groups = set(args.groups.split(',')) if args.groups else None
    edits = args.edits.split(',')
    cases = []
    for m in meta:
        if m['split'] != args.split or (groups and m['id'] not in groups):
            continue
        for e in edits:
            if e not in m['edits']:
                if getattr(args, 'skip_missing_edits', False): continue
                raise KeyError(f'{m["id"]} has no edit {e}')
            if e not in DESC:
                raise KeyError(f'no target description for edit {e}')
            gdir = bench / m['id']
            cases.append(dict(gid=m['id'], noun=m['noun'], edit=e, instruction=m['edits'][e], gdir=gdir,
                              views=[gdir / f'v{i}.png' for i in range(3)],
                              masks=[gdir / f'm{i}.png' for i in range(3)]))
    if groups:
        missing = groups - {c['gid'] for c in cases}
        if missing:
            raise KeyError(f'groups not found in split {args.split}: {sorted(missing)}')
    return cases


def case_dir(out, c):
    return out / c['gid'] / c['edit']


def is_done(out, c, method):
    d = case_dir(out, c)
    return (d / f'done_{method}.json').exists() and all(
        (d / f'{method}_v{i}_u{k}.png').exists() for i in range(3) for k in (0, 4))


def check_inputs(c):
    from PIL import Image
    for p in c['views'] + c['masks']:
        if not p.exists():
            raise FileNotFoundError(p)
        with Image.open(p) as im:
            if im.size != (512, 512):
                raise ValueError(f'{p} is {im.size}, expected 512x512')


def write_case(out, c, method, edited, seconds, settings, extra=None):
    """edited: list of 3 PIL images (view order 0,1,2). done_<method>.json is written last."""
    from PIL import Image
    d = case_dir(out, c)
    d.mkdir(parents=True, exist_ok=True)
    if len(edited) != 3:
        raise ValueError('need exactly 3 edited views')
    for i, (src, im) in enumerate(zip(c['views'], edited)):
        im = im.convert('RGB')
        if im.size != (512, 512):
            im = im.resize((512, 512), Image.BICUBIC)
        im.save(d / f'{method}_v{i}_u4.png')
        Image.open(src).convert('RGB').resize((512, 512), Image.BICUBIC).save(d / f'{method}_v{i}_u0.png')
    rec = {'seconds': seconds, 'settings': settings, 'group': c['gid'], 'edit': c['edit'],
           'noun': c['noun'], 'instruction': c['instruction'], 'utc_finished': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    if extra:
        rec.update(extra)
    tmp = d / f'.done_{method}.json.tmp'
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, d / f'done_{method}.json')


def aux_dir(out, c, method):
    d = case_dir(out, c) / f'_aux_{method}'
    d.mkdir(parents=True, exist_ok=True)
    return d


def gpu_guard():
    """Refuse forbidden physical GPUs. Must be called before torch initialises CUDA."""
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')   # make CUDA indices == nvidia-smi indices
    vis = os.environ.get('CUDA_VISIBLE_DEVICES')
    if vis is None or vis.strip() == '':
        raise SystemExit('Set CUDA_VISIBLE_DEVICES to exactly one allowed physical GPU.')
    toks = [t.strip() for t in vis.split(',') if t.strip()]
    if len(toks) != 1:
        raise SystemExit(f'CUDA_VISIBLE_DEVICES={vis!r}: expose exactly one GPU.')
    tok = toks[0]
    try:
        rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
        uuid2idx = {u.strip(): int(i) for i, u in (r.split(',') for r in rows.strip().splitlines())}
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f'cannot query nvidia-smi to verify GPU identity: {exc}')
    if tok.isdigit():
        idx = int(tok)
    elif tok in uuid2idx:
        idx = uuid2idx[tok]
    else:
        raise SystemExit(f'Unrecognised CUDA_VISIBLE_DEVICES entry {tok!r}')
    if idx in FORBIDDEN_GPUS:
        raise SystemExit(f'Refusing physical GPU{idx}: {FORBIDDEN_GPUS[idx]}')
    if os.environ['CUDA_DEVICE_ORDER'] != 'PCI_BUS_ID':
        raise SystemExit('CUDA_DEVICE_ORDER must be PCI_BUS_ID so the index check is meaningful')
    return idx


def report_pending(cases, out, method):
    pending = [c for c in cases if not is_done(out, c, method)]
    print(f'[{method}] cases: {len(cases)} total, {len(cases) - len(pending)} done, {len(pending)} pending; out={out}', flush=True)
    return pending


def require_files(paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError('missing model/weight files:\n  ' + '\n  '.join(missing))


def peak_gib():
    import torch
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)


def copy_file(src, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
