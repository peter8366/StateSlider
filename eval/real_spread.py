"""Ground-truth-free partial-state metric on REAL photo groups: Spread = fraction of object cells that are half-way.
For a method's outputs Y_i(u) the state of an 8x8-pixel cell is estimated from the method's OWN endpoints in CIELAB
(projection of Y(u)-Y(0) on Y(1)-Y(0), cells whose endpoints differ by >= 8 dE), exactly as on GroupSlide-3D; Spread(u) is
the fraction of object cells with 0.2 < s < 0.8, averaged over u in {.25,.5,.75}. A cross-dissolve scores ~1 (every point
half-blended), physically spreading growth scores low (points are either covered or not). Only meaningful for growth edits.
Usage: real_spread.py --out <json>  (methods/paths below; CPU)"""
import argparse, json
import os
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.color import rgb2lab

ROOT = Path(__file__).resolve().parents[1]
X = os.environ.get("STATESLIDER_BASELINE_RUNS", "runs")
METHODS = {'ours_onset': ('runs/real_test_v4_2500', 'onset'), 'ours_uniform': ('runs/real_test_v4_2500', 'uniform'),
           'kk': (f'{X}/test_ext', 'kk'), 'fsl': (f'{X}/test_ext', 'fsl'), 'tf': (f'{X}/test_cat', 'cat'),
           'edicho_xf': (f'{X}/test_group', 'edichoxf'), 'groupedit_xf': (f'{X}/test_group', 'groupeditxf'),
           'wipe': (f'{X}/test_wipe', 'wipe'), 'edwipe': (f'{X}/test_edwipe', 'edwipe'),
           'ours_3d': ('runs/real_test_v4_2500_3d', 'onset'), 'ours_3dv': ('runs/real_test_v4_2500_3dv', 'onset'), 'ours_3dr': ('runs/real_test_v4_2500_3dr', 'onset'), 'ours_cib3dr': ('runs/real_test_v4_2500_3dr', 'onset_cib'),
           'ours_v6': ('runs/real_test_v6_3000', 'onset'), 'ours_v6cib': ('runs/real_test_v6_3000', 'onset_cib'),
           'wipe_v6': (f'{X}/test_wipe_v6', 'wipev6'), 'edwipe_proc': (f'{X}/test_edwipe_proc', 'edwipeproc')}
C = 8


def cells(a):
    H, W = a.shape[:2]
    return a[:H // C * C, :W // C * C].reshape(H // C, C, W // C, C, -1).mean((1, 3))


def lab(p):
    return cells(rgb2lab(np.asarray(Image.open(p).convert('RGB').resize((512, 512)), dtype=np.float64) / 255.))


def case(gdir, d, pre):
    vals = []
    for k in range(3):
        fs = [Path(d) / f'{pre}_v{k}_u{u}.png' for u in range(5)]
        if not all(f.exists() for f in fs): return None
        Y = [lab(f) for f in fs]
        m = cells((np.asarray(Image.open(gdir / f'm{k}.png').convert('L').resize((512, 512)), np.float64) / 255.)[..., None])[..., 0] > .9
        d1 = Y[4] - Y[0]; n1 = (d1 ** 2).sum(-1); valid = m & (np.sqrt(n1) >= 8)
        if valid.sum() < 10: continue
        for u in (1, 2, 3):
            s = np.clip(((Y[u] - Y[0]) * d1).sum(-1) / np.maximum(n1, 1e-6), 0, 1)[valid]
            vals.append(((s > .2) & (s < .8)).mean())
    return float(np.mean(vals)) if vals else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='runs/real_spread.json')
    ap.add_argument('--edits', default='moss,aged')
    ap.add_argument('--methods', default='', help='comma subset of METHODS; their values are merged into an existing --out file')
    ap.add_argument('--v6-run', default='runs/real_test_v6_3000', help='output directory of the v6 real-photo run')
    a = ap.parse_args()
    METHODS.update(ours_v6=(a.v6_run, 'onset'), ours_v6cib=(a.v6_run, 'onset_cib'))
    meta = [m for m in json.load(open(ROOT / 'data/bench/meta.json')) if m['split'] == 'test']
    todo = {n: METHODS[n] for n in a.methods.split(',')} if a.methods else METHODS
    res = json.load(open(ROOT / a.out)) if a.methods and (ROOT / a.out).exists() else {}
    for m in meta:
        gdir = ROOT / 'data/bench' / m['id']
        for e in a.edits.split(','):
            for name, (root, pre) in todo.items():
                v = case(gdir, Path(root if root.startswith('/') else ROOT / root) / m['id'] / e, pre)
                if v is not None: res[f"{m['id']}:{e}:{name}"] = v
    json.dump(res, open(ROOT / a.out, 'w'), indent=1)
    keys = sorted({k.rsplit(':', 1)[0] for k in res})
    common = [k for k in keys if all(f'{k}:{n}' in res for n in ('ours_onset', 'kk', 'tf', 'edicho_xf'))]
    print('cases', len(keys), 'common (ours, kk, tf, edicho_xf):', len(common))
    for n in METHODS:
        v = [res[f'{k}:{n}'] for k in common if f'{k}:{n}' in res]
        if v: print(f'{n:13s} n={len(v):3d} spread {np.mean(v):.3f}')


if __name__ == '__main__':
    main()
