"""Multi-stage families (burn / frost / patina): is the intermediate state a point on the physical trajectory, or a mix?
For each method output Y(u) (u index 2 = s .5) and the ground-truth renders R(s), on object cells (8x8 px) whose TRUE state
at s=.5 is mid-stage (.3 < t < .7):
  nonlin   dE76 between Y(.5) and the best linear mix (1-a) Y(0) + a Y(1) of the method's own endpoints (a fitted per
           cell, clipped to [0,1]); a blend / cross-dissolve scores ~0, the renders score high (burn ~12, patina ~20).
  stage_ab mean distance in Lab (a,b) between the method's mid-stage cells and the renders' mid-stage cells of the same
           view (hue of the intermediate stage: e.g. brown tarnish before green patina); a dissolve lands between the
           endpoint hues instead.
Usage: multistage_metrics.py --pred <dir> --prefix <name> [--gt] --edits burn,frost,patina --out <json>
"""
import argparse, json
import os
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from skimage.color import rgb2lab

R = Path(os.environ.get("STATESLIDER_GSO_RENDERS",
                        Path(os.environ.get("STATESLIDER_DATA", "data")) / "groupslide3d/bench")); C = 8


def lab(p): return rgb2lab(np.asarray(Image.open(p).convert('RGB').resize((512, 512)), dtype=np.float64) / 255.)


def cells(a):
    H, W = a.shape[:2]; return a[:H // C * C, :W // C * C].reshape(H // C, C, W // C, C, -1).mean((1, 3))


def state(p):
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float64) / 65535.
    return cells((a[..., 0] if a.ndim == 3 else a)[..., None])[..., 0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pred', default=''); ap.add_argument('--prefix', default='')
    ap.add_argument('--gt', action='store_true'); ap.add_argument('--edits', default='burn,frost,patina')
    ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=8)
    ap.add_argument('--groups_file', default='', help='comma-separated group ids (e.g. data/gso_bench/heldout32.txt); overrides --limit')
    a = ap.parse_args()
    groups = sorted(p.name for p in R.iterdir() if (p / 'burn').is_dir())
    if a.pred and not a.gt: groups = [g for g in groups if (Path(a.pred) / g).exists()]
    if a.groups_file:
        keep = set(Path(a.groups_file).read_text().strip().split(',')); groups = [g for g in groups if g in keep]
    else:
        groups = groups[:a.limit]
    res = {}
    for e in a.edits.split(','):
        nl, sab, mde, n = [], [], [], 0
        per = {}
        for g in groups:
            ok = True; i0 = len(nl)
            for k in range(3):
                pp = (lambda ui: R / g / e / f'v{k}_s{[0, 25, 50, 75, 100][ui]:03d}_rgb.png') if a.gt else \
                     (lambda ui: Path(a.pred) / g / e / f'{a.prefix + "_" if a.prefix else ""}v{k}_u{ui}.png')
                if not all(Path(pp(ui)).exists() for ui in (0, 2, 4)): ok = False; break
                y0, y5, y1 = cells(lab(pp(0))), cells(lab(pp(2))), cells(lab(pp(4)))
                t = state(R / g / e / f'v{k}_s050_state.png'); m = (t > .3) & (t < .7)          # state is 0 off the object
                if m.sum() < 5: continue
                d = y1 - y0; al = np.clip(((y5 - y0) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-6), 0, 1)
                nl.append(np.sqrt((((y5 - (y0 + al[..., None] * d)) ** 2).sum(-1)))[m].mean())
                g5 = cells(lab(R / g / e / f'v{k}_s050_rgb.png'))
                sab.append(np.sqrt(((y5[m][:, 1:] - g5[m][:, 1:]) ** 2).sum(-1)).mean())
                mde.append(np.sqrt(((y5[m] - g5[m]) ** 2).sum(-1)).mean())               # mid-stage fidelity (full Lab)
            if ok: n += 1
            if ok and len(nl) > i0:
                per[g] = dict(nonlin=float(np.mean(nl[i0:])), stage_ab=float(np.mean(sab[i0:])), mid_dE=float(np.mean(mde[i0:])))
        if nl:
            res[e] = dict(n_groups=n, nonlin=round(float(np.mean(nl)), 2), stage_ab=round(float(np.mean(sab)), 2), mid_dE=round(float(np.mean(mde)), 2),
                          per_group=per)
            print(f"{e:6s} groups={n} nonlin(dE to best own-endpoint mix)={res[e]['nonlin']}  stage_ab(dist to GT mid-stage hue)={res[e]['stage_ab']}  mid_dE(to GT)={res[e]['mid_dE']}", flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
