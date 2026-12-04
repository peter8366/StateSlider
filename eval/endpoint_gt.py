"""Edit completeness on GroupSlide-3D: how close is each method's finished edit (u = 1) to the rendered ground truth (s = 1)?
Mean CIELAB dE76 over object cells (8x8 px, inside the render mask), averaged over views and the held-out objects.
Usage: endpoint_gt.py --runs name=dir:prefix,... --edits moss,aged --out json"""
import argparse, json
import os
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from skimage.color import rgb2lab

REND = Path(os.environ.get("STATESLIDER_GSO_RENDERS",
                        Path(os.environ.get("STATESLIDER_DATA", "data")) / "groupslide3d/bench")); C = 8
ROOT = Path(__file__).resolve().parents[1]


def cells(a):
    H, W = a.shape[:2]; return a[:H // C * C, :W // C * C].reshape(H // C, C, W // C, C, -1).mean((1, 3))


def lab(p): return cells(rgb2lab(np.asarray(Image.open(p).convert('RGB').resize((512, 512)), dtype=np.float64) / 255.))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--edits', default='moss,aged')
    ap.add_argument('--out', required=True); ap.add_argument('--groups_file', default=str(ROOT / 'data/gso_bench/heldout32.txt'))
    a = ap.parse_args(); held = open(a.groups_file).read().strip().split(',')
    res = {}
    for spec in a.runs.split(','):
        name, rest = spec.split('=', 1); d, pre = rest.rsplit(':', 1)
        for e in a.edits.split(','):
            vals = []
            for g in held:
                fs = [Path(d) / g / e / f'{pre}_v{k}_u4.png' for k in range(3)]
                if not all(f.exists() for f in fs): continue
                ds = []
                for k in range(3):
                    m = cv2.imread(str(REND / g / e / f'v{k}_s000_mask.png'), cv2.IMREAD_UNCHANGED).astype(np.float64)
                    m = cells(((m[..., 0] if m.ndim == 3 else m) / 65535.)[..., None])[..., 0] > .9
                    ds.append(np.sqrt(((lab(fs[k]) - lab(REND / g / e / f'v{k}_s100_rgb.png')) ** 2).sum(-1))[m].mean())
                vals.append(float(np.mean(ds)))
            if vals: res.setdefault(name, {})[e] = dict(n=len(vals), dE=float(np.mean(vals)), per_group=dict(zip([g for g in held if all((Path(d) / g / e / f'{pre}_v{k}_u4.png').exists() for k in range(3))], vals)))
        print(name, {e: (v['n'], round(v['dE'], 2)) for e, v in res.get(name, {}).items()}, flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
