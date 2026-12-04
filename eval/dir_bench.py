"""Language-specified progression on GroupSlide-3D: does the edit start where the instruction says, in every photo?
For each direction run (renders of one instruction such as 'Cover the object with green moss, starting from the left.'):
  realized onset of every 8x8 cell = first u in {.25,.5,.75} at which the cell's state (projection on the method's own
  endpoints in CIELAB, as Spread / sync_metrics) reaches .5, else 1;
  requested order from the EXACT geometry: object-space position maps of the renders and the camera of photo 1
  (left/right/front = its horizontal axes, up = world +z): front program score <p, d>, radial score -|p - c_d| with c_d the
  object points farthest along d; earlier onset for a larger score;
  compliance = Spearman(realized onset, -score) per photo, averaged over photos and objects (1 = perfect, 0 = ignores it).
Usage: dir_bench.py --runs name=dir:program,... --out json   (program: front-<dir> | radial-<dir>, e.g. front-left)"""
import argparse, json
import os
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.stats import spearmanr
from skimage.color import rgb2lab

ROOT = Path(__file__).resolve().parents[1]
REND = Path(os.environ.get("STATESLIDER_DATA", "data")) / 'groupslide3d/bench'
C = 8


def read16(p):
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float64) / 65535.
    return a[..., ::-1] if a.ndim == 3 else a


def cells(a):
    H, W = a.shape[:2]
    return a[:H // C * C, :W // C * C].reshape(H // C, C, W // C, C, -1).mean((1, 3))


def lab(p):
    return cells(rgb2lab(np.asarray(Image.open(p).convert('RGB').resize((512, 512)), dtype=np.float64) / 255.))


def direction(name, R1):
    up = np.array([0., 0., 1.]); h = lambda v: (lambda w: w / np.linalg.norm(w))(v - (v @ up) * up)
    D = {'up': up, 'down': -up, 'right': h(R1[:, 0]), 'left': -h(R1[:, 0]), 'front': h(R1[:, 2]), 'back': -h(R1[:, 2])}
    v = sum(D[t] for t in name.split('-')); return v / np.linalg.norm(v)


def case(gid, pdir, prefix, program):
    meta = json.load(open(REND / gid / 'meta.json')); R1 = np.array(meta['views'][0]['R_cam_to_world'])
    kind, dname = program.split('-', 1); d = direction(dname, R1)
    pos, msk = [], []
    for k in range(3):
        m = read16(REND / gid / 'moss' / f'v{k}_s000_mask.png'); m = (m[..., 0] if m.ndim == 3 else m)
        pos.append(cells(read16(REND / gid / 'views' / f'v{k}_pos.png') * 2 - 1)); msk.append(cells(m[..., None])[..., 0] > .9)
    allp = np.concatenate([pos[k][msk[k]] for k in range(3)])
    c = allp[np.argsort(allp @ d)[-max(3, len(allp) // 50):]].mean(0)
    out = []
    for k in range(3):
        fs = [pdir / f'{prefix}_v{k}_u{u}.png' for u in range(5)]
        if not all(f.exists() for f in fs): return None
        Y = [lab(f) for f in fs]; d1 = Y[4] - Y[0]; n1 = (d1 ** 2).sum(-1); valid = msk[k] & (np.sqrt(n1) >= 8)
        if valid.sum() < 20: continue
        S = np.stack([np.clip(((Y[u] - Y[0]) * d1).sum(-1) / np.maximum(n1, 1e-6), 0, 1) for u in (1, 2, 3)])
        onset = np.where((S >= .5).any(0), np.array([.25, .5, .75])[(S >= .5).argmax(0)], 1.)[valid]
        score = pos[k] @ d if kind == 'front' else -np.linalg.norm(pos[k] - c, axis=-1)
        r = spearmanr(onset, -score[valid])[0]
        if np.isfinite(r): out.append(float(r))
    return float(np.mean(out)) if out else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--prefix', default='onset'); ap.add_argument('--groups_file', default=str(ROOT / 'data/gso_bench/heldout32.txt'))
    a = ap.parse_args()
    gids = open(a.groups_file).read().strip().split(',')
    res = {}
    for spec in a.runs.split(','):
        name, rest = spec.split('=', 1); d, program = rest.rsplit(':', 1)
        vals = {g: case(g, Path(d) / g / 'moss', a.prefix, program) for g in gids}
        vals = {g: v for g, v in vals.items() if v is not None}
        v = np.array(list(vals.values())); rng = np.random.default_rng(0)
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)] if len(v) else [np.nan]
        res[name] = dict(program=program, n=len(v), compliance=float(v.mean()) if len(v) else None,
                         ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], per_group=vals)
        print(f'{name:22s} {program:16s} n={len(v):2d} compliance {res[name]["compliance"]:.3f} [{res[name]["ci"][0]:.3f}, {res[name]["ci"][1]:.3f}]', flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
