"""Exact token-level (32x32) correspondences between the 3 views of every rendered training object, from the object-space
position maps of the renders (views/v{k}_pos.png), for the cross-view synchronisation loss on rendered groups.
A token is valid if >= 90% of its 16x16 pixels show the object; valid tokens of two views correspond if they are
nearest neighbours in object space within 0.05 object units (bbox = 1; about half a token footprint, the benchmark
metrics use one-directional nearest neighbours as well).
Writes <render cases>/_matches/<obj>.pt = dict(idx (V,V,N) long, -1 = none; dist (V,V,N)). CPU only."""
import argparse, sys
import os
from pathlib import Path
import numpy as np
import torch
import cv2
from scipy.spatial import cKDTree

V, T, G = 3, 16, 32


def read16(p):
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float64) / 65535.
    return a[..., ::-1] if a.ndim == 3 else a


def tokens(a):                                   # (512,512,C) -> (1024,C) token means
    return a.reshape(G, T, G, T, -1).mean((1, 3)).reshape(G * G, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--renders', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'groupslide3d/train'))
    ap.add_argument('--cases', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'gs_render_cases')); ap.add_argument('--tol', type=float, default=0.05)
    ap.add_argument('--mutual', action='store_true', help='keep only mutual nearest neighbours (too strict for wide baselines)')
    a = ap.parse_args()
    out = Path(a.cases) / '_matches'; out.mkdir(exist_ok=True)
    objs = sorted({p.parent.name.rsplit('__', 1)[0] for p in Path(a.cases).glob('*/case.pt')})
    n = 0
    for obj in objs:
        f = out / f'{obj}.pt'
        if f.exists(): continue
        od = Path(a.renders) / obj
        mfile = next((od / e / 'v0_s000_mask.png' for e in ('gold', 'blue', 'moss', 'burn', 'frost', 'aged',     # v1 families,
                      'red', 'chrome', 'dust', 'mud', 'ivy', 'mold', 'heat', 'choco', 'polka', 'salt')      # v2 (11-11)
                      if (od / e / 'v0_s000_mask.png').exists()), None)
        if mfile is None or not all((od / 'views' / f'v{k}_pos.png').exists() for k in range(V)):
            print('skip', obj, flush=True); continue
        ed = mfile.parent
        pos, ok = [], []
        for k in range(V):
            m = read16(ed / f'v{k}_s000_mask.png'); m = m[..., 0] if m.ndim == 3 else m
            p = read16(od / 'views' / f'v{k}_pos.png') * 2 - 1
            cov = tokens(m[..., None])[:, 0]
            num = tokens(p * m[..., None]); pos.append(num / np.maximum(cov[:, None], 1e-6)); ok.append(cov >= .9)
        idx = -torch.ones(V, V, G * G, dtype=torch.long); dist = torch.full((V, V, G * G), float('inf'))
        for i in range(V):
            for j in range(V):
                if i == j: continue
                ii, jj = np.flatnonzero(ok[i]), np.flatnonzero(ok[j])
                if len(ii) < 10 or len(jj) < 10: continue
                d_ij, nn_ij = cKDTree(pos[j][jj]).query(pos[i][ii]); _, nn_ji = cKDTree(pos[i][ii]).query(pos[j][jj])
                mutual = nn_ji[nn_ij] == np.arange(len(ii))
                keep = (mutual if a.mutual else True) & (d_ij < a.tol)
                idx[i, j, ii[keep]] = torch.from_numpy(jj[nn_ij[keep]]).long(); dist[i, j, ii[keep]] = torch.from_numpy(d_ij[keep]).float()
        torch.save(dict(idx=idx, dist=dist), f); n += 1
        print(obj, 'matched tokens per pair', [int((idx[i, j] >= 0).sum()) for i in range(V) for j in range(V) if i != j], flush=True)
    print('RENDER_MATCHES_DONE', n, flush=True)


if __name__ == '__main__':
    main()
