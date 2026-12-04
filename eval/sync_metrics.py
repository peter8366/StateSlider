"""Synchronisation metrics on GroupSlide-3D (exact object-space correspondences between the 3 views).

For a method's outputs Y_i(u) (i = view, u in U) on a rendered group, the per-pixel edit state is estimated with the
method's OWN endpoint (works for any method, no learned estimator):
    s_i(x,u) = clip( <Y_i(x,u) - Y_i(x,0), Y_i(x,1) - Y_i(x,0)> / |Y_i(x,1) - Y_i(x,0)|^2 , 0, 1 )   (Lab, 8x8-pixel cells,
    cells whose endpoint change |dE| < 8 are ignored)
Metrics (object cells only):
  sync_err(u)  mean |s_i(x,u) - s_j(M_ij x,u)| over corresponding cell pairs (M from object-space position maps)
  spread(u)    fraction of cells with s in (0.2, 0.8)  (a cross-dissolve keeps most cells mid-way; a spreading edit
               is mostly 0 or 1)
  onset_tau    Kendall tau between corresponding cells of the per-cell onset u* = first u with s >= .5
  gt_err(u)    |s_i - s_gt| when the ground-truth state maps are available (renders / oracle-conditioned methods)
--space dino replaces Lab cells by DINOv2 ViT-B/14 patch tokens (448 px -> 32x32 cells of 16 px; valid cells: endpoint
feature change >= half the object median). It is independent of the latent space the student is trained in.
Usage: sync_metrics.py --bench <groupslide3d/bench> --pred <dir with <obj>/<edit>/v{k}_u{K}.png> [--gt]
  (--gt evaluates the ground-truth renders themselves: sanity check, expects sync_err ~ 0)
"""
import argparse, json
import os
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.spatial import cKDTree
from scipy.stats import kendalltau
from skimage.color import rgb2lab

U = [0, 25, 50, 75, 100]
CELL = 8
FEAT = None                                                   # DINOv2 model when --space dino


def lab(p):
    return rgb2lab(np.asarray(Image.open(p).convert('RGB'), dtype=np.float64) / 255.)


def cells(a, c=None):
    c = c or CELL; H, W = a.shape[:2]
    return a[:H // c * c, :W // c * c].reshape(H // c, c, W // c, c, -1).mean((1, 3))


def dino(p):
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]; std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    x = torch.from_numpy(np.asarray(Image.open(p).convert('RGB').resize((448, 448)), dtype=np.float32) / 255.).permute(2, 0, 1)
    with torch.no_grad():
        t = FEAT.forward_features(((x - mean) / std)[None].to(next(FEAT.parameters()).device))['x_norm_patchtokens'][0]
    return t.float().cpu().numpy().reshape(32, 32, -1).astype(np.float64)


def read16(p):
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float64) / 65535.
    return a[..., ::-1] if a.ndim == 3 else a


def group_metrics(gdir, edit, pred_path):
    """pred_path(k, ui) -> image path of view k at strength index ui"""
    V = 3; ed = gdir / edit
    st, gt, pos, msk = [], [], [], []
    c = 16 if FEAT is not None else CELL
    for k in range(V):
        Y = [dino(pred_path(k, ui)) if FEAT is not None else cells(lab(pred_path(k, ui))) for ui in range(len(U))]
        d1 = Y[-1] - Y[0]; n1 = (d1 ** 2).sum(-1)
        s = np.stack([np.clip(((y - Y[0]) * d1).sum(-1) / np.maximum(n1, 1e-6), 0, 1) for y in Y])      # (U,h,w)
        m = cells(read16(ed / f'v{k}_s000_mask.png')[..., None], c)[..., 0] > .9
        if FEAT is not None:
            valid = m & (np.sqrt(n1) >= .5 * np.median(np.sqrt(n1)[m])) if m.any() else m
        else:
            valid = m & (np.sqrt(n1) >= 8)
        st.append(s); msk.append(valid)
        if (ed / f'v{k}_s000_state.png').exists():
            gt.append(np.stack([cells(read16(ed / f'v{k}_s{u:03d}_state.png')[..., None], c)[..., 0] for u in U]))
        else:                                                     # 11-14: edits without ground-truth renders (user prompts)
            gt.append(np.full(s.shape, np.nan))
        pos.append(cells(read16(gdir / 'views' / f'v{k}_pos.png') * 2 - 1, c))
    out = dict(sync_err=[], spread=[], gt_err=[])
    pairs = []
    for i in range(V):
        for j in range(V):
            if i == j: continue
            pi = pos[i][msk[i]]; pj = pos[j][msk[j]]
            if len(pi) < 10 or len(pj) < 10: continue
            dist, nn = cKDTree(pj).query(pi)
            ok = dist < 0.02 * c / CELL                                               # object units (bbox = 1)
            pairs.append((i, j, np.flatnonzero(msk[i].ravel())[ok], np.flatnonzero(msk[j].ravel())[nn[ok]]))
    for ui in range(len(U)):
        e = [np.abs(st[i][ui].ravel()[a] - st[j][ui].ravel()[b]).mean() for i, j, a, b in pairs if len(a)]
        out['sync_err'].append(float(np.mean(e)) if e else np.nan)
        v = np.concatenate([st[k][ui][msk[k]] for k in range(V)])
        out['spread'].append(float(((v > .2) & (v < .8)).mean()) if len(v) else np.nan)
        g = np.concatenate([np.abs(st[k][ui] - gt[k][ui])[msk[k]] for k in range(V)])
        out['gt_err'].append(float(g.mean()) if len(g) else np.nan)
    # D4 (regular progress): per photo, the mean estimated state over its object cells should equal u;
    # lin_err = mean |mean_x s_k(x,u) - u| over photos and interior u, view_sd = spread of that mean across photos
    ms = [[float(st[k][ui][msk[k]].mean()) for ui in range(len(U))] for k in range(V) if msk[k].any()]
    if ms:
        out['mean_state'] = np.mean(ms, 0).tolist()
        out['lin_err'] = float(np.mean([abs(m[ui] - U[ui] / 100) for m in ms for ui in (1, 2, 3)]))
        out['view_sd'] = float(np.mean([np.std([m[ui] for m in ms]) for ui in (1, 2, 3)]))
    taus = []
    for i, j, a, b in pairs:
        if len(a) < 20: continue
        on_i = (np.stack([st[i][u].ravel()[a] for u in range(len(U))]) >= .5).argmax(0)
        on_j = (np.stack([st[j][u].ravel()[b] for u in range(len(U))]) >= .5).argmax(0)
        t = kendalltau(on_i, on_j).statistic
        if np.isfinite(t): taus.append(t)
    out['onset_tau'] = float(np.mean(taus)) if taus else np.nan
    # timing-sensitive synchronization (reviewer: Onset-tau is rank-based and blind to per-photo timing offsets, O1):
    # onset_gap = mean |u*_i(x) - u*_j(M x)| in slider units over corresponding cells, u* = first u with s >= .5
    # (cells that never reach .5 count as u* = 1); a perfectly synchronized crossfade scores 0, a per-photo jump at
    # different strengths scores the offset between the jumps.
    gaps = []
    uu = np.array(U, float) / 100
    for i, j, a, b in pairs:
        if len(a) < 20: continue
        si = np.stack([st[i][u].ravel()[a] for u in range(len(U))]); sj = np.stack([st[j][u].ravel()[b] for u in range(len(U))])
        oi = np.where((si >= .5).any(0), uu[(si >= .5).argmax(0)], 1.); oj = np.where((sj >= .5).any(0), uu[(sj >= .5).argmax(0)], 1.)
        gaps.append(float(np.abs(oi - oj).mean()))
    out['onset_gap'] = float(np.mean(gaps)) if gaps else np.nan
    # GT-order agreement (same view, no correspondences): Kendall tau between the method's per-cell onset (first u with
    # estimated state >= .5) and the ground-truth onset (first s with true state >= .5); a consistent but wrong order
    # (e.g. a top-down wipe on moss that grows on up-facing faces first) scores low here
    gts = []
    for k in range(V):
        m = msk[k]
        if m.sum() < 20: continue
        on_p = (np.stack([st[k][u][m] for u in range(len(U))]) >= .5).argmax(0)
        on_g = (np.stack([gt[k][u][m] for u in range(len(U))]) >= .5).argmax(0)
        t = kendalltau(on_p, on_g).statistic
        if np.isfinite(t): gts.append(t)
    out['gt_onset_tau'] = float(np.mean(gts)) if gts else np.nan
    out['n_pairs'] = int(sum(len(a) for _, _, a, _ in pairs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'groupslide3d/bench')); ap.add_argument('--pred', default='')
    ap.add_argument('--gt', action='store_true'); ap.add_argument('--edits', default='gold,blue,aged,moss')
    ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--prefix', default='', help='method file prefix, e.g. cat -> cat_v{k}_u{K}.png')
    ap.add_argument('--space', default='lab', choices=['lab', 'dino']); ap.add_argument('--device', default='cpu')
    ap.add_argument('--groups_file', default='', help='comma-separated group ids to keep (11-11, GroupSlide-3D v2)')
    a = ap.parse_args()
    if a.space == 'dino':
        import torch
        global FEAT
        FEAT = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(a.device).eval()
    groups = sorted(p for p in Path(a.bench).iterdir() if (p / 'meta.json').exists())
    if a.pred:                                                # evaluate exactly the groups the method produced (with --gt: the GT of those groups)
        groups = [g for g in groups if (Path(a.pred) / g.name).exists()]
    if a.groups_file:
        keep = set(Path(a.groups_file).read_text().strip().split(',')); groups = [g for g in groups if g.name in keep]
    if a.limit: groups = groups[:a.limit]
    res = {}
    for g in groups:
        for e in a.edits.split(','):
            if a.gt:
                pp = lambda k, ui, g=g, e=e: g / e / f'v{k}_s{U[ui]:03d}_rgb.png'
            else:
                pre = f'{a.prefix}_' if a.prefix else ''
                pp = lambda k, ui, g=g, e=e, pre=pre: Path(a.pred) / g.name / e / f'{pre}v{k}_u{ui}.png'
            if not all(Path(pp(k, ui)).exists() for k in range(3) for ui in range(len(U))): continue
            res[f'{g.name}:{e}'] = group_metrics(g, e, pp)
    json.dump(res, open(a.out, 'w'), indent=1)
    for e in a.edits.split(','):
        r = [v for k, v in res.items() if k.endswith(':' + e)]
        if not r: continue
        f = lambda key: np.nanmean([x[key] for x in r], 0).round(3).tolist()
        print(f"{e:5s} n={len(r)} sync_err {f('sync_err')} spread {f('spread')} gt_err {f('gt_err')} onset_tau {round(float(np.nanmean([x['onset_tau'] for x in r])), 3)}"
              f" gt_onset_tau {round(float(np.nanmean([x.get('gt_onset_tau', np.nan) for x in r])), 3)}"
              f" lin_err {round(float(np.nanmean([x.get('lin_err', np.nan) for x in r])), 3)}"
              f" view_sd {round(float(np.nanmean([x.get('view_sd', np.nan) for x in r])), 3)}"
              f" onset_gap {round(float(np.nanmean([x.get('onset_gap', np.nan) for x in r])), 3)}")


if __name__ == '__main__':
    main()
