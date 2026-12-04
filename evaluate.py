"""Evaluation for group continuous editing. Uses backbones disjoint from the method's controls:
method calibrates with DreamSim and matches with DINOv3; evaluation uses DINOv2 (matches+features),
CLIP ViT-B/32 and LPIPS(alex).

Per case (group g, edit e, method), outputs Y_i(u_k), i=views, u = 0,.25,.5,.75,1.

Existing metrics
  CLIP-T(1)     : CLIP image-text similarity of Y_i(1) with the edit description (mean over views)
  CLIP-dir(1)   : directional similarity  cos(E_I(Y_i(1))-E_I(X_i), E_T(target)-E_T(source))
  BG-LPIPS      : LPIPS outside the dilated object mask vs source, mean over u>0 (lower=better)
  Smooth-CV     : CV of consecutive-step distances per view (LPIPS and DINOv2-global), lower=better
  Mono          : fraction of consecutive steps where CLIP edit progress does not decrease
  MatchSim(1)   : DINO-MatchSim (Match-and-Fuse) at the endpoint on source correspondences
New group-strength metrics
  GC-AUC        : MatchSim(u) averaged over u in (0,1] -> group consistency along the whole slider
  PSE           : Progress Synchrony Error = mean_u std_i p_i(u) / mean_i p_i(1),
                  p_i(u) = CLIP edit progress (projection of image-embedding change onto text direction)
  EC-x          : Emergence Coherence across views = corr over matched token pairs of change maps
                  D_i(u)(p)=1-cos(F_i^u(p),F_i^0(p)) and D_j(u)(q), averaged over u in (0,1)
  EC-n          : Emergence nestedness = corr_p(D_i(u), D_i(1)) over object tokens, u in (0,1)
Path metrics (cycle 1+; independent of every control network)
  CPS           : Colour Path Sync. c_i(u) = mean CIELAB of the object region of Y_i(u) minus that of Y_i(0).
                  mean_u mean_i ||c_i(u) - mean_j c_j(u)|| / mean_i ||c_i(1)||   (same colour state at same u; lower=better)
  CPS-t         : colour timing sync: std_i of p_i(u) = <c_i(u), c_i(1)>/||c_i(1)||^2, mean over interior u (lower=better)
  CPD           : Colour Path Detour: distance of c_i(u) from the segment [0, c_i(1)] / ||c_i(1)||, mean over i, interior u
                  (detours such as blue->purple->blue; lower=better)
  MUSIQ / CLIPIQA: no-reference image quality (pyiqa) of the outputs, mean over u>0 and at u=1 (higher=better);
                  catches blur, smearing and artefacts that edit-alignment metrics miss
  PEL           : Path Excess Length in DINOv2 object-token space: sum_k |g(u_k+1)-g(u_k)| / |g(1)-g(0)| - 1 (lower=straighter)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import os
if os.environ.get("GS_MEMFRAC"): torch.cuda.set_per_process_memory_fraction(float(os.environ["GS_MEMFRAC"]))  # share GPUs safely
from PIL import Image

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT)); sys.path.append(str(ROOT / 'pylib_iqa'))
from gs.corr import Features, token_mask, mutual_matches

BENCH = ROOT / 'data/bench'
METHODS = ['indep', 'pr', 'ours_nomutual', 'ours']
TARGET = {'aged': 'a photo of an old, heavily worn and weathered {o}', 'gold': 'a photo of a {o} made of polished gold',
          'blue': 'a photo of a bright blue {o}', 'moss': 'a photo of a {o} covered with green moss',
          'burn': 'a photo of a burnt and charred {o}', 'frost': 'a photo of a {o} covered with frost'}


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = (a.norm() * b.norm()).clamp(min=1e-8)
    return float((a * b).sum() / d)


class Evaluator:
    def __init__(self):
        import clip, lpips
        self.clip, self.cpre = clip.load('ViT-B/32', device='cuda')
        self.tok = clip.tokenize
        self.lp = lpips.LPIPS(net='alex', verbose=False).cuda()
        self.lps = lpips.LPIPS(net='alex', spatial=True, verbose=False).cuda()
        self.dino = Features('dinov2')
        import pyiqa
        self.iqa = {n: pyiqa.create_metric(n, device='cuda') for n in ('musiq', 'clipiqa')}

    @torch.no_grad()
    def cimg(self, ims):
        x = torch.stack([self.cpre(im) for im in ims]).cuda()
        return F.normalize(self.clip.encode_image(x).float(), dim=-1)

    @torch.no_grad()
    def ctxt(self, ts):
        return F.normalize(self.clip.encode_text(self.tok(ts).cuda()).float(), dim=-1)

    @torch.no_grad()
    def lpips(self, a, b, m=None):
        ta = torch.from_numpy(np.asarray(a, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].cuda()
        tb = torch.from_numpy(np.asarray(b, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].cuda()
        if m is None:
            return float(self.lp(ta, tb))
        d = self.lps(ta, tb)[0, 0]  # (H,W)
        mm = torch.from_numpy(m).cuda()
        return float((d * mm).sum() / mm.sum().clamp(min=1))


def bg_mask(gdir, i, dilate=0.06):
    m = torch.from_numpy(np.asarray(Image.open(gdir / f'm{i}.png').convert('L'), dtype=np.float32) / 255.)[None, None]
    r = int(dilate * 512)
    m = F.max_pool2d(m, 2 * r + 1, 1, r)
    return (1 - m[0, 0]).numpy()


def eval_case(E, gdir, noun, edit, method, cdir, src, idx, w, tmask):
    V, K = 3, 5
    Y = [[Image.open(cdir / f'{method}_v{i}_u{k}.png').convert('RGB') for k in range(K)] for i in range(V)]
    tgt, srct = E.ctxt([TARGET[edit].format(o=noun), f'a photo of a {noun}'])
    tdir = F.normalize(tgt - srct, dim=0)
    r = {}
    # CLIP progress and endpoint
    allY = [y for row in Y for y in row]
    ce = E.cimg(allY).reshape(V, K, -1); cs = E.cimg(src)
    prog = ((ce - cs[:, None]) @ tdir)  # (V,K)
    r['CLIP-T'] = float((ce[:, -1] @ tgt).mean())
    r['CLIP-dir'] = float((F.normalize(ce[:, -1] - cs, dim=-1) @ tdir).mean())
    full = prog[:, -1].mean().clamp(min=1e-4)
    r['PSE'] = float(prog[:, 1:].std(0, unbiased=False).mean() / full)
    r['Mono'] = float((prog[:, 1:] >= prog[:, :-1] - 1e-3).float().mean())
    # LPIPS background + smoothness
    bg, cv_l = [], []
    for i in range(V):
        bm = bg_mask(gdir, i)
        bg += [E.lpips(src[i], Y[i][k], bm) for k in range(1, K)]
        st = np.array([E.lpips(Y[i][k], Y[i][k + 1]) for k in range(K - 1)])
        cv_l.append(st.std() / max(st.mean(), 1e-6))
    r['BG-LPIPS'] = float(np.mean(bg)); r['Smooth-CV-LPIPS'] = float(np.mean(cv_l))
    # DINOv2 token features
    Fd = E.dino(allY).reshape(V, K, 1024, -1)
    g = F.normalize(Fd.mean(2), dim=-1)
    st = 1 - (g[:, 1:] * g[:, :-1]).sum(-1)  # (V,K-1)
    r['Smooth-CV-DINO'] = float((st.std(1, unbiased=False) / st.mean(1).clamp(min=1e-6)).mean())
    ms, ecx, ecn = [], [], []
    for k in range(K):
        vals = []
        for i in range(V):
            for j in range(V):
                if i == j: continue
                ok = idx[i, j] >= 0
                if ok.sum() < 5: continue
                q = idx[i, j][ok]
                vals.append(float((Fd[i, k][ok] * Fd[j, k][q]).sum(-1).mean()))
        ms.append(np.mean(vals) if vals else np.nan)
    D = 1 - (Fd * Fd[:, :1]).sum(-1)  # (V,K,N) change maps vs Y(0)
    for k in range(1, K - 1):
        for i in range(V):
            om = tmask[i]
            if om.sum() > 10: ecn.append(pearson(D[i, k][om], D[i, -1][om]))
            for j in range(V):
                if i == j: continue
                ok = idx[i, j] >= 0
                if ok.sum() < 10: continue
                ecx.append(pearson(D[i, k][ok], D[j, k][idx[i, j][ok]]))
    r['MatchSim(1)'] = float(ms[-1]); r['GC-AUC'] = float(np.nanmean(ms[1:])); r['MatchSim(src-out0)'] = float(ms[0])
    r['EC-x'] = float(np.mean(ecx)) if ecx else np.nan; r['EC-n'] = float(np.mean(ecn)) if ecn else np.nan
    r['prog'] = prog.tolist(); r['matchsim_curve'] = [float(x) for x in ms]
    # colour path metrics (CIELAB, object region of source mask)
    from skimage.color import rgb2lab
    c = np.zeros((V, K, 3))
    for i in range(V):
        om = np.asarray(Image.open(gdir / f'm{i}.png').convert('L').resize(Y[i][0].size)) > 127
        for k in range(K):
            c[i, k] = rgb2lab(np.asarray(Y[i][k], dtype=np.float64) / 255.)[om].mean(0)
    c = c - c[:, :1]
    n1 = np.linalg.norm(c[:, -1], axis=-1).clip(min=1e-3)                       # (V,)
    mid = c[:, 1:-1]                                                           # (V,3,3)
    r['CPS'] = float(np.linalg.norm(mid - mid.mean(0, keepdims=True), axis=-1).mean() / n1.mean())
    pfrac = (mid * c[:, -1:, :]).sum(-1) / (n1[:, None] ** 2)                    # (V,3)
    r['CPS-t'] = float(pfrac.std(0).mean())
    t_ = np.clip(pfrac, 0, 1)[..., None]
    r['CPD'] = float((np.linalg.norm(mid - t_ * c[:, -1:, :], axis=-1) / n1[:, None]).mean())
    r['lab_path'] = c.tolist()
    # path excess length on object-token mean DINOv2 features
    pel = []
    for i in range(V):
        om = tmask[i]
        if om.sum() < 5: continue
        go = F.normalize(Fd[i][:, om].mean(1), dim=-1)                          # (K,C)
        steps = (go[1:] - go[:-1]).norm(dim=-1).sum(); chord = (go[-1] - go[0]).norm().clamp(min=1e-6)
        pel.append(float(steps / chord - 1))
    r['PEL'] = float(np.mean(pel)) if pel else np.nan
    import torchvision.transforms.functional as TF
    with torch.no_grad():
        for n, m in E.iqa.items():
            q = np.array([[float(m(TF.to_tensor(Y[i][k])[None].cuda())) for k in range(1, K)] for i in range(V)])
            r[n.upper()] = float(q.mean()); r[n.upper() + '(1)'] = float(q[:, -1].mean())
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', default='runs/r1'); ap.add_argument('--methods', default=','.join(METHODS)); ap.add_argument('--tag', default='metrics')
    a = ap.parse_args(); methods = a.methods.split(',')
    run = ROOT / a.run
    meta = {m['id']: m for m in json.load(open(BENCH / 'meta.json'))}
    E = Evaluator(); rows = []
    for gd in sorted(p for p in run.iterdir() if p.is_dir() and p.name in meta):
        m = meta[gd.name]; gdir = BENCH / gd.name
        src = [Image.open(gdir / f'v{i}.png').convert('RGB') for i in range(3)]
        tm = torch.stack([token_mask(Image.open(gdir / f'm{i}.png')) for i in range(3)]).cuda()
        idx, w = mutual_matches(E.dino(src), tm, 0.45)
        idx = idx.cuda()
        for ed in sorted(p for p in gd.iterdir() if (p / 'done.json').exists()):
            for meth in methods:
                if not (ed / f'{meth}_v0_u0.png').exists(): continue
                r = eval_case(E, gdir, m['noun'], ed.name, meth, ed, src, idx, w, tm)
                rows.append(dict(group=gd.name, edit=ed.name, method=meth, **r))
        print(gd.name, flush=True)
    (run / f'{a.tag}.json').write_text(json.dumps(rows, indent=1))
    keys = ['CLIP-T', 'CLIP-dir', 'BG-LPIPS', 'Smooth-CV-LPIPS', 'Smooth-CV-DINO', 'Mono', 'MatchSim(1)', 'GC-AUC', 'PSE', 'EC-x', 'EC-n',
            'CPS', 'CPS-t', 'CPD', 'PEL', 'MUSIQ', 'MUSIQ(1)', 'CLIPIQA']
    print('method      ' + ' '.join(f'{k[:11]:>11}' for k in keys))
    for meth in methods:
        rr = [r for r in rows if r['method'] == meth]
        if rr: print(f'{meth:11s} ' + ' '.join(f'{np.nanmean([r[k] for r in rr]):11.4f}' for k in keys))


if __name__ == '__main__':
    main()
